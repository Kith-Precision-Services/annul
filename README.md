<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul (`Kith-Precision-Services/annul`)

**Annul** is a clean-room, Apache-2.0 C++20 / Catalyst-AQL / Catalyst-ZE / Catalyst-CUDA / Catalyst-Metal / HIP / MLX
inference and continuous-batching serving runtime by Kith Precision Services, verified live across
**AMD Strix Halo (`gfx1151`) & Radeon AI PRO R9700 (`gfx1201`)** (direct `/dev/kfd` Catalyst-AQL with zero ROCm/HIP/HSA host linkage),
**Intel Arc Pro B70 (`bmg-g31`, direct Level Zero Catalyst-ZE)**,
**NVIDIA Ampere (`sm_86`, single-card and 8-card PP8, direct `libcuda.so.1` Catalyst-CUDA with zero `libcudart`/`libcublas` linkage)**,
and **Apple Silicon (`arm64`, direct `Metal.framework` Catalyst-Metal with zero Xcode/llama/ggml/MLX linkage)**.

**Tetractys Nano / Gemma 4 E2B:** [Build and run `annul_nano_serve`](docs/design/gemma4-multimodal/SPEC.md)
for text, image and audio inputs, decision scoring and multimodal chat.

> **If you run a build from before 27 December 2026, please read this:**
> [kept prompts could be misread, and could carry traces of another conversation](docs/KEPT-PROMPTS-NOTE-2026-12-27.md).

## Supported Model Families

- **`NVIDIA Nemotron Labs Dory 2.0 4B` (`Dory2ForCausalLM` BF16 / `Q8_0` / Higher-Chain `FITQ2` `T5p5` + Optional DNA Helix)** (`annul_dory2_serve`):
  52-layer Elastic Loop-Recurrent (`ELR`: 14 input + 24 tied recurrent `K=1..4` + 14 output; 23 3-Householder Gated Delta Product + 23 ReLU² MLP + 6 NoPE GQA) with `T5p5` (`code_id=5`, 91 exact signed `int8` levels) + `Q8_0` Tensor Core / WMMA16 / Xe2 DPAS prefill, zero-rebuild low-rank DNA Helix residual strands, host-mmap embeddings, hard `--max-vram-mib` guardrails, and native `/v1/dory/score`, `/v1/dory/snapshot`, `/v1/dory/rewind` (0.0 ULP GDP-only rewind), and `/v1/chat/completions` endpoints — verified `0`-spill across Intel Xe2 (`bmg-g31`, `35/35`), AMD RDNA 4 (`gfx1201`, `33/33`), AMD Strix Halo (`gfx1151`, `33/33`), and NVIDIA Ampere (`sm_80`, `29/29`).
- **`Muse Glimmer 1.5` (`30B` FITQ2-v2 + DFlash-2 + Optional Loop Sidecar & Vision)** (`annul_muse_serve`):
  52-layer hybrid SWA-2048 + Full-Attention NoPE (`32Q:2KV` 16:1 GQA with sigmoid gate, native `1M` elastic BlendQ `swa-f16,full-k=tq8` KV) with lossless GPU-resident **DFlash-2** Coupled Gumbel-Max tree verification (`per-slot sampling` across heterogeneous temperatures, `304 B` cross-backend GPU `seed_spine` per-slot Suffix Automaton + tool-trie seeding, dense `32 <-> 16` `--dflash-tree-nodes auto` hysteresis), resumable `--prefill-layer-groups 8` yielding + `ReadShareLedger`, `--thinking-answer-room`, and zero-spill kernels across Intel Xe2 (`bmg-g31`, `241/241` 0-spill), AMD RDNA 4 (`gfx1201`, `399/399` 0-spill), AMD Strix Halo (`gfx1151`, `406/406` 0-spill), NVIDIA Ampere (`sm_86`, single-GPU and 8-card PP8), and Apple Silicon Metal.
- **`Inkling 2 Mini` (`Vellum`) & `Inkling 2 Small Lean v2` (`Inkwell`)** (`annul_vellum_serve`, `annul_vellum_executor` + `annul_vellum_peer` / `catalyst/mlx/`):
  24-physical / 48-looped (`Inkling 2 Mini`) and 48-layer ragged-MoE `326.81B / 18.85B` active
  (`Inkling 2 Small Lean v2`, `10,053` `IQ2_XXS`/`IQ2_S` experts, SOA `fdot2`/WMMA MoE) hybrid
  ShortConv4 + 1M Global RelPos MoE with **drafter-free SoloSpec** speculative decoding (plus
  optional DSpark Block-8 Markov drafter), `TQ4`/`TQ8` zero-upcode 128-dim FWHT-TurboQuant KV
  (`3.88×` smaller) with **INT4 Tensor Core `TQ4` prefill**, exact load-time combo-pair expert
  packing, prompt-reuse indexing (`--ink-prompt-reuse`), 64-lane elastic scaling, and clean-room
  zero-spill GPU kernels across AMD `gfx1151` (Catalyst-AQL), NVIDIA `sm_86` (zero-shuffle Ampere
  INT4/BF16 Catalyst-CUDA), and Apple Silicon `arm64` (native MSL 3.1 Catalyst-Metal + MLX).
- **`Mistral 5 Nano` (`NemoChonk` 95B-A7B MXFP4 + Built-In MTP)** (`annul_nemochonk_serve`):
  40-block hybrid (`30` 3-Householder Gated Delta Product + `10` DSA Sparse MQA-256 + `3`-stream Wide Residual Hyper-Connections + `512 × 10` Shortcut Latent MXFP4 MoE) plus built-in `blk.40` MTP speculative decoding (depth `1..3`) with zero-replay GDP state rollback, native `gfx1151` `INT8` WMMA (`v_wmma_i32_16x16x16_iu8`), 1-cycle `v_perm_b32` MXFP4 grouped WMMA, Shortcut MoE dual-stream concurrent AQL co-scheduling, and pre-baked AQL rings (`0` register spills, zero ROCm/HIP/HSA linkage).
- **`gpt-oss-120b` & `gpt-oss-20b` Family** (`annul_hearth_serve`):
  Alternating SWA-128 / Global YaRN-RoPE + attention sinks + top-4 MXFP4 MoE (36L × 128E
  and 24L × 32E) with 36/36 zero-spill `gfx1151` HSACO kernels (SOA `Q8_0` hardware
  `sudot4`, `K_TILE=128` 64B-coalesced FP16 `WMMA32`/`WMMA64` with Gate-then-Up reuse,
  4-wave cooperative decode attention, plus 5 gated loop-sidecar kernels), `28 × 128K`
  (`3.67M` tokens) shared `TQ4` Global KV pool on 128 GB Strix Halo UMA (`--kv-quant fp16`
  recommended for 20B), streaming **Harmony** (`analysis` / `commentary` tools / `final`)
  SSE parser with Public Harmony Template Extension (`chat_template_kwargs.model_identity` +
  separate leading `system` / `developer` blocks), concurrency-adaptive `ngram-map-k`
  speculative decoding (`--draft-max 31`), load-time GGUF LoRA merging (`--lora`), and
  gated loop-sidecar inference (`--loop-sidecar`, `--passes`). Compatible out of the box
  with stock `gpt-oss` GGUFs and standard Hugging Face fine-tunes.

## Repository Layers

- **`keel/`** — Core compute & scheduling engine: single/multi-shard GGUF v3 mmap weight
  loaders (Vellum & `gpt-oss-120b` + load-time GGUF LoRA merge), native PCRE2-backed BPE v2
  tokenizer, incremental typed JSON tool-constraint FSM, SIMD-accelerated constrained sampler
  & Leviathan speculative verifier, UMA / discrete-VRAM slab arena, paged SWA + Global KV
  cache with **zero-upcode 4-bit FWHT-TurboQuant (`TQ4`) and 8-bit (`TQ8`) KV compression +
  fused `inv_fwht` prefill epilogue**, E8 lattice / IQ2_S / IQ3_S / MXFP4 dequantizers,
  64-lane elastic scaling, and zero-spill GPU kernels (`catalyst_vellum_kernels.{hip,cu}`,
  `catalyst_hearth_kernels.hip`, `keel/src/metal/metal_*.metal`).
- **`serve/`** — Native HTTP/OpenAI serving frontends (`annul_vellum_serve`, `annul_hearth_serve`,
  `annul_nano_serve`, `annul_vellum_peer`, `annul_vellum_executor`), native HTTP/1.1 edge (`HttpEdge`),
  deterministic prompt renderers & O(N) streaming tool/thinking/Harmony parsers, fenced
  idle-slot LRU prefix cache, multi-owner continuous batching, `/props`, `/slots`,
  `/lora-adapters`, and optional OpenSSL 3.0+ HMAC cache-namespace auth.
- **`catalyst/`** — Hardware substrate adapters:
  - `catalyst/hip/` — AMD Strix Halo (`gfx1151`) Catalyst-AQL (`/dev/kfd`) & ROCm/HIP build flags.
  - `catalyst/mlx/` — Apple Silicon Metal / MLX executor, hybrid prefix-cache snapshot
    rollback, supervisor, and 2-process tape tests.

> **Benchmarks & Silicon Witness:**
> - **`Muse Glimmer 1.5` (`30B` FITQ2-v2 + DFlash-2) across Intel Arc Pro B70 (`bmg-g31`), AMD R9700 (`gfx1201`), AMD Strix Halo (`gfx1151`), 8× NVIDIA RTX 3060 Ti PP8 (`sm_86`), and Apple Silicon (`annul@7e9e5f7`):**
>   [`docs/MUSE-GLIMMER-15-BENCHMARKS.md`](docs/MUSE-GLIMMER-15-BENCHMARKS.md)
>   (Wave 6 / 6.1: `0`-spill across `bmg-g31` `241/241`, `gfx1201` `399/399`, `gfx1151` `406/406`; unified mixed-temperature waves **`+87%`** agg throughput; Intel Arc Pro B70 **`204–207 tok/s`** code / `563.5` C16; AMD R9700 **`180–205 tok/s`** code / `176.9` tool; 8× RTX 3060 Ti PP8 @ `125 W`/card **`120.8/129.6 tok/s`** solo, **`661.0 agg`** @ `C=16` (`121.9 ms` ITL), **`831.8 agg`** @ `C=48` (`20.42` med / `20.20` min per slot); Strix Halo `83–92 tok/s` code + `1M` ctx + Vision).
> - **`Mistral 5 Nano` (`NemoChonk` 95B-A7B MXFP4 + MTP) on AMD Strix Halo Catalyst-AQL (`gfx1151`, 128 GB UMA):**
>   [`docs/MISTRAL5-NANO-CATALYST-AQL-BENCHMARKS.md`](docs/MISTRAL5-NANO-CATALYST-AQL-BENCHMARKS.md)
>   (`0` spills, zero ROCm/HIP/HSA linkage, native `INT8` WMMA + `v_perm_b32` MXFP4 + Shortcut MoE dual-stream AQL: **`964–1,003 tok/s`** `pp512`, **`945–986 tok/s`** `pp2048`, **`33.5–33.8 tok/s`** `M=1` plain, **`36.1–36.8 tok/s`** `tg64` MTP-1/2, **`41–49 tok/s`** coding MTP-3, `max_diff = 1.01e-06` prefill/decode parity).
> - **`gpt-oss-120b` & `gpt-oss-20b` on AMD Strix Halo Catalyst-AQL (`gfx1151`, 128 GB UMA):**
>   [`docs/GPT-OSS-120B-CATALYST-AQL-BENCHMARKS.md`](docs/GPT-OSS-120B-CATALYST-AQL-BENCHMARKS.md)
>   (`36/36` zero-spill HSACO incl. `--loop-sidecar`, `28 × 128K` `3.67M` `TQ4` pool, `50.1 tok/s` `M=1` step, `90.4–93.8 tok/s` warm `C=1`, `427.0 dec_agg` at `C=16`, `565.1 dec_agg` at `C=28`, Harmony SSE tools, `32K` needle recall).
> - **`Inkling 2 Small Lean v2` (`326.81B` / `18.85B`) on AMD Strix Halo Catalyst-AQL (`gfx1151`, 128 GB UMA):**
>   [`docs/STRIX-HALO-INKWELL-V2.md`](docs/STRIX-HALO-INKWELL-V2.md)
>   (`367/367` zero-spill HSACO, SOA `fdot2` `IQ2_XXS`/`IQ2_S` MoE, `4 × 1M` unified `TQ4` pool in `106.7 GiB` UMA, `C1` `18.2–21.8 tok/s`, lockstepped `C4` `36.4–37.9 dec agg`, `492,568`-tok `ctx500k` needle recall @ `213.9 tok/s` prefill).
> - **`Inkling 2 Mini` / `Vellum v3` on AMD Strix Halo Catalyst-AQL (`gfx1151`, 128 GB UMA):**
>   [`docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md`](docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md)
>   (Wave 1–6 `annul_vellum_serve`: `28 × 1M` lanes sharing an `8M` `TQ4` pool, `0` spills; **`3,075 tok/s`** `32.9k` cold prefill (`10.70 s`), `C=1` `44.4 tok/s` writer / `82.8–89.6 tok/s` 3-turn `33k` witness / `149.1 tok/s` exact edits, `C=8` `148.2` agg, `C=16` **`220.2` agg**, **`C=28` `283.1` agg (`297.7` decode, `10.11/slot`)**, `C=28` SoloSpec **`241.7` agg**).
> - **`Inkling 2 Mini` / `Vellum` on NVIDIA RTX 3090 Catalyst-CUDA (`sm_86`, 24 GB GDDR6X):**
>   [`docs/RTX-3090-CATALYST-CUDA-BENCHMARKS.md`](docs/RTX-3090-CATALYST-CUDA-BENCHMARKS.md)
>   (Zero-shuffle Ampere INT4/BF16 `annul_vellum_serve`, zero `libcudart`/`libcublas`, `0` spills, `8` lanes shared `TQ4` pool + SoloSpec: **`3,929 tok/s`** cold `30k` prefill (`29,063` tok in **`7.40 s`**, **`+74.4%`**), exact `30.5k` cold needle recall, live HTTP+SSE `C=1` **`72.9–80.3 tok/s`**, `C=4` **`133.3` agg**, **`C=8` `247.2` agg tok/s**).
> - **Leaned `Inkling 2 Small` (`Inkwell v2`, 326.8B / 18.85B active, 96.74 GB) on Apple Silicon Catalyst-Metal (`arm64` M3 Ultra, 256 GiB UMA):**
>   [`docs/APPLE-SILICON-CATALYST-METAL-INKWELL-V2.md`](docs/APPLE-SILICON-CATALYST-METAL-INKWELL-V2.md)
>   (`97/97` native MSL 3.1 kernels, zero Xcode/llama/ggml/MLX, `8 × 1M` lanes sharing a `4M` unified `TQ4` KV pool in `142.5 GiB` wired, `32.38 tok/s` `C=1`, `16.34/lane` `C=4`, **`10.54/lane` (`84.36` agg) `C=8`**, `80.6×` signed prefix-cache warmth).
>
> **Sibling Repository:** Standalone Apache-2.0 Cerebras CSL kernels live separately in
> [`Kith-Precision-Services/annul-cerebras`](https://github.com/Kith-Precision-Services/annul-cerebras).

## Quickstart

### 1. Build Core, `annul_hearth_serve` & Full CTest Suite (CPU / Host, Linux or macOS)

The build needs CMake, a C++20 compiler and the PCRE2 headers (`pcre2-devel` on Fedora, `libpcre2-dev` on Debian and
Ubuntu, `pcre2` in Homebrew).

**Fast check (~15–30 s on a 2-core machine — smallest target that proves Annul builds and runs):**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DANNUL_BUILD_TESTS=ON
cmake --build build --target annul_dory2_prefix_batch_test -j
./build/annul_dory2_prefix_batch_test
```

*(If you only want a server binary and no tests, pass `-DANNUL_BUILD_TESTS=OFF` and `--target annul_muse_serve` or `--target annul_dory2_serve` with your GPU backend flag below.)*

**Full host test suite (all targets):**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DANNUL_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2. `gpt-oss-120b` on AMD Strix Halo (Clean-Room Catalyst-AQL `gfx1151`, Zero ROCm/HIP/HSA)

```sh
# 1. Compile the 31-kernel gfx1151 HSACO offline (0 register spills)
clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
  -O3 -std=c++20 -ffast-math -I keel/include \
  keel/src/catalyst_hearth_kernels.hip -o catalyst_hearth_gfx1151.hsaco

# 2. Build annul_hearth_serve with Catalyst-AQL + native host AVX2
cmake -S . -B build-hearth \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-march=native" \
  -DANNUL_BACKEND_CATALYST_AQL=ON \
  -DANNUL_BUILD_HEARTH_SERVE=ON
cmake --build build-hearth --target annul_hearth_serve -j

# 3. Serve a stock gpt-oss-120b GGUF or Hugging Face fine-tune (28x128K TQ4 pool)
./build-hearth/annul_hearth_serve \
  --model /path/to/gpt-oss-120b-mxfp4-00001-of-00003.gguf \
  --hsaco ./catalyst_hearth_gfx1151.hsaco \
  --port 8081 --slots 28 --ctx 131072 --kv-quant tq4 --kv-pool-tokens 3670016 \
  --speculative ngram-map-k --draft-max 31
```

### 3. `Inkling 2 Mini` (`Vellum v3`) & `Inkling 2 Small Lean v2` on AMD Strix Halo (Catalyst-AQL `gfx1151`)

```sh
# 1. Compile the gfx1151 HSACO offline (0 register spills) & build Catalyst-AQL
hipcc --genco --offload-arch=gfx1151 -O3 -std=c++20 -DVELLUM_DEVICE_KERNELS_ONLY=1 \
  -I keel/include keel/src/catalyst_vellum_kernels.hip -o vellum_gfx1151.hsaco
cmake -S . -B build-aql -DCMAKE_BUILD_TYPE=Release -DANNUL_BACKEND_CATALYST_AQL=ON
cmake --build build-aql --target annul_vellum_serve annul_vellum_executor annul_vellum_peer -j

# 2. Serve Vellum v3 / Inkling 2 Mini (28x1M lanes, 8M TQ4 pool, drafter-free SoloSpec)
./build-aql/annul_vellum_serve \
  --model /path/to/Vellum-v3-house-IQ2_M.gguf \
  --hsaco ./vellum_gfx1151.hsaco \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-block 6 --solospec-verify 5 --solospec-max-batch 4 \
  --ink-prompt-reuse --kv-quant tq4 --kv-pool-tokens 8388608 \
  --slots 28 --ctx 1048576 --prefill-chunk 1024 \
  --host 127.0.0.1 --port 8080

# 3. Serve Inkling 2 Small Lean v2 (4x1M lanes, 1M TQ4 pool)
./build-aql/annul_vellum_serve \
  --model /path/to/Inkling-2-Small-Lean-v2-IQ2_XXS-IQ2_S.gguf \
  --hsaco ./vellum_gfx1151.hsaco \
  --kv-quant tq4 --kv-pool-tokens 1048576 --slots 4 --ctx 1048576 \
  --host 127.0.0.1 --port 8080
```

### 4. NVIDIA GPUs (Clean-Room Catalyst-CUDA `sm_80` / `sm_86` / `sm_89` / `sm_120`, Zero `libcudart`/`libcublas`)

**Option A — `Muse Glimmer 1.5` (30B FITQ2) on a single 8–24 GB NVIDIA GPU (`sm_80` A100, `sm_86` RTX 30xx, `sm_89` RTX 40xx / L4):**

```sh
# 1. Download a pre-built .cubin for your card (or compile from source below):
#    https://github.com/Kith-Precision-Services/annul/releases/tag/muse-cuda-cubins-v1
curl -fLO https://github.com/Kith-Precision-Services/annul/releases/download/muse-cuda-cubins-v1/muse_sm86.cubin
curl -fLO https://github.com/Kith-Precision-Services/annul/releases/download/muse-cuda-cubins-v1/SHA256SUMS
sha256sum --ignore-missing -c SHA256SUMS

# (Or compile from source with nvcc — takes ~5-20 min depending on CPU cores:)
# nvcc -cubin -arch=sm_86 -O3 -std=c++20 --expt-relaxed-constexpr \
#   -I keel/include -I keel/src keel/src/catalyst_muse_kernels.cu -o muse_sm86.cubin

# 2. Build annul_muse_serve (zero libcudart/libcublas; only dlopens libcuda.so.1 at run time)
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_CUDA=ON \
  -DANNUL_BUILD_TESTS=OFF
cmake --build build-cuda --target annul_muse_serve -j

# 3. Serve a FITQ2 GGUF from nbKPS/Muse-Glimmer-1.5-30B-FITQ2-GGUF (example: 16-24 GB card, 4.01 bpw)
./build-cuda/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B-FITQ2-GGUF \
  --cubin ./muse_sm86.cubin \
  --gguf /path/to/Muse-Glimmer-1.5-30B-FITQ2-4.01bpw.gguf \
  --kv-quant tq4 --kv-blendq swa-f16,full-k=tq8 --prefill-iu4 --elastic-kv --graphs \
  --slots 8 --ctx 131072 \
  --serve --host 127.0.0.1 --port 8146 --alias muse-glimmer-1.5
```

*(Swap `muse_sm86.cubin` for `muse_sm80.cubin` on A100 or `muse_sm89.cubin` on RTX 40xx / L4. On an 8 GB card, use `Muse-Glimmer-1.5-30B-FITQ2-2.15bpw.gguf` with `--embed-offload host`. See [`docs/MUSE-GLIMMER-15-BENCHMARKS.md`](docs/MUSE-GLIMMER-15-BENCHMARKS.md) for DFlash-2 speculative decoding and multi-GPU PP8 flags.)*

**Option B — `Vellum` / `Inkling 2 Mini` on NVIDIA Ampere RTX 3090 (`sm_86`, 24 GB GDDR6X):**

```sh
# 1. Compile the sm_86 CUBIN (zero-shuffle Ampere INT4/BF16 MMA, 0 local spills)
nvcc -cubin -arch=sm_86 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr \
  -I keel/include keel/src/catalyst_vellum_kernels.cu -o vellum_sm86.cubin

# 2. Build the zero-cudart/zero-cublas Catalyst-CUDA server
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_CUDA=ON \
  -DANNUL_BUILD_TESTS=OFF
cmake --build build-cuda --target annul_vellum_serve annul_vellum_executor annul_vellum_peer -j

# 3. Serve Vellum / Inkling 2 Mini on 24 GB GDDR6X (8 lanes, shared TQ4 pool, drafter-free SoloSpec)
./build-cuda/annul_vellum_serve \
  --model /path/to/Vellum-v3-house-IQ2_M.gguf \
  --cubin ./vellum_sm86.cubin \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-block 8 --solospec-verify 6 --solospec-max-batch 4 \
  --ink-prompt-reuse --kv-quant tq4 --kv-pool-tokens 0 \
  --slots 8 --ctx 1048576 --prefill-chunk 1024 \
  --host 127.0.0.1 --port 8080
```

### 5. Apple Silicon (`arm64` Clean-Room Catalyst-Metal — Zero Xcode / llama / ggml / MLX)

```sh
cmake -S . -B build-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_METAL=ON \
  -DANNUL_BUILD_TESTS=ON
cmake --build build-metal -j
ctest --test-dir build-metal --output-on-failure
```

See [`docs/APPLE-SILICON-CATALYST-METAL-INKWELL-V2.md`](docs/APPLE-SILICON-CATALYST-METAL-INKWELL-V2.md)
for the full `8 × 1M` (`4M` unified `TQ4` pool) Inkwell v2 serving guide and live M3 Ultra benchmarks.

### 6. Apple Silicon (macOS `arm64` + MLX)

```sh
cmake -S . -B build-mlx -DCMAKE_BUILD_TYPE=Release -DANNUL_BACKEND_MLX=ON
cmake --build build-mlx --target annul_vellum_peer -j
# In a Python environment, 3.11 or later. inkling2_loop comes with this pull request of mlx-lm:
pip install -U "mlx>=0.32.2" "git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head"
python3 catalyst/mlx/annul_vellum_mlx_serve.py \
  --peer-bin build-mlx/annul_vellum_peer \
  --model-dir /path/to/mlx-model-dir \
  --port 8080
```

It serves `/v1/chat/completions` (streaming, tools), `/completion`, `/v1/models`, `/props`, `/slots`, `/tokenize` and
`/health` on two lanes; `--lanes` takes up to eight. There is no queue: a call that finds all lanes busy gets a 503.
Prompts may hold 32,768 tokens and answers 4,096 (`--prompt-budget`, `--draw-budget`).

A conversation is kept on its lane and its next turn goes on from there. Several people or agents on one server each send
their own name in `"scope_key"`, so that nobody continues another's; `"cache_prompt": false` keeps nothing of a call, and
`"cache_ttl_s": 1800` lets what it leaves behind be gone on from for half an hour after its answer instead of 29 hours.

### 7. `Mistral 5 Nano` (`NemoChonk` 95B-A7B MoE + Vision + Built-In MTP) on AMD Strix Halo (Catalyst-AQL `gfx1151`)

```sh
# 1. Compile the zero-spill gfx1151 HSACO offline (Clang AMDGPU LLVM backend)
clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
  -O3 -std=c++20 --rocm-path=/opt/rocm -I keel/include \
  keel/src/catalyst_nemochonk_kernels.hip -o nemochonk_gfx1151.hsaco

# 2. Build annul_nemochonk_serve and unit tests (zero ROCm/HIP/HSA host linkage)
cmake -S . -B build-aql -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON -DANNUL_BUILD_TESTS=ON
cmake --build build-aql --target annul_nemochonk_serve annul_nemochonk_engine_test annul_turboquant_kv_test annul_vellum_solospec_test -j

# 3. Verify the GPU unit suite and the server self-test
ANNUL_NEMOCHONK_TEST_HSACO=./nemochonk_gfx1151.hsaco ./build-aql/annul_nemochonk_engine_test
./build-aql/annul_nemochonk_serve --self-test

# 4. Serve the OpenAI-compatible HTTP API with TQ4 elastic KV and the built-in MTP drafter
./build-aql/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview.gguf \
  --hsaco ./nemochonk_gfx1151.hsaco \
  --slots 32 --ctx 1048576 --elastic-kv --kv-quant tq4 \
  --ink-prompt-reuse --min-slot-tps 10.0 \
  --serve --port 8145 --mtp-depth 3
```

Add `--vision-model /path/to/nemochonk_vision.safetensors` to accept images, and
`--mtp-override /path/to/blk40_mtp_override.safetensors` with
`--mtp-draft-vocab /path/to/nemochonk_d2t.safetensors` to serve a further-trained `blk.40`
multi-token-prediction block and its draft-vocabulary map.

`ldd build-aql/annul_nemochonk_serve` links only `libpcre2-8`, `libstdc++`, `libm`, `libgcc_s`
and `libc` — no ROCm, HIP, HSA or Vulkan runtime. Building the HSACO offline still needs a
ROCm Clang.

For Apple Silicon, build with `-DANNUL_BACKEND_CATALYST_METAL=ON` instead and set
`ANNUL_CATALYST_METAL_DIR=/path/to/keel/src/metal` when serving.

See [`docs/MISTRAL5-NANO-CATALYST-AQL-BENCHMARKS.md`](docs/MISTRAL5-NANO-CATALYST-AQL-BENCHMARKS.md)
for the full witness: kernel architecture, measured `gfx1151` and `M3 Ultra` benchmarks, and the
complete build and run commands these lines are copied from.

### 8. `Dory 2.0 4B` / `Tetractys v4` (`Dory2ForCausalLM` + Biweave Multimodal) Across Apple Silicon Metal, Intel Xe2, AMD RDNA 4, AMD Strix Halo & NVIDIA Ampere (`annul_dory2_serve`)

Supports stock BF16 safetensors (`--model`), per-tensor FP32 directories (`--weights-f32-dir`), and native Higher-Chain `FITQ2` (`T5p5` + `Q8_0` + optional DNA Helix) GGUF files (`--gguf`), with zero third-party GPU/ML runtime linkage (`ldd` links only `libpcre2-8`, `libstdc++`, `libm`, `libgcc_s`, and `libc`). When Biweave vision/audio trunks are passed, grounded visual/audio determinists, auto-ROI crop, sibling `ced-tiny/` audio-event tagging, sibling `config.json` `default_temps`, and zero-token Palomar decision helpers activate automatically (every helper supports an explicit `--no-*` opt-out).

**Apple Silicon (`arm64`, Catalyst-Metal — M-series Macs):**
```sh
# 1. Build annul_dory2_serve (Catalyst-Metal, zero external runtimes)
cmake -S . -B build-dory2-metal -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_METAL=ON -DANNUL_BUILD_TESTS=OFF
cmake --build build-dory2-metal --target annul_dory2_serve -j

# 2. Serve a FITQ2 GGUF (add --biweave-* flags to attach Biweave Lean eyes + ears)
./build-dory2-metal/annul_dory2_serve \
  --device metal \
  --gguf /path/to/Tetractys-v4-Loomed-FITQ2-6.00bpw.gguf \
  --tokenizer /path/to/tokenizer.json \
  --elastic-kv --kv-quant tq8 --self-spec \
  --loops 4 --ctx 131072 --max-request-tokens 32768 --slots 8 \
  --biweave-vision-trunk /path/to/Biweave-Lean/biweave_qwen4_vision_trunk_q8_0.gguf \
  --biweave-vision-proj /path/to/Biweave-Lean/projectors/tetractys-v4/tetractys_v4_biweave_vision_proj_v2_k4_stageB_step1600_2.1542.safetensors \
  --biweave-audio-trunk /path/to/Biweave-Lean/biweave_qwen3_audio_trunk_q8_0.gguf \
  --biweave-audio-proj /path/to/Biweave-Lean/projectors/tetractys-v4/biweave_dory2_audio_proj_600h.safetensors \
  --serve --host 127.0.0.1 --port 8190
```
*(Omit the four `--biweave-*` lines for text-only serving; `ced-tiny/` beside the Biweave kit and `config.json` beside the GGUF are picked up automatically.)*

**Zero-generated-token structured decisions (`/v1/systemone` default, `/v1/decisions` beside it):**
```sh
# Default standard endpoint: POST /v1/systemone (supports criteria descriptions + worked examples + media[])
curl -s http://127.0.0.1:8190/v1/systemone -H 'content-type: application/json' -d '{
  "model": "dory2-4b",
  "state": "Canary p99 latency rose from 250 ms to 272 ms across 50,000 requests.",
  "questions": {
    "decision": {
      "type": "choice",
      "instructions": "Choose the rollout action.",
      "criteria": {
        "promote": {"what": "Latency and errors within threshold", "examples": ["p99 steady at 250 ms"]},
        "bake": {"what": "p99 latency increase > 8% with clean errors", "examples": ["p99 up 9%, 0 errors"]},
        "rollback": {"what": "Error rate regression >= 0.15 pp", "examples": ["errors doubled"]}
      }
    }
  }
}'

# OpenAI Decisions format: POST /v1/decisions
curl -s http://127.0.0.1:8190/v1/decisions -H 'content-type: application/json' -d '{
  "model": "dory2-4b",
  "input": "Canary p99 latency rose from 250 ms to 272 ms across 50,000 requests.",
  "questions": [{
    "name": "decision",
    "type": "choice",
    "instructions": "Choose the rollout action.",
    "choices": [
      {"value": "promote", "description": "Latency and errors within threshold"},
      {"value": "bake", "description": "p99 latency increase > 8% with clean errors"},
      {"value": "rollback", "description": "Error rate regression >= 0.15 pp"}
    ]
  }]
}'
```

**Intel Arc Pro B70 (`bmg-g31`, Catalyst-ZE, `35/35` `grf=128` 0-spill):**
```sh
# 1. Compile and spill-audit the bmg-g31 Zebin offline (requires ocloc)
python3 tools/ze_compile_audit.py --compile \
  --file keel/src/ze/dory2_bmg_g31.cl --device bmg-g31 \
  --output dory2_bmg_g31.zebin \
  --require-simd 16 --max-total-spill-bytes 0 --max-kernel-spill-bytes 0

# 2. Build annul_dory2_serve (Catalyst-ZE)
cmake -S . -B build-dory2-ze -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_ZE=ON -DANNUL_BUILD_TESTS=OFF
cmake --build build-dory2-ze --target annul_dory2_serve -j

# 3. Serve a FITQ2 GGUF (3.02 GiB weights+base; ~3.9 GiB with 2x8K slots)
./build-dory2-ze/annul_dory2_serve \
  --zebin ./dory2_bmg_g31.zebin \
  --gguf /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-FITQ2-6.00bpw.gguf \
  --tokenizer /path/to/tokenizer.json \
  --loops 4 --ctx 8192 --slots 2 --max-vram-mib 4500 \
  --serve --host 127.0.0.1 --port 8190
```
*(Pass `--ze-pci-bdf <bdf>` on multi-card Intel systems to pin a specific card.)*

**AMD Strix Halo (`gfx1151`) & AMD Radeon AI PRO R9700 (`gfx1201`, Catalyst-AQL, `33/33` 0-spill):**
```sh
# 1. Compile the gfx1151 or gfx1201 HSACO offline (Clang AMDGPU LLVM backend)
clang++ -x hip --offload-device-only --no-gpu-bundle-output \
  --offload-arch=gfx1151 -O3 -std=c++20 --rocm-path=/opt/rocm \
  -DANNUL_HAS_CATALYST_AQL=1 -I keel/include -I keel/src \
  keel/src/catalyst_dory2_aql_kernels.hip -o dory2_gfx1151.hsaco

# 2. Build annul_dory2_serve (Catalyst-AQL)
cmake -S . -B build-dory2-aql -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON -DANNUL_BUILD_TESTS=OFF
cmake --build build-dory2-aql --target annul_dory2_serve -j

# 3. Serve a FITQ2 GGUF (2.76 GiB GPU weights, up to 128K context on Strix Halo)
./build-dory2-aql/annul_dory2_serve \
  --hsaco ./dory2_gfx1151.hsaco \
  --gguf /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-FITQ2-6.00bpw.gguf \
  --tokenizer /path/to/tokenizer.json \
  --loops 4 --ctx 131072 --max-vram-mib 24576 \
  --serve --host 127.0.0.1 --port 8190
```
*(Replace `gfx1151` with `gfx1201` for AMD RDNA 4 GPUs; pass `--device-ordinal <N>` to pick a GPU.)*

**NVIDIA Ampere (`sm_80` / `sm_86`, Catalyst-CUDA, `29/29` 0-spill):**
```sh
# 1. Compile the sm_80 CUBIN (Ampere INT8/BF16 Tensor Core MMA, 0 spills)
nvcc -O3 -std=c++20 --expt-relaxed-constexpr -arch=sm_80 --cubin \
  -I keel/include -I keel/src \
  keel/src/catalyst_dory2_kernels.cu -o dory2_sm80.cubin

# 2. Build annul_dory2_serve (Catalyst-CUDA, zero libcudart/libcublas)
cmake -S . -B build-dory2-cuda -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_CUDA=ON -DANNUL_BUILD_TESTS=OFF
cmake --build build-dory2-cuda --target annul_dory2_serve -j

# 3. Serve a FITQ2 GGUF
./build-dory2-cuda/annul_dory2_serve \
  --cubin ./dory2_sm80.cubin \
  --gguf /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-FITQ2-6.00bpw.gguf \
  --tokenizer /path/to/tokenizer.json \
  --loops 4 --ctx 32768 --max-vram-mib 9000 \
  --serve --host 127.0.0.1 --port 8190
```

## Licensing, CI Hygiene & Sponsorship

Annul is licensed under the **Apache License, Version 2.0** (see `LICENSE` and `NOTICE`).
Run the automated 4-gate release hygiene check at any time:

```sh
python3 tools/ci/apache_hygiene_check.py --full-tree
```

If Annul helps your team, you can sponsor open-source development at
[GitHub Sponsors — Kith Precision Services](https://github.com/sponsors/Kith-Precision-Services).
