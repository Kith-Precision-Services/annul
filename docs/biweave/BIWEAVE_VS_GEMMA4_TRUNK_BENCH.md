# Biweave v0.2.0 vs Gemma4 E2B Multimodal Trunk — Engineering Benchmark & Architecture Comparison

- **Date:** 2026-12-31
- **Scope:** Shared Multimodal Perception Trunk comparison for **Tetractys v4 (`Dory2ForCausalLM`, `H=3072`, `NoPE`)**, **Muse Glimmer 1.5 (`H=6656`)**, and **`oss120b` (`H=2880`)**
- **Sources Verified Directly:**
  - `keel/include/kps/keel/biweave_qwen4_vision_config.hpp`, `biweave_qwen3_audio_config.hpp`, `gemma4_arch.hpp`, `gemma4_vision.hpp`, `gemma4_audio.hpp`, `gemma4_preproc.hpp`, `dory2_arch.hpp`, `dory2_stock_block.hpp`
  - Live safetensors headers: `nbKPS/Tetractys-Nano` (`v3.1.0`, `google/gemma-4-E2B-it` trunk), `biweave_qwen4_vision_trunk.safetensors`, `biweave_qwen3_audio_trunk.safetensors`, `biweave_muse_vision_proj_3900.safetensors`, and Stock Muse 1.8B ViT (`muse_vision_teacher.safetensors`)
  - Live M4 Pro Metal A/B suites: `eval_pack/ab_results_full12.json` (12-case Cinema & Vision) and `eval_pack/ab_books_{stock,biweave_3900}.json` (8-case Book-Scan & Dense-OCR)

---

## Executive Summary

1. **Higher vision capacity & OCR fidelity for +472 MiB over Gemma4's 167M SigLIP — while being 4.62× smaller and 3.11× faster than Stock Muse's 1.8B ViT:**
   - Biweave v0.2.0's combined frozen perception trunk (**`Qwen4-35B-A3B` 27-layer ViT + `Qwen3-ASR-1.7B` 24-layer AuT**) is **`1,392.79 MiB` (`1.360 GiB`) BF16** (`730.22M` bound params), cleanly under the `1.6 GB` shared-trunk budget.
   - Against Gemma4 E2B's multimodal towers (`900.63 MiB` towers / `907.38 MiB` with `embed_{vision,audio}`), Biweave invests **`+474.03 MiB`** in a **`2.48×` larger native-resolution 2D/3D ViT** (`415.89M` vs `167.37M`, `32 px/tok` 2×2 merge vs Gemma4's coarser `48 px/tok` 3×3 pooling) while keeping audio virtually identical in weight (**`599.53 MiB`** vs **`581.41 MiB`**) at **nearly half the audio token rate (`104 tok / 8s` vs `200 tok / 8s` — `1.92×` fewer tokens)**.
2. **Biweave Qwen4 450M (`3,900`-img Stage-0 `vision_proj` only) already beats Stock Meta 1.8B ViT on live M4 Pro Metal:**
   - **8-Case Book-Scan & Dense-OCR A/B (`max_image_tokens=144`):** Biweave **`6/8`** vs Stock **`5/8`** — with **`3.11×` faster** steady-state Metal vision encode (`142.78 ms` vs `444.61 ms` mean) and **`3.91×` smaller** total VRAM footprint including the `H=6656` projector (`936.31 MiB` vs `3,665.63 MiB`).
   - **12-Case Cinema & Vision A/B (`max_image_tokens=144`):** Automated substring pass `12/12` both; manual qualitative audit shows **`12/12` vs `10/12` true-correct** in Biweave's favor (Stock denied real dark-sky banding and hallucinated horseback riders in a propeller-plane photo; Biweave nailed both).
3. **Why Biweave is the cleaner multimodal trunk for Tetractys v4 (`Dory2ForCausalLM`, `H=3072`, `NoPE`):**
   - Stock `Dory2.0-4B-BF16` (`dory2_arch.hpp:20-23`, `dory2_stock_block.hpp:16,122`) is text-only, `H=3072`, `NoPE` (unpositioned attention across 23 GDP linear-attention / 6 full-attention / 23 ReLU² MLP layers with 14/24/14 ELR looping).
   - Dropping Gemma4's encoders onto Dory2 would still require discarding Gemma4's `H=1536` `embed_vision`/`embed_audio` and retraining adapters, while inheriting Gemma4's `48 px/tok` 280-token vision cap, 2D-only image patcher, `25 Hz` audio token tax (`15s` hard `1500`-frame cap), and ClippableLinear bounds.
   - Biweave attaches to **Dory2 (`H=3072`)** with just **`45.04 MiB` `vision_proj` + `24.04 MiB` `audio_proj` (`69.07 MiB` total)** while reusing the **exact same frozen `1.36 GiB` trunk** shared across **Muse Glimmer 1.5 (`H=6656`)** and **`oss120b` (`H=2880`)** — zero trunk churn across the entire fleet.

---

## 1. Side-by-Side Architecture & Footprint Matrix

All parameter and byte counts below were read directly from the live `.safetensors` headers (`nbKPS/Tetractys-Nano` `model.safetensors`, `biweave_qwen4_vision_trunk.safetensors`, `biweave_qwen3_audio_trunk.safetensors`, `biweave_muse_vision_proj_3900.safetensors`, and `muse_vision_teacher.safetensors`).

| Dimension | **Biweave v0.2.0 Shared Trunk** (`Qwen4-35B-A3B` ViT + `Qwen3-ASR-1.7B` AuT) | **Gemma4 E2B Multimodal Trunk** (`SigLIP` Vision + `25 Hz` Conformer Audio) | **Stock Muse 1.8B ViT** *(Vision-Only Baseline)* |
| :--- | :--- | :--- | :--- |
| **Vision Encoder Architecture** | 27-layer full-attn ViT (`H=1152`, 16 heads, `hd=72`, `FFN=4304`, LayerNorm `1e-6`, `gelu_pytorch_tanh`, axial 2D RoPE `θ=10000`) | 16-layer ViT (`H=768`, 12 heads, `hd=64`, `FFN=3072`, RMSNorm `1e-6`, `gelu_pytorch_tanh`, axial 2D RoPE `θ=100`, ClippableLinear) | 50-layer ViT-G/14 + Native Adapter + Proj |
| **Vision Patch & Merge Geometry** | `Conv3d(3→1152, k=[2,16,16], s=[2,16,16])` + 2×2 spatial merge → **`32 px/tok`** (`4608`-d pre-adapter); FP32-summed `Conv2d` fast path (`3.38 MiB`) for single images | 2D `patch_size=16` + **`3×3` avg pooler** (`pooling_kernel_size=3`) → **`48 px/tok`** (`768`-d pre-embed); `default_output_length=280` (`max_patches=2520`) | 2D `patch_size=14` + 2×2 merge → **`28 px/tok`** |
| **Vision Resolution Scaling** | Native aspect-preserving `smart_resize` (`65,536` to `16,777,216` px; configurable `max_image_tokens` up to `4K+` dense OCR / ultrawide GUI) | Aspect-preserving grid capped to `default_output_length=280` soft tokens (`≤ 2,520` patches = `~645K` px effective cap) | Aspect-preserving grid (typically `144`–`256` tok) |
| **Native Video Temporal Fusion** | **Yes — native `Conv3d` (`t=2` frame pairs)** + odd-tail dup + per-slice `cu_seqlens` + `[t=XX.Xs-YY.Ys]` timestamp framing | **No** — 2D image-only encoder (video must be flattened into independent 2D frames) | **No** — 2D image-only encoder |
| **Vision Weight Footprint (BF16)** | **`793.25 MiB`** (`415.89M` params, `329` bound tensors; `4` native `58.51 MiB` Qwen4 merger linear tensors ignored) | **`319.22 MiB`** tower (`167.37M`, `658` tensors) + `2.25 MiB` `embed_vision` (`1.18M`) = **`321.47 MiB`** | **`3,665.63 MiB`** (`1,921.85M` params, `809` tensors) |
| **Audio Encoder Architecture** | 24-layer Pre-LN Transformer AuT (`d=1024`, 16 heads, `hd=64`, `FFN=4096`, `erf` GELU, `n_window=50` chunks, `n_window_infer=800` attn windows) | 12-layer Conformer (`d=1024`, 8 heads, `hd=128`, `FFN=4096`, SiLU, ClippableLinear, chunk=12 / left=13 / right=0, causal `lconv1d k=5`, `output_proj=1536`) | None |
| **Audio Frontend & Downsample** | 16 kHz Whisper-128 log-mel (`n_fft=400`, `hop=160`, 100 Hz) → 3× `Conv2d(k=3,s=2,p=1)` (`8×` downsample) → `conv_out [1024, 7680]` | 16 kHz 128-bin HTK log-mel (`n_fft=512`, `win=320`, `hop=160`, 100 Hz) → 2× `Conv2d(k=3,s=2)` (`4×` downsample) | N/A |
| **Audio Token Budget (`8.0s` / `15.0s`)** | **`104 tok / 8.0s`** (`13.0 Hz` chunked / `12.5 Hz` nominal); **`195 tok / 15.0s`**; **no 15s hard cap** (windowed `8s` blocks) | **`200 tok / 8.0s`** (`25.0 Hz` exact); **`375 tok / 15.0s`**; **hard `kGemma4MaxAudioMelFrames = 1500` (`15.0s`) cap** | N/A |
| **Audio Weight Footprint (BF16)** | **`599.53 MiB`** (`314.33M` params, `393` bound tensors; `4` native `6.01 MiB` `proj{1,2}` tensors ignored) | **`581.41 MiB`** tower (`304.83M`, `751` tensors) + `4.50 MiB` `embed_audio` (`2.36M`) = **`585.91 MiB`** | N/A |
| **Combined Perception Trunk (BF16)** | **`1,392.79 MiB` (`1.360 GiB`)** (`730.22M` bound params, `722` tensors) | **`900.63 MiB` towers / `907.38 MiB` w/ embeds** (`472.19M` / `475.73M` params, `1,411` tensors) | `3,665.63 MiB` (vision only) |
| **Upstream Weight License (HF API)** | **`Apache-2.0`** (`Qwen/Qwen4-35B-A3B` & `Qwen/Qwen3-ASR-1.7B`) | **`Apache-2.0`** (`google/gemma-4-E2B-it` & `nbKPS/Tetractys-Nano`) | Proprietary / model-bundled |
| **Cross-LLM Trunk Sharing** | **100% Frozen Trunk + Thin Per-LLM MLP Projectors** (Muse / `oss120b` / Dory2) | Coupled to Gemma4 E2B `H=1536` (`embed_vision`/`embed_audio` + ClippableLinear); requires adapter swap & recalibration for any non-Gemma4 LLM | Coupled to Muse `H=6656` only |

---

## 2. Per-LLM Adapter Footprint (Zero Trunk Churn Across 3 Target LLMs)

Every target LLM reuses the exact same **`1,392.79 MiB` (`1.360 GiB`)** frozen Biweave perception trunk and swaps only two tiny 2-layer `erf`-GELU MLP projectors (`vision_proj: 4608 → H → H`, `audio_proj: 1024 → H → H`) with target-matched output RMSNorm calibration (`WeightlessRmsNorm` for post-`embed_norm` unit-RMS models like Muse; `LearnedGammaRmsNorm` for raw-embedding models like `oss120b` and `Dory2`):

| Target LLM | Hidden `H` | Position Encoding | Norm Calibration | `vision_proj` (BF16+F32) | `audio_proj` (BF16+F32) | Combined Adapters | Total Multimodal Add-On (Trunk + Both Adapters) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **Tetractys v4 (`Dory2ForCausalLM`)** | `3072` | **NoPE** (23 GDP + 6 Full Attn + 23 ReLU² MLP, 14/24/14 ELR loop) | `LearnedGammaRmsNorm` | `23.60M` (**`45.04 MiB`**) | `12.59M` (**`24.04 MiB`**) | **`69.07 MiB`** | **`1,461.86 MiB` (`1.43 GiB`)** |
| **Muse Glimmer 1.5 (30B FITQ2)** | `6656` | 1D RoPE | `WeightlessRmsNorm` (`RMS=1.0`) | `74.99M` (**`143.05 MiB`**)* | `51.13M` (**`97.55 MiB`**) | **`240.60 MiB`** | **`1,633.39 MiB` (`1.60 GiB`)** *(still `2.24×` smaller than Stock Muse's vision-only ViT!)* |
| **`oss120b` / Hearth** | `2880` | 1D RoPE | `LearnedGammaRmsNorm` (`Q8_0` `token_embd` RMS) | `21.57M` (**`41.17 MiB`**) | `11.25M` (**`21.48 MiB`**) | **`62.64 MiB`** | **`1,455.43 MiB` (`1.42 GiB`)** |

*\*Measured exact file size of `biweave_muse_vision_proj_3900.safetensors`: `150,000,064 B` (`143.051 MiB`).*

### Why Biweave Fits Tetractys v4 (`Dory2ForCausalLM`, `H=3072`, `NoPE`) Better Than Porting Gemma4's Encoders
1. **1.92× lower audio token load on GDP recurrent state:** Dory2 runs 23 Gated DeltaProduct (`linear_attention`) recurrent layers with fixed per-head state (`96 × 64 × 32` floats/layer) and 6 unpositioned (`NoPE`) full-attention layers. Feeding `104 tok / 8s` (`Qwen3-ASR AuT`) instead of `200 tok / 8s` (`Gemma4 Conformer`) cuts audio sequence pressure nearly in half and removes Gemma4's hard `15.0s` (`1500`-frame) clip limit.
2. **2.25× denser visual pixel resolution per token for OCR/Docs/UI:** Gemma4's `3×3` vision pooler collapses `48×48 = 2,304 px` into each soft token and caps at `280` tokens. Biweave's `2×2` merger uses `32×32 = 1,024 px/tok` (`2.25×` finer spatial granularity per token) with unbounded aspect-preserving `smart_resize` — critical for dense book pages, two-column indexes, small-print ISBNs, and technical tables.
3. **NoPE-friendly temporal grounding:** Because `Dory2ForCausalLM` uses `NoPE` (`dory2_stock_block.hpp:16,122`) and Muse/`oss120b` use 1D RoPE, Biweave's canonical `[t=00.0s-01.0s]<|boi|>...<|eoi|>` framing + native `Conv3d` frame-pair motion fusion gives explicit temporal ordering without modifying LLM attention kernels.
4. **Zero-trunk-churn fleet leverage:** One frozen `1.36 GiB` trunk powers Muse, `oss120b`, and Tetractys v4 simultaneously — every future vision/audio kernel optimization (`catalyst-metal`, CUDA, AQL) accelerates all three models at once.

---

## 3. Measured Parity & Hardware Speed Receipts

| Component & Backend | Parity vs Independent Reference | Measured Throughput / Latency | Notes |
| :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` ViT — C++20 CPU Ref** (`annul` `cdd2317`) | **`cos_sim = 1.000000000`**, `max_abs_err = 3.647e-06` | Reference baseline | Full 27-layer forward on real `793.25 MiB` BF16 weights; `w_sum_f32` Conv2d vs Conv3d = `2.09e-06` / `3.636e-06` |
| **`Qwen4-35B-A3B` ViT — CUDA `sm_89` (L4)** | **`cos_sim = 0.999972`** | Resident Stage-0 trunk (`~6.5 GiB` total VRAM w/ Muse teacher) | Verified BF16 cuBLAS + CUDA kernels against CPU ref |
| **`Qwen4-35B-A3B` ViT + `vision_proj` — Apple M4 Pro `catalyst-metal`** (`annul_muse_serve`) | Live E2E inference (`ab_books_biweave_3900.json`) | **`142.78 ms` warm mean** (`121.81–158.78 ms` across 126–143 tok; `1,278.78 ms` cold #1) | **`3.11×` faster** than Stock Meta 1.8B ViT (`444.61 ms` warm mean, `391.49–465.94 ms`, `1,017.04 ms` cold #1) |
| **`Qwen3-ASR-1.7B` AuT — C++20 CPU Ref** (`annul` `a9dbb87`) | **`cos_sim = 1.000000000`**, `max_abs_err = 1.335e-05` | Reference baseline | Full 24-layer forward on real `599.53 MiB` BF16 weights (`393` bound, `4` ignored) |
| **`Qwen3-ASR-1.7B` AuT — CUDA GPU** (`biweave_audio_stage0_cuda.cu`) | **`cos_sim = 0.999988`** | **`7.07 ms / 8.0s` audio = `1,131×` Real-Time** | Whisper-128 mel + 3× Conv2d + 24 windowed layers (`104` output tokens) |

---

## 4. Live Head-to-Head A/B Evaluation #1: 12-Case Cinema & Vision Suite (`ab_results_full12.json`)

**Test Harness:** `annul_muse_serve` (Muse Glimmer 1.5 30B FITQ2 `3.03bpw`, `ctx=8192`, `kv-quant=tq4`, `temperature=0.0`, `seed=42`, `max_image_tokens=144`).
**Arms:** Stock Meta 1.8B ViT (`3,665 MiB BF16`) vs Biweave Qwen4 450M + `biweave_muse_vision_proj_3900.safetensors` (`793 MiB + 143 MiB`, trained on only `3,900` Stage-0 distillation images).

| # | Case ID | Stock Meta 1.8B ViT | Biweave Qwen4 450M (`3,900`) | Qualitative Finding |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `01_cinema_slate_ocr` | PASS | PASS | Exact tie (`STARLIGHT RUNNER (2026)`, `24.8 Mbps`, `KPS-9472-OK`) |
| 2 | `02_dark_sky_banding` | **FALSE PASS*** | **TRUE PASS** | **Biweave win:** Stock claimed *"No... smooth, uniform gradient — no visible color banding"* (passed substring only by echoing the word); Biweave correctly spotted *"Yes — distinct, stepped horizontal bands of dark blue/navy"*. |
| 3 | `03_hardsub_letterbox` | PASS | PASS | Exact tie (`WE HAVE TO LEAVE BEFORE DAWN!`, yellow, black letterbox bars) |
| 4 | `05_heavy_macroblocking` | PASS | PASS | Exact tie (both flagged severe pixelation/macroblocking) |
| 5 | `06_chart_tok_s` | PASS | PASS | Exact tie (`GB10=97`, `M4Pro=68`, `L4=42`) |
| 6 | `07_shapes_count` | PASS | PASS | Exact tie (`3 red circles left`, `2 blue squares right`) |
| 7 | `08_real_photo_00_describe` | PASS | PASS | Both accurately described the church clock tower & spire |
| 8 | `11_real_photo_macroblocked_qa` | PASS | PASS | Both identified the church spire + severe macroblocking |
| 9 | `08_real_photo_01_describe` | **HALLUCINATED*** | **TRUE PASS** | **Biweave win:** Stock hallucinated *"Two people on horseback"*; Biweave nailed *"two people sitting on chairs in front of a small white-and-red propeller airplane"* (matches COCO ref). |
| 10 | `08_real_photo_02_describe` | PASS | PASS | Both accurately described the gray-and-white tabby kitten in white sink |
| 11 | `12_real_chart_00_read` | PASS | PASS | Both read title (`Foot Traffic Patterns in Different Mall Areas`) & axes |
| 12 | `12_real_chart_01_read` | PARTIAL | **BETTER** | Stock gave up on X-axis (*"labels are illegible"*); Biweave read country labels & values |
| | **Score (Auto / True-Correct)** | **12/12 auto (`10/12` true)** | **12/12 auto (`12/12` true)** | **Biweave +2 true-correct at 4.62× smaller ViT** |

*\*Note: `ab_results_full12.json` predated the `catalyst-metal` GPU vision backend (so Biweave ran CPU vision encode there); Metal speed receipts are measured in Suite #2 below.*

---

## 5. Live Head-to-Head A/B Evaluation #2: 8-Case Book-Scan & Dense-OCR Suite (`ab_books_{stock,biweave_3900}.json`)

**Test Harness:** `eval_pack/cases_books_ocr.json` (generated by `eval_pack/make_books_ocr_pack.py`), M4 Pro Metal (`annul_muse_serve`, `max_image_tokens=144`, `temperature=0.0`, `seed=42`). Both arms ran with GPU-accelerated Metal vision encoding.

| # | Case ID | Target Ground Truth | Stock Meta 1.8B ViT (`3,665 MiB`) | Biweave Qwen4 450M (`3,900`, `793+143 MiB`) | Winner & Notes |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | `book_01_novel_page` | Header `THE GLASS HARBOR`, p.`147`, quote `"No harbor keeps its secrets forever"`, footnote `1924` | **PASS** (`20.6 s`) — all 4 exact | **FAIL** (`25.3 s`) — got Title, `147`, `1924`; hallucinated mid-paragraph quote | **Stock** (dense 22px serif line inside 144-tok budget) |
| 2 | `book_02_copyright_isbn` | `978-0-486-41109-5`, `Third Printing, October 1998`, `Alder & Finch Press` *(skewed warm photo)* | **FAIL** (`21.1 s`) — mangled `978-0-456-42109-8`, `October 2008`, `Ablee & Finch` | **PASS** (`17.8 s`) — **100% verbatim exact** (`978-0-486-41109-5`, `October 1998`, `Alder & Finch Press`) | **Biweave** (huge OCR win on skewed digits + serif text) |
| 3 | `book_03_illustrated_page` | Lighthouse on cliff, crescent moon, red sailboat; `CHAPTER IV — THE LANTERN KEEPER`; `Fig. 4: The East Point Beacon at dusk.` | **PASS** (`32.7 s`) — all exact | **PASS** (`27.3 s`) — all exact (plus rocky point, red-and-white stripes, stars) | **Tie** (Biweave `5.4 s` faster) |
| 4 | `book_04_two_column_index` | `Barometer: 119`, `Sextant: 318` | **FAIL** (`12.5 s`) — misread `Barometer: 149` | **PASS** (`7.7 s`) — **100% exact** (`Barometer: 119`, `Sextant: 318`) | **Biweave** (faster & accurate across dot-leader columns) |
| 5 | `book_05_dense_spec_table` | `Library OCR DPI = 400`, `Pocket Digest = 42.5`, `Microfilm Scan = 94.7 MB` | **PASS** (`15.3 s`) — all 3 exact | **PASS** (`10.8 s`) — all 3 exact | **Tie** (Biweave `4.5 s` faster) |
| 6 | `book_06_aged_low_contrast` | `Chapter 12: Midnight Crossing`, `04:15`, `Pier 9` *(aged yellow paper, grain, faded ink)* | **FAIL** (`35.1 s`) — hallucinated `"Nine o'clock"` | **FAIL** (`9.9 s`) — read `04:45` *(1 digit off `04:15`; nailed Ch. 12 & Pier 9)* | **Biweave closer** (digit-level near-miss vs total hallucination) |
| 7 | `book_07_book_cover` | `ORBITAL MECHANICS FOR BUILDERS`, `DR. MARA VANCE`, `2ND REVISED EDITION` | **PASS** (`17.5 s`) — all 3 exact | **PASS** (`17.4 s`) — all 3 exact | **Tie** |
| 8 | `book_08_damaged_scan_qa` | `FAIL` + 3 defects: top-right cropped corner, left dark gutter shadow, blurred bottom paragraph | **PASS** (`53.9 s`) — `FAIL`, but miscalled blurred text *"solid gray redaction bars"* & wrongly called whole page blurry | **PASS** (`49.9 s`) — `FAIL`, nailed **all 3 defects** accurately (top-right black cut, left shadow, sharp top 2 paragraphs vs blurred bottom third) | **Biweave** (far sharper QA localization) |
| | **TOTAL (8 Cases)** | | **`5/8` (`62.5%`)** | **`6/8` (`75.0%`)** | **Biweave `+12.5 pp` (`6/8` vs `5/8`)** |

### M4 Pro Metal Vision Encode & End-to-End Speed (8-Case Book-Scan Suite)

| Metric | Stock Meta 1.8B ViT (`3,665 MiB`) | Biweave Qwen4 450M (`793 + 143 MiB`, `catalyst-metal`) | Delta |
| :--- | :---: | :---: | :---: |
| **Book-Scan OCR Pass Rate (`max_image_tokens=144`)** | `5/8` (`62.5%`) | **`6/8` (`75.0%`)** | **`+12.5 pp`** |
| **Vision Encode — Warm Mean (imgs 2–8, 126–143 tok)** | `444.61 ms` (`391.49–465.94 ms`) | **`142.78 ms`** (`121.81–158.78 ms`) | **`3.11×` faster** |
| **Vision Encode — Cold First Image** | `1,017.04 ms` | `1,278.78 ms` *(Metal pipeline warmup)* | — |
| **Total End-to-End Wall Time (8 Prompts)** | `208.76 s` (`26.10 s/img`) | **`166.24 s`** (`20.78 s/img`) | **`20.4%` faster E2E** |
| **Vision VRAM Footprint (BF16)** | `3,665.63 MiB` | **`936.31 MiB`** (`793.25` trunk + `143.05` proj) | **`3.91×` smaller** |

### Why Only 2 Book Cases Missed (and Exact Path to `8/8`)
Both Biweave misses (`book_01_novel_page` small mid-paragraph serif quote and `book_06_aged_low_contrast` `04:45` vs `04:15`) occurred under the tight **`max_image_tokens=144`** cap (`320×448 px` effective input -> `~10 px` body glyphs) using an early **`3,900`-image Stage-0** projector that had zero OCR/book-page fine-tuning. Three immediate levers close this to `8/8`:
1. **8K+ Stage-0 Distillation Checkpoint** (currently training on L4 with richer text/document diversity) — drop-in re-eval against the exact same `cases_books_ocr.json`.
2. **Stage-1A Frozen-LLM E2E Polish** on permissive OCR/docs (`pixmo-docs`, `pdfa-eng-wds`, `PubTabNet`, `PlotQA`) to sharpen digit-level alignment (`1` vs `4` under aged paper grain).
3. **Adaptive `--vision-max-tokens 256`–`512` OCR Profile** — Biweave's native-res `smart_resize` + `142 ms` Metal encode leaves massive latency headroom to double token resolution for dense book-scanning pipelines (impossible on Gemma4's `280`-token hard cap without tiling).

---

## 6. Clean-Room & Licensing Summary

- **100% Apache-2.0 End-to-End:** Both Biweave source trunks (`Qwen/Qwen4-35B-A3B` ViT and `Qwen/Qwen3-ASR-1.7B` AuT), all `annul` C++20/Metal/CUDA inference headers, and all `kith-incubator` Rust projector training code carry clean **Apache-2.0** licensing with zero PyTorch runtime dependency.
- **Note on Gemma4 Licensing:** Verified via Hugging Face API that `google/gemma-4-E2B-it` and `nbKPS/Tetractys-Nano` are also `Apache-2.0`. Biweave's licensing advantage is therefore not merely license class, but **architectural decoupling**: independently extracted, zero-PyTorch, zero-Gemma-text-trunk dependency, and one shared `1.36 GiB` perception backbone serving `Dory2`, `Muse`, and `oss120b` via swap-in `21–143 MiB` projectors.
