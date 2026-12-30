<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 KPS / Annul Contributors -->

# Muse Glimmer 1.5 FITQ2 on an RTX 4090 (`sm_89`): the fast kernels

`keel/src/catalyst_muse_fast_ext.cu` builds an overlay cubin for one job: FITQ2 Muse Glimmer 1.5 with DFlash-2 on one
RTX 40 card, in steps of 16 to 64 rows. The engine looks for its kernels by name. Without the overlay, and for every
shape that it does not cover, the engine runs its own kernels as before.

## Results

One RTX 4090 under WSL2, Muse Glimmer 1.5 30B FITQ2 4.01 bpw with the DFlash-2 FITQ2 3.12 bpw
drafter. Measured with `ANNUL_BENCH_WALK` at 2,000, 6,000, 12,000 and 20,000 tokens of real text, 200 steps each,
temperature 1.0, top-p 0.95, top-k 64. The table shows the mean of the four depths. "Before" is `c0f987c`, the base of this
change, with the `lm_head` and `dflash_attn` overlays. "After" adds the fast overlay. Both sides ran with these options:

```
--weights fitq2 --kv-quant tq4 --kv-blendq swa-f16,full-k=tq8 --graphs --no-elastic-kv --slots 4 --ctx 32768
--dflash-kv-quant tq4 --dflash-swa-window 2048 --dflash-draft-shortlist-k 128 --lm-head-shortlist-k 512 --coupled-gumbel
--tree-spine-depth -1 --dflash-tree-sigma 1.5 --dflash-tree-top-p 1 --dflash-tree-min-p 0.003 --verify-bucket 64 (or 32)
```

| Callers | Rows a step | Step before | Step after | Step time ratio | tok/s before | tok/s after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 37.02 ms | 21.39 ms | 1.73× | 146 | 263 |
| 1 | 32 | 26.05 ms | 20.02 ms | 1.30× | 195 | 266 |
| 4 | 64 | 39.70 ms | 22.39 ms | 1.77× | 464 | 841 |
| 4 | 32 | 27.21 ms | 20.45 ms | 1.33× | 569 | 746 |

The step time is the steady number. The tokens of a step depend on the text and on how the draws fall, so tok/s moves
more from run to run. With the best row count on both sides, one caller goes from 195 to 266 tok/s (1.36×) and four
callers together from 569 to 841 tok/s (1.48×).

The Loomed FITQ2 4.01 bpw model with its loop sidecar (`--loop-passes 4 --loop-min-passes 2 --loop-exit-eps 0.05`), mean of
3,000, 8,000, 14,000 and 20,000 tokens, 64 steps each:

| Callers | Rows a step | Step before | Step after | Step time ratio | tok/s before | tok/s after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 40.46 ms | 23.92 ms | 1.69× | 117 | 197 |
| 1 | 32 | 28.82 ms | 22.18 ms | 1.30× | 161 | 201 |
| 4 | 64 | 43.46 ms | 25.00 ms | 1.74× | 449 | 824 |
| 4 | 32 | 29.96 ms | 22.78 ms | 1.32× | 510 | 680 |

More callers, stock model, one depth (2,000 tokens), 100 steps, 16 slots: 12 callers go from 40.81 to 25.69 ms a step (1,056 to
1,667 tok/s together) and 16 callers from 43.86 to 27.11 ms (1,261 to 2,005 tok/s together).

## Build and run

```bash
nvcc -cubin -arch=sm_89 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -Ikeel/include \
  keel/src/catalyst_muse_fast_ext.cu -o muse_fast_sm89.cubin

annul_muse_serve --cubin muse_sm89.cubin,muse_fast_sm89.cubin ...
```

Put the fast overlay after the main cubin. Leave it out to go back. There is no other switch.

`--verify-bucket 0` (the default) gives one caller 32 rows instead of 64 when the overlay is loaded, because 32 rows give
one caller more tokens a second. Any other value of `--verify-bucket` works as before.

The overlay takes about 370 MB more card memory (18.1 instead of 17.7 GB after the start of a server with the looped model and
`--elastic-kv --slots 4 --ctx 262144`): 337 MB for a copy of the 2-bit word shortlist in another order, and
32 MB of work space.

## What is different

The time went into waiting for memory and into uneven work, not into the multiplications.

| Part | Change | File in `keel/include/kps/keel/fast/` |
| --- | --- | --- |
| gate + up, down | 128 blocks, one a multiprocessor. Each takes an equal, contiguous run of the matrix and reads the next pieces while it multiplies the current one. | `gate_up.hpp`, `down.hpp`, `split_sums.hpp` |
| q, gate, k + v | One launch instead of several, with the same reading order. | `qgkv.hpp` |
| o | The INT8 product in the same way. | `q8.hpp` |
| Norms | Residual, norm, input rotation and 8-bit rounding in one launch. It also adds the partial sums that o and down leave, which spares those kernels an exchange between blocks. | `norm.hpp` |
| Tree attention | Three launches: prepare the rows, score the key tiles, merge. The merge leaves the 8-bit input of o. | `tree_attn.hpp` |
| Word shortlist | The 2-bit weights lie in the order in which the tensor units take them. | `shortlist.hpp`, `step.hpp` |
| Drafter | Convolution, norm and input preparation in one launch. q, k and v in one launch. The context of new tokens in five launches. | `draft_*.hpp`, `bf16_rows.hpp` |
| Draft tree | Building: score all edges at once, then pick; seeded nodes (`seed_spine_toks`) get a row of their own. Checking: draw the word of every row at once, then walk down each tree. | `tree_build.hpp`, `tree_walk.hpp` |
| Looped layers | The controls between passes are split into 64 pieces and use registers for the sums. | `loop_ctrl.hpp` |

A name that ends in `_dsN` tells the engine to give the kernel N KB of dynamic shared memory.

## Are the answers the same?

The new kernels add the same numbers in another order, so scores differ by rounding, and a sampled text can take another
turn after a while. The table compares the next-word probabilities on 1,024 words of real text after 6,000 tokens. Each
column keeps its own K/V over the 256 words of a text. The first two rows show how far the main
kernels are from each other.

| Comparison | Mean KL | Worst KL | Same first word | Loss |
| --- | ---: | ---: | ---: | ---: |
| Original, 64 against 32 rows | 0.00032 | 0.014 | 100.0 % | 0.5959 / 0.5955 |
| Original, tree of 16 rows against 32 rows | 0.00055 | 0.037 | 99.4 % | 0.5952 / 0.5955 |
| New against original, 32 rows | 0.00034 | 0.020 | 99.4 % | 0.5948 / 0.5955 |
| New against original, 64 rows | 0.00031 | 0.020 | 99.4 % | 0.5951 / 0.5959 |
| New against original, tree of 16 rows | 0.00051 | 0.021 | 99.5 % | 0.5946 / 0.5952 |

The looped model (loop sidecar, four fixed passes) gives 0.00034, 0.00033 and 0.00050 for the last three rows.

## Quality on public benchmarks

FITQ2 on Annul next to Meta's own INT4 model, which runs on another engine. All on single RTX 4090 cards, `reasoning_effort`
high, sampling as each server sets it.

| | INT4 | FITQ2 | Loomed + loop |
| --- | --- | --- | --- |
| Weights | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | [`nbKPS/Muse-Glimmer-1.5-30B-FITQ2-GGUF`](https://huggingface.co/nbKPS/Muse-Glimmer-1.5-30B-FITQ2-GGUF) | [`nbKPS/Muse-Glimmer-1.5-30B-Loomed-FITQ2-GGUF`](https://huggingface.co/nbKPS/Muse-Glimmer-1.5-30B-Loomed-FITQ2-GGUF) with the sidecar for layers 24 to 28 |
| Quantization | INT4, quantization-aware trained by Meta (`fractional_q4`, groups of 256) | FITQ2, 4.01 bpw | FITQ2, 4.01 bpw; up to 4 passes, at least 2, exit at 0.05 |
| Drafter | Meta's assistant for the INT4 model | DFlash-2, FITQ2 3.12 bpw | DFlash-2, FITQ2 3.12 bpw |
| K/V cache | 4 bit in the global layers | TQ4, with `swa-f16,full-k=tq8` | TQ4, with `swa-f16,full-k=tq8` |
| Engine | [QEngine](https://github.com/bpx03/QEngine) 2.7.0 | Annul | Annul |

Right answers:

| Benchmark | INT4 | FITQ2 | Loomed + loop |
| --- | ---: | ---: | ---: |
| HMMT February 2025, 30 questions, twice | 59/60 | 60/60 | 59/60 |
| GPQA Diamond, 40 questions, twice | 70/80 | 65/80 | 71/80 |
| BigCodeBench-Hard, 80 tasks, twice | 68/160 | 74/160 | 63/160 |
| LiveCodeBench, 21 hard AtCoder problems, twice | 29/42 | 27/42 | 28/42 |
| BFCL v3, one turn, 160 questions | 154/160 | 152/160 | 150/160 |
| BFCL v3, several turns, 200 questions | 157/200 | 150/200 | 155/200 |
| BrowseComp-Plus, 20 questions | 15/20 | 17/20 | 16/20 |
| Terminal-Bench 4.1, 12 tasks, one try, 2 hours each | 2/12 | 3/12 | 2/12 |

- I take no ranking from this table. Of the 18 comparisons between two models in the first six rows, one has p below 0.05 (paired test
  over the questions): Loomed over plain FITQ2 on GPQA, 71 against 65 of 80, p = 0.03. Chance alone gives about one in 18, and on
  BigCodeBench-Hard the same two go the other way, 63 against 74 of 160, p = 0.07. The last two rows differ by one or two answers,
  too few to separate the models.
- The first six rows ran on Annul `e2b1b91` without this overlay, four requests at a time. The last two ran with the overlay on
  `4172eb5`, six slots, 262,144 tokens of context; INT4 had 524,288 there, with the same questions, tools and time limits. The 160
  one-turn BFCL questions, repeated with the overlay on `2f87b75` and the Loomed model, gave 151 right answers.
- The question sets are samples: 20 of the 830 BrowseComp-Plus questions with a fixed local search index, and 12 of the 50 Terminal-Bench
  tasks with the `pi` agent. Do not compare them with leaderboard numbers.

## Limits

- Tested on one RTX 4090 only, with the stock and the Loomed FITQ2 4.01 bpw files and the FITQ2 3.12 bpw drafter. Other
  RTX 40 cards should load the overlay, but were not tried. The work is cut into 128 blocks for the 128 multiprocessors
  of a 4090.
- The kernels expect the shapes of Muse Glimmer 1.5 (width 6,656).
- Split serving, LoRA adapters and other quantizations were not measured with the overlay.
