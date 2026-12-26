# SoloSpec-AR v2: sampled-222 reset and falsified projected lifts

## Scope and ruling

Neil's live direction: model-card sampling, never greedy runtime runs, reasoning effort **222**; train for how we actually use Muse. Target: temperature **1.0**, top_p **0.95**, top_k **64**, real `today` serving frame, House loop+whole Crown and production verifier path. This record is a small runtime/corpus falsifier, **not a qualification board, distributional proof, throughput curve or release**. No training or quantization ran. No default changed. The older bench files are preserved evidence produced before the correction, not approved recipes to rerun.

## Selected body

- Source identity of staged runtime: `annul@b6e732d`; local source carrying it: `b77de8d` (adds cache `--shard-rows`).
- BB8 GPU[0], AMD R9700 `gfx1201`, Catalyst-AQL.
- Binary: `/home/bb8/annul-gfx1201-bin/solospec-ar-v2-b6e732d/annul_muse_serve`, SHA256 `395c2f1c827dabe3e16c14b493610e823b0f794a1bbb494a782c351199df9ccc`.
- Module: same directory `muse_gfx1201.hsaco`, SHA256 `b7e71ecfefb2829937d181f8c1d4b8c0ba4048ca267e3d34f91a3d4b42d5f6d3`.
- Model directory: `/home/bb8/muse-solospec/Muse-Glimmer-1.5-30B`.
- Crown: `/home/bb8/muse-solospec/fitq2-keep1/Muse-Glimmer-1.5-30B-BTX1-w80v2-Crown-13p01G-k256.gguf`.
- Loop: same keep directory `Muse-Glimmer-1.5-30B-BTX1-b-loop-v2-on-bare-L24-28-p4.gguf`.
- Drafter: `/home/bb8/solospec-ar-v2/run10-true-crown/muse-solospec-ar-v2-2l-crown-r10-s1800-fitq2-t3.gguf`, SHA256 `b30bdf485d343ce6566e53844d238098d39165066a4ef973c79698712ce7a43a`.
- Common doors: `--device 0 --weights fitq2 --loop-passes 4 --loop-min-passes 2 --loop-exit-eps 0.05 --kv-quant tq4 --kv-blendq swa-f16,full-k=tq8 --prefill-iu4 --graphs --verify-bucket 64 --mixed-tree --coupled-gumbel --slots 32 --solospec-ar-tree-nodes 32`.
- HTTP doors: `--reasoning-effort 222 --max-tokens 131072 --frame today --serve --host 127.0.0.1 --port 18198`. No request token cap; server has its explicit finite 131072-token ceiling.
- Startup and exact selected drafter configuration: `control-start.log`. It records depth7, early_stop0.04, deep_vocab-1.
- The operating substrate was not changed or fully inventoried. This is not a whole-body performance promotion.

## 1. Same-weight deep-vocab falsifier (legacy bench, before ruling)

Only `--solospec-ar-deep-vocab 0` changed against the kept t3 automatic vocabulary selection. All log turns were read. Both source and raw logs are retained, including the disallowed greedy arms as historical evidence only.

Relevant **sampled** arm (`t=1.0`, top_p0.95, top_k64; bare strength8 bench frame, therefore NOT real-use222 qualification):

| C | auto agg tok/s | full-vocab agg tok/s | auto tok/step | full-vocab tok/step |
|---|---:|---:|---:|---:|
| 1 | 38.38 | 38.47 | 1.92 | 1.92 |
| 2 | 47.55 | 47.67 | 1.69 | 1.69 |
| 4 | 118.21 | 120.84 | 2.06 | 2.12 |
| 8 | 216.20 | 185.13 | 1.95 | 1.64 |
| 12 | 304.88 | 282.22 | 1.78 | 1.62 |
| 16 | 372.66 | 349.83 | 1.76 | 1.62 |
| 32 | 580.05 | 581.00 | 1.40 | 1.40 |

The large projected overtake was not reproduced. BF16 with full vocab and FITQ2 with auto vocab was a confounded comparison. Do not flip the FITQ2 default from this evidence. Do not call quantization lossless from two similar aggregate acceptance values. No more built-in `--bench` runs: it includes greedy generation. The following early-stop bench was terminated by exact owned PID2451996 at Neil's correction; exit143 is an intentional cancellation, not a score.

## 2. Real HTTP sampled222 early-stop smoke A/B

Identical request on separately started one-owner servers, same prompt and seed42; sampling1.0/0.95/64, reasoning_effort string222, nonstreaming, no request token cap. Prompt:

> Write a concise C++20 bounded single-producer/single-consumer ring buffer. Explain the acquire/release ordering and one important limitation.

| Arm | Completion tokens | curl whole-call seconds | completion tokens / whole-call second | Finish |
|---|---:|---:|---:|---|
| kept early_stop0.04, deep_vocab-1 | 2619 | 69.831673 | 37.50 | stop |
| candidate early_stop0, deep_vocab-1 | 2553 | 67.519402 | 37.81 | stop |

HTTP200 both; cached prompt tokens0. Answers and full model-returned traces were read. Both produced a ring buffer, ordering explanation and SPSC limitation. The sampled continuations differ; one prompt and ~0.8% whole-call rate difference do **not** establish a speed win, equal quality, exact sample coupling or a throughput curve. The server's last_slot_tps is not substituted for whole-call rate. Candidate does not explicitly include `<utility>` despite using std::move; code behavior was not exhaustively tested. No candidate promoted. Raw responses: `control-http.json`, `early-stop0-http.json`.

## 3. Corpus mismatch, directly counted

Source: BB8 `/home/bb8/solospec-ar-v2/run10_true_crown.log` and actual `/home/bb8/solospec-ar-v2/onpolicy_crown_r10_222/rollouts_1600_222.jsonl`.

- Build log:5600 training rows;844 strength222 (15.07%);987 bare-benchmark rows (17.63%). Most training rows are strength8.
- Actual222 rollout temperature histogram:1115 temperature0.0,485 temperature0.6, **zero temperature1.0**.
- 1498/1600 have ctok>=446 against the448-token generation cap;150/1600 contain nonempty final content. The near-cap count is a truncation-risk proxy, not a reconstructed finish reason.
- Tokenizer recipe intentionally mixed low8 and222, shuffled/capped the mixture, introduced20% bare frames within low8 and clipped sequences at768 tokens. Keep Run10 and its exact cache intact; they are lineage, not evidence of matched sampled222 real-use training.
- Next training-data experiment must use real-frame model-card sampled222 trajectories, coverage through final-answer transitions, clean held-out separation and the exact production verifier. First16-minute fail-fast probe, then live sampled222 check, before a long sit. No new sit has been authorized by this witness.

## 4. Runtime audit status and fair inference

`serve/src/annul_muse_serve.cpp:7590-7698` repeats8 prompts moduloC, so C12 weights the first4 prompts twice while C32 weights all8 equally. It ends a wave when **any** stream finishes or reaches192 tokens. Its acceptance denominator is sum(n_nodes-1), not generally depth0 success. Variable draft lengths also sample different step boundaries. Therefore the bridge's C12/C32 p0 inequality is not proof of runtime corruption. Preserve the observed anomaly; do not manufacture a bug or broaden diagnostics to defend it. The independent tree audit remains separate and no tree heal is claimed here.

## Recovery and kept state

- Control HTTP PID2454047 completed its request and was stopped by exact PID.
- Candidate early-stop0 HTTP PID2456353 completed its request and was stopped by exact PID.
- Restored kept auto/depth7/early0.04 control at PID2458367, localhost18198, sampled222 request defaults; `/health` statusok and no processing slots at check.
- `kith-muse-serve-bb8.service` remains inactive; no public/production cutover.
- GPU[1] Nano PID3727003 at8197 was checked unchanged and never signalled.
- No GGUF deleted; no training, cache rewrite, OS/driver change, other-host inference or public promotion.
