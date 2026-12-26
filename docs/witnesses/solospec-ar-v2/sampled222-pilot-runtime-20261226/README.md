# Sampled-222 training pilot and runtime depth canary — rejected

These are actual BB8 native training and live HTTP results, not a performance promotion.

## Contract and identity

- Model-card sampling: temperature 1.0, top_p 0.95, top_k 64, min_p 0, reasoning_effort 222. No greedy inference was run in this arc.
- BB8 GPU0 R9700, 270 W cap; exclusive sequential teacher/cache/train/serve owners. Do not splice these timings with the older 300 W witnesses.
- Kept Annul `b6e732d` serve artifact: `/home/bb8/annul-gfx1201-bin/solospec-ar-v2-b6e732d/annul_muse_serve`, SHA256 `395c2f1c827dabe3e16c14b493610e823b0f794a1bbb494a782c351199df9ccc`.
- HSACO SHA256 `b7e71ecfefb2829937d181f8c1d4b8c0ba4048ca267e3d34f91a3d4b42d5f6d3`.
- Crown SHA256 `5af3b5fc4ea617c52fefa6c2f2cf12e4c9bbd555e149f6eee750123e84738532`.
- Loop SHA256 `8e7dc3c26636d792beeec1c28409942a4a4ab8214cadca52ea3ff9e79813ace1`.
- Run10 FITQ2-t3 SHA256 `b30bdf485d343ce6566e53844d238098d39165066a4ef973c79698712ce7a43a`.
- Identical Crown/loop passes4/min2/eps.05, tq4, swa-f16/full-k=tq8, prefill-iu4, graphs, mixed tree, coupled Gumbel, slots32, Today, sideport18198. `--draft-with-tools` was required in BOTH arms: explicit tool_choice:none otherwise activates a constraint and darkens the drafter. The legacy health enabled flag does not identify SSAR correctly; actual draft counters and startup logs do.

## Native training pilot

Native Rust/Vulkan `incubator-solospec-ar-v2-2l-fast glimmer-solospec-ar-sit` resumed Run10, 300 steps on five complete new training turns plus two new heldout turns. This is a tiny adaptation pilot, NOT a representative32-row corpus or a full qualification. One pilot timeout was retained/excluded. Earlier failed32-row capture remains on BB8 at `card222-20261226-first32`; it is not silently counted as training data. Recovery used sampled plain AR, not greedy.

Fixed Run10 D2T map was preserved verbatim: SHA256 `4f3bfea5b231e1c0727b816897372c060542830383088f87bf35eca50c67f15a`. Cache taps15/31/39/49, native exact prompt IDs. New cache stays at `/home/bb8/solospec-ar-v2/card222-20261226-pilot8/cache/{train_s00,train_s01,val}`. Weights/caches were not deleted or placed in Git.

Recipe: unrollK4, prefix64, chunk64, feature noise.05 with depth scaling, KL/gamma.08, steps300/warmup30, lr3e-5/scratch1.2e-4/norm2.5e-4, accumulation8, blocks-per-prompt1, clip1/scratch2, wd.01/block.01, val-fraction0 with explicit heldout cache, save-every0, Vulkan, seed22001. Full actual training log and exported configuration are in raw/.

Export `/home/bb8/solospec-ar-v2/probes/card222-pilot8-resume-20261226/probe-card222-pilot8.gguf`, SHA256 `8fecb78e21e88450a4394ea2b92c4f8ebda729134c138550cd0e71edeb9a52f8`. It completed300/300. New tiny-set val_loss3.1397884 is NOT comparable with the old Run10 validation set.

Matched live BF16 canary, same two heldout complete requests:

| case | R10 tok/s | pilot tok/s |
|---|---:|---:|
|404fb9150e6a5d70|36.59239|31.88993|
|3d793264b2bf76e1|33.02807|30.94985|

Aggregate completion tokens / total whole-call seconds: **34.55041 → 31.33744 tok/s, -9.29937%**. Both arms stopped normally; final answers were read. **Pilot rejected**. No FITQ2 export, long run, default change or promotion followed. Sampled lengths differ: these are whole-call throughput observations, not identical-token latency measurements or a causal estimate of population performance.

## Kept T3 runtime lead: depth7 versus depth2

Same Run10 FITQ2-t3 weights, body, requests, sampling and power; only requested depth changed. Both returns in each arm finished stop; final answers read.

| case | depth7 tokens / seconds | depth7 tok/s | depth2 tokens / seconds | depth2 tok/s |
|---|---:|---:|---:|---:|
|404fb9150e6a5d70|1846 /40.382052|45.71338|2157 /50.844637|42.42335|
|3d793264b2bf76e1|2487 /60.098528|41.38205|2943 /71.990587|40.88034|

Aggregate **43.12276 → 41.51904 tok/s, -3.71898%**. **Depth2 rejected on the tested slice; depth7 preserved.** This does not prove or disprove a universal branching-tree bug. No source fix is claimed.

## Scope, recovery, next work

These were short heldout C1 canaries, NOT the32k warm-cache shape Neil subsequently specified, not C12/C32 and not a DFlash comparison. No last3% closure is claimed. HTTP/logs here lack a direct verifier-step denominator; no exact tokens/step or milliseconds/step is claimed.

Final depth2 owner2561017 was stopped, port18198 verified closed. GPU0 was handed to Atlas3 in bus70435 for his requested~12-minute sampled32k run at270 W. His exact owner and terminal release must precede our next serve. Original depth7 recipe and all Run10 material remain kept. The next SSAR lever is full draft vocabulary0 versus auto8192 at C>2, using real32k warm history and matched admission/body, not a synthetic short-prompt projection.

Nano on BB8 is permanently retired/masked by Neil, no auto-restart. Eyes8791 and L3/IG/Colab remain untouched. DFlash Crown teaching is requested in parallel, but no native DF trainer has yet been identified; do not claim DF training is running or relabel the4tap cache as a5tap cache.

`raw/` retains exact HTTP responses, usage, finish reasons, health, startup logs, data preparation/raw capture, native training log/configuration and the depth2 argv/owner/handoff. Separate verdict JSONs recompute matched canary comparisons. SHA256SUMS.json binds the evidence files; it excludes itself.
