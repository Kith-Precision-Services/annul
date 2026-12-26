# Final controlled intake check — 04c883cc8

Starforge04c883cc843f84f3c4087fe3160606a3c6def2f3 closes both defensive edges recorded in the39f02e99e smoke. Native sampling must have exactly the five producer keys; min_p must be numeric, non-boolean and zero. Nonzero, boolean, unknown-key and missing-min_p mutations of the actual native artifact are all rejected. The omitted late-invalid-output test is restored to the standalone runner.

Parent froze the final source from git, ran the real native-artifact guard regressions first, verified the runner covers all12 defined test functions by AST, then ran the full standalone suite:12/12 PASS with assertions enabled. Syntax compilation passes. The final CLI using real tokenizers0.21.4, the actual authorized tokenizer, native export and both saved completed turns reports train2/val0 with an8192 ceiling, no truncation. All four output files compare byte-for-byte equal with the fully inspected39f02e99e outputs archived here. Final source and output fingerprints are in check-final-04c883cc8.json.

The native side is Annul877029e plus the separately reviewed test-onlyf5f72fa, whose relevant CPU slate is4/4 green. These are offline component and controlled real-file checks, not a production rollout, a new training result, live decoding-vector equality or a DFlash throughput comparison. The two same-prompt rows remain smoke-only data. The next data/training probe needs distinct supported prompt groups and held-out separation.

The BB8 power boundary remains270W after13:36PST on2026-12-26, per Atlas3's report of Neil's direction; pre-boundary timing witnesses used the300W cap. No cap was changed by this check, and no new BB8 inference, teacher cache or training was run.
