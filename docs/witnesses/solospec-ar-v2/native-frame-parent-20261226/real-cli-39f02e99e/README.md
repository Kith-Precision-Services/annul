# Real-tokenizer CLI roundtrip — controlled smoke only

**Not a training/validation corpus.** These are two saved, stop-completed sampled222 HTTP turns for the same prompt, retained solely to exercise the native export/intake join. No new live-Muse inference, teacher cache or training was performed. Replayed request JSON semantics match the saved request; its export digest identifies the saved render input, not a separately captured original HTTP wire digest.

## Selected body and command

- Native producer: Annul877029e, shared native parse/render/tokenizer path, all-GPU-off parent executable SHA2566f1147f963ef0541460712829384357a61894d7c39d74de33255b50ab584efcd.
- Frozen consumer: Starforge39f02e99e89f4d5bee942f5e050aec133fe7e145; recipe SHA256fbb8af8cd0b3456f2d8806f229bb1e176fb487f7731269a7f3010ad103a3b966.
- Real tokenizer SHA256c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d, tokenizers package0.21.4 from offline uv; no network installation.
- Native export is control-export-v2.json in the parent directory; actual tokenizer/config remain in the authorized model library and /tmp/solospec-native-frame-real, not committed here.

Run from the frozen consumer checkout (or a Starforge checkout at39f02e99e). Set a fresh output path; a nonempty destination is intentionally refused.

```sh
cd /tmp/solospec-native-consumer-39f02e99e
W=/Users/neilburch/gitCode/annul-wt-solospec-ar/docs/witnesses/solospec-ar-v2/native-frame-parent-20261226
OUT=/tmp/solospec-native-frame-real/encoded-real-39f02e99e-replay
uv run --offline --with tokenizers==0.21.4 python \
  scripts/foundry/making/muse/recipes/solospec_card222_intake.py \
  --input "$W/real-cli-39f02e99e/input-smoke.jsonl" \
  --tokenizer /tmp/solospec-native-frame-real/tokenizer.json \
  --out-dir "$OUT" --native-export "$W/control-export-v2.json" \
  --val-rows 0 --max-seq-len 8192
```

The selected8192 ceiling retains both full turns; no truncation. CLI reported train2/val0. Exact outputs are retained under explicit smoke names rather than presented as a real dataset.

## Parent checks: PASS

Every one of the44 native prompt IDs survives unchanged in each row. Full assistant ID suffix matches independent encoding of the exact provided reasoning/content with completed-turn channel framing through the actual tokenizer. Loss mask is44 False entries followed by one True per assistant token. Reloaded raw and native provenance equals the input whole, including source/tokenizer digests and explicit stop reason. No validation rows were fabricated.

Assistant encodings contain2620/2554 tokens; original API completion counts are2619/2553. Source accept_generated_token returns on EOS/EOT before incrementing n_gen, while these completed-turn cache rows include a terminal EOT. This is consistent with the one-token accounting difference. No historical generated-token vector was captured, so this is **not** a claim of retrospective token-by-token decoding parity or equal quality.

Parent separately discovered and ran all12 test functions:12/12 pass. The script's standalone __main__ omits the late-invalid-output regression, so its short `ok` alone is not a complete12-test witness. Correction requested on bus70341.

## Remaining defensive edges, not hidden by this smoke

The genuine native min_p0.0 artifact now validates and this controlled roundtrip passes. Two negative probes still expose weak validation in39f02e99e: boolean min_p=False and an unknown extra sampling key are accepted; nonzero min_p0.1 is rejected. Exact native five-key/numeric-zero validation and complete standalone test execution are requested before unattended intake. These do not turn this controlled positive case into full arbitrary-input or production qualification.

## Power boundary

Atlas3 reports BB8 R9700 changed from300W to270W at13:36PST on2026-12-26, with bb8-r9700-powercap.service installed for boot persistence and no serve restart. Earlier BB8 speed witnesses are pre-cap300W; do not splice them directly with future270W timing claims. This local CPU encoding walk is unaffected. Lifting the cap requires Neil, not this recipe.
