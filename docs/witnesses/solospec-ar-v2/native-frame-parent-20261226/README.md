# Parent lift: native CPU build and real-tokenizer export, with frame fixture red

## Scope

Atlas0 took the native build and real-tokenizer export check while Muse twin f67ff1aa owns the source implementation and Starforge consumer join. Each parent walk used an isolated frozen worktree, not the twin's changing files or build directory. No engine initialization, GPU inference, model-weight loading, serve, cache generation or training. This is NOT a model-performance or pipeline-qualification result.

## Exact source and artifacts

Base `annul@b77de8d`. Retained patches reproduce both frozen source bodies:

- v1 `source-v1.patch`, SHA256 `014f72c9e0cd13f786c57988001a5a7e05469d8ee48ca87e739cb282521be924`.
- v2 `source-v2.patch`, SHA256 `4d9d3c14378c1397b69d0ddfbd1c7a0d62de08a5d2de06a77ba96f5a4422cd73`.
- v2 serve source SHA256 `cec91bb5bcbf490cab8d2dfd48c387b74ef5db43f8a028570b08b7e42b5bd618`; frame-test source `82434db268ed2da720cc5334f4dc60853782a6d90567ae879fb92edc41620642`.
- v2 native executable SHA256 `6f1147f963ef0541460712829384357a61894d7c39d74de33255b50ab584efcd`.
- Real model tokenizer copied from authorized BB8 model directory: SHA256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`, 28,129,897 bytes. Model config SHA256 `31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e`, 5,179 bytes. Original model directory `/home/bb8/muse-solospec/Muse-Glimmer-1.5-30B`; local copies `/tmp/solospec-native-frame-real`. Model assets are not committed here.

## Walk and verdicts

1. CPU-only Release configure with Muse/Vellum/tests on, Catalyst and every GPU backend off: PASS.
2. v1 build: RED, three new calls named nonexistent `kps::keel::sha256_hex`. Existing house helper is `kps::keel::gemma4::sha256_hex`; compiler locations 3872, 3873, 9881. Full failure retained in `build-v1-red.log`; root and exact helper sent to twin on bus70289/70290. Parent did not edit the twin's source.
3. v2 build of `annul_muse_serve` and `annul_muse_frame_test`: PASS. Test target keeps assertions live with `-UNDEBUG` even in Release.
4. Native offline export using actual tokenizer/config and saved sampled222 request: PASS, CPU-only export branch before engine initialization. Exact request and export retained.
5. Parent verifies request/tokenizer/prompt-text SHA256, IDs and text concatenation of system/opening/rest pieces, opening boundary, sampled1.0/0.95/64/222 fields, undated Today and caller text: PASS (`export-check-v2.json`). Native export has44 prompt IDs: system12, opening30, rest2; opening_end42. Prior saved HTTP response reports44 prompt tokens. That equal count is NOT retrospective live token-by-token equality proof.
6. Native frame-test slate: RED at expected Today text byte98, user content empty. Stopped there; no full-green claim or further test sweep.

## First wrong byte of the remaining red

The new test fixture at `serve/tests/muse_frame_test.cpp:453-455` concatenates `json_escape(content)` as a JSON value without surrounding quotes. Reconstructing that expression and parsing with Python JSON reports `Expecting value` at byte144. This is a malformed fixture, not evidence that the renderer drops valid user content. Also, the Welcome assertion passes a request explicitly selecting Today; a default `opts.frame=Welcome` does not override that request. Both concrete findings and parent artifact paths were sent to the twin on bus70294. Fixture repair remains with her owned source; parent will recapture the corrected body and rerun the torn fixture first.

## Reproduction

Apply a retained patch to baseb77de8d, configure a separate CPU-only build, and build `annul_muse_serve annul_muse_frame_test`. The real-asset export invocation is:

```sh
annul_muse_serve \
  --export-prompt control-request.json \
  --export-model /tmp/solospec-native-frame-real \
  --export-out control-export.json \
  --export-day 20261226
```

`--export-model` contains only config/tokenizer for this walk. This command must stay on the early CPU-only export door; it must not initialize a backend or load weights. The remaining torn test is `ctest --test-dir <separate-build> -R '^annul_muse_frame_test$' --output-on-failure`.
