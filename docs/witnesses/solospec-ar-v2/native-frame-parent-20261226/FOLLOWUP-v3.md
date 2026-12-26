# Corrected native frame fixture and actual consumer join check

Annul877029ee7e5d2daf7642439869913204435eb4cd is the committed native producer. Parent frozenv3 patch SHA256202a009fd6afbba4fa929a04d89b9f88677bbc7eacfc230c72e38e79eeb0dcf0 overb77de8d has the same two source files: serve.cpp SHA256cec91bb5bcbf490cab8d2dfd48c387b74ef5db43f8a028570b08b7e42b5bd618; frame test42b110f1aa54fd74de9e26ee5b88c13451654bb78cd0c11573cccdd1e4aecc34.

## Torn fixture healed

The twin corrected the quoted JSON content value and used a genuinely Welcome request for the date assertion. Parent rebuilt the frozen source and reran the torn frame target first: PASS, assertions live. Full output read in frame-test-v3-pass.log:19 conversations, welcome differences, three frames, strength handling, new native-export parity/literal-content test,24 file roundtrips and multimodal parts pass. CPU answered-page live path is explicitly skipped.

## Wider slate: inherited failure, not a new scheduler change

Parent then built and ran calls/frame/tools_draft/serve in one CPU-only pass. calls,frame,tools_draft pass; serve aborts at muse_serve_test.cpp573, expecting compute_prefill_decode_stride(true,true,11)==4. This is a3/4 slate, NOT full green.

Parent rebuilt clean unmodifiedb77de8d with the identical CPU-only Release/assertions-on configuration and reproduced the exact same failure. Base and candidate muse_serve_test.cpp SHA256 both1d95faffe526463ac3ab4db4b633b5615fc42133273510e10a395d89e098ce0f. Function body unchanged by the export patch. Git history of the function identifiesd3d094e (#244) adding warm+PP+waiting>=4 ->stride1; the earlier test still expects4 for11. Logs retained in full-slate-v3-inherited-red.log and base-serve-test-red.log. Runtime policy must stay intact. Atlas0 owns a separate test-only contract-maintenance task in atlas/muse-pp-warm-stride-test-contract, twin3d90a933; no scheduler retuning or assertion suppression authorized.

## Real export exposes the next actual join tear

Starforge06a1b13ba4e9f31255706dd0a298b5d4192beb84 added the native-export consumer. Its fake native fixture has four sampling fields, but the real Annul export also emits min_p=0.0. Direct parent validation of control-export-v2.json fails in validate_native_export -> validate_sampling with an exact-key-set error. The actual producer and consumer contract therefore remains RED despite12 offline fixture passes. No artifact is normalized by hand to conceal the mismatch.

Exact failing call: validate_native_export(json.load(open(control-export-v2.json))). Producer sampling has temperature1.0/top_p0.95/top_k64/min_p0.0/reasoning_strength222. Root and actual artifact paths delivered to primary twin f67ff1aa on bus70300. Requested heal: accept native min_p only when exactlyzero, preserve the target tuple and rejection of nonzero/unknown sampling fields, and regress on the actual native artifact. No new model inference or training.

Two saved real HTTP stop-completed turns (2619/2553 completion tokens) and the actual tokenizer are prepared for the next offline CLI roundtrip at /tmp/solospec-native-frame-real. Those two same-prompt records are smoke material, not a train/validation corpus. The authorized tokenizers0.21.4 package is available through offline uv. Actual data will not be used for a new sit until this join passes.
