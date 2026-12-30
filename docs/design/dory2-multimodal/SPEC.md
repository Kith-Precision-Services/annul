<!-- SPDX-License-Identifier: Apache-2.0 -->
# Tetractys Dory 2.0 Multimodal: annul_dory2_serve

Build from the Annul repository root with CMake and a C++20 compiler.
The engine does not include weights. Point `--model` (or `--gguf`) to a
compatible Dory 2.0 (`Dory2ForCausalLM`) checkpoint directory or GGUF file,
and pair it with either a native `3072`-dim Pixtral vision tower
(`--pixtral-vision`) or a Gemma-4 multimodal archive (`--mm-gemma4-dir`),
plus an optional AST audio-event tagger (`--audio-event-sidecar on`).

## Build & Run

### AMD Catalyst-AQL (`gfx1151`, direct `/dev/kfd` with zero HIP/ROCm host linkage)

```sh
/usr/lib64/rocm/llvm/bin/clang++ -x hip --cuda-device-only --offload-arch=gfx1151 \
  --no-gpu-bundle-output -O3 -std=c++20 --rocm-path=/usr/lib64/rocm \
  -I keel/include keel/src/catalyst_dory2_aql_kernels.hip \
  -o build-dory2-aql/dory2_gfx1151.hsaco

cmake -S . -B build-dory2-aql -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON \
  -DANNUL_BUILD_DORY2_SERVE=ON \
  -DANNUL_BUILD_DORY2_TESTS=ON \
  -DANNUL_BUILD_TESTS=ON
cmake --build build-dory2-aql --target annul_dory2_serve -j

./build-dory2-aql/annul_dory2_serve \
  --device aql \
  --hsaco build-dory2-aql/dory2_gfx1151.hsaco \
  --model "${DORY2_DIR:?set DORY2_DIR to Dory 2.0 checkpoint dir}" \
  --pixtral-vision "${PIXTRAL_VISION_SAFETENSORS:?set PIXTRAL_VISION_SAFETENSORS}" \
  --mm-gemma4-dir "${GEMMA4_MM_DIR:?set GEMMA4_MM_DIR}" \
  --vision-backend auto \
  --slots 1 --ctx 4096 --max-vram-mib 16384 \
  --serve --host 127.0.0.1 --port 8197
```

### NVIDIA Catalyst-CUDA, Intel Catalyst-ZE, & CPU Fallback

For NVIDIA GPUs, configure with `-DANNUL_BACKEND_CATALYST_CUDA=ON -DANNUL_BUILD_DORY2_SERVE=ON`,
compile `keel/src/catalyst_dory2_kernels.cu` into a `.cubin` via `nvcc -O3 -cubin`,
and pass `--device cuda --cubin <path>`.

For Intel Xe2 GPUs, configure with `-DANNUL_BACKEND_CATALYST_ZE=ON -DANNUL_BUILD_DORY2_SERVE=ON`,
compile `keel/src/ze/dory2_bmg_g31.cl` into a `.zebin` via `ocloc`, and pass
`--device ze --zebin <path>` (optionally `--ze-pci-bdf <bdf>`).

For CPU-only hosts and macOS verification, omit GPU backend flags and run
with `--device cpu` (or `auto` fallback to `cpu`):

```sh
cmake -S . -B build-dory2-cpu -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BUILD_DORY2_SERVE=ON -DANNUL_BUILD_DORY2_TESTS=ON -DANNUL_BUILD_TESTS=ON
cmake --build build-dory2-cpu --target annul_dory2_serve -j
./build-dory2-cpu/annul_dory2_serve \
  --device cpu --model "${DORY2_DIR:?set DORY2_DIR}" \
  --serve --host 127.0.0.1 --port 8197
```

### Verification & Hygiene

```sh
ctest --test-dir build-dory2-aql --output-on-failure \
  -R '^(annul_dory2_|annul_ast_audio_tagger_test|annul_gemma4_media_ingest_test|annul_gemma4_mm_cache_test|annul_gemma4_mm_encoder_test|annul_nano_mm_server_test)'
python3 tools/ci/apache_hygiene_check.py --full-tree --binary build-dory2-aql/annul_dory2_serve
```

## HTTP Serving Contract

`annul_dory2_serve` serves over `HttpEdge` (`max_body_bytes = 32 MiB` by default,
overridable via `--max-body-bytes`):

- Discovery & runtime controls: `GET /health`, `GET /props`, `GET /slots`,
  `GET /v1/models`, `POST /tokenize`, `POST /cache/reclaim`.
- OpenAI chat & completions: `POST /v1/chat/completions`, `POST /v1/completions`,
  `POST /completion` (Dory 2.0 ChatML + `<think>`/`</think>`, OpenAI `image_url`,
  `input_audio`, `image`, `audio`, `video`, `pdf`/`document` parts, top-level
  `media[]`, `loops`/`loop_passes`, `enable_thinking`, `option_token_ids`,
  `compute_z3_full`, `dory_telemetry`, `verdict_option_logits`, and SSE `stream`).
- Dory state & scoring primitives: `POST /v1/dory/snapshot`,
  `POST /v1/dory/rewind`, `POST /v1/dory/score`, `POST /v1/dory/generate`
  (returns HTTP `501` when the active backend sets `kSupportsCausalRewind == false`).
- Decision scoring: `POST /v1/decide`, `POST /v1/advise`, `POST /v1/systemone`,
  `POST /v1/decisions` (option-token logprobs over text and multimodal inputs).

At capacity, callers receive HTTP `503` with `Retry-After` rather than an
unbounded server queue. Peer resets surface via `transport_cancelled()` (`499`)
and roll back uncommitted slot progress. Keep loopback binding for local use;
scope authorization (`--require-auth-scope`, `--scope-hmac-key`) protects
cached prefixes by namespace and is not a substitute for gateway authentication.

## Execution & Multimodal Contract

Reference architecture: `Dory2ForCausalLM` (`52` layers in a `14/24/14`
partition: `23` Gated DeltaProduct (GDP) linear-attention layers, `6` full-attention
layers at indices `5, 12, 19, 26, 33, 42`, and `23` ReLU-squared MLP layers;
`hidden_size = 3072`, `vocab_size = 131072`, `n_recurrent_loops = 4` with
per-request `loops` in `1..4`, `bos = 1`, `eos = pad = 11`, `<|im_start|> = 10`,
`<think> = 12`, `</think> = 13`).

- **Multimodal Tokens & Placeholder Masking:** Reserved vocabulary slots
  `<SPECIAL_18>`..`<SPECIAL_24>` bind to Dory 2.0 media delimiters (`18 = BOI`,
  `19 = EOI`, `20 = image`, `21 = BOA`, `22 = EOA`, `23 = audio`, `24 = video`).
  Every soft-token position (`multimodal_mask[t] == 1`) is masked to `pad_id = 11`
  during embedding lookup and replaced by scattered `H = 3072` embeddings in
  `inputs_embeds`; neither CPU nor GPU engines index `embed_tokens` at soft slots.
- **Provenance-Tracked Prompt Tokenization & Untrusted Text Sanitization:**
  ChatML (`messages[]`) and decision (`/v1/decide`, `/v1/advise`, `/v1/systemone`,
  `/v1/decisions`) prompts separate template bytes from request/document content
  via `kps::keel::ContentSpan` and `kps::keel::tokenize_rendered` so control
  tokens (`<|im_start|>`, `<|im_end|>`, `<s>`, `</s>`, `<SPECIAL_18>`..`<SPECIAL_255>`)
  are parsed only where emitted by the server template, never from user text.
  All extracted PDF text (`pdftotext`) and AST audio-event sidecar labels are
  additionally sanitized via `sanitize_dory2_untrusted_text`.
- **Dual Encoders, `H = 3072` Projection & Memory Bounding:**
  `--vision-backend <auto|pixtral|gemma4>` defaults to `auto` (Pixtral `3072`-dim
  for visual inputs when `--pixtral-vision` is loaded, else Gemma-4 `1536`-dim
  when `--mm-gemma4-dir` is loaded). `Dory2MmProjector` maps `1536 -> 3072` via
  learned checkpoint projector weights (`--mm-projector`) or a deterministic
  norm-preserving orthogonal expansion whose default target RMS auto-calibrates
  to Dory 2.0's measured `embed_tokens` RMS unless overridden via `--mm-embed-rms`.
  Raw audio uses the Gemma-4 audio conformer; MP4/MKV/WebM video extracts frames
  and `<= 15s` 16 kHz mono PCM audio chunks via FFmpeg (`include_audio: true`
  fails closed with HTTP `400` if neither audio tower nor AST sidecar is active).
  All Pixtral auxiliary UMA allocations account against `--max-vram-mib`, and
  host `MADV_DONTNEED` (`advise_dontneed_all()`) runs after staged encodes and
  weight uploads to bound host page-cache RSS.
- **Epoch-Fenced Prefix Cache & `rewind_slot` Safety:**
  `Dory2AqlEngine`, `Dory2ZeEngine`, and `Dory2CpuEngine` support `snapshot_slot` / `rewind_slot`
  over GDP state and slot position, while the 6 full-attention layers append
  causally at `[pos .. pos + T)` in-place. Each slot maintains a monotonic
  `slot_epoch`; any `reset_slot` or prefill write at `write_pos < sealed_len`
  increments `slot_epoch` and invalidates overwritten cache entries (`e.sealed_len > write_pos`)
  while preserving intact earlier prefixes (`e.sealed_len <= write_pos`). Cross-request
  rewind succeeds only when `(slot_id, slot_epoch)` matches, `lcp <= slot.pos`,
  and the cached prefix key (hashing model/adapter/vision backend/encoder/projector
  digests, `mm_embed_rms`, dtypes, `loops`, scope namespace, tokens, and media
  spans) matches completely.
