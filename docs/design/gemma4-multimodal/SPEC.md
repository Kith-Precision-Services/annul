<!-- SPDX-License-Identifier: Apache-2.0 -->
# Tetractys Nano / Gemma 4 E2B: annul_nano_serve

Build from the Annul repository root with CMake and a C++20 compiler.
The engine does not include weights. Set NANO_BUNDLE to a local compatible
Safetensors bundle directory or GGUF. For decision scoring use a Nano bundle
containing the choice head and its configuration, not a bare text checkpoint.

```sh
cmake -S . -B build-nano -DCMAKE_BUILD_TYPE=Release -DANNUL_BUILD_TESTS=ON -DANNUL_BUILD_GEMMA4_SERVE=ON -DANNUL_BACKEND_CATALYST_METAL=ON
cmake --build build-nano --target annul_nano_serve -j 4
./build-nano/annul_nano_serve --model "${NANO_BUNDLE:?set NANO_BUNDLE}" --device metal --host 127.0.0.1 --port 8140 --slots 4 --ctx 4096 --prefill-chunk 64
```

Use a separate build directory for each backend. For CPU omit the Metal option
and pass `--device cpu`. For Vulkan replace the Metal option with
`-DANNUL_BACKEND_VULKAN=ON`, install the Vulkan headers, loader and
`glslangValidator`, then pass `--device vulkan`. For NVIDIA use
`-DANNUL_BACKEND_CATALYST_CUDA=ON`, build the kernels for the card and pass both:

```sh
nvcc -O3 -cubin -arch=sm_121 keel/src/catalyst_gemma4_kernels.cu -o gemma4_sm_121.cubin
./build-nano/annul_nano_serve --model "${NANO_BUNDLE:?set NANO_BUNDLE}" --device cuda --cubin gemma4_sm_121.cubin
```

`--device cuda` without `--cubin` is refused. See `--help` for device selection,
weight formats, model alias, routing assets and media limits.

From another terminal:

```sh
curl -fsS http://127.0.0.1:8140/health
curl -fsS http://127.0.0.1:8140/v1/models
```

Use the returned alias for `POST /v1/chat/completions`. Decision and advisory
requests use `POST /v1/decide` and `POST /v1/advise`. See
[the server fixtures](../../../serve/tests/nano_mm_server_test.cpp) for request examples.
At capacity, callers receive HTTP 503 with Retry-After rather than a server queue.
Keep the default loopback binding for local use. Cache scope is not a substitute
for endpoint authentication. Use an authenticated gateway for network exposure.

## Execution contract

Reference architecture: [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53).
The 35-layer decoder has eight query heads and one KV head. Sliding layers use
256-dimensional heads, a 512-token window and default RoPE. Full layers use
512-dimensional heads and proportional RoPE pairing channels i and i+256 for
i=0..63. Layers 15–34 share the earlier KV producers by type: layer 13 for
sliding and layer 14 for full. Prefill subchunks are limited to 64 rows so the
576-row sliding ring retains the history needed by each new query.

Use the actual number of pooled image patches and valid subsampled audio frames,
not the padded capacity. For example a square image with a 280-row budget
produces 256 projected rows plus its two delimiters. Media placeholders use
the pad ID for token and per-layer embedding lookups. Ordered media content,
processing parameters, model and adapter identity, loop depth, KV profile and
scope distinguish reusable prefixes. Never publish an incomplete media span.

[Qualification and memory accounting](GATE_RESULT.md)
