<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nano qualification and memory accounting

Run from the source root after [configuring a build](SPEC.md):

```sh
cmake --build build-nano -j 4
ctest --test-dir build-nano --output-on-failure
ANNUL_GEMMA4_MODEL_DIR="${GEMMA4_DIR:?set GEMMA4_DIR to the E2B reference directory}" ctest --test-dir build-nano -R '^annul_gemma4_live_model_parity_test$' --output-on-failure
python3 tools/ci/apache_hygiene_check.py --full-tree --binary build-nano/annul_nano_serve
```

The live-model fixture skips with code 77 without the reference model.
A skip does not establish model parity. The fixtures check both sides of
the 512-token attention boundary and 576-row ring wrap, cancellation,
media counts, cache isolation and admission at capacity. A backend compile
or device-free test does not qualify a physical GPU.

The reference profile uses BF16 weights and FP16 KV. It is tolerance-tested
(maximum absolute logit difference below 0.05 against the CPU reference),
not a bitwise guarantee. The optional Q8_0 profile is quantized; its probability
tolerance is not a raw-logit tolerance. See
[the parity fixture](../../../keel/tests/gemma4_text_parity_test.cpp).

Report active device allocations, transient media high-water, host mappings,
staging and resident memory separately. A mapped file size is not resident
memory; on unified-memory systems do not add overlapping counters. A device
allocation reading is not the total memory requirement for a deployment.
Record the backend, model revision, dtype, slot count, context size and media
workload with measurements.
