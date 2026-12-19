<!-- SPDX-License-Identifier: Apache-2.0 -->
# Demand-backed global KV: candidate and qualification guide

This is an opt-in memory policy, **not** a production speed or model-quality claim.
The maximum context, shared token budget, format, sampling and admission limits
are not knobs for this comparison. Changing them makes a different experiment.
The existing Mistral defaults and its CLI are independent.

## Enablement

Use `--elastic-global-kv` on the Hearth AQL server, Inkling server or executor,
or Gemma 4 E2B Nano server. Leave it out to use the existing fixed path.
For split Inkling deployments the argument belongs on the **executor**.
For Catalyst CUDA configure both `ANNUL_BACKEND_CATALYST_CUDA=ON` and
`ANNUL_CUDA_KV_VMM=ON` and provide a CUDA driver header. Driver symbols
are resolved dynamically. An unavailable VMM path must not be reported as
sparse or silently labeled as an elastic result.

| Layout | Physical ownership and limits |
|---|---|
| Mistral AQL | Existing separate payload and index bands; single-plane support retained. |
| Hearth AQL | One page number covers all full-attention visits. Keep the lowest 512-page band backed to amortize short requests. Other bands retire when empty. No live-page migration in this path. |
| Vellum and Inkwell AQL | One flat physical page per visit. Pack low indices first. Use fixed GPU addresses and CPU aliases only during fenced compaction. |
| Vellum and Inkwell CUDA VMM | Same flat page lifecycle, rounded to device granularity. The memory handles and their virtual ranges have separate lifetimes. |
| Vellum and Inkwell Metal | Fenced growth of paired contiguous buffers, invalidating captured addresses before retirement. Shrink with hysteresis; growth needs transient space for both generations. |
| Tetractys Nano | Grow full-attention buffers by subchunk for physical producers only. Clear on slot reset. Live prefix checkpoints keep capacity; not a global shared sparse pool. CPU, Metal and Vulkan have distinct storage paths. |

SWA rings, weights, scale planes, draft caches and scratch are not counted as
freed global payload. Vellum's reserved/backed payload fields exclude scales.
Hearth's `backed_global_kv_bytes` includes scale planes. Nano's
`elastic_full_bytes` covers current full-attention allocation, not transient
migration peaks. Confirm physical memory separately on the device. A free
logical page or a theoretical ceiling is not a measurement of bytes released.

## Release gate per model, build and device

1. Record the old binary, kernel bundle, model and adapter identities, complete
   arguments, launch owner, routing and rollback. Drain before changing owner.
2. Use one model at a time. Compare the old release to the candidate, and the
   same candidate with and without the switch. Use matching compilers, clocks,
   prompts, histories, batch sizes, adapters and cache states.
3. Record cold prefill, time to first visible token, warm append and cached
   count, per-caller and aggregate decode. Exercise concurrent and sparse
   traffic, the maximum lane count, and the return to single-caller work.
4. Cross a physical band boundary under speculative rollback, cancel, seal,
   evict, reuse, reset and allocation failure. Verify sibling outputs and
   after-fence memory. Include release of the final reference and regrowth.
   Test mixed visual/audio spans on Nano, including sliding-window wrap.
5. No promotion on unresolved correctness, memory, stability or performance
   regression. Keep the old launch as recovery, never a second active owner.
   Validate restart selection and the routed result before changing a public
   performance claim.
