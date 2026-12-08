<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul Catalyst — AMD ROCm / HIP Substrate (`gfx1151`)

Clean-room ROCm/HIP device kernels, UMA slab arena, paged KV pools, Wave32 WMMA
GEMM/MoE, ShortConv4, FlashAttn-2, and batched Block-8 DSpark drafter live under
`keel/include/kps/keel/vellum_hip_*.hpp` and are wired into `annul_vellum_executor`
via `cmake/AnnulVellum.cmake`.

Enable with:

```sh
cmake -S . -B build-hip -DANNUL_BACKEND_HIP=ON -DANNUL_HIP_ARCH=gfx1151
```

System runtime dependency: dynamically linked ROCm HIP runtime (`libamdhip64.so`);
zero vendored third-party runtime binaries or GPL kernel patches are included.
