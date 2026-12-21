// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline AMDGPU (gfx1151) Muse Glimmer 1.5 Kernel Export TU.
//
// Compiled strictly offline (`clang++ -x hip --cuda-device-only --offload-arch=gfx1151
// --no-gpu-bundle-output`) to emit raw elf64-amdgpu (.hsaco) code objects with
// zero host HIP/HSA runtime dependencies.

#define VELLUM_DEVICE_KERNELS_ONLY 1
// Dedicated: only this TU sets it, so the Had128 S4 pack entry exists solely where
// both muse_aql_kernels.hpp and muse_hads4_kernels.hpp are already present.
#define MUSE_HADPACK_GQA16_FA2_TQ4_W8 1

#include "kps/keel/muse_aql_kernels.hpp"
#include "kps/keel/muse_hads4_kernels.hpp"
#include "kps/keel/muse_solospec_verify_kernel.hpp"

#if defined(MUSE_HADPACK_GQA16_FA2_TQ4_W8)
// HIP-only Had128 S4 pack variant of k_muse_gqa16_prefill_fa2_tq4_w8: same FA2 body,
// but the epilogue packs gated output into signed int4 [-7..+7] + FP32 scale + gsum
// (one 128-dim group per (row, head)) instead of f32/f16/bf16.
extern "C" __global__ void __launch_bounds__(256) k_muse_hadpack_gqa16_fa2_tq4_w8(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float clip) {
  kps::keel::muse_kernels::muse_fa2_tq4_w8_amd_epilogue<1>(qkvg, k_cache, v_cache, nullptr, nullptr, nullptr,
      out_q4, out_d, out_gsum, clip,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes);
}
#endif
