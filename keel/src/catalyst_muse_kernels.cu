// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline NVIDIA Blackwell / Ampere+ (.cubin) Muse Glimmer 1.5 Kernel Export TU.
//
// Composes `catalyst_muse_kernels.hip` (which composes `muse_aql_kernels.hpp` +
// `hearth_aql_kernels.hpp` via `gpu_compat.hpp`) so one clean-room kernel source
// compiles identically for both AMD RDNA3.5 (.hsaco) and NVIDIA sm_86+/sm_120 (.cubin).
//
// Build offline:
//   nvcc -cubin -arch=sm_120 -O3 -std=c++20 -Ikeel/include \
//     keel/src/catalyst_muse_kernels.cu -o muse_sm120.cubin

#include "catalyst_muse_kernels.hip"

// Kernel ABI sentinel stamped into every Muse .cubin so annul_muse_serve rejects
// mismatched pre-built or stale .cubin files cleanly before running any kernel
// (covers Wave 6 304-byte MuseDFlash2TreeBuildArgs + m64 head + FITQ2-v2 ABI).
extern "C" __global__ void k_muse_abi_v2() {}
