// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline NVIDIA Blackwell / Ampere+ (.cubin) NemoChonk (Mistral 5 Nano / Flash)
// Kernel Export TU.
//
// Composes `catalyst_nemochonk_kernels.hip` via `gpu_compat.hpp` so one clean-room
// kernel source compiles identically for both AMD RDNA3.5 (.hsaco) and NVIDIA
// sm_86+/sm_120/sm_121a (.cubin).
//
// Build offline:
//   nvcc -cubin -arch=sm_121a -O3 --use_fast_math -std=c++20 -Ikeel/include -Ikeel/src \
//     keel/src/catalyst_nemochonk_kernels.cu -o nemochonk_sm121a.cubin

#define ANNUL_DFLASH2_INCLUDE_BIDIR_ATTN_CUDA 1
#include "catalyst_nemochonk_kernels.hip"
