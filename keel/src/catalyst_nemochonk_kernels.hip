// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline AMDGPU (gfx1151) NemoChonk (Mistral 5 Nano / Flash) Kernel Export TU.
//
// Compiled strictly offline (`clang++ -x hip --cuda-device-only --offload-arch=gfx1151
// --no-gpu-bundle-output`) to emit raw elf64-amdgpu (.hsaco) code objects with
// zero host HIP/HSA runtime dependencies.

#define VELLUM_DEVICE_KERNELS_ONLY 1

#include "kps/keel/nemochonk_aql_kernels.hpp"
#include "kps/keel/dflash2_aql_kernels.hpp"
#include "kps/keel/muse_vision_kernels.hpp"
#include "kps/keel/pixtral_vision_kernels.hpp"
