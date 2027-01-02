// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 AMD AMDGPU (`gfx1151` / `gfx1201`) Kernel Translation Unit for Biweave Voice.
// Compile offline with ROCm clang:
//   /opt/rocm-therock/lib/llvm/bin/clang++ -x hip --offload-device-only --no-gpu-bundle-output \
//     --offload-arch=gfx1151 -O3 -std=c++20 \
//     --rocm-path=/opt/rocm-therock --hip-path=/opt/rocm-therock \
//     --rocm-device-lib-path=/opt/rocm-therock/lib/llvm/amdgcn/bitcode \
//     -Ikeel/include keel/src/catalyst_biweave_voice_kernels.hip -o biweave_voice_gfx1151.hsaco

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "kps/keel/biweave_voice_kernels.hpp"
