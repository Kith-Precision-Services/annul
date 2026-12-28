// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Overlay module: the drafter's packed attention alone, beside the muse cubins.
//   nvcc -cubin -arch=sm_86 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -Ikeel/include \
//     keel/src/catalyst_muse_dflash_attn_ext.cu -o muse_dflash_attn_ext_sm86.cubin

#define VELLUM_DEVICE_KERNELS_ONLY 1

#include "kps/keel/muse_dflash_attn_cuda.hpp"
