// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Overlay module: word scoring and the short list alone, so a box with little RAM can add them beside its muse cubin.
// Named after the big module, its kernels take the place of their namesakes there.
//   nvcc -cubin -arch=sm_86 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -Ikeel/include \
//     keel/src/catalyst_muse_lm_head_ext.cu -o muse_lm_head_ext_sm86.cubin

#define VELLUM_DEVICE_KERNELS_ONLY 1

#include "kps/keel/muse_lm_head_cuda.hpp"
#include "kps/keel/muse_shortlist_kernels.hpp"
