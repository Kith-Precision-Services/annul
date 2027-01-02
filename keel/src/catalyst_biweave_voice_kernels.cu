// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 NVIDIA CUDA (`sm_86`) Kernel Translation Unit for Biweave Voice.
// Compile offline with nvcc:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++20 --expt-relaxed-constexpr -arch=sm_86 --cubin \
//     --ptxas-options=-v -Ikeel/include keel/src/catalyst_biweave_voice_kernels.cu \
//     -o biweave_voice_sm86.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

#include "kps/keel/biweave_voice_kernels.hpp"
