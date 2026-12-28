// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline NVIDIA Ampere+ (sm_86+) Bidirectional Encoder Kernel Export TU.
//
// Composes `encoder_aql_kernels.hpp` (which composes `gpu_compat.hpp`) so one
// clean-room kernel source compiles identically for both AMD RDNA3.5 (.hsaco)
// and NVIDIA sm_86+ (.cubin).
//
// Build offline:
//   nvcc -cubin -arch=sm_86 -O3 -std=c++20 --expt-relaxed-constexpr -Ikeel/include \
//     keel/src/catalyst_encoder_kernels.cu -o encoder_sm86.cubin

#include "kps/keel/encoder_aql_kernels.hpp"
