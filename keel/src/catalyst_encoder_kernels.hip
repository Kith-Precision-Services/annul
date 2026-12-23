// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline AMDGPU (gfx1151) Bidirectional Encoder Kernel Export TU.
//
// Compiled strictly offline:
//   clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output
//   -O3 -I keel/include -c keel/src/catalyst_encoder_kernels.hip -o encoder_gfx1151.hsaco

#include "kps/keel/encoder_aql_kernels.hpp"
