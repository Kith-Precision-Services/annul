// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Offline Intel Xe2 Battlemage (bmg-g31 / bmg-g21) Muse Glimmer 1.5
// Umbrella Kernel Export TU.
//
// Compiled strictly offline via:
//   ocloc compile -file keel/src/ze/muse_ze_kernels.cl -device bmg-g31 \
//     -options '-cl-std=CL3.0 -cl-intel-greater-than-4GB-buffer-required -I keel/src/ze' \
//     -output muse_bmg_g31

#include "muse_core_ze.cl"
#include "muse_mxfp4_ze.cl"
#include "muse_fitq2_ze.cl"
#include "muse_q8_bf16_ze.cl"
#include "muse_attn_ze.cl"
#include "muse_extras_ze.cl"
#include "muse_dflash_tq4_ze.cl"
#include "muse_vision_ze.cl"
