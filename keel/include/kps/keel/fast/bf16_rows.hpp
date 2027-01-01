// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

#include "kps/keel/hearth_aql_kernels.hpp"

namespace kps::keel::hearth_kernels {
extern "C" __global__ void __launch_bounds__(128)
    k_fast_bf16_m64(const uint16_t* __restrict__ W, const float* __restrict__ bias, const uint16_t* __restrict__ X_bf16,
                    float* __restrict__ Y, int32_t M, int32_t N, int32_t K, int32_t add_residual, float* parts, uint32_t* done) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = K >> 5;

  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int32_t load_row = tid >> 1;
  const int32_t load_half = tid & 1;
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  for (int32_t blk = nblk * static_cast<int32_t>(blockIdx.z) / static_cast<int32_t>(gridDim.z);
       blk < nblk * static_cast<int32_t>(blockIdx.z + 1) / static_cast<int32_t>(gridDim.z); ++blk) {
    const int32_t k0 = blk << 5;
    if (g_m < M) {
      const uint4* xp4 = reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(g_m) * static_cast<size_t>(K) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = xp4[0];
      dp4[1] = xp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u);
      dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (g_n < N) {
      const uint4* wp4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(g_n) * static_cast<size_t>(K) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);
      dp4[0] = wp4[0];
      dp4[1] = wp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u);
      dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2], b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) b_frag[j] = dev_ld_bf16_frag16(&sB[wn + j * 16 + l16][ko]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { acc[i][j] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a_frag[i], b_frag[j], acc[i][j]); }
      }
    }
    __syncthreads();
  }

  float all[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) all[i] = reinterpret_cast<const float*>(&acc[i >> 4][(i >> 3) & 1])[i & 7];
  if (!kps::keel::muse_kernels::fitq2_join_parts(parts, done, static_cast<int32_t>(blockIdx.y * gridDim.x + blockIdx.x), 128, all,
                                                 static_cast<int32_t>(gridDim.z), static_cast<int32_t>(blockIdx.z)))
    return;
#pragma unroll
  for (int i = 0; i < 32; ++i) reinterpret_cast<float*>(&acc[i >> 4][(i >> 3) & 1])[i & 7] = all[i];
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
      const float bv = bias ? bias[out_n] : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + out_n;
          const float v = acc[i][j][k] + bv;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}
}  // namespace kps::keel::hearth_kernels
