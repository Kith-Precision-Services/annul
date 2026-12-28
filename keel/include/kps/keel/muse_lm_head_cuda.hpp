// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Word scoring over the 2-bit planes for sm_80+, up to 32 rows in one read of the planes.
//
// It gives the same bits as k_muse_lm_head_2b_score_batch: the same tensor-core products are added in the same order.
// That kernel fetched its input rows from L2 and passed the unpacked weights through shared memory, with two barriers,
// for every 64 columns. Here planes and inputs for the next tile arrive while this one multiplies, weights are
// unpacked straight into registers, and there is one barrier for 128 columns. 128 words a workgroup instead of 64 halves the
// input reads.

#pragma once

#include "kps/keel/muse_cuda_prims.hpp"

#if defined(__CUDACC__) && defined(VELLUM_DEVICE_KERNELS_ONLY)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ float muse_lm_head_f16_to_f32(uint16_t h) noexcept {
  float f;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f) : "h"(h));
  return f;
}

// Weights are the Lloyd-Max levels 0.4528 and 1.5104 with a sign, as FP16 (muse_lm2b_pair_fp16x2). Their bytes sit in two
// registers and a byte permute picks them, so no table is read: a table in constant memory cost 9 ms a call.
// A thread's four pairs of weights lie in bits 0 and 1 of the four bytes of a plane word (shifted by its place). `mix` has
// the size bits there and the sign bits (one is plus) above them, so a weight is named by bits 0 and 2 or by bits 1 and 3 of
// a byte: 0, 1, 4 or 5. That is its low byte in the permute's eight, and two more its high byte.
__device__ __forceinline__ uint32_t muse_lm2b_mix(uint32_t sign, uint32_t size, uint32_t bit0) noexcept {
  return ((size >> bit0) & 0x03030303u) | (__funnelshift_r(sign, sign, bit0 + 30u) & ~0x03030303u);
}
// Selectors for the pairs in bytes 0 and 2, one in each half; those in bytes 1 and 3 for `odd`.
__device__ __forceinline__ uint32_t muse_lm2b_selectors_even(uint32_t mix) noexcept {
  return ((mix & 0x00050005u) | ((mix << 7) & 0x05000500u)) * 0x11u + 0x20202020u;
}
__device__ __forceinline__ uint32_t muse_lm2b_selectors_odd(uint32_t mix) noexcept {
  return (((mix >> 8) & 0x00050005u) | ((mix >> 1) & 0x05000500u)) * 0x11u + 0x20202020u;
}
__device__ __forceinline__ uint32_t muse_lm2b_pair(uint32_t levels_minus, uint32_t selector) noexcept {
  uint32_t v;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(v) : "r"(levels_minus), "r"(0x3E370A3Eu), "r"(selector));
  return v;
}

// Grid: ((V + 127) / 128, 1, 1), Block: 128. Needs words_per_row % 16 == 0 and 16-byte aligned planes and inputs.
// `hi` is known when this is built: tensor steps for rows 16 to 31 took their time also where they were switched off.
struct MuseLmScoreShared {
  static constexpr int32_t kPlaneWords = 16;  // planes come 64 bytes a row at a time: in smaller pieces the open lines of all
                                              // groups outgrow the L2 and are read four times over
  static constexpr int32_t kTileCols = 128;   // inputs come 128 columns at a time and stay in the L2
  alignas(16) uint32_t p0[2][128][kPlaneWords];
  alignas(16) uint32_t p1[2][128][kPlaneWords];
  alignas(16) uint16_t x[2][32][kTileCols];
};

template <bool hi>
__device__ __forceinline__ void muse_lm_head_2b_score_rows(
    MuseLmScoreShared& sh,
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) noexcept {
  constexpr int32_t kPlaneWords = MuseLmScoreShared::kPlaneWords, kTileCols = MuseLmScoreShared::kTileCols;
  constexpr int32_t kTileWords = kTileCols / 32;
  constexpr int32_t kColSlices = kTileCols / 8;    // 16-byte slices of 8 inputs
  static_assert(kTileWords == 4 && kColSlices == 16);
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 128;
  if (wg_n >= V || M <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t K = words_per_row * 32;

  // Row r's slices are turned by r, so the eight rows a matrix load reads lie in eight different banks.
  const auto slot = [](int32_t r, int32_t slice) __attribute__((always_inline)) {
    return ((slice + r) & (kColSlices - 1)) * 8;
  };
  const auto fetch_planes = [&](int32_t buf, int32_t pt) __attribute__((always_inline)) {
    const int32_t c = (tid & 3) * 4;  // four threads take one row's 64 bytes
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      const int32_t r = (tid >> 2) + q * 32;
      const bool in = wg_n + r < V;
      const size_t off = in ? static_cast<size_t>(wg_n + r) * words_per_row + pt * kPlaneWords + c : 0u;
      muse_cuda_cp_async_16b(&sh.p0[buf][r][c], plane0 + off, in ? 16 : 0);
      muse_cuda_cp_async_16b(&sh.p1[buf][r][c], plane1 + off, in ? 16 : 0);
    }
    muse_cuda_cp_async_commit();
  };
  // Each thread takes the same slice of rows xr, xr + 8, xr + 16 and xr + 24 of every tile.
  const int32_t xr = tid >> 4;
  const int32_t xc = tid & 15;
  const uint16_t* x_row = x_f16 + static_cast<size_t>(xr) * K + xc * 8;
  const size_t x_step = static_cast<size_t>(K) * 8u;
  const auto fetch_inputs = [&](int32_t buf, int32_t ti) __attribute__((always_inline)) {
    const uint16_t* x = x_row + ti * kTileCols;
#pragma unroll
    for (int32_t q = 0; q < 4; ++q, x += x_step) {
      const int32_t r = xr + q * 8;
      if (q < 2 || hi) muse_cuda_cp_async_16b(&sh.x[buf][r][slot(r, xc)], (r < M) ? x : x_row, (r < M) ? 16 : 0);
    }
    muse_cuda_cp_async_commit();
  };

  float lo_acc[4][4] = {};
  float hi_acc[4][4] = {};
  const int32_t n_tiles = words_per_row / kTileWords;
  constexpr int32_t kPerPlane = kPlaneWords / kTileWords;
  if (n_tiles > 0) {
    fetch_planes(0, 0);
    fetch_inputs(0, 0);
  }
  const uint32_t bit0 = static_cast<uint32_t>(tid4 * 2);
  // 0xBEB70A3E, for a group is one deep. A number the compiler knows, or knows to be the same for all, it copies anew for
  // each pair: one step in eight of the loop.
  const uint32_t levels_minus = 0xBEB70A3Eu + static_cast<uint32_t>(threadIdx.z);

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int32_t cur = ti & 1;
    const int32_t part = ti % kPerPlane;
    const int32_t pbuf = (ti / kPerPlane) & 1;
    if (part == 1) muse_cuda_cp_async_wait<1>();  // the next planes, asked for last, may still be on their way
    else muse_cuda_cp_async_wait<0>();
    __syncthreads();  // this tile is in; nobody still reads the buffers the next ones go to
    if (ti + 1 < n_tiles) fetch_inputs(cur ^ 1, ti + 1);
    if (part == 0) {
      // A commit also where no planes are left: the wait for all but the newest would else let this tile's successor go
      // unread behind it, and once in some ten thousand groups the last columns were multiplied with old inputs.
      if (ti + kPerPlane < n_tiles) fetch_planes(pbuf ^ 1, ti / kPerPlane + 1);
      else muse_cuda_cp_async_commit();
    }
#pragma unroll
    for (int32_t w = 0; w < kTileWords; ++w) {
      uint32_t a[2][4], ah[2][4];
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        const int32_t slice = w * 4 + h * 2 + (lane >> 4);
        const int32_t r = lane & 15;
        muse_cuda_ldmatrix_x4_b16(a[h][0], a[h][1], a[h][2], a[h][3], &sh.x[cur][r][slot(r, slice)]);
        if constexpr (hi) muse_cuda_ldmatrix_x4_b16(ah[h][0], ah[h][1], ah[h][2], ah[h][3], &sh.x[cur][16 + r][slot(16 + r, slice)]);
      }
      uint32_t even[4], odd[4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t row = wave * 32 + t * 8 + gid;
        const uint32_t mix = muse_lm2b_mix(sh.p0[pbuf][row][part * kTileWords + w], sh.p1[pbuf][row][part * kTileWords + w], bit0);
        even[t] = muse_lm2b_selectors_even(mix);
        odd[t] = muse_lm2b_selectors_odd(mix);
      }
      // All four sums take their first half before any takes its second: two steps of one sum behind each other would
      // hold the warp until the first is through.
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint32_t b0 = muse_lm2b_pair(levels_minus, even[t] >> (h * 16));
          const uint32_t b1 = muse_lm2b_pair(levels_minus, odd[t] >> (h * 16));
          muse_cuda_mma_m16n8k16_f32_f16(lo_acc[t], a[h][0], a[h][1], a[h][2], a[h][3], b0, b1, lo_acc[t]);
          if constexpr (hi) muse_cuda_mma_m16n8k16_f32_f16(hi_acc[t], ah[h][0], ah[h][1], ah[h][2], ah[h][3], b0, b1, hi_acc[t]);
        }
      }
    }
  }

#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t n0 = wg_n + wave * 32 + t * 8 + tid4 * 2;
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t n = n0 + j;
      if (n >= V) continue;
      const float sc = muse_lm_head_f16_to_f32(row_scale[n]);
      const auto put = [&](int32_t r, float v) __attribute__((always_inline)) {
        if (r < M) out_scores[static_cast<size_t>(r) * V + n] = v * sc;
      };
      put(gid, lo_acc[t][j]);
      put(gid + 8, lo_acc[t][2 + j]);
      if constexpr (hi) {
        put(gid + 16, hi_acc[t][j]);
        put(gid + 24, hi_acc[t][2 + j]);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_lm_head_2b_score_regb(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
#if defined(__CUDA_ARCH__)
  __shared__ MuseLmScoreShared sh;
  if (M > 16) muse_lm_head_2b_score_rows<true>(sh, plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
  else muse_lm_head_2b_score_rows<false>(sh, plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
#else
  (void)plane0; (void)plane1; (void)row_scale; (void)words_per_row; (void)x_f16; (void)out_scores; (void)M; (void)V;
#endif
}
#endif
#endif  // __CUDACC__ && VELLUM_DEVICE_KERNELS_ONLY
