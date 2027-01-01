// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// One INT8 matrix. Pieces of 128 columns x 128 inputs (R columns x 128 / R * 128 inputs a step) stand in one line that is cut into
// gridDim.x equal pieces, one block a multiprocessor (as down.hpp). NB buffers keep NB - 1 steps under way.
#pragma once

namespace kps::keel::muse_kernels {
template <int R>
struct alignas(128) Q8LineBuf {
  static constexpr int C = 128 / R;
  alignas(16) uint4 x[C][64][8];
  alignas(16) uint4 w[C][R][8];
  alignas(16) float xd[C][64][4];
  alignas(16) uint16_t wd[C][R][4];
};
template <int R, int NB>
struct alignas(128) Q8LineShared {
  Q8LineBuf<R> b[NB];
};

template <int R, int NB, bool Split = false, int NR = 64>  // NR: rows, 64 or 32
__device__ __forceinline__ void q8_mm_line(Q8LineShared<R, NB>& sm, const uint8_t* __restrict__ kw, const uint16_t* __restrict__ kwd,
                                           int32_t kws, const int8_t* __restrict__ x8, const float* __restrict__ x8d, float* __restrict__ y,
                                           int32_t M, int32_t N, int32_t K, int32_t off, int32_t stride, float* __restrict__ parts,
                                           uint32_t* __restrict__ done) noexcept {
  constexpr int32_t C = 128 / R, NW = R / 16, NH = NR / 8;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3, wi = wave % NW,
                wj = wave / NW;
  const int32_t nk = (K >> 7) / C, n_blk = N / R, np = static_cast<int32_t>(gridDim.x), me = static_cast<int32_t>(blockIdx.x),
                total = n_blk * nk;
  const int32_t beg = static_cast<int32_t>(static_cast<int64_t>(total) * me / np),
                end = static_cast<int32_t>(static_cast<int64_t>(total) * (me + 1) / np);
  const Fitq2Fast<3, 4> f(lane);  // for the places of the inputs only
  auto addr = [&](int32_t row, int32_t ks) { return static_cast<size_t>(row) * K + (ks << 7); };
  auto load = [&](int32_t pos) __attribute__((always_inline)) {
    if (pos < end) {
      auto& b = sm.b[(pos - beg) % NB];
      const int32_t blk = pos / nk, ks = (pos - blk * nk) * C, c = tid & 7;
#pragma unroll
      for (int32_t p = 0; p < 2 * C; ++p) {
        const int32_t i = (tid >> 3) + p * 32, j = i >> 6, r = i & 63;
        if (NR == 32 && (p & 1)) continue;
        muse_fitq2_cp_async_16_z(&b.x[j][r][fitq2_x_slot(r, c)], x8 + static_cast<size_t>(r < M ? r : 0) * K + ((ks + j) << 7) + (c << 4),
                                 r < M);
      }
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t i = (tid >> 3) + p * 32, j = i / R, r = i % R;
        muse_fitq2_cp_async_16(&b.w[j][r][fitq2_x_slot(r, c)], kw + addr((blk)*R + r, ks + j) + (c << 4));
      }
      if (tid < 64 * C) {
        const int32_t j = tid >> 6, r = tid & 63;
        muse_fitq2_cp_async_16_z(reinterpret_cast<uint4*>(b.xd[j][r]), x8d + static_cast<size_t>(r < M ? r : 0) * (K >> 5) + (ks + j) * 4,
                                 r < M);
      }
      if (tid >= 128) {
        const int32_t j = (tid - 128) / R, r = (tid - 128) % R;
        cp_async_8f(b.wd[j][r], kwd + static_cast<size_t>((blk)*R + r) * kws + (ks + j) * 4);
      }
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(beg + i);
  float V[NH][4] = {};
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
#pragma unroll 1
  for (int32_t pos = beg; pos < end; ++pos) {
    muse_fitq2_cp_async_wait<NB - 2>();
    sync_first(256);
    load(pos + NB - 1);
    {
      const auto& b = sm.b[(pos - beg) % NB];
      const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(b.x[wj]);
      const uint2* __restrict__ w2 = reinterpret_cast<const uint2*>(b.w[wj]) + wi * 256;
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        const uint2 lo = w2[f.xo[c]], hi = w2[128 + f.xo[c]];
        const float w0 = dev_f16_to_f32(b.wd[wj][wi * 16 + gid][c]), w1 = dev_f16_to_f32(b.wd[wj][wi * 16 + gid + 8][c]);
#pragma unroll
        for (int32_t h = 0; h < NH; ++h) {
          const int32_t r = h * 8 + t4 * 2;
          const float d0 = b.xd[wj][r][c], d1 = b.xd[wj][r + 1][c];
          int32_t I[4];
          mma_sx(I, lo, hi, x2[h * 128 + f.xo[c]], z);
#pragma unroll
          for (int32_t q = 0; q < 4; ++q)
            V[h][q] = fmaf(((q & 2) ? w1 : w0) * ((q & 1) ? d1 : d0), __int_as_float(I[q]) - 12582912.0f, V[h][q]);
        }
      }
    }
    const int32_t blk = pos / nk;
    if (pos + 1 != end && pos + 1 != (blk + 1) * nk) continue;
    float a[NH * 4];
#pragma unroll
    for (int32_t i = 0; i < NH * 4; ++i) {
      a[i] = V[i >> 2][i & 3];
      V[i >> 2][i & 3] = 0.0f;
    }
    float* __restrict__ to = y;
    if constexpr (Split) {
      const int32_t i = me - line_pieces(blk, nk, total).first;
      if (i > 0) to = parts + (i - 1) * kSplitCopy;
    } else if (!fitq2_join_even(parts, done, blk, nk, total, np, 256, a)) continue;
    if constexpr (C > 1) {  // the warps with the other input chunks hand over their sums
      __shared__ float4 s_sum[8][256 - NW * 32];
#pragma unroll
      for (int32_t h = 0; h < NH; ++h)
        if (wj) s_sum[h][tid - NW * 32] = make_float4(a[4 * h], a[4 * h + 1], a[4 * h + 2], a[4 * h + 3]);
      sync_first(256);
      if (wj == 0)
#pragma unroll
        for (int32_t h = 0; h < NH; ++h)
#pragma unroll
          for (int32_t j = 1; j < C; ++j) {
            const float4 v = s_sum[h][tid + (j - 1) * NW * 32];
            a[4 * h] += v.x;
            a[4 * h + 1] += v.y;
            a[4 * h + 2] += v.z;
            a[4 * h + 3] += v.w;
          }
      sync_first(256);
      if (wj != 0) continue;
    }
#pragma unroll
    for (int32_t h = 0; h < NH; ++h) {
      const int32_t r = h * 8 + t4 * 2;
      float* o = to + static_cast<size_t>(r) * stride + off + blk * R + wi * 16 + gid;
      if (r < M) {
        o[0] = a[4 * h];
        o[8] = a[4 * h + 2];
      }
      if (r + 1 < M) {
        o[stride] = a[4 * h + 1];
        o[stride + 8] = a[4 * h + 3];
      }
    }
  }
}
}  // namespace kps::keel::muse_kernels
