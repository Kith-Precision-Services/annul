// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// One matrix (code 3). All chunks (16 * NW columns x 128 inputs) stand in one line that is cut into gridDim.x equal pieces, one block a
// multiprocessor. NB buffers: NB - 1 chunks, also those of the next group, are on their way while one is multiplied or written out.
// Pieces [first, first + n) of an even cut of `total` chunks into 128 that touch the nk chunks of group blk. A kernel that reads a matrix's
// result can add these partial sums itself, which spares the blocks the exchange: copy 0 stands in y, copy i > 0 in more + (i - 1) *
// kSplitCopy.
#pragma once

namespace kps::keel::muse_kernels {
struct Pieces {
  int32_t first, n;
};
__device__ __forceinline__ Pieces line_pieces(int32_t blk, int32_t nk, int32_t total) noexcept {
  const uint32_t lo = static_cast<uint32_t>(blk * nk), t = static_cast<uint32_t>(total), a = ((lo + 1u) * 128u - 1u) / t,
                 b = ((lo + nk) * 128u - 1u) / t;
  return {static_cast<int32_t>(a), static_cast<int32_t>(b - a) + 1};
}
constexpr size_t kSplitCopy = 64u * 6656u;
template <int NW>
struct alignas(128) LineBuf {
  alignas(16) uint4 x[64][8];
  alignas(16) uint32_t w[NW][kR8Words];
  alignas(16) float2 ds[64];
};
template <int NW, int NB>
struct alignas(128) LineShared {
  LineBuf<NW> b[NB];
};

template <int NW, int NB, bool Split = false, int NR = 64>  // NR: rows, 64 or 32
__device__ __forceinline__ void fitq2_mm_line(LineShared<NW, NB>& sm, const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff,
                                              const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, float* __restrict__ y,
                                              int32_t M, int32_t N, int32_t K, int32_t off, int32_t stride, float* __restrict__ parts,
                                              uint32_t* __restrict__ done) noexcept {
  constexpr uint32_t kTW = 28u;
  constexpr int32_t kThreads = NW * 32, NT = NR / 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3, c8 = tid & 7,
                mr0 = tid >> 3;
  const int32_t nk = K >> 7, n_blk = N / (16 * NW), np = static_cast<int32_t>(gridDim.x), me = static_cast<int32_t>(blockIdx.x),
                total = n_blk * nk;
  const int32_t beg = static_cast<int32_t>(static_cast<int64_t>(total) * me / np),
                end = static_cast<int32_t>(static_cast<int64_t>(total) * (me + 1) / np);
  const Fitq2Fast<3, 4> mul(lane);
  const uint32_t s0 = r8_slot(lane) * 4u, s1 = r8_slot(32 + lane) * 4u, tile = static_cast<uint32_t>(t4 >> 1) * kR8Odd;
  if (tid < 64 && tid >= M)
#pragma unroll
    for (int32_t i = 0; i < NB; ++i) sm.b[i].ds[tid] = make_float2(0.0f, 0.0f);
  auto load = [&](int32_t pos) __attribute__((always_inline)) {
    if (pos < end) {
      auto& b = sm.b[(pos - beg) % NB];
      const int32_t blk = pos / nk, ks = pos - blk * nk;
#pragma unroll
      for (int32_t i = 0; i < (512 + kThreads - 1) / kThreads; ++i) {
        const int32_t mr = mr0 + i * (kThreads / 8);
        if (mr < NR)
          muse_fitq2_cp_async_16_z(&b.x[mr][fitq2_x_slot(mr, c8)], x_q8 + static_cast<size_t>(mr < M ? mr : 0) * K + (ks << 7) + (c8 << 4),
                                   mr < M);
      }
      const uint32_t* __restrict__ p = tiles + static_cast<size_t>((blk * NW + wave)) * (static_cast<size_t>(K >> 4) * kTW) +
                                       static_cast<size_t>(ks) * 8u * kTW + lane * 4;
      muse_fitq2_cp_async_16(&b.w[wave][s0], p);
      if (lane < 24) muse_fitq2_cp_async_16(&b.w[wave][s1], p + 128);
      if (tid < 64 && tid < M) cp_async_8f(&b.ds[tid], x_ds + static_cast<size_t>(tid) * nk + ks);
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(beg + i);
  float G[NT][8] = {};
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
#pragma unroll 1
  for (int32_t pos = beg; pos < end; ++pos) {
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(pos + NB - 1);
    const auto& b = sm.b[(pos - beg) % NB];
    {
      const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(b.x);
      const uint32_t* __restrict__ w = b.w[wave] + tile;
      int32_t I[NT][2][4];
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        uint32_t g[4];
        r8_decode(mul, w + static_cast<uint32_t>(c) * kR8Pair, g);
#pragma unroll
        for (int32_t t = 0; t < NT; ++t) {
          const uint2 p = x2[t * 256 + mul.xo[c]], q = x2[t * 256 + 128 + mul.xo[c]];
          mma_step(c == 0, I[t][0], p, q, g[0], g[1], z);
          mma_step(c == 0, I[t][1], p, q, g[2], g[3], z);
        }
      }
#pragma unroll
      for (int32_t t = 0; t < NT; ++t) r8_add(G[t], I[t], b.ds, t * 16 + gid);
    }
    const int32_t blk = pos / nk;
    if (pos + 1 != end && pos + 1 != (blk + 1) * nk) continue;
    float a[NT * 8];
#pragma unroll
    for (int32_t t = 0; t < NT; ++t)
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        a[8 * t + i] = G[t][i];
        G[t][i] = 0.0f;
      }
    float* __restrict__ to = y;
    if constexpr (Split) {
      const int32_t i = me - line_pieces(blk, nk, total).first;
      if (i > 0) to = parts + (i - 1) * kSplitCopy;
    } else if (!fitq2_join_even(parts, done, blk, nk, total, np, kThreads, a)) continue;
    const int32_t c0 = (blk * NW + wave) * 16 + t4 * 2;
    const float2 e0 = *reinterpret_cast<const float2*>(s_eff + c0), e1 = *reinterpret_cast<const float2*>(s_eff + c0 + 8);
#pragma unroll
    for (int32_t t = 0; t < NT; ++t)
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        const int32_t r = t * 16 + gid + h * 8;
        if (r >= M) continue;
        float* q = to + static_cast<size_t>(r) * stride + off + c0;
        *reinterpret_cast<float2*>(q) = make_float2(e0.x * a[8 * t + 2 * h], e0.y * a[8 * t + 2 * h + 1]);
        *reinterpret_cast<float2*>(q + 8) = make_float2(e1.x * a[8 * t + 4 + 2 * h], e1.y * a[8 * t + 5 + 2 * h]);
      }
  }
}
}  // namespace kps::keel::muse_kernels
