// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Several FITQ2 matrices (code 2 or 3, K inputs each, every one with its own inputs) in one launch. All chunks of 128 columns x 128 inputs
// of all matrices stand in one line that is cut into gridDim.x equal pieces, one block of 256 threads a multiprocessor (as down.hpp).
#pragma once

namespace kps::keel::muse_kernels {
constexpr int32_t kMany = 10;
struct ManyMats {
  const uint32_t* tiles[kMany];
  const float* s[kMany];
  float* y[kMany];
};
// Matrix 0 has g0 groups of 128 columns and code c0, the others g1 and c1.
struct ManyShape {
  int32_t M, K, n, g0, c0, g1, c1;
};
// Code 2: tile pairs lie 72 words apart as for code 3, the second tile 44 words after the first, and each tile starts with its last four
// words: the words that a warp reads in one instruction then lie in different banks.
__device__ __forceinline__ uint32_t c2_slot(uint32_t q) noexcept {
  const uint32_t t = q / 6u, i = q % 6u;
  return ((t >> 1) * kR8Pair + (t & 1u) * kR8Odd) / 4u + (i == 5u ? 0u : i + 1u);
}
struct Code2Lane {
  uint32_t k0, k1, w[2][3], bo[2], b2[2];
  bool nx[2];
  __device__ __forceinline__ explicit Code2Lane(int32_t lane) noexcept {
    const uint32_t gid = lane >> 2, t4 = lane & 3, p0 = (t4 & 1u) << 1u, tile = (t4 >> 1) * kR8Odd;
    k0 = muse_fitq2_phase_k_cuda<2>(p0);
    k1 = muse_fitq2_phase_k_cuda<2>(p0 + 1u);
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      const Fitq2PairParam p = fitq2_pair_param<2>(gid + 8u * h, p0);
#pragma unroll
      for (uint32_t j = 0; j < 3; ++j) {
        uint32_t v = p.w0 + j;
        if (v >= 24u) v -= 24u;
        w[h][j] = tile + (v >= 20u ? v - 20u : v + 4u);
      }
      bo[h] = p.bo;
      nx[h] = p.bo + 12u >= 32u;
      b2[h] = (p.bo + 12u) & 31u;
    }
  }
  __device__ __forceinline__ void get(const uint32_t* __restrict__ t, uint32_t (&g)[4]) const noexcept {
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      const uint32_t a = t[w[h][0]], b = t[w[h][1]], c = t[w[h][2]];
      const uint32_t r0 = __funnelshift_l(b, a, bo[h]) * k0, r1 = __funnelshift_l(nx[h] ? c : b, nx[h] ? b : a, b2[h]) * k1,
                     m0 = r0 & 0x87878787u, m1 = r1 & 0x87878787u;
      g[2 * h] = (((m0 << 4u) + m0) + r0) ^ 0x80808080u;
      g[2 * h + 1] = (((m1 << 4u) + m1) + r1) ^ 0x80808080u;
    }
  }
};
template <int T, int NB>
__device__ __forceinline__ void fitq2_mm_many(LineShared<8, NB>& sm, const ManyMats& mm, const int8_t* __restrict__ xq,
                                              const float2* __restrict__ xd, size_t xq_step, size_t xd_step, const ManyShape& sh,
                                              float* __restrict__ parts, uint32_t* __restrict__ done) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3, c8 = tid & 7,
                mr0 = tid >> 3;
  const int32_t M = sh.M, K = sh.K, nk = K >> 7, np = static_cast<int32_t>(gridDim.x), me = static_cast<int32_t>(blockIdx.x),
                total = (sh.g0 + (sh.n - 1) * sh.g1) * nk;
  const int32_t beg = static_cast<int32_t>(static_cast<int64_t>(total) * me / np),
                end = static_cast<int32_t>(static_cast<int64_t>(total) * (me + 1) / np);
  const Fitq2Fast<3, 4> d3(lane);
  const Code2Lane d2(lane);
  const uint32_t s30 = r8_slot(lane) * 4u, s31 = r8_slot(32 + lane) * 4u, s20 = c2_slot(lane) * 4u, s21 = c2_slot(32 + lane) * 4u,
                 tile3 = static_cast<uint32_t>(t4 >> 1) * kR8Odd;
  auto mat_of = [&](int32_t g) { return g < sh.g0 ? 0 : 1 + (g - sh.g0) / sh.g1; };
  auto first_of = [&](int32_t j) { return j == 0 ? 0 : sh.g0 + (j - 1) * sh.g1; };
  if (tid < 16 * T && tid >= M)
#pragma unroll
    for (int32_t i = 0; i < NB; ++i) sm.b[i].ds[tid] = make_float2(0.0f, 0.0f);
  auto load = [&](int32_t pos) __attribute__((always_inline)) {
    if (pos < end) {
      auto& b = sm.b[(pos - beg) % NB];
      const int32_t g = pos / nk, ks = pos - g * nk, j = mat_of(g), code = j ? sh.c1 : sh.c0;
      const int8_t* __restrict__ x = xq + j * xq_step;
#pragma unroll
      for (int32_t mr = mr0; mr < 16 * T; mr += 32)
        muse_fitq2_cp_async_16_z(&b.x[mr][fitq2_x_slot(mr, c8)], x + static_cast<size_t>(mr < M ? mr : 0) * K + (ks << 7) + (c8 << 4),
                                 mr < M);
      const uint32_t tw = code == 3 ? 28u : 24u;
      const uint32_t* __restrict__ p = mm.tiles[j] +
                                       static_cast<size_t>((g - first_of(j)) * 8 + wave) * (static_cast<size_t>(K >> 4) * tw) +
                                       static_cast<size_t>(ks) * 8u * tw + lane * 4;
      muse_fitq2_cp_async_16(&b.w[wave][code == 3 ? s30 : s20], p);
      if (lane < (code == 3 ? 24 : 16)) muse_fitq2_cp_async_16(&b.w[wave][code == 3 ? s31 : s21], p + 128);
      if (tid < 16 * T && tid < M) cp_async_8f(&b.ds[tid], xd + j * xd_step + static_cast<size_t>(tid) * nk + ks);
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(beg + i);
  float G[T][8] = {};
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
#pragma unroll 1
  for (int32_t pos = beg; pos < end; ++pos) {
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(pos + NB - 1);
    const int32_t g = pos / nk, j = mat_of(g);
    const bool c3 = (j ? sh.c1 : sh.c0) == 3;
    {
      const auto& b = sm.b[(pos - beg) % NB];
      const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(b.x);
      int32_t I[T][2][4];
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        uint32_t w[4];
        const uint32_t* __restrict__ t = b.w[wave] + static_cast<uint32_t>(c) * kR8Pair;
        if (c3) r8_decode(d3, t + tile3, w);
        else d2.get(t, w);
#pragma unroll
        for (int32_t i = 0; i < T; ++i) {
          const uint2 p = x2[i * 256 + d3.xo[c]], q = x2[i * 256 + 128 + d3.xo[c]];
          mma_step(c == 0, I[i][0], p, q, w[0], w[1], z);
          mma_step(c == 0, I[i][1], p, q, w[2], w[3], z);
        }
      }
      const float o = c3 ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8;
#pragma unroll
      for (int32_t i = 0; i < T; ++i) {
        const float o0 = o * b.ds[i * 16 + gid].y, o1 = o * b.ds[i * 16 + gid + 8].y;
#pragma unroll
        for (int32_t q = 0; q < 8; ++q) G[i][q] += (q & 2) ? o1 : o0;
        r8_add(G[i], I[i], b.ds, i * 16 + gid);
      }
    }
    if (pos + 1 != end && pos + 1 != (g + 1) * nk) continue;
    float a[8 * T];
#pragma unroll
    for (int32_t i = 0; i < 8 * T; ++i) {
      a[i] = G[i >> 3][i & 7];
      G[i >> 3][i & 7] = 0.0f;
    }
    if (!fitq2_join_even(parts, done, g, nk, total, np, 256, a)) continue;
    const int32_t N = (j ? sh.g1 : sh.g0) * 128, c0 = ((g - first_of(j)) * 8 + wave) * 16 + t4 * 2;
    const float* __restrict__ s = mm.s[j];
    float* __restrict__ y = mm.y[j];
    const float2 e0 = *reinterpret_cast<const float2*>(s + c0), e1 = *reinterpret_cast<const float2*>(s + c0 + 8);
#pragma unroll
    for (int32_t i = 0; i < T; ++i)
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        const int32_t r = i * 16 + gid + h * 8;
        if (r >= M) continue;
        float* q = y + static_cast<size_t>(r) * N + c0;
        *reinterpret_cast<float2*>(q) = make_float2(e0.x * a[8 * i + 2 * h], e0.y * a[8 * i + 2 * h + 1]);
        *reinterpret_cast<float2*>(q + 8) = make_float2(e1.x * a[8 * i + 4 + 2 * h], e1.y * a[8 * i + 5 + 2 * h]);
      }
  }
}
}  // namespace kps::keel::muse_kernels
