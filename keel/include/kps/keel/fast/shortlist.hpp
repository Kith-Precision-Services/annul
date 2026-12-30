// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// First scores of all words from the 2-bit head (values 3 and 10 with a sign). The weights are stored the way the tensor units want them:
// one 32-bit word holds the 16 weights a lane needs for one product, so unpacking takes two masks and four table look-ups.
// Order in a chunk of 256 words x 128 inputs: [warp][16 words][32 inputs][lane]. In a word, 2-bit code i of nibble k is input
// 8 * (lane & 3) + k of word (lane >> 2) + 8 * i; bit 0 of a code is the sign, bit 1 the magnitude.
// All chunks stand in one line that is cut into gridDim.x equal pieces, one block a multiprocessor (as in down.hpp).
#pragma once

namespace kps::keel::muse_kernels {
template <int NR>
struct alignas(128) Lm4Buf {
  alignas(16) uint4 x[NR * 8][8];
  alignas(16) uint4 p[512];
  alignas(16) float xs[NR * 8];
};
template <int NR, int NB>
struct alignas(128) Lm4Shared {
  Lm4Buf<NR> b[NB];
};
__device__ __forceinline__ void mma_ws(bool first, int32_t (&d)[4], const uint32_t (&w)[4], const uint2& x, int32_t z) noexcept {
  if (first)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(w[0]), "r"(w[2]), "r"(w[1]), "r"(w[3]), "r"(x.x), "r"(x.y), "r"(z));
  else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(w[0]), "r"(w[2]), "r"(w[1]), "r"(w[3]), "r"(x.x), "r"(x.y));
}
__device__ __forceinline__ uint32_t lm4_prmt(uint32_t table, uint32_t sel) noexcept {
  uint32_t r;
  asm("prmt.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(table), "r"(sel));
  return r;
}
// NR: groups of 8 rows
template <int NR, int NB>
__device__ __forceinline__ void lm4_score(Lm4Shared<NR, NB>& sm, const uint4* __restrict__ pk, const uint16_t* __restrict__ row_scale,
                                          int32_t nblk, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                          float* __restrict__ out, int32_t M, int32_t V, float* __restrict__ parts,
                                          uint32_t* __restrict__ done) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int32_t K = nblk * 32, steps = nblk >> 2, n_blk = (V + 255) >> 8, np = static_cast<int32_t>(gridDim.x),
                me = static_cast<int32_t>(blockIdx.x), total = n_blk * steps;
  const int32_t beg = static_cast<int32_t>(static_cast<int64_t>(total) * me / np),
                end = static_cast<int32_t>(static_cast<int64_t>(total) * (me + 1) / np);
  if (tid < NR * 8 && tid >= M)
#pragma unroll
    for (int32_t i = 0; i < NB; ++i) sm.b[i].xs[tid] = 0.0f;
  auto load = [&](int32_t pos) __attribute__((always_inline)) {
    if (pos < end) {
      auto& b = sm.b[(pos - beg) % NB];
      const int32_t blk = pos / steps, s = pos - blk * steps, xc = tid & 7;
#pragma unroll
      for (int32_t r = tid >> 3; r < NR * 8; r += 32)
        muse_fitq2_cp_async_16_z(&b.x[r][fitq2_x_slot(r, xc)], xq + static_cast<size_t>(r < M ? r : 0) * K + s * 128 + xc * 16, r < M);
      const uint4* __restrict__ w = pk + static_cast<size_t>(pos) * 512u + tid;
      muse_fitq2_cp_async_16(&b.p[tid], w);
      muse_fitq2_cp_async_16(&b.p[256 + tid], w + 256);
      if (tid < NR * 8 && tid < M) cp_async_4f(&b.xs[tid], xs + tid * steps + s);
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(beg + i);
  float a[NR * 8];  // [16 words][8 rows][word gid, gid + 8][row 2 t4, 2 t4 + 1]
#pragma unroll
  for (int32_t i = 0; i < NR * 8; ++i) a[i] = 0.0f;
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
  uint32_t table = 0x0AF603FDu;
  asm volatile("" : "+r"(table));
#pragma unroll 1
  for (int32_t pos = beg; pos < end; ++pos) {
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(pos + NB - 1);
    {
      const auto& sb = sm.b[(pos - beg) % NB];
      const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(sb.x) + gid * 16 + t4;
      const uint32_t* __restrict__ pw = reinterpret_cast<const uint32_t*>(sb.p) + tid + wave * 224;  // wave * 256 + lane
      int32_t I[2][NR][4];
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        uint32_t W[2][4];
        uint2 x[NR];
#pragma unroll
        for (int32_t g = 0; g < 2; ++g) {
          const uint32_t P = pw[(g * 4 + w) * 32], t0 = P & 0x33333333u, t1 = (P >> 2) & 0x33333333u;
          W[g][0] = lm4_prmt(table, t0);
          W[g][1] = lm4_prmt(table, t0 >> 16);
          W[g][2] = lm4_prmt(table, t1);
          W[g][3] = lm4_prmt(table, t1 >> 16);
        }
        const uint2* __restrict__ xw = x2 + ((w ^ (gid & 3)) << 2);
#pragma unroll
        for (int32_t h = 0; h < NR; ++h) x[h] = xw[h * 128];
#pragma unroll
        for (int32_t g = 0; g < 2; ++g)
#pragma unroll
          for (int32_t h = 0; h < NR; ++h) mma_ws(w == 0, I[g][h], W[g], x[h], z);
      }
      const float2* __restrict__ d2 = reinterpret_cast<const float2*>(sb.xs) + t4;
#pragma unroll
      for (int32_t h = 0; h < NR; ++h) {
        const float2 d = d2[h * 4];
#pragma unroll
        for (int32_t g = 0; g < 2; ++g)
#pragma unroll
          for (int32_t q = 0; q < 4; ++q) {
            float& o = a[(g * NR + h) * 4 + q];
            o = fmaf((q & 1) ? d.y : d.x, __int_as_float(I[g][h][q]) - 12582912.0f, o);
          }
      }
    }
    const int32_t blk = pos / steps;
    if (pos + 1 != end && pos + 1 != (blk + 1) * steps) continue;
    float f[NR * 8];
#pragma unroll
    for (int32_t i = 0; i < NR * 8; ++i) {
      f[i] = a[i];
      a[i] = 0.0f;
    }
    if (!fitq2_join_even(parts, done, blk, steps, total, np, 256, f)) continue;
#pragma unroll
    for (int32_t n = 0; n < 4; ++n) {
      const int32_t c = blk * 256 + wave * 32 + n * 8 + gid;
      if (c >= V) continue;
      const float s0 = dev_f16_to_f32(row_scale[c]) * 0.150977f;
#pragma unroll
      for (int32_t h = 0; h < NR; ++h)
#pragma unroll
        for (int32_t i = 0; i < 2; ++i) {
          const int32_t r = h * 8 + t4 * 2 + i;
          if (r < M) out[static_cast<size_t>(r) * V + c] = f[((n >> 1) * NR + h) * 4 + (n & 1) * 2 + i] * s0;
        }
    }
  }
}
}  // namespace kps::keel::muse_kernels
