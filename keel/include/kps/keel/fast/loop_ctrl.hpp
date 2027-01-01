// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The controls of a looped layer (four places a layer): z = rms(x) * down[:, :D] + rms(msg) * down[:, D:], then
// out = x - tanh(z * forget) * x + tanh(z * gain) * msg. 32-bit floats, up to 64 rows, rank 64, D = 6656.
// Every thread keeps 8 x 8 (or 8 x 4 x 2) sums in registers, which needs few reads of the shared memory for each product.
#pragma once

namespace kps::keel::muse_kernels {
__device__ __forceinline__ float dot4(const float4& a, const float4& b, float s) noexcept {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, s))));
}
constexpr int32_t kLoopNB = 3;  // buffers of 16 inputs: two on their way while one is multiplied
struct LoopDownShared {
  union {
    struct {
      alignas(16) float4 x[32][4];
      alignas(16) float4 w[64][4];
    } b[kLoopNB];
    float a[4][64][32];
  };
  float ss[4][32];
};
// Block (g, s): rows g * 32 ..., piece s of the 2 * D inputs (the first half of the pieces is x, the second msg). Block 128: warp = which
// four of 16 inputs, lane = 8 rows x 8 ranks. part: [piece][64 rows][64 ranks], ss: [piece][64 rows].
__device__ __forceinline__ void loop_down(LoopDownShared& sm, const float* __restrict__ x, const float* __restrict__ msg,
                                          const float* __restrict__ down, float* __restrict__ part, float* __restrict__ ss, int32_t M,
                                          int32_t D) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wq = tid >> 5, lane = tid & 31, mt = lane >> 3, rt = lane & 7,
                m0 = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t half = static_cast<int32_t>(gridDim.y) >> 1, s = static_cast<int32_t>(blockIdx.y), side = s >= half, steps = D >> 4;
  const int32_t beg = steps * (s - side * half) / half, end = steps * (s - side * half + 1) / half;
  const float4* __restrict__ src = reinterpret_cast<const float4*>(side ? msg : x);
  const float4* __restrict__ wt = reinterpret_cast<const float4*>(down) + side * (D >> 2);
  auto load = [&](int32_t k) __attribute__((always_inline)) {
    if (k < end) {
      auto& b = sm.b[k % kLoopNB];
      const int32_t r = tid & 31, q = wq;
      muse_fitq2_cp_async_16_z(reinterpret_cast<uint4*>(&b.x[r][(q + (r >> 3)) & 3]),
                               reinterpret_cast<const uint4*>(src + static_cast<size_t>(m0 + r < M ? m0 + r : 0) * (D >> 2) + k * 4 + q),
                               m0 + r < M);
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t w = r + i * 32;
        muse_fitq2_cp_async_16(reinterpret_cast<uint4*>(&b.w[w][(q + (w >> 3)) & 3]),
                               reinterpret_cast<const uint4*>(wt + static_cast<size_t>(w) * (D >> 1) + k * 4 + q));
      }
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < kLoopNB - 1; ++i) load(beg + i);
  float A[8][8] = {}, sq = 0.0f;
#pragma unroll 1
  for (int32_t k = beg; k < end; ++k) {
    muse_fitq2_cp_async_wait<kLoopNB - 2>();
    __syncthreads();
    load(k + kLoopNB - 1);
    const auto& b = sm.b[k % kLoopNB];
    const int32_t qx = (wq + mt) & 3, qw = (wq + rt) & 3;
    float4 X[8], W[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      X[i] = b.x[mt * 8 + i][qx];
      W[i] = b.w[rt * 8 + i][qw];
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i)
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) A[i][j] = dot4(X[i], W[j], A[i][j]);
    const float4 v = b.x[lane][qx];
    sq = dot4(v, v, sq);
  }
  __syncthreads();
  sm.ss[wq][lane] = sq;
#pragma unroll
  for (int32_t i = 0; i < 64; ++i) sm.a[wq][i][lane] = A[i >> 3][i & 7];
  __syncthreads();
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const int32_t row = wq * 2 + i, m = m0 + mt * 8 + row;
    float o[8];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const int32_t e = row * 8 + j;
      o[j] = (sm.a[0][e][lane] + sm.a[1][e][lane]) + (sm.a[2][e][lane] + sm.a[3][e][lane]);
    }
    float4* p = reinterpret_cast<float4*>(part + (static_cast<size_t>(s) * 64 + m) * 64 + rt * 8);
    if (m < M) {
      p[0] = make_float4(o[0], o[1], o[2], o[3]);
      p[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
  }
  if (wq == 0 && m0 + lane < M) ss[s * 64 + m0 + lane] = (sm.ss[0][lane] + sm.ss[1][lane]) + (sm.ss[2][lane] + sm.ss[3][lane]);
}
// Adds the pieces. Block m = row, 64 threads = ranks.
__device__ __forceinline__ void loop_down_sum(const float* __restrict__ part, const float* __restrict__ ss, float* __restrict__ z,
                                              int32_t pieces, int32_t D, float eps) noexcept {
  const int32_t r = static_cast<int32_t>(threadIdx.x), m = static_cast<int32_t>(blockIdx.x), half = pieces >> 1;
  __shared__ float nrm[2][32];
  float a[2] = {0.0f, 0.0f};
  const int32_t w = r >> 5, lane = r & 31;
  float t = 0.0f;
  for (int32_t s = lane; s < half; s += 32) t += ss[(w * half + s) * 64 + m];
#pragma unroll
  for (int32_t d = 16; d; d >>= 1) t += __shfl_xor_sync(0xffffffffu, t, d);
  if (lane == 0) nrm[w][0] = rsqrtf(t / static_cast<float>(D) + eps);
#pragma unroll
  for (int32_t side = 0; side < 2; ++side)
#pragma unroll 8
    for (int32_t s = 0; s < half; ++s) a[side] += part[(static_cast<size_t>(side * half + s) * 64 + m) * 64 + r];
  __syncthreads();
  z[m * 64 + r] = a[0] * nrm[0][0] + a[1] * nrm[1][0];
}
struct LoopApplyShared {
  struct {
    alignas(16) float4 z[64][4];
    alignas(16) float4 w[2][52][4];
  } b[kLoopNB];
};
// Block b of 128: columns b * 52 ... and all rows. A thread has 8 rows x 4 columns of both factors.
__device__ __forceinline__ void loop_apply(LoopApplyShared& sm, const float* __restrict__ x, const float* __restrict__ msg,
                                           const float* __restrict__ z, const float* __restrict__ gain, const float* __restrict__ forget,
                                           float* __restrict__ out, int32_t M, int32_t D) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), mt = tid & 7, ct = tid >> 3, c0 = static_cast<int32_t>(blockIdx.x) * 52;
  auto load = [&](int32_t k) __attribute__((always_inline)) {
    if (k < 4) {
      auto& b = sm.b[k % kLoopNB];
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t e = tid + i * 128, r = e >> 2, q = e & 3;
        muse_fitq2_cp_async_16_z(reinterpret_cast<uint4*>(&b.z[r][(q + (r >> 3)) & 3]),
                                 reinterpret_cast<const uint4*>(z) + (r < M ? r : 0) * 16 + k * 4 + q, r < M);
      }
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t e = tid + i * 128, r = e >> 2, q = e & 3, f = r >= 52, c = r - f * 52;
        if (r < 104)
          muse_fitq2_cp_async_16(reinterpret_cast<uint4*>(&b.w[f][c][(q + (c >> 2)) & 3]),
                                 reinterpret_cast<const uint4*>(f ? forget : gain) + static_cast<size_t>(c0 + c) * 16 + k * 4 + q);
      }
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < kLoopNB - 1; ++i) load(i);
  float G[8][4] = {}, F[8][4] = {};
#pragma unroll 1
  for (int32_t k = 0; k < 4; ++k) {
    muse_fitq2_cp_async_wait<kLoopNB - 2>();
    __syncthreads();
    load(k + kLoopNB - 1);
    if (ct >= 13) continue;
    const auto& b = sm.b[k % kLoopNB];
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      const int32_t qz = (q + mt) & 3, qc = (q + ct) & 3;
      float4 g[4], f[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        g[j] = b.w[0][ct * 4 + j][qc];
        f[j] = b.w[1][ct * 4 + j][qc];
      }
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float4 v = b.z[mt * 8 + i][qz];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          G[i][j] = dot4(v, g[j], G[i][j]);
          F[i][j] = dot4(v, f[j], F[i][j]);
        }
      }
    }
  }
  if (ct >= 13) return;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t m = mt * 8 + i;
    if (m >= M) return;
    const size_t at = static_cast<size_t>(m) * D + c0 + ct * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + at), mv = *reinterpret_cast<const float4*>(msg + at);
    auto mix = [&](int32_t j, float a, float b) { return a - tanhf(F[i][j]) * a + tanhf(G[i][j]) * b; };
    *reinterpret_cast<float4*>(out + at) = make_float4(mix(0, xv.x, mv.x), mix(1, xv.y, mv.y), mix(2, xv.z, mv.z), mix(3, xv.w, mv.w));
  }
}
}  // namespace kps::keel::muse_kernels
