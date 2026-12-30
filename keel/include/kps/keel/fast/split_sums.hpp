// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// FITQ2 matrix products whose inputs are split between blocks.
// One warp owns one 16-column tile row and all rows of the batch, so every weight is decoded once, into registers.
// The input dimension is split into gridDim.z parts; the block that finishes last adds the parts and writes the result.
#pragma once

namespace kps::keel::muse_kernels {
#if defined(__CUDACC__)
using f8 = kps::keel::gpu_compat::f32_vec8_t;

// parts: one float per accumulator per thread, [group][split][acc 8*T][thread]
template <int NF>
__device__ __forceinline__ bool fitq2_join_parts(float* __restrict__ parts, uint32_t* __restrict__ done, int32_t group, int32_t nthreads,
                                                 float (&a)[NF], int32_t splits, int32_t sid) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (splits == 1) return true;
  __shared__ uint32_t s_last;
  const size_t stride = static_cast<size_t>(NF) * nthreads;
  float4* mine = reinterpret_cast<float4*>(parts + (static_cast<size_t>(group) * splits + sid) * stride) + tid;
#pragma unroll
  for (int32_t i = 0; i < NF / 4; ++i) mine[i * nthreads] = make_float4(a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]);
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(done + group, 1u) == static_cast<uint32_t>(splits - 1)) ? 1u : 0u;
  __syncthreads();
  if (s_last == 0u) return false;
  if (tid == 0) done[group] = 0u;
  __threadfence();
  float sum[NF];
#pragma unroll
  for (int32_t i = 0; i < NF; ++i) sum[i] = 0.0f;
#pragma unroll 1
  for (int32_t s = 0; s < splits; ++s) {
    const float4* p = reinterpret_cast<const float4*>(parts + (static_cast<size_t>(group) * splits + s) * stride) + tid;
#pragma unroll
    for (int32_t i = 0; i < NF / 4; ++i) {
      const float4 v = p[i * nthreads];
      sum[4 * i] += v.x;
      sum[4 * i + 1] += v.y;
      sum[4 * i + 2] += v.z;
      sum[4 * i + 3] += v.w;
    }
  }
#pragma unroll
  for (int32_t i = 0; i < NF; ++i) a[i] = sum[i];
  return true;
}

// Shared-memory loads run at the same rate for 32 and 64 bits a lane, so the inner product pairs the inputs differently from
// muse_fitq2_wmma_ksup_compute_cuda: a lane takes 8 neighbouring input bytes (two steps of one weight tile) instead of 4 bytes of
// two tiles. The sum over the inputs is the same integer. Inputs are stored in 32-byte chunks, chunk c of row r at c ^ (r & 3).
__device__ __forceinline__ int32_t fitq2_x_slot(int32_t row, int32_t c16) noexcept { return ((((c16 >> 1) ^ (row & 3)) << 1) | (c16 & 1)); }

struct Fitq2PairParam {
  uint32_t w0, w1, bo;
};
template <int CODE_ID>
__device__ __forceinline__ Fitq2PairParam fitq2_pair_param(uint32_t r, uint32_t p0) noexcept {
  const Fitq2StepParamCuda q = muse_fitq2_step_params_cuda<CODE_ID>(r, p0);
  return {q.w0, q.w1, q.bo};
}
// Steps p0 and p0+1 of row r of one tile.
template <int CODE_ID>
__device__ __forceinline__ void fitq2_decode_pair(const uint32_t* __restrict__ tw, uint32_t r, const Fitq2PairParam& p, uint32_t k0,
                                                  uint32_t k1, uint32_t fsh, uint32_t& b0, uint32_t& b1) noexcept {
  const uint32_t a = tw[p.w0], b = tw[p.w1];
  const uint32_t st = __funnelshift_l(b, a, p.bo);
  if constexpr (CODE_ID == 3) {  // 24-bit windows 6 bits apart: 30 bits hold both
    const uint32_t f = tw[12u + r] >> fsh;
    const uint32_t A0 = (st >> 8u) * k0, A1 = ((st << 6u) >> 8u) * k1;
    b0 = (((A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu) + ((f & 0x03030303u) << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
    b1 = (((A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu) + (f & 0x0C0C0C0Cu)) + 0x6B6B6B6Bu) ^ 0x80808080u;
  } else {  // 32-bit windows kS bits apart
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u, W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    const uint32_t c = tw[(p.w1 + 1u == W) ? 0u : p.w1 + 1u];
    const uint32_t bo2 = p.bo + kS;
    const uint32_t s2 = (bo2 >= 32u) ? __funnelshift_l(c, b, bo2 - 32u) : __funnelshift_l(b, a, bo2);
    const uint32_t r0 = st * k0, r1 = s2 * k1, m0 = r0 & 0x87878787u, m1 = r1 & 0x87878787u;
    b0 = (((m0 << 4u) + m0) + r0) ^ 0x80808080u;
    b1 = (((m1 << 4u) + m1) + r1) ^ 0x80808080u;
  }
}

template <int CODE_ID, int M_TILES>
struct Fitq2Fast {
  static constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  Fitq2PairParam lo, hi;
  uint32_t k0, k1, fsh, tile;
  int32_t gid, xo[4];
  __device__ __forceinline__ explicit Fitq2Fast(int32_t lane) noexcept {
    const int32_t t4 = lane & 3;
    gid = lane >> 2;
    const uint32_t p0 = static_cast<uint32_t>(t4 & 1) << 1u;
    lo = fitq2_pair_param<CODE_ID>(static_cast<uint32_t>(gid), p0);
    hi = fitq2_pair_param<CODE_ID>(static_cast<uint32_t>(gid + 8), p0);
    k0 = muse_fitq2_phase_k_cuda<CODE_ID>(p0);
    k1 = muse_fitq2_phase_k_cuda<CODE_ID>(p0 + 1u);
    fsh = p0 << 1u;
    tile = static_cast<uint32_t>(t4 >> 1) * kTW;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) xo[c] = gid * 16 + ((c ^ (gid & 3)) << 2) + t4;  // in 8-byte units
  }
  // One chunk of 128 inputs. x: [16*M_TILES rows][128 bytes], w: 8 tiles.
  __device__ __forceinline__ void run(const uint4 (*x)[8], const float2* __restrict__ ds, const uint32_t* __restrict__ w,
                                      f8 (&acc)[4]) const noexcept {
    const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(x);
    int32_t I[M_TILES][2][4];
#pragma unroll
    for (int32_t t = 0; t < M_TILES; ++t)
#pragma unroll
      for (int32_t q = 0; q < 4; ++q) I[t][0][q] = I[t][1][q] = 0x4B400000;  // 1.5 * 2^23: the sum (below 2^22) can then be read as a float
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      const uint32_t* __restrict__ tw = w + tile + static_cast<uint32_t>(2 * c) * kTW;
      uint32_t b0, b1, b2, b3;
      fitq2_decode_pair<CODE_ID>(tw, static_cast<uint32_t>(gid), lo, k0, k1, fsh, b0, b1);
      fitq2_decode_pair<CODE_ID>(tw, static_cast<uint32_t>(gid + 8), hi, k0, k1, fsh, b2, b3);
#pragma unroll
      for (int32_t t = 0; t < M_TILES; ++t) {
        const uint2 u = x2[t * 256 + xo[c]], v = x2[t * 256 + 128 + xo[c]];
        muse_fitq2_mma_m16n8k32_s8(I[t][0], u.x, v.x, u.y, v.y, b0, b1);
        muse_fitq2_mma_m16n8k32_s8(I[t][1], u.x, v.x, u.y, v.y, b2, b3);
      }
    }
#pragma unroll
    for (int32_t t = 0; t < M_TILES; ++t) {
      const float2 d0 = ds[t * 16 + gid], d1 = ds[t * 16 + gid + 8];
      const float o0 = (CODE_ID == 3) ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8 * d0.y,
                  o1 = (CODE_ID == 3) ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8 * d1.y;
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) {
        const float v = __int_as_float(I[t][q >> 2][q & 3]) - 12582912.0f;
        const float base = (CODE_ID == 3) ? acc[t][q] : acc[t][q] + ((q & 2) ? o1 : o0);
        acc[t][q] = fmaf((q & 2) ? d1.x : d0.x, v, base);
      }
    }
  }
};

// Barrier for the first n threads of a block; further warps that only read ahead do not take part.
__device__ __forceinline__ void sync_first(int32_t n) noexcept { asm volatile("bar.sync 0, %0;" ::"r"(n) : "memory"); }

// Pieces p of an even cut of `total` chunks into np that touch chunks [lo, hi). The last piece to arrive adds up the sums of the
// others and returns true. It arrives last, so the others are already past their loop and it only waits for their stores.
template <int NF>
__device__ __forceinline__ bool fitq2_join_even(float* __restrict__ parts, uint32_t* __restrict__ done, int32_t blk, int32_t n_ksup,
                                                int32_t total, int32_t np, int32_t nthreads, float (&a)[NF]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), me = static_cast<int32_t>(blockIdx.x);
  const int32_t lo = blk * n_ksup, hi = lo + n_ksup;
  auto piece_of = [&](int32_t pos) {
    int32_t p = static_cast<int32_t>(static_cast<int64_t>(pos) * np / total);
    while (static_cast<int64_t>(total) * (p + 1) / np <= pos) ++p;
    while (static_cast<int64_t>(total) * p / np > pos) --p;
    return p;
  };
  const int32_t p0 = piece_of(lo), p1 = piece_of(hi - 1), n = p1 - p0 + 1;
  if (n == 1) return true;
  __shared__ uint32_t s_turn;
  volatile uint32_t* arrived = done + 2 * blk;
  volatile uint32_t* stored = done + 2 * blk + 1;
  sync_first(nthreads);
  if (tid == 0) s_turn = atomicAdd(const_cast<uint32_t*>(arrived), 1u);
  sync_first(nthreads);
  // A piece shares at most its first and its last group with others: one place for each.
  auto place = [&](int32_t p) {
    const int32_t first = static_cast<int32_t>(static_cast<int64_t>(total) * p / np) / n_ksup;
    return reinterpret_cast<float4*>(parts + (static_cast<size_t>(p) * 2 + (blk != first)) * static_cast<size_t>(NF) * nthreads) + tid;
  };
  if (s_turn != static_cast<uint32_t>(n - 1)) {
    float4* q = place(me);
#pragma unroll
    for (int32_t i = 0; i < NF / 4; ++i) q[i * nthreads] = make_float4(a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]);
    __threadfence();
    sync_first(nthreads);
    if (tid == 0) atomicAdd(const_cast<uint32_t*>(stored), 1u);
    return false;
  }
  if (tid == 0) {
    while (*stored != static_cast<uint32_t>(n - 1)) {}
    *arrived = 0u;
    *stored = 0u;
  }
  __threadfence();
  sync_first(nthreads);
  float sum[NF];
#pragma unroll
  for (int32_t i = 0; i < NF; ++i) sum[i] = 0.0f;
#pragma unroll 1
  for (int32_t p = p0; p <= p1; ++p) {  // always in the same order, so the result does not depend on who came last
    if (p == me) {
#pragma unroll
      for (int32_t i = 0; i < NF; ++i) sum[i] += a[i];
    } else {
      const float4* q = place(p);
#pragma unroll
      for (int32_t i = 0; i < NF / 4; ++i) {
        const float4 v = q[i * nthreads];
        sum[4 * i] += v.x;
        sum[4 * i + 1] += v.y;
        sum[4 * i + 2] += v.z;
        sum[4 * i + 3] += v.w;
      }
    }
  }
#pragma unroll
  for (int32_t i = 0; i < NF; ++i) a[i] = sum[i];
  return true;
}

template <int M_TILES, int NW>
struct alignas(128) Fitq2Shared {
  alignas(16) uint4 sXq[2][M_TILES * 16][8];
  alignas(16) float2 sXds[2][M_TILES * 16];
  alignas(16) uint32_t sW[2][NW][224];
};

// One matrix. NW warps = NW*16 columns.
template <int CODE_ID, int M_TILES, int NW>
__device__ __forceinline__ void fitq2_mm_fast(Fitq2Shared<M_TILES, NW>& sm, const uint32_t* __restrict__ tiles,
                                              const float* __restrict__ s_eff, const int8_t* __restrict__ x_q8,
                                              const float2* __restrict__ x_ds, float* __restrict__ y_out, int32_t M, int32_t N,
                                              int32_t K_pad, int32_t dst_col_off, int32_t dst_stride, int32_t add_mode, int32_t grp,
                                              int32_t done_base, float* __restrict__ parts, uint32_t* __restrict__ done, int32_t splits,
                                              int32_t sid) noexcept {
  constexpr int32_t kMRows = M_TILES * 16, kThreads = NW * 32;
  if (blockIdx.y != 0u || grp * NW * 16 >= N) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int32_t c8 = tid & 7, mr0 = tid >> 3;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t ks_beg = n_ksup * sid / splits, ks_end = n_ksup * (sid + 1) / splits;
  const int32_t tr = grp * NW + wave;
  const bool has_row = tr < (N >> 4);
  const uint32_t* __restrict__ tp =
      tiles + static_cast<size_t>(has_row ? tr : 0) * (static_cast<size_t>(K_pad >> 4) * kTW) + static_cast<size_t>(ks_beg * 8) * kTW;
  const Fitq2Fast<CODE_ID, M_TILES> mul(lane);
  auto load = [&](int32_t stg, int32_t ks) __attribute__((always_inline)) {
    const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
    for (int32_t mi = 0; mi < (kMRows * 8 + kThreads - 1) / kThreads; ++mi) {
      const int32_t mr = mr0 + mi * (kThreads / 8);
      if (mr < kMRows)
        muse_fitq2_cp_async_16_z(&sm.sXq[stg][mr][fitq2_x_slot(mr, c8)], x_q8 + static_cast<size_t>(mr < M ? mr : 0) * K_pad + gk, mr < M);
    }
    muse_fitq2_cp_async_w_ksup_cuda<CODE_ID>(sm.sW[stg][wave], tp + static_cast<size_t>((ks - ks_beg) * 8) * kTW, lane);
    muse_fitq2_cp_async_commit();
    if (tid < kMRows) sm.sXds[stg][tid] = (tid < M) ? x_ds[static_cast<size_t>(tid) * n_ksup + ks] : make_float2(0.0f, 0.0f);
  };
  f8 A[4] = {};
  load(0, ks_beg);
  muse_fitq2_cp_async_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const int32_t cur = (ks - ks_beg) & 1;
    if (ks + 1 < ks_end) load(cur ^ 1, ks + 1);
    mul.run(sm.sXq[cur], sm.sXds[cur], sm.sW[cur][wave], A);
    muse_fitq2_cp_async_wait<0>();
    __syncthreads();
  }
  float a[8 * M_TILES];
#pragma unroll
  for (int32_t t = 0; t < M_TILES; ++t)
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) a[8 * t + i] = A[t][i];
  if (!fitq2_join_parts(parts, done, done_base + grp, kThreads, a, splits, sid)) return;
  if (!has_row) return;
#pragma unroll
  for (int32_t t = 0; t < M_TILES; ++t) {
    f8 g;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) g[i] = a[8 * t + i];
    if (M > 16 * t) muse_fitq2_store_tile_cuda(y_out, s_eff, true, M, N, dst_stride, dst_col_off, 0, 16 * t, tr << 4, lane, add_mode, g);
  }
}
// 2-bit lm head for the shortlist pass (the chosen ids are scored again by the exact head). INT8 instead of FP16: GeForce
// runs FP16 products with FP32 sums at half rate. Levels 0.4526 and 1.5098 become 3 and 10 (0.06% off), inputs get one
// scale for every 128. lm_x8 writes the INT8 inputs. One block owns 256 columns. Grid ((V + 255) / 256), block 256.
__device__ __forceinline__ void lm_x8(const uint16_t* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xs, int32_t M,
                                      int32_t K) noexcept {
  const int32_t r = static_cast<int32_t>(blockIdx.x), n = K >> 7, w = static_cast<int32_t>(threadIdx.x) >> 5,
                l = static_cast<int32_t>(threadIdx.x) & 31;
  if (r >= M) return;
  for (int32_t c = w; c < n; c += static_cast<int32_t>(blockDim.x) >> 5) {
    const uint2 v = reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * K + c * 128)[l];
    float f[4] = {dev_f16_to_f32(static_cast<uint16_t>(v.x)), dev_f16_to_f32(static_cast<uint16_t>(v.x >> 16)),
                  dev_f16_to_f32(static_cast<uint16_t>(v.y)), dev_f16_to_f32(static_cast<uint16_t>(v.y >> 16))};
    float m = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    for (int32_t d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    uint32_t q = 0;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) q |= (static_cast<uint32_t>(__float2int_rn(f[i] * inv)) & 255u) << (8 * i);
    reinterpret_cast<uint32_t*>(xq + static_cast<size_t>(r) * K + c * 128)[l] = q;
    if (l == 0) xs[r * n + c] = m * (1.0f / 127.0f);
  }
}
#endif
}  // namespace kps::keel::muse_kernels
