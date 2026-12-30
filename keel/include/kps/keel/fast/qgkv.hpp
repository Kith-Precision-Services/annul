// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// q (code 3), gate (code 0) and k+v (INT8) of one layer in 128 blocks of 256 threads, for N0 = N1 = 4096, N2 = 512.
// Two blocks share 64 columns of q and of gate, each takes half of the inputs: warp (i, j) multiplies sixteen i of both with chunk j of
// every two. Before that a block does an eighth of the inputs for 32 columns of k+v. NB buffers keep NB - 1 steps under way.
#pragma once

namespace kps::keel::muse_kernels {
__device__ __forceinline__ void cp_async_4f(void* s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
struct Qg2Buf {
  alignas(16) uint4 x[2][64][8];
  alignas(16) uint32_t q[4][2][kR8Words];
  alignas(16) uint32_t g[4][2][128];
  float dx[2][64], dy[2][64];
};
struct Kv2Buf {
  alignas(16) uint4 x[2][64][8];
  alignas(16) uint4 w[2][32][8];
  float xd[64][8];
  uint16_t wd[32][8];
};
template <int NB>
struct alignas(128) Qgkv2Shared {
  union {
    struct {
      union {
        Qg2Buf m;
        Kv2Buf v;
      };
    } b[NB];
    float4 sum[4][16][32];
  };
  float4 kv[4][4][32];
  float corr[64];
};
// The code-0 weights, unsigned (128 more than their signed value; taken off with their own offset at the end).
struct Mic0 {
  uint32_t bl, bh, k0, k1;
  const uint32_t *al, *cl, *el, *ah, *ch, *eh;
  __device__ __forceinline__ Mic0(int32_t lane, const uint32_t* __restrict__ w) noexcept {
    const uint32_t gid = lane >> 2, t4 = lane & 3, p0 = (t4 & 1u) << 1u;
    const Fitq2PairParam l = fitq2_pair_param<0>(gid, p0), h = fitq2_pair_param<0>(gid + 8u, p0);
    const uint32_t* t = w + (t4 >> 1) * 16;
    bl = l.bo;
    bh = h.bo;
    k0 = muse_fitq2_phase_k_cuda<0>(p0);
    k1 = muse_fitq2_phase_k_cuda<0>(p0 + 1u);
    al = t + l.w0;
    cl = t + l.w1;
    el = t + (l.w1 + 1u) % 16u;
    ah = t + h.w0;
    ch = t + h.w1;
    eh = t + (h.w1 + 1u) % 16u;
  }
  __device__ __forceinline__ void pair(uint32_t a, uint32_t b, uint32_t c, uint32_t bo, uint32_t& b0, uint32_t& b1) const noexcept {
    const uint32_t bo2 = bo + 8u;  // the second window starts 8 bits later
    const uint32_t st = __funnelshift_l(b, a, bo), s2 = (bo2 >= 32u) ? __funnelshift_l(c, b, bo2 - 32u) : __funnelshift_l(b, a, bo2);
    const uint32_t r0 = st * k0, r1 = s2 * k1, m0 = r0 & 0x87878787u, m1 = r1 & 0x87878787u;
    b0 = m0 * 17u + r0;
    b1 = m1 * 17u + r1;
  }
  __device__ __forceinline__ void get(int32_t off, uint32_t (&b)[4]) const noexcept {
    pair(al[off], cl[off], el[off], bl, b[0], b[1]);
    pair(ah[off], ch[off], eh[off], bh, b[2], b[3]);
  }
};

template <int NB, int NR = 64>  // NR: rows, 64 or 32
__device__ __forceinline__ void fitq2_qgkv2(Qgkv2Shared<NB>& sm, const uint32_t* __restrict__ tq, const float* __restrict__ sq,
                                            const uint32_t* __restrict__ tg, const float* __restrict__ sg, const int8_t* __restrict__ x_q8,
                                            const float2* __restrict__ x_ds, const uint8_t* __restrict__ kw,
                                            const uint16_t* __restrict__ kwd, int32_t kws, const int8_t* __restrict__ x8,
                                            const float* __restrict__ x8d, float* __restrict__ y, int32_t M, int32_t N0, int32_t N1,
                                            int32_t K, int32_t stride, float* __restrict__ parts, uint32_t* __restrict__ done) noexcept {
  constexpr int32_t NH = NR / 8;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3,
                me = static_cast<int32_t>(blockIdx.x);
  const int32_t nk = K >> 7, steps = nk >> 2, wi = wave >> 1, wj = wave & 1, grp = me >> 1, ks0 = (me & 1) * (nk >> 1);
  const int32_t kg = me >> 3, kp = me & 7, kv0 = nk * kp / 8, kv_n = nk * (kp + 1) / 8 - kv0,
                kv_steps = (nk + 15) >> 4;             // k+v: columns kg * 32, chunks kv0 ... kv0 + kv_n
  const int32_t vi = wave >> 2, vh = (wave >> 1) & 1;  // sixteen and half of the rows for k+v
  const Fitq2Fast<3, 4> fq(lane);
  const uint32_t s0 = r8_slot(lane) * 4u, s1 = r8_slot(32 + lane) * 4u;
  const int32_t tr = grp * 4 + wi, col = tr * 16 + gid;
  const uint32_t* __restrict__ pq =
      tq + static_cast<size_t>((tr)) * (static_cast<size_t>(K >> 4) * 28u) + static_cast<size_t>(ks0 + wj) * 224u + lane * 4;
  const uint32_t* __restrict__ pg =
      tg + static_cast<size_t>((tr)) * (static_cast<size_t>(K >> 4) * 16u) + static_cast<size_t>(ks0 + wj) * 128u + lane * 4;
  auto load_x = [&](uint4(*dst)[64][8], const int8_t* __restrict__ src, int32_t ks, int32_t n)
                    __attribute__((always_inline)) {  // n chunks from ks on
#pragma unroll
                      for (int32_t p = 0; p < 4; ++p) {
                        const int32_t i = tid + p * 256, j = i >> 9, r = (i >> 3) & 63, c = i & 7;
                        if (r < NR && j < n)
                          muse_fitq2_cp_async_16_z(&dst[j][r][fitq2_x_slot(r, c)],
                                                   src + static_cast<size_t>(r < M ? r : 0) * K + ((ks + j) << 7) + (c << 4), r < M);
                      }
                    };
  // Step s: first kv_steps of k+v, then two chunks of q and gate at a time.
  auto load = [&](int32_t s) __attribute__((always_inline)) {
    if (s < kv_steps) {
      auto& b = sm.b[s % NB].v;
      const int32_t ks = kv0 + s * 2, n = min(2, kv_n - s * 2);
      load_x(b.x, x8, ks, n);
#pragma unroll
      for (int32_t p = 0; p < 2; ++p) {
        const int32_t i = tid + p * 256, j = i >> 8, r = (i >> 3) & 31, c = i & 7;
        if (j < n)
          muse_fitq2_cp_async_16(&b.w[j][r][fitq2_x_slot(r, c)], kw + static_cast<size_t>(kg * 32 + r) * K + ((ks + j) << 7) + (c << 4));
      }
      const int32_t r = tid >> 2, q = tid & 3;  // two scales of the inputs
      if ((q >> 1) < n) {
        if (r < M) cp_async_8f(&b.xd[r][q * 2], x8d + static_cast<size_t>(r) * (K >> 5) + ks * 4 + q * 2);
        else *reinterpret_cast<float2*>(&b.xd[r][q * 2]) = make_float2(0.0f, 0.0f);
      }
      if (tid < 64 && (tid & 1) < n)
        cp_async_8f(&b.wd[tid >> 1][(tid & 1) * 4], kwd + static_cast<size_t>(kg * 32 + (tid >> 1)) * kws + (ks + (tid & 1)) * 4);
    } else if (s < kv_steps + steps) {
      auto& b = sm.b[s % NB].m;
      const int32_t k2 = (s - kv_steps) * 2;
      load_x(b.x, x_q8, ks0 + k2, 2);
      const uint32_t* __restrict__ p = pq + static_cast<size_t>(k2) * 224u;
      muse_fitq2_cp_async_16(&b.q[wi][wj][s0], p);
      if (lane < 24) muse_fitq2_cp_async_16(&b.q[wi][wj][s1], p + 128);
      muse_fitq2_cp_async_16(&b.g[wi][wj][lane * 4], pg + static_cast<size_t>(k2) * 128u);
      if (tid < 128) {
        const int32_t r = tid & 63, j = tid >> 6;
        if (r < M) {
          const float2* d = x_ds + static_cast<size_t>(r) * nk + ks0 + k2 + j;
          cp_async_4f(&b.dx[j][r], &d->x);
          cp_async_4f(&b.dy[j][r], &d->y);
        } else b.dx[j][r] = b.dy[j][r] = 0.0f;
      }
    }
    muse_fitq2_cp_async_commit();
  };

#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(i);
  const float eq0 = sq[col], eq1 = sq[col + 8], eg0 = sg[col], eg1 = sg[col + 8];
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
  float V[4][4] = {};
#pragma unroll 1
  for (int32_t s = 0; s < kv_steps; ++s) {
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(s + NB - 1);
    if (wj >= kv_n - s * 2) continue;
    const auto& b = sm.b[s % NB].v;
    const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(b.x[wj]) + vh * NR * 8;
    const uint2* __restrict__ w2 = reinterpret_cast<const uint2*>(b.w[wj]) + vi * 256;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      const uint2 lo = w2[fq.xo[c]], hi = w2[128 + fq.xo[c]];
      const float w0 = dev_f16_to_f32(b.wd[vi * 16 + gid][wj * 4 + c]), w1 = dev_f16_to_f32(b.wd[vi * 16 + gid + 8][wj * 4 + c]);
#pragma unroll
      for (int32_t h = 0; h < NH / 2; ++h) {
        const int32_t r = vh * (NR / 2) + h * 8 + t4 * 2;
        const float d0 = b.xd[r][wj * 4 + c], d1 = b.xd[r + 1][wj * 4 + c];
        int32_t I[4];
        mma_sx(I, lo, hi, x2[h * 128 + fq.xo[c]], z);
#pragma unroll
        for (int32_t q = 0; q < 4; ++q)
          V[h][q] = fmaf(((q & 2) ? w1 : w0) * ((q & 1) ? d1 : d0), __int_as_float(I[q]) - 12582912.0f, V[h][q]);
      }
    }
  }

  // k+v: both chunks' warps are added here, then eight blocks through memory; the last one writes.
  if (wj)
#pragma unroll
    for (int32_t h = 0; h < NH / 2; ++h) sm.kv[wi][h][lane] = make_float4(V[h][0], V[h][1], V[h][2], V[h][3]);
  __syncthreads();
  float4* sk = reinterpret_cast<float4*>(parts) + static_cast<size_t>(kg) * (8 * 4 * 4 * 32);  // [block][warp pair][h][lane]
  if (!wj)
#pragma unroll
    for (int32_t h = 0; h < NH / 2; ++h) {
      const float4 u = sm.kv[wi][h][lane];
      sk[((kp * 4 + wi) * 4 + h) * 32 + lane] = make_float4(V[h][0] + u.x, V[h][1] + u.y, V[h][2] + u.z, V[h][3] + u.w);
    }
  __threadfence();
  __syncthreads();
  __shared__ int32_t s_last;
  if (tid == 0) {
    const bool last = atomicAdd(done + kg, 1u) == 7u;
    s_last = last;
    if (last) done[kg] = 0u;
  }
  __syncthreads();
  if (s_last) {
    __threadfence();
#pragma unroll
    for (int32_t i = 0; i < NH / 4; ++i) {
      const int32_t h = wj * (NH / 4) + i;
      float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int32_t p = 0; p < 8; ++p) {
        const float4 v = sk[((p * 4 + wi) * 4 + h) * 32 + lane];
        a.x += v.x;
        a.y += v.y;
        a.z += v.z;
        a.w += v.w;
      }
      const int32_t r = vh * (NR / 2) + h * 8 + t4 * 2;
      float* o = y + static_cast<size_t>(r) * stride + N0 + N1 + kg * 32 + vi * 16 + gid;
      if (r < M) {
        o[0] = a.x;
        o[8] = a.z;
      }
      if (r + 1 < M) {
        o[stride] = a.y;
        o[stride + 8] = a.w;
      }
    }
  }

  float Q[NH][4] = {}, G[NH][4] = {}, corr = 0.0f;
  const Mic3 mq(lane, sm.b[0].m.q[wi][wj]);
  const Mic0 mg(lane, sm.b[0].m.g[wi][wj]);
  const uint2* x[4];
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) x[c] = reinterpret_cast<const uint2*>(sm.b[0].m.x[wj]) + fq.xo[c];
  const float2* __restrict__ dx = reinterpret_cast<const float2*>(sm.b[0].m.dx[wj]) + t4;
  auto step = [&](auto BB, int32_t s) __attribute__((always_inline)) {
    constexpr int32_t B = decltype(BB)::v, kW = B * static_cast<int32_t>(sizeof(sm.b[0]) / 4), kX = kW / 2;
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(s + NB - 1);
    int32_t I[NH][2][4];
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      uint32_t q[4], g[4];
      mq.get(kW + c * static_cast<int32_t>(kR8Pair), q);
      mg.get(kW + c * 32, g);
#pragma unroll
      for (int32_t h = 0; h < NH; ++h) {
        const uint2 p = x[c][kX + h * 128];
        mma_wx(c == 0, I[h][0], q, p, z);
        mma_wx(c == 0, I[h][1], g, p, z);
      }
    }
#pragma unroll
    for (int32_t h = 0; h < NH; ++h) {
      const float2 d = dx[kX + h * 4];
      mic_addx(Q[h], I[h][0], d.x, d.y);
      mic_addx(G[h], I[h][1], d.x, d.y);
    }
    if (tid < 64) corr += sm.b[B].m.dy[0][tid] + sm.b[B].m.dy[1][tid];
  };
#pragma unroll 1
  for (int32_t s = kv_steps; s < kv_steps + steps; ++s) {
    const int32_t b = s % NB;
    if (b == 0) step(R8Int<0>{}, s);
    else if (b == 1 || NB == 2) step(R8Int<1>{}, s);
    else step(R8Int<NB - 1>{}, s);
  }
  if (tid < 64) sm.corr[tid] = corr;
  __syncthreads();
  // Both chunks' warps, then both blocks; who comes second writes.
#pragma unroll
  for (int32_t h = 0; h < NH; ++h) {
    const int32_t r = h * 8 + t4 * 2;
    const float o0 = sm.corr[r], o1 = sm.corr[r + 1];
    if (wj) {
      constexpr float kG = kps::keel::muse_fitq2::kSyAvBiasI8 - 128.0f;
      sm.sum[wi][h * 2][lane] = make_float4(Q[h][0] - kU8Zero * o0, Q[h][1] - kU8Zero * o1, Q[h][2] - kU8Zero * o0, Q[h][3] - kU8Zero * o1);
      sm.sum[wi][h * 2 + 1][lane] = make_float4(G[h][0] + kG * o0, G[h][1] + kG * o1, G[h][2] + kG * o0, G[h][3] + kG * o1);
    }
  }
  __syncthreads();
#pragma unroll
  for (int32_t h = 0; h < NH; ++h)
    if (!wj) {
      float4 u = sm.sum[wi][h * 2][lane];
      u.x += Q[h][0];
      u.y += Q[h][1];
      u.z += Q[h][2];
      u.w += Q[h][3];
      sm.sum[wi][h * 2][lane] = u;
      float4 v = sm.sum[wi][h * 2 + 1][lane];
      v.x += G[h][0];
      v.y += G[h][1];
      v.z += G[h][2];
      v.w += G[h][3];
      sm.sum[wi][h * 2 + 1][lane] = v;
    }
  __syncthreads();
  float4* st = reinterpret_cast<float4*>(parts) + (1u << 16) + static_cast<size_t>(grp) * (16 * 4 * 32);
  __shared__ int32_t s_turn;
  uint32_t* cnt = done + 64 + 2 * grp;
  if (tid == 0) s_turn = static_cast<int32_t>(atomicAdd(cnt, 1u));
  __syncthreads();
  if (s_turn == 0) {
#pragma unroll
    for (int32_t i = 0; i < NH; ++i) st[(wi * 16 + wj * NH + i) * 32 + lane] = sm.sum[wi][wj * NH + i][lane];
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(cnt + 1, 1u);

    return;
  }
  if (tid == 0) {
    volatile uint32_t* v = cnt + 1;
    while (*v == 0u) {}
    *v = 0u;
    *const_cast<volatile uint32_t*>(cnt) = 0u;
  }
  __threadfence();
  __syncthreads();
#pragma unroll
  for (int32_t i = 0; i < NH / 2; ++i) {
    const int32_t h = wj * (NH / 2) + i, r = h * 8 + t4 * 2;
    const float4 a = sm.sum[wi][h * 2][lane], b = sm.sum[wi][h * 2 + 1][lane], c = st[(wi * 16 + h * 2) * 32 + lane],
                 d = st[(wi * 16 + h * 2 + 1) * 32 + lane];
    float* o = y + static_cast<size_t>(r) * stride + col;
    if (r < M) {
      o[0] = eq0 * (a.x + c.x);
      o[8] = eq1 * (a.z + c.z);
      o[N0] = eg0 * (b.x + d.x);
      o[N0 + 8] = eg1 * (b.z + d.z);
    }
    if (r + 1 < M) {
      o += stride;
      o[0] = eq0 * (a.y + c.y);
      o[8] = eq1 * (a.w + c.w);
      o[N0] = eg0 * (b.y + d.y);
      o[N0 + 8] = eg1 * (b.w + d.w);
    }
  }
}
}  // namespace kps::keel::muse_kernels
