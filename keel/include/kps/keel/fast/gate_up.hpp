// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Gate + up without sums to exchange: every 16 columns are multiplied over the whole input by one block. Block b does the 128 columns
// of group b (one warp for 16 columns of both matrices) and two sixteens of the groups left over; those are shared out as
// (sixteen, matrix, half of the rows), one share a warp, so that all four tensor units of a multiprocessor get the same work.
// Only the finished SiLU(g)*u of the left-over groups goes through memory (128 bytes a row and block instead of all partial sums).
#pragma once

namespace kps::keel::muse_kernels {
__device__ __forceinline__ void cp_async_8f(void* s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
// Tiles 2c and 2c + 1 are read in the same instruction. Placed 44 words apart (18 x 16 bytes a pair) their words lie in different banks.
constexpr uint32_t kR8Pair = 72u, kR8Odd = 44u, kR8Words = 4u * kR8Pair;
// 16-byte pieces of a chunk: 7 a tile with code 3, 6 with code 2.
template <int CODE_ID>
__device__ __forceinline__ uint32_t r8_slot_of(uint32_t q) noexcept {
  constexpr uint32_t n = (CODE_ID == 3) ? 7u : 6u;
  const uint32_t t = q / n;
  return ((t >> 1) * kR8Pair + (t & 1u) * kR8Odd) / 4u + q % n;
}
__device__ __forceinline__ uint32_t r8_slot(uint32_t q) noexcept {
  const uint32_t t = q / 7u;
  return ((t >> 1) * kR8Pair + (t & 1u) * kR8Odd) / 4u + q % 7u;
}  // 16-byte piece q of a chunk
__device__ __forceinline__ void mma_first(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                          int32_t z) noexcept {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
// c-th step of a sum that starts at z
__device__ __forceinline__ void mma_step(bool first, int32_t (&d)[4], const uint2& u, const uint2& v, uint32_t b0, uint32_t b1,
                                         int32_t z) noexcept {
  if (first) mma_first(d, u.x, v.x, u.y, v.y, b0, b1, z);
  else muse_fitq2_mma_m16n8k32_s8(d, u.x, v.x, u.y, v.y, b0, b1);
}
template <int CODE_ID>
struct alignas(128) R8Buf {
  alignas(16) uint4 x[64][8];
  alignas(16) uint32_t w[2][10][kR8Words];
  alignas(16) float2 ds[64];
};
template <int CODE_ID, int NB>
struct alignas(128) R8Shared {
  union {
    R8Buf<CODE_ID> b[NB];
    struct {
      alignas(16) float h[64][128];
      alignas(16) float e[2][64][32];
      alignas(16) uint8_t q[64][128];
    } o;
  };
  float corr[64];          // the zero of the weights (21 with code 3) times the sum of the inputs of a row, times its scale
  float gs[160], us[160];  // column factors of gate and of up (with the sign for the rotation): own 128 columns, then the 32 left over
};
// Place of column c of row r, chosen so that r8_rotate32 and the writes before it touch different banks.
__device__ __forceinline__ int32_t r8_swz(int32_t r) noexcept { return (r & 1) * 10 + (r & 2) * 2 + (r & 4) * 4; }
__device__ __forceinline__ float r8_silu(float g, float u) noexcept { return (g / (1.0f + expf(-g))) * u; }
// 128-point rotation without the step for column bit 3 (done before), rounding to 8 bits and the write, for one group of 128 columns.
// Four neighbouring threads share a row. get(r, c).
template <class S, class F>
__device__ __forceinline__ void r8_rotate32(S& sm, F get, int32_t M, int32_t H, int32_t blk, int8_t* __restrict__ x_q8,
                                            float2* __restrict__ x_ds) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), r = tid >> 2, c0 = (tid & 1) | ((tid & 2) << 2);
  auto col = [&](int32_t k) { return c0 | ((k & 3) << 1) | ((k >> 2) << 4); };
  float v[32];
#pragma unroll
  for (int32_t k = 0; k < 32; ++k) v[k] = get(r, col(k));
#pragma unroll
  for (int32_t s = 1; s < 32; s <<= 1)
#pragma unroll
    for (int32_t k = 0; k < 32; ++k)
      if (!(k & s)) {
        const float a = v[k], b = v[k | s];
        v[k] = a + b;
        v[k | s] = a - b;
      }
#pragma unroll
  for (int32_t k = 0; k < 32; ++k) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], 1);
    v[k] = (tid & 1) ? o - v[k] : v[k] + o;
  }  // column bit 0
  float amax = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(v[k]));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  const float d = amax * (0.08838834764831844f / 127.0f), inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int32_t sum = 0;
#pragma unroll
  for (int32_t k = 0; k < 32; ++k) {
    const int32_t q = min(127, max(-127, __float2int_rn(v[k] * inv)));
    sum += q;
    sm.o.q[r][col(k) ^ ((r & 7) << 4)] = static_cast<uint8_t>(q);
  }
  sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
  sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
  if ((tid & 3) == 0 && r < M) x_ds[static_cast<size_t>(r) * (H >> 7) + blk] = make_float2(d, d * static_cast<float>(sum));
  __syncthreads();
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const int32_t p = (tid & 3) + 4 * i;
    if (r < M)
      *reinterpret_cast<uint4*>(x_q8 + static_cast<size_t>(r) * H + (blk << 7) + (p << 4)) =
          *reinterpret_cast<const uint4*>(&sm.o.q[r][(p ^ (r & 7)) << 4]);
  }
}

// Steps of the inner product for two rows of 8 sums: add the integer sums to the float ones, and decode the weights.
__device__ __forceinline__ void r8_add(float (&a)[8], const int32_t (&I)[2][4], const float2* __restrict__ ds, int32_t row) noexcept {
  const float d0 = ds[row].x, d1 = ds[row + 8].x;
#pragma unroll
  for (int32_t q = 0; q < 8; ++q) a[q] = fmaf((q & 2) ? d1 : d0, __int_as_float(I[q >> 2][q & 3]) - 12582912.0f, a[q]);
}
__device__ __forceinline__ void r8_decode(const Fitq2Fast<3, 4>& f, const uint32_t* __restrict__ w, uint32_t (&b)[4]) noexcept {
  fitq2_decode_pair<3>(w, static_cast<uint32_t>(f.gid), f.lo, f.k0, f.k1, f.fsh, b[0], b[1]);
  fitq2_decode_pair<3>(w, static_cast<uint32_t>(f.gid + 8), f.hi, f.k0, f.k1, f.fsh, b[2], b[3]);
}
constexpr float kU8Zero = 21.0f;
// Lane constants and the first word of each kind for one 16-column row of tiles whose words start at w (spread as r8_slot does).
struct Mic3 {
  uint32_t bl, bh, k0, k1, r0, r1;
  const uint32_t *al, *cl, *fl, *ah, *ch, *fh;
  __device__ __forceinline__ Mic3(int32_t lane, const uint32_t* __restrict__ w) noexcept {
    const uint32_t gid = lane >> 2, t4 = lane & 3, p0 = (t4 & 1u) << 1u;
    const Fitq2PairParam l = fitq2_pair_param<3>(gid, p0), h = fitq2_pair_param<3>(gid + 8u, p0);
    const uint32_t* t = w + (t4 >> 1) * kR8Odd;
    bl = l.bo;
    bh = h.bo;
    k0 = muse_fitq2_phase_k_cuda<3>(p0);
    k1 = muse_fitq2_phase_k_cuda<3>(p0 + 1u);
    r0 = (2u - 2u * p0) & 31u;
    r1 = (0u - 2u * p0) & 31u;
    al = t + l.w0;
    cl = t + l.w1;
    fl = t + 12 + gid;
    ah = t + h.w0;
    ch = t + h.w1;
    fh = t + 20 + gid;
  }
  __device__ __forceinline__ void pair(uint32_t a, uint32_t b, uint32_t f, uint32_t bo, uint32_t& b0, uint32_t& b1) const noexcept {
    const uint32_t st = __funnelshift_l(b, a, bo), A0 = (st >> 8u) * k0, A1 = ((st >> 2u) & 0x00FFFFFFu) * k1;
    b0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu) + (__funnelshift_l(f, f, r0) & 0x0C0C0C0Cu);
    b1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu) + (__funnelshift_l(f, f, r1) & 0x0C0C0C0Cu);
  }
  // off: words from w to the tile pair
  __device__ __forceinline__ void get(int32_t off, uint32_t (&b)[4]) const noexcept {
    pair(al[off], cl[off], fl[off], bl, b[0], b[1]);
    pair(ah[off], ch[off], fh[off], bh, b[2], b[3]);
  }
};
// The same for code 2 (3 bits): weights 0 ... 255, of which 128 - kSyAvBiasI8 times the row's sum of inputs is taken off at the end.
struct Mic2 {
  uint32_t bl, bh, sl, sh, k0, k1;
  const uint32_t *al, *cl, *el, *ah, *ch,
      *eh;  // words of the windows of rows gid and gid + 8: first step from a and c, second from (a, c) or (c, e)
  bool nl, nh;
  __device__ __forceinline__ Mic2(int32_t lane, const uint32_t* __restrict__ w) noexcept {
    const uint32_t gid = lane >> 2, t4 = lane & 3, p0 = (t4 & 1u) << 1u;
    const Fitq2PairParam l = fitq2_pair_param<2>(gid, p0), h = fitq2_pair_param<2>(gid + 8u, p0);
    const uint32_t* t = w + (t4 >> 1) * kR8Odd;
    bl = l.bo;
    bh = h.bo;
    k0 = muse_fitq2_phase_k_cuda<2>(p0);
    k1 = muse_fitq2_phase_k_cuda<2>(p0 + 1u);
    al = t + l.w0;
    cl = t + l.w1;
    el = t + ((l.w1 + 1u == 24u) ? 0u : l.w1 + 1u);
    ah = t + h.w0;
    ch = t + h.w1;
    eh = t + ((h.w1 + 1u == 24u) ? 0u : h.w1 + 1u);
    nl = bl + 12u >= 32u;
    nh = bh + 12u >= 32u;
    sl = (bl + 12u) & 31u;
    sh = (bh + 12u) & 31u;
  }
  __device__ __forceinline__ void pair(uint32_t a, uint32_t b, uint32_t c, uint32_t bo, uint32_t s2, bool next, uint32_t& b0,
                                       uint32_t& b1) const noexcept {
    const uint32_t r0 = __funnelshift_l(b, a, bo) * k0, r1 = __funnelshift_l(next ? c : b, next ? b : a, s2) * k1, m0 = r0 & 0x87878787u,
                   m1 = r1 & 0x87878787u;
    b0 = ((m0 << 4u) + m0) + r0;
    b1 = ((m1 << 4u) + m1) + r1;
  }
  __device__ __forceinline__ void get(int32_t off, uint32_t (&b)[4]) const noexcept {
    pair(al[off], cl[off], el[off], bl, sl, nl, b[0], b[1]);
    pair(ah[off], ch[off], eh[off], bh, sh, nh, b[2], b[3]);
  }
};
template <int CODE_ID>
struct MicOf {
  using type = Mic3;
  static constexpr float zero = kU8Zero;
};
template <>
struct MicOf<2> {
  using type = Mic2;
  static constexpr float zero = 128.0f - kps::keel::muse_fitq2::kSyAvBiasI8;
};
// The same product with the weights on the left: A = 16 columns of weights {lo, hi} x {step, step + 1}, B = 8 rows of inputs, which are
// used as they come from shared memory (no register moves). d: [column gid, gid + 8][row 2 t4, 2 t4 + 1].
__device__ __forceinline__ void mma_wx(bool first, int32_t (&d)[4], const uint32_t (&w)[4], const uint2& x, int32_t z) noexcept {
  if (first)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(w[0]), "r"(w[2]), "r"(w[1]), "r"(w[3]), "r"(x.x), "r"(x.y), "r"(z));
  else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(w[0]), "r"(w[2]), "r"(w[1]), "r"(w[3]), "r"(x.x), "r"(x.y));
}
// As mma_wx with signed weights: w[0], w[1] = both steps of column gid, w[2], w[3] of column gid + 8.
__device__ __forceinline__ void mma_sx(int32_t (&d)[4], const uint2& lo, const uint2& hi, const uint2& x, int32_t z) noexcept {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(lo.x), "r"(hi.x), "r"(lo.y), "r"(hi.y), "r"(x.x), "r"(x.y), "r"(z));
}
__device__ __forceinline__ void mic_addx(float (&a)[4], const int32_t (&I)[4], float d0, float d1) noexcept {
#pragma unroll
  for (int32_t q = 0; q < 4; ++q) a[q] = fmaf((q & 1) ? d1 : d0, __int_as_float(I[q]) - 12582912.0f, a[q]);
}
// One chunk in buffer B: own sixteen of both matrices for all rows (G, U: [rows h * 8 ...]) and, if `on`, rows eh * 32 ... of one matrix of
// a left-over sixteen (E). x[c]: this lane's first input of step c in buffer 0, ds: the scales of its rows.
template <class Buf, int B, int NH, class Mic>
__device__ __forceinline__ void r8_run(const Mic& m, const Mic& me, const uint2* const (&x)[4], const uint2* const (&xe)[4],
                                       const float4* __restrict__ ds, const float4* __restrict__ dse, bool on, int32_t z, float (&G)[NH][4],
                                       float (&U)[NH][4], float (&E)[NH / 2][4]) noexcept {
  constexpr int32_t kW = B * static_cast<int32_t>(sizeof(Buf) / 4), kX = B * static_cast<int32_t>(sizeof(Buf) / 8),
                    kD = B * static_cast<int32_t>(sizeof(Buf) / 16), kU = 10 * static_cast<int32_t>(kR8Words);
  int32_t I[NH][2][4];
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    uint32_t g[4], u[4];
    m.get(kW + c * static_cast<int32_t>(kR8Pair), g);
    m.get(kW + kU + c * static_cast<int32_t>(kR8Pair), u);
#pragma unroll
    for (int32_t h = 0; h < NH; ++h) {
      const uint2 p = x[c][kX + h * 128];
      mma_wx(c == 0, I[h][0], g, p, z);
      mma_wx(c == 0, I[h][1], u, p, z);
    }
  }
#pragma unroll
  for (int32_t h = 0; h < NH; ++h) {
    const float4 d = ds[kD + h * 4];
    mic_addx(G[h], I[h][0], d.x, d.z);
    mic_addx(U[h], I[h][1], d.x, d.z);
  }
  if (on) {
    int32_t J[NH / 2][4];
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      uint32_t e[4];
      me.get(kW + c * static_cast<int32_t>(kR8Pair), e);
#pragma unroll
      for (int32_t h = 0; h < NH / 2; ++h) mma_wx(c == 0, J[h], e, xe[c][kX + h * 128], z);
    }
#pragma unroll
    for (int32_t h = 0; h < NH / 2; ++h) {
      const float4 d = dse[kD + h * 4];
      mic_addx(E[h], J[h], d.x, d.z);
    }
  }
}

template <int V>
struct R8Int {
  static constexpr int v = V;
};
// 128 blocks of 256 threads; H / 128 groups, at least 128 and at most 160 of them. NH * 8 rows.
template <int CODE_ID, int NB, int NH = 8>
__device__ __forceinline__ void fitq2_mlp_gu_rows8(R8Shared<CODE_ID, NB>& sm, const uint32_t* __restrict__ tiles_g,
                                                   const float* __restrict__ s_eff_g, const uint32_t* __restrict__ tiles_u,
                                                   const float* __restrict__ s_eff_u, const int8_t* __restrict__ x_q8,
                                                   const float2* __restrict__ x_ds, const uint8_t* __restrict__ suh_bits_dn,
                                                   int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn, int32_t M, int32_t H,
                                                   int32_t K_pad, float* __restrict__ parts, uint32_t* __restrict__ done) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), wave = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3, c8 = tid & 7,
                mr0 = tid >> 3;
  const int32_t n_ksup = K_pad >> 7, n_blk = H >> 7, np = static_cast<int32_t>(gridDim.x), me = static_cast<int32_t>(blockIdx.x);
  const int32_t rest = (n_blk - np) * 8, ex0 = me * 2, ex = wave >> 2, em = (wave >> 1) & 1,
                eh = wave & 1;  // left-over sixteen, matrix and half of this warp
  const bool on = ex0 + ex < rest;
  const Fitq2Fast<CODE_ID, 4> mul(lane);
  const size_t row = static_cast<size_t>(K_pad >> 4) * kTW;
  const uint32_t* __restrict__ tp_g = tiles_g + static_cast<size_t>((me * 8 + wave)) * row;
  const uint32_t* __restrict__ tp_u = tiles_u + static_cast<size_t>((me * 8 + wave)) * row;
  const uint32_t* __restrict__ tp_e = (em ? tiles_u : tiles_g) + static_cast<size_t>((np * 8 + ex0 + ex)) * row;

  if (tid < 64 && tid >= M)
#pragma unroll
    for (int32_t i = 0; i < NB; ++i) sm.b[i].ds[tid] = make_float2(0.0f, 0.0f);
  constexpr int32_t kP = (CODE_ID == 3) ? 28 : 24;  // pieces of half a chunk
  using Mic = typename MicOf<CODE_ID>::type;
  const uint32_t s0 = r8_slot_of<CODE_ID>(lane) * 4u, s1 = r8_slot_of<CODE_ID>(32 + lane) * 4u,
                 se = r8_slot_of<CODE_ID>(eh * kP + lane) * 4u;
  auto load = [&](int32_t ks) __attribute__((always_inline)) {
    if (ks < n_ksup) {
      auto& b = sm.b[ks % NB];
#pragma unroll
      for (int32_t mr = mr0; mr < NH * 8; mr += 32)
        muse_fitq2_cp_async_16_z(&b.x[mr][fitq2_x_slot(mr, c8)],
                                 x_q8 + static_cast<size_t>(mr < M ? mr : 0) * K_pad + (ks << 7) + (c8 << 4), mr < M);
      const size_t o = static_cast<size_t>(ks) * 8u * kTW;
      muse_fitq2_cp_async_16(&b.w[0][wave][s0], tp_g + o + lane * 4);
      muse_fitq2_cp_async_16(&b.w[1][wave][s0], tp_u + o + lane * 4);
      if (lane < 2 * kP - 32) {
        muse_fitq2_cp_async_16(&b.w[0][wave][s1], tp_g + o + 128 + lane * 4);
        muse_fitq2_cp_async_16(&b.w[1][wave][s1], tp_u + o + 128 + lane * 4);
      }
      if (on && lane < kP) muse_fitq2_cp_async_16(&b.w[em][8 + ex][se], tp_e + o + (eh * kP + lane) * 4);  // two warps bring one share
      if (tid < 64 && tid < M) cp_async_8f(&b.ds[tid], x_ds + static_cast<size_t>(tid) * n_ksup + ks);
    }
    muse_fitq2_cp_async_commit();
  };
#pragma unroll
  for (int32_t i = 0; i < NB - 1; ++i) load(i);
  static_assert(CODE_ID == 2 || CODE_ID == 3);
  if (lane < 16 || (wave < 2 && ex0 + wave < rest)) {
    const int32_t gc = (lane < 16) ? ((me * 8 + wave) << 4) + lane : ((np * 8 + ex0 + wave) << 4) + lane - 16,
                  i = (lane < 16) ? (wave << 4) + lane : 112 + (wave << 4) + lane;
    sm.gs[i] = s_eff_g[gc];
    sm.us[i] = s_eff_u[gc] * muse_exl3_sign_at(suh_bits_dn, gc);
  }
  float G[NH][4] = {}, U[NH][4] = {}, E[NH / 2][4] = {}, corr = 0.0f;
  int32_t z = 0x4B400000;
  asm volatile("" : "+r"(z));
  using Buf = R8Buf<CODE_ID>;
  const Mic mo(lane, sm.b[0].w[0][wave]), mx(lane, sm.b[0].w[em][8 + ex]);
  const uint2* x[4];
  const uint2* xe[4];
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    x[c] = reinterpret_cast<const uint2*>(sm.b[0].x) + mul.xo[c];
    xe[c] = x[c] + eh * NH * 64;
  }
  auto step = [&](auto B, int32_t ks) __attribute__((always_inline)) {
    muse_fitq2_cp_async_wait<NB - 2>();
    __syncthreads();
    load(ks + NB - 1);
    r8_run<Buf, decltype(B)::v, NH>(mo, mx, x, xe, reinterpret_cast<const float4*>(sm.b[0].ds) + tid4,
                                    reinterpret_cast<const float4*>(sm.b[0].ds) + tid4 + eh * NH * 2, on, z, G, U, E);
    if (tid < 64) corr += sm.b[ks % NB].ds[tid].y;
  };
#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ks += NB) {
    step(R8Int<0>{}, ks);
    if (ks + 1 < n_ksup) step(R8Int<1>{}, ks + 1);
    if constexpr (NB > 2)
      if (ks + 2 < n_ksup) step(R8Int<2>{}, ks + 2);
  }
  if (tid < 64) sm.corr[tid] = MicOf<CODE_ID>::zero * corr;
  __syncthreads();
#pragma unroll
  for (int32_t h = 0; h < NH; ++h)
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {  // rows h * 8 + 2 tid4 + i, columns gid and gid + 8 of the sixteen
      const int32_t r = h * 8 + tid4 * 2 + i, c = (wave << 4) + gid, sw = r8_swz(r);
      const float o = sm.corr[r], a = r8_silu(sm.gs[c] * (G[h][i] - o), sm.us[c] * (U[h][i] - o)),
                  b = r8_silu(sm.gs[c + 8] * (G[h][2 + i] - o), sm.us[c + 8] * (U[h][2 + i] - o));
      sm.o.h[r][c ^ sw] = a + b;
      sm.o.h[r][(c + 8) ^ sw] = a - b;
    }
  if (on)
#pragma unroll
    for (int32_t h = 0; h < NH / 2; ++h)
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t r = eh * NH * 4 + h * 8 + tid4 * 2 + i;
        const float o = sm.corr[r];
        sm.o.e[em][r][ex * 16 + gid] = E[h][i] - o;
        sm.o.e[em][r][ex * 16 + gid + 8] = E[h][2 + i] - o;
      }
  __syncthreads();
  // The two left-over sixteens go to memory, half rotated.
  const int32_t n_ex = max(0, min(2, rest - ex0)), g = ex0 >> 3;
  float (*st)[128] = reinterpret_cast<float (*)[128]>(parts) + g * 64;  // [row][column of the group]
  if ((lane >> 4) < n_ex)
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t r = (wave + 8 * i) * 4 + ((lane >> 2) & 3), c = (lane & 16) + tid4 * 2;
      float v[4];
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const int32_t cc = c + (k & 1) + ((k & 2) << 2);
        v[k] = r8_silu(sm.gs[128 + cc] * sm.o.e[0][r][cc], sm.us[128 + cc] * sm.o.e[1][r][cc]);
      }
      const float a = v[0] + v[2], b = v[1] + v[3];
      v[2] = v[0] - v[2];
      v[3] = v[1] - v[3];
      v[0] = a;
      v[1] = b;  // column bit 3
      float* q = &st[r][(ex0 & 7) * 16 + c];
      *reinterpret_cast<float2*>(q) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(q + 8) = make_float2(v[2], v[3]);
    }
  r8_rotate32(sm, [&](int32_t r, int32_t c) { return sm.o.h[r][c ^ r8_swz(r)]; }, M, H, me, x_q8_dn, x_ds_dn);

  if (n_ex <= 0) return;
  // The block that brings the last sixteens finishes the group.
  const uint32_t all = static_cast<uint32_t>(min(8, rest - g * 8));
  __threadfence();
  __syncthreads();
  __shared__ int32_t s_last;
  if (tid == 0) {
    const bool last = atomicAdd(done + g, static_cast<uint32_t>(n_ex)) + n_ex == all;
    s_last = last;
    if (last) done[g] = 0u;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  r8_rotate32(sm, [&](int32_t r, int32_t c) { return st[r][c]; }, M, H, np + g, x_q8_dn, x_ds_dn);
}
}  // namespace kps::keel::muse_kernels
