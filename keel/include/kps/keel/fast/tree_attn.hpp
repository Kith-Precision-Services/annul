// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

namespace kps::keel::muse_kernels {
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) noexcept {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// First step: normalises, turns and packs queries, gates, keys and values of row blockIdx.y for the 16 heads of key head blockIdx.x.
// It writes what attention reads to `pack`, 8 KB a block, which may be the place the queries came from:
//   FP16 keys: 1024 words of query pairs. INT8 keys: 512 words of query bytes, then 16 scales. From word 1024 on: the gates after
//   their sigmoid, as pairs of FP16.
// Block 320: a warp takes two heads, then one the key and one the value. Grid (n_kv, M).
struct AttnPrepShared {
  alignas(16) uint32_t q[1024];
};
__device__ __forceinline__ uint32_t pack_f16(float a, float b) noexcept {
  uint32_t d;
  asm("{ .reg .f16 x, y; cvt.rn.f16.f32 x, %1; cvt.rn.f16.f32 y, %2; mov.b32 %0, {x, y}; }" : "=r"(d) : "f"(a), "f"(b));
  return d;
}
template <bool kTq>
__device__ __forceinline__ void attn_prep(AttnPrepShared& sh, const float* __restrict__ qkvg, float* pack, uint8_t* k_single,
                                          uint8_t* v_single, const uint64_t* __restrict__ slot_k_ptrs,
                                          const uint64_t* __restrict__ slot_v_ptrs, const int32_t* __restrict__ dev_rope_pos,
                                          const int32_t* __restrict__ dev_kv_pos, const int32_t* __restrict__ dev_base_pos, int32_t pos0,
                                          int32_t M, int32_t n_heads, int32_t n_kv, int32_t ring, int32_t v_rb, float theta, float eps,
                                          float q_scale, int32_t salt_layer) noexcept {
  const int32_t kvh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if (m >= M || kvh >= n_kv) return;
  const int32_t qdim = n_heads * 128, kvdim = n_kv * 128;
  const float* row = qkvg + static_cast<size_t>(m) * (2 * qdim + 2 * kvdim);
  const int32_t base_p = dev_base_pos ? *dev_base_pos : pos0, rope_pos = dev_rope_pos ? dev_rope_pos[m] : base_p + m;
  const uint32_t salt = kTq ? tq_kv::dev_fwht_kv_salt(salt_layer, kvh) : 0u;
  const bool heads = wave < 8;
  // Head 2 wave + j, inputs 4 lane .. + 3; warp 8: key; warp 9: value.
  float v[2][4];
  auto get = [&](const float* p, int32_t j) {
    const float4 f = *reinterpret_cast<const float4*>(p + lane * 4);
    v[j][0] = f.x;
    v[j][1] = f.y;
    v[j][2] = f.z;
    v[j][3] = f.w;
  };
  get(heads ? row + (kvh * 16 + wave * 2) * 128 : row + 2 * qdim + (wave == 9 ? kvdim : 0) + kvh * 128, 0);
  get(heads ? row + (kvh * 16 + wave * 2 + 1) * 128 : row + 2 * qdim + kvh * 128, 1);
  float4 gate[2];
  if (heads)
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) gate[j] = *reinterpret_cast<const float4*>(row + qdim + (kvh * 16 + wave * 2 + j) * 128 + lane * 4);
  const int32_t kv_pos = dev_kv_pos ? dev_kv_pos[m] : base_p + m, slot = ring > 0 ? kv_pos % ring : kv_pos;
  if (wave < 9) {
    float co[4], si[4];
    const bool turn = theta > 0.0f, high = lane >= 16;
    if (turn) {
      const float lg = -log2f(theta);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float w = static_cast<float>(rope_pos) * exp2f(lg * static_cast<float>(2 * ((lane & 15) * 4 + i)) / 128.0f);
        __sincosf(w, &si[i], &co[i]);
        if (!high) si[i] = -si[i];
      }
    }
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const float ss = muse_wave_sum(v[j][0] * v[j][0] + v[j][1] * v[j][1] + v[j][2] * v[j][2] + v[j][3] * v[j][3]);
      const float inv = rsqrtf(ss / 128.0f + eps) * (heads ? q_scale : 1.0f);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        v[j][i] *= inv;
        if (turn) v[j][i] = v[j][i] * co[i] + __shfl_xor_sync(0xffffffffu, v[j][i], 16) * si[i];
      }
    }
  }
  if constexpr (kTq)
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      float4 f = make_float4(v[j][0], v[j][1], v[j][2], v[j][3]);
      tq_kv::dev_fwht128_wave32_contig(f, lane, /*inverse=*/false, salt);
      v[j][0] = f.x;
      v[j][1] = f.y;
      v[j][2] = f.z;
      v[j][3] = f.w;
    }
  if (heads) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t head = wave * 2 + j, gid = head & 7, h = head >> 3;
      if constexpr (kTq) {  // lane (gid, t4) reads inputs 32 c + 8 t4 + 4 i .. + 3 of heads gid and gid + 8
        const float a = fmaxf(muse_wave_max(fmaxf(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])), fmaxf(fabsf(v[j][2]), fabsf(v[j][3])))), 1e-6f),
                    inv = 127.0f / a;
        auto b = [&](int32_t i) { return __float_as_uint(fmaf(v[j][i], inv, 12582912.0f)); };
        sh.q[(lane >> 3) * 128 + gid * 16 + ((lane >> 1) & 3) * 4 + (lane & 1) * 2 + h] =
            prmt(prmt(b(0), b(1), 0x0040u), prmt(b(2), b(3), 0x0040u), 0x5410u);
        if (lane == 0) reinterpret_cast<float*>(sh.q)[512 + head] = a * (1.0f / 127.0f);
      } else {  // lane (gid, t4) reads inputs 16 c + 8 i + 2 t4, + 1
#pragma unroll
        for (int32_t i = 0; i < 2; ++i) {
          const int32_t u = lane * 2 + i;
          sh.q[(u >> 3) * 128 + gid * 16 + (u & 3) * 4 + ((u >> 2) & 1) * 2 + h] = pack_f16(v[j][i * 2], v[j][i * 2 + 1]);
        }
      }
    }
  }
  __syncthreads();
  if (heads) {
    uint4* p = reinterpret_cast<uint4*>(pack + static_cast<size_t>(m) * (2 * qdim + 2 * kvdim) + kvh * 2048);
    if (!kTq || tid < 132) p[tid] = reinterpret_cast<const uint4*>(sh.q)[tid];
#pragma unroll
    for (int32_t j = 0; j < 2; ++j)
      reinterpret_cast<uint2*>(p + 256)[(wave * 2 + j) * 32 + lane] = make_uint2(
          pack_f16(muse_sigmoid(gate[j].x), muse_sigmoid(gate[j].y)), pack_f16(muse_sigmoid(gate[j].z), muse_sigmoid(gate[j].w)));
    return;
  }
  const bool key = wave == 8;
  uint8_t* c = key ? (slot_k_ptrs ? reinterpret_cast<uint8_t*>(slot_k_ptrs[m]) : k_single)
                   : (slot_v_ptrs ? reinterpret_cast<uint8_t*>(slot_v_ptrs[m]) : v_single);
  if constexpr (kTq) {
    const float4 f = make_float4(v[0][0], v[0][1], v[0][2], v[0][3]);
    c += static_cast<size_t>(slot) * (key ? muse_tq8_row_bytes(n_kv) : v_rb);
    uint16_t sc = 0;
    if (key) {
      uint32_t w = 0;
      muse_quant_tq8_wave32(f, w, sc);
      reinterpret_cast<uint32_t*>(c + kvh * 128)[lane] = w;
      if (lane == 0) *reinterpret_cast<uint16_t*>(c + n_kv * 128 + kvh * 2) = sc;
    } else {
      uint16_t w = 0;
      muse_quant_tq4_wave32(f, false, w, sc);
      reinterpret_cast<uint16_t*>(c + kvh * 64)[lane] = w;
      if (lane == 0) *reinterpret_cast<uint16_t*>(c + n_kv * 64 + kvh * 2) = sc;
    }
  } else {
    reinterpret_cast<uint2*>(c + (static_cast<size_t>(slot) * kvdim + kvh * 128) * 2)[lane] =
        make_uint2(pack_f16(v[0][0], v[0][1]), pack_f16(v[0][2], v[0][3]));
  }
}

template <bool kTq, int NB>
struct AttnSkewShared;
template <int NB>
struct alignas(128) AttnSkewShared<false, NB> {
  alignas(16) uint4 k[NB][32][16];
  alignas(16) uint4 v[NB][32][16];
};
template <int NB>
struct alignas(128) AttnSkewShared<true, NB> {
  alignas(16) uint4 k[NB][32][8];
  alignas(16) uint2 r[NB][32][8];
  alignas(16) uint4 vt[4][256];
  float kf[2][32], vf[2][32], vm[2];
  uint32_t ks[NB][32], vs[NB][32];
};

__device__ __forceinline__ float ex2(float x) noexcept {
  float f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(f) : "f"(x));
  return f;
}
__device__ __forceinline__ float half_lo(uint32_t x) noexcept {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(static_cast<uint16_t>(x)));
  return f;
}
__device__ __forceinline__ float half_hi(uint32_t x) noexcept {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(static_cast<uint16_t>(x >> 16)));
  return f;
}
// GeForce cards run FP16 products with FP32 sums at half the rate of FP16 sums. So sums stay FP16 for a few steps only.
__device__ __forceinline__ void mma_h(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) noexcept {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_ss(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) noexcept {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Unsigned bytes times signed bytes; the sums start at z.
__device__ __forceinline__ void mma_us(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                       int32_t z) noexcept {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}
// Four 4-bit values of one key as the low seven bits of four signed bytes. The sign bit is bit 3 of the value, inverted.
__device__ __forceinline__ uint32_t tq4_low7(uint32_t w) noexcept {
  return prmt(0x46352001u, 0x7a6e6154u, w) | prmt(0x2c1f1206u, 0x7f604b3au, w ^ 0x8888u);
}

template <bool kTq, int NB, int KG>
__device__ __forceinline__ void attn_tiles8(AttnSkewShared<kTq, NB>& sh, const float* __restrict__ packed,
                                            const uint64_t* __restrict__ slot_k_ptrs, const uint64_t* __restrict__ slot_v_ptrs,
                                            const void* k_single, const void* v_single, const int32_t* __restrict__ dev_rope_pos,
                                            const int32_t* __restrict__ dev_base_pos, const uint64_t* __restrict__ dev_ancestry_mask,
                                            const int32_t* __restrict__ dev_row_base_pos, const int32_t* __restrict__ dev_row_tail_off,
                                            const int32_t* __restrict__ dev_row_tail_len, const int32_t* __restrict__ dev_n_splits_ptr,
                                            float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part,
                                            int32_t pos0, int32_t M, int32_t n_heads, int32_t n_kv, int32_t swa_window, int32_t ring,
                                            int32_t v_rb, int32_t n_splits, int32_t is_bidir, int32_t salt_layer) noexcept {
  constexpr float kNone = -0x1p100f /* a power of two: its products are exact */, kHas = -1e20f, kMagic = 12582912.0f;
  const int32_t kvh = blockIdx.x, gy_tot = gridDim.y, split_id = blockIdx.z;
  const int32_t wg_stride = (slot_k_ptrs != nullptr && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < 8) ? (M / gy_tot) : 8;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * wg_stride;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;
  const int32_t splits = min(n_splits, max(1, dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits));
  const int32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int32_t m_row = wg_m + wave, q_cnt = min(wg_stride, M - wg_m), q_base = kvh * 16;
  const bool active = wave < q_cnt;
  // Queries of heads gid and gid + 8, as attn_prep left them. The products need them last, so nobody waits for them here.
  const int32_t qdim = n_heads * 128, kvdim = n_kv * 128;
  const uint4* __restrict__ mine =
      reinterpret_cast<const uint4*>(packed + static_cast<size_t>(active ? m_row : wg_m) * (2 * qdim + 2 * kvdim) + kvh * 2048) + lane;
  uint32_t qa[kTq ? 4 : 8][4];
#pragma unroll
  for (int32_t c = 0; c < (kTq ? 4 : 8); ++c) {
    const uint4 v = mine[c * 32];
    qa[c][0] = v.x;
    qa[c][1] = v.y;
    qa[c][2] = v.z;
    qa[c][3] = v.w;
  }
  const uint8_t* __restrict__ kc = static_cast<const uint8_t*>(slot_k_ptrs ? reinterpret_cast<const void*>(slot_k_ptrs[wg_m]) : k_single);
  const uint8_t* __restrict__ vc = static_cast<const uint8_t*>(slot_v_ptrs ? reinterpret_cast<const void*>(slot_v_ptrs[wg_m]) : v_single);
  const int32_t base_p = dev_row_base_pos ? dev_row_base_pos[wg_m] : (dev_base_pos ? (*dev_base_pos) : pos0);
  const int32_t tail_off = dev_row_tail_off ? dev_row_tail_off[wg_m] : 0, tail_len = dev_row_tail_len ? dev_row_tail_len[wg_m] : M;
  auto win = [&](int32_t qp) { return (swa_window > 0 && (qp + 1) > swa_window) ? min(base_p, max(0, qp + 1 - swa_window)) : 0; };
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[min(m_row, M - 1)] : (base_p + min(m_row, M - 1));
  const int32_t t_start = win(q_pos);
  int32_t wg_start = base_p;
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t row = wg_m + min(r, q_cnt - 1);
    wg_start = min(wg_start, win(dev_rope_pos ? dev_rope_pos[row] : (base_p + row)));
  }
  // Keys wg_start .. t_end - 1: the context, then the drafted rows.
  const int32_t t_end = base_p + max(0, tail_len), all = (t_end - wg_start + 31) >> 5;
  const int32_t t0 = split_id < splits ? static_cast<int32_t>(static_cast<int64_t>(all) * split_id / splits) : 0,
                t1 = split_id < splits ? static_cast<int32_t>(static_cast<int64_t>(all) * (split_id + 1) / splits) : 0;
  const int32_t s_lo = wg_start + t0 * 32, s_end = min(t_end, wg_start + t1 * 32), n_tiles = t1 - t0;
  const uint64_t mask = (dev_ancestry_mask && active) ? dev_ancestry_mask[m_row] : 0ull;
  float qs[2] = {rsqrtf(128.0f) * 1.4426950408889634f, rsqrtf(128.0f) * 1.4426950408889634f};  // scores are powers of two
  if constexpr (kTq) {
    const float* p = reinterpret_cast<const float*>(mine - lane + 128) + gid;
    qs[0] *= p[0];
    qs[1] *= p[8];
  }
  // Reads of tile ti. Slots of a ring go round: the smaller of s and s - cap as unsigned numbers is s mod cap.
  const int32_t k_rb = kTq ? muse_tq8_row_bytes(n_kv) : kvdim * 2;
  const int32_t v_row = kTq ? v_rb : kvdim * 2;
  const uint32_t cap = ring > 0 ? ring : 0x7fffffff;
  uint32_t next = s_lo % cap;
  const int32_t lkey = kTq ? (tid >> 3) : (tid >> 4), lc = kTq ? (tid & 7) : (tid & 15);
  const uint8_t* __restrict__ kp = kc + kvh * (kTq ? 128 : 256) + lc * 16;
  const uint8_t* __restrict__ vp = vc + (kTq ? kvh * 64 + lc * 8 : kvh * 256 + lc * 16);
  const uint8_t* __restrict__ ksp = kc + n_kv * 128 + (kvh >> 1) * 4;
  const uint8_t* __restrict__ vsp = vc + n_kv * 64 + (kvh >> 1) * 4;
  auto load = [&](int32_t ti) __attribute__((always_inline)) {
    if (ti < n_tiles) {
      const int32_t bu = ti & (NB - 1), left = s_end - s_lo - ti * 32;
      const uint32_t s0 = next;
      next = min(s0 + 32u, s0 + 32u - cap);
#pragma unroll
      for (int32_t p = 0; p < (kTq ? 1 : 2); ++p) {
        const int32_t key = lkey + p * 16;
        const bool in = key < left;
        uint32_t s = s0 + (in ? key : 0);
        s = min(s, s - cap);
        if constexpr (kTq) {
          muse_fitq2_cp_async_16(&sh.k[bu][key][fitq2_x_slot(key, lc)], kp + static_cast<uint64_t>(s) * k_rb);
          cp_async_8f(&sh.r[bu][key][lc], vp + static_cast<uint64_t>(s) * v_row);
          if (lc == 0) cp_async_4f(&sh.ks[bu][key], ksp + static_cast<uint64_t>(s) * k_rb);
          if (lc == 1) cp_async_4f(&sh.vs[bu][key], vsp + static_cast<uint64_t>(s) * v_row);
        } else {
          muse_fitq2_cp_async_16_z(&sh.k[bu][key][lc ^ (key & 7)], kp + static_cast<uint64_t>(s) * k_rb, in);
          muse_fitq2_cp_async_16_z(&sh.v[bu][key][lc ^ (key & 7)], vp + static_cast<uint64_t>(s) * k_rb, in);
        }
      }
    }
    muse_fitq2_cp_async_commit();
  };
  // Values of tile ti as signed bytes, turned so that a word holds one column of keys 16 r + 2 t + {0, 1, 8, 9}. Word e of
  // vt[slot(g, r, t)] is column 4 g + e. Lanes that read or write together use different banks.
  auto slot = [](int32_t g, int32_t r, int32_t t) { return g * 8 + (((r ^ (g & 1)) << 2) | (t ^ ((g >> 1) & 3))); };
  auto widen = [&](int32_t ti) __attribute__((always_inline)) {
    if constexpr (kTq) {
      if (ti >= n_tiles) return;
      const int32_t bu = ti & (NB - 1), r = wave >> 2, t = wave & 3;
      const uint16_t* p = reinterpret_cast<const uint16_t*>(sh.r[bu][r * 16 + t * 2]) + lane;
      const uint32_t k0 = p[0], k1 = p[32], k2 = p[256], k3 = p[288], k01 = prmt(k0, k1, 0x5410u), k23 = prmt(k2, k3, 0x5410u);
      const uint32_t l0 = tq4_low7(k0), l1 = tq4_low7(k1), l2 = tq4_low7(k2), l3 = tq4_low7(k3), lo = prmt(k01, k23, 0x6420u),
                     hi = prmt(k01, k23, 0x7531u);
      const uint32_t a = prmt(l0, l1, 0x5140u), b = prmt(l0, l1, 0x7362u), c = prmt(l2, l3, 0x5140u), d = prmt(l2, l3, 0x7362u);
      sh.vt[ti & 3][slot(lane, r, t)] =
          make_uint4(prmt(a, c, 0x5410u) | (~(lo << 4) & 0x80808080u), prmt(a, c, 0x7632u) | (~lo & 0x80808080u),
                     prmt(b, d, 0x5410u) | (~(hi << 4) & 0x80808080u), prmt(b, d, 0x7632u) | (~hi & 0x80808080u));
      if (wave == 0) {  // scales of the keys; those of the values as multiples of 1/255 of the largest one
        const bool in = lane < s_end - s_lo - ti * 32;
        const float ks = in ? dev_f16_to_f32(reinterpret_cast<const uint16_t*>(&sh.ks[bu][lane])[kvh & 1]) : 0.0f,
                    vs = in ? dev_f16_to_f32(reinterpret_cast<const uint16_t*>(&sh.vs[bu][lane])[kvh & 1]) : 0.0f;
        float m = fmaxf(vs, 1e-30f);
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        sh.kf[ti & 1][lane] = ks;
        sh.vf[ti & 1][lane] = vs * (255.0f / m);
        if (lane == 0) sh.vm[ti & 1] = m * (kMuseTq4I8Scale / 255.0f);
      }
    }
  };

  float o[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t)
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) o[t][i] = 0.0f;
  float ref[2] = {-1e25f, -1e25f}, l[2] = {0.0f, 0.0f}, off[2] = {0.0f, 0.0f};
  // Rounding offsets: keys that follow each other get offsets far apart. Eight whole bits, eight bits of fraction.
  float dither[4][2];
#pragma unroll
  for (int32_t n = 0; n < 4; ++n)
#pragma unroll
    for (int32_t i = 0; i < 2; ++i)
      dither[n][i] = 49152.0f + (i * 16 + (t4 & 1) * 8 + (t4 >> 1) * 4 + (n & 1) * 2 + (n >> 1) + 0.5f) * (1.0f / 32.0f);

  static_assert((NB & (NB - 1)) == 0);
  constexpr int32_t kAhead = kTq ? NB - 1 : NB - 2;  // the late warps still read the values of the tile before
#pragma unroll
  for (int32_t i = 0; i < kAhead; ++i) load(i);
  if constexpr (kTq) {
    muse_fitq2_cp_async_wait<NB - 2>();
    sync_first(256);
    widen(0);
  }
  auto turn = [&](int32_t ti) __attribute__((always_inline)) {
    muse_fitq2_cp_async_wait<NB - 3>();
    sync_first(256);
    load(ti + kAhead);
    widen(ti + 1);
  };
  const bool late = (wave >> 2) & 1;
  if (late && n_tiles > 0) turn(0);
#pragma unroll 1
  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int32_t cur = ti & (NB - 1);
    if (!late) turn(ti);
    if (!active) {
      if (late && ti + 1 < n_tiles) turn(ti + 1);
      continue;
    }
    float x[4][4];  // keys 8 n + 2 t4 + (i & 1), heads gid + 8 (i >> 1)
    if constexpr (kTq) {
      int32_t I[4][4];
      int32_t z = 0x4B400000;
      asm volatile("" : "+r"(z));
#pragma unroll
      for (int32_t n = 0; n < 4; ++n)
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) I[n][i] = z;
#pragma unroll
      for (int32_t c = 0; c < 4; ++c)
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const uint2 b = reinterpret_cast<const uint2*>(sh.k[cur][n * 8 + gid])[((c ^ (gid & 3)) << 2) + t4];
          mma_ss(I[n], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b.x, b.y);
        }
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        const float2 s = *reinterpret_cast<const float2*>(&sh.kf[ti & 1][n * 8 + t4 * 2]);
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) x[n][i] = (__int_as_float(I[n][i]) - kMagic) * ((i & 1) ? s.y : s.x);
      }
    } else {
      const int32_t kl = (lane & 7) + ((lane >> 4) << 3), cl = (lane >> 3) & 1;
#pragma unroll
      for (int32_t g = 0; g < 8; g += KG) {
        uint32_t H[4][2] = {};
#pragma unroll
        for (int32_t c = g; c < g + KG; ++c)
#pragma unroll
          for (int32_t n = 0; n < 2; ++n) {
            uint32_t b0, b1, b2, b3;
            muse_cuda_ldmatrix_x4_b16(b0, b1, b2, b3, &sh.k[cur][n * 16 + kl][(c * 2 + cl) ^ (kl & 7)]);
            mma_h(H[n * 2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
            mma_h(H[n * 2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
          }
#pragma unroll
        for (int32_t n = 0; n < 4; ++n)
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            const float v = (i & 1) ? half_hi(H[n][i >> 1]) : half_lo(H[n][i >> 1]);
            x[n][i] = g ? x[n][i] + v : v;
          }
      }
    }
    const int32_t first = s_lo + ti * 32;
    if (first < t_start || first + 32 > min(base_p, s_end)) {  // the first and the last tiles only
      uint32_t seen = 0;
#pragma unroll 1
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t p = first + (i >> 1) * 8 + t4 * 2 + (i & 1), j = p - base_p;
        bool vis = p < s_end && p >= t_start;
        if (vis && j >= 0) {
          vis = (is_bidir != 0) ? true : (mask != 0ull ? (((mask >> static_cast<uint32_t>(j)) & 1ull) != 0ull) : (tail_off + j <= m_row));
          if (vis && swa_window > 0) vis = (q_pos - ((is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : p)) < swa_window;
        }
        seen |= static_cast<uint32_t>(vis) << i;
      }
#pragma unroll
      for (int32_t n = 0; n < 4; ++n)
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) x[n][i] = ((seen >> (n * 2 + (i & 1))) & 1u) ? x[n][i] : kNone;
    }
    float back[2], um[2], w[8][2];
    uint32_t pa[4] = {}, ph[2][4];
#pragma unroll
    for (int32_t h = 0; h < 2; ++h)
      um[h] = fmaxf(fmaxf(fmaxf(x[0][h * 2], x[0][h * 2 + 1]), fmaxf(x[1][h * 2], x[1][h * 2 + 1])),
                    fmaxf(fmaxf(x[2][h * 2], x[2][h * 2 + 1]), fmaxf(x[3][h * 2], x[3][h * 2 + 1])));
#pragma unroll
    for (int32_t s = 1; s < 4; s <<= 1)
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) um[h] = fmaxf(um[h], __shfl_xor_sync(0xffffffffu, um[h], s));
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) um[h] *= qs[h];
    if (um[0] - ref[0] > 40.0f || um[1] - ref[1] > 40.0f) {  // the first tile, then hardly ever
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        const float r = fmaxf(ref[h], um[h]), f = ex2(ref[h] - r);
        ref[h] = r;
        l[h] *= f;
        off[h] *= f;
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          o[t][h * 2] *= f;
          o[t][h * 2 + 1] *= f;
        }
      }
    }
#pragma unroll
    for (int32_t n = 0; n < 4; ++n)
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) w[n * 2 + (i & 1)][i >> 1] = ex2(fmaf(x[n][i], qs[i >> 1], -um[i >> 1]));
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      back[h] = ex2(um[h] - ref[h]);
      l[h] = fmaf(back[h], ((w[0][h] + w[1][h]) + (w[2][h] + w[3][h])) + ((w[4][h] + w[5][h]) + (w[6][h] + w[7][h])), l[h]);
    }
    if constexpr (kTq) {
      uint32_t q[8][2];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        const float2 s = *reinterpret_cast<const float2*>(&sh.vf[ti & 1][n * 8 + t4 * 2]);
#pragma unroll
        for (int32_t h = 0; h < 2; ++h) {
          q[n * 2][h] = __float_as_uint(fmaf(w[n * 2][h], s.x, dither[n][0]));
          q[n * 2 + 1][h] = __float_as_uint(fmaf(w[n * 2 + 1][h], s.y, dither[n][1]));
        }
      }
#pragma unroll
      for (int32_t r = 0; r < 2; ++r)
#pragma unroll
        for (int32_t h = 0; h < 2; ++h)
          pa[h + r * 2] = prmt(prmt(q[r * 4][h], q[r * 4 + 1][h], 0x0051u), prmt(q[r * 4 + 2][h], q[r * 4 + 3][h], 0x0051u), 0x5410u);
      const float vm = sh.vm[ti & 1];
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        back[h] *= vm;
        off[h] += back[h];
      }
    } else {
#pragma unroll
      for (int32_t n = 0; n < 4; ++n)
#pragma unroll
        for (int32_t h = 0; h < 2; ++h) ph[n >> 1][(n & 1) * 2 + h] = pack_f16(w[n * 2][h], w[n * 2 + 1][h]);
    }
    if (late && ti + 1 < n_tiles) turn(ti + 1);
    if constexpr (kTq) {
      const uint32_t* vt = reinterpret_cast<const uint32_t*>(sh.vt[ti & 3]);
      int32_t z = 0x4B400000;
      asm volatile("" : "+r"(z));
      const int32_t b = gid >> 2;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t c = j * 64 + b * 32 + (gid & 3) + ((t4 ^ (j & 3)) << 2);
        int32_t I[4];
        mma_us(I, pa[0], pa[1], pa[2], pa[3], vt[c + (b << 4)], vt[c + ((b ^ 1) << 4)], z);
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) o[j][i] = fmaf(back[i >> 1], __int_as_float(I[i]), o[j][i]);  // the offset comes off at the end
      }
    } else {
      const int32_t kl = lane & 15, cl = lane >> 4;
#pragma unroll
      for (int32_t c = 0; c < 8; ++c) {
        uint32_t H[2][2] = {};
#pragma unroll
        for (int32_t n = 0; n < 2; ++n) {
          uint32_t b0, b1, b2, b3;
          ldm_x4_trans(b0, b1, b2, b3, &sh.v[cur][n * 16 + kl][(c * 2 + cl) ^ (kl & 7)]);
          mma_h(H[0], ph[n][0], ph[n][1], ph[n][2], ph[n][3], b0, b1);
          mma_h(H[1], ph[n][0], ph[n][1], ph[n][2], ph[n][3], b2, b3);
        }
#pragma unroll
        for (int32_t i = 0; i < 2; ++i) {
          float* v = o[c * 2 + i];
          v[0] = fmaf(back[0], half_lo(H[i][0]), v[0]);
          v[1] = fmaf(back[0], half_hi(H[i][0]), v[1]);
          v[2] = fmaf(back[1], half_lo(H[i][1]), v[2]);
          v[3] = fmaf(back[1], half_hi(H[i][1]), v[3]);
        }
      }
    }
  }
  if (!active) return;
  // The mean of the values over the keys of this split, as FP16, and what it weighs: l * 2^ref.
  const size_t at = static_cast<size_t>(m_row * n_kv + kvh) * n_splits + split_id;
  float inv[2];
#pragma unroll
  for (int32_t h = 0; h < 2; ++h) {
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    if (!(ref[h] > kHas)) {
      ref[h] = kNone;
      l[h] = 0.0f;
    }
    inv[h] = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
  }
  if (t4 < 2) {
    m_part[at * 16 + gid + t4 * 8] = ref[t4];
    l_part[at * 16 + gid + t4 * 8] = l[t4];
  }
  if (n_tiles == 0) return;
  uint4* p = reinterpret_cast<uint4*>(o_part) + at * 256 + lane;
  const float z[2] = {kTq ? -kMagic * off[0] : 0.0f, kTq ? -kMagic * off[1] : 0.0f};
#pragma unroll
  for (int32_t t = 0; t < 16; t += 2)
    p[t * 16] = make_uint4(pack_f16((o[t][0] + z[0]) * inv[0], (o[t][1] + z[0]) * inv[0]),
                           pack_f16((o[t][2] + z[1]) * inv[1], (o[t][3] + z[1]) * inv[1]),
                           pack_f16((o[t + 1][0] + z[0]) * inv[0], (o[t + 1][1] + z[0]) * inv[0]),
                           pack_f16((o[t + 1][2] + z[1]) * inv[1], (o[t + 1][3] + z[1]) * inv[1]));
}

// ---- Third launch. Grid (n_kv, M), block 128. A warp adds up a quarter of the outputs; then a thread takes 16 outputs of one head.
struct AttnOut {
  float* f32;
  uint16_t *f16, *bf16;
  int8_t* qs;
  float* qd;
};  // each may be null
struct AttnMergeShared {
  float ref[64][16], l[64][16];
  alignas(16) float o[16][128];
};
template <bool kTq>
__device__ __forceinline__ void attn_merge(AttnMergeShared& sh, const float* __restrict__ packed, const float* __restrict__ o_part,
                                           const float* __restrict__ m_part, const float* __restrict__ l_part, const AttnOut& out,
                                           int32_t M, int32_t n_heads, int32_t n_kv, int32_t n_splits, int32_t salt_layer) noexcept {
  const int32_t kvh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  if (kvh >= n_kv || m >= M) return;
  const size_t at = static_cast<size_t>(m * n_kv + kvh) * n_splits;
  for (int32_t i = tid; i < n_splits * 16; i += 128) {
    sh.ref[0][i] = m_part[at * 16 + i];
    sh.l[0][i] = l_part[at * 16 + i];
  }
  __syncthreads();
  float top[2] = {-1e30f, -1e30f}, sum[2] = {0.0f, 0.0f}, o[4][4] = {};
#pragma unroll 4
  for (int32_t z = 0; z < n_splits; ++z)
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) top[h] = fmaxf(top[h], sh.ref[z][gid + h * 8]);
  const uint4* p = reinterpret_cast<const uint4*>(o_part) + at * 256 + wave * 64 + lane;
#pragma unroll 1
  for (int32_t z = 0; z < n_splits; z += 8) {
    uint4 v[8][2];
    float f[8][2];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const bool in = z + i < n_splits;
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        f[i][h] = in ? ex2(sh.ref[z + i][gid + h * 8] - top[h]) * sh.l[z + i][gid + h * 8] : 0.0f;
        sum[h] += f[i][h];
      }
      v[i][0] = v[i][1] = make_uint4(0u, 0u, 0u, 0u);
      if (f[i][0] > 0.0f || f[i][1] > 0.0f) {
        v[i][0] = p[(z + i) * 256];
        v[i][1] = p[(z + i) * 256 + 32];
      }  // a split without keys wrote nothing
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i)
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const uint4& w = v[i][t >> 1];
        const uint32_t a = (t & 1) ? w.z : w.x, b = (t & 1) ? w.w : w.y;
        o[t][0] = fmaf(f[i][0], half_lo(a), o[t][0]);
        o[t][1] = fmaf(f[i][0], half_hi(a), o[t][1]);
        o[t][2] = fmaf(f[i][1], half_lo(b), o[t][2]);
        o[t][3] = fmaf(f[i][1], half_hi(b), o[t][3]);
      }
  }
#pragma unroll
  for (int32_t h = 0; h < 2; ++h) {
    const float inv = (sum[h] > 0.0f ? 1.0f / sum[h] : 0.0f) * (kTq ? tq_kv::kInvSqrt128 : 1.0f);
#pragma unroll
    for (int32_t t = 0; t < 4; ++t)
      *reinterpret_cast<float2*>(&sh.o[gid + h * 8][wave * 32 + t * 8 + t4 * 2]) = make_float2(o[t][h * 2] * inv, o[t][h * 2 + 1] * inv);
  }
  __syncthreads();
  const int32_t head = tid >> 3, u = tid & 7;
  const size_t to = static_cast<size_t>(m) * n_heads * 128 + (kvh * 16 + head) * 128 + u * 16;
  const uint4* g = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(m) * (2 * n_heads * 128 + 2 * n_kv * 128) + kvh * 2048 +
                                                  1024 + head * 64) +
                   u * 2;
  const uint4 g0 = g[0], g1 = g[1];
  const uint32_t gate[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  float v[16];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const float4 f = reinterpret_cast<const float4*>(sh.o[head])[u * 4 + i];
    v[i * 4] = f.x;
    v[i * 4 + 1] = f.y;
    v[i * 4 + 2] = f.z;
    v[i * 4 + 3] = f.w;
  }
  if constexpr (kTq) {  // turn back
#pragma unroll
    for (int32_t s = 1; s < 16; s <<= 1)
#pragma unroll
      for (int32_t i = 0; i < 16; ++i)
        if ((i & s) == 0) {
          const float a = v[i], b = v[i + s];
          v[i] = a + b;
          v[i + s] = a - b;
        }
#pragma unroll
    for (int32_t s = 1; s < 8; s <<= 1) {
      const float sg = (u & s) ? -1.0f : 1.0f;
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) v[i] = fmaf(sg, v[i], __shfl_xor_sync(0xffffffffu, v[i], s));
    }
    const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, kvh);
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) v[i] *= tq_kv::dev_fwht_sign(u * 16 + i, salt);
  }
  float a = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
    v[i] *= (i & 1) ? half_hi(gate[i >> 1]) : half_lo(gate[i >> 1]);
    a = fmaxf(a, fabsf(v[i]));
  }
  if (out.qs) {  // 32 outputs share a scale
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    uint32_t w[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      auto b = [&](int32_t j) { return __float_as_uint(fmaf(v[i * 4 + j], id, 12582912.0f)); };
      w[i] = prmt(prmt(b(0), b(1), 0x0040u), prmt(b(2), b(3), 0x0040u), 0x5410u);
    }
    *reinterpret_cast<uint4*>(out.qs + to) = make_uint4(w[0], w[1], w[2], w[3]);
    if ((u & 1) == 0) out.qd[to >> 5] = a * (1.0f / 127.0f);
  }
  if (out.f32)
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
      reinterpret_cast<float4*>(out.f32 + to)[i] = make_float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
  if (out.f16)
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) reinterpret_cast<uint32_t*>(out.f16 + to)[i] = pack_f16(v[i * 2], v[i * 2 + 1]);
  if (out.bf16)
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) out.bf16[to + i] = dev_f32_to_bf16_rn(v[i]);
}
}  // namespace kps::keel::muse_kernels
