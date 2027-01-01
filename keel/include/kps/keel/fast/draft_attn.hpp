// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Tree verify attention, same inputs, outputs and split rule as k_muse_gqa16_tree_shared (FP16 keys and values) and
// k_muse_gqa16_tree_shared_tq8k (INT8 keys, 4-bit values). 32 keys a tile. The next tile is read while this one is worked on,
// values are transposed by ldmatrix, and probabilities stay in the registers that need them. Grid (n_kv, (M+7)/8, splits), block 256.
#pragma once

namespace kps::keel::muse_kernels {
#if defined(__CUDACC__)
// Brings bytes from p on into the L2 cache while other work runs. Warp me of n takes an even share.
__device__ __forceinline__ void read_ahead(const void* p, int32_t bytes, int32_t me, int32_t n) noexcept {
  const int32_t lines = bytes / n / 1024;  // rows of 32 sectors of 32 bytes a warp
  const char* c = static_cast<const char*>(p) + static_cast<size_t>(lines) * 1024u * me + (threadIdx.x & 31) * 32;
  uint32_t sum = 0;
#pragma unroll 1
  for (int32_t i = 0; i < lines; i += 16) {
    uint32_t v[16];
#pragma unroll
    for (int32_t k = 0; k < 16; ++k) {
      v[k] = 0;
      if (i + k < lines) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v[k]) : "l"(c + static_cast<size_t>(i + k) * 1024u));
    }
#pragma unroll
    for (int32_t k = 0; k < 16; ++k) sum += v[k];
  }
  __shared__ uint32_t s_keep;  // the assembler drops reads whose result goes nowhere
  *const_cast<volatile uint32_t*>(&s_keep) = sum;
}
__device__ __forceinline__ void ldm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t f16x2(float a, float b) noexcept {
  return static_cast<uint32_t>(dev_f32_to_f16(a)) | (static_cast<uint32_t>(dev_f32_to_f16(b)) << 16);
}

// Drafter attention, same result as k_muse_dflash_bidir_attn_tiled_tq4: B_blk <= 16 query rows, four heads of one key head a
// block (a warp each), keys split into gridDim.z parts; the last part to finish joins them. Grid (n_kv, callers, splits), block 128.
__device__ __forceinline__ void dflash_attn_fast(const float* __restrict__ q, const uint64_t* __restrict__ ctx_k_ptrs,
                                                 const uint64_t* __restrict__ ctx_v_ptrs, const int32_t* __restrict__ ctx_lens,
                                                 const uint16_t* __restrict__ blk_k, const uint16_t* __restrict__ blk_v,
                                                 float* __restrict__ out_f32, uint16_t* __restrict__ out_f16, int32_t B_blk,
                                                 int32_t n_heads, int32_t n_kv, int32_t swa_window, int32_t ring, int32_t rb,
                                                 float* __restrict__ parts, uint32_t* __restrict__ done) noexcept {
  constexpr float kNone = -1e30f, kHas = -1e29f;
  const int32_t kvh = blockIdx.x, b = blockIdx.y, sid = blockIdx.z, splits = gridDim.z;
  const int32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3, qh = kvh * 4 + wave;
  const int32_t qdim = n_heads * 128, kvdim = n_kv * 128, ctx_len = ctx_lens[b];
  const uint8_t* __restrict__ kc = reinterpret_cast<const uint8_t*>(ctx_k_ptrs[b]);
  const uint8_t* __restrict__ vc = reinterpret_cast<const uint8_t*>(ctx_v_ptrs[b]);
  auto win = [&](int32_t m) { return (swa_window > 0 && ctx_len + m + 1 > swa_window) ? max(0, ctx_len + m + 1 - swa_window) : 0; };
  const int32_t start = win(0), n_ctx = (max(0, ctx_len - start) + 31) >> 5, n_all = n_ctx + 1;
  const int32_t t_lo = n_all * sid / splits, t_hi = n_all * (sid + 1) / splits;
  __shared__ struct alignas(128) {
    alignas(16) uint4 k[32][16];
    alignas(16) uint4 v[32][16];
  } sh;
  __shared__ uint32_t s_last;
  const float scale = rsqrtf(128.0f) * 1.4426950408889634f;
  uint32_t qa[8][4];
  const float* __restrict__ q0 = q + static_cast<size_t>(b * B_blk + gid) * qdim + qh * 128;
#pragma unroll
  for (int32_t c = 0; c < 8; ++c)
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      if (gid + (i & 1) * 8 < B_blk) {
        const float2 v = *reinterpret_cast<const float2*>(q0 + static_cast<size_t>(i & 1) * 8 * qdim + c * 16 + (i >> 1) * 8 + t4 * 2);
        qa[c][i] = f16x2(v.x * scale, v.y * scale);
      } else qa[c][i] = 0u;
    }
  const int32_t key = tid >> 2, c4 = tid & 3;
  uint4 pk = make_uint4(0u, 0u, 0u, 0u), pv = pk;
  float ks = 0.0f, vs = 0.0f;
  auto load = [&](int32_t ti) __attribute__((always_inline)) {
    if (ti >= n_ctx) return;
    const int32_t t = start + ti * 32 + key;
    const bool in = t < ctx_len;
    const size_t s = static_cast<size_t>(ring > 0 ? ((in ? t : start) % ring) : (in ? t : start)) * rb;
    pk = reinterpret_cast<const uint4*>(kc + s + kvh * 64)[c4];
    pv = reinterpret_cast<const uint4*>(vc + s + kvh * 64)[c4];
    ks = in ? dev_f16_to_f32(reinterpret_cast<const uint16_t*>(kc + s + n_kv * 64)[kvh]) : 0.0f;
    vs = in ? dev_f16_to_f32(reinterpret_cast<const uint16_t*>(vc + s + n_kv * 64)[kvh]) : 0.0f;
  };
  float o[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t)
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) o[t][i] = 0.0f;
  float m_cur[2] = {kNone, kNone}, l_cur[2] = {0.0f, 0.0f};
  if (t_lo < t_hi) load(t_lo);
#pragma unroll 1
  for (int32_t ti = t_lo; ti < t_hi; ++ti) {
    const bool blk = ti >= n_ctx;
    if (!blk) {
      const uint32_t kw[4] = {pk.x, pk.y, pk.z, pk.w}, vw[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t s = (c4 * 4 + i) ^ (key & 7);
        sh.k[key][s] = tq_kv::dev_tq4_unpack8_f16(kw[i], ks);
        sh.v[key][s] = tq_kv::dev_tq4_unpack8_f16(vw[i], vs);
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t c = c4 * 4 + i, s = c ^ (key & 7);
        const size_t off = (static_cast<size_t>(b * B_blk + key) * kvdim + kvh * 128 + c * 8);
        sh.k[key][s] = key < B_blk ? *reinterpret_cast<const uint4*>(blk_k + off) : make_uint4(0u, 0u, 0u, 0u);
        sh.v[key][s] = key < B_blk ? *reinterpret_cast<const uint4*>(blk_v + off) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
    if (ti + 1 < t_hi) load(ti + 1);
    const int32_t first = blk ? 0 : start + ti * 32, cnt = blk ? B_blk : min(32, ctx_len - first);
    float x[4][4];
#pragma unroll
    for (int32_t n = 0; n < 4; ++n)
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) x[n][i] = 0.0f;
    const int32_t kk = (lane & 7) + ((lane >> 4) << 3), ck = (lane >> 3) & 1;
#pragma unroll
    for (int32_t c = 0; c < 8; ++c)
#pragma unroll
      for (int32_t n = 0; n < 2; ++n) {
        uint32_t b0, b1, b2, b3;
        ldm_x4(b0, b1, b2, b3, &sh.k[n * 16 + kk][(c * 2 + ck) ^ (kk & 7)]);
        muse_cuda_mma_m16n8k16_f32_f16(x[n * 2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1, x[n * 2]);
        muse_cuda_mma_m16n8k16_f32_f16(x[n * 2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3, x[n * 2 + 1]);
      }
    if (blk || cnt < 32 || ti == 0) {
#pragma unroll
      for (int32_t n = 0; n < 4; ++n)
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const int32_t kl = n * 8 + t4 * 2 + (i & 1);
          if (kl >= cnt || (!blk && first + kl < win(gid + (i >> 1) * 8))) x[n][i] = kNone;
        }
    }
    float al[2];
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      float tm = kNone;
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) tm = fmaxf(tm, fmaxf(x[n][h * 2], x[n][h * 2 + 1]));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
      tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
      const float mn = fmaxf(m_cur[h], tm);
      al[h] = (mn > m_cur[h]) ? exp2f(m_cur[h] - mn) : 1.0f;
      float ps = 0.0f;
#pragma unroll
      for (int32_t n = 0; n < 4; ++n)
#pragma unroll
        for (int32_t i = 0; i < 2; ++i) {
          const float v = x[n][h * 2 + i], p = (v > kHas) ? exp2f(v - mn) : 0.0f;
          x[n][h * 2 + i] = p;
          ps += p;
        }
      ps += __shfl_xor_sync(0xffffffffu, ps, 1);
      ps += __shfl_xor_sync(0xffffffffu, ps, 2);
      l_cur[h] = l_cur[h] * al[h] + ps;
      m_cur[h] = mn;
    }
    if (al[0] != 1.0f || al[1] != 1.0f) {
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        o[t][0] *= al[0];
        o[t][1] *= al[0];
        o[t][2] *= al[1];
        o[t][3] *= al[1];
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int32_t n = 0; n < 4; ++n) {
      pa[n >> 1][(n & 1) * 2] = f16x2(x[n][0], x[n][1]);
      pa[n >> 1][(n & 1) * 2 + 1] = f16x2(x[n][2], x[n][3]);
    }
    const int32_t kv = lane & 15, cv = lane >> 4;
#pragma unroll
    for (int32_t c = 0; c < 8; ++c)
#pragma unroll
      for (int32_t n = 0; n < 2; ++n) {
        uint32_t b0, b1, b2, b3;
        ldm_x4_trans(b0, b1, b2, b3, &sh.v[n * 16 + kv][(c * 2 + cv) ^ (kv & 7)]);
        muse_cuda_mma_m16n8k16_f32_f16(o[c * 2], pa[n][0], pa[n][1], pa[n][2], pa[n][3], b0, b1, o[c * 2]);
        muse_cuda_mma_m16n8k16_f32_f16(o[c * 2 + 1], pa[n][0], pa[n][1], pa[n][2], pa[n][3], b2, b3, o[c * 2 + 1]);
      }
    __syncthreads();
  }
  if (splits > 1) {
    const int32_t group = b * n_kv + kvh;
    float4* base = reinterpret_cast<float4*>(parts) + static_cast<size_t>(group) * splits * 17 * 128 + tid;
    float4* mine = base + static_cast<size_t>(sid) * 17 * 128;
    mine[0] = make_float4(m_cur[0], m_cur[1], l_cur[0], l_cur[1]);
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) mine[(t + 1) * 128] = make_float4(o[t][0], o[t][1], o[t][2], o[t][3]);
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(done + group, 1u) == static_cast<uint32_t>(splits - 1)) ? 1u : 0u;
    __syncthreads();
    if (s_last == 0u) return;
    if (tid == 0) done[group] = 0u;
    __threadfence();
    float mt[2] = {kNone, kNone};
#pragma unroll 1
    for (int32_t s = 0; s < splits; ++s) {
      const float4 v = base[static_cast<size_t>(s) * 17 * 128];
      mt[0] = fmaxf(mt[0], v.x);
      mt[1] = fmaxf(mt[1], v.y);
    }
    l_cur[0] = l_cur[1] = 0.0f;
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
#pragma unroll 1
    for (int32_t s = 0; s < splits; ++s) {
      const float4* p = base + static_cast<size_t>(s) * 17 * 128;
      const float4 v = p[0];
      const float w0 = v.x > kHas ? exp2f(v.x - mt[0]) : 0.0f, w1 = v.y > kHas ? exp2f(v.y - mt[1]) : 0.0f;
      l_cur[0] += w0 * v.z;
      l_cur[1] += w1 * v.w;
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        const float4 u = p[(t + 1) * 128];
        o[t][0] += w0 * u.x;
        o[t][1] += w0 * u.y;
        o[t][2] += w1 * u.z;
        o[t][3] += w1 * u.w;
      }
    }
  }
  float* sf = reinterpret_cast<float*>(&sh);  // [warp][8 rows][128]
#pragma unroll
  for (int32_t h = 0; h < 2; ++h) {
    const float inv = l_cur[h] > 0.0f ? 1.0f / l_cur[h] : 0.0f;
#pragma unroll
    for (int32_t t = 0; t < 16; ++t)
      *reinterpret_cast<float2*>(&sf[wave * 1024 + gid * 128 + t * 8 + t4 * 2]) = make_float2(o[t][h * 2] * inv, o[t][h * 2 + 1] * inv);
    __syncthreads();
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t m = h * 8 + r;
      if (m >= B_blk) continue;
      float4 ov = *reinterpret_cast<const float4*>(&sf[wave * 1024 + r * 128 + lane * 4]);
      tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
      const size_t oi = static_cast<size_t>(b * B_blk + m) * qdim + qh * 128 + lane * 4;
      *reinterpret_cast<float4*>(out_f32 + oi) = ov;
      if (out_f16) *reinterpret_cast<uint2*>(out_f16 + oi) = make_uint2(f16x2(ov.x, ov.y), f16x2(ov.z, ov.w));
    }
    __syncthreads();
  }
}
#endif
}  // namespace kps::keel::muse_kernels
