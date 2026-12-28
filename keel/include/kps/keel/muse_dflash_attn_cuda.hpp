// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The DFlash-2 drafter's attention over its TQ4 look-back, sm_80+, packed for small cards.
//
// k_muse_dflash_bidir_attn_tiled_tq4 keeps two copies of each 32-row tile in shared memory (41 KB), so two groups fit an
// SM: on 38 SMs a fourth caller costs a second wave (760 us against 394 for three). Here there is one copy
// (24 KB) and the next tile's packed words wait in registers, so four groups fit. With room to spare the look-back is
// split: each group walks a part, and the last to finish joins them. Unsplit, it differs from
// today's kernel in the last bit only.

#pragma once

#include "kps/keel/gpu_compat.hpp"
#include "kps/keel/muse_cuda_prims.hpp"
#include "kps/keel/turboquant_kv.hpp"

#if defined(__CUDACC__) && defined(VELLUM_DEVICE_KERNELS_ONLY)
namespace kps::keel::muse_kernels {

inline constexpr int32_t kDfAttnPartFloats = 16 * 130;  // for 16 rows: 128 sums, the running maximum and the weight

__device__ __forceinline__ float df_attn_f16_to_f32(uint16_t h) noexcept {
  float f;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ uint16_t df_attn_f32_to_f16(float f) noexcept {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h) : "f"(f));
  return h;
}
__device__ __forceinline__ void df_attn_load_a(const uint16_t* base, int32_t stride, int32_t gid, int32_t tid4,
                                               uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) noexcept {
  const int32_t c = tid4 * 2;
  a0 = *reinterpret_cast<const uint32_t*>(base + gid * stride + c);
  a1 = *reinterpret_cast<const uint32_t*>(base + (gid + 8) * stride + c);
  a2 = *reinterpret_cast<const uint32_t*>(base + gid * stride + c + 8);
  a3 = *reinterpret_cast<const uint32_t*>(base + (gid + 8) * stride + c + 8);
}
__device__ __forceinline__ float df_attn_wave_sum(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}
__device__ __forceinline__ float df_attn_wave_max(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
  return v;
}

// Grid: (n_heads, streams, n_splits), Block: 128. `parts` holds kDfAttnPartFloats for every group and `arrived` one zeroed
// count for every (stream, head); both are only used when n_splits > 1, which needs B_blk <= 16.
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_dflash_bidir_attn_packed_tq4(
    const float* __restrict__ q_all,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k_all,
    const uint16_t* __restrict__ blk_v_all,
    float* __restrict__ out_f32_all,
    uint16_t* __restrict__ out_f16_all,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t row_bytes,
    float* __restrict__ parts,
    uint32_t* __restrict__ arrived,
    int32_t n_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t split = static_cast<int32_t>(blockIdx.z);
  if (qh >= n_heads || n_kv <= 0 || B_blk <= 0 || swa_ring_cap <= 0) return;
  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const float* q_blk = q_all + static_cast<size_t>(b_idx * B_blk) * qdim;
  const uint16_t* blk_k = blk_k_all + static_cast<size_t>(b_idx * B_blk) * kvdim;
  const uint16_t* blk_v = blk_v_all + static_cast<size_t>(b_idx * B_blk) * kvdim;
  float* out_f32 = out_f32_all + static_cast<size_t>(b_idx * B_blk) * qdim;
  uint16_t* out_f16 = out_f16_all ? out_f16_all + static_cast<size_t>(b_idx * B_blk) * qdim : nullptr;
  const uint8_t* ctx_k = reinterpret_cast<const uint8_t*>(ctx_k_ptrs[b_idx]);
  const uint8_t* ctx_v = reinterpret_cast<const uint8_t*>(ctx_v_ptrs[b_idx]);
  const int32_t ctx_len = ctx_lens[b_idx];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t lr0 = tid >> 4;
  const int32_t lc = (tid & 15) * 8;

  __shared__ alignas(16) uint16_t sQ[16][128];
  __shared__ alignas(16) uint16_t sK[32][128];  // later the 16 rows of joined sums, as FP32
  __shared__ alignas(16) uint16_t sV[32][136];
  __shared__ alignas(16) float sS[16][32];
  __shared__ alignas(16) uint16_t sP[16][32];
  __shared__ float sAlpha[16];
  __shared__ float sRunMax[16];
  __shared__ float sRunSum[16];
  __shared__ uint32_t sLast;

  const float scale_log2 = rsqrtf(128.0f) * 1.4426950408889634f;
  const int32_t first = (swa_window > 0 && ctx_len + 1 > swa_window) ? max(0, ctx_len + 1 - swa_window) : 0;
  const int32_t ring0 = first % swa_ring_cap;  // the window is shorter than the ring, so one wrap at most follows
  const int32_t n_ctx = (ctx_len > first) ? ((ctx_len - first + 31) / 32) : 0;
  const int32_t n_all = n_ctx + (B_blk + 31) / 32;
  const int32_t t0 = static_cast<int32_t>(static_cast<int64_t>(n_all) * split / n_splits);
  const int32_t t1 = static_cast<int32_t>(static_cast<int64_t>(n_all) * (split + 1) / n_splits);
  const int32_t sc_off = n_kv * 64 + kvh * 2;
  const int32_t pk_off = kvh * 64 + (lc >> 1);

  uint32_t kw[4], vw[4];
  float ks[4], vs[4];
  const auto peek = [&](int32_t ti) __attribute__((always_inline)) {  // the next tile's packed words, into registers
    if (ti >= n_ctx) return;
    const int32_t base = ti * 32;
    const int32_t cnt = min(32, ctx_len - first - base);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = lr0 + p * 8;
      kw[p] = vw[p] = 0u;
      ks[p] = vs[p] = 0.0f;
      if (r < cnt) {
        int32_t st = ring0 + base + r;
        if (st >= swa_ring_cap) st -= swa_ring_cap;
        const uint8_t* krow = ctx_k + static_cast<size_t>(st) * row_bytes;
        const uint8_t* vrow = ctx_v + static_cast<size_t>(st) * row_bytes;
        kw[p] = *reinterpret_cast<const uint32_t*>(krow + pk_off);
        vw[p] = *reinterpret_cast<const uint32_t*>(vrow + pk_off);
        ks[p] = df_attn_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + sc_off));
        vs[p] = df_attn_f16_to_f32(*reinterpret_cast<const uint16_t*>(vrow + sc_off));
      }
    }
  };
  const auto place = [&](int32_t ti) __attribute__((always_inline)) {
    const int32_t base = (ti - n_ctx) * 32;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = lr0 + p * 8;
      uint4 k = make_uint4(0u, 0u, 0u, 0u), v = k;
      if (ti < n_ctx) {
        if (r < min(32, ctx_len - first - ti * 32)) {
          k = tq_kv::dev_tq4_unpack8_f16(kw[p], ks[p]);
          v = tq_kv::dev_tq4_unpack8_f16(vw[p], vs[p]);
        }
      } else if (base + r < B_blk) {
        const size_t off = static_cast<size_t>(base + r) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
        k = *reinterpret_cast<const uint4*>(blk_k + off);
        v = *reinterpret_cast<const uint4*>(blk_v + off);
      }
      *reinterpret_cast<uint4*>(&sK[r][lc]) = k;
      *reinterpret_cast<uint4*>(&sV[r][lc]) = v;
    }
  };

  for (int32_t m_base = 0; m_base < B_blk; m_base += 16) {
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = lr0 + p * 8;
      uint4 w = make_uint4(0u, 0u, 0u, 0u);
      if (m_base + r < B_blk) {
        const float* qp = q_blk + static_cast<size_t>(m_base + r) * qdim + static_cast<size_t>(qh) * 128u + lc;
        const float4 a = *reinterpret_cast<const float4*>(qp);
        const float4 b = *reinterpret_cast<const float4*>(qp + 4);
        const auto two = [&](float x, float y) __attribute__((always_inline)) {
          return static_cast<uint32_t>(df_attn_f32_to_f16(x * scale_log2)) |
                 (static_cast<uint32_t>(df_attn_f32_to_f16(y * scale_log2)) << 16);
        };
        w = make_uint4(two(a.x, a.y), two(a.z, a.w), two(b.x, b.y), two(b.z, b.w));
      }
      *reinterpret_cast<uint4*>(&sQ[r][lc]) = w;
    }
    if (tid < 16) {
      sRunMax[tid] = -1e30f;
      sRunSum[tid] = 0.0f;
    }
    float O[4][4] = {};
    peek(t0);

#pragma unroll 1
    for (int32_t ti = t0; ti < t1; ++ti) {
      place(ti);
      if (ti + 1 < t1) peek(ti + 1);
      __syncthreads();
      const bool from_blk = (ti >= n_ctx);
      const int32_t t_base = from_blk ? ((ti - n_ctx) * 32) : (first + ti * 32);
      const int32_t t_cnt = from_blk ? min(32, B_blk - t_base) : min(32, ctx_len - t_base);

      float s[4] = {0.f, 0.f, 0.f, 0.f};
      const int32_t k_row = wave * 8 + gid;
#pragma unroll
      for (int32_t k = 0; k < 128; k += 16) {
        uint32_t a0, a1, a2, a3;
        df_attn_load_a(&sQ[0][k], 128, gid, tid4, a0, a1, a2, a3);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][k + tid4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][k + tid4 * 2 + 8]);
        muse_cuda_mma_m16n8k16_f32_f16(s, a0, a1, a2, a3, b0, b1, s);
      }
      const int32_t sc0 = wave * 8 + tid4 * 2;
      sS[gid][sc0] = s[0];
      sS[gid][sc0 + 1] = s[1];
      sS[gid + 8][sc0] = s[2];
      sS[gid + 8][sc0 + 1] = s[3];
      __syncthreads();

#pragma unroll
      for (int32_t ri = 0; ri < 4; ++ri) {
        const int32_t r = wave * 4 + ri;
        const int32_t my_start = (swa_window > 0 && ctx_len + m_base + r + 1 > swa_window)
                                     ? max(0, ctx_len + m_base + r + 1 - swa_window) : 0;
        const bool valid = (lane < t_cnt) && (from_blk || (t_base + lane >= my_start));
        const float val = valid ? sS[r][lane] : -1e30f;
        const float tile_max = df_attn_wave_max(val);
        float alpha = 1.0f, p = 0.0f;
        if (tile_max > -1e29f) {
          const float prev = sRunMax[r];
          const float now = fmaxf(prev, tile_max);
          alpha = exp2f(prev - now);
          p = valid ? exp2f(val - now) : 0.0f;
          const float tsum = df_attn_wave_sum(p);
          if (lane == 0) {
            sRunSum[r] = sRunSum[r] * alpha + tsum;
            sRunMax[r] = now;
          }
        }
        sP[r][lane] = df_attn_f32_to_f16(p);
        if (lane == 0) sAlpha[r] = alpha;
      }
      __syncthreads();

      const float al0 = sAlpha[gid], al1 = sAlpha[gid + 8];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        O[t][0] *= al0; O[t][1] *= al0;
        O[t][2] *= al1; O[t][3] *= al1;
      }
#pragma unroll
      for (int32_t k = 0; k < 32; k += 16) {
        uint32_t a0, a1, a2, a3;
        df_attn_load_a(&sP[0][k], 32, gid, tid4, a0, a1, a2, a3);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t d = wave * 32 + t * 8 + gid;
          const uint32_t b0 = static_cast<uint32_t>(sV[k + tid4 * 2][d]) | (static_cast<uint32_t>(sV[k + tid4 * 2 + 1][d]) << 16u);
          const uint32_t b1 = static_cast<uint32_t>(sV[k + tid4 * 2 + 8][d]) | (static_cast<uint32_t>(sV[k + tid4 * 2 + 9][d]) << 16u);
          muse_cuda_mma_m16n8k16_f32_f16(O[t], a0, a1, a2, a3, b0, b1, O[t]);
        }
      }
      __syncthreads();  // the tile is read; the next may be placed over it
    }

    float sum0 = sRunSum[gid], sum1 = sRunSum[gid + 8];
    if (n_splits > 1) {
      const int32_t mine = (b_idx * n_heads + qh) * n_splits;
      float* part = parts + static_cast<size_t>(mine + split) * kDfAttnPartFloats;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t d = wave * 32 + t * 8 + tid4 * 2;
        part[gid * 130 + d] = O[t][0];
        part[gid * 130 + d + 1] = O[t][1];
        part[(gid + 8) * 130 + d] = O[t][2];
        part[(gid + 8) * 130 + d + 1] = O[t][3];
      }
      if (tid < 16) {
        part[tid * 130 + 128] = sRunMax[tid];
        part[tid * 130 + 129] = sRunSum[tid];
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        // The last sets the count back to nothing. Left to run on, it stood at 2 after a two-part launch, and the next
        // four-part launch joined half its parts: a lone caller's drafts landed a third fewer words.
        uint32_t* count = arrived + b_idx * n_heads + qh;
        sLast = (atomicAdd(count, 1u) + 1u == static_cast<uint32_t>(n_splits)) ? 1u : 0u;
        if (sLast != 0u) (void)atomicExch(count, 0u);
      }
      __syncthreads();
      if (sLast == 0u) return;
      __threadfence();
      // The last to arrive joins the parts in their own order, whoever it is: the same result every time.
      const volatile float* all = parts + static_cast<size_t>(mine) * kDfAttnPartFloats;
      float top0 = -1e30f, top1 = -1e30f;
      for (int32_t i = 0; i < n_splits; ++i) {
        top0 = fmaxf(top0, all[i * kDfAttnPartFloats + gid * 130 + 128]);
        top1 = fmaxf(top1, all[i * kDfAttnPartFloats + (gid + 8) * 130 + 128]);
      }
      sum0 = sum1 = 0.0f;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) O[t][0] = O[t][1] = O[t][2] = O[t][3] = 0.0f;
      for (int32_t i = 0; i < n_splits; ++i) {
        const volatile float* r0 = all + i * kDfAttnPartFloats + gid * 130;
        const volatile float* r1 = r0 + 8 * 130;
        const float w0 = exp2f(r0[128] - top0), w1 = exp2f(r1[128] - top1);
        sum0 += w0 * r0[129];
        sum1 += w1 * r1[129];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t d = wave * 32 + t * 8 + tid4 * 2;
          O[t][0] += w0 * r0[d];
          O[t][1] += w0 * r0[d + 1];
          O[t][2] += w1 * r1[d];
          O[t][3] += w1 * r1[d + 1];
        }
      }
    }

    const float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
    const float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
    float (*sOut)[128] = reinterpret_cast<float (*)[128]>(&sK[0][0]);
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t d = wave * 32 + t * 8 + tid4 * 2;
      sOut[gid][d] = O[t][0] * inv0;
      sOut[gid][d + 1] = O[t][1] * inv0;
      sOut[gid + 8][d] = O[t][2] * inv1;
      sOut[gid + 8][d + 1] = O[t][3] * inv1;
    }
    __syncthreads();
    for (int32_t r = wave; r < 16; r += 4) {
      if (m_base + r >= B_blk) continue;
      float4 v = *reinterpret_cast<const float4*>(&sOut[r][lane * 4]);
      tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/true);
      const size_t oi = static_cast<size_t>(m_base + r) * qdim + static_cast<size_t>(qh) * 128u + lane * 4;
      *reinterpret_cast<float4*>(out_f32 + oi) = v;
      if (out_f16) {
        out_f16[oi] = df_attn_f32_to_f16(v.x);
        out_f16[oi + 1] = df_attn_f32_to_f16(v.y);
        out_f16[oi + 2] = df_attn_f32_to_f16(v.z);
        out_f16[oi + 3] = df_attn_f32_to_f16(v.w);
      }
    }
    __syncthreads();
  }
#else
  (void)q_all; (void)ctx_k_ptrs; (void)ctx_v_ptrs; (void)ctx_lens; (void)blk_k_all; (void)blk_v_all; (void)out_f32_all;
  (void)out_f16_all; (void)B_blk; (void)n_heads; (void)n_kv; (void)swa_window; (void)swa_ring_cap; (void)row_bytes;
  (void)parts; (void)arrived; (void)n_splits;
#endif
}

}  // namespace kps::keel::muse_kernels
#endif  // __CUDACC__ && VELLUM_DEVICE_KERNELS_ONLY
