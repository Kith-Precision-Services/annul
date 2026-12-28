// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The short list: the K words with the highest scores in each row, before they are scored exactly.
#pragma once

#include <cstdint>

#include "kps/keel/gpu_compat.hpp"
#include "kps/keel/muse_cuda_prims.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
__device__ __forceinline__ bool muse_sl_is_finite_f32(float v) noexcept {
  uint32_t bits = 0u;
  __builtin_memcpy(&bits, &v, 4);
  return (bits & 0x7FFFFFFFu) < 0x7F800000u;
}

// One thread's share of a row of scores: fn(four scores, index of the first). Four wide loads leave together, so a walk
// waits for memory once for 16 scores. A row that is not 16-byte aligned comes one score at a time, the rest NaN.
template <typename F>
__device__ __forceinline__ void muse_sl_each_score4(const float* __restrict__ row, int32_t n, int32_t tid, F&& fn) {
  const int32_t n4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (n >> 2) : 0;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  int32_t i = tid;
  for (; i + 768 < n4; i += 1024) {
    const float4 v[4] = {row4[i], row4[i + 256], row4[i + 512], row4[i + 768]};
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) fn(v[q], (i + q * 256) << 2);
  }
  for (; i < n4; i += 256) fn(row4[i], i << 2);
  const float nan = __int_as_float(0x7fc00000);
  for (int32_t j = (n4 << 2) + tid; j < n; j += 256) fn(make_float4(row[j], nan, nan, nan), j);
}

// The same walk for a few hits: want(score) is asked of all, hit(index) runs for those it wants, in one copy of its body.
template <typename W, typename F>
__device__ __forceinline__ void muse_sl_each_hit(const float* __restrict__ row, int32_t n, int32_t tid, W&& want, F&& hit) {
  const int32_t n4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (n >> 2) : 0;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  auto bits = [&](float4 v) __attribute__((always_inline)) -> uint32_t {
    return (want(v.x) ? 1u : 0u) | (want(v.y) ? 2u : 0u) | (want(v.z) ? 4u : 0u) | (want(v.w) ? 8u : 0u);
  };
  const int32_t n_scalar = n - (n4 << 2);
  for (int32_t i = tid; i < max(n4, n_scalar); i += 1024) {
    uint32_t m4 = 0u, m1 = 0u;
    float4 v[4];
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) v[q] = (i + q * 256 < n4) ? row4[i + q * 256] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      if (i + q * 256 < n4) m4 |= bits(v[q]) << (4 * q);
      if (i + q * 256 < n_scalar && want(row[(n4 << 2) + i + q * 256])) m1 |= 1u << q;
    }
    uint32_t m = m4 | (m1 << 16);
    while (m != 0u) {
      const int32_t b = __ffs(static_cast<int32_t>(m)) - 1;
      m &= m - 1u;
      hit((b < 16) ? (((i + (b >> 2) * 256) << 2) + (b & 3)) : ((n4 << 2) + i + (b - 16) * 256));
    }
  }
}

// On NVIDIA each thread keeps its share of the high scores after the second walk, and all later walks go over those
// alone: a row is 800 KB, so six walks over sixteen rows are 78 MB from memory. How high is high: the eighth lowest of the
// 256 threads' best scores, whatever the scores look like. About one score in 230 lies above it. Where a thread finds
// more than it can keep, or the list ends below that mark, the row is walked whole as before. The list is the same.
#if defined(__CUDACC__)
inline constexpr int32_t kMuseSlKept = 16;
#else
inline constexpr int32_t kMuseSlKept = 0;
#endif

// Uniform linear-range 1024-bin histogram select (zero float-exponent atomic collisions!).
// Grid: (M, 1, 1), Block: 256. Shared memory: ~8.2 KiB.
extern "C" __global__ void __launch_bounds__(256) k_muse_lm_head_topk_radix(
    const float* __restrict__ scores,
    const int32_t* __restrict__ in_ids,
    const int32_t* __restrict__ force_ids,
    const int32_t* __restrict__ dev_n_force,
    int32_t n_force_scalar,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_counts,
    float* __restrict__ out_margins,
    int32_t M,
    int32_t N_in,
    int32_t K,
    int32_t id_stride,
    int32_t vocab_size) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ uint32_t s_hist[1024];
  __shared__ float s_min[8];
  __shared__ float s_max[8];
  __shared__ int32_t s_force[256];
  __shared__ uint32_t s_seen_force[256];
  __shared__ float s_lo;
  __shared__ float s_hi;
  __shared__ float s_gmax;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_gt;
  __shared__ uint32_t s_eq;
  __shared__ uint32_t s_above_at[256];
  __shared__ uint32_t s_edge_at[256];
  __shared__ int32_t s_done;
#if defined(__CUDACC__)
  __shared__ float s_best[256];
  __shared__ float s_kept[256][kMuseSlKept];
  __shared__ int32_t s_kept_at[256][kMuseSlKept];
  __shared__ float s_mark;     // every score from here up is kept
  __shared__ int32_t s_whole;  // the row is walked whole
#endif
  __shared__ int32_t s_n_force;

  const float* row = scores + static_cast<size_t>(m) * static_cast<size_t>(N_in);
  int32_t* out_row = out_ids + static_cast<size_t>(m) * static_cast<size_t>(id_stride);

  if (tid == 0) {
    int32_t nf = (force_ids != nullptr) ? ((dev_n_force != nullptr) ? (*dev_n_force) : n_force_scalar) : 0;
    s_n_force = max(0, min(256, nf));
    s_rem = static_cast<uint32_t>(max(0, min(K, N_in)));
    s_gt = 0u;
    s_eq = 0u;
    s_done = 0;
  }
  __syncthreads();
  const int32_t nf = s_n_force;
  s_force[tid] = (tid < nf) ? force_ids[tid] : -1;
  s_seen_force[tid] = 0u;
  __syncthreads();

  if (N_in <= K) {
    const int32_t n_emit = min(N_in, id_stride);
    for (int32_t i = tid; i < n_emit; i += 256) {
      const int32_t tok = (in_ids != nullptr) ? in_ids[i] : i;
      out_row[i] = tok;
      for (int32_t j = 0; j < nf; ++j) {
        if (s_force[j] == tok) s_seen_force[j] = 1u;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t wr = n_emit;
      for (int32_t j = 0; j < nf && wr < id_stride; ++j) {
        const int32_t fid = s_force[j];
        if (fid >= 0 && fid < vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
      }
      if (out_counts != nullptr) out_counts[m] = wr;
      if (out_margins != nullptr) out_margins[m] = 1e30f;
    }
    return;
  }

  float lmin = 3.402823466e+38f;
  float lmax = -3.402823466e+38f;
  bool lhas = false, lodd = false;
  muse_sl_each_score4(row, N_in, tid, [&](float4 v, int32_t) __attribute__((always_inline)) {
    const float four[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      if (!muse_sl_is_finite_f32(four[q])) { lodd = true; continue; }
      lmin = fminf(lmin, four[q]);
      lmax = fmaxf(lmax, four[q]);
      lhas = true;
    }
  });
  float wmin = lhas ? lmin : 3.402823466e+38f;
  float wmax = lhas ? lmax : -3.402823466e+38f;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    wmin = fminf(wmin, __shfl_xor(wmin, off, 32));
    wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
  }
  if (lane == 0) { s_min[wave] = wmin; s_max[wave] = wmax; }
  __syncthreads();
  if (tid == 0) {
    float gmn = s_min[0], gmx = s_max[0];
    for (int32_t w = 1; w < 8; ++w) { gmn = fminf(gmn, s_min[w]); gmx = fmaxf(gmx, s_max[w]); }
    s_lo = gmn;
    s_hi = gmx;
    s_gmax = gmx;
    if (!(gmx > gmn)) s_done = 1;
  }
#if defined(__CUDACC__)
  s_best[tid] = lhas ? lmax : -3.402823466e+38f;
  if (tid == 0) { s_mark = 3.402823466e+38f; s_whole = 0; }
#endif
  __syncthreads();

  (void)lodd;
  // each(fn): fn(score, index) for this thread's scores, in the same order either way.
  int32_t n_kept = 0;
  bool whole = true;
  const auto each = [&](auto&& fn) __attribute__((always_inline)) {
#if defined(__CUDACC__)
    if (!whole) {
      for (int32_t q = 0; q < n_kept; ++q) fn(s_kept[tid][q], s_kept_at[tid][q]);
      return;
    }
#endif
    muse_sl_each_score4(row, N_in, tid, [&](float4 v, int32_t i) __attribute__((always_inline)) {
      const float four[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int32_t q = 0; q < 4; ++q) fn(four[q], i + q);
    });
  };
#if defined(__CUDACC__)
  if (s_done == 0) {
    int32_t below = 0;
    for (int32_t t = 0; t < 256; ++t) below += (s_best[t] < s_best[tid] || (s_best[t] == s_best[tid] && t < tid)) ? 1 : 0;
    if (below == 7) s_mark = s_best[tid];
    __syncthreads();
    const float mark = s_mark;
    muse_sl_each_hit(row, N_in, tid, [&](float v) __attribute__((always_inline)) { return !(v < mark); },
                     [&](int32_t i) __attribute__((always_inline)) {
      if (n_kept < kMuseSlKept) { s_kept[tid][n_kept] = row[i]; s_kept_at[tid][n_kept] = i; }
      ++n_kept;
    });
    if (n_kept > kMuseSlKept || lodd) s_whole = 1;  // a score that is no number counts as wanted wherever it lies
    __syncthreads();
    whole = (s_whole != 0);
    __syncthreads();
  }
#endif

  for (int32_t pass = 0; pass < 3 && s_done == 0; ++pass) {
    for (int32_t h = tid; h < 1024; h += 256) s_hist[h] = 0u;
    __syncthreads();

    const float lo = s_lo;
    const float hi = s_hi;
    const float span = hi - lo;
    const float inv = (span > 0.0f) ? (1023.0f / span) : 0.0f;
    each([&](float val, int32_t) __attribute__((always_inline)) {
      if (muse_sl_is_finite_f32(val) && val >= lo && val <= hi) {
        atomicAdd(&s_hist[max(0, min(1023, static_cast<int32_t>((val - lo) * inv)))], 1u);
      }
    });
    __syncthreads();
    if (tid == 0) {
      const uint32_t rem = s_rem;
      uint32_t cum = 0u;
      int32_t pick = -1;
      uint32_t pcnt = 0u;
      for (int32_t b = 1023; b >= 0; --b) {
        const uint32_t cnt = s_hist[b];
        if (cum + cnt >= rem) { pick = b; pcnt = cnt; break; }
        cum += cnt;
      }
      const bool found = pick >= 0;
      pick = max(pick, 0);
      const float step = span / 1023.0f;
      const float eps = 1e-6f * fmaxf(1.0f, fmaxf(fabsf(lo), fabsf(hi)));
      const float nlo = fmaxf(lo, lo + static_cast<float>(pick) * step - eps);
      const float nhi = fminf(hi, lo + static_cast<float>(pick + 1) * step + eps);
#if defined(__CUDACC__)
      if (!whole && !(found && nlo >= s_mark)) {
        s_whole = 1;  // the edge lies below what was kept: this round again, over the whole row
      } else
#endif
      {
        s_rem = rem - cum;
        s_lo = nlo;
        s_hi = nhi;
        if (pcnt <= 64u || (nhi - nlo) <= eps * 2.0f) s_done = 1;
      }
      (void)found;
    }
    __syncthreads();
#if defined(__CUDACC__)
    if (!whole && s_whole != 0) {
      whole = true;
      --pass;
    }
    __syncthreads();
#endif
  }

  const float thr_lo = s_lo;
  const float thr_hi = s_hi;
  const uint32_t target_k = static_cast<uint32_t>(min(K, id_stride));

  auto put = [&](uint32_t pos, int32_t i) __attribute__((always_inline)) {
    if (pos >= target_k) return;
    const int32_t tok = (in_ids != nullptr) ? in_ids[i] : i;
    out_row[pos] = tok;
    for (int32_t j = 0; j < nf; ++j) {
      if (s_force[j] == tok) s_seen_force[j] = 1u;
    }
  };
  // Every word has its own place: a thread counts what it will add and starts where those before it end. When threads
  // appended as they came, the last places went to whoever was first, and one row of scores gave two lists.
  const auto above = [&](float val) __attribute__((always_inline)) { return muse_sl_is_finite_f32(val) && val > thr_hi; };
  const auto wanted = [&](float val) __attribute__((always_inline)) { return !muse_sl_is_finite_f32(val) || val >= thr_lo; };
  uint32_t n_above = 0u, n_edge = 0u;
  const auto each_wanted = [&](auto&& fn) __attribute__((always_inline)) {  // fn(is it above, index)
#if defined(__CUDACC__)
    if (!whole) {
      for (int32_t q = 0; q < n_kept; ++q) {
        const float v = s_kept[tid][q];
        if (wanted(v)) fn(above(v), s_kept_at[tid][q]);
      }
      return;
    }
#endif
    muse_sl_each_hit(row, N_in, tid, wanted, [&](int32_t i) __attribute__((always_inline)) { fn(above(row[i]), i); });
  };
  each_wanted([&](bool up, int32_t) __attribute__((always_inline)) { if (up) ++n_above; else ++n_edge; });
  s_above_at[tid] = n_above;
  s_edge_at[tid] = n_edge;
  __syncthreads();
  if (tid == 0) {
    uint32_t gt = 0u, eq = 0u;
    for (int32_t t = 0; t < 256; ++t) {
      const uint32_t a = s_above_at[t], e = s_edge_at[t];
      s_above_at[t] = gt;
      s_edge_at[t] = eq;
      gt += a;
      eq += e;
    }
    s_gt = gt;
    s_eq = eq;
  }
  __syncthreads();
  const uint32_t n_gt = min(s_gt, target_k);
  uint32_t at_above = s_above_at[tid], at_edge = n_gt + s_edge_at[tid];
  each_wanted([&](bool up, int32_t i) __attribute__((always_inline)) { put(up ? at_above++ : at_edge++, i); });
  __syncthreads();
  if (tid == 0) {
    int32_t wr = static_cast<int32_t>(min(n_gt + s_eq, target_k));
    for (int32_t j = 0; j < nf && wr < id_stride; ++j) {
      const int32_t fid = s_force[j];
      if (fid >= 0 && fid < vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
    }
    if (out_counts != nullptr) out_counts[m] = wr;
    if (out_margins != nullptr) out_margins[m] = s_gmax - thr_lo;
  }
}
#endif
