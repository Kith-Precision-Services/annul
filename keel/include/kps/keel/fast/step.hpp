// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Moves the K/V rows of the accepted path to the front, for every caller and every layer in one launch (block = layer x caller).
// Path rows only grow (path[i] >= i), so rows can move in order without a buffer and rows already in place are skipped.
#pragma once

namespace kps::keel::muse_kernels {
struct alignas(8) CompactBases {
  int32_t pos[16];
};
__device__ __forceinline__ void compact_fast(const uint64_t* __restrict__ kptrs, const uint64_t* __restrict__ vptrs,
                                             const int32_t* __restrict__ caps, const int32_t* __restrict__ paths,
                                             const int32_t* __restrict__ keeps, int32_t path_stride, int32_t nl, int32_t n_tq4,
                                             int32_t n_tq8, int32_t rb_tq4, int32_t rb_tq8, int32_t rb_f16, CompactBases base) noexcept {
  const int32_t layer = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int32_t keep = min(path_stride, keeps[c]), cap = caps[layer], bp = base.pos[c];
  const int32_t* __restrict__ path = paths + static_cast<size_t>(c) * path_stride;
  const int32_t vb = layer < n_tq4 + n_tq8 ? rb_tq4 : rb_f16, kb = layer < n_tq4 ? rb_tq4 : (layer < n_tq4 + n_tq8 ? rb_tq8 : rb_f16);
  uint8_t* kc = reinterpret_cast<uint8_t*>(kptrs[static_cast<size_t>(c) * nl + layer]);
  uint8_t* vc = reinterpret_cast<uint8_t*>(vptrs[static_cast<size_t>(c) * nl + layer]);
  const bool ik = tid * 4 < kb, iv = tid * 4 < vb;
  for (int32_t i0 = 0; i0 < keep; i0 += 8) {
    uint32_t k[8], v[8];
    int32_t src[8];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      src[j] = i0 + j < keep ? path[i0 + j] : i0 + j;
      if (src[j] == i0 + j) continue;
      const int32_t p = bp + src[j], s = cap > 0 ? p % cap : p;
      if (ik) k[j] = reinterpret_cast<const uint32_t*>(kc + static_cast<size_t>(s) * kb)[tid];
      if (iv) v[j] = reinterpret_cast<const uint32_t*>(vc + static_cast<size_t>(s) * vb)[tid];
    }
    __syncthreads();
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      if (src[j] == i0 + j) continue;
      const int32_t p = bp + i0 + j, s = cap > 0 ? p % cap : p;
      if (ik) reinterpret_cast<uint32_t*>(kc + static_cast<size_t>(s) * kb)[tid] = k[j];
      if (iv) reinterpret_cast<uint32_t*>(vc + static_cast<size_t>(s) * vb)[tid] = v[j];
    }
    __syncthreads();
  }
}

// The K best of N scores in one walk (k_muse_lm_head_topk_radix walks them up to six times): a 1/16 sample gives a bar that about
// `aim` scores clear, the walk keeps those, and a histogram over the kept ones finds the K best. Block 1024.
constexpr int32_t kTopCap = 4096, kTopCross = 512;
__device__ __forceinline__ void topk_fast(const float* __restrict__ scores, const int32_t* __restrict__ force_ids,
                                          const int32_t* __restrict__ dev_n_force, int32_t n_force_scalar, int32_t* __restrict__ out_ids,
                                          int32_t* __restrict__ out_counts, float* __restrict__ out_margins, int32_t M, int32_t N,
                                          int32_t K, int32_t id_stride, int32_t vocab) noexcept {
  const int32_t m = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  __shared__ float s_val[kTopCap];
  __shared__ int32_t s_id[kTopCap];
  __shared__ uint32_t s_hist[1024], s_sum[32], s_cnt, s_gt, s_nx;
  __shared__ float s_red[32], s_xv[kTopCross];
  __shared__ int32_t s_xi[kTopCross], s_bin, s_before;
  __shared__ uint8_t s_xs[kTopCross], s_fnew[256];
  const float* row = scores + static_cast<size_t>(m) * N;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  int32_t* out = out_ids + static_cast<size_t>(m) * id_stride;
  const int32_t n4 = N >> 2, want = min(K, id_stride);
  constexpr float kBig = 3.402823466e+38f;
  auto reduce = [&](float v, bool mx) __attribute__((always_inline)) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float w = __shfl_xor_sync(~0u, v, o);
      v = mx ? fmaxf(v, w) : fminf(v, w);
    }
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    v = s_red[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float w = __shfl_xor_sync(~0u, v, o);
      v = mx ? fmaxf(v, w) : fminf(v, w);
    }
    __syncthreads();
    return v;
  };
  // Bin (from the top) where the count reaches `rank`, and the count above that bin.
  auto pick = [&](uint32_t rank) __attribute__((always_inline)) {
    const uint32_t h = s_hist[1023 - tid];
    uint32_t c = h;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t w = __shfl_up_sync(~0u, c, o);
      if (lane >= o) c += w;
    }
    if (lane == 31) s_sum[wave] = c;
    __syncthreads();
    uint32_t t = s_sum[lane];
    const uint32_t own = t;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t w = __shfl_up_sync(~0u, t, o);
      if (lane >= o) t += w;
    }
    const uint32_t base = __shfl_sync(~0u, t - own, wave);
    if (tid == 1023) {
      s_bin = 0;
      s_before = static_cast<int32_t>(base + c - h);
    }
    __syncthreads();
    if (base + c >= rank && base + c - h < rank) {
      s_bin = 1023 - tid;
      s_before = static_cast<int32_t>(base + c - h);
    }
    __syncthreads();
  };
  auto finite = [](float v) { return v >= -kBig && v <= kBig; };

  // 1. The bar, from every 16th group of four.
  float4 sm[4];
  float lo = kBig, hi = -kBig;
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const int32_t i = (tid + j * 1024) * 16;
    sm[j] = i < n4 ? row4[i] : make_float4(kBig * 10.0f, kBig * 10.0f, kBig * 10.0f, kBig * 10.0f);
  }
  auto each_sample = [&](auto&& f) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (finite(sm[j].x)) f(sm[j].x);
      if (finite(sm[j].y)) f(sm[j].y);
      if (finite(sm[j].z)) f(sm[j].z);
      if (finite(sm[j].w)) f(sm[j].w);
    }
  };
  each_sample([&](float v) {
    lo = fminf(lo, v);
    hi = fmaxf(hi, v);
  });
  lo = reduce(lo, false);
  hi = reduce(hi, true);
  s_hist[tid] = 0u;
  __syncthreads();
  const float w0 = hi > lo ? 1023.0f / (hi - lo) : 0.0f;
  each_sample([&](float v) { atomicAdd(&s_hist[max(0, min(1023, static_cast<int32_t>((v - lo) * w0)))], 1u); });
  __syncthreads();
  pick(static_cast<uint32_t>(max(2 * K, 1024) / 16));
  float bar = w0 > 0.0f ? lo + static_cast<float>(s_bin) / w0 : lo, below = -kBig, above = kBig;

  // 2. Keep what clears the bar. A bar that keeps too few or too many moves half way to the last one on its other side.
  int32_t n = 0;
  for (int32_t t = 0; t < 40; ++t) {
    if (tid == 0) s_cnt = 0u;
    __syncthreads();
    auto keep = [&](float4 v, int32_t i) __attribute__((always_inline)) {
      const uint32_t a = v.x >= bar, b = v.y >= bar, c = v.z >= bar, d = v.w >= bar, k = a + b + c + d;
      if (k == 0u) return;
      uint32_t at = atomicAdd(&s_cnt, k);
      auto put = [&](uint32_t yes, float x, int32_t id) __attribute__((always_inline)) {
        if (yes) {
          if (at < kTopCap) {
            s_val[at] = x;
            s_id[at] = id;
          }
          ++at;
        }
      };
      put(a, v.x, i);
      put(b, v.y, i + 1);
      put(c, v.z, i + 2);
      put(d, v.w, i + 3);
    };
    int32_t i = tid;
    for (; i + 7 * 1024 < n4; i += 8 * 1024) {
      float4 v[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) v[j] = row4[i + j * 1024];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) keep(v[j], (i + j * 1024) << 2);
    }
    for (; i < n4; i += 1024) keep(row4[i], i << 2);
    if (tid < (N & 3)) {
      const int32_t l = (n4 << 2) + tid;
      keep(make_float4(row[l], -INFINITY, -INFINITY, -INFINITY), l);
    }
    __syncthreads();
    n = static_cast<int32_t>(s_cnt);
    __syncthreads();
    if (n >= want && n <= kTopCap) break;
    if (n < want) above = bar;
    else below = bar;
    const float next = below == -kBig ? bar - fmaxf(1.0f, hi - bar) * static_cast<float>(1 << min(t, 20))
                                      : (above == kBig ? bar + fmaxf(1e-3f, hi - bar) * 0.5f : 0.5f * (below + above));
    if (!(next < bar || next > bar)) break;
    bar = next;
  }
  n = min(n, kTopCap);

  // 3. The K best of the kept ones: every bin above the one where the count crosses K, then that bin by rank.
  float top = -kBig;
  for (int32_t i = tid; i < n; i += 1024) top = fmaxf(top, s_val[i]);
  top = reduce(top, true);
  s_hist[tid] = 0u;
  if (tid == 0) {
    s_gt = 0u;
    s_nx = 0u;
  }
  __syncthreads();
  const float w1 = top > bar ? 1023.0f / (top - bar) : 0.0f;
  auto bin = [&](float v) __attribute__((always_inline)) { return max(0, min(1023, static_cast<int32_t>((v - bar) * w1))); };
  for (int32_t i = tid; i < n; i += 1024) atomicAdd(&s_hist[bin(s_val[i])], 1u);
  __syncthreads();
  pick(static_cast<uint32_t>(min(want, n)));
  const int32_t cut = s_bin, before = s_before, need = min(want, n) - before;
  for (int32_t i = tid; i < n; i += 1024) {
    const int32_t b = bin(s_val[i]);
    if (b > cut) out[atomicAdd(&s_gt, 1u)] = s_id[i];
    else if (b == cut) {
      const uint32_t x = atomicAdd(&s_nx, 1u);
      if (x < kTopCross) {
        s_xv[x] = s_val[i];
        s_xi[x] = s_id[i];
      }
    }
  }
  __syncthreads();
  const int32_t nx = min(static_cast<int32_t>(s_nx), kTopCross);
  float kth = kBig;
  if (tid < nx) {
    int32_t r = 0;
    for (int32_t j = 0; j < nx; ++j) r += (s_xv[j] > s_xv[tid] || (s_xv[j] == s_xv[tid] && s_xi[j] < s_xi[tid])) ? 1 : 0;
    s_xs[tid] = r < need;
    if (r < need) {
      out[before + r] = s_xi[tid];
      kth = s_xv[tid];
    }
  }
  kth = reduce(kth, false);
  const int32_t got = before + min(need, nx);

  // 4. Forced ids that are not among them.
  const int32_t nf = force_ids != nullptr ? max(0, min(256, dev_n_force != nullptr ? *dev_n_force : n_force_scalar)) : 0;
  if (tid < 256) s_fnew[tid] = 0;
  __syncthreads();
  if (tid < nf) {
    const int32_t f = force_ids[tid];
    if (f >= 0 && f < vocab && f < N) {
      const float v = row[f];
      bool in = v >= bar && bin(v) > cut;
      if (v >= bar && bin(v) == cut)
        for (int32_t j = 0; j < nx; ++j)
          if (s_xi[j] == f && s_xs[j]) in = true;
      s_fnew[tid] = in ? 0 : 1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int32_t wr = got;
    for (int32_t j = 0; j < nf && wr < id_stride; ++j)
      if (s_fnew[j]) out[wr++] = force_ids[j];
    if (out_counts != nullptr) out_counts[m] = wr;
    if (out_margins != nullptr) out_margins[m] = top - kth;
  }
}
}  // namespace kps::keel::muse_kernels
