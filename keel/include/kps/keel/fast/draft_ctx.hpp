// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The drafter's context K/V of newly accepted tokens in few launches: gather + input rotation, norm + ten input rotations, store.
#pragma once

namespace kps::keel::muse_kernels {
constexpr int32_t kCtxStreams = 8;
struct CtxRows {
  int32_t at[kCtxStreams];
};  // first row of every caller; callers that are not there start behind the last row
__device__ __forceinline__ int32_t ctx_stream(const CtxRows& r, int32_t m) noexcept {
  int32_t b = 0;
  for (int32_t i = 1; i < kCtxStreams; ++i)
    if (r.at[i] <= m) b = i;
  return b;
}
// k_muse_dflash2_compact_taps + k_muse_fitq2_prep_x. Grid (K / 128 / 8, rows), block 256.
__device__ __forceinline__ void df_ctx_taps(const float* __restrict__ taps, const int32_t* __restrict__ paths, int32_t path_step,
                                            int32_t rows_per_stream, const CtxRows& at, const uint8_t* __restrict__ suh,
                                            int8_t* __restrict__ q, float2* __restrict__ ds, int32_t M, int32_t K) noexcept {
  const int32_t m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, g = blockIdx.x * 8 + (tid >> 5);
  if (m >= M || (g << 7) >= K) return;
  const int32_t b = ctx_stream(at, m), row = b * rows_per_stream + paths[static_cast<size_t>(b) * path_step + m - at.at[b]],
                c = (g << 7) + (lane << 2);
  float4 v = *reinterpret_cast<const float4*>(taps + static_cast<size_t>(row) * K + c);
  if (suh != nullptr) {
    v.x *= muse_exl3_sign_at(suh, c);
    v.y *= muse_exl3_sign_at(suh, c + 1);
    v.z *= muse_exl3_sign_at(suh, c + 2);
    v.w *= muse_exl3_sign_at(suh, c + 3);
    muse_exl3_fwht128_wave32(v, lane);
  }
  muse_fitq2_quant_store_wave32(v, q, ds, m, g, K, K >> 7, lane);
}
// k_muse_rmsnorm + one k_muse_fitq2_prep_x for each of n matrices; matrix j's inputs lie at q + j * q_step. Grid (rows, n / 2), block 832,
// D = 6656.
struct CtxSigns {
  const uint8_t* suh[kMany];
};
__device__ __forceinline__ void df_ctx_norm(const float* __restrict__ x, const float* __restrict__ w, const CtxSigns& s,
                                            int8_t* __restrict__ q, float2* __restrict__ ds, size_t q_step, size_t ds_step, int32_t M,
                                            int32_t D, int32_t n, float eps) noexcept {
  constexpr int32_t W = 26, G = 2;
  const int32_t m = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  __shared__ float s_sum[32];
  float4 h[G];
  float ss = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < G; ++i)
    h[i] = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D + ((wave + i * W) << 7) + (lane << 2));
#pragma unroll
  for (int32_t i = 0; i < G; ++i) ss += h[i].x * h[i].x + h[i].y * h[i].y + h[i].z * h[i].z + h[i].w * h[i].w;
  ss = muse_wave_sum(ss);
  if (lane == 0) s_sum[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf(muse_wave_sum(lane < W ? s_sum[lane] : 0.0f) / static_cast<float>(D) + eps);
#pragma unroll
  for (int32_t i = 0; i < G; ++i) {
    const int32_t g = wave + i * W, c = (g << 7) + (lane << 2);
    const float4 p = *reinterpret_cast<const float4*>(w + c);
    const float4 v = make_float4(h[i].x * inv * p.x, h[i].y * inv * p.y, h[i].z * inv * p.z, h[i].w * inv * p.w);
#pragma unroll 1
    for (int32_t j = blockIdx.y * 2; j < min(n, static_cast<int32_t>(blockIdx.y) * 2 + 2); ++j) {
      float4 y = v;
      if (s.suh[j] != nullptr) {
        y.x *= muse_exl3_sign_at(s.suh[j], c);
        y.y *= muse_exl3_sign_at(s.suh[j], c + 1);
        y.z *= muse_exl3_sign_at(s.suh[j], c + 2);
        y.w *= muse_exl3_sign_at(s.suh[j], c + 3);
        muse_exl3_fwht128_wave32(y, lane);
      }
      muse_fitq2_quant_store_wave32(y, q + j * q_step, ds + j * ds_step, m, g, D, D >> 7, lane);
    }
  }
}
// k_muse_dflash_qk_norm_rope_tq4: norm + RoPE + FWHT of 128 values.
__device__ __forceinline__ float4 df_norm_rope(const float* __restrict__ vec, const float* __restrict__ norm_w, int32_t pos, float theta,
                                               float eps, int32_t lane) noexcept {
  const int32_t d4 = lane << 2;
  float4 v = *reinterpret_cast<const float4*>(vec + d4);
  const float inv = rsqrtf(muse_wave_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) * (1.0f / 128.0f) + eps);
  const float4 nw = *reinterpret_cast<const float4*>(norm_w + d4);
  v.x *= inv * nw.x;
  v.y *= inv * nw.y;
  v.z *= inv * nw.z;
  v.w *= inv * nw.w;
  if (theta > 0.0f) {
    const float4 p = make_float4(__shfl_xor(v.x, 16, 32), __shfl_xor(v.y, 16, 32), __shfl_xor(v.z, 16, 32), __shfl_xor(v.w, 16, 32));
    const bool hi = lane >= 16;
    float f[4];
    muse_rope128_freqs(pos, (lane & 15) << 2, theta, f);
    auto rot = [&](float a, float b, float x) __attribute__((always_inline)) {
      float s, c;
      __sincosf(x, &s, &c);
      return hi ? (a * c + b * s) : (a * c - b * s);
    };
    v = make_float4(rot(v.x, p.x, f[0]), rot(v.y, p.y, f[1]), rot(v.z, p.z, f[2]), rot(v.w, p.w, f[3]));
  }
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  return v;
}
// Mode 2 of that kernel for every layer and caller. k, v: [layer][k, v][row][heads * 128]. Grid (heads, rows, layers), block 32.
struct CtxDst {
  uint8_t *k[kCtxStreams], *v[kCtxStreams];
};
struct CtxNorms {
  const float* w[5];
};
struct CtxPos {
  int32_t pos[kCtxStreams];
};
__device__ __forceinline__ void df_ctx_store(const float* __restrict__ kv, const CtxNorms& nw, const CtxDst& dst, const CtxRows& at,
                                             const CtxPos& pos0, size_t layer_bytes, int32_t M, int32_t n_h, int32_t ring,
                                             int32_t row_bytes, float theta, float eps) noexcept {
  const int32_t h = blockIdx.x, m = blockIdx.y, l = blockIdx.z, lane = threadIdx.x;
  if (h >= n_h || m >= M) return;
  const int32_t b = ctx_stream(at, m), pos = pos0.pos[b] + m - at.at[b], wpos = ring > 0 ? pos % ring : pos;
  const float* k = kv + static_cast<size_t>(l) * 2 * M * (n_h * 128) + static_cast<size_t>(m) * (n_h * 128) + h * 128;
  const float4 a = df_norm_rope(k, nw.w[l], pos, theta, eps, lane);
  float4 c = *reinterpret_cast<const float4*>(k + static_cast<size_t>(M) * (n_h * 128) + (lane << 2));
  tq_kv::dev_fwht128_wave32_contig(c, lane, /*inverse=*/false);
  uint16_t kp = 0u, ks = 0u, vp = 0u, vs = 0u;
  muse_quant_tq4_wave32(a, true, kp, ks);
  muse_quant_tq4_wave32(c, false, vp, vs);
  uint8_t* kr = dst.k[b] + static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(wpos) * row_bytes;
  uint8_t* vr = dst.v[b] + static_cast<size_t>(l) * layer_bytes + static_cast<size_t>(wpos) * row_bytes;
  reinterpret_cast<uint16_t*>(kr + static_cast<size_t>(h) * 64u)[lane] = kp;
  reinterpret_cast<uint16_t*>(vr + static_cast<size_t>(h) * 64u)[lane] = vp;
  if (lane == 0) {
    const size_t o = static_cast<size_t>(n_h) * 64u + static_cast<size_t>(h) * 2u;
    *reinterpret_cast<uint16_t*>(kr + o) = ks;
    *reinterpret_cast<uint16_t*>(vr + o) = vs;
  }
}
// Modes 0 and 1 of that kernel for one draft layer: q in place, k and v as 16-bit floats. Grid (q heads + k heads, rows), block 32.
__device__ __forceinline__ void df_draft_norm(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                              const float* __restrict__ qw, const float* __restrict__ kw, uint16_t* __restrict__ kd,
                                              uint16_t* __restrict__ vd, const int32_t* __restrict__ pos_bases, int32_t pos0, int32_t B,
                                              int32_t M, int32_t nq, int32_t nk, float theta, float eps) noexcept {
  const int32_t m = blockIdx.y, lane = threadIdx.x, d4 = lane << 2;
  if (m >= M) return;
  const int32_t pos = pos_bases != nullptr ? pos_bases[m / B] + m % B : pos0 + m;
  if (static_cast<int32_t>(blockIdx.x) < nq) {
    float* p = q + static_cast<size_t>(m) * nq * 128 + blockIdx.x * 128;
    const float4 a = df_norm_rope(p, qw, pos, theta, eps, lane);
    *reinterpret_cast<float4*>(p + d4) = a;
    return;
  }
  const size_t o = static_cast<size_t>(m) * nk * 128 + (blockIdx.x - nq) * 128;
  const float4 a = df_norm_rope(k + o, kw, pos, theta, eps, lane);
  float4 c = *reinterpret_cast<const float4*>(v + o + d4);
  tq_kv::dev_fwht128_wave32_contig(c, lane, /*inverse=*/false);
  kd[o + d4] = dev_f32_to_f16(a.x);
  kd[o + d4 + 1] = dev_f32_to_f16(a.y);
  kd[o + d4 + 2] = dev_f32_to_f16(a.z);
  kd[o + d4 + 3] = dev_f32_to_f16(a.w);
  vd[o + d4] = dev_f32_to_f16(c.x);
  vd[o + d4 + 1] = dev_f32_to_f16(c.y);
  vd[o + d4 + 2] = dev_f32_to_f16(c.z);
  vd[o + d4 + 3] = dev_f32_to_f16(c.w);
}
}  // namespace kps::keel::muse_kernels
