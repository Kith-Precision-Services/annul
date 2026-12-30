// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// residual += post_norm(delta), then the next layer's input: pre_norm(residual), rotated and rounded to 8 bits. One block a row.
// All weights are asked for together with the row, so that only one trip to memory is waited for. A thread holds columns c .. c + 3 and
// c + 64 .. c + 67 of two groups of 128 columns.
#pragma once

namespace kps::keel::muse_kernels {
__device__ __forceinline__ void norm_two(float* __restrict__ res, const float* __restrict__ delta, const float* __restrict__ post_w,
                                         const float* __restrict__ pre_w, const uint8_t* __restrict__ suh, float* __restrict__ out_f32,
                                         int8_t* __restrict__ out_qs, float* __restrict__ out_qd, int8_t* __restrict__ out_fq,
                                         float2* __restrict__ out_fds, float* __restrict__ tap, uint16_t* __restrict__ tap16,
                                         int32_t tap_stride, int32_t M, int32_t D, float post_eps, float pre_eps, int32_t centered,
                                         const float* __restrict__ more = nullptr, int32_t p_cols = 0, int32_t p_steps = 0) noexcept {
  constexpr int32_t W = 26;  // warps; 52 groups
  const int32_t m = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if (m >= M) return;
  __shared__ float s1[32], s2[32];
  const size_t off = static_cast<size_t>(m) * D, toff = static_cast<size_t>(m) * static_cast<size_t>(tap_stride);
  const int32_t g = wave * 2 + (lane >> 4), c0 = (g << 7) + ((lane & 15) << 2);
  float d[8], h[8], p[8], w[8];
  uint32_t sg[2];
  auto get = [&](const float* a, float (&v)[8]) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const float4 f = *reinterpret_cast<const float4*>(a + c0 + i * 64);
      v[i * 4] = f.x;
      v[i * 4 + 1] = f.y;
      v[i * 4 + 2] = f.z;
      v[i * 4 + 3] = f.w;
    }
  };
  // Partial sums of delta (see line_pieces): groups of p_cols columns, p_steps chunks each.
  uint4 add[3][2];
  int32_t n[2] = {1, 1};
  if (more != nullptr) {
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) n[i] = line_pieces((c0 + i * 64) / p_cols, p_steps, D / p_cols * p_steps).n;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k)
#pragma unroll
      for (int32_t i = 0; i < 2; ++i)
        if (k + 1 < n[i]) add[k][i] = *reinterpret_cast<const uint4*>(more + k * kSplitCopy + off + c0 + i * 64);
  }
  get(delta + off, d);
  get(res + off, h);
  get(post_w, p);
  if (pre_w != nullptr) get(pre_w, w);
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) sg[i] = suh != nullptr ? static_cast<uint32_t>(suh[(c0 + i * 64) >> 3]) >> (c0 & 4) : 0u;
  auto rms = [&](const float (&v)[8], float* s, float eps) __attribute__((always_inline)) {
    float x = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) x = fmaf(v[i], v[i], x);
    x = muse_wave_sum(x);
    if (lane == 0) s[wave] = x;
    __syncthreads();
    return rsqrtf(muse_wave_sum(lane < W ? s[lane] : 0.0f) / static_cast<float>(D) + eps);
  };
  if (more != nullptr)
#pragma unroll
    for (int32_t k = 0; k < 3; ++k)
#pragma unroll
      for (int32_t i = 0; i < 2; ++i)
        if (k + 1 < n[i]) {
          const uint4 a = add[k][i];
          d[i * 4] += __uint_as_float(a.x);
          d[i * 4 + 1] += __uint_as_float(a.y);
          d[i * 4 + 2] += __uint_as_float(a.z);
          d[i * 4 + 3] += __uint_as_float(a.w);
        }
  const float i1 = rms(d, s1, post_eps);
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) h[i] = fmaf(d[i] * i1, 1.0f + p[i], h[i]);
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const float4 f = make_float4(h[i * 4], h[i * 4 + 1], h[i * 4 + 2], h[i * 4 + 3]);
    *reinterpret_cast<float4*>(res + off + c0 + i * 64) = f;
    if (tap != nullptr) *reinterpret_cast<float4*>(tap + toff + c0 + i * 64) = f;
    if (tap16 != nullptr)
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) tap16[toff + c0 + i * 64 + j] = dev_f32_to_f16(h[i * 4 + j]);
  }
  if (pre_w == nullptr) return;
  const float i2 = rms(h, s2, pre_eps), b = centered ? 1.0f : 0.0f;
  float y[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) y[i] = h[i] * i2 * (b + w[i]);
  if (out_f32 != nullptr)
#pragma unroll
    for (int32_t i = 0; i < 2; ++i)
      *reinterpret_cast<float4*>(out_f32 + off + c0 + i * 64) = make_float4(y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
  // Bits whose low byte is the rounded number
  auto bits = [](float v, float k) { return __float_as_uint(fmaf(v, k, 12582912.0f)); };
  auto four = [](const uint32_t* q) { return (q[0] & 0xffu) | (q[1] & 0xffu) << 8 | (q[2] & 0xffu) << 16 | q[3] << 24; };
  auto most = [](const float* v) { return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))); };
  if (out_qs != nullptr && out_qd != nullptr)  // plain, 32 columns share a scale
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      float a = most(y + i * 4);
#pragma unroll
      for (int32_t s = 4; s > 0; s >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, s));
      const float k = a > 0.0f ? 127.0f / a : 0.0f;
      uint32_t q[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) q[j] = bits(y[i * 4 + j], k);
      const int32_t c = c0 + i * 64;
      *reinterpret_cast<uint32_t*>(out_qs + off + c) = four(q);
      if ((lane & 7) == 0) out_qd[(off + c) >> 5] = a * (1.0f / 127.0f);
    }
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) y[i] = __uint_as_float(__float_as_uint(y[i]) ^ ((sg[i >> 2] >> (i & 3)) << 31));
  if (suh != nullptr) {
#pragma unroll
    for (int32_t s = 1; s < 8; s <<= 1)
#pragma unroll
      for (int32_t i = 0; i < 8; ++i)
        if (!(i & s)) {
          const float a = y[i], e = y[i | s];
          y[i] = a + e;
          y[i | s] = a - e;
        }
#pragma unroll
    for (int32_t s = 1; s < 16; s <<= 1)
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(~0u, y[i], s);
        y[i] = (lane & s) ? o - y[i] : y[i] + o;
      }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) y[i] *= 0.08838834764831845f;
  }
  float a = fmaxf(most(y), most(y + 4));
#pragma unroll
  for (int32_t s = 8; s > 0; s >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, s));
  const float k = a > 0.0f ? 127.0f / a : 0.0f;
  uint32_t q[8], sum = 0;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    q[i] = bits(y[i], k);
    sum += q[i];
  }
#pragma unroll
  for (int32_t s = 8; s > 0; s >>= 1) sum += __shfl_xor_sync(~0u, sum, s);
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) *reinterpret_cast<uint32_t*>(out_fq + off + c0 + i * 64) = four(q + i * 4);
  if ((lane & 15) == 0)
    out_fds[static_cast<size_t>(m) * (D >> 7) + g] =
        make_float2(a * (1.0f / 127.0f), a * (1.0f / 127.0f) * static_cast<float>(static_cast<int32_t>(sum - 0xA0000000u)));
}
}  // namespace kps::keel::muse_kernels
