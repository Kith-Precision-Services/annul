// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The small steps between the matrix products of a drafter layer in one launch, one block a row:
//   y = causal two-tap convolution of x (k_muse_dflash_conv_batch; without x: y = 0), h = res + y (written back) or y,
//   h = h / rms(h) * w (k_muse_rmsnorm, if w is given), then the rotated 8-bit inputs of up to three matrices (k_muse_fitq2_prep_x).
// 26 warps of two 128-column groups each: D = 6656.
#pragma once

namespace kps::keel::muse_kernels {
struct DfInput {
  const uint8_t* suh;
  int8_t* q;
  float2* ds;
};
struct DfStepArgs {
  const float *x, *base, *dyn;
  float* res;
  const float* w;
  float* out;
  DfInput in[3];
  int32_t M, B, D, group, side;
  float eps;
};
__device__ __forceinline__ void df_step(const DfStepArgs& a) noexcept {
  constexpr int32_t W = 26, G = 2;
  const int32_t m = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, D = a.D;
  if (m >= a.M) return;
  const size_t off = static_cast<size_t>(m) * D;
  float4 h[G];
#pragma unroll
  for (int32_t i = 0; i < G; ++i) {
    const int32_t c = ((wave + i * W) << 7) + (lane << 2);
    h[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.x != nullptr) {
      const int32_t ng = D / a.group, g = c / a.group;
      const float* t = a.dyn + static_cast<size_t>(m) * (4 * ng) + a.side * 2 * ng + g;
      const float d0 = t[0], d1 = t[ng];
      const float4 k0 = *reinterpret_cast<const float4*>(a.base + static_cast<size_t>(a.side) * 2 * D + c),
                   k1 = *reinterpret_cast<const float4*>(a.base + (static_cast<size_t>(a.side) * 2 + 1) * D + c);
      const float4 u = *reinterpret_cast<const float4*>(a.x + off + c);
      float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (m % a.B != 0) p = *reinterpret_cast<const float4*>(a.x + off - D + c);
      h[i] = make_float4(fmaf(k0.x + d0, u.x, (k1.x + d1) * p.x), fmaf(k0.y + d0, u.y, (k1.y + d1) * p.y),
                         fmaf(k0.z + d0, u.z, (k1.z + d1) * p.z), fmaf(k0.w + d0, u.w, (k1.w + d1) * p.w));
    }
    if (a.res != nullptr) {
      float4* r = reinterpret_cast<float4*>(a.res + off + c);
      const float4 v = *r;
      h[i] = make_float4(v.x + h[i].x, v.y + h[i].y, v.z + h[i].z, v.w + h[i].w);
      if (a.x != nullptr) *r = h[i];
    }
  }
  if (a.w != nullptr) {
    __shared__ float s[32];
    float ss = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < G; ++i) ss += h[i].x * h[i].x + h[i].y * h[i].y + h[i].z * h[i].z + h[i].w * h[i].w;
    ss = muse_wave_sum(ss);
    if (lane == 0) s[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf(muse_wave_sum(lane < W ? s[lane] : 0.0f) / static_cast<float>(D) + a.eps);
#pragma unroll
    for (int32_t i = 0; i < G; ++i) {
      const float4 w = *reinterpret_cast<const float4*>(a.w + ((wave + i * W) << 7) + (lane << 2));
      h[i] = make_float4(h[i].x * inv * w.x, h[i].y * inv * w.y, h[i].z * inv * w.z, h[i].w * inv * w.w);
    }
  }
#pragma unroll
  for (int32_t i = 0; i < G; ++i) {
    const int32_t g = wave + i * W, c = (g << 7) + (lane << 2);
    if (a.out != nullptr) *reinterpret_cast<float4*>(a.out + off + c) = h[i];
#pragma unroll 1
    for (int32_t j = 0; j < 3; ++j) {
      if (a.in[j].q == nullptr) break;
      float4 y = h[i];
      const uint8_t* suh = a.in[j].suh;
      if (suh != nullptr) {
        y.x *= muse_exl3_sign_at(suh, c);
        y.y *= muse_exl3_sign_at(suh, c + 1);
        y.z *= muse_exl3_sign_at(suh, c + 2);
        y.w *= muse_exl3_sign_at(suh, c + 3);
        muse_exl3_fwht128_wave32(y, lane);
      }
      muse_fitq2_quant_store_wave32(y, a.in[j].q, a.in[j].ds, m, g, D, D >> 7, lane);
    }
  }
}
}  // namespace kps::keel::muse_kernels
