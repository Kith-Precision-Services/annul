// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Minimal clean-room HIP device ABI for offline, ROCm-free HSACO builds.
// This include tree is used only when ANNUL_ROCM_FREE_HIP_SHIM is defined;
// normal ROCm builds continue to use the SDK's own headers.
#pragma once
#include <__clang_hip_runtime_wrapper.h>
#include <cstddef>
#include <cstdint>

#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif

struct dim3 {
  unsigned int x, y, z;
};
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) int2 { int32_t x, y; };
struct alignas(16) int4 { int32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) ushort2 { uint16_t x, y; };
struct alignas(16) ushort4 { uint16_t x, y, z, w; };
struct alignas(4) __half2 { _Float16 x, y; };
using __half = _Float16;

__device__ __forceinline__ uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
__device__ __forceinline__ uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
__device__ __forceinline__ int2 make_int2(int32_t x, int32_t y) { return {x, y}; }
__device__ __forceinline__ int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return {x, y, z, w}; }
__device__ __forceinline__ float2 make_float2(float x, float y) { return {x, y}; }
__device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
__device__ __forceinline__ ushort2 make_ushort2(uint16_t x, uint16_t y) { return {x, y}; }
__device__ __forceinline__ ushort4 make_ushort4(uint16_t x, uint16_t y, uint16_t z, uint16_t w) { return {x, y, z, w}; }

__device__ __forceinline__ uint32_t annul_hip_wg_size(int axis) {
  const auto* dp = reinterpret_cast<const __constant__ uint16_t*>(__builtin_amdgcn_dispatch_ptr());
  return static_cast<uint32_t>(dp[2 + axis]);
}
__device__ __forceinline__ uint32_t annul_hip_grid_blocks(int axis) {
  const auto* dp16 = reinterpret_cast<const __constant__ uint16_t*>(__builtin_amdgcn_dispatch_ptr());
  const auto* dp32 = reinterpret_cast<const __constant__ uint32_t*>(__builtin_amdgcn_dispatch_ptr());
  const uint32_t wg = static_cast<uint32_t>(dp16[2 + axis]);
  const uint32_t gs = dp32[3 + axis];
  return wg ? (gs / wg) : 0u;
}
#define threadIdx (dim3{__builtin_amdgcn_workitem_id_x(), __builtin_amdgcn_workitem_id_y(), __builtin_amdgcn_workitem_id_z()})
#define blockIdx (dim3{__builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y(), __builtin_amdgcn_workgroup_id_z()})
#define blockDim (dim3{annul_hip_wg_size(0), annul_hip_wg_size(1), annul_hip_wg_size(2)})
#define gridDim (dim3{annul_hip_grid_blocks(0), annul_hip_grid_blocks(1), annul_hip_grid_blocks(2)})
#define warpSize 32u

__device__ __forceinline__ void __syncthreads() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
__device__ __forceinline__ void __syncwarp() { asm volatile("" ::: "memory"); }
__device__ __forceinline__ unsigned int __activemask() {
  return static_cast<unsigned int>(__builtin_amdgcn_uicmp(1, 0, 33));
}

__device__ __forceinline__ uint32_t annul_hip_shfl_bits(uint32_t value, uint32_t source) {
  return __builtin_amdgcn_ds_bpermute(source << 2, value);
}

template <typename T>
__device__ __forceinline__ T annul_hip_shfl(T value, uint32_t source) {
  static_assert(sizeof(T) == 4, "offline HIP shuffle shim supports 32-bit scalars");
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  return __builtin_bit_cast(T, annul_hip_shfl_bits(bits, source));
}

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned int, T value, int source, int width = 32) {
  const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
  const uint32_t mask = static_cast<uint32_t>(width - 1);
  const uint32_t base = lane & ~mask;
  const uint32_t src = base | (static_cast<uint32_t>(source) & mask);
  return annul_hip_shfl(value, src);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int, T value, int mask, int width = 32) {
  const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
  const uint32_t wmask = static_cast<uint32_t>(width - 1);
  const uint32_t base = lane & ~wmask;
  const uint32_t src = base | ((lane ^ static_cast<uint32_t>(mask)) & wmask);
  return annul_hip_shfl(value, src);
}

template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int, T value, unsigned int delta, int width = 32) {
  const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
  const uint32_t wmask = static_cast<uint32_t>(width - 1);
  const uint32_t in_segment = lane & wmask;
  const uint32_t src = in_segment >= delta ? lane - delta : lane;
  return annul_hip_shfl(value, src);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int, T value, unsigned int delta, int width = 32) {
  const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
  const uint32_t wmask = static_cast<uint32_t>(width - 1);
  const uint32_t in_segment = lane & wmask;
  const uint32_t src = in_segment + delta < static_cast<uint32_t>(width) ? lane + delta : lane;
  return annul_hip_shfl(value, src);
}

template <typename T>
__device__ __forceinline__ T __shfl(T value, int source, int width = 32) {
  return __shfl_sync(__activemask(), value, source, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor(T value, int mask, int width = 32) {
  return __shfl_xor_sync(__activemask(), value, mask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up(T value, unsigned int delta, int width = 32) {
  return __shfl_up_sync(__activemask(), value, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down(T value, unsigned int delta, int width = 32) {
  return __shfl_down_sync(__activemask(), value, delta, width);
}

__device__ __forceinline__ uint32_t __float_as_uint(float x) { return __builtin_bit_cast(uint32_t, x); }
__device__ __forceinline__ float __uint_as_float(uint32_t x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ int32_t __float_as_int(float x) { return __builtin_bit_cast(int32_t, x); }
__device__ __forceinline__ float __int_as_float(int32_t x) { return __builtin_bit_cast(float, x); }

template <typename T>
__device__ __forceinline__ T __ldg(const T* p) { return *p; }
__device__ __forceinline__ int32_t __float2int_rn(float x) {
  return static_cast<int32_t>(__builtin_rintf(x));
}

__device__ __forceinline__ float2 __half22float2(__half2 x) {
  return make_float2(static_cast<float>(x.x), static_cast<float>(x.y));
}
__device__ __forceinline__ __half __float2half(float x) { return static_cast<_Float16>(x); }
__device__ __forceinline__ float __half2float(__half x) { return static_cast<float>(x); }

template <typename T>
__device__ __forceinline__ T atomicAdd(T* p, T value) {
  return __atomic_fetch_add(p, value, __ATOMIC_SEQ_CST);
}

__device__ __forceinline__ bool __any(bool value) {
  return __builtin_amdgcn_uicmp(value ? 1 : 0, 0, 33) != 0;
}

#if defined(ANNUL_ROCM_FREE_HIP_SHIM)
namespace annul_rocm_free_math {
__device__ __forceinline__ double scale_pow2(double x, int n) {
  while (n < -1022) { x *= 0x1p-1022; n += 1022; }
  while (n > 1023) { x *= 0x1p1023; n -= 1023; }
  if (n == 0) return x;
  const uint64_t bits = static_cast<uint64_t>(n + 1023) << 52;
  return x * __builtin_bit_cast(double, bits);
}

__device__ __forceinline__ double exp_double(double x) {
  if (x != x) return x;
  if (x > 709.0) return __builtin_bit_cast(double, 0x7ff0000000000000ull);
  if (x < -745.0) return 0.0;
  const double y = x * 1.4426950408889634073599;
  const int n = static_cast<int>(y + (y >= 0.0 ? 0.5 : -0.5));
  const double r = x - static_cast<double>(n) * 0.6931471805599453094172321214568;
  double term = 1.0;
  double sum = 1.0;
  #pragma unroll
  for (int i = 1; i <= 18; ++i) {
    term *= r / static_cast<double>(i);
    sum += term;
  }
  return scale_pow2(sum, n);
}

__device__ __forceinline__ double log_double(double x) {
  if (x != x) return x;
  if (x == 0.0) return __builtin_bit_cast(double, 0xfff0000000000000ull);
  int e = 0;
  uint64_t bits = __builtin_bit_cast(uint64_t, x);
  int encoded = static_cast<int>((bits >> 52) & 0x7ffull);
  if (encoded == 0) {
    x *= 0x1p54;
    e = -54;
    bits = __builtin_bit_cast(uint64_t, x);
    encoded = static_cast<int>((bits >> 52) & 0x7ffull);
  }
  e += encoded - 1023;
  const uint64_t mantissa = (bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
  double m = __builtin_bit_cast(double, mantissa);
  if (m > 1.4142135623730950488) { m *= 0.5; ++e; }
  const double z = (m - 1.0) / (m + 1.0);
  const double z2 = z * z;
  double term = z;
  double sum = z;
  #pragma unroll
  for (int i = 3; i <= 25; i += 2) {
    term *= z2;
    sum += term / static_cast<double>(i);
  }
  return 2.0 * sum + static_cast<double>(e) * 0.6931471805599453094172321214568;
}

// AMDGPU v_sin_f32/v_cos_f32 take turns (2*pi-scaled input), not radians.
__device__ __forceinline__ void sin_cos_float(float x, float& s, float& c) {
  const double xd = static_cast<double>(x);
  const double turns = xd * 0.15915494309189533577;
  const int64_t n = static_cast<int64_t>(turns + (turns >= 0.0 ? 0.5 : -0.5));
  double r = turns - static_cast<double>(n);
  const double quadrant = r * 4.0;
  const int q = static_cast<int>(quadrant + (quadrant >= 0.0 ? 0.5 : -0.5));
  r -= static_cast<double>(q) * 0.25;
  const float sr = __builtin_amdgcn_sinf(static_cast<float>(r));
  const float cr = __builtin_amdgcn_cosf(static_cast<float>(r));
  switch (q & 3) {
    case 0: s = sr; c = cr; break;
    case 1: s = cr; c = -sr; break;
    case 2: s = -sr; c = -cr; break;
    default: s = -cr; c = sr; break;
  }
}
}  // namespace annul_rocm_free_math

extern "C" {
__device__ float __ocml_rsqrt_f32(float x) { return __builtin_amdgcn_rsqf(x); }
__device__ float __ocml_sin_f32(float x) { float s, c; annul_rocm_free_math::sin_cos_float(x, s, c); return s; }
__device__ float __ocml_cos_f32(float x) { float s, c; annul_rocm_free_math::sin_cos_float(x, s, c); return c; }
__device__ float __ocml_native_sin_f32(float x) { float s, c; annul_rocm_free_math::sin_cos_float(x, s, c); return s; }
__device__ float __ocml_native_cos_f32(float x) { float s, c; annul_rocm_free_math::sin_cos_float(x, s, c); return c; }
// AMDGPU v_log_f32 is log2, and v_exp_f32 is exp2.
__device__ float __ocml_log2_f32(float x) { return __builtin_amdgcn_logf(x); }
__device__ float __ocml_pow_f32(float x, float y) {
  return __builtin_amdgcn_exp2f(__builtin_amdgcn_logf(x) * y);
}
__device__ float __ocml_tanh_f32(float x) {
  if (x > 20.0f) return 1.0f;
  if (x < -20.0f) return -1.0f;
  const float z = __builtin_amdgcn_exp2f(-2.8853900817779268f * x);
  return (1.0f - z) / (1.0f + z);
}
__device__ double __ocml_log_f64(double x) { return annul_rocm_free_math::log_double(x); }
__device__ double __ocml_exp_f64(double x) { return annul_rocm_free_math::exp_double(x); }
__device__ float __ocml_log1p_f32(float x) {
  if (x == 0.0f) return x;
  return static_cast<float>(annul_rocm_free_math::log_double(1.0 + static_cast<double>(x)));
}
__device__ float __ocml_erf_f32(float x) {
  const float sign = (x < 0.0f) ? -1.0f : 1.0f;
  const float ax = (x < 0.0f) ? -x : x;
  if (ax > 4.0f) return sign;
  const double a = static_cast<double>(ax);
  const double t = 1.0 / (1.0 + 0.3275911 * a);
  const double poly =
      t * (0.254829592 +
           t * (-0.284496736 +
                t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const double y = 1.0 - poly * annul_rocm_free_math::exp_double(-(a * a));
  return sign * static_cast<float>(y);
}
}
#endif
