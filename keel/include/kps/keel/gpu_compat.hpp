// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared Wave32 / Warp32 GPU portability layer for Annul Vellum kernels.
// Define once here and compose across all device headers so one clean-room
// kernel codebase compiles identically for:
//   - AMD RDNA3.5 (gfx1151, __HIPCC__)  -> zero-overhead native pass-through
//   - NVIDIA Ampere+ (sm_86+, __CUDACC__) -> native Warp32 & Tensor Core MMA

#pragma once

#include <cstdint>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__CUDA_ARCH__)
#define ANNUL_HAS_WMMA_W32 1
#else
#define ANNUL_HAS_WMMA_W32 0
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define ANNUL_GPU_DEVICE_COMPILE 1

namespace kps::keel::gpu_compat {
using fp16_t = _Float16;
using fp16_vec2_t = _Float16 __attribute__((ext_vector_type(2)));
using bf16_vec16_t = short __attribute__((ext_vector_type(16)));
using fp16_vec16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32_vec8_t = float __attribute__((ext_vector_type(8)));
}  // namespace kps::keel::gpu_compat

#elif defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define ANNUL_GPU_DEVICE_COMPILE 1

namespace kps::keel::gpu_compat {

using fp16_t = __half;
using fp16_vec2_t = __half2;

struct alignas(16) bf16_vec16_t {
  short v[16];
  __device__ __forceinline__ short& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const short& operator[](int i) const noexcept { return v[i]; }
};

struct alignas(16) fp16_vec16_t {
  __half v[16];
  __device__ __forceinline__ __half& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const __half& operator[](int i) const noexcept { return v[i]; }
};

struct alignas(16) f32_vec8_t {
  float v[8];
  __device__ __forceinline__ float& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const float& operator[](int i) const noexcept { return v[i]; }
};

}  // namespace kps::keel::gpu_compat

// Warp32 shuffle shims matching HIP's EXEC-mask semantics (safe for half-warp
// early exits such as width=16 softmax reductions where only 16 lanes are active).
template <typename T>
__device__ __forceinline__ T __shfl(T var, int src_lane, int width = 32) {
  return __shfl_sync(__activemask(), var, src_lane, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor(T var, int lane_mask, int width = 32) {
  return __shfl_xor_sync(__activemask(), var, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_up(T var, unsigned int delta, int width = 32) {
  return __shfl_up_sync(__activemask(), var, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_down(T var, unsigned int delta, int width = 32) {
  return __shfl_down_sync(__activemask(), var, delta, width);
}

// Scheduling hint (AMD-only compiler barrier -> no-op on NVCC).
__device__ __forceinline__ void __builtin_amdgcn_sched_barrier(int) {}

// Fast base-2 exponential -> native SFU exp2f on CUDA.
__device__ __forceinline__ float __builtin_amdgcn_exp2f(float x) {
  return exp2f(x);
}

// AMD v_perm_b32(src0=hi, src1=lo, sel) -> NVIDIA PTX prmt.b32(lo, hi, sel4).
// Each byte of sel (b0..b3) picks a byte index in [0..7] from (hi << 32) | lo.
__device__ __forceinline__ uint32_t __builtin_amdgcn_perm(
    uint32_t hi, uint32_t lo, uint32_t sel) {
  const uint32_t s4 = ((sel & 0x0Fu)) |
                      (((sel >> 8u) & 0x0Fu) << 4u) |
                      (((sel >> 16u) & 0x0Fu) << 8u) |
                      (((sel >> 24u) & 0x0Fu) << 12u);
  return __byte_perm(lo, hi, s4);
}

// FP16x2 -> FP32 dot product accumulate (a.x*b.x + a.y*b.y + acc).
__device__ __forceinline__ float __builtin_amdgcn_fdot2(
    __half2 a, __half2 b, float acc, bool /*clamp*/) {
  const float2 fa = __half22float2(a);
  const float2 fb = __half22float2(b);
  return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}

// Drop-in Wave32 16x16x16 Tensor Core MMA matching RDNA3.5 fragment layout:
//   Input a: lane l holds A[l & 15, 0..15] (8 x uint32_t packed pairs)
//   Input b: lane l holds B[0..15, l & 15] (8 x uint32_t packed pairs)
//   Acc   c: lane l holds C[2*i + (l >> 4), l & 15] for i = 0..7
// Executes two native Ampere+ mma.sync.aligned.m16n8k16 instructions (cols 0..7, 8..15)
// and accumulates the result directly into c without an input-C shuffle.
template <bool kIsBf16>
__device__ __forceinline__ kps::keel::gpu_compat::f32_vec8_t annul_cuda_wmma_16x16x16_w32(
    const uint32_t a_u32[8],
    const uint32_t b_u32[8],
    kps::keel::gpu_compat::f32_vec8_t c) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int gid = lane >> 2;    // 0..7
  const int tid4 = lane & 3;    // 0..3

  // Gather Ampere m16n8k16 A fragments:
  //   a0=(gid, 2*tid4..+1), a1=(gid+8, 2*tid4..+1),
  //   a2=(gid, 2*tid4+8..+9), a3=(gid+8, 2*tid4+8..+9)
  uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t t0 = __shfl_sync(0xFFFFFFFFu, a_u32[p], gid);
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, a_u32[p], gid + 8);
    const uint32_t t2 = __shfl_sync(0xFFFFFFFFu, a_u32[p + 4], gid);
    const uint32_t t3 = __shfl_sync(0xFFFFFFFFu, a_u32[p + 4], gid + 8);
    if (tid4 == p) {
      a0 = t0;
      a1 = t1;
      a2 = t2;
      a3 = t3;
    }
  }

  // Gather Ampere m16n8k16 B fragments for cols 0..7 (lo) and cols 8..15 (hi).
  uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, b_u32[p], gid);
    const uint32_t u1 = __shfl_sync(0xFFFFFFFFu, b_u32[p + 4], gid);
    const uint32_t u2 = __shfl_sync(0xFFFFFFFFu, b_u32[p], gid + 8);
    const uint32_t u3 = __shfl_sync(0xFFFFFFFFu, b_u32[p + 4], gid + 8);
    if (tid4 == p) {
      b0_lo = u0;
      b1_lo = u1;
      b0_hi = u2;
      b1_hi = u3;
    }
  }

  float d_lo0 = 0.0f, d_lo1 = 0.0f, d_lo2 = 0.0f, d_lo3 = 0.0f;
  float d_hi0 = 0.0f, d_hi1 = 0.0f, d_hi2 = 0.0f, d_hi3 = 0.0f;
  if constexpr (kIsBf16) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d_lo0), "=f"(d_lo1), "=f"(d_lo2), "=f"(d_lo3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d_hi0), "=f"(d_hi1), "=f"(d_hi2), "=f"(d_hi3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d_lo0), "=f"(d_lo1), "=f"(d_lo2), "=f"(d_lo3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d_hi0), "=f"(d_hi1), "=f"(d_hi2), "=f"(d_hi3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
  }

  // Scatter-gather Ampere D into RDNA3.5 C layout:
  // lane holds C[2*i + (lane >> 4), col], col = lane & 15.
  const int col = lane & 15;
  const int hi_half = lane >> 4;
  const int t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g_src = (i << 1) | hi_half;
    const int src_lane = (g_src << 2) | t_src;
    const float v_l0 = __shfl_sync(0xFFFFFFFFu, d_lo0, src_lane);
    const float v_l1 = __shfl_sync(0xFFFFFFFFu, d_lo1, src_lane);
    const float v_h0 = __shfl_sync(0xFFFFFFFFu, d_hi0, src_lane);
    const float v_h1 = __shfl_sync(0xFFFFFFFFu, d_hi1, src_lane);
    c.v[i] += is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);

    const float w_l2 = __shfl_sync(0xFFFFFFFFu, d_lo2, src_lane);
    const float w_l3 = __shfl_sync(0xFFFFFFFFu, d_lo3, src_lane);
    const float w_h2 = __shfl_sync(0xFFFFFFFFu, d_hi2, src_lane);
    const float w_h3 = __shfl_sync(0xFFFFFFFFu, d_hi3, src_lane);
    c.v[i + 4] += is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return c;
}

__device__ __forceinline__ kps::keel::gpu_compat::f32_vec8_t
__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
    kps::keel::gpu_compat::bf16_vec16_t a,
    kps::keel::gpu_compat::bf16_vec16_t b,
    kps::keel::gpu_compat::f32_vec8_t c) {
  uint32_t au[8], bu[8];
  __builtin_memcpy(au, a.v, 32);
  __builtin_memcpy(bu, b.v, 32);
  return annul_cuda_wmma_16x16x16_w32<true>(au, bu, c);
}

__device__ __forceinline__ kps::keel::gpu_compat::f32_vec8_t
__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
    kps::keel::gpu_compat::fp16_vec16_t a,
    kps::keel::gpu_compat::fp16_vec16_t b,
    kps::keel::gpu_compat::f32_vec8_t c) {
  uint32_t au[8], bu[8];
  __builtin_memcpy(au, a.v, 32);
  __builtin_memcpy(bu, b.v, 32);
  return annul_cuda_wmma_16x16x16_w32<false>(au, bu, c);
}

namespace kps::keel::gpu_compat {

// Native zero-shuffle Ampere m16n8k16x2 (16x16x16) MMA primitives.
// Accumulates directly in Ampere's native 8-float register layout:
//   acc[0]=(gid, 2*t4),   acc[1]=(gid, 2*t4+1),
//   acc[2]=(gid+8, 2*t4), acc[3]=(gid+8, 2*t4+1),
//   acc[4]=(gid, 2*t4+8), acc[5]=(gid, 2*t4+9),
//   acc[6]=(gid+8,2*t4+8),acc[7]=(gid+8, 2*t4+9),
// where gid = lane >> 2 (0..7), t4 = lane & 3 (0..3).
struct AmpereFragA {
  uint32_t r0, r1, r2, r3;
};
struct AmpereFragB {
  uint32_t lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ int32_t ampere_d_row_off(int32_t lane, int32_t i) noexcept {
  return ((i & 2) << 2) + (lane >> 2);
}

__device__ __forceinline__ int32_t ampere_d_col_off(int32_t lane, int32_t i) noexcept {
  return ((i & 4) << 1) + ((lane & 3) << 1) + (i & 1);
}

template <bool kIsBf16 = true>
__device__ __forceinline__ void ampere_mma_16x16x16_acc(
    AmpereFragA a, AmpereFragB b, f32_vec8_t& c) noexcept {
  if constexpr (kIsBf16) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.lo0), "r"(b.lo1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.hi0), "r"(b.hi1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.lo0), "r"(b.lo1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c.v[4]), "+f"(c.v[5]), "+f"(c.v[6]), "+f"(c.v[7])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b.hi0), "r"(b.hi1));
  }
}

__device__ __forceinline__ AmpereFragA ld_ampere_a_swiz64(
    const uint16_t (*arr)[64], int32_t row_base, int32_t ks, int32_t lane) noexcept {
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const int32_t sw = gid << 3;
  const int32_t c0 = (ks ^ sw) + t4;
  const int32_t c1 = ((ks + 8) ^ sw) + t4;
  return {
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid][c0]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid + 8][c0]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid][c1]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid + 8][c1]),
  };
}

__device__ __forceinline__ AmpereFragB ld_ampere_b_swiz64(
    const uint16_t (*arr)[64], int32_t row_base, int32_t ks, int32_t lane) noexcept {
  const AmpereFragA t = ld_ampere_a_swiz64(arr, row_base, ks, lane);
  return {t.r0, t.r2, t.r1, t.r3};
}

__device__ __forceinline__ AmpereFragA ld_ampere_a_swiz32(
    const uint16_t (*arr)[32], int32_t row_base, int32_t ks, int32_t lane) noexcept {
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const int32_t sw = (gid & 6) << 2;
  const int32_t c0 = (ks ^ sw) + t4;
  const int32_t c1 = ((ks + 8) ^ sw) + t4;
  return {
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid][c0]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid + 8][c0]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid][c1]),
      *reinterpret_cast<const uint32_t*>(&arr[row_base + gid + 8][c1]),
  };
}

__device__ __forceinline__ AmpereFragB ld_ampere_b_swiz32(
    const uint16_t (*arr)[32], int32_t row_base, int32_t ks, int32_t lane) noexcept {
  const AmpereFragA t = ld_ampere_a_swiz32(arr, row_base, ks, lane);
  return {t.r0, t.r2, t.r1, t.r3};
}

// Strided (padded-LDS, zero-bank-conflict) Ampere m16n8k16x2 fragment loaders.
// Works for both uint16_t (BF16) and fp16_t (FP16) shared tiles [rows][kBk + 8].
template <typename T>
__device__ __forceinline__ AmpereFragA ld_ampere_a_strided(
    const T* base, int32_t stride, int32_t row_base, int32_t ks, int32_t lane) noexcept {
  static_assert(sizeof(T) == 2, "ld_ampere_a_strided expects 16-bit elements");
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const T* r0 = base + (row_base + gid) * stride + ks;
  const T* r1 = base + (row_base + gid + 8) * stride + ks;
  return {
      *reinterpret_cast<const uint32_t*>(r0 + t4),
      *reinterpret_cast<const uint32_t*>(r1 + t4),
      *reinterpret_cast<const uint32_t*>(r0 + t4 + 8),
      *reinterpret_cast<const uint32_t*>(r1 + t4 + 8),
  };
}

template <typename T>
__device__ __forceinline__ AmpereFragB ld_ampere_b_strided(
    const T* base, int32_t stride, int32_t row_base, int32_t ks, int32_t lane) noexcept {
  const AmpereFragA t = ld_ampere_a_strided(base, stride, row_base, ks, lane);
  return {t.r0, t.r2, t.r1, t.r3};
}

// One-shot conversion from Ampere native D layout to RDNA3.5 C layout (used after QK loop).
__device__ __forceinline__ f32_vec8_t ampere_c_to_rdna35(f32_vec8_t d, int32_t lane) noexcept {
  const int32_t col = lane & 15;
  const int32_t hi_half = lane >> 4;
  const int32_t t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);
  f32_vec8_t out{};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t g_src = (i << 1) | hi_half;
    const int32_t src_lane = (g_src << 2) | t_src;
    const float v_l0 = __shfl_sync(0xFFFFFFFFu, d.v[0], src_lane);
    const float v_l1 = __shfl_sync(0xFFFFFFFFu, d.v[1], src_lane);
    const float v_h0 = __shfl_sync(0xFFFFFFFFu, d.v[4], src_lane);
    const float v_h1 = __shfl_sync(0xFFFFFFFFu, d.v[5], src_lane);
    out.v[i] = is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);

    const float w_l2 = __shfl_sync(0xFFFFFFFFu, d.v[2], src_lane);
    const float w_l3 = __shfl_sync(0xFFFFFFFFu, d.v[3], src_lane);
    const float w_h2 = __shfl_sync(0xFFFFFFFFu, d.v[6], src_lane);
    const float w_h3 = __shfl_sync(0xFFFFFFFFu, d.v[7], src_lane);
    out.v[i + 4] = is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return out;
}

}  // namespace kps::keel::gpu_compat

#else
#define ANNUL_GPU_DEVICE_COMPILE 0
#endif

#if ANNUL_GPU_DEVICE_COMPILE
namespace kps::keel::gpu_compat {

// Aligned Q8_0 (34-byte block) load primitives for both RDNA3.5 and Ampere.
// Every GGUF Q8_0 tensor is >=32B aligned and each block is 34B (even), so every
// block pointer `blk` and even offset `blk + 2 + 2*k` is guaranteed 2-byte aligned,
// with `(uintptr_t(p) & 3u)` in {0, 2}. Replacing `__builtin_memcpy` avoids nvcc
// lowering unaligned byte copies to 34-64 scalar `LDG.E.U8` instructions.
__device__ __forceinline__ uint16_t dev_ld_q8_0_u16(const uint8_t* p) noexcept {
  return *reinterpret_cast<const uint16_t*>(p);
}

// Load 8 int8 bytes at `qp = blk + 2 + in_blk_8` (guaranteed 2B aligned, `qp - 2` in-bounds).
__device__ __forceinline__ void dev_ld_q8_0_8b(
    const uint8_t* qp, uint32_t& q_lo, uint32_t& q_hi) noexcept {
  if ((reinterpret_cast<uintptr_t>(qp) & 3u) == 0u) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qp);
    q_lo = p32[0];
    q_hi = p32[1];
  } else {
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(qp - 2);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(qp + 2);
    const uint32_t h2 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(qp + 6));
    q_lo = (w0 >> 16u) | (w1 << 16u);
    q_hi = (w1 >> 16u) | (h2 << 16u);
  }
}

// Load 16 int8 bytes at `qp = blk + 2 + wh` (guaranteed 2B aligned, `qp - 2` in-bounds).
__device__ __forceinline__ void dev_ld_q8_0_16b(
    const uint8_t* qp, uint32_t (&words)[4]) noexcept {
  if ((reinterpret_cast<uintptr_t>(qp) & 3u) == 0u) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qp);
    words[0] = p32[0];
    words[1] = p32[1];
    words[2] = p32[2];
    words[3] = p32[3];
  } else {
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(qp - 2);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(qp + 2);
    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(qp + 6);
    const uint32_t w3 = *reinterpret_cast<const uint32_t*>(qp + 10);
    const uint32_t h4 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(qp + 14));
    words[0] = (w0 >> 16u) | (w1 << 16u);
    words[1] = (w1 >> 16u) | (w2 << 16u);
    words[2] = (w2 >> 16u) | (w3 << 16u);
    words[3] = (w3 >> 16u) | (h4 << 16u);
  }
}

// Load a full 34-byte Q8_0 block (FP16 scale bits + 32 int8 quants) in 9 aligned loads.
__device__ __forceinline__ void dev_ld_q8_0_blk34(
    const uint8_t* blk, uint16_t& d_bits, uint32_t (&q)[8]) noexcept {
  if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 0u) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
    const uint32_t w0 = p32[0];
    const uint32_t w1 = p32[1];
    const uint32_t w2 = p32[2];
    const uint32_t w3 = p32[3];
    const uint32_t w4 = p32[4];
    const uint32_t w5 = p32[5];
    const uint32_t w6 = p32[6];
    const uint32_t w7 = p32[7];
    const uint32_t h8 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32));
    d_bits = static_cast<uint16_t>(w0 & 0xffffu);
    q[0] = (w0 >> 16u) | (w1 << 16u);
    q[1] = (w1 >> 16u) | (w2 << 16u);
    q[2] = (w2 >> 16u) | (w3 << 16u);
    q[3] = (w3 >> 16u) | (w4 << 16u);
    q[4] = (w4 >> 16u) | (w5 << 16u);
    q[5] = (w5 >> 16u) | (w6 << 16u);
    q[6] = (w6 >> 16u) | (w7 << 16u);
    q[7] = (w7 >> 16u) | (h8 << 16u);
  } else {
    d_bits = *reinterpret_cast<const uint16_t*>(blk);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) q[i] = p32[i];
  }
}

}  // namespace kps::keel::gpu_compat
#endif
