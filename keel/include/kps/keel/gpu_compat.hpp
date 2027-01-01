// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared Wave32 / Warp32 GPU portability layer for Annul Vellum kernels.
// Define once here and compose across all device headers so one clean-room
// kernel codebase compiles identically for:
//   - AMD RDNA3.5 (gfx1151, __HIPCC__)  -> zero-overhead native pass-through
//   - AMD RDNA4 (gfx1200/gfx1201, __HIPCC__) -> Wave32 WMMA fragment adaptation
//   - NVIDIA Ampere+ (sm_86+, __CUDACC__) -> native Warp32 & Tensor Core MMA

#pragma once

#include <cstdint>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || \
    defined(__gfx1201__) || defined(__CUDA_ARCH__)
#define ANNUL_HAS_WMMA_W32 1
#else
#define ANNUL_HAS_WMMA_W32 0
#endif

#if defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
#define ANNUL_HAS_WMMA_IU4_W32 1
#else
#define ANNUL_HAS_WMMA_IU4_W32 0
#endif

#if defined(__CUDACC__)
#define ANNUL_LAUNCH_BOUNDS(max_t, min_b_amd, min_b_cuda) __launch_bounds__(max_t, min_b_cuda)
#else
#define ANNUL_LAUNCH_BOUNDS(max_t, min_b_amd, min_b_cuda) __launch_bounds__(max_t, min_b_amd)
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define ANNUL_GPU_DEVICE_COMPILE 1

namespace kps::keel::gpu_compat {
using fp16_t = _Float16;
using fp16_vec2_t = _Float16 __attribute__((ext_vector_type(2)));
using fp16_vec8_t = _Float16 __attribute__((ext_vector_type(8)));
using bf16_vec8_t = short __attribute__((ext_vector_type(8)));
using bf16_vec16_t = short __attribute__((ext_vector_type(16)));
using fp16_vec16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32_vec8_t = float __attribute__((ext_vector_type(8)));
using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
using i32_vec4_t = int32_t __attribute__((ext_vector_type(4)));
using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define ANNUL_AMD_GFX12 1
#else
#define ANNUL_AMD_GFX12 0
#endif

// Wave32 16x16x16 WMMA C/D row index mapping:
//   - RDNA3/3.5 (gfx11xx): row = 2*k + (lane >> 4), col = lane & 15
//   - RDNA4     (gfx12xx): row = (lane >> 4)*8 + k, col = lane & 15
__device__ __forceinline__ int32_t wmma_row_off(int32_t lhi, int32_t k) noexcept {
#if ANNUL_AMD_GFX12
  return (lhi << 3) + k;
#else
  return k * 2 + lhi;
#endif
}

__device__ __forceinline__ int32_t wmma_row_k(int32_t r) noexcept {
#if ANNUL_AMD_GFX12
  return r & 7;
#else
  return r >> 1;
#endif
}

__device__ __forceinline__ int32_t wmma_row_lhi(int32_t r) noexcept {
#if ANNUL_AMD_GFX12
  return r >> 3;
#else
  return r & 1;
#endif
}

__device__ __forceinline__ void wait_lds() noexcept {
#if ANNUL_AMD_GFX12
  asm volatile("s_wait_dscnt 0" ::: "memory");
#else
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

// The group's barrier for what it shares: it waits for shared memory only. __syncthreads() also waits for every read from
// the card's memory, and so for what was fetched ahead.
__device__ __forceinline__ __attribute__((convergent)) void lds_barrier() noexcept {
#if ANNUL_AMD_GFX12
  asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}

__device__ __forceinline__ f32_vec8_t wmma_f32_16x16x16_f16(
    fp16_vec16_t a, fp16_vec16_t b, f32_vec8_t c) noexcept {
#if ANNUL_AMD_GFX12
  const bool hi = ((threadIdx.x & 31u) >= 16u);
  const fp16_vec8_t ah = hi ? __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15)
                            : __builtin_shufflevector(a, a, 0, 1, 2, 3, 4, 5, 6, 7);
  const fp16_vec8_t bh = hi ? __builtin_shufflevector(b, b, 8, 9, 10, 11, 12, 13, 14, 15)
                            : __builtin_shufflevector(b, b, 0, 1, 2, 3, 4, 5, 6, 7);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

__device__ __forceinline__ f32_vec8_t wmma_f32_16x16x16_bf16(
    bf16_vec16_t a, bf16_vec16_t b, f32_vec8_t c) noexcept {
#if ANNUL_AMD_GFX12
  const bool hi = ((threadIdx.x & 31u) >= 16u);
  const bf16_vec8_t ah = hi ? __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15)
                            : __builtin_shufflevector(a, a, 0, 1, 2, 3, 4, 5, 6, 7);
  const bf16_vec8_t bh = hi ? __builtin_shufflevector(b, b, 8, 9, 10, 11, 12, 13, 14, 15)
                            : __builtin_shufflevector(b, b, 0, 1, 2, 3, 4, 5, 6, 7);
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bh, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}

template <bool ASign, bool BSign, bool Clamp>
__device__ __forceinline__ i32_vec8_t wmma_i32_16x16x16_iu8(
    i32_vec4_t a, i32_vec4_t b, i32_vec8_t c) noexcept {
#if ANNUL_AMD_GFX12
  const bool hi = ((threadIdx.x & 31u) >= 16u);
  const i32_vec2_t ah = hi ? i32_vec2_t{a[2], a[3]} : i32_vec2_t{a[0], a[1]};
  const i32_vec2_t bh = hi ? i32_vec2_t{b[2], b[3]} : i32_vec2_t{b[0], b[1]};
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(ASign, ah, BSign, bh, c, Clamp);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(ASign, a, BSign, b, c, Clamp);
#endif
}

template <bool ASign, bool BSign, bool Clamp>
__device__ __forceinline__ i32_vec8_t wmma_i32_16x16x16_iu4(
    i32_vec2_t a, i32_vec2_t b, i32_vec8_t c) noexcept {
#if ANNUL_AMD_GFX12
  const bool hi = ((threadIdx.x & 31u) >= 16u);
  const int32_t ah = hi ? a[1] : a[0];
  const int32_t bh = hi ? b[1] : b[0];
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(ASign, ah, BSign, bh, c, Clamp);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(ASign, a, BSign, b, c, Clamp);
#endif
}

__device__ __forceinline__ int32_t dot4_i8(uint32_t a, uint32_t b, int32_t c) noexcept {
  return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
}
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

struct alignas(8) i32_vec2_t {
  int32_t v[2];
  __device__ __forceinline__ int32_t& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const int32_t& operator[](int i) const noexcept { return v[i]; }
};

struct alignas(16) i32_vec4_t {
  int32_t v[4];
  __device__ __forceinline__ int32_t& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const int32_t& operator[](int i) const noexcept { return v[i]; }
};

struct alignas(16) i32_vec8_t {
  int32_t v[8];
  __device__ __forceinline__ int32_t& operator[](int i) noexcept { return v[i]; }
  __device__ __forceinline__ const int32_t& operator[](int i) const noexcept { return v[i]; }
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

// AMD v_readfirstlane_b32: broadcast lowest active lane value across the warp.
template <typename T>
__device__ __forceinline__ T __builtin_amdgcn_readfirstlane(T v) {
  const unsigned mask = __activemask();
  return __shfl_sync(mask, v, __ffs(mask) - 1);
}

// Fast base-2 exponential -> native SFU exp2f on CUDA.
__device__ __forceinline__ float __builtin_amdgcn_exp2f(float x) {
  return exp2f(x);
}

// AMD v_perm_b32(src0=hi, src1=lo, sel) -> NVIDIA PTX prmt.b32(lo, hi, sel4).
// Each byte of sel (b0..b3) picks from (hi << 32) | lo:
//   0..7: byte index, 8..11: sign-ext of byte (1,3,5,7), 0x0c: literal 0x00, >=0x0d: 0xFF.
// Note: CUDA __byte_perm ignores bit 3 (0x0c maps to byte 4!), so handle >=8 explicitly.
__device__ __forceinline__ uint32_t __builtin_amdgcn_perm(
    uint32_t hi, uint32_t lo, uint32_t sel) {
  const uint32_t b0 = sel & 0xFFu;
  const uint32_t b1 = (sel >> 8u) & 0xFFu;
  const uint32_t b2 = (sel >> 16u) & 0xFFu;
  const uint32_t b3 = (sel >> 24u) & 0xFFu;
  const uint32_t s4 = (b0 & 7u) | ((b1 & 7u) << 4u) | ((b2 & 7u) << 8u) | ((b3 & 7u) << 12u);
  uint32_t r = __byte_perm(lo, hi, s4);
  if ((b0 | b1 | b2 | b3) >= 8u) {
    auto fix_byte = [&](uint32_t b, uint32_t shift) {
      if (b == 0x0cu) {
        r &= ~(0xFFu << shift);
      } else if (b >= 0x0du) {
        r |= (0xFFu << shift);
      } else if (b >= 8u) {
        const uint32_t src_idx = (b - 8u) * 2u + 1u;
        const uint32_t src_word = (src_idx >= 4u) ? hi : lo;
        const uint32_t byte_val = (src_word >> ((src_idx & 3u) * 8u)) & 0xFFu;
        const uint32_t fill = (byte_val & 0x80u) ? 0xFFu : 0x00u;
        r = (r & ~(0xFFu << shift)) | (fill << shift);
      }
    };
    fix_byte(b0, 0u);
    fix_byte(b1, 8u);
    fix_byte(b2, 16u);
    fix_byte(b3, 24u);
  }
  return r;
}

// FP16x2 -> FP32 dot product accumulate (a.x*b.x + a.y*b.y + acc).
__device__ __forceinline__ float __builtin_amdgcn_fdot2(
    __half2 a, __half2 b, float acc, bool /*clamp*/) {
  const float2 fa = __half22float2(a);
  const float2 fb = __half22float2(b);
  return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}

// Signed/unsigned int8x4 dot product accumulate -> native DP4A on CUDA.
__device__ __forceinline__ int32_t __builtin_amdgcn_sudot4(
    bool a_signed, int32_t a, bool b_signed, int32_t b, int32_t acc, bool /*clamp*/) {
  if (a_signed && b_signed) return __dp4a(a, b, acc);
  if (!a_signed && !b_signed) {
    return static_cast<int32_t>(__dp4a(
        static_cast<unsigned int>(a), static_cast<unsigned int>(b), static_cast<unsigned int>(acc)));
  }
  int32_t s = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t av = a_signed ? static_cast<int32_t>(static_cast<int8_t>((a >> (i * 8)) & 0xFF))
                                : static_cast<int32_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
    const int32_t bv = b_signed ? static_cast<int32_t>(static_cast<int8_t>((b >> (i * 8)) & 0xFF))
                                : static_cast<int32_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
    s += av * bv;
  }
  return s;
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

// Drop-in Wave32 16x16x16 INT4 Tensor Core MMA matching RDNA3.5 iu4_w32 layout,
// backed by native NVIDIA Ampere mma.sync.aligned.m16n8k32.row.col.s32.{s4,u4}.{s4,u4}.s32.
//   Input a: lane l holds A[l & 15, 0..15] (2 x u32 = 16 x 4-bit nibbles)
//   Input b: lane l holds B[0..15, l & 15] (2 x u32 = 16 x 4-bit nibbles)
//   Acc   c: lane l holds C[2*i + (l >> 4), l & 15] for i = 0..7
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec8_t
__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
    bool a_signed,
    kps::keel::gpu_compat::i32_vec2_t a,
    bool b_signed,
    kps::keel::gpu_compat::i32_vec2_t b,
    kps::keel::gpu_compat::i32_vec8_t c,
    bool /*clamp*/) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int gid = lane >> 2;    // 0..7
  const int tid4 = lane & 3;    // 0..3

  // Gather Ampere m16n8k32 A fragments (k=0..15 in tid4={0,1}, zero-padded for k=16..31).
  const uint32_t a0_src0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[0]), gid);
  const uint32_t a1_src0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[0]), gid + 8);
  const uint32_t a0_src1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[1]), gid);
  const uint32_t a1_src1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[1]), gid + 8);
  const uint32_t a0 = (tid4 == 0) ? a0_src0 : ((tid4 == 1) ? a0_src1 : 0u);
  const uint32_t a1 = (tid4 == 0) ? a1_src0 : ((tid4 == 1) ? a1_src1 : 0u);

  // Gather Ampere m16n8k32 B fragments for cols 0..7 (lo) and cols 8..15 (hi).
  const uint32_t blo_src0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[0]), gid);
  const uint32_t blo_src1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[1]), gid);
  const uint32_t bhi_src0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[0]), gid + 8);
  const uint32_t bhi_src1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[1]), gid + 8);
  const uint32_t b_lo = (tid4 == 0) ? blo_src0 : ((tid4 == 1) ? blo_src1 : 0u);
  const uint32_t b_hi = (tid4 == 0) ? bhi_src0 : ((tid4 == 1) ? bhi_src1 : 0u);

  int32_t d_lo0 = 0, d_lo1 = 0, d_lo2 = 0, d_lo3 = 0;
  int32_t d_hi0 = 0, d_hi1 = 0, d_hi2 = 0, d_hi3 = 0;
  if (a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if (!a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if (a_signed && !b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  }

  const int col = lane & 15;
  const int hi_half = lane >> 4;
  const int t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g_src = (i << 1) | hi_half;
    const int src_lane = (g_src << 2) | t_src;
    const int32_t v_l0 = __shfl_sync(0xFFFFFFFFu, d_lo0, src_lane);
    const int32_t v_l1 = __shfl_sync(0xFFFFFFFFu, d_lo1, src_lane);
    const int32_t v_h0 = __shfl_sync(0xFFFFFFFFu, d_hi0, src_lane);
    const int32_t v_h1 = __shfl_sync(0xFFFFFFFFu, d_hi1, src_lane);
    c.v[i] += is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);

    const int32_t w_l2 = __shfl_sync(0xFFFFFFFFu, d_lo2, src_lane);
    const int32_t w_l3 = __shfl_sync(0xFFFFFFFFu, d_lo3, src_lane);
    const int32_t w_h2 = __shfl_sync(0xFFFFFFFFu, d_hi2, src_lane);
    const int32_t w_h3 = __shfl_sync(0xFFFFFFFFu, d_hi3, src_lane);
    c.v[i + 4] += is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return c;
}

// Drop-in Wave32 16x16x16 INT8 Tensor Core MMA matching RDNA3.5 iu8_w32 layout,
// backed by native NVIDIA Ampere+ mma.sync.aligned.m16n8k16.row.col.s32.{s8,u8}.{s8,u8}.s32.
//   Input a: lane l holds A[l & 15, 0..15] (4 x int32 = 16 x int8)
//   Input b: lane l holds B[0..15, l & 15] (4 x int32 = 16 x int8)
//   Acc   c: lane l holds C[2*i + (l >> 4), l & 15] for i = 0..7
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec8_t
__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
    bool a_signed,
    kps::keel::gpu_compat::i32_vec4_t a,
    bool b_signed,
    kps::keel::gpu_compat::i32_vec4_t b,
    kps::keel::gpu_compat::i32_vec8_t c,
    bool /*clamp*/) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  uint32_t a0 = 0u, a1 = 0u, b_lo = 0u, b_hi = 0u;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t ta0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[p]), gid);
    const uint32_t ta1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[p]), gid + 8);
    const uint32_t tbl = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[p]), gid);
    const uint32_t tbh = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[p]), gid + 8);
    if (tid4 == p) {
      a0 = ta0;
      a1 = ta1;
      b_lo = tbl;
      b_hi = tbh;
    }
  }
  int32_t d_lo0 = 0, d_lo1 = 0, d_lo2 = 0, d_lo3 = 0;
  int32_t d_hi0 = 0, d_hi1 = 0, d_hi2 = 0, d_hi3 = 0;
  if (a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if (!a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if (a_signed && !b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  }
  const int col = lane & 15;
  const int hi_half = lane >> 4;
  const int t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g_src = (i << 1) | hi_half;
    const int src_lane = (g_src << 2) | t_src;
    const int32_t v_l0 = __shfl_sync(0xFFFFFFFFu, d_lo0, src_lane);
    const int32_t v_l1 = __shfl_sync(0xFFFFFFFFu, d_lo1, src_lane);
    const int32_t v_h0 = __shfl_sync(0xFFFFFFFFu, d_hi0, src_lane);
    const int32_t v_h1 = __shfl_sync(0xFFFFFFFFu, d_hi1, src_lane);
    c.v[i] += is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);
    const int32_t w_l2 = __shfl_sync(0xFFFFFFFFu, d_lo2, src_lane);
    const int32_t w_l3 = __shfl_sync(0xFFFFFFFFu, d_lo3, src_lane);
    const int32_t w_h2 = __shfl_sync(0xFFFFFFFFu, d_hi2, src_lane);
    const int32_t w_h3 = __shfl_sync(0xFFFFFFFFu, d_hi3, src_lane);
    c.v[i + 4] += is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return c;
}

// Zero-shuffle Ampere m16n8k32 INT4 fragment loaders from XOR-swizzled uint4[rows][4] SMEM.
// Each thread (gid = lane>>2, tid4 = lane&3) loads its exact 8-nibble uint32 directly from SMEM
// with ZERO __shfl_sync instructions.
__device__ __forceinline__ void ld_ampere_i4_a_swiz4(
    const uint4 (*sA)[4], int32_t row_base, int32_t q, int32_t lane,
    uint32_t& a0, uint32_t& a1) noexcept {
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t r0 = row_base + gid;
  const int32_t r1 = row_base + gid + 8;
  const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sA[r0][q ^ (r0 & 3)]);
  const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sA[r1][q ^ (r1 & 3)]);
  a0 = p0[tid4];
  a1 = p1[tid4];
}

__device__ __forceinline__ void ld_ampere_i4_b_swiz4(
    const uint4 (*sB)[4], int32_t col_base, int32_t q, int32_t lane,
    uint32_t& b_lo, uint32_t& b_hi) noexcept {
  ld_ampere_i4_a_swiz4(sB, col_base, q, lane, b_lo, b_hi);
}

// Zero-shuffle native Ampere m16n8k32x2 (16x16x32) signed-s4 x signed-s4 INT4 Tensor Core MMA.
__device__ __forceinline__ void ampere_mma_s4_16x16x32_acc(
    uint32_t a0, uint32_t a1, uint32_t b_lo, uint32_t b_hi,
    kps::keel::gpu_compat::i32_vec8_t& d) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
      : "r"(a0), "r"(a1), "r"(b_lo));
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
      : "r"(a0), "r"(a1), "r"(b_hi));
}

// Zero-shuffle native Ampere m16n8k32x2 (16x16x32) unsigned-u4 x signed-s4 INT4 Tensor Core MMA.
__device__ __forceinline__ void ampere_mma_u4_s4_16x16x32_acc(
    uint32_t a0, uint32_t a1, uint32_t b_lo, uint32_t b_hi,
    kps::keel::gpu_compat::i32_vec8_t& d) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
      : "r"(a0), "r"(a1), "r"(b_lo));
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
      : "r"(a0), "r"(a1), "r"(b_hi));
}

// Zero-shuffle scale-and-accumulate directly in Ampere native D layout:
//   d[0]=(gid, 2*t4),   d[1]=(gid, 2*t4+1),
//   d[2]=(gid+8, 2*t4), d[3]=(gid+8, 2*t4+1),
//   d[4]=(gid, 2*t4+8), d[5]=(gid, 2*t4+9),
//   d[6]=(gid+8,2*t4+8),d[7]=(gid+8, 2*t4+9).
__device__ __forceinline__ void ampere_i4_scale_acc(
    const kps::keel::gpu_compat::i32_vec8_t& t,
    float sx_lo, float sx_hi,
    float sw0, float sw1, float sw2, float sw3,
    kps::keel::gpu_compat::f32_vec8_t& c) noexcept {
  c.v[0] = fmaf(sx_lo * sw0, static_cast<float>(t.v[0]), c.v[0]);
  c.v[1] = fmaf(sx_lo * sw1, static_cast<float>(t.v[1]), c.v[1]);
  c.v[2] = fmaf(sx_hi * sw0, static_cast<float>(t.v[2]), c.v[2]);
  c.v[3] = fmaf(sx_hi * sw1, static_cast<float>(t.v[3]), c.v[3]);
  c.v[4] = fmaf(sx_lo * sw2, static_cast<float>(t.v[4]), c.v[4]);
  c.v[5] = fmaf(sx_lo * sw3, static_cast<float>(t.v[5]), c.v[5]);
  c.v[6] = fmaf(sx_hi * sw2, static_cast<float>(t.v[6]), c.v[6]);
  c.v[7] = fmaf(sx_hi * sw3, static_cast<float>(t.v[7]), c.v[7]);
}

// Full-width 16x16x32 INT4 Tensor Core MMA on Ampere (2x mma.sync.m16n8k32 = full K=32,
// half the instructions and half the shuffles vs two 16x16x16 calls).
//   Input a: lane l holds A[l & 15, 0..31] (uint4 = 32 x 4-bit nibbles)
//   Input b: lane l holds B[0..31, l & 15] (uint4 = 32 x 4-bit nibbles)
//   Acc   c: native Ampere 8-int32 layout (convert once after K-loop via ampere_i32_to_rdna35).
__device__ __forceinline__ void annul_cuda_mma_i4_16x16x32_acc(
    bool a_signed,
    uint4 a,
    bool b_signed,
    uint4 b,
    kps::keel::gpu_compat::i32_vec8_t& d) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int gid = lane >> 2;    // 0..7
  const int tid4 = lane & 3;    // 0..3

  const uint32_t ax0 = __shfl_sync(0xFFFFFFFFu, a.x, gid);
  const uint32_t ax1 = __shfl_sync(0xFFFFFFFFu, a.x, gid + 8);
  const uint32_t ay0 = __shfl_sync(0xFFFFFFFFu, a.y, gid);
  const uint32_t ay1 = __shfl_sync(0xFFFFFFFFu, a.y, gid + 8);
  const uint32_t az0 = __shfl_sync(0xFFFFFFFFu, a.z, gid);
  const uint32_t az1 = __shfl_sync(0xFFFFFFFFu, a.z, gid + 8);
  const uint32_t aw0 = __shfl_sync(0xFFFFFFFFu, a.w, gid);
  const uint32_t aw1 = __shfl_sync(0xFFFFFFFFu, a.w, gid + 8);
  const uint32_t a0 = (tid4 == 0) ? ax0 : ((tid4 == 1) ? ay0 : ((tid4 == 2) ? az0 : aw0));
  const uint32_t a1 = (tid4 == 0) ? ax1 : ((tid4 == 1) ? ay1 : ((tid4 == 2) ? az1 : aw1));

  const uint32_t bx0 = __shfl_sync(0xFFFFFFFFu, b.x, gid);
  const uint32_t bx1 = __shfl_sync(0xFFFFFFFFu, b.x, gid + 8);
  const uint32_t by0 = __shfl_sync(0xFFFFFFFFu, b.y, gid);
  const uint32_t by1 = __shfl_sync(0xFFFFFFFFu, b.y, gid + 8);
  const uint32_t bz0 = __shfl_sync(0xFFFFFFFFu, b.z, gid);
  const uint32_t bz1 = __shfl_sync(0xFFFFFFFFu, b.z, gid + 8);
  const uint32_t bw0 = __shfl_sync(0xFFFFFFFFu, b.w, gid);
  const uint32_t bw1 = __shfl_sync(0xFFFFFFFFu, b.w, gid + 8);
  const uint32_t b_lo = (tid4 == 0) ? bx0 : ((tid4 == 1) ? by0 : ((tid4 == 2) ? bz0 : bw0));
  const uint32_t b_hi = (tid4 == 0) ? bx1 : ((tid4 == 1) ? by1 : ((tid4 == 2) ? bz1 : bw1));

  if (a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(b_lo));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
        : "r"(a0), "r"(a1), "r"(b_hi));
  } else if (!a_signed && b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(b_lo));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
        : "r"(a0), "r"(a1), "r"(b_hi));
  } else if (a_signed && !b_signed) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(b_lo));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
        : "r"(a0), "r"(a1), "r"(b_hi));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[0]), "+r"(d.v[1]), "+r"(d.v[2]), "+r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(b_lo));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d.v[4]), "+r"(d.v[5]), "+r"(d.v[6]), "+r"(d.v[7])
        : "r"(a0), "r"(a1), "r"(b_hi));
  }
}

__device__ __forceinline__ kps::keel::gpu_compat::i32_vec8_t
annul_cuda_ampere_i32_to_rdna35(kps::keel::gpu_compat::i32_vec8_t d) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int col = lane & 15;
  const int hi_half = lane >> 4;
  const int t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);
  kps::keel::gpu_compat::i32_vec8_t out{};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g_src = (i << 1) | hi_half;
    const int src_lane = (g_src << 2) | t_src;
    const int32_t v_l0 = __shfl_sync(0xFFFFFFFFu, d.v[0], src_lane);
    const int32_t v_l1 = __shfl_sync(0xFFFFFFFFu, d.v[1], src_lane);
    const int32_t v_h0 = __shfl_sync(0xFFFFFFFFu, d.v[4], src_lane);
    const int32_t v_h1 = __shfl_sync(0xFFFFFFFFu, d.v[5], src_lane);
    out.v[i] = is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);

    const int32_t w_l2 = __shfl_sync(0xFFFFFFFFu, d.v[2], src_lane);
    const int32_t w_l3 = __shfl_sync(0xFFFFFFFFu, d.v[3], src_lane);
    const int32_t w_h2 = __shfl_sync(0xFFFFFFFFu, d.v[6], src_lane);
    const int32_t w_h3 = __shfl_sync(0xFFFFFFFFu, d.v[7], src_lane);
    out.v[i + 4] = is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return out;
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

// Cross-silicon 16x16x32 INT4 Tensor Core accumulate + finalize helpers.
// - AMD RDNA3.5 (gfx1151): two native 16x16x16 iu4_w32 WMMA ops, finalize is no-op.
// - NVIDIA Ampere+ (sm_86+): one full-width K=32 mma.sync.m16n8k32 pair (2x K-depth,
//   half instructions/shuffles), finalize converts Ampere D -> RDNA3.5 C layout once per K-loop.
__device__ __forceinline__ void wmma_i32_16x16x32_iu4_acc(
    bool a_signed, uint4 a, bool b_signed, uint4 b, i32_vec8_t& c) noexcept {
#if defined(__CUDACC__)
  annul_cuda_mma_i4_16x16x32_acc(a_signed, a, b_signed, b, c);
#elif defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
  const i32_vec2_t a0 = {static_cast<int32_t>(a.x), static_cast<int32_t>(a.y)};
  const i32_vec2_t a1 = {static_cast<int32_t>(a.z), static_cast<int32_t>(a.w)};
  const i32_vec2_t b0 = {static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)};
  const i32_vec2_t b1 = {static_cast<int32_t>(b.z), static_cast<int32_t>(b.w)};
  if (a_signed) {
    if (b_signed) {
      c = wmma_i32_16x16x16_iu4<true, true, false>(a0, b0, c);
      c = wmma_i32_16x16x16_iu4<true, true, false>(a1, b1, c);
    } else {
      c = wmma_i32_16x16x16_iu4<true, false, false>(a0, b0, c);
      c = wmma_i32_16x16x16_iu4<true, false, false>(a1, b1, c);
    }
  } else {
    if (b_signed) {
      c = wmma_i32_16x16x16_iu4<false, true, false>(a0, b0, c);
      c = wmma_i32_16x16x16_iu4<false, true, false>(a1, b1, c);
    } else {
      c = wmma_i32_16x16x16_iu4<false, false, false>(a0, b0, c);
      c = wmma_i32_16x16x16_iu4<false, false, false>(a1, b1, c);
    }
  }
#else
  (void)a_signed; (void)a; (void)b_signed; (void)b; (void)c;
#endif
}

__device__ __forceinline__ i32_vec8_t wmma_i32_16x16x32_iu4_finish(i32_vec8_t c) noexcept {
#if defined(__CUDACC__)
  return annul_cuda_ampere_i32_to_rdna35(c);
#else
  return c;
#endif
}

#if defined(__CUDACC__)
__device__ __forceinline__ int32_t wmma_row_off(int32_t lhi, int32_t k) noexcept {
  return k * 2 + lhi;
}
__device__ __forceinline__ int32_t wmma_row_k(int32_t r) noexcept { return r >> 1; }
__device__ __forceinline__ int32_t wmma_row_lhi(int32_t r) noexcept { return r & 1; }
__device__ __forceinline__ void wait_lds() noexcept { __syncwarp(); }
__device__ __forceinline__ f32_vec8_t wmma_f32_16x16x16_f16(
    fp16_vec16_t a, fp16_vec16_t b, f32_vec8_t c) noexcept {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ f32_vec8_t wmma_f32_16x16x16_bf16(
    bf16_vec16_t a, bf16_vec16_t b, f32_vec8_t c) noexcept {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
template <bool ASign, bool BSign, bool Clamp>
__device__ __forceinline__ i32_vec8_t wmma_i32_16x16x16_iu8(
    i32_vec4_t a, i32_vec4_t b, i32_vec8_t c) noexcept {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  uint32_t a0 = 0u, a1 = 0u, b_lo = 0u, b_hi = 0u;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t ta0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[p]), gid);
    const uint32_t ta1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a.v[p]), gid + 8);
    const uint32_t tbl = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[p]), gid);
    const uint32_t tbh = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b.v[p]), gid + 8);
    if (tid4 == p) {
      a0 = ta0;
      a1 = ta1;
      b_lo = tbl;
      b_hi = tbh;
    }
  }
  int32_t d_lo0 = 0, d_lo1 = 0, d_lo2 = 0, d_lo3 = 0;
  int32_t d_hi0 = 0, d_hi1 = 0, d_hi2 = 0, d_hi3 = 0;
  if constexpr (ASign && BSign) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if constexpr (!ASign && BSign) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else if constexpr (ASign && !BSign) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_lo0), "=r"(d_lo1), "=r"(d_lo2), "=r"(d_lo3)
        : "r"(a0), "r"(a1), "r"(b_lo), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d_hi0), "=r"(d_hi1), "=r"(d_hi2), "=r"(d_hi3)
        : "r"(a0), "r"(a1), "r"(b_hi), "r"(0), "r"(0), "r"(0), "r"(0));
  }
  const int col = lane & 15;
  const int hi_half = lane >> 4;
  const int t_src = (col & 7) >> 1;
  const bool is_hi = (col >= 8);
  const bool odd_c = ((col & 1) != 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g_src = (i << 1) | hi_half;
    const int src_lane = (g_src << 2) | t_src;
    const int32_t v_l0 = __shfl_sync(0xFFFFFFFFu, d_lo0, src_lane);
    const int32_t v_l1 = __shfl_sync(0xFFFFFFFFu, d_lo1, src_lane);
    const int32_t v_h0 = __shfl_sync(0xFFFFFFFFu, d_hi0, src_lane);
    const int32_t v_h1 = __shfl_sync(0xFFFFFFFFu, d_hi1, src_lane);
    c.v[i] += is_hi ? (odd_c ? v_h1 : v_h0) : (odd_c ? v_l1 : v_l0);
    const int32_t w_l2 = __shfl_sync(0xFFFFFFFFu, d_lo2, src_lane);
    const int32_t w_l3 = __shfl_sync(0xFFFFFFFFu, d_lo3, src_lane);
    const int32_t w_h2 = __shfl_sync(0xFFFFFFFFu, d_hi2, src_lane);
    const int32_t w_h3 = __shfl_sync(0xFFFFFFFFu, d_hi3, src_lane);
    c.v[i + 4] += is_hi ? (odd_c ? w_h3 : w_h2) : (odd_c ? w_l3 : w_l2);
  }
  return c;
}

template <bool ASign, bool BSign, bool Clamp>
__device__ __forceinline__ i32_vec8_t wmma_i32_16x16x16_iu4(
    i32_vec2_t a, i32_vec2_t b, i32_vec8_t c) noexcept {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(ASign, a, BSign, b, c, Clamp);
}

__device__ __forceinline__ int32_t dot4_i8(uint32_t a, uint32_t b, int32_t c) noexcept {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}
#endif

}  // namespace kps::keel::gpu_compat
#endif
