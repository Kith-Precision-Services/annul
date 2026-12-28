// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Tensor-core primitives shared by the Muse CUDA kernels.

#pragma once

#include <cstdint>

#if defined(__CUDACC__)
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; the operand layout is written out in muse_aql_kernels.hpp.
__device__ __forceinline__ void muse_cuda_mma_m16n8k16_f32_f16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void muse_cuda_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

// Each of the four 8x8 matrices comes turned: a lane gets two rows of one column.
__device__ __forceinline__ void muse_cuda_ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void muse_cuda_cp_async_16b(
    void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) noexcept {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void muse_cuda_cp_async_commit() noexcept {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups>
__device__ __forceinline__ void muse_cuda_cp_async_wait() noexcept {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitGroups) : "memory");
}
#endif

// Sixteen bytes on their way to shared memory, zeros where `in` is false. Older chips copy them on the spot.
__device__ __forceinline__ void muse_cuda_fetch_16b(void* smem_ptr, const void* gmem_ptr, bool in) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_16b(smem_ptr, gmem_ptr, in ? 16 : 0);
#else
  *static_cast<uint4*>(smem_ptr) = in ? *static_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void muse_cuda_fetch_8b(void* smem_ptr, const void* gmem_ptr, bool in) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(in ? 8 : 0));
#else
  *static_cast<uint2*>(smem_ptr) = in ? *static_cast<const uint2*>(gmem_ptr) : make_uint2(0u, 0u);
#endif
}
__device__ __forceinline__ void muse_cuda_fetch_commit() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_commit();
#endif
}
template <int kStillOut>  // how many of the newest commits may still be out
__device__ __forceinline__ void muse_cuda_fetch_wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_wait<kStillOut>();
#endif
}
#endif  // __CUDACC__
