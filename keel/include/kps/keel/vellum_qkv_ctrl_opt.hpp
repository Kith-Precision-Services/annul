// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Milestone 3 QKV VGPR Reduction / Tile Tuning, W_o TQ4+ShortConv4
// Fusion, and msg_bf16_pipe / AttnRes Prefill Control Kernels for gfx1151.
//
// Pure clean-room C++20 / HIP Wave32 kernels designed for AMD RDNA3.5 (gfx1151):
//   - 128x128x128 and 128x64x128 TQ4 FWHT-128 INT4 WMMA Fused6 GEMMs (<= 144 VGPRs,
//     <= 18 KiB LDS -> 2-3 WGs/CU vs 1 WG/CU for 256x128x128 at 239 VGPRs).
//   - Fused 128x128x128 TQ4 INT4 WMMA W_o + ShortConv4 + residual prefill kernel.
//   - Batched 3-output BF16 -> TQ4 FWHT-128 quantizer & fused RMSNorm(BF16/F32) ->
//     TQ4 FWHT-128 slab quantizers (eliminating 113 MB/visit BF16 roundtrips).
//   - Fused no-message AttnRes + RMSNorm + TQ4 FWHT-128 (1-slab SWA & 3-slab Global).
//   - Single-read register-cached AttnRes depth-mix (NQ=4) & fused Pass-1 (has_msgs)
//     AttnRes + MessageGate shared_cur / norm_down WMMA kernels.

#pragma once

#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace kps::keel {

namespace hip_gemm_moe::hip_kernels {

struct Tq4QuantBf16Slabs3 {
  const uint16_t* src_bf16[3];
  uint8_t* dst_tq4[3];
};
static_assert(std::is_trivially_copyable_v<Tq4QuantBf16Slabs3>);

}  // namespace hip_gemm_moe::hip_kernels

namespace engine_hip_kernels {

struct AttnResPtrs16 {
  const float* p[16];
};
static_assert(std::is_trivially_copyable_v<AttnResPtrs16>);

struct RmsNormTq4Slabs3 {
  const uint16_t* in_bf16[3];
  const float* in_f32[3];
  const float* weight[3];
  uint8_t* out_tq4[3];
  uint16_t* out_bf16[3];
};
static_assert(std::is_trivially_copyable_v<RmsNormTq4Slabs3>);

struct AttnResMsgGateSlabs {
  const float* h_msg[3];
  const uint16_t* h_msg_bf16[3];
  const uint16_t* w_down[3];
  uint16_t* ar_out_bf16[3];
  float* z_out[3];
};
static_assert(std::is_trivially_copyable_v<AttnResMsgGateSlabs>);

}  // namespace engine_hip_kernels

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace vqco_detail {

using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ float4 round4_bf16_f32(const float4& v) noexcept {
  return make_float4(
      bf16_to_f32(f32_to_bf16(v.x)),
      bf16_to_f32(f32_to_bf16(v.y)),
      bf16_to_f32(f32_to_bf16(v.z)),
      bf16_to_f32(f32_to_bf16(v.w)));
}

__device__ __forceinline__ uint4 pack8_bf16(const float4& v0, const float4& v1) noexcept {
  return make_uint4(
      static_cast<uint32_t>(f32_to_bf16(v0.x)) | (static_cast<uint32_t>(f32_to_bf16(v0.y)) << 16u),
      static_cast<uint32_t>(f32_to_bf16(v0.z)) | (static_cast<uint32_t>(f32_to_bf16(v0.w)) << 16u),
      static_cast<uint32_t>(f32_to_bf16(v1.x)) | (static_cast<uint32_t>(f32_to_bf16(v1.y)) << 16u),
      static_cast<uint32_t>(f32_to_bf16(v1.z)) | (static_cast<uint32_t>(f32_to_bf16(v1.w)) << 16u));
}

__device__ __forceinline__ void acc_ss_bf16(const uint4& u, float& ss) noexcept {
  const float f0 = bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
  const float f1 = bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
  const float f2 = bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
  const float f3 = bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
  const float f4 = bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
  const float f5 = bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
  const float f6 = bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
  const float f7 = bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
  ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
  ss = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
}

__device__ __forceinline__ float warp_sum32(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float row_sum8(float v) noexcept {
  v += __shfl_xor(v, 1, 8);
  v += __shfl_xor(v, 2, 8);
  v += __shfl_xor(v, 4, 8);
  return v;
}

__device__ __forceinline__ void lds_wg_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ bf16_vec16_t ld16_2x8(const uint16_t* p0, const uint16_t* p1) noexcept {
  const uint4 a = *reinterpret_cast<const uint4*>(p0);
  const uint4 b = *reinterpret_cast<const uint4*>(p1);
  uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  bf16_vec16_t v;
  __builtin_memcpy(&v, tmp, sizeof(v));
  return v;
}

}  // namespace vqco_detail

namespace hip_gemm_moe::hip_kernels {

// ============================================================================
// 1. High-Occupancy TQ4 FWHT-128 INT4 WMMA Fused6 GEMM Kernels
// ============================================================================

// 128x128x128 TQ4 FWHT-128 INT4 WMMA Fused6 GEMM (gfx1151, 256t, 17,408 B LDS, <= 144 VGPRs -> 2-3 WGs/CU).
// Drops acc VGPRs from 128 (256x128) to 64 (4x2 wave tiles) and temp accumulators from 32 to 16,
// unlocking 2-3 WGs/CU with priv=0, spill=0 and L2 super-tiling (kGroupN=18).
// Grid: (ceil(M/128) * min(18, total_nt), ceil(total_nt/18), 1), Block: 256.
// slabs.off[s] = cumulative 128-col N-tile count.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_tq4_i4_wmma_gemm_128x128x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint8_t* __restrict__ X_tq4,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;

  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kGroupN = 18;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  int32_t total_n_tiles = slabs.off[1];
#pragma unroll
  for (int32_t s = 2; s <= 6; ++s) {
    if (s == n_slabs) total_n_tiles = slabs.off[s];
  }
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  const uint8_t* __restrict__ W_tq4 = slabs.w[0];
  float* __restrict__ Y = slabs.y[0];
  int32_t N = slabs.n[0];
  int32_t slab_off = slabs.off[0];
#pragma unroll
  for (int32_t s = 1; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) {
      W_tq4 = slabs.w[s];
      Y = slabs.y[s];
      N = slabs.n[s];
      slab_off = slabs.off[s];
    }
  }
  const int32_t tile_n = (g_n_tile - slab_off) * kBn;
  const int32_t tile_m = m_tile * kBm;
  if (tile_m >= M || tile_n >= N) return;

  alignas(16) __shared__ uint4 sX[kBm][4];  // 8,192 B (XOR-swizzled)
  alignas(16) __shared__ uint4 sW[kBn][4];  // 8,192 B (XOR-swizzled)
  alignas(16) __shared__ float sSx[kBm];    //   512 B
  alignas(16) __shared__ float sSw[kBn];    //   512 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;  // 0, 64
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 7;
  const uint4* __restrict__ X_i4 = reinterpret_cast<const uint4*>(X_tq4);
  const float* __restrict__ Sx = reinterpret_cast<const float*>(X_tq4 + tq_kv::tq4_fwht128_q_bytes(M, K));
  const uint4* __restrict__ W_i4 = reinterpret_cast<const uint4*>(W_tq4);
  const float* __restrict__ Sw = reinterpret_cast<const float*>(W_tq4 + tq_kv::tq4_fwht128_q_bytes(N, K));

  const int32_t r0 = tid >> 2;  // 0..63
  const int32_t c4 = tid & 3;   // 0..3
  const int32_t swz = c4 ^ (r0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const uint4* __restrict__ px0 = (tile_m + r0 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px1 = (tile_m + r0 + 64 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 64) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw0 = (tile_n + r0 < N) ? (W_i4 + static_cast<size_t>(tile_n + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw1 = (tile_n + r0 + 64 < N) ? (W_i4 + static_cast<size_t>(tile_n + r0 + 64) * stride_u4 + c4) : nullptr;
  const float* __restrict__ psx = (tid < 128 && tile_m + tid < M) ? (Sx + static_cast<size_t>(tile_m + tid) * static_cast<size_t>(nblk)) : nullptr;
  const float* __restrict__ psw = (tid < 128 && tile_n + tid < N) ? (Sw + static_cast<size_t>(tile_n + tid) * static_cast<size_t>(nblk)) : nullptr;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vx0 = z4, vx1 = z4;
  uint4 vw0 = z4, vw1 = z4;
  float vsx = 0.0f, vsw = 0.0f;
  if (nblk > 0) {
    if (px0) vx0 = px0[0];
    if (px1) vx1 = px1[0];
    if (pw0) vw0 = pw0[0];
    if (pw1) vw1 = pw1[0];
    if (psx) vsx = psx[0];
    if (psw) vsw = psw[0];
  }

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    sX[r0][swz] = vx0;
    sX[r0 + 64][swz] = vx1;
    sW[r0][swz] = vw0;
    sW[r0 + 64][swz] = vw1;
    if (tid < 128) {
      sSx[tid] = vsx;
      sSw[tid] = vsw;
    }
    lds_wg_barrier();

    const int32_t nb = b + 1;
    if (nb < nblk) {
      const size_t off = static_cast<size_t>(nb) * 4u;
      if (px0) vx0 = px0[off];
      if (px1) vx1 = px1[off];
      if (pw0) vw0 = pw0[off];
      if (pw1) vw1 = pw1[off];
      if (psx) vsx = psx[nb];
      if (psw) vsw = psw[nb];
    }

#if defined(__CUDACC__)
    const int32_t gid = lane >> 2;
    const int32_t t4 = (lane & 3) << 1;
    const float sw0_0 = sSw[wn + t4];
    const float sw0_1 = sSw[wn + t4 + 1];
    const float sw0_2 = sSw[wn + t4 + 8];
    const float sw0_3 = sSw[wn + t4 + 9];
    const float sw1_0 = sSw[wn + 16 + t4];
    const float sw1_1 = sSw[wn + 16 + t4 + 1];
    const float sw1_2 = sSw[wn + 16 + t4 + 8];
    const float sw1_3 = sSw[wn + 16 + t4 + 9];
#else
    const float sw0 = sSw[wn + col16];
    const float sw1 = sSw[wn + 16 + col16];
    const int32_t rb0 = wn + row16;
#endif

    auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
      i32_vec8_t t0 = {}, t1 = {};
#if !defined(__CUDACC__)
      const int32_t ra = wm + im * 16 + row16;
#endif
#pragma unroll 1
      for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
        uint32_t a0, a1, b0l, b0h, b1l, b1h;
        ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
        ld_ampere_i4_b_swiz4(sW, wn + 0, q, lane, b0l, b0h);
        ld_ampere_i4_b_swiz4(sW, wn + 16, q, lane, b1l, b1h);
        ampere_mma_s4_16x16x32_acc(a0, a1, b0l, b0h, t0);
        ampere_mma_s4_16x16x32_acc(a0, a1, b1l, b1h, t1);
#else
        const int32_t sq = q ^ sw_r;
        const uint4 aq = sX[ra][sq];
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sW[rb0][sq], t0);
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sW[rb0 + 16][sq], t1);
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#if defined(__CUDACC__)
      const float sx_lo = sSx[wm + im * 16 + gid];
      const float sx_hi = sSx[wm + im * 16 + gid + 8];
      ampere_i4_scale_acc(t0, sx_lo, sx_hi, sw0_0, sw0_1, sw0_2, sw0_3, c0);
      ampere_i4_scale_acc(t1, sx_lo, sx_hi, sw1_0, sw1_1, sw1_2, sw1_3, c1);
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float sx = sSx[wm + im * 16 + i * 2 + half];
        c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
        c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
      }
#endif
    };
    do_im(0, acc[0][0], acc[0][1]);
    do_im(1, acc[1][0], acc[1][1]);
    do_im(2, acc[2][0], acc[2][1]);
    do_im(3, acc[3][0], acc[3][1]);
    if (nb < nblk) lds_wg_barrier();
  }

  if (tile_m + wm >= M) return;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
        }
      }
    }
  }
#else
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col16;
    if (gn < N) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
#endif
#else
  (void)slabs; (void)X_tq4; (void)M; (void)K; (void)n_slabs;
#endif
}

// 128x64x128 TQ4 FWHT-128 INT4 WMMA Fused6 GEMM (gfx1151, 256t, 13,056 B LDS, ~96-112 VGPRs -> 3 WGs/CU).
// Ideal for small-N slabs (Global K/V + k_conv_proj, W_o, and M=512..2048 prefill).
// Grid: (ceil(M/128) * min(36, total_nt), ceil(total_nt/36), 1), Block: 256.
// slabs.off[s] = cumulative 64-col N-tile count.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 3, 1) k_vellum_tq4_i4_wmma_gemm_128x64x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint8_t* __restrict__ X_tq4,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;

  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 64;
  constexpr int32_t kGroupN = 36;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  int32_t total_n_tiles = slabs.off[1];
#pragma unroll
  for (int32_t s = 2; s <= 6; ++s) {
    if (s == n_slabs) total_n_tiles = slabs.off[s];
  }
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  const uint8_t* __restrict__ W_tq4 = slabs.w[0];
  float* __restrict__ Y = slabs.y[0];
  int32_t N = slabs.n[0];
  int32_t slab_off = slabs.off[0];
#pragma unroll
  for (int32_t s = 1; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) {
      W_tq4 = slabs.w[s];
      Y = slabs.y[s];
      N = slabs.n[s];
      slab_off = slabs.off[s];
    }
  }
  const int32_t tile_n = (g_n_tile - slab_off) * kBn;
  const int32_t tile_m = m_tile * kBm;
  if (tile_m >= M || tile_n >= N) return;

  alignas(16) __shared__ uint4 sX[kBm][4];  // 8,192 B (XOR-swizzled)
  alignas(16) __shared__ uint4 sW[kBn][4];  // 4,096 B (XOR-swizzled)
  alignas(16) __shared__ float sSx[kBm];    //   512 B
  alignas(16) __shared__ float sSw[kBn];    //   256 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 32;   // 0, 32
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 7;
  const uint4* __restrict__ X_i4 = reinterpret_cast<const uint4*>(X_tq4);
  const float* __restrict__ Sx = reinterpret_cast<const float*>(X_tq4 + tq_kv::tq4_fwht128_q_bytes(M, K));
  const uint4* __restrict__ W_i4 = reinterpret_cast<const uint4*>(W_tq4);
  const float* __restrict__ Sw = reinterpret_cast<const float*>(W_tq4 + tq_kv::tq4_fwht128_q_bytes(N, K));

  const int32_t r0 = tid >> 2;  // 0..63
  const int32_t c4 = tid & 3;   // 0..3
  const int32_t swz = c4 ^ (r0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const uint4* __restrict__ px0 = (tile_m + r0 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px1 = (tile_m + r0 + 64 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 64) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw0 = (tile_n + r0 < N) ? (W_i4 + static_cast<size_t>(tile_n + r0) * stride_u4 + c4) : nullptr;
  const float* __restrict__ psx = (tid < 128 && tile_m + tid < M) ? (Sx + static_cast<size_t>(tile_m + tid) * static_cast<size_t>(nblk)) : nullptr;
  const float* __restrict__ psw = (tid < 64 && tile_n + tid < N) ? (Sw + static_cast<size_t>(tile_n + tid) * static_cast<size_t>(nblk)) : nullptr;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vx0 = z4, vx1 = z4, vw0 = z4;
  float vsx = 0.0f, vsw = 0.0f;
  if (nblk > 0) {
    if (px0) vx0 = px0[0];
    if (px1) vx1 = px1[0];
    if (pw0) vw0 = pw0[0];
    if (psx) vsx = psx[0];
    if (psw) vsw = psw[0];
  }

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    sX[r0][swz] = vx0;
    sX[r0 + 64][swz] = vx1;
    sW[r0][swz] = vw0;
    if (tid < 128) sSx[tid] = vsx;
    if (tid < 64) sSw[tid] = vsw;
    lds_wg_barrier();

    const int32_t nb = b + 1;
    if (nb < nblk) {
      const size_t off = static_cast<size_t>(nb) * 4u;
      if (px0) vx0 = px0[off];
      if (px1) vx1 = px1[off];
      if (pw0) vw0 = pw0[off];
      if (psx) vsx = psx[nb];
      if (psw) vsw = psw[nb];
    }

#if defined(__CUDACC__)
    const int32_t gid = lane >> 2;
    const int32_t t4 = (lane & 3) << 1;
    const float sw0_0 = sSw[wn + t4];
    const float sw0_1 = sSw[wn + t4 + 1];
    const float sw0_2 = sSw[wn + t4 + 8];
    const float sw0_3 = sSw[wn + t4 + 9];
    const float sw1_0 = sSw[wn + 16 + t4];
    const float sw1_1 = sSw[wn + 16 + t4 + 1];
    const float sw1_2 = sSw[wn + 16 + t4 + 8];
    const float sw1_3 = sSw[wn + 16 + t4 + 9];
#else
    const float sw0 = sSw[wn + col16];
    const float sw1 = sSw[wn + 16 + col16];
    const int32_t rb0 = wn + row16;
#endif

    auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
      i32_vec8_t t0 = {}, t1 = {};
#if !defined(__CUDACC__)
      const int32_t ra = wm + im * 16 + row16;
#endif
#pragma unroll 1
      for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
        uint32_t a0, a1, b0l, b0h, b1l, b1h;
        ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
        ld_ampere_i4_b_swiz4(sW, wn + 0, q, lane, b0l, b0h);
        ld_ampere_i4_b_swiz4(sW, wn + 16, q, lane, b1l, b1h);
        ampere_mma_s4_16x16x32_acc(a0, a1, b0l, b0h, t0);
        ampere_mma_s4_16x16x32_acc(a0, a1, b1l, b1h, t1);
#else
        const int32_t sq = q ^ sw_r;
        const uint4 aq = sX[ra][sq];
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sW[rb0][sq], t0);
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sW[rb0 + 16][sq], t1);
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#if defined(__CUDACC__)
      const float sx_lo = sSx[wm + im * 16 + gid];
      const float sx_hi = sSx[wm + im * 16 + gid + 8];
      ampere_i4_scale_acc(t0, sx_lo, sx_hi, sw0_0, sw0_1, sw0_2, sw0_3, c0);
      ampere_i4_scale_acc(t1, sx_lo, sx_hi, sw1_0, sw1_1, sw1_2, sw1_3, c1);
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float sx = sSx[wm + im * 16 + i * 2 + half];
        c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
        c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
      }
#endif
    };
    do_im(0, acc[0][0], acc[0][1]);
    do_im(1, acc[1][0], acc[1][1]);
    if (nb < nblk) lds_wg_barrier();
  }

  if (tile_m + wm >= M) return;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
        }
      }
    }
  }
#else
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col16;
    if (gn < N) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
#endif
#else
  (void)slabs; (void)X_tq4; (void)M; (void)K; (void)n_slabs;
#endif
}

// ============================================================================
// 2. Fused TQ4 W_o 128x128x128 + Post-Attn ShortConv4 + Residual Prefill
// ============================================================================
// Eliminates 95%+ of d_o_proj DRAM traffic (75.5 MB/visit write + 75.5 MB/visit read)
// while running TQ4 INT4 WMMA at 2-3 WGs/CU (20,064 B LDS, <= 144 VGPRs, priv=0).
// Pairs directly with k_engine_w_o_sconv_boundary_f32 + k_engine_shortconv4_prefill_commit_f32
// when spans_128_ok (128-row-aligned spans, K % 128 == 0, D % 8 == 0).
// Grid: (ceil(M/128) * min(18, ceil(D/128)), ceil(ceil(D/128) / 18), 1), Block: 256.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_tq4_i4_wmma_w_o_sconv_128x128x128(
    const uint8_t* __restrict__ W_tq4,     // [D, K] TQ4 FWHT-128
    const uint8_t* __restrict__ X_tq4,     // [M, K] TQ4 FWHT-128
    float* __restrict__ y_out,             // [M, D] (d_hidden)
    float* __restrict__ o_proj_boundary,   // [M, D] (d_o_proj, boundary rows only)
    const float* __restrict__ weight_c4,   // [D, 4]
    int32_t M,
    int32_t D,
    int32_t K,                             // q_dim
    bool add_to_out) {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;

  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kGroupN = 18;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  const int32_t n_n_tiles = (D + kBn - 1) / kBn;
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = n_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  const int32_t m_tile = lin / gn_len;
  const int32_t n_tile = gn_start + (lin - m_tile * gn_len);
  const int32_t tile_m = m_tile * kBm;
  const int32_t tile_n = n_tile * kBn;
  if (tile_m >= M || tile_n >= D) return;

  __shared__ union {
    struct {
      alignas(16) uint4 sX[kBm][4];
      alignas(16) uint4 sW[kBn][4];
      alignas(16) float sSx[kBm];
      alignas(16) float sSw[kBn];
    } gemm;
    struct {
      alignas(16) float sY[32][128 + 4];
      alignas(16) float sOv[2][3][128 + 4];
    } epi;
  } sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn_idx = wave & 3;
  const int32_t wn = wn_idx * 32;
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 7;
  const uint4* __restrict__ X_i4 = reinterpret_cast<const uint4*>(X_tq4);
  const float* __restrict__ Sx = reinterpret_cast<const float*>(X_tq4 + tq_kv::tq4_fwht128_q_bytes(M, K));
  const uint4* __restrict__ W_i4 = reinterpret_cast<const uint4*>(W_tq4);
  const float* __restrict__ Sw = reinterpret_cast<const float*>(W_tq4 + tq_kv::tq4_fwht128_q_bytes(D, K));

  const int32_t r0 = tid >> 2;
  const int32_t c4 = tid & 3;
  const int32_t swz = c4 ^ (r0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const uint4* __restrict__ px0 = (tile_m + r0 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px1 = (tile_m + r0 + 64 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 64) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw0 = (tile_n + r0 < D) ? (W_i4 + static_cast<size_t>(tile_n + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw1 = (tile_n + r0 + 64 < D) ? (W_i4 + static_cast<size_t>(tile_n + r0 + 64) * stride_u4 + c4) : nullptr;
  const float* __restrict__ psx = (tid < 128 && tile_m + tid < M) ? (Sx + static_cast<size_t>(tile_m + tid) * static_cast<size_t>(nblk)) : nullptr;
  const float* __restrict__ psw = (tid < 128 && tile_n + tid < D) ? (Sw + static_cast<size_t>(tile_n + tid) * static_cast<size_t>(nblk)) : nullptr;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vx0 = z4, vx1 = z4;
  uint4 vw0 = z4, vw1 = z4;
  float vsx = 0.0f, vsw = 0.0f;
  if (nblk > 0) {
    if (px0) vx0 = px0[0];
    if (px1) vx1 = px1[0];
    if (pw0) vw0 = pw0[0];
    if (pw1) vw1 = pw1[0];
    if (psx) vsx = psx[0];
    if (psw) vsw = psw[0];
  }

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    sm.gemm.sX[r0][swz] = vx0;
    sm.gemm.sX[r0 + 64][swz] = vx1;
    sm.gemm.sW[r0][swz] = vw0;
    sm.gemm.sW[r0 + 64][swz] = vw1;
    if (tid < 128) {
      sm.gemm.sSx[tid] = vsx;
      sm.gemm.sSw[tid] = vsw;
    }
    lds_wg_barrier();

    const int32_t nb = b + 1;
    if (nb < nblk) {
      const size_t off = static_cast<size_t>(nb) * 4u;
      if (px0) vx0 = px0[off];
      if (px1) vx1 = px1[off];
      if (pw0) vw0 = pw0[off];
      if (pw1) vw1 = pw1[off];
      if (psx) vsx = psx[nb];
      if (psw) vsw = psw[nb];
    }

#if defined(__CUDACC__)
    const int32_t gid = lane >> 2;
    const int32_t t4 = (lane & 3) << 1;
    const float sw0_0 = sm.gemm.sSw[wn + t4];
    const float sw0_1 = sm.gemm.sSw[wn + t4 + 1];
    const float sw0_2 = sm.gemm.sSw[wn + t4 + 8];
    const float sw0_3 = sm.gemm.sSw[wn + t4 + 9];
    const float sw1_0 = sm.gemm.sSw[wn + 16 + t4];
    const float sw1_1 = sm.gemm.sSw[wn + 16 + t4 + 1];
    const float sw1_2 = sm.gemm.sSw[wn + 16 + t4 + 8];
    const float sw1_3 = sm.gemm.sSw[wn + 16 + t4 + 9];
#else
    const float sw0 = sm.gemm.sSw[wn + col16];
    const float sw1 = sm.gemm.sSw[wn + 16 + col16];
    const int32_t rb0 = wn + row16;
#endif

    auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
      i32_vec8_t t0 = {}, t1 = {};
#if !defined(__CUDACC__)
      const int32_t ra = wm + im * 16 + row16;
#endif
#pragma unroll 1
      for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
        uint32_t a0, a1, b0l, b0h, b1l, b1h;
        ld_ampere_i4_a_swiz4(sm.gemm.sX, wm + im * 16, q, lane, a0, a1);
        ld_ampere_i4_b_swiz4(sm.gemm.sW, wn + 0, q, lane, b0l, b0h);
        ld_ampere_i4_b_swiz4(sm.gemm.sW, wn + 16, q, lane, b1l, b1h);
        ampere_mma_s4_16x16x32_acc(a0, a1, b0l, b0h, t0);
        ampere_mma_s4_16x16x32_acc(a0, a1, b1l, b1h, t1);
#else
        const int32_t sq = q ^ sw_r;
        const uint4 aq = sm.gemm.sX[ra][sq];
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.gemm.sW[rb0][sq], t0);
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.gemm.sW[rb0 + 16][sq], t1);
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#if defined(__CUDACC__)
      const float sx_lo = sm.gemm.sSx[wm + im * 16 + gid];
      const float sx_hi = sm.gemm.sSx[wm + im * 16 + gid + 8];
      ampere_i4_scale_acc(t0, sx_lo, sx_hi, sw0_0, sw0_1, sw0_2, sw0_3, c0);
      ampere_i4_scale_acc(t1, sx_lo, sx_hi, sw1_0, sw1_1, sw1_2, sw1_3, c1);
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float sx = sm.gemm.sSx[wm + im * 16 + i * 2 + half];
        c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
        c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
      }
#endif
    };
    do_im(0, acc[0][0], acc[0][1]);
    do_im(1, acc[1][0], acc[1][1]);
    do_im(2, acc[2][0], acc[2][1]);
    do_im(3, acc[3][0], acc[3][1]);
    lds_wg_barrier();
  }

  const int32_t epi_c4 = (tid & 31) << 2;
  const int32_t epi_grp = tid >> 5;
  const int32_t gn4 = tile_n + epi_c4;
  const bool gn4_ok = (gn4 + 3 < D);
  const int32_t tile_rows = (M - tile_m < 128) ? (M - tile_m) : 128;
  const float inv_norm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);

  float4 bw0{}, bw1{}, bw2{}, bw3{};
  if (gn4_ok) {
    bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4) * 4u);
    bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 1) * 4u);
    bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 2) * 4u);
    bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 3) * 4u);
  }

#pragma unroll
  for (int32_t m_chunk = 0; m_chunk < 4; ++m_chunk) {
    const int32_t chunk_m0 = m_chunk * 32;
    if (chunk_m0 < tile_rows) {
      const int32_t chunk_rows = (tile_rows - chunk_m0 < 32) ? (tile_rows - chunk_m0) : 32;
      const bool writer = (m_chunk < 2) ? (wm == 0) : (wm != 0);
      if (writer) {
        const int32_t im_base = (m_chunk & 1) * 2;
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
          for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
              const int32_t lr = im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
              const int32_t lc = wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#else
              const int32_t lr = im * 16 + i * 2 + half;
              const int32_t lc = wn + in * 16 + col16;
#endif
              sm.epi.sY[lr][lc] = acc[im_base + im][in][i];
            }
          }
        }
      }
      lds_wg_barrier();

      const int32_t r_start = epi_grp * 4;
      const int32_t r_end = (r_start + 4 < chunk_rows) ? (r_start + 4) : chunk_rows;
      if (r_start < r_end) {
        if (gn4_ok) {
          auto emit_row4 = [&](int32_t tile_r, const float4& x0, const float4& x1,
                               const float4& x2, const float4& x3) __attribute__((always_inline)) {
            const float v0 = (bw0.x * x0.x + bw0.y * x1.x + bw0.z * x2.x + bw0.w * x3.x + x3.x) * inv_norm;
            const float v1 = (bw1.x * x0.y + bw1.y * x1.y + bw1.z * x2.y + bw1.w * x3.y + x3.y) * inv_norm;
            const float v2 = (bw2.x * x0.z + bw2.y * x1.z + bw2.z * x2.z + bw2.w * x3.z + x3.z) * inv_norm;
            const float v3 = (bw3.x * x0.w + bw3.y * x1.w + bw3.z * x2.w + bw3.w * x3.w + x3.w) * inv_norm;
            const size_t dst = static_cast<size_t>(tile_m + tile_r) * ch + static_cast<size_t>(gn4);
            if (add_to_out) {
              const float4 cur = *reinterpret_cast<const float4*>(y_out + dst);
              *reinterpret_cast<float4*>(y_out + dst) =
                  make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
            } else {
              *reinterpret_cast<float4*>(y_out + dst) = make_float4(v0, v1, v2, v3);
            }
            if (tile_r >= tile_rows - 3) {
              *reinterpret_cast<float4*>(o_proj_boundary + dst) = x3;
            }
          };
          if (m_chunk == 0 && epi_grp == 0) {
            const int32_t b_end = (r_end < 3) ? r_end : 3;
            for (int32_t r = 0; r < b_end; ++r) {
              *reinterpret_cast<float4*>(o_proj_boundary + static_cast<size_t>(tile_m + r) * ch + gn4) =
                  *reinterpret_cast<const float4*>(&sm.epi.sY[r][epi_c4]);
            }
            if (r_end == 4) {
              const float4 x0 = *reinterpret_cast<const float4*>(&sm.epi.sY[0][epi_c4]);
              const float4 x1 = *reinterpret_cast<const float4*>(&sm.epi.sY[1][epi_c4]);
              const float4 x2 = *reinterpret_cast<const float4*>(&sm.epi.sY[2][epi_c4]);
              const float4 x3 = *reinterpret_cast<const float4*>(&sm.epi.sY[3][epi_c4]);
              emit_row4(3, x0, x1, x2, x3);
            }
          } else {
            float4 x0, x1, x2;
            if (epi_grp == 0) {
              const int32_t prev = (m_chunk - 1) & 1;
              x0 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][0][epi_c4]);
              x1 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][1][epi_c4]);
              x2 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][2][epi_c4]);
            } else {
              x0 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 3][epi_c4]);
              x1 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 2][epi_c4]);
              x2 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 1][epi_c4]);
            }
            for (int32_t r = r_start; r < r_end; ++r) {
              const float4 x3 = *reinterpret_cast<const float4*>(&sm.epi.sY[r][epi_c4]);
              emit_row4(chunk_m0 + r, x0, x1, x2, x3);
              x0 = x1;
              x1 = x2;
              x2 = x3;
            }
          }
        } else {
          for (int32_t dc = 0; dc < 4; ++dc) {
            const int32_t gn = gn4 + dc;
            if (gn >= D) break;
            const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn) * 4u);
            if (m_chunk == 0 && epi_grp == 0) {
              const int32_t b_end = (r_end < 3) ? r_end : 3;
              for (int32_t r = 0; r < b_end; ++r) {
                o_proj_boundary[static_cast<size_t>(tile_m + r) * ch + gn] = sm.epi.sY[r][epi_c4 + dc];
              }
              if (r_end == 4) {
                const float x0 = sm.epi.sY[0][epi_c4 + dc];
                const float x1 = sm.epi.sY[1][epi_c4 + dc];
                const float x2 = sm.epi.sY[2][epi_c4 + dc];
                const float x3 = sm.epi.sY[3][epi_c4 + dc];
                const float val = (bw.x * x0 + bw.y * x1 + bw.z * x2 + bw.w * x3 + x3) * inv_norm;
                const size_t dst = static_cast<size_t>(tile_m + 3) * ch + gn;
                if (add_to_out) y_out[dst] += val;
                else y_out[dst] = val;
                if (3 >= tile_rows - 3) o_proj_boundary[dst] = x3;
              }
            } else {
              const int32_t prev = (m_chunk - 1) & 1;
              float x0 = (epi_grp == 0) ? sm.epi.sOv[prev][0][epi_c4 + dc] : sm.epi.sY[r_start - 3][epi_c4 + dc];
              float x1 = (epi_grp == 0) ? sm.epi.sOv[prev][1][epi_c4 + dc] : sm.epi.sY[r_start - 2][epi_c4 + dc];
              float x2 = (epi_grp == 0) ? sm.epi.sOv[prev][2][epi_c4 + dc] : sm.epi.sY[r_start - 1][epi_c4 + dc];
              for (int32_t r = r_start; r < r_end; ++r) {
                const float x3 = sm.epi.sY[r][epi_c4 + dc];
                const float val = (bw.x * x0 + bw.y * x1 + bw.z * x2 + bw.w * x3 + x3) * inv_norm;
                const size_t dst = static_cast<size_t>(tile_m + chunk_m0 + r) * ch + gn;
                if (add_to_out) y_out[dst] += val;
                else y_out[dst] = val;
                if (chunk_m0 + r >= tile_rows - 3) o_proj_boundary[dst] = x3;
                x0 = x1;
                x1 = x2;
                x2 = x3;
              }
            }
          }
        }
      }
      if (m_chunk < 3 && chunk_m0 + 32 < tile_rows) {
        if (tid < 32) {
          const int32_t cur = m_chunk & 1;
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][0][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[29][epi_c4]);
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][1][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[30][epi_c4]);
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][2][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[31][epi_c4]);
        }
        lds_wg_barrier();
      }
    }
  }
#else
  (void)W_tq4; (void)X_tq4; (void)y_out; (void)o_proj_boundary; (void)weight_c4;
  (void)M; (void)D; (void)K; (void)add_to_out;
#endif
}

// ============================================================================
// 3. Batched 3-Output BF16 -> TQ4 FWHT-128 Quantizer
// ============================================================================
// Quantizes up to 3 BF16 [R, K] tensors (e.g. Global Q, K, V) in ONE launch.
// Grid: (K / 128, (R + 7) / 8, n_slabs), Block: 256 (8 Wave32s = 8 rows/WG).
__global__ void __launch_bounds__(256) k_vellum_tq4_fwht128_quant_bf16_slabs3(
    Tq4QuantBf16Slabs3 slabs,
    int32_t R,
    int32_t K,
    int32_t n_slabs) {
  const int32_t si = static_cast<int32_t>(blockIdx.z);
  if (si >= n_slabs) return;
  const uint16_t* __restrict__ src_bf16 = slabs.src_bf16[si];
  uint8_t* __restrict__ dst_tq4 = slabs.dst_tq4[si];
  if (!src_bf16 || !dst_tq4) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t nblk = K >> 7;
  if (row >= R || blk >= nblk) return;

  const uint2 u = *reinterpret_cast<const uint2*>(
      src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K) +
      static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2));
  const float4 v = make_float4(
      vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
      vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
      vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
      vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
  uint16_t q16 = 0u;
  float sc = 0.0f;
  tq_kv::dev_tq4_fwht128_quant_wave32(v, lane, q16, sc);

  const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
  const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
  if ((lane & 1) == 0) {
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tq4 + blk_idx * 64u);
    dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
  }
  if (lane == 0) {
    float* dst_sc = reinterpret_cast<float*>(dst_tq4 + tq_kv::tq4_fwht128_q_bytes(R, K));
    dst_sc[blk_idx] = sc;
  }
}

}  // namespace hip_gemm_moe::hip_kernels

namespace engine_hip_kernels {

// ============================================================================
// 4. Fused RMSNorm(BF16/F32) + TQ4 FWHT-128 Slab Quantizers
// ============================================================================

template <bool kInBf16>
__device__ __forceinline__ void vqco_rmsnorm_tq4_fwht128_slabs_impl(
    RmsNormTq4Slabs3 slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (m >= M || si >= n_slabs || (D & 127) != 0 || D <= 0 || D > 4096) return;

  __shared__ float smem[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = D >> 7;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);

  const float* __restrict__ weight = slabs.weight[si];
  uint8_t* __restrict__ dst_tq4 = slabs.out_tq4[si];
  uint16_t* __restrict__ out_bf16 = slabs.out_bf16[si] ? (slabs.out_bf16[si] + row_off) : nullptr;
  const size_t q_bytes = tq_kv::tq4_fwht128_q_bytes(M, D);

  uint2 cv_bf16[4]{};
  float4 cv_f32[4]{};
  float local_sq = 0.0f;

  if constexpr (kInBf16) {
    const uint16_t* __restrict__ xr = slabs.in_bf16[si] + row_off;
#pragma unroll
    for (int32_t bi = 0; bi < 4; ++bi) {
      const int32_t blk = wave + bi * 8;
      if (blk < nblk) {
        const uint2 u = *reinterpret_cast<const uint2*>(xr + static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2));
        cv_bf16[bi] = u;
        vqco_detail::acc_ss_bf16(make_uint4(u.x, u.y, 0u, 0u), local_sq);
      }
    }
  } else {
    const float* __restrict__ xr = slabs.in_f32[si] + row_off;
#pragma unroll
    for (int32_t bi = 0; bi < 4; ++bi) {
      const int32_t blk = wave + bi * 8;
      if (blk < nblk) {
        const float4 v = *reinterpret_cast<const float4*>(xr + static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2));
        cv_f32[bi] = v;
        local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
      }
    }
  }

  local_sq = vqco_detail::warp_sum32(local_sq);
  if (lane == 0) smem[wave] = local_sq;
  vqco_detail::lds_wg_barrier();
  const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[lane] : 0.0f);
  const float inv = rsqrtf(tot / static_cast<float>(D) + eps);

#pragma unroll
  for (int32_t bi = 0; bi < 4; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      const float4 w = weight ? *reinterpret_cast<const float4*>(weight + col) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      float4 v;
      if constexpr (kInBf16) {
        const uint2 u = cv_bf16[bi];
        v = make_float4(
            vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)) * inv * w.x,
            vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)) * inv * w.y,
            vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)) * inv * w.z,
            vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)) * inv * w.w);
      } else {
        const float4 a = cv_f32[bi];
        v = make_float4(a.x * inv * w.x, a.y * inv * w.y, a.z * inv * w.z, a.w * inv * w.w);
      }
      if (out_bf16) {
        *reinterpret_cast<uint2*>(out_bf16 + col) = make_uint2(
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(v.x)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(v.y)) << 16u),
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(v.z)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(v.w)) << 16u));
      }
      uint16_t q16 = 0u;
      float sc = 0.0f;
      tq_kv::dev_tq4_fwht128_quant_wave32(vqco_detail::round4_bf16_f32(v), lane, q16, sc);
      const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
      const size_t blk_idx = static_cast<size_t>(m) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
      if ((lane & 1) == 0) {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tq4 + blk_idx * 64u);
        dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
      }
      if (lane == 0) {
        float* dst_sc = reinterpret_cast<float*>(dst_tq4 + q_bytes);
        dst_sc[blk_idx] = sc;
      }
    }
  }
}

// Fused BF16 RMSNorm + TQ4 FWHT-128 quantizer across 1 or 3 slabs.
// Eliminates 113 MB/visit (Global/SWA has_msgs) BF16 act_bf16/d_norm_k/d_norm_v DRAM roundtrips!
// Grid: (M, n_slabs, 1), Block: 256. Requires (D & 127) == 0 && D <= 4096.
__global__ void __launch_bounds__(256) k_vellum_rmsnorm_bf16_tq4_fwht128_slabs(
    RmsNormTq4Slabs3 slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  vqco_rmsnorm_tq4_fwht128_slabs_impl<true>(slabs, M, D, eps, n_slabs);
}

// Fused F32 RMSNorm + TQ4 FWHT-128 quantizer across 1 or 3 slabs (layer 0 / save_block_here).
// Grid: (M, n_slabs, 1), Block: 256. Requires (D & 127) == 0 && D <= 4096.
__global__ void __launch_bounds__(256) k_vellum_rmsnorm_f32_tq4_fwht128_slabs(
    RmsNormTq4Slabs3 slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  vqco_rmsnorm_tq4_fwht128_slabs_impl<false>(slabs, M, D, eps, n_slabs);
}

// ============================================================================
// 5. Fused No-Message AttnRes + RMSNorm + TQ4 FWHT-128 (SWA 1-slab & Global 3-slab)
// ============================================================================

// Fused SWA no-message unit-RMSNorm(cur_hidden) + Block-AttnRes(BF16) + RMSNorm + TQ4 FWHT-128.
// Eliminates d_ar_out AND act_bf16 DRAM roundtrips + tq4_fwht128_quant_bf16 launch!
// Grid: (M, 1, 1), Block: 256. Requires (D & 127) == 0 && D <= 3072 && n_blocks in 1..15.
__global__ void __launch_bounds__(256) k_vellum_attnres_rmsnorm_bf16_tq4_fwht128(
    AttnResPtrs16 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ query,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ out_tq4,
    uint16_t* __restrict__ out_bf16,  // optional [M, D]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 15 || (D & 127) != 0 || D <= 0 || D > 3072) return;

  __shared__ float smem[15][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[16];
  __shared__ float s_inv;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = D >> 7;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));

  float4 h_reg[3]{};
  float4 q_reg[3]{};
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      const float4 a = *reinterpret_cast<const float4*>(cur_hidden + row_off + col);
      const float4 qv = *reinterpret_cast<const float4*>(query + col);
      h_reg[bi] = a;
      q_reg[bi] = qv;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
      cur_dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, cur_dot))));
    }
  }
  cur_ss = vqco_detail::warp_sum32(cur_ss);
  cur_dot = vqco_detail::warp_sum32(cur_dot);
  if (lane == 0) {
    smem_ss[wave] = cur_ss;
    smem[0][wave] = cur_dot;
  }
  __syncthreads();
  if (wave == 0) {
    const float tot = vqco_detail::warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_inv;
  if (wave == 0) {
    const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[0][lane] : 0.0f);
    if (lane == 0) logits[n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();

  for (int32_t s = 0; s < n_blocks; ++s) {
    const uint16_t* __restrict__ xs = reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off;
    float dot = 0.0f;
#pragma unroll
    for (int32_t bi = 0; bi < 3; ++bi) {
      const int32_t blk = wave + bi * 8;
      if (blk < nblk) {
        const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
        const uint2 u = *reinterpret_cast<const uint2*>(xs + col);
        const float ax = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float ay = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float az = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float aw = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
        const float4 qv = q_reg[bi];
        dot = fmaf(ax, qv.x, fmaf(ay, qv.y, fmaf(az, qv.z, fmaf(aw, qv.w, dot))));
      }
    }
    dot = vqco_detail::warp_sum32(dot);
    if (lane == 0) smem[s][wave] = dot;
  }
  __syncthreads();
  if (wave == 0) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[s][lane] : 0.0f);
      if (lane == 0) logits[s] = tot * scale;
    }
  }
  __syncthreads();

  const int32_t n_src = n_blocks + 1;
  if (tid == 0) {
    float mx = logits[0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[s] = __expf(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  __syncthreads();

  const float w_cur = logits[n_blocks] * cur_inv;
  float4 acc[3]{};
  float rms_ss = 0.0f;
#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      float4 v = make_float4(h_reg[bi].x * w_cur, h_reg[bi].y * w_cur,
                             h_reg[bi].z * w_cur, h_reg[bi].w * w_cur);
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float ws = logits[s];
        const uint2 u = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off + col);
        v.x = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)), v.x);
        v.y = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)), v.y);
        v.z = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)), v.z);
        v.w = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)), v.w);
      }
      acc[bi] = v;
      rms_ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, rms_ss))));
    }
  }
  rms_ss = vqco_detail::warp_sum32(rms_ss);
  if (lane == 0) smem_ss[wave] = rms_ss;
  __syncthreads();
  if (wave == 0) {
    const float tot = vqco_detail::warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv;
  const size_t q_bytes = tq_kv::tq4_fwht128_q_bytes(M, D);

#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      const float4 w = norm_w ? *reinterpret_cast<const float4*>(norm_w + col) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 v = acc[bi];
      const float4 res = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
      if (out_bf16) {
        *reinterpret_cast<uint2*>(out_bf16 + row_off + col) = make_uint2(
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.x)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.y)) << 16u),
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.z)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.w)) << 16u));
      }
      uint16_t q16 = 0u;
      float sc = 0.0f;
      tq_kv::dev_tq4_fwht128_quant_wave32(vqco_detail::round4_bf16_f32(res), lane, q16, sc);
      const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
      const size_t blk_idx = static_cast<size_t>(m) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
      if ((lane & 1) == 0) {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_tq4 + blk_idx * 64u);
        dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
      }
      if (lane == 0) {
        float* dst_sc = reinterpret_cast<float*>(out_tq4 + q_bytes);
        dst_sc[blk_idx] = sc;
      }
    }
  }
}

// Fused Global no-message AttnRes (3 queries: Q, K, V) + optional save_cur_bf16 +
// 3x input RMSNorm + 3x TQ4 FWHT-128 quantizer!
// Eliminates d_ar_out (453 MB/layer), act_bf16/k_bf16/v_bf16 (113 MB/visit), and 3 quant launches!
// Grid: (M, 1, 1), Block: 256. Requires (D & 127) == 0 && D <= 3072 && n_blocks in 1..15.
__global__ void __launch_bounds__(256) k_vellum_attnres_rmsnorm_bf16_3_tq4_fwht128(
    AttnResPtrs16 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ queries,      // [3, D]
    const float* __restrict__ w_qnorm,      // [D]
    const float* __restrict__ w_knorm,      // [D]
    const float* __restrict__ w_vnorm,      // [D]
    uint8_t* __restrict__ out_q_tq4,
    uint8_t* __restrict__ out_k_tq4,
    uint8_t* __restrict__ out_v_tq4,
    uint16_t* __restrict__ out_q_bf16,      // optional [M, D]
    uint16_t* __restrict__ out_k_bf16,      // optional [M, D]
    uint16_t* __restrict__ out_v_bf16,      // optional [M, D]
    uint16_t* __restrict__ save_cur_bf16,   // optional [M, D]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 15 || (D & 127) != 0 || D <= 0 || D > 3072) return;

  __shared__ float smem[15][3][8];
  __shared__ float smem_ss[3][8];
  __shared__ float logits[3][16];
  __shared__ float s_inv[3];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = D >> 7;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));

  float4 h_reg[3]{};
  float4 q_reg[3][3]{};
  float cur_ss = 0.0f;
  float cur_dot[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      const float4 a = *reinterpret_cast<const float4*>(cur_hidden + row_off + col);
      h_reg[bi] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < 3; ++qi) {
        const float4 b = *reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D) + col);
        q_reg[qi][bi] = b;
        if (!save_cur_bf16) {
          cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
        }
      }
    }
  }
  cur_ss = vqco_detail::warp_sum32(cur_ss);
  if (lane == 0) smem_ss[0][wave] = cur_ss;
  if (!save_cur_bf16) {
#pragma unroll
    for (int32_t qi = 0; qi < 3; ++qi) {
      const float wd = vqco_detail::warp_sum32(cur_dot[qi]);
      if (lane == 0) smem[0][qi][wave] = wd;
    }
  }
  __syncthreads();
  if (wave == 0) {
    const float tot_ss = vqco_detail::warp_sum32((lane < 8) ? smem_ss[0][lane] : 0.0f);
    if (lane == 0) s_inv[0] = rsqrtf(tot_ss / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_inv[0];

  if (save_cur_bf16) {
#pragma unroll
    for (int32_t bi = 0; bi < 3; ++bi) {
      const int32_t blk = wave + bi * 8;
      if (blk < nblk) {
        const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
        const uint16_t bx = vqco_detail::f32_to_bf16(h_reg[bi].x * cur_inv);
        const uint16_t by = vqco_detail::f32_to_bf16(h_reg[bi].y * cur_inv);
        const uint16_t bz = vqco_detail::f32_to_bf16(h_reg[bi].z * cur_inv);
        const uint16_t bw = vqco_detail::f32_to_bf16(h_reg[bi].w * cur_inv);
        *reinterpret_cast<uint2*>(save_cur_bf16 + row_off + col) = make_uint2(
            static_cast<uint32_t>(bx) | (static_cast<uint32_t>(by) << 16u),
            static_cast<uint32_t>(bz) | (static_cast<uint32_t>(bw) << 16u));
        const float4 a = make_float4(vqco_detail::bf16_to_f32(bx), vqco_detail::bf16_to_f32(by),
                                     vqco_detail::bf16_to_f32(bz), vqco_detail::bf16_to_f32(bw));
        h_reg[bi] = a;
#pragma unroll
        for (int32_t qi = 0; qi < 3; ++qi) {
          const float4 b = q_reg[qi][bi];
          cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < 3; ++qi) {
      const float wd = vqco_detail::warp_sum32(cur_dot[qi]);
      if (lane == 0) smem[0][qi][wave] = wd;
    }
    __syncthreads();
  }
  if (wave < 3) {
    const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[0][wave][lane] : 0.0f);
    if (lane == 0) logits[wave][n_blocks] = tot * (save_cur_bf16 ? 1.0f : cur_inv) * scale;
  }
  __syncthreads();

  for (int32_t s = 0; s < n_blocks; ++s) {
    const uint16_t* __restrict__ xs = reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off;
    float dot[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int32_t bi = 0; bi < 3; ++bi) {
      const int32_t blk = wave + bi * 8;
      if (blk < nblk) {
        const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
        const uint2 u = *reinterpret_cast<const uint2*>(xs + col);
        const float ax = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float ay = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float az = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float aw = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < 3; ++qi) {
          const float4 b = q_reg[qi][bi];
          dot[qi] = fmaf(ax, b.x, fmaf(ay, b.y, fmaf(az, b.z, fmaf(aw, b.w, dot[qi]))));
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < 3; ++qi) {
      const float wd = vqco_detail::warp_sum32(dot[qi]);
      if (lane == 0) smem[s][qi][wave] = wd;
    }
  }
  __syncthreads();
  if (wave < 3) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
  }
  __syncthreads();

  const int32_t n_src = n_blocks + 1;
  if (tid < 3) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();

  const float cur_mul = save_cur_bf16 ? 1.0f : cur_inv;
  float4 acc[3][3]{};
  float rms_ss[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      float4 v[3];
#pragma unroll
      for (int32_t qi = 0; qi < 3; ++qi) {
        const float wc = logits[qi][n_blocks] * cur_mul;
        v[qi] = make_float4(h_reg[bi].x * wc, h_reg[bi].y * wc, h_reg[bi].z * wc, h_reg[bi].w * wc);
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const uint2 u = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off + col);
        const float vx = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float vy = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float vz = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float vw = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < 3; ++qi) {
          const float w = logits[qi][s];
          v[qi].x = fmaf(w, vx, v[qi].x);
          v[qi].y = fmaf(w, vy, v[qi].y);
          v[qi].z = fmaf(w, vz, v[qi].z);
          v[qi].w = fmaf(w, vw, v[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < 3; ++qi) {
        acc[qi][bi] = v[qi];
        rms_ss[qi] = fmaf(v[qi].x, v[qi].x,
                          fmaf(v[qi].y, v[qi].y, fmaf(v[qi].z, v[qi].z, fmaf(v[qi].w, v[qi].w, rms_ss[qi]))));
      }
    }
  }
#pragma unroll
  for (int32_t qi = 0; qi < 3; ++qi) {
    const float ws = vqco_detail::warp_sum32(rms_ss[qi]);
    if (lane == 0) smem_ss[qi][wave] = ws;
  }
  __syncthreads();
  if (wave < 3) {
    const float tot = vqco_detail::warp_sum32((lane < 8) ? smem_ss[wave][lane] : 0.0f);
    if (lane == 0) s_inv[wave] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms[3] = {s_inv[0], s_inv[1], s_inv[2]};
  const float* w_norms[3] = {w_qnorm, w_knorm, w_vnorm};
  uint8_t* dst_tq4s[3] = {out_q_tq4, out_k_tq4, out_v_tq4};
  uint16_t* dst_bf16s[3] = {out_q_bf16, out_k_bf16, out_v_bf16};
  const size_t q_bytes = tq_kv::tq4_fwht128_q_bytes(M, D);

#pragma unroll
  for (int32_t bi = 0; bi < 3; ++bi) {
    const int32_t blk = wave + bi * 8;
    if (blk < nblk) {
      const size_t col = static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2);
      const size_t blk_idx = static_cast<size_t>(m) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
#pragma unroll
      for (int32_t qi = 0; qi < 3; ++qi) {
        const float4 w = w_norms[qi] ? *reinterpret_cast<const float4*>(w_norms[qi] + col)
                                     : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 v = acc[qi][bi];
        const float4 res = make_float4(v.x * inv_rms[qi] * w.x, v.y * inv_rms[qi] * w.y,
                                       v.z * inv_rms[qi] * w.z, v.w * inv_rms[qi] * w.w);
        if (dst_bf16s[qi]) {
          *reinterpret_cast<uint2*>(dst_bf16s[qi] + row_off + col) = make_uint2(
              static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.x)) |
                  (static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.y)) << 16u),
              static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.z)) |
                  (static_cast<uint32_t>(vqco_detail::f32_to_bf16(res.w)) << 16u));
        }
        uint16_t q16 = 0u;
        float sc = 0.0f;
        tq_kv::dev_tq4_fwht128_quant_wave32(vqco_detail::round4_bf16_f32(res), lane, q16, sc);
        const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
        if ((lane & 1) == 0) {
          uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tq4s[qi] + blk_idx * 64u);
          dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
        }
        if (lane == 0) {
          float* dst_sc = reinterpret_cast<float*>(dst_tq4s[qi] + q_bytes);
          dst_sc[blk_idx] = sc;
        }
      }
    }
  }
}

// ============================================================================
// 6. Pass 1 (has_msgs) AttnRes Depth-Mix & MessageGate Fused Kernels
// ============================================================================

// Single-read register-cached AttnRes depth-mix over BF16 loop_bank sources (NQ=4, n_src<=4, D<=3072).
// Cuts loop_bank DRAM reads by 2x and reduces barriers from 2*n_src+1 to 1 across all 24 has_msgs visits!
// Grid: (M, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) k_vellum_attnres_depth_mix_bf16_lds4(
    AttnResPtrs16 sources,
    int32_t n_src,
    const float* __restrict__ queries,  // [4, D]
    uint16_t* __restrict__ out_bf16,    // [4, M, D]
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_src <= 0 || n_src > 4 || (D & 7) != 0 || D <= 0 || D > 3072) return;

  __shared__ float smem[4][4][8];
  __shared__ float logits[4][4];

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  float4 q_reg[4][3]{};
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
#pragma unroll
      for (int32_t qi = 0; qi < 4; ++qi) {
        q_reg[qi][k] = *reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D) + static_cast<size_t>(j << 2));
      }
    }
  }

  uint2 b_reg[4][3]{};
#pragma unroll
  for (int32_t s = 0; s < 4; ++s) {
    if (s < n_src) {
      const uint2* xs2 = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(sources.p[s]) + row_off);
      float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int32_t k = 0; k < 3; ++k) {
        const int32_t j = tid + k * 256;
        if (j < d4) {
          const uint2 u = xs2[j];
          b_reg[s][k] = u;
          const float ax = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
          const float ay = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
          const float az = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
          const float aw = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
          for (int32_t qi = 0; qi < 4; ++qi) {
            const float4 b = q_reg[qi][k];
            dot[qi] = fmaf(ax, b.x, fmaf(ay, b.y, fmaf(az, b.z, fmaf(aw, b.w, dot[qi]))));
          }
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < 4; ++qi) {
        const float wd = vqco_detail::warp_sum32(dot[qi]);
        if (lane == 0) smem[s][qi][wave] = wd;
      }
    }
  }
  vqco_detail::lds_wg_barrier();

  if (wave < 4) {
    for (int32_t s = 0; s < n_src; ++s) {
      const float tot = vqco_detail::warp_sum32((lane < 8) ? smem[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
    if (lane == 0) {
      float mx = logits[wave][0];
      for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[wave][s]);
      float sum = 0.0f;
      for (int32_t s = 0; s < n_src; ++s) {
        logits[wave][s] = __expf(logits[wave][s] - mx);
        sum += logits[wave][s];
      }
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (int32_t s = 0; s < n_src; ++s) logits[wave][s] *= inv;
    }
  }
  vqco_detail::lds_wg_barrier();

#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 acc[4]{};
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        if (s < n_src) {
          const uint2 u = b_reg[s][k];
          const float vx = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
          const float vy = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
          const float vz = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
          const float vw = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
          for (int32_t qi = 0; qi < 4; ++qi) {
            const float w = logits[qi][s];
            acc[qi].x = fmaf(w, vx, acc[qi].x);
            acc[qi].y = fmaf(w, vy, acc[qi].y);
            acc[qi].z = fmaf(w, vz, acc[qi].z);
            acc[qi].w = fmaf(w, vw, acc[qi].w);
          }
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < 4; ++qi) {
        uint16_t* ybf = out_bf16 +
                        (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                            static_cast<size_t>(D);
        reinterpret_cast<uint2*>(ybf)[j] = make_uint2(
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(acc[qi].x)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(acc[qi].y)) << 16u),
            static_cast<uint32_t>(vqco_detail::f32_to_bf16(acc[qi].z)) |
                (static_cast<uint32_t>(vqco_detail::f32_to_bf16(acc[qi].w)) << 16u));
      }
    }
  }
}

// Fused Pass-1 (has_msgs) SWA AttnRes(NQ=1) + MessageGate Q/K/V Shared-Cur Down-Proj WMMA.
// Replaces k_engine_attnres_depth_mix_cur_bf16_lds<1> + k_engine_msggate_qkv_shared_cur_64_bf16_wmma:
// computes AttnRes over cur_hidden + completed_blocks, writes ar_out_bf16[0] (for up_combine),
// and runs 3-slab WMMA down-projection directly from LDS without re-reading ar_out_bf16!
// Grid: (1, ceil(M/32), 1), Block: 256 (30,976 B LDS < 32 KiB -> 2 WGs/CU).
// Requires rank == 64, (D & 63) == 0, n_blocks in 1..15.
__global__ void __launch_bounds__(256, 2) k_vellum_attnres_msggate_qkv_shared_cur_wmma(
    AttnResPtrs16 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ query,  // [D]
    AttnResMsgGateSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;
  if (rank != 64 || (D & 63) != 0 || n_blocks <= 0 || n_blocks > 15) return;

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];       //  4,096 B
      alignas(16) uint16_t sW[3][kBn][kBk];    // 24,576 B
    } gemm;
    struct {
      alignas(16) float sBlkDot[kBm][16];      //  2,048 B (Pass 1)
    } pass1;
  } sm;
  __shared__ alignas(16) float sArW[kBm][16];  //  2,048 B
  __shared__ alignas(16) float sInvH[kBm];     //    128 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 16;   // 0 or 16
  const int32_t wn = (wave & 3) * 16;    // 0, 16, 32, 48
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;        // 0..31 (8 threads per row)
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const int32_t gm = tile_m + ld_r0;
  const size_t w_stride = static_cast<size_t>(2 * D);

  // Pass 1: Compute AttnRes dot products across D (zero inner barriers; 8-thread warp shuffle/row).
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    const float4 q0 = *reinterpret_cast<const float4*>(query + k0 + ld_c);
    const float4 q1 = *reinterpret_cast<const float4*>(query + k0 + ld_c + 4);
    if (gm < M) {
      const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
      const float4 a0 = *reinterpret_cast<const float4*>(cur_hidden + off);
      const float4 a1 = *reinterpret_cast<const float4*>(cur_hidden + off + 4);
      cur_ss = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, cur_ss))));
      cur_ss = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, cur_ss))));
      cur_dot = fmaf(a0.x, q0.x, fmaf(a0.y, q0.y, fmaf(a0.z, q0.z, fmaf(a0.w, q0.w, cur_dot))));
      cur_dot = fmaf(a1.x, q1.x, fmaf(a1.y, q1.y, fmaf(a1.z, q1.z, fmaf(a1.w, q1.w, cur_dot))));
      for (int32_t s = 0; s < n_blocks; ++s) {
        const uint4 u = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + off);
        float bd = 0.0f;
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)), q0.x, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)), q0.y, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)), q0.z, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)), q0.w, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu)), q1.x, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z >> 16u)), q1.y, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu)), q1.z, bd);
        bd = fmaf(vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w >> 16u)), q1.w, bd);
        bd = vqco_detail::row_sum8(bd);
        if ((tid & 7) == 0) {
          sm.pass1.sBlkDot[ld_r0][s] = (k0 == 0) ? bd : (sm.pass1.sBlkDot[ld_r0][s] + bd);
        }
      }
    }
  }
  cur_ss = vqco_detail::row_sum8(cur_ss);
  cur_dot = vqco_detail::row_sum8(cur_dot);
  if ((tid & 7) == 0 && gm < M) {
    const float scale = rsqrtf(static_cast<float>(D));
    const float cur_inv = rsqrtf(cur_ss / static_cast<float>(D) + eps);
    float mx = cur_dot * cur_inv * scale;
    sArW[ld_r0][n_blocks] = mx;
    for (int32_t s = 0; s < n_blocks; ++s) {
      const float v = sm.pass1.sBlkDot[ld_r0][s] * scale;
      sArW[ld_r0][s] = v;
      mx = fmaxf(mx, v);
    }
    float sum = 0.0f;
    const int32_t n_src = n_blocks + 1;
    for (int32_t s = 0; s < n_src; ++s) {
      const float e = __expf(sArW[ld_r0][s] - mx);
      sArW[ld_r0][s] = e;
      sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_blocks; ++s) sArW[ld_r0][s] *= inv;
    sArW[ld_r0][n_blocks] = (sArW[ld_r0][n_blocks] * inv) * cur_inv;
  }
  vqco_detail::lds_wg_barrier();

  // Pass 2: Combine AttnRes -> write ar_out_bf16[0] + stage sX + run 3-slab WMMA down-proj.
  vqco_detail::f32_vec8_t acc_h[3]{};
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc_h[si][i] = 0.0f;
  }
  float ss_h = 0.0f;
  uint16_t* __restrict__ ar_out = slabs.ar_out_bf16[0];

  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    if (gm < M) {
      const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
      const float4 a0 = *reinterpret_cast<const float4*>(cur_hidden + off);
      const float4 a1 = *reinterpret_cast<const float4*>(cur_hidden + off + 4);
      const float wc = sArW[ld_r0][n_blocks];
      float4 v0 = make_float4(a0.x * wc, a0.y * wc, a0.z * wc, a0.w * wc);
      float4 v1 = make_float4(a1.x * wc, a1.y * wc, a1.z * wc, a1.w * wc);
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float ws = sArW[ld_r0][s];
        const uint4 u = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + off);
        v0.x = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)), v0.x);
        v0.y = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)), v0.y);
        v0.z = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)), v0.z);
        v0.w = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)), v0.w);
        v1.x = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu)), v1.x);
        v1.y = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z >> 16u)), v1.y);
        v1.z = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu)), v1.z);
        v1.w = fmaf(ws, vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w >> 16u)), v1.w);
      }
      xv = vqco_detail::pack8_bf16(v0, v1);
      if (ar_out) *reinterpret_cast<uint4*>(ar_out + off) = xv;
      vqco_detail::acc_ss_bf16(xv, ss_h);
    }
    *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0][swz0]) = xv;
#pragma unroll
    for (int32_t si = 0; si < 3; ++si) {
      const uint16_t* w_base = slabs.w_down[si];
      *reinterpret_cast<uint4*>(&sm.gemm.sW[si][ld_r0][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0) * w_stride + ld_c + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[si][ld_r0 + 32][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0 + 32) * w_stride + ld_c + k0);
    }
    vqco_detail::lds_wg_barrier();
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const vqco_detail::bf16_vec16_t fa = vqco_detail::ld16_2x8(
          &sm.gemm.sX[wm + row_in_16][ks0], &sm.gemm.sX[wm + row_in_16][ks1]);
#pragma unroll
      for (int32_t si = 0; si < 3; ++si) {
        const vqco_detail::bf16_vec16_t fb = vqco_detail::ld16_2x8(
            &sm.gemm.sW[si][wn + row_in_16][ks0], &sm.gemm.sW[si][wn + row_in_16][ks1]);
        acc_h[si] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc_h[si]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    vqco_detail::lds_wg_barrier();
  }

  ss_h = vqco_detail::row_sum8(ss_h);
  if ((tid & 7) == 0) {
    sInvH[ld_r0] = rsqrtf(ss_h / static_cast<float>(D) + eps);
  }
  vqco_detail::lds_wg_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = wn + col;
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
    float* z_out = slabs.z_out[si];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t lm = wm + i * 2 + half_off;
      const int32_t gm_out = tile_m + lm;
      if (gm_out < M) {
        z_out[static_cast<size_t>(gm_out) * 64u + gn] = acc_h[si][i] * sInvH[lm];
      }
    }
  }
}

// Fused Pass-1 (has_msgs) AttnRes(kNq=1 FFN or kNq=3 Global) + Full MessageGate Norm+Down WMMA.
// Replaces k_engine_attnres_depth_mix_cur_bf16_lds<kNq> + k_engine_msggate_qkv_norm_down_wmma:
// computes AttnRes, writes ar_out_bf16[0..kNq-1] (for up_combine), runs h_cur down-proj directly
// from LDS, then runs h_msg down-proj in the same kernel -> writes final z_out[0..kNq-1]!
// Grid: (1, ceil(M/32), 1), Block: 256.
// LDS: kNq=1 -> 14,464 B (3-4 WGs/CU); kNq=3 -> 27,008 B (2 WGs/CU).
// Requires rank == 64, (D & 63) == 0, n_blocks in 1..15.
template <int32_t kNq>
__global__ void __launch_bounds__(256, 2) k_vellum_attnres_msggate_norm_down_wmma(
    AttnResPtrs16 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ queries,  // [kNq, D]
    AttnResMsgGateSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  static_assert(kNq == 1 || kNq == 3, "kNq must be 1 or 3");
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;
  if (rank != 64 || (D & 63) != 0 || n_blocks <= 0 || n_blocks > 15) return;

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_m >= M) return;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kNq][kBm][kBk];  // kNq=1: 4KB, kNq=3: 12KB
      alignas(16) uint16_t sW[kBn][kBk];       // 8KB
    } gemm;
    struct {
      alignas(16) float sBlkDot[kNq][kBm][16]; // kNq=1: 2KB, kNq=3: 6KB (Pass 1)
    } pass1;
  } sm;
  __shared__ alignas(16) float sArW[kNq][kBm][16];
  __shared__ alignas(16) float sInv[kBm];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 16;
  const int32_t wn = (wave & 3) * 16;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;        // 0..31
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const int32_t gm = tile_m + ld_r0;
  const size_t w_stride = static_cast<size_t>(2 * D);

  // Pass 1: AttnRes dot products over D for all kNq queries in one pass.
  float cur_ss = 0.0f;
  float cur_dot[kNq]{};
  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    float4 q0[kNq], q1[kNq];
#pragma unroll
    for (int32_t qi = 0; qi < kNq; ++qi) {
      const size_t qoff = static_cast<size_t>(qi) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
      q0[qi] = *reinterpret_cast<const float4*>(queries + qoff);
      q1[qi] = *reinterpret_cast<const float4*>(queries + qoff + 4);
    }
    if (gm < M) {
      const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
      const float4 a0 = *reinterpret_cast<const float4*>(cur_hidden + off);
      const float4 a1 = *reinterpret_cast<const float4*>(cur_hidden + off + 4);
      cur_ss = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, cur_ss))));
      cur_ss = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < kNq; ++qi) {
        cur_dot[qi] = fmaf(a0.x, q0[qi].x, fmaf(a0.y, q0[qi].y, fmaf(a0.z, q0[qi].z, fmaf(a0.w, q0[qi].w, cur_dot[qi]))));
        cur_dot[qi] = fmaf(a1.x, q1[qi].x, fmaf(a1.y, q1[qi].y, fmaf(a1.z, q1[qi].z, fmaf(a1.w, q1[qi].w, cur_dot[qi]))));
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const uint4 u = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + off);
        const float v0 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float v1 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float v2 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float v3 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
        const float v4 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
        const float v5 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
        const float v6 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
        const float v7 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < kNq; ++qi) {
          float bd = 0.0f;
          bd = fmaf(v0, q0[qi].x, fmaf(v1, q0[qi].y, fmaf(v2, q0[qi].z, fmaf(v3, q0[qi].w, bd))));
          bd = fmaf(v4, q1[qi].x, fmaf(v5, q1[qi].y, fmaf(v6, q1[qi].z, fmaf(v7, q1[qi].w, bd))));
          bd = vqco_detail::row_sum8(bd);
          if ((tid & 7) == 0) {
            sm.pass1.sBlkDot[qi][ld_r0][s] =
                (k0 == 0) ? bd : (sm.pass1.sBlkDot[qi][ld_r0][s] + bd);
          }
        }
      }
    }
  }
  cur_ss = vqco_detail::row_sum8(cur_ss);
#pragma unroll
  for (int32_t qi = 0; qi < kNq; ++qi) {
    cur_dot[qi] = vqco_detail::row_sum8(cur_dot[qi]);
  }
  if ((tid & 7) == 0 && gm < M) {
    const float scale = rsqrtf(static_cast<float>(D));
    const float cur_inv = rsqrtf(cur_ss / static_cast<float>(D) + eps);
    const int32_t n_src = n_blocks + 1;
#pragma unroll
    for (int32_t qi = 0; qi < kNq; ++qi) {
      float mx = cur_dot[qi] * cur_inv * scale;
      sArW[qi][ld_r0][n_blocks] = mx;
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float v = sm.pass1.sBlkDot[qi][ld_r0][s] * scale;
        sArW[qi][ld_r0][s] = v;
        mx = fmaxf(mx, v);
      }
      float sum = 0.0f;
      for (int32_t s = 0; s < n_src; ++s) {
        const float e = __expf(sArW[qi][ld_r0][s] - mx);
        sArW[qi][ld_r0][s] = e;
        sum += e;
      }
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (int32_t s = 0; s < n_blocks; ++s) sArW[qi][ld_r0][s] *= inv;
      sArW[qi][ld_r0][n_blocks] = (sArW[qi][ld_r0][n_blocks] * inv) * cur_inv;
    }
  }
  vqco_detail::lds_wg_barrier();

  // Pass 2: Combine AttnRes -> write ar_out_bf16[0..kNq-1] + run h_cur WMMA down-proj.
  vqco_detail::f32_vec8_t acc_h[kNq]{};
  float ss_h[kNq]{};
#pragma unroll
  for (int32_t qi = 0; qi < kNq; ++qi) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_h[qi][i] = 0.0f;
    }
  }

  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    uint4 xv[kNq]{};
    if (gm < M) {
      const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
      const float4 a0 = *reinterpret_cast<const float4*>(cur_hidden + off);
      const float4 a1 = *reinterpret_cast<const float4*>(cur_hidden + off + 4);
      float4 v0[kNq], v1[kNq];
#pragma unroll
      for (int32_t qi = 0; qi < kNq; ++qi) {
        const float wc = sArW[qi][ld_r0][n_blocks];
        v0[qi] = make_float4(a0.x * wc, a0.y * wc, a0.z * wc, a0.w * wc);
        v1[qi] = make_float4(a1.x * wc, a1.y * wc, a1.z * wc, a1.w * wc);
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const uint4 u = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + off);
        const float b0 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float b1 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float b2 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float b3 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
        const float b4 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
        const float b5 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
        const float b6 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
        const float b7 = vqco_detail::bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < kNq; ++qi) {
          const float ws = sArW[qi][ld_r0][s];
          v0[qi].x = fmaf(ws, b0, v0[qi].x);
          v0[qi].y = fmaf(ws, b1, v0[qi].y);
          v0[qi].z = fmaf(ws, b2, v0[qi].z);
          v0[qi].w = fmaf(ws, b3, v0[qi].w);
          v1[qi].x = fmaf(ws, b4, v1[qi].x);
          v1[qi].y = fmaf(ws, b5, v1[qi].y);
          v1[qi].z = fmaf(ws, b6, v1[qi].z);
          v1[qi].w = fmaf(ws, b7, v1[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < kNq; ++qi) {
        xv[qi] = vqco_detail::pack8_bf16(v0[qi], v1[qi]);
        if (slabs.ar_out_bf16[qi]) *reinterpret_cast<uint4*>(slabs.ar_out_bf16[qi] + off) = xv[qi];
        vqco_detail::acc_ss_bf16(xv[qi], ss_h[qi]);
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < kNq; ++qi) {
      *reinterpret_cast<uint4*>(&sm.gemm.sX[qi][ld_r0][swz0]) = xv[qi];
    }
    vqco_detail::lds_wg_barrier();
#pragma unroll
    for (int32_t si = 0; si < kNq; ++si) {
      const uint16_t* w_base = slabs.w_down[si];
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0) * w_stride + ld_c + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 32][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0 + 32) * w_stride + ld_c + k0);
      vqco_detail::lds_wg_barrier();
#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const vqco_detail::bf16_vec16_t fa = vqco_detail::ld16_2x8(
            &sm.gemm.sX[si][wm + row_in_16][ks0], &sm.gemm.sX[si][wm + row_in_16][ks1]);
        const vqco_detail::bf16_vec16_t fb = vqco_detail::ld16_2x8(
            &sm.gemm.sW[wn + row_in_16][ks0], &sm.gemm.sW[wn + row_in_16][ks1]);
        acc_h[si] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc_h[si]);
      }
      vqco_detail::lds_wg_barrier();
    }
  }

  const float inv_d = 1.0f / static_cast<float>(D);
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = wn + col;

#pragma unroll
  for (int32_t si = 0; si < kNq; ++si) {
    ss_h[si] = vqco_detail::row_sum8(ss_h[si]);
    if ((tid & 7) == 0) {
      sInv[ld_r0] = rsqrtf(ss_h[si] * inv_d + eps);
    }
    vqco_detail::lds_wg_barrier();
    float* z_out = slabs.z_out[si];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t lm = wm + i * 2 + half_off;
      const int32_t gm_out = tile_m + lm;
      if (gm_out < M) {
        z_out[static_cast<size_t>(gm_out) * 64u + gn] = acc_h[si][i] * sInv[lm];
      }
    }
    vqco_detail::lds_wg_barrier();
  }

  // Pass 3: h_msg down-projection sequentially across kNq slabs (low VGPR footprint).
#pragma unroll 1
  for (int32_t si = 0; si < kNq; ++si) {
    vqco_detail::f32_vec8_t acc_m{};
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc_m[i] = 0.0f;
    float ss_m = 0.0f;
    const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
    const float* __restrict__ h_msg = slabs.h_msg[si];
    const uint16_t* __restrict__ w_base = slabs.w_down[si];
    for (int32_t k0 = 0; k0 < D; k0 += kBk) {
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(k0 + ld_c);
        if (h_msg_bf16) {
          xv = *reinterpret_cast<const uint4*>(h_msg_bf16 + off);
          vqco_detail::acc_ss_bf16(xv, ss_m);
        } else {
          const float4 a0 = *reinterpret_cast<const float4*>(h_msg + off);
          const float4 a1 = *reinterpret_cast<const float4*>(h_msg + off + 4);
          ss_m = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss_m))));
          ss_m = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss_m))));
          xv = vqco_detail::pack8_bf16(a0, a1);
        }
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sX[0][ld_r0][swz0]) = xv;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0) * w_stride + static_cast<size_t>(D) + ld_c + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 32][swz0]) =
          *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0 + 32) * w_stride + static_cast<size_t>(D) + ld_c + k0);
      vqco_detail::lds_wg_barrier();
#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const vqco_detail::bf16_vec16_t fa = vqco_detail::ld16_2x8(
            &sm.gemm.sX[0][wm + row_in_16][ks0], &sm.gemm.sX[0][wm + row_in_16][ks1]);
        const vqco_detail::bf16_vec16_t fb = vqco_detail::ld16_2x8(
            &sm.gemm.sW[wn + row_in_16][ks0], &sm.gemm.sW[wn + row_in_16][ks1]);
        acc_m = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc_m);
      }
      vqco_detail::lds_wg_barrier();
    }
    ss_m = vqco_detail::row_sum8(ss_m);
    if ((tid & 7) == 0) {
      sInv[ld_r0] = rsqrtf(ss_m * inv_d + eps);
    }
    vqco_detail::lds_wg_barrier();
    float* z_out = slabs.z_out[si];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t lm = wm + i * 2 + half_off;
      const int32_t gm_out = tile_m + lm;
      if (gm_out < M) {
        const size_t idx = static_cast<size_t>(gm_out) * 64u + gn;
        z_out[idx] = z_out[idx] + acc_m[i] * sInv[lm];
      }
    }
    vqco_detail::lds_wg_barrier();
  }
}

}  // namespace engine_hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel
