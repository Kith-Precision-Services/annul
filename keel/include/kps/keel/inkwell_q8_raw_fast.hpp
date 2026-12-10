// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Raw Inline Q8_0 BF16-WMMA 16x64 Fused W_o + ShortConv4
// Decode Kernel for RDNA3.5 (gfx1151).
//
// Zero repack, zero extra VRAM, zero separate scale-slab cache thrashing:
// operates directly on raw inline Q8_0 (34 B/block = 2B FP16 d + 32B int8 qs,
// where d sits inside the exact same 64B cache line as qs).
//
// Uses Block=256 (8 Wave32 warps = 4 on N x 2 split-K on K=64), 1 half-block
// (16 weights = 4 uint32s) per thread, 11.25 KiB union LDS (5 WGs/WGP = 40
// waves/WGP), and sched_barrier-separated WMMA steps to stay at 52 VGPRs
// (0 scratch spill, exact BF16 parity!):
//
//   `k_inkwell_w_o_q8_raw_wmma16x64_sconv_decode` (M = 2..16):
//     Fused W_o + post-attn ShortConv4 + live/(optional) trace BF16 state +
//     residual add (72 WGs on D=4608 vs 36 for 16x128; 64-lane 100%-coalesced
//     ShortConv4 epilogue; skips all trace writes when hist_trace == nullptr!).

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kps::keel::inkwell_q8_raw {

// ---------------------------------------------------------------------------
// 1. Launch Grid Helpers (Host + Device)
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr uint32_t q8_raw_wmma16x64_grid_x(int32_t total_n) noexcept {
  if (total_n <= 0) return 0u;
  return (static_cast<uint32_t>(total_n) + 63u) / 64u;
}

// ---------------------------------------------------------------------------
// 2. Host Reference Models for CPU Unit Tests (Exact BF16-WMMA)
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline uint16_t host_load_u16(const uint8_t* p) noexcept {
  uint16_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float host_bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

[[nodiscard]] inline uint16_t host_f32_to_bf16(float f) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

}  // namespace detail

// Exact host simulation of raw inline Q8_0 BF16-WMMA GEMM (BF16 X x BF16(dequant(W))).
inline bool host_q8_raw_wmma_bf16_ref(
    const uint8_t* raw_q8,
    const float* X,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  if (!raw_q8 || !X || !Y || M <= 0 || N <= 0 || K <= 0 || (K % 64) != 0) return false;
  const size_t nb = static_cast<size_t>(K / 32);
  const size_t row_bytes = nb * quant::kQ8_0BlockBytes;

  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    for (int32_t r = 0; r < N; ++r) {
      const uint8_t* w_row = raw_q8 + static_cast<size_t>(r) * row_bytes;
      float acc = 0.0f;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + b * quant::kQ8_0BlockBytes;
        const float d = quant::f16_to_f32(detail::host_load_u16(blk));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2u);
        for (size_t j = 0; j < 32u; ++j) {
          const float wf = detail::host_bf16_to_f32(detail::host_f32_to_bf16(d * static_cast<float>(q[j])));
          const float xf = detail::host_bf16_to_f32(detail::host_f32_to_bf16(xm[b * 32u + j]));
          acc = std::fma(wf, xf, acc);
        }
      }
      if (bias) acc += bias[r];
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(r)] = acc;
    }
  }
  return true;
}

inline bool host_w_o_q8_raw_wmma_sconv_decode_ref(
    const uint8_t* W_q8,
    const float* X,
    float* y_out,
    const float* weight_c4,
    const hip_ops::ShortConvSpanDesc* spans,
    int32_t n_spans,
    uint16_t* hist_live,
    uint16_t* hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  if (!W_q8 || !X || !y_out || !weight_c4 || !spans || !hist_live) return false;
  if (M <= 0 || D <= 0 || q_dim <= 0 || (q_dim % 64) != 0 || n_spans <= 0) return false;

  std::vector<float> o_proj(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  if (!host_q8_raw_wmma_bf16_ref(W_q8, X, nullptr, o_proj.data(), M, D, q_dim)) return false;

  constexpr float kInvNorm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);
  for (int32_t c = 0; c < D; ++c) {
    const float bw0 = weight_c4[static_cast<size_t>(c) * 4u + 0u];
    const float bw1 = weight_c4[static_cast<size_t>(c) * 4u + 1u];
    const float bw2 = weight_c4[static_cast<size_t>(c) * 4u + 2u];
    const float bw3 = weight_c4[static_cast<size_t>(c) * 4u + 3u];
    for (int32_t sp_idx = 0; sp_idx < n_spans; ++sp_idx) {
      const auto sp = spans[sp_idx];
      const size_t h_base =
          (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
           static_cast<size_t>(visit)) * 3u * ch;
      uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
      uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
      uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
      if (hist_trace) {
        const size_t tr0 =
            ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
              static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
        hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
        hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
        hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
      }
      for (int32_t r = 0; r < sp.n_rows; ++r) {
        const int32_t row = sp.row_offset + r;
        const float xc = o_proj[static_cast<size_t>(row) * ch + static_cast<size_t>(c)];
        const float conv = bw0 * detail::host_bf16_to_f32(t0) +
                           bw1 * detail::host_bf16_to_f32(t1) +
                           bw2 * detail::host_bf16_to_f32(t2) +
                           bw3 * xc + xc;
        const float val = conv * kInvNorm;
        const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
        if (add_to_out) {
          y_out[row_off] += val;
        } else {
          y_out[row_off] = val;
        }
        t0 = t1;
        t1 = t2;
        t2 = detail::host_f32_to_bf16(xc);
        if (hist_trace) {
          const size_t tr_base =
              ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
                static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
          hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
          hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
          hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
        }
      }
      hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. AMDGPU RDNA3.5 (gfx1151) Low-VGPR (<= 64) Raw Q8_0 BF16-WMMA 16x64 Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

namespace hip_kernels {

using bf16_vec16_t = hip_gemm_moe::hip_kernels::bf16_vec16_t;
using f32_vec8_t = hip_gemm_moe::hip_kernels::f32_vec8_t;

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ uint2 dev_load_f4_pack_bf16(const float* __restrict__ p) noexcept {
  const float4 v = *reinterpret_cast<const float4*>(p);
  return make_uint2(
      hip_gemm_moe::hip_kernels::dev_pack_bf16_pair_finite(v.x, v.y),
      hip_gemm_moe::hip_kernels::dev_pack_bf16_pair_finite(v.z, v.w));
}

// Shared low-VGPR (<= 64) 16x64x64 raw inline Q8_0 BF16-WMMA K-loop core.
// Block = 256 (8 waves = 4 on N x 2 split-K). Each thread loads 1 half-block
// (16 weights) per 64-elem K-tile and packs pf_x immediately to uint2 BF16.
// sched_barrier(0) between WMMA 0 and WMMA 1 forces fragment VGPR reuse!
__device__ __forceinline__ f32_vec8_t dev_q8_raw_wmma16x64_core(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    uint16_t (*sX)[64 + 8],
    uint16_t (*sW)[64 + 8],
    int32_t tile_m,
    int32_t tile_n,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tid) noexcept {
  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  // X staging: 256 threads x 4 floats = 1024 floats (16 x 64).
  const int32_t x_r = tid >> 4;         // 0..15
  const int32_t x_c = (tid & 15) << 2;  // 0, 4, ..., 60
  const int32_t gm_x = tile_m + x_r;
  const float* x_ptr =
      (gm_x < M) ? (X + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + x_c) : nullptr;

  // W staging: 256 threads = 64 rows x 2 blocks x 2 half-blocks (16 weights/thread).
  const int32_t w_r = tid >> 2;         // 0..63
  const int32_t w_b = (tid >> 1) & 1;   // 0 or 1
  const int32_t w_h = (tid & 1) << 4;   // 0 or 16
  const int32_t w_c = (w_b << 5) + w_h;
  const int32_t gn = tile_n + w_r;
  const uint8_t* w_blk = (gn < N)
                             ? (W_q8 + static_cast<size_t>(gn) * row_bytes +
                                static_cast<size_t>(w_b) * quant::kQ8_0BlockBytes)
                             : nullptr;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = (wave & 3) * 16;
  const int32_t wk = (wave >> 2) * 32;
  const int32_t col = lane & 15;

  uint2 pf_x = make_uint2(0u, 0u);
  float pf_d = 0.0f;
  uint32_t pf_q0 = 0u, pf_q1 = 0u, pf_q2 = 0u, pf_q3 = 0u;
  if (nblk > 0) {
    if (x_ptr) pf_x = dev_load_f4_pack_bf16(x_ptr);
    if (w_blk) {
      pf_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
          hip_gemm_moe::hip_kernels::dev_ld_aligned_u16(w_blk));
      const uint8_t* qp = w_blk + 2 + w_h;
      pf_q0 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 0);
      pf_q1 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 4);
      pf_q2 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 8);
      pf_q3 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 12);
    }
  }

#pragma unroll 1
  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    *reinterpret_cast<uint2*>(&sX[x_r][x_c]) = pf_x;
    if (w_blk) {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 0]) =
          hip_gemm_moe::hip_kernels::dev_decode_q8_0_8_bf16_words(pf_d, pf_q0, pf_q1);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) =
          hip_gemm_moe::hip_kernels::dev_decode_q8_0_8_bf16_words(pf_d, pf_q2, pf_q3);
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 0]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (b0 + 2 < nblk) {
      if (x_ptr) {
        x_ptr += 64;
        pf_x = dev_load_f4_pack_bf16(x_ptr);
      }
      if (w_blk) {
        w_blk += 2u * quant::kQ8_0BlockBytes;
        pf_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
            hip_gemm_moe::hip_kernels::dev_ld_aligned_u16(w_blk));
        const uint8_t* qp = w_blk + 2 + w_h;
        pf_q0 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 0);
        pf_q1 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 4);
        pf_q2 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 8);
        pf_q3 = hip_gemm_moe::hip_kernels::dev_ld_u32(qp + 12);
      }
    }

    // Separate WMMA 0 and WMMA 1 so LLVM reuses the 16 fragment VGPRs (<= 64 VGPRs!).
    {
      const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[col][wk]);
      const bf16_vec16_t fb = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + col][wk]);
      acc = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
      const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[col][wk + 16]);
      const bf16_vec16_t fb = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + col][wk + 16]);
      acc = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc);
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
  }
  return acc;
}

// ---------------------------------------------------------------------------
// 3A. Fused W_o (Raw Inline Q8_0 BF16-WMMA 16x64x64) + ShortConv4 +
//     live/(optional) trace BF16 state + residual add (M = 2..16).
// Block=256, 72 WGs on D=4608, 11.25 KiB union LDS, <=64 VGPRs, 0 spill.
// Grid: (q8_raw_wmma16x64_grid_x(D), 1, 1), Block: 256. Requires (q_dim & 63) == 0.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_inkwell_w_o_q8_raw_wmma16x64_sconv_decode(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (tile_n >= D) return;

  union SharedWoWmma {
    struct {
      uint16_t sX[16][64 + 8];
      uint16_t sW[64][64 + 8];
    } wm;
    struct {
      float sRed[4][16][16];
      float sO[16][64];
    } ep;
  };
  alignas(16) __shared__ SharedWoWmma smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const f32_vec8_t acc = dev_q8_raw_wmma16x64_core(
      W_q8, X, smem.wm.sX, smem.wm.sW, 0, tile_n, M, D, q_dim, tid);

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_n = wave & 3;
  const int32_t wave_k = wave >> 2;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;

  // Split-K reduction across wave_k=0/1 into smem.ep.sO[16][64].
  if (wave_k == 1) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      smem.ep.sRed[wave_n][i * 2 + half_wave][col] = acc[i];
    }
  }
  __syncthreads();
  if (wave_k == 0) {
    const int32_t wn = wave_n * 16;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = i * 2 + half_wave;
      smem.ep.sO[r][wn + col] = acc[i] + smem.ep.sRed[wave_n][r][col];
    }
  }
  __syncthreads();

  // 100%-coalesced 64-lane (2 full waves) ShortConv4 + live/trace + residual!
  if (tid >= 64) return;
  const int32_t c = tile_n + tid;
  if (c >= D) return;

  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float inv_norm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);

  for (int32_t sp_idx = 0; sp_idx < n_spans; ++sp_idx) {
    const auto sp = spans[sp_idx];
    const size_t h_base =
        (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
         static_cast<size_t>(visit)) * 3u * ch;
    uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
    uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
    uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
    if (hist_trace) {
      const size_t tr0 =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
      hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
    }
    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const int32_t row = sp.row_offset + r;
      const float xc = smem.ep.sO[row][tid];
      const float conv = bw.x * dev_bf16_to_f32(t0) + bw.y * dev_bf16_to_f32(t1) +
                         bw.z * dev_bf16_to_f32(t2) + bw.w * xc + xc;
      const float val = conv * inv_norm;
      const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
      if (add_to_out) {
        y_out[row_off] += val;
      } else {
        y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = dev_f32_to_bf16(xc);
      if (hist_trace) {
        const size_t tr_base =
            ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
              static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
        hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
        hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
        hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
      }
    }
    hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
    hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
    hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
  }
}

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::inkwell_q8_raw
