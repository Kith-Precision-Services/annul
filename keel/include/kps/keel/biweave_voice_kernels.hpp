// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Single-Source GPU Kernels for Biweave Voice
// (Qwen3-TTS-12Hz-1.7B Talker 28L + Code Predictor 5L + 12.5 Hz Streaming Codec Decoder).
//
// Compiled offline into:
//   - NVIDIA Ampere (`sm_86`) CUBIN via `keel/src/catalyst_biweave_voice_kernels.cu`
//   - AMD RDNA3.5/4 (`gfx1151`/`gfx1201`, Wave32) HSACO via `keel/src/catalyst_biweave_voice_kernels.hip`
//
// Zero libcudart / libcublas / hip runtime host linkage; pure Driver API / AQL dispatch.

#pragma once

#include <cmath>
#include <cstdint>

namespace kps::keel::biweave_voice_kernels {

__device__ __forceinline__ uint16_t voice_ld_u16(const uint8_t* p) noexcept {
  return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float voice_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ float voice_f16_to_f32(uint16_t h) noexcept {
#if defined(__CUDACC__)
  return __half2float(__ushort_as_half(h));
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (e << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13u);
  } else {
    bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float voice_wave_sum(float v) noexcept {
#if defined(__CUDACC__)
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
#endif
  return v;
}

__device__ __forceinline__ float voice_wave_bcast0(float v) noexcept {
#if defined(__CUDACC__)
  return __shfl_sync(0xffffffffu, v, 0);
#else
  return __shfl(v, 0, 32);
#endif
}

__device__ __forceinline__ float voice_silu(float x) noexcept {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float voice_gelu_erf(float x) noexcept {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// ---------------------------------------------------------------------------
// 1a. Fast M=1 Q8_0 GEMV: 2 output rows per warp (8 rows/block), 4 blocks/iter
//     (8 lanes/block x 4 elements/lane = float4 X load shared across 2 rows!).
//     Grid: (ceil(N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_q8_gemv_m1_f32(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 8 + warp * 2;
  if (n0 >= N || (K & 31) != 0) return;
  const bool has_n1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * 34u;
  const uint8_t* w0 = W_q8 + static_cast<size_t>(n0) * row_bytes;
  const uint8_t* w1 = has_n1 ? (w0 + row_bytes) : w0;

  const int32_t b_idx = lane >> 3;         // 0..3 (which block in group of 4)
  const int32_t q_off = (lane & 7) << 2;   // 0, 4, 8, ..., 28

  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll 2
  for (int32_t blk = b_idx; blk < nblk; blk += 4) {
    const float4 xv = *reinterpret_cast<const float4*>(X + (blk << 5) + q_off);
    const size_t boff = static_cast<size_t>(blk) * 34u;

    const uint8_t* bp0 = w0 + boff;
    const float d0 = voice_f16_to_f32(voice_ld_u16(bp0));
    const uint16_t* qp0 = reinterpret_cast<const uint16_t*>(bp0 + 2u + q_off);
    const uint16_t q0a = qp0[0];
    const uint16_t q0b = qp0[1];
    float p0 = static_cast<float>(static_cast<int8_t>(q0a & 0xffu)) * xv.x;
    p0 = fmaf(static_cast<float>(static_cast<int8_t>(q0a >> 8u)), xv.y, p0);
    p0 = fmaf(static_cast<float>(static_cast<int8_t>(q0b & 0xffu)), xv.z, p0);
    p0 = fmaf(static_cast<float>(static_cast<int8_t>(q0b >> 8u)), xv.w, p0);
    acc0 = fmaf(d0, p0, acc0);

    if (has_n1) {
      const uint8_t* bp1 = w1 + boff;
      const float d1 = voice_f16_to_f32(voice_ld_u16(bp1));
      const uint16_t* qp1 = reinterpret_cast<const uint16_t*>(bp1 + 2u + q_off);
      const uint16_t q1a = qp1[0];
      const uint16_t q1b = qp1[1];
      float p1 = static_cast<float>(static_cast<int8_t>(q1a & 0xffu)) * xv.x;
      p1 = fmaf(static_cast<float>(static_cast<int8_t>(q1a >> 8u)), xv.y, p1);
      p1 = fmaf(static_cast<float>(static_cast<int8_t>(q1b & 0xffu)), xv.z, p1);
      p1 = fmaf(static_cast<float>(static_cast<int8_t>(q1b >> 8u)), xv.w, p1);
      acc1 = fmaf(d1, p1, acc1);
    }
  }

  acc0 = voice_wave_sum(acc0);
  if (has_n1) acc1 = voice_wave_sum(acc1);

  if (lane == 0) {
    float v0 = acc0 + (bias_bf16 ? voice_bf16_to_f32(bias_bf16[n0]) : 0.0f);
    if (add_residual) v0 += Y[n0];
    Y[n0] = v0;
    if (has_n1) {
      float v1 = acc1 + (bias_bf16 ? voice_bf16_to_f32(bias_bf16[n0 + 1]) : 0.0f);
      if (add_residual) v1 += Y[n0 + 1];
      Y[n0 + 1] = v1;
    }
  }
}

// ---------------------------------------------------------------------------
// 1b. Q8_0 GEMV for M in [1, 4]: 4 blocks/iter (8 lanes/block x float4 X loads).
//     Grid: (ceil(N / 4), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_q8_gemv_f32(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (n >= N || M <= 0 || M > 4 || (K & 31) != 0) return;

  const int32_t nblk = K >> 5;
  const uint8_t* row_w = W_q8 + static_cast<size_t>(n) * static_cast<size_t>(nblk) * 34u;
  const int32_t b_idx = lane >> 3;
  const int32_t q_off = (lane & 7) << 2;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll 2
  for (int32_t blk = b_idx; blk < nblk; blk += 4) {
    const uint8_t* bp = row_w + static_cast<size_t>(blk) * 34u;
    const float d = voice_f16_to_f32(voice_ld_u16(bp));
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + q_off);
    const uint16_t qa = qp[0];
    const uint16_t qb = qp[1];
    const float w0 = static_cast<float>(static_cast<int8_t>(qa & 0xffu));
    const float w1 = static_cast<float>(static_cast<int8_t>(qa >> 8u));
    const float w2 = static_cast<float>(static_cast<int8_t>(qb & 0xffu));
    const float w3 = static_cast<float>(static_cast<int8_t>(qb >> 8u));
    const int32_t k = (blk << 5) + q_off;
    auto dot4 = [&](const float* xp) -> float {
      const float4 xv = *reinterpret_cast<const float4*>(xp);
      float s = w0 * xv.x;
      s = fmaf(w1, xv.y, s);
      s = fmaf(w2, xv.z, s);
      return fmaf(w3, xv.w, s);
    };
    acc0 = fmaf(d, dot4(X + k), acc0);
    if (M > 1) acc1 = fmaf(d, dot4(X + static_cast<size_t>(K) + k), acc1);
    if (M > 2) acc2 = fmaf(d, dot4(X + static_cast<size_t>(2 * K) + k), acc2);
    if (M > 3) acc3 = fmaf(d, dot4(X + static_cast<size_t>(3 * K) + k), acc3);
  }

  acc0 = voice_wave_sum(acc0);
  if (M > 1) acc1 = voice_wave_sum(acc1);
  if (M > 2) acc2 = voice_wave_sum(acc2);
  if (M > 3) acc3 = voice_wave_sum(acc3);

  if (lane == 0) {
    const float bv = bias_bf16 ? voice_bf16_to_f32(bias_bf16[n]) : 0.0f;
    auto store = [&](int32_t m, float v) {
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      v += bv;
      if (add_residual) v += Y[idx];
      Y[idx] = v;
    };
    store(0, acc0);
    if (M > 1) store(1, acc1);
    if (M > 2) store(2, acc2);
    if (M > 3) store(3, acc3);
  }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 Tiled 64x64x32 GEMM for M > 4 (Talker / CP prefill).
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_q8_gemm_f32(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;
  const int32_t ty = tid >> 4;
  const int32_t load_row = tid >> 2;      // 0..63
  const int32_t load_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;
  const int32_t nblk = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(nblk) * 34u;

  __shared__ float sA[64][33];
  __shared__ float sW[64][33];

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t kc = (blk << 5) + load_c;
    if (g_m < M) {
      const float* xp = X + static_cast<size_t>(g_m) * static_cast<size_t>(K) + kc;
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = xp[e];
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = 0.0f;
    }

    if (g_n < N) {
      const uint8_t* bp = W_q8 + static_cast<size_t>(g_n) * w_row_bytes +
                          static_cast<size_t>(blk) * 34u;
      const float d = voice_f16_to_f32(voice_ld_u16(bp));
      const uint8_t* qp = bp + 2u + load_c;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sW[load_row][load_c + e] = d * static_cast<float>(static_cast<int8_t>(qp[e]));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = 0.0f;
    }
    __syncthreads();

#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float a_reg[4], w_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a_reg[i] = sA[ty + i * 16][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) w_reg[j] = sW[tx + j * 16][k];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t m = tile_m + ty + i * 16;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int32_t n = tile_n + tx + j * 16;
      if (n >= N) continue;
      float v = acc[i][j];
      if (bias_bf16) v += voice_bf16_to_f32(bias_bf16[n]);
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      if (add_residual) v += Y[idx];
      Y[idx] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. BF16 GEMV for M in [1, 4]: codec_head, small_to_mtp_projection, cp lm_head.
//    Grid: (ceil(N / 4), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_bf16_gemv_f32(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (n >= N || M <= 0 || M > 4 || K <= 0) return;

  const uint16_t* row_w = W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if ((K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const uint2* row_w4 = reinterpret_cast<const uint2*>(row_w);
    for (int32_t j = lane; j < k4; j += 32) {
      const uint2 wp = row_w4[j];
      const float w0 = voice_bf16_to_f32(static_cast<uint16_t>(wp.x & 0xffffu));
      const float w1 = voice_bf16_to_f32(static_cast<uint16_t>(wp.x >> 16u));
      const float w2 = voice_bf16_to_f32(static_cast<uint16_t>(wp.y & 0xffffu));
      const float w3 = voice_bf16_to_f32(static_cast<uint16_t>(wp.y >> 16u));
      const int32_t k = j << 2;
      auto dot4 = [&](const float* xp) -> float {
        const float4 xv = *reinterpret_cast<const float4*>(xp);
        float s = w0 * xv.x;
        s = fmaf(w1, xv.y, s);
        s = fmaf(w2, xv.z, s);
        return fmaf(w3, xv.w, s);
      };
      acc0 += dot4(X + k);
      if (M > 1) acc1 += dot4(X + static_cast<size_t>(K) + k);
      if (M > 2) acc2 += dot4(X + static_cast<size_t>(2 * K) + k);
      if (M > 3) acc3 += dot4(X + static_cast<size_t>(3 * K) + k);
    }
  } else {
    for (int32_t k = lane; k < K; k += 32) {
      const float wv = voice_bf16_to_f32(row_w[k]);
      acc0 = fmaf(wv, X[k], acc0);
      if (M > 1) acc1 = fmaf(wv, X[static_cast<size_t>(K) + k], acc1);
      if (M > 2) acc2 = fmaf(wv, X[static_cast<size_t>(2 * K) + k], acc2);
      if (M > 3) acc3 = fmaf(wv, X[static_cast<size_t>(3 * K) + k], acc3);
    }
  }

  acc0 = voice_wave_sum(acc0);
  if (M > 1) acc1 = voice_wave_sum(acc1);
  if (M > 2) acc2 = voice_wave_sum(acc2);
  if (M > 3) acc3 = voice_wave_sum(acc3);

  if (lane == 0) {
    const float bv = bias_bf16 ? voice_bf16_to_f32(bias_bf16[n]) : 0.0f;
    auto store = [&](int32_t m, float v) {
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      v += bv;
      if (add_residual) v += Y[idx];
      Y[idx] = v;
    };
    store(0, acc0);
    if (M > 1) store(1, acc1);
    if (M > 2) store(2, acc2);
    if (M > 3) store(3, acc3);
  }
}

// ---------------------------------------------------------------------------
// 3b. BF16 Tiled 64x64x32 GEMM (GPU text_projection fc1/fc2, optional SiLU).
//     Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_bf16_gemm_f32(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ bias_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t act_silu) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;
  const int32_t ty = tid >> 4;
  const int32_t load_row = tid >> 2;
  const int32_t load_c = (tid & 3) << 3;
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  __shared__ float sA[64][33];
  __shared__ float sW[64][33];

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

  for (int32_t k0 = 0; k0 < K; k0 += 32) {
    const int32_t kc = k0 + load_c;
    if (g_m < M) {
      const float* xp = X + static_cast<size_t>(g_m) * static_cast<size_t>(K) + kc;
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = (kc + e < K) ? xp[e] : 0.0f;
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = 0.0f;
    }
    if (g_n < N) {
      const uint16_t* wp = W_bf16 + static_cast<size_t>(g_n) * static_cast<size_t>(K) + kc;
#pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = (kc + e < K) ? voice_bf16_to_f32(wp[e]) : 0.0f;
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = 0.0f;
    }
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float a_reg[4], w_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a_reg[i] = sA[ty + i * 16][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) w_reg[j] = sW[tx + j * 16][k];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t m = tile_m + ty + i * 16;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int32_t n = tile_n + tx + j * 16;
      if (n >= N) continue;
      float v = acc[i][j] + (bias_bf16 ? voice_bf16_to_f32(bias_bf16[n]) : 0.0f);
      if (act_silu) v = voice_silu(v);
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. F32 GEMV for M in [1, 4] (arbitrary K, optional modulo bias for ConvT).
//    Grid: (ceil(N / 4), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_f32_gemv_f32(
    const float* __restrict__ X,
    const float* __restrict__ W_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bias_mod,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (n >= N || M <= 0 || M > 4 || K <= 0) return;

  const float* row_w = W_f32 + static_cast<size_t>(n) * static_cast<size_t>(K);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int32_t k = lane; k < K; k += 32) {
    const float wv = row_w[k];
    acc0 = fmaf(wv, X[k], acc0);
    if (M > 1) acc1 = fmaf(wv, X[static_cast<size_t>(K) + k], acc1);
    if (M > 2) acc2 = fmaf(wv, X[static_cast<size_t>(2 * K) + k], acc2);
    if (M > 3) acc3 = fmaf(wv, X[static_cast<size_t>(3 * K) + k], acc3);
  }

  acc0 = voice_wave_sum(acc0);
  if (M > 1) acc1 = voice_wave_sum(acc1);
  if (M > 2) acc2 = voice_wave_sum(acc2);
  if (M > 3) acc3 = voice_wave_sum(acc3);

  if (lane == 0) {
    const float bv = bias_f32 ? bias_f32[(bias_mod > 0) ? (n % bias_mod) : n] : 0.0f;
    auto store = [&](int32_t m, float v) {
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      v += bv;
      if (add_residual) v += Y[idx];
      Y[idx] = v;
    };
    store(0, acc0);
    if (M > 1) store(1, acc1);
    if (M > 2) store(2, acc2);
    if (M > 3) store(3, acc3);
  }
}

// ---------------------------------------------------------------------------
// 5. F32 Tiled 64x64x32 GEMM (Codec Conv1d, TransposedConv1d, PreTransformer, ConvNeXt).
//    Handles arbitrary M, N, K; optional bias_f32 with bias_mod (for up-folded ConvT).
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_f32_gemm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bias_mod,
    int32_t add_residual) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;
  const int32_t ty = tid >> 4;
  const int32_t load_row = tid >> 2;      // 0..63
  const int32_t load_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  __shared__ float sA[64][33];
  __shared__ float sW[64][33];

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

  for (int32_t k0 = 0; k0 < K; k0 += 32) {
    const int32_t kc = k0 + load_c;
    if (g_m < M) {
      const float* xp = X + static_cast<size_t>(g_m) * static_cast<size_t>(K) + kc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sA[load_row][load_c + e] = (kc + e < K) ? xp[e] : 0.0f;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = 0.0f;
    }

    if (g_n < N) {
      const float* wp = W_f32 + static_cast<size_t>(g_n) * static_cast<size_t>(K) + kc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sW[load_row][load_c + e] = (kc + e < K) ? wp[e] : 0.0f;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = 0.0f;
    }
    __syncthreads();

#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float a_reg[4], w_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a_reg[i] = sA[ty + i * 16][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) w_reg[j] = sW[tx + j * 16][k];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t m = tile_m + ty + i * 16;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int32_t n = tile_n + tx + j * 16;
      if (n >= N) continue;
      float v = acc[i][j];
      if (bias_f32) v += bias_f32[(bias_mod > 0) ? (n % bias_mod) : n];
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      if (add_residual) v += Y[idx];
      Y[idx] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 6. RMSNorm over [M, D] (supports BF16 or F32 weight; safe in-place or out-of-place).
//    Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_rms_norm_f32(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ W_f32,
    float* __restrict__ Y,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || D <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xrow = X + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* yrow = Y + static_cast<size_t>(m) * static_cast<size_t>(D);

  __shared__ float s_red[8];

  float sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xrow[c];
    sq = fmaf(v, v, sq);
  }
  sq = voice_wave_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    const float tot = voice_wave_sum((lane < 8) ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float scale = s_red[0];

  for (int32_t c = tid; c < D; c += 256) {
    const float w = W_f32 ? W_f32[c] : (W_bf16 ? voice_bf16_to_f32(W_bf16[c]) : 1.0f);
    yrow[c] = xrow[c] * scale * w;
  }
}

// ---------------------------------------------------------------------------
// 7. LayerNorm over [M, D] (F32 weight & bias, safe in-place).
//    Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_layer_norm_f32(
    float* __restrict__ X,
    const float* __restrict__ W_f32,
    const float* __restrict__ B_f32,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || D <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  float* row = X + static_cast<size_t>(m) * static_cast<size_t>(D);

  __shared__ float s_red[8];

  float sum = 0.0f;
  for (int32_t c = tid; c < D; c += 256) sum += row[c];
  sum = voice_wave_sum(sum);
  if (lane == 0) s_red[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    const float tot = voice_wave_sum((lane < 8) ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_red[0];

  float var = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = row[c] - mean;
    var = fmaf(d, d, var);
  }
  var = voice_wave_sum(var);
  if (lane == 0) s_red[warp] = var;
  __syncthreads();
  if (warp == 0) {
    const float tot = voice_wave_sum((lane < 8) ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = s_red[0];

  for (int32_t c = tid; c < D; c += 256) {
    row[c] = (row[c] - mean) * inv_std * W_f32[c] + B_f32[c];
  }
}

// ---------------------------------------------------------------------------
// 8. Fused QK-RMSNorm (optional) + Half-Split RoPE + KV Cache Append.
//    - Q: [M, heads * D] in-place
//    - K, V: [M, kv_heads * D] (K normed & rotated, written to K_cache; V copied to V_cache)
//    - K_cache, V_cache: [kv_heads, cap, D]
//    - pos = (pos_ptr != null ? *pos_ptr : pos_val) + s
//    - kv_slot = ring ? (pos % cap) : pos
//    Grid: (M * heads, 1, 1), Block: 128 (supports D == 64 or D == 128).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_qk_norm_rope_kv_f32(
    float* __restrict__ Q,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const float* __restrict__ inv_freq,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    const int32_t* __restrict__ pos_ptr,
    int32_t pos_val,
    int32_t M,
    int32_t heads,
    int32_t kv_heads,
    int32_t D,
    int32_t cap,
    int32_t ring,
    float eps) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= M * heads) return;
  const int32_t s = idx / heads;
  const int32_t h = idx % heads;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t half = D >> 1;
  const int32_t pos_base = pos_ptr ? *pos_ptr : pos_val;
  const int32_t abs_pos = pos_base + s;

  __shared__ float s_buf[128];
  __shared__ float s_red[4];

  // --- Process Q head h ---
  float* q_ptr = Q + (static_cast<size_t>(s) * static_cast<size_t>(heads) + static_cast<size_t>(h)) *
                         static_cast<size_t>(D);
  if (tid < D) s_buf[tid] = q_ptr[tid];
  __syncthreads();

  if (q_norm_bf16 != nullptr) {
    float sq = (tid < D) ? (s_buf[tid] * s_buf[tid]) : 0.0f;
    sq = voice_wave_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      const float tot = voice_wave_sum((lane < 4) ? s_red[lane] : 0.0f);
      if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    if (tid < D) s_buf[tid] *= s_red[0] * voice_bf16_to_f32(q_norm_bf16[tid]);
    __syncthreads();
  }

  if (tid < half) {
    const float ang = static_cast<float>(abs_pos) * inv_freq[tid];
    const float c = cosf(ang);
    const float sn = sinf(ang);
    const float a = s_buf[tid];
    const float b = s_buf[tid + half];
    q_ptr[tid] = a * c - b * sn;
    q_ptr[tid + half] = b * c + a * sn;
  }

  // --- Process K, V for head h if h < kv_heads ---
  if (h < kv_heads) {
    const float* k_src = K_in + (static_cast<size_t>(s) * static_cast<size_t>(kv_heads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(D);
    const float* v_src = V_in + (static_cast<size_t>(s) * static_cast<size_t>(kv_heads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(D);
    const int32_t slot = ring ? (abs_pos % cap) : abs_pos;
    float* k_dst = K_cache + (static_cast<size_t>(h) * static_cast<size_t>(cap) + static_cast<size_t>(slot)) *
                                 static_cast<size_t>(D);
    float* v_dst = V_cache + (static_cast<size_t>(h) * static_cast<size_t>(cap) + static_cast<size_t>(slot)) *
                                 static_cast<size_t>(D);

    __syncthreads();
    if (tid < D) {
      s_buf[tid] = k_src[tid];
      v_dst[tid] = v_src[tid];
    }
    __syncthreads();

    if (k_norm_bf16 != nullptr) {
      float sq = (tid < D) ? (s_buf[tid] * s_buf[tid]) : 0.0f;
      sq = voice_wave_sum(sq);
      if (lane == 0) s_red[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        const float tot = voice_wave_sum((lane < 4) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
      }
      __syncthreads();
      if (tid < D) s_buf[tid] *= s_red[0] * voice_bf16_to_f32(k_norm_bf16[tid]);
      __syncthreads();
    }

    if (tid < half) {
      const float ang = static_cast<float>(abs_pos) * inv_freq[tid];
      const float c = cosf(ang);
      const float sn = sinf(ang);
      const float a = s_buf[tid];
      const float b = s_buf[tid + half];
      k_dst[tid] = a * c - b * sn;
      k_dst[tid + half] = b * c + a * sn;
    }
  }
}

// ---------------------------------------------------------------------------
// 9. Causal / Windowed GQA Attention (online softmax across 4 warps).
//    Supports D == 64 or D == 128, ring or linear KV cache.
//    Grid: (M * heads, 1, 1), Block: 128 (4 warps).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_voice_gqa_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ Out,
    const int32_t* __restrict__ pos_ptr,
    int32_t pos_val,
    int32_t M,
    int32_t heads,
    int32_t kv_heads,
    int32_t D,
    int32_t cap,
    int32_t window,
    int32_t ring) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= M * heads) return;
  const int32_t s = idx / heads;
  const int32_t h = idx % heads;
  const int32_t kv_h = h / (heads / kv_heads);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t pos_base = pos_ptr ? *pos_ptr : pos_val;
  const int32_t seen = pos_base + s + 1;
  const int32_t first = (window > 0 && seen > window) ? (seen - window) : 0;
  const float scale = rsqrtf(static_cast<float>(D));

  const float* q_ptr = Q + (static_cast<size_t>(s) * static_cast<size_t>(heads) + static_cast<size_t>(h)) *
                               static_cast<size_t>(D);
  const float* kh_base = K_cache + static_cast<size_t>(kv_h) * static_cast<size_t>(cap) * static_cast<size_t>(D);
  const float* vh_base = V_cache + static_cast<size_t>(kv_h) * static_cast<size_t>(cap) * static_cast<size_t>(D);

  const int32_t elems_per_lane = D >> 5;  // 2 for D=64, 4 for D=128
  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (e < elems_per_lane) q_reg[e] = q_ptr[lane + e * 32];
  }

  float m_w = -1e30f;
  float l_w = 0.0f;

  for (int32_t j = first + warp; j < seen; j += 4) {
    const int32_t slot = ring ? (j % cap) : j;
    const float* kj = kh_base + static_cast<size_t>(slot) * static_cast<size_t>(D);
    const float* vj = vh_base + static_cast<size_t>(slot) * static_cast<size_t>(D);

    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (e < elems_per_lane) dot = fmaf(q_reg[e], kj[lane + e * 32], dot);
    }
    const float score = voice_wave_sum(dot) * scale;

    const float m_new = fmaxf(m_w, score);
    const float alpha = expf(m_w - m_new);
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (e < elems_per_lane) acc[e] = acc[e] * alpha + p * vj[lane + e * 32];
    }
  }

  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][128];

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (e < elems_per_lane) s_o[warp][lane + e * 32] = acc[e];
  }
  __syncthreads();

  if (tid < D) {
    float m_all = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float num = 0.0f;
    float den = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f) {
        const float factor = expf(s_m[w] - m_all);
        num += factor * s_o[w][tid];
        den += factor * s_l[w];
      }
    }
    float* out_ptr = Out + (static_cast<size_t>(s) * static_cast<size_t>(heads) + static_cast<size_t>(h)) *
                               static_cast<size_t>(D);
    out_ptr[tid] = (den > 0.0f) ? (num / den) : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// 10. Elementwise Activations & Residual Helpers
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_swiglu_f32(
    float* __restrict__ U,
    const float* __restrict__ G,
    int32_t N) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i < N) {
    U[i] = U[i] * voice_silu(G[i]);
  }
}

extern "C" __global__ void __launch_bounds__(256) k_voice_gelu_erf_f32(
    float* __restrict__ X,
    int32_t N) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i < N) {
    X[i] = voice_gelu_erf(X[i]);
  }
}

extern "C" __global__ void __launch_bounds__(256) k_voice_res_scale_add_f32(
    float* __restrict__ X,
    const float* __restrict__ Y,
    const float* __restrict__ scale,
    int32_t T,
    int32_t D) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t total = T * D;
  if (i < total) {
    const float s = scale ? scale[i % D] : 1.0f;
    X[i] += Y[i] * s;
  }
}

extern "C" __global__ void __launch_bounds__(256) k_voice_snake_f32(
    float* __restrict__ X,
    const float* __restrict__ a,
    const float* __restrict__ depth,
    int32_t T,
    int32_t D) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t total = T * D;
  if (i < total) {
    const int32_t c = i % D;
    const float v = X[i];
    const float sn = sinf(v * a[c]);
    X[i] = v + depth[c] * sn * sn;
  }
}

extern "C" __global__ void __launch_bounds__(256) k_voice_clamp_f32(
    float* __restrict__ X,
    int32_t N) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i < N) {
    X[i] = fminf(1.0f, fmaxf(-1.0f, X[i]));
  }
}

extern "C" __global__ void __launch_bounds__(256) k_voice_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t N) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i < N) {
    dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------
// 11. Causal Conv1d Im2Col Gather + Race-Free Past Update (for Conv & ConvT)
//     Logical stream is concat(past[reach, C], x[T, C]).
//     Output col[t, k * C + c] = stream[t + k * dilation, c] for t in [0..T), k in [0..taps).
//     Grid: (ceil((T * taps * C) / 256), 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_conv1d_im2col_f32(
    const float* __restrict__ past,
    const float* __restrict__ x,
    float* __restrict__ col,
    int32_t T,
    int32_t C,
    int32_t taps,
    int32_t dilation,
    int32_t reach) {
  const size_t total = static_cast<size_t>(T) * static_cast<size_t>(taps) * static_cast<size_t>(C);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (idx >= total) return;

  const size_t row_elems = static_cast<size_t>(taps) * static_cast<size_t>(C);
  const int32_t t = static_cast<int32_t>(idx / row_elems);
  const size_t rem = idx - static_cast<size_t>(t) * row_elems;
  const int32_t k = static_cast<int32_t>(rem / static_cast<size_t>(C));
  const int32_t c = static_cast<int32_t>(rem - static_cast<size_t>(k) * static_cast<size_t>(C));

  const int32_t src_t = t + k * dilation;
  if (src_t < reach) {
    col[idx] = past[static_cast<size_t>(src_t) * static_cast<size_t>(C) + static_cast<size_t>(c)];
  } else {
    col[idx] = x[static_cast<size_t>(src_t - reach) * static_cast<size_t>(C) + static_cast<size_t>(c)];
  }
}

// Writes the last `reach` rows of concat(past[reach, C], x[T, C]) into `dst_past[reach, C]`.
// Caller passes dst_past != past when T < reach (then copies back), or dst_past == past when T >= reach.
extern "C" __global__ void __launch_bounds__(256) k_voice_conv1d_save_past_f32(
    const float* __restrict__ past,
    const float* __restrict__ x,
    float* __restrict__ dst_past,
    int32_t T,
    int32_t C,
    int32_t reach) {
  const size_t total = static_cast<size_t>(reach) * static_cast<size_t>(C);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (idx >= total) return;

  const int32_t r = static_cast<int32_t>(idx / static_cast<size_t>(C));
  const int32_t c = static_cast<int32_t>(idx - static_cast<size_t>(r) * static_cast<size_t>(C));
  const int32_t src_t = T + r;  // total length is reach + T; tail starts at T
  if (src_t < reach) {
    dst_past[idx] = past[static_cast<size_t>(src_t) * static_cast<size_t>(C) + static_cast<size_t>(c)];
  } else {
    dst_past[idx] = x[static_cast<size_t>(src_t - reach) * static_cast<size_t>(C) + static_cast<size_t>(c)];
  }
}

// ---------------------------------------------------------------------------
// 12. Causal Depthwise Conv1d (ConvNeXt Lift block: D=1024, taps=7, reach=6).
//     w layout: [taps, D] (row-major).
//     Grid: (ceil(D / 256), T, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_voice_dwconv1d_causal_f32(
    const float* __restrict__ past,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t T,
    int32_t D,
    int32_t taps) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (c >= D || t >= T) return;

  const int32_t reach = taps - 1;
  float acc = bias ? bias[c] : 0.0f;
  for (int32_t k = 0; k < taps; ++k) {
    const int32_t src_t = t + k;
    const float xv = (src_t < reach)
                         ? past[static_cast<size_t>(src_t) * static_cast<size_t>(D) + static_cast<size_t>(c)]
                         : x[static_cast<size_t>(src_t - reach) * static_cast<size_t>(D) + static_cast<size_t>(c)];
    acc = fmaf(w[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(c)], xv, acc);
  }
  y[static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(c)] = acc;
}

}  // namespace kps::keel::biweave_voice_kernels
