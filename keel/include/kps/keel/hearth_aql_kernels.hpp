// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Hearth (gpt-oss-120b) Device Kernels (gfx1151 / Wave32).
//
// Purpose-built, zero-spill AMDGPU RDNA3.5 (gfx1151) Wave32 kernels covering
// every layer operation of gpt-oss-120b:
//   - Q8_0 embedding, fused QKV GEMV (M<=8 weight-shared), generic Q8_0 GEMV
//     (O-proj + unembed), and Wave32 BF16 WMMA 64x64 Q8_0 GEMM (M>=9)
//   - Fused RMSNorm (eps=1e-5) -> F32 + BF16
//   - NeoX YaRN RoPE (hd=64) + SWA-128 / Paged Global KV scatter (FP16 / TQ8 / TQ4)
//     with fused 64-dim FWHT Q-rotation for zero-upcode TQ4/TQ8 attention
//   - GQA 8:1 hd=64 Decode Split-KV + Reduce with per-head attention sinks and
//     fused inverse-FWHT64
//   - GQA 8:1 hd=64 Prefill Tiled FlashAttn-2 (32x KV reuse) with attention sinks
//     and fused inverse-FWHT64
//   - Fused F32 Router (2880 -> 128 + bias) + Top-4 Softmax + GPU Bucket Builder
//   - Grouped MXFP4 MoE W13 (clamped SwiGLU alpha=1.702, limit=7.0) + W2 (down + bias):
//     both weight-shared Wave32 GEMV (cnt<=8) and Wave32 BF16 WMMA 64x64 (prefill)
//   - Weighted Top-4 MoE residual scatter-add.

#pragma once

#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::hearth_kernels {

inline constexpr int32_t kHearthHeadDim = 64;
inline constexpr int32_t kHearthMxfp4BlkElems = 32;
inline constexpr int32_t kHearthMxfp4BlkBytes = 17;
inline constexpr int32_t kHearthQ8BlkElems = 32;
inline constexpr int32_t kHearthQ8BlkBytes = 34;

// Compact GPU ticket describing one expert tile in MoE dispatch.
struct alignas(16) HearthMoeTicket {
  int32_t expert_id;
  int32_t offset;
  int32_t count;
  int32_t pad;
};
static_assert(sizeof(HearthMoeTicket) == 16);

// Per-row attention metadata (supports ragged decode/verify + mixed prefill).
struct alignas(16) HearthRowMeta {
  int32_t slot;
  int32_t pos;
  int32_t is_prefill;
  int32_t pad;
};
static_assert(sizeof(HearthRowMeta) == 16);

// Contiguous 1..4 prefill-row tile descriptor for FlashAttn-2 (32x KV reuse).
struct alignas(16) HearthPrefillTile {
  int32_t row_start;   // global row index in [M_decode .. M_total)
  int32_t row_count;   // 1..4 (all same slot, contiguous positions)
  int32_t slot;
  int32_t first_pos;
};
static_assert(sizeof(HearthPrefillTile) == 16);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ uint16_t dev_ld_u16(const uint8_t* p) noexcept {
  uint16_t v;
  __builtin_memcpy(&v, p, 2);
  return v;
}

__device__ __forceinline__ uint32_t dev_ld_u32(const uint8_t* p) noexcept {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}

__device__ __forceinline__ float dev_f16_to_f32(uint16_t bits) noexcept {
  kps::keel::gpu_compat::fp16_t h;
  __builtin_memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

__device__ __forceinline__ uint16_t dev_f32_to_f16(float x) noexcept {
  kps::keel::gpu_compat::fp16_t h = static_cast<kps::keel::gpu_compat::fp16_t>(x);
  uint16_t bits;
  __builtin_memcpy(&bits, &h, 2);
  return bits;
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rn(float x) noexcept {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  const uint32_t lsb = (u >> 16u) & 1u;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16u);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ float dev_mxfp4_half_scale(uint8_t e) noexcept {
  const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
  return __uint_as_float(bits);
}

// Initialize 256-entry (1 KiB LDS) packed FP16x2 LUT for OCP MXFP4 E2M1 byte pairs.
// Byte `b` encodes low nibble `b & 0x0f` (lane col) and high nibble `b >> 4` (col + 16).
// Every MXFP4 doubled value {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12} is bit-exact in FP16!
__device__ __forceinline__ float dev_mxfp4_val(uint8_t nib) noexcept {
  const uint32_t u = static_cast<uint32_t>(nib & 0x0fu);
  const uint32_t mag = (0xC8643210u >> ((u & 7u) << 2u)) & 0x0fu;
  return __uint_as_float(__float_as_uint(static_cast<float>(mag)) | ((u & 8u) << 28u));
}

__device__ __forceinline__ void dev_init_mxfp4_pair_lut(
    kps::keel::gpu_compat::fp16_vec2_t sPair[256], int32_t tid, int32_t block_size) noexcept {
  for (int32_t i = tid; i < 256; i += block_size) {
    sPair[i] = kps::keel::gpu_compat::fp16_vec2_t{
        static_cast<kps::keel::gpu_compat::fp16_t>(dev_mxfp4_val(static_cast<uint8_t>(i & 0x0f))),
        static_cast<kps::keel::gpu_compat::fp16_t>(dev_mxfp4_val(static_cast<uint8_t>((i >> 4) & 0x0f)))};
  }
}

// Dot 4 packed MXFP4 bytes (8 nibbles: lo4 against x_lo, hi4 against x_hi) via
// 1-cycle LDS pair lookup + hardware v_dot2acc_f32_f16 (exact FP16 weights, FP32 acc).
__device__ __forceinline__ float dev_dot_mxfp4x8_fdot2(
    uint32_t b4,
    const kps::keel::gpu_compat::fp16_vec2_t sPair[256],
    const kps::keel::gpu_compat::fp16_vec2_t xp[4]) noexcept {
  float s = 0.0f;
  s = __builtin_amdgcn_fdot2(sPair[b4 & 0xffu], xp[0], s, false);
  s = __builtin_amdgcn_fdot2(sPair[(b4 >> 8u) & 0xffu], xp[1], s, false);
  s = __builtin_amdgcn_fdot2(sPair[(b4 >> 16u) & 0xffu], xp[2], s, false);
  s = __builtin_amdgcn_fdot2(sPair[(b4 >> 24u) & 0xffu], xp[3], s, false);
  return s;
}

__device__ __forceinline__ void dev_pack_f4x2_to_fp16x2(
    float4 x_lo, float4 x_hi, kps::keel::gpu_compat::fp16_vec2_t xp[4]) noexcept {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;
  xp[0] = fp16_vec2_t{static_cast<fp16_t>(x_lo.x), static_cast<fp16_t>(x_hi.x)};
  xp[1] = fp16_vec2_t{static_cast<fp16_t>(x_lo.y), static_cast<fp16_t>(x_hi.y)};
  xp[2] = fp16_vec2_t{static_cast<fp16_t>(x_lo.z), static_cast<fp16_t>(x_hi.z)};
  xp[3] = fp16_vec2_t{static_cast<fp16_t>(x_lo.w), static_cast<fp16_t>(x_hi.w)};
}

// Fast 128-bit LDS load of 16 BF16 elements (2x ds_read_b128) into a WMMA fragment.
__device__ __forceinline__ kps::keel::gpu_compat::bf16_vec16_t dev_ld_bf16_frag16(
    const uint16_t* aligned_lds) noexcept {
  kps::keel::gpu_compat::bf16_vec16_t frag{};
  const uint4* p4 = reinterpret_cast<const uint4*>(aligned_lds);
  const uint4 tmp[2] = {p4[0], p4[1]};
  __builtin_memcpy(&frag, tmp, 32);
  return frag;
}

// Dot 4 packed int8 values against a float4 (used by vectorized Q8_0 GEMV).
__device__ __forceinline__ float dev_dot_i8x4_f4(uint32_t q4, float4 x) noexcept {
  const float w0 = static_cast<float>(static_cast<int8_t>(q4 & 0xffu));
  const float w1 = static_cast<float>(static_cast<int8_t>((q4 >> 8u) & 0xffu));
  const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16u) & 0xffu));
  const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24u) & 0xffu));
  return fmaf(w0, x.x, fmaf(w1, x.y, fmaf(w2, x.z, w3 * x.w)));
}

// Exact gpt-oss-120b clamped SwiGLU: alpha=1.702, limit=7.0.
__device__ __forceinline__ float dev_hearth_swiglu(
    float g, float u, float alpha, float limit) noexcept {
  g = fminf(g, limit);
  u = fminf(fmaxf(u, -limit), limit);
  const float sig = 1.0f / (1.0f + __expf(-alpha * g));
  return (g * sig) * (u + 1.0f);
}

// ---------------------------------------------------------------------------
// 1. Q8_0 Token Embedding Lookup: h_out[m, 0..D-1] = dequant(token_embd[tokens[m]])
// Grid: (ceil(D / 128), M, 1), Block: 128 (4 waves, 1 wave per 32-elem Q8_0 block).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_embed_q8_0(
    const uint8_t* __restrict__ token_embd,
    const int32_t* __restrict__ tokens,
    float* __restrict__ h_out,
    int32_t M,
    int32_t D,
    int32_t vocab_size) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  if (col >= D) return;

  int32_t tok = tokens[m];
  if (tok < 0 || tok >= vocab_size) tok = 0;

  const int32_t nblk = D >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;
  const int32_t blk_idx = col >> 5;
  const int32_t in_blk = col & 31;
  const uint8_t* blk = token_embd + static_cast<size_t>(tok) * row_bytes +
                       static_cast<size_t>(blk_idx) * kHearthQ8BlkBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  const int8_t q = static_cast<int8_t>(blk[2 + in_blk]);
  h_out[static_cast<size_t>(m) * static_cast<size_t>(D) + col] = d * static_cast<float>(q);
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm -> F32 + BF16 (eps = 1e-5).
// Grid: (M, 1, 1), Block: 256 (8 waves).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_rmsnorm_f32_bf16(
    const float* __restrict__ x_in,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* x = x_in + static_cast<size_t>(m) * static_cast<size_t>(D);

  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = x[c];
    ss = fmaf(v, v, ss);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor(ss, off, 32);
  }
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float total = s_wave[lane & 7];
#pragma unroll
  for (int32_t off = 4; off > 0; off >>= 1) {
    total += __shfl_xor(total, off, 32);
  }
  const float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

  float* yf = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(D);
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(D)) : nullptr;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = x[c] * inv_rms * weight[c];
    yf[c] = v;
    if (yb) yb[c] = dev_f32_to_bf16_rn(v);
  }
}

// ---------------------------------------------------------------------------
// 3A. Lean M==1 Fast-Path Fused Q+K+V Q8_0 GEMV (<=28 VGPRs, full occupancy!).
// Grid: (ceil((Nq + Nk + Nv) / 4), 1, 1), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_qkv_gemv_m1(
    const uint8_t* __restrict__ Wq,
    const float* __restrict__ bq,
    const uint8_t* __restrict__ Wk,
    const float* __restrict__ bk,
    const uint8_t* __restrict__ Wv,
    const float* __restrict__ bv,
    const float* __restrict__ X,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int32_t Nq,
    int32_t Nk,
    int32_t Nv,
    int32_t K) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t total_N = Nq + Nk + Nv;
  if (g_row >= total_N) return;

  const uint8_t* W = nullptr;
  const float* B = nullptr;
  float* Y = nullptr;
  int32_t n = 0;
  if (g_row < Nq) {
    W = Wq; B = bq; Y = Yq; n = g_row;
  } else if (g_row < Nq + Nk) {
    W = Wk; B = bk; Y = Yk; n = g_row - Nq;
  } else {
    W = Wv; B = bv; Y = Yv; n = g_row - Nq - Nk;
  }

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;
  const uint8_t* w_row = W + static_cast<size_t>(n) * row_bytes;
  const int32_t grp = lane >> 3;
  const int32_t q = lane & 7;

  float acc = 0.0f;
  for (int32_t b = grp; b < nblk; b += 4) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const float d = dev_f16_to_f32(dev_ld_u16(blk));
    const uint32_t q4 = dev_ld_u32(blk + 2 + q * 4);
    const float4 xv = *reinterpret_cast<const float4*>(X + (b << 5) + q * 4);
    acc = fmaf(d, dev_dot_i8x4_f4(q4, xv), acc);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  if (lane == 0) Y[n] = acc + (B ? B[n] : 0.0f);
}

// ---------------------------------------------------------------------------
// 3B. Fused Q+K+V Vectorized Multi-Row Q8_0 GEMV (M = 2..8).
// 4 groups of 8 lanes process 4 Q8_0 blocks (128 elems) per iteration using
// 32-bit weight loads + 128-bit float4 activation loads, with a branchless
// M==1 fast path and weight-shared M=2..8 verify path.
// Grid: (ceil((Nq + Nk + Nv) / 4), 1, 1), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_qkv_gemv_multi(
    const uint8_t* __restrict__ Wq,
    const float* __restrict__ bq,
    const uint8_t* __restrict__ Wk,
    const float* __restrict__ bk,
    const uint8_t* __restrict__ Wv,
    const float* __restrict__ bv,
    const float* __restrict__ X,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int32_t M,
    int32_t Nq,
    int32_t Nk,
    int32_t Nv,
    int32_t K) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t total_N = Nq + Nk + Nv;
  if (g_row >= total_N || M <= 0) return;

  const uint8_t* W = nullptr;
  const float* B = nullptr;
  float* Y = nullptr;
  int32_t n = 0;
  int32_t N_out = 0;
  if (g_row < Nq) {
    W = Wq; B = bq; Y = Yq; n = g_row; N_out = Nq;
  } else if (g_row < Nq + Nk) {
    W = Wk; B = bk; Y = Yk; n = g_row - Nq; N_out = Nk;
  } else {
    W = Wv; B = bv; Y = Yv; n = g_row - Nq - Nk; N_out = Nv;
  }

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;
  const uint8_t* w_row = W + static_cast<size_t>(n) * row_bytes;
  const int32_t grp = lane >> 3;   // 0..3 (block offset)
  const int32_t q = lane & 7;      // 0..7 (4 elems per lane = 32 elems/block)
  const float bv_val = B ? B[n] : 0.0f;

  if (M == 1) {
    float acc = 0.0f;
    for (int32_t b = grp; b < nblk; b += 4) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * kHearthQ8BlkBytes;
      const float d = dev_f16_to_f32(dev_ld_u16(blk));
      const uint32_t q4 = dev_ld_u32(blk + 2 + q * 4);
      const float4 xv = *reinterpret_cast<const float4*>(X + (b << 5) + q * 4);
      acc = fmaf(d, dev_dot_i8x4_f4(q4, xv), acc);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[n] = acc + bv_val;
    return;
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t b = grp; b < nblk; b += 4) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const float d = dev_f16_to_f32(dev_ld_u16(blk));
    const uint32_t q4 = dev_ld_u32(blk + 2 + q * 4);
    const int32_t col = (b << 5) + q * 4;
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K) + col);
        acc[m] = fmaf(d, dev_dot_i8x4_f4(q4, xv), acc[m]);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < M) {
      float s = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
      if (lane == 0) Y[static_cast<size_t>(m) * static_cast<size_t>(N_out) + n] = s + bv_val;
    }
  }
}

// ---------------------------------------------------------------------------
// 4A. Lean M==1 2-Row-Per-Wave Q8_0 GEMV (<=28 VGPRs, peak UMA bandwidth!).
// Grid: (ceil(N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_gemv_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;
  const uint8_t* w0 = W + static_cast<size_t>(n0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;
  const int32_t grp = lane >> 3;
  const int32_t q = lane & 7;

  float a0 = 0.0f, a1 = 0.0f;
  for (int32_t b = grp; b < nblk; b += 4) {
    const uint8_t* blk0 = w0 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const uint8_t* blk1 = w1 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const float d0 = dev_f16_to_f32(dev_ld_u16(blk0));
    const float d1 = dev_f16_to_f32(dev_ld_u16(blk1));
    const uint32_t q4_0 = dev_ld_u32(blk0 + 2 + q * 4);
    const uint32_t q4_1 = dev_ld_u32(blk1 + 2 + q * 4);
    const float4 xv = *reinterpret_cast<const float4*>(X + (b << 5) + q * 4);
    a0 = fmaf(d0, dev_dot_i8x4_f4(q4_0, xv), a0);
    a1 = fmaf(d1, dev_dot_i8x4_f4(q4_1, xv), a1);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    a1 += __shfl_xor(a1, off, 32);
  }
  if (lane == 0) {
    const float b0 = bias ? bias[n0] : 0.0f;
    Y[n0] = add_residual ? (Y[n0] + a0 + b0) : (a0 + b0);
    if (has1) {
      const float b1 = bias ? bias[n0 + 1] : 0.0f;
      Y[n0 + 1] = add_residual ? (Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
  }
}

// ---------------------------------------------------------------------------
// 4B. Generic Vectorized 2-Row-Per-Wave Q8_0 GEMV (M <= 8, O-proj & Unembed).
// Each Wave32 processes 2 output rows simultaneously (2x VMEM MLP, shares X),
// 4 groups of 8 lanes -> 128 elems/iter with 32-bit weight + float4 X loads.
// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/block).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_gemv_multi(
    const uint8_t* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (n0 >= N || M <= 0) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;
  const uint8_t* w0 = W + static_cast<size_t>(n0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;
  const int32_t grp = lane >> 3;
  const int32_t q = lane & 7;
  const float b0 = bias ? bias[n0] : 0.0f;
  const float b1 = (bias && has1) ? bias[n0 + 1] : 0.0f;

  if (M == 1) {
    float a0 = 0.0f, a1 = 0.0f;
    for (int32_t b = grp; b < nblk; b += 4) {
      const uint8_t* blk0 = w0 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
      const uint8_t* blk1 = w1 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
      const float d0 = dev_f16_to_f32(dev_ld_u16(blk0));
      const float d1 = dev_f16_to_f32(dev_ld_u16(blk1));
      const uint32_t q4_0 = dev_ld_u32(blk0 + 2 + q * 4);
      const uint32_t q4_1 = dev_ld_u32(blk1 + 2 + q * 4);
      const float4 xv = *reinterpret_cast<const float4*>(X + (b << 5) + q * 4);
      a0 = fmaf(d0, dev_dot_i8x4_f4(q4_0, xv), a0);
      a1 = fmaf(d1, dev_dot_i8x4_f4(q4_1, xv), a1);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      a0 += __shfl_xor(a0, off, 32);
      a1 += __shfl_xor(a1, off, 32);
    }
    if (lane == 0) {
      Y[n0] = add_residual ? (Y[n0] + a0 + b0) : (a0 + b0);
      if (has1) Y[n0 + 1] = add_residual ? (Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
    return;
  }

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t b = grp; b < nblk; b += 4) {
    const uint8_t* blk0 = w0 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const uint8_t* blk1 = w1 + static_cast<size_t>(b) * kHearthQ8BlkBytes;
    const float d0 = dev_f16_to_f32(dev_ld_u16(blk0));
    const float d1 = dev_f16_to_f32(dev_ld_u16(blk1));
    const uint32_t q4_0 = dev_ld_u32(blk0 + 2 + q * 4);
    const uint32_t q4_1 = dev_ld_u32(blk1 + 2 + q * 4);
    const int32_t col = (b << 5) + q * 4;
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K) + col);
        a0[m] = fmaf(d0, dev_dot_i8x4_f4(q4_0, xv), a0[m]);
        a1[m] = fmaf(d1, dev_dot_i8x4_f4(q4_1, xv), a1[m]);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < M) {
      float s0 = a0[m], s1 = a1[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
      }
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * static_cast<size_t>(N) + n0;
        Y[i0] = add_residual ? (Y[i0] + s0 + b0) : (s0 + b0);
        if (has1) Y[i0 + 1] = add_residual ? (Y[i0 + 1] + s1 + b1) : (s1 + b1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Wave32 BF16 WMMA 64x64 Q8_0 GEMM (M >= 9: C16/C28 decode & prefill).
// Computes Y[M, N] = (add_residual ? Y : 0) + X_bf16[M, K] @ W_q8[N, K]^T + bias[N].
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 128 (2x2 waves, each 32x32).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_wmma64(
    const uint8_t* __restrict__ W,
    const float* __restrict__ bias,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(nblk) * kHearthQ8BlkBytes;

  // Stride 40 BF16s (80 bytes) prevents LDS bank conflicts across 32 lanes.
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t load_row = tid >> 1;    // 0..63
  const int32_t load_half = tid & 1;    // 0..1 (16 elems each)
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    // Load A[64, 32] BF16 (2x uint4 = 32 bytes = 16 BF16 elems per thread).
    if (g_m < M) {
      const uint4* xp4 = reinterpret_cast<const uint4*>(
          X_bf16 + static_cast<size_t>(g_m) * static_cast<size_t>(K) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = xp4[0];
      dp4[1] = xp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u);
      dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Dequant B[64, 32] Q8_0 -> BF16 (4x uint32_t loads = 16 int8 elems per thread).
    if (g_n < N) {
      const uint8_t* w_blk = W + static_cast<size_t>(g_n) * w_row_bytes +
                             static_cast<size_t>(blk) * kHearthQ8BlkBytes;
      const float d = dev_f16_to_f32(dev_ld_u16(w_blk));
      const uint8_t* qbase = w_blk + 2 + load_half * 16;
      uint16_t* dst = &sB[load_row][load_half * 16];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t q4 = dev_ld_u32(qbase + w * 4);
        dst[w * 4 + 0] = dev_f32_to_bf16_rn(d * static_cast<float>(static_cast<int8_t>(q4 & 0xffu)));
        dst[w * 4 + 1] = dev_f32_to_bf16_rn(d * static_cast<float>(static_cast<int8_t>((q4 >> 8u) & 0xffu)));
        dst[w * 4 + 2] = dev_f32_to_bf16_rn(d * static_cast<float>(static_cast<int8_t>((q4 >> 16u) & 0xffu)));
        dst[w * 4 + 3] = dev_f32_to_bf16_rn(d * static_cast<float>(static_cast<int8_t>((q4 >> 24u) & 0xffu)));
      }
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u);
      dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2];
      bf16_vec16_t b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) b_frag[j] = dev_ld_bf16_frag16(&sB[wn + j * 16 + l16][ko]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  // RDNA3.5 WMMA w32 output layout:
  //   acc[i][j][k] = C[wm + i*16 + k*2 + (lane >> 4), wn + j*16 + (lane & 15)]
  // Wait: AMD gfx11 WMMA w32 is A(16x16) * B^T(16x16): lane holds col (lane&15) of B, row 2*k + (lane>>4) of A!
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
      const float bv = bias ? bias[out_n] : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + out_n;
          const float v = acc[i][j][k] + bv;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5B-1. Lean M==1 BF16 2-Row-Per-Wave GEMV (<=24 VGPRs, uint4 128-bit loads!).
// Handles Magic Loom blk.24..35 attn_output weights at full DRAM speed-of-light.
// Grid: (ceil(N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_bf16_gemv_m1(
    const uint16_t* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const uint16_t* w0 = W + static_cast<size_t>(n0) * static_cast<size_t>(K);
  const uint16_t* w1 = has1 ? (w0 + static_cast<size_t>(K)) : w0;

  auto dot_bf16x4 = [](uint2 p2, float4 xv) __attribute__((always_inline)) -> float {
    const float f0 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu));
    const float f1 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u));
    const float f2 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu));
    const float f3 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u));
    return fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
  };

  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int32_t col = lane * 8; col < K; col += 256) {
    const uint4 p0 = *reinterpret_cast<const uint4*>(w0 + col);
    const uint4 p1 = *reinterpret_cast<const uint4*>(w1 + col);
    const float4 xv0 = *reinterpret_cast<const float4*>(X + col);
    const float4 xv1 = *reinterpret_cast<const float4*>(X + col + 4);
    a0 += dot_bf16x4(make_uint2(p0.x, p0.y), xv0) + dot_bf16x4(make_uint2(p0.z, p0.w), xv1);
    a1 += dot_bf16x4(make_uint2(p1.x, p1.y), xv0) + dot_bf16x4(make_uint2(p1.z, p1.w), xv1);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    a1 += __shfl_xor(a1, off, 32);
  }
  if (lane == 0) {
    const float b0 = bias ? bias[n0] : 0.0f;
    Y[n0] = add_residual ? (Y[n0] + a0 + b0) : (a0 + b0);
    if (has1) {
      const float b1 = bias ? bias[n0 + 1] : 0.0f;
      Y[n0 + 1] = add_residual ? (Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
  }
}

// ---------------------------------------------------------------------------
// 5B. BF16 2-Row-Per-Wave GEMV (M <= 8) & Wave32 BF16 WMMA 64x64 (M >= 9)
// Handles Magic Loom blk.24..35 attn_output weights converted F32->BF16 on load
// (2x smaller bandwidth, identical F32 exponent range).
// Grid GEMV: (ceil(N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_bf16_gemv_multi(
    const uint16_t* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (n0 >= N || M <= 0) return;
  const bool has1 = (n0 + 1 < N);

  const uint16_t* w0 = W + static_cast<size_t>(n0) * static_cast<size_t>(K);
  const uint16_t* w1 = has1 ? (w0 + static_cast<size_t>(K)) : w0;
  const float b0 = bias ? bias[n0] : 0.0f;
  const float b1 = (bias && has1) ? bias[n0 + 1] : 0.0f;

  auto dot_bf16x4 = [](uint2 p2, float4 xv) __attribute__((always_inline)) -> float {
    const float f0 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu));
    const float f1 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u));
    const float f2 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu));
    const float f3 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u));
    return fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
  };

  if (M == 1) {
    float a0 = 0.0f, a1 = 0.0f;
    for (int32_t col = lane * 4; col < K; col += 128) {
      const uint2 p0 = *reinterpret_cast<const uint2*>(w0 + col);
      const uint2 p1 = *reinterpret_cast<const uint2*>(w1 + col);
      const float4 xv = *reinterpret_cast<const float4*>(X + col);
      a0 += dot_bf16x4(p0, xv);
      a1 += dot_bf16x4(p1, xv);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      a0 += __shfl_xor(a0, off, 32);
      a1 += __shfl_xor(a1, off, 32);
    }
    if (lane == 0) {
      Y[n0] = add_residual ? (Y[n0] + a0 + b0) : (a0 + b0);
      if (has1) Y[n0 + 1] = add_residual ? (Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
    return;
  }

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t col = lane * 4; col < K; col += 128) {
    const uint2 p0 = *reinterpret_cast<const uint2*>(w0 + col);
    const uint2 p1 = *reinterpret_cast<const uint2*>(w1 + col);
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K) + col);
        a0[m] += dot_bf16x4(p0, xv);
        a1[m] += dot_bf16x4(p1, xv);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < M) {
      float s0 = a0[m], s1 = a1[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
      }
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * static_cast<size_t>(N) + n0;
        Y[i0] = add_residual ? (Y[i0] + s0 + b0) : (s0 + b0);
        if (has1) Y[i0 + 1] = add_residual ? (Y[i0 + 1] + s1 + b1) : (s1 + b1);
      }
    }
  }
}

__global__ void __launch_bounds__(128) k_hearth_bf16_wmma64(
    const uint16_t* __restrict__ W,
    const float* __restrict__ bias,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = K >> 5;

  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int32_t load_row = tid >> 1;
  const int32_t load_half = tid & 1;
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    if (g_m < M) {
      const uint4* xp4 = reinterpret_cast<const uint4*>(
          X_bf16 + static_cast<size_t>(g_m) * static_cast<size_t>(K) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = xp4[0]; dp4[1] = xp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (g_n < N) {
      const uint4* wp4 = reinterpret_cast<const uint4*>(
          W + static_cast<size_t>(g_n) * static_cast<size_t>(K) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);
      dp4[0] = wp4[0]; dp4[1] = wp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2], b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) b_frag[j] = dev_ld_bf16_frag16(&sB[wn + j * 16 + l16][ko]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
      const float bv = bias ? bias[out_n] : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + out_n;
          const float v = acc[i][j][k] + bv;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. NeoX YaRN RoPE (hd=64) + Q-FWHT + SWA-128 / Paged Global KV Scatter.
// Grid: (M, n_q_heads + n_kv_heads, 1), Block: 32 (1 Wave32 per head).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_hearth_rope_yarn_kv_scatter(
    float* __restrict__ Q,                // [M, H, 64]
    const float* __restrict__ K_in,       // [M, KV, 64]
    const float* __restrict__ V_in,       // [M, KV, 64]
    const float* __restrict__ yarn_inv_freq,  // [32]
    const HearthRowMeta* __restrict__ row_meta,
    const int32_t* __restrict__ page_table,   // [max_slots * max_pages_per_slot]
    uint16_t* __restrict__ swa_k_pool,        // [n_swa_layers, max_slots, KV, swa_ring, 64]
    uint16_t* __restrict__ swa_v_pool,
    uint8_t* __restrict__ glob_k_pool,        // [n_glob_layers, total_pages, KV, page_tok, head_bytes]
    uint8_t* __restrict__ glob_v_pool,
    uint16_t* __restrict__ glob_k_scales,     // [n_glob_layers, total_pages, KV, page_tok] (TQ8/TQ4)
    uint16_t* __restrict__ glob_v_scales,
    int32_t M,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t is_swa,
    int32_t layer_pool_idx,
    int32_t max_slots,
    int32_t swa_ring,
    int32_t max_pages_per_slot,
    int32_t total_pages,
    int32_t page_tokens,
    int32_t kv_quant_mode,   // 0=FP16, 1=TQ8, 2=TQ4
    float yarn_mscale) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);  // 0..31
  if (m >= M) return;

  const HearthRowMeta rm = row_meta[m];
  const float ang = static_cast<float>(rm.pos) * yarn_inv_freq[lane];
  const float cs = cosf(ang) * yarn_mscale;
  const float sn = sinf(ang) * yarn_mscale;

  if (h_idx < n_q_heads) {
    float* qh = Q + (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + h_idx) * 64u;
    const float x0 = qh[lane];
    const float x1 = qh[lane + 32];
    float o[2] = {x0 * cs - x1 * sn, x0 * sn + x1 * cs};
    if (!is_swa && kv_quant_mode != 0) {
      kps::keel::tq_kv::dev_fwht64_wave32_strided(o, lane, /*inverse=*/false);
    }
    qh[lane] = o[0];
    qh[lane + 32] = o[1];
    return;
  }

  const int32_t kvh = h_idx - n_q_heads;
  if (kvh >= n_kv_heads) return;

  const float* kh = K_in + (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + kvh) * 64u;
  const float* vh = V_in + (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + kvh) * 64u;
  const float kx0 = kh[lane];
  const float kx1 = kh[lane + 32];
  float ko[2] = {kx0 * cs - kx1 * sn, kx0 * sn + kx1 * cs};
  float vo[2] = {vh[lane], vh[lane + 32]};

  if (is_swa) {
    const int32_t rp = rm.pos % swa_ring;
    const size_t base =
        (((static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(max_slots) + rm.slot) *
              static_cast<size_t>(n_kv_heads) +
          kvh) *
             static_cast<size_t>(swa_ring) +
         rp) *
        64u;
    swa_k_pool[base + lane] = dev_f32_to_f16(ko[0]);
    swa_k_pool[base + lane + 32] = dev_f32_to_f16(ko[1]);
    swa_v_pool[base + lane] = dev_f32_to_f16(vo[0]);
    swa_v_pool[base + lane + 32] = dev_f32_to_f16(vo[1]);
    return;
  }

  // Global Paged KV scatter.
  const int32_t page_logical = rm.pos / page_tokens;
  const int32_t in_page = rm.pos - page_logical * page_tokens;
  const int32_t phys_page =
      page_table[static_cast<size_t>(rm.slot) * static_cast<size_t>(max_pages_per_slot) + page_logical];
  if (phys_page < 0 || phys_page >= total_pages) return;

  const size_t head_slot_idx =
      ((static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(total_pages) + phys_page) *
           static_cast<size_t>(n_kv_heads) +
       kvh) *
          static_cast<size_t>(page_tokens) +
      in_page;

  if (kv_quant_mode == 0) {
    // FP16: 128 bytes/head
    uint16_t* kd = reinterpret_cast<uint16_t*>(glob_k_pool + head_slot_idx * 128u);
    uint16_t* vd = reinterpret_cast<uint16_t*>(glob_v_pool + head_slot_idx * 128u);
    kd[lane] = dev_f32_to_f16(ko[0]);
    kd[lane + 32] = dev_f32_to_f16(ko[1]);
    vd[lane] = dev_f32_to_f16(vo[0]);
    vd[lane + 32] = dev_f32_to_f16(vo[1]);
    return;
  }

  // Rotate K & V via 64-dim FWHT for TQ8 / TQ4.
  kps::keel::tq_kv::dev_fwht64_wave32_strided(ko, lane, /*inverse=*/false);
  kps::keel::tq_kv::dev_fwht64_wave32_strided(vo, lane, /*inverse=*/false);

  if (kv_quant_mode == 1) {
    // TQ8: 64 bytes/head + FP16 scale
    auto write_tq8 = [&](const float u[2], uint8_t* dst, uint16_t* sc_dst) __attribute__((always_inline)) {
      float amax = fmaxf(fabsf(u[0]), fabsf(u[1]));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      const int32_t q0 = min(127, max(-127, __float2int_rn(u[0] * inv_sc)));
      const int32_t q1 = min(127, max(-127, __float2int_rn(u[1] * inv_sc)));
      dst[lane] = static_cast<uint8_t>(static_cast<int8_t>(q0));
      dst[lane + 32] = static_cast<uint8_t>(static_cast<int8_t>(q1));
      if (lane == 0) *sc_dst = dev_f32_to_f16(sc);
    };
    write_tq8(ko, glob_k_pool + head_slot_idx * 64u, glob_k_scales + head_slot_idx);
    write_tq8(vo, glob_v_pool + head_slot_idx * 64u, glob_v_scales + head_slot_idx);
    return;
  }

  // TQ4: 32 bytes/head + FP16 scale (unbiased key projection scale, MSE value scale).
  __shared__ uint8_t s_q[64];
  auto write_tq4 = [&](const float u[2], bool is_key, uint8_t* dst, uint16_t* sc_dst) __attribute__((always_inline)) {
    float uu = fmaf(u[0], u[0], u[1] * u[1]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) uu += __shfl_xor(uu, off, 32);
    const float rms = sqrtf(uu * (1.0f / 64.0f));
    if (!(rms > 1e-12f)) {
      dst[lane] = 0u;
      if (lane == 0) *sc_dst = 0u;
      return;
    }
    const float inv_rms = 1.0f / rms;
    const uint32_t q0 = kps::keel::tq_kv::dev_tq4_quantize(u[0] * inv_rms);
    const uint32_t q1 = kps::keel::tq_kv::dev_tq4_quantize(u[1] * inv_rms);
    const float c0 = kps::keel::tq_kv::dev_tq4_centroid(q0);
    const float c1 = kps::keel::tq_kv::dev_tq4_centroid(q1);
    float uz = fmaf(u[0], c0, u[1] * c1);
    float zz = fmaf(c0, c0, c1 * c1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      uz += __shfl_xor(uz, off, 32);
      zz += __shfl_xor(zz, off, 32);
    }
    const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                               : ((zz > 1e-12f) ? (uz / zz) : rms);
    s_q[lane] = static_cast<uint8_t>(q0);
    s_q[lane + 32] = static_cast<uint8_t>(q1);
    __syncthreads();
    dst[lane] = static_cast<uint8_t>((s_q[2 * lane] & 0x0fu) | ((s_q[2 * lane + 1] & 0x0fu) << 4u));
    __syncthreads();
    if (lane == 0) *sc_dst = dev_f32_to_f16(alpha);
  };
  write_tq4(ko, true, glob_k_pool + head_slot_idx * 32u, glob_k_scales + head_slot_idx);
  write_tq4(vo, false, glob_v_pool + head_slot_idx * 32u, glob_v_scales + head_slot_idx);
}

// ---------------------------------------------------------------------------
// 7A. Decode / Ragged Verify Split-KV Attention (hd=64, GQA 8:1, FP16/TQ8/TQ4).
// Grid: (n_q_heads, M_decode, n_splits), Block: 32 (1 Wave32).
// Lane holds dims (2*lane, 2*lane + 1) across all modes for coalesced loads.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_hearth_attn_decode_splitkv(
    const float* __restrict__ Q,
    const HearthRowMeta* __restrict__ row_meta,
    const int32_t* __restrict__ page_table,
    const uint16_t* __restrict__ swa_k_pool,
    const uint16_t* __restrict__ swa_v_pool,
    const uint8_t* __restrict__ glob_k_pool,
    const uint8_t* __restrict__ glob_v_pool,
    const uint16_t* __restrict__ glob_k_scales,
    const uint16_t* __restrict__ glob_v_scales,
    float* __restrict__ split_o,    // [M_decode, H, n_splits, 64]
    float* __restrict__ split_ml,   // [M_decode, H, n_splits, 2]
    int32_t M_decode,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t is_swa,
    int32_t layer_pool_idx,
    int32_t max_slots,
    int32_t sliding_window,
    int32_t swa_ring,
    int32_t max_pages_per_slot,
    int32_t total_pages,
    int32_t page_tokens,
    int32_t kv_quant_mode,
    int32_t n_splits) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (qh >= n_q_heads || m >= M_decode || sp >= n_splits) return;

  const HearthRowMeta rm = row_meta[m];
  const int32_t t_end = rm.pos + 1;
  const int32_t t_win_start = is_swa ? max(0, t_end - sliding_window) : 0;
  const int32_t span = t_end - t_win_start;
  const int32_t chunk = (span + n_splits - 1) / n_splits;
  const int32_t t0 = t_win_start + sp * chunk;
  const int32_t t1 = min(t_end, t0 + chunk);

  const size_t sp_idx =
      (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * static_cast<size_t>(n_splits) + sp;

  if (t0 >= t1) {
    split_o[sp_idx * 64u + 2 * lane] = 0.0f;
    split_o[sp_idx * 64u + 2 * lane + 1] = 0.0f;
    if (lane == 0) {
      split_ml[sp_idx * 2u] = -1e30f;
      split_ml[sp_idx * 2u + 1] = 0.0f;
    }
    return;
  }

  const int32_t kvh = qh / (n_q_heads / n_kv_heads);
  const float* q_ptr = Q + (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u;
  constexpr float kInvSqrt64 = 0.125f;
  const float q0 = q_ptr[2 * lane] * kInvSqrt64;
  const float q1 = q_ptr[2 * lane + 1] * kInvSqrt64;

  float mx = -1e30f;
  float den = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  if (is_swa) {
    const size_t slot_base =
        ((static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(max_slots) + rm.slot) *
             static_cast<size_t>(n_kv_heads) +
         kvh) *
        static_cast<size_t>(swa_ring);
    for (int32_t t = t0; t < t1; ++t) {
      const int32_t rp = t % swa_ring;
      const size_t off = (slot_base + rp) * 64u + 2 * lane;
      const float k0 = dev_f16_to_f32(swa_k_pool[off]);
      const float k1 = dev_f16_to_f32(swa_k_pool[off + 1]);
      float dot = fmaf(q0, k0, q1 * k1);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
      const float new_mx = fmaxf(mx, dot);
      const float alpha = __expf(mx - new_mx);
      const float p = __expf(dot - new_mx);
      const float v0 = dev_f16_to_f32(swa_v_pool[off]);
      const float v1 = dev_f16_to_f32(swa_v_pool[off + 1]);
      o0 = fmaf(o0, alpha, p * v0);
      o1 = fmaf(o1, alpha, p * v1);
      den = fmaf(den, alpha, p);
      mx = new_mx;
    }
  } else {
    const int32_t* pt = page_table + static_cast<size_t>(rm.slot) * static_cast<size_t>(max_pages_per_slot);
    const size_t layer_page_base = static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(total_pages);
    const float tq4_lut = kps::keel::tq_kv::dev_tq4_lut_init(lane);
    int32_t cur_lp = -1;
    size_t cur_page_head_base = 0;

    for (int32_t t = t0; t < t1; ++t) {
      const int32_t lp = t / page_tokens;
      const int32_t ip = t - lp * page_tokens;
      if (lp != cur_lp) {
        cur_lp = lp;
        const int32_t pp = pt[lp];
        cur_page_head_base =
            ((layer_page_base + pp) * static_cast<size_t>(n_kv_heads) + kvh) *
            static_cast<size_t>(page_tokens);
      }
      const size_t hs = cur_page_head_base + ip;
      float k0, k1, v0, v1;
      if (kv_quant_mode == 0) {
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(glob_k_pool + hs * 128u) + 2 * lane;
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(glob_v_pool + hs * 128u) + 2 * lane;
        k0 = dev_f16_to_f32(kp[0]); k1 = dev_f16_to_f32(kp[1]);
        v0 = dev_f16_to_f32(vp[0]); v1 = dev_f16_to_f32(vp[1]);
      } else if (kv_quant_mode == 1) {
        const float ksc = dev_f16_to_f32(glob_k_scales[hs]);
        const float vsc = dev_f16_to_f32(glob_v_scales[hs]);
        const float2 kv = kps::keel::tq_kv::dev_tq8_unpack2_f32(
            dev_ld_u16(glob_k_pool + hs * 64u + 2 * lane), ksc);
        const float2 vv = kps::keel::tq_kv::dev_tq8_unpack2_f32(
            dev_ld_u16(glob_v_pool + hs * 64u + 2 * lane), vsc);
        k0 = kv.x; k1 = kv.y; v0 = vv.x; v1 = vv.y;
      } else {
        const float ksc = dev_f16_to_f32(glob_k_scales[hs]);
        const float vsc = dev_f16_to_f32(glob_v_scales[hs]);
        const float2 kv = kps::keel::tq_kv::dev_tq4_unpack2_lut_f32(glob_k_pool[hs * 32u + lane], tq4_lut, ksc);
        const float2 vv = kps::keel::tq_kv::dev_tq4_unpack2_lut_f32(glob_v_pool[hs * 32u + lane], tq4_lut, vsc);
        k0 = kv.x; k1 = kv.y; v0 = vv.x; v1 = vv.y;
      }

      float dot = fmaf(q0, k0, q1 * k1);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
      const float new_mx = fmaxf(mx, dot);
      const float alpha = __expf(mx - new_mx);
      const float p = __expf(dot - new_mx);
      o0 = fmaf(o0, alpha, p * v0);
      o1 = fmaf(o1, alpha, p * v1);
      den = fmaf(den, alpha, p);
      mx = new_mx;
    }
  }

  split_o[sp_idx * 64u + 2 * lane] = o0;
  split_o[sp_idx * 64u + 2 * lane + 1] = o1;
  if (lane == 0) {
    split_ml[sp_idx * 2u] = mx;
    split_ml[sp_idx * 2u + 1] = den;
  }
}

// ---------------------------------------------------------------------------
// 7B. Decode Split-KV Reduce + Attention Sinks + Fused inv_fwht64.
// Grid: (n_q_heads, M_decode, 1), Block: 32 (1 Wave32).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_hearth_attn_decode_reduce(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    const float* __restrict__ attn_sinks,   // [n_q_heads]
    float* __restrict__ O_out,              // [M_total, n_q_heads * 64]
    uint16_t* __restrict__ O_bf16,          // optional [M_total, n_q_heads * 64]
    int32_t M_decode,
    int32_t n_q_heads,
    int32_t n_splits,
    int32_t apply_inv_fwht) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (qh >= n_q_heads || m >= M_decode) return;

  // Initialize softmax accumulator with per-head attention sink logit!
  float mx = attn_sinks[qh];
  float den = 1.0f;  // exp(sink - sink) == 1.0
  float o0 = 0.0f;
  float o1 = 0.0f;

  const size_t base_sp =
      (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * static_cast<size_t>(n_splits);
  for (int32_t sp = 0; sp < n_splits; ++sp) {
    const size_t si = base_sp + sp;
    const float sm = split_ml[si * 2u];
    const float sl = split_ml[si * 2u + 1];
    if (sl <= 0.0f) continue;
    const float new_mx = fmaxf(mx, sm);
    const float alpha = __expf(mx - new_mx);
    const float beta = __expf(sm - new_mx);
    o0 = fmaf(o0, alpha, beta * split_o[si * 64u + 2 * lane]);
    o1 = fmaf(o1, alpha, beta * split_o[si * 64u + 2 * lane + 1]);
    den = fmaf(den, alpha, beta * sl);
    mx = new_mx;
  }

  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  float2 ov = make_float2(o0 * inv_den, o1 * inv_den);
  if (apply_inv_fwht) {
    kps::keel::tq_kv::dev_fwht64_wave32_contig(ov, lane, /*inverse=*/true);
  }

  const size_t out_off = (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u + 2 * lane;
  O_out[out_off] = ov.x;
  O_out[out_off + 1] = ov.y;
  if (O_bf16) {
    O_bf16[out_off] = dev_f32_to_bf16_rn(ov.x);
    O_bf16[out_off + 1] = dev_f32_to_bf16_rn(ov.y);
  }
}

// ---------------------------------------------------------------------------
// 8. Prefill Wave32 BF16 WMMA FlashAttn-2 (hd=64, Attention Sinks, Fused inv_fwht64).
// 1 Block (128 threads = 4 Wave32s) processes 64 Q rows (16 Q rows/wave) of 1 Q head
// against 32-token KV tiles in BF16 LDS using hardware 16x16x16 BF16 WMMA!
// Grid: (num_prefill_tiles, n_q_heads, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_attn_prefill_flash(
    const float* __restrict__ Q,
    const HearthPrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ page_table,
    const uint16_t* __restrict__ swa_k_pool,
    const uint16_t* __restrict__ swa_v_pool,
    const uint8_t* __restrict__ glob_k_pool,
    const uint8_t* __restrict__ glob_v_pool,
    const uint16_t* __restrict__ glob_k_scales,
    const uint16_t* __restrict__ glob_v_scales,
    const float* __restrict__ attn_sinks,
    float* __restrict__ O_out,
    uint16_t* __restrict__ O_bf16,
    int32_t num_tiles,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t is_swa,
    int32_t layer_pool_idx,
    int32_t max_slots,
    int32_t sliding_window,
    int32_t swa_ring,
    int32_t max_pages_per_slot,
    int32_t total_pages,
    int32_t page_tokens,
    int32_t kv_quant_mode) {
  const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  if (tile_idx >= num_tiles || qh >= n_q_heads) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0..3 (each wave owns 16 Q rows)
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t gqa = n_q_heads / n_kv_heads;
  const int32_t kvh = qh / gqa;

  const HearthPrefillTile tile = tiles[tile_idx];
  const int32_t rcnt = tile.row_count;  // 1..64
  const int32_t wave_r0 = wave * 16;
  const int32_t max_pos = tile.first_pos + rcnt - 1;
  const int32_t t_start = is_swa ? max(0, tile.first_pos - sliding_window + 1) : 0;
  const int32_t t_end = max_pos + 1;

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  // Shared LDS union: KV/P tiles (14.5 KiB) during attention loop, then F32 output
  // staging (4 waves x 8 rows x 64 dims = 8 KiB) for race-free Wave32 inv_fwht64!
  __shared__ union {
    struct {
      uint16_t sK[32][72];
      uint16_t sV_T[64][40];
      uint16_t sP[4][16][40];
    } kv;
    float sOut[4][8][64];
  } smem;
  auto& sK = smem.kv.sK;
  auto& sV_T = smem.kv.sV_T;
  auto& sP = smem.kv.sP;

  // Load scaled Q[16, 64] for this wave directly into 4 WMMA BF16 fragments (zero LDS!).
  constexpr float kInvSqrt64 = 0.125f;
  bf16_vec16_t q_frag[4];
  {
    const int32_t qr = wave_r0 + l16;
    if (qr < rcnt) {
      const float* qp = Q + (static_cast<size_t>(tile.row_start + qr) * static_cast<size_t>(n_q_heads) + qh) * 64u;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          q_frag[d][e] = static_cast<short>(dev_f32_to_bf16_rn(qp[d * 16 + e] * kInvSqrt64));
        }
      }
    } else {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int e = 0; e < 16; ++e) q_frag[d][e] = 0;
      }
    }
  }

  f32_vec8_t o_acc[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const float sink_val = attn_sinks[qh];
  float mx[8], den[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    mx[k] = sink_val;
    den[k] = 1.0f;
  }

  const int32_t* pt = page_table + static_cast<size_t>(tile.slot) * static_cast<size_t>(max_pages_per_slot);
  const size_t swa_slot_base =
      ((static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(max_slots) + tile.slot) *
           static_cast<size_t>(n_kv_heads) +
       kvh) *
      static_cast<size_t>(swa_ring);
  const size_t glob_layer_base = static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(total_pages);
  const float tq4_lut = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  for (int32_t kb = t_start; kb < t_end; kb += 32) {
    const int32_t klen = min(32, t_end - kb);
    // 4 waves x 32 lanes load 32 KV tokens x 64 dims (8 tokens/wave, 2 dims/lane).
    for (int32_t kt = wave; kt < 32; kt += 4) {
      uint16_t k0b = 0u, k1b = 0u, v0b = 0u, v1b = 0u;
      if (kt < klen) {
        const int32_t t = kb + kt;
        float k0v, k1v, v0v, v1v;
        if (is_swa) {
          const int32_t rp = t % swa_ring;
          const size_t off = (swa_slot_base + rp) * 64u + 2 * lane;
          k0v = dev_f16_to_f32(swa_k_pool[off]);
          k1v = dev_f16_to_f32(swa_k_pool[off + 1]);
          v0v = dev_f16_to_f32(swa_v_pool[off]);
          v1v = dev_f16_to_f32(swa_v_pool[off + 1]);
        } else {
          const int32_t lp = t / page_tokens;
          const int32_t ip = t - lp * page_tokens;
          const int32_t pp = pt[lp];
          const size_t hs =
              ((glob_layer_base + pp) * static_cast<size_t>(n_kv_heads) + kvh) *
                  static_cast<size_t>(page_tokens) +
              ip;
          if (kv_quant_mode == 0) {
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(glob_k_pool + hs * 128u) + 2 * lane;
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(glob_v_pool + hs * 128u) + 2 * lane;
            k0v = dev_f16_to_f32(kp[0]); k1v = dev_f16_to_f32(kp[1]);
            v0v = dev_f16_to_f32(vp[0]); v1v = dev_f16_to_f32(vp[1]);
          } else if (kv_quant_mode == 1) {
            const float ksc = dev_f16_to_f32(glob_k_scales[hs]);
            const float vsc = dev_f16_to_f32(glob_v_scales[hs]);
            const float2 kv = kps::keel::tq_kv::dev_tq8_unpack2_f32(
                dev_ld_u16(glob_k_pool + hs * 64u + 2 * lane), ksc);
            const float2 vv = kps::keel::tq_kv::dev_tq8_unpack2_f32(
                dev_ld_u16(glob_v_pool + hs * 64u + 2 * lane), vsc);
            k0v = kv.x; k1v = kv.y; v0v = vv.x; v1v = vv.y;
          } else {
            const float ksc = dev_f16_to_f32(glob_k_scales[hs]);
            const float vsc = dev_f16_to_f32(glob_v_scales[hs]);
            const float2 kv = kps::keel::tq_kv::dev_tq4_unpack2_lut_f32(glob_k_pool[hs * 32u + lane], tq4_lut, ksc);
            const float2 vv = kps::keel::tq_kv::dev_tq4_unpack2_lut_f32(glob_v_pool[hs * 32u + lane], tq4_lut, vsc);
            k0v = kv.x; k1v = kv.y; v0v = vv.x; v1v = vv.y;
          }
        }
        k0b = dev_f32_to_bf16_rn(k0v);
        k1b = dev_f32_to_bf16_rn(k1v);
        v0b = dev_f32_to_bf16_rn(v0v);
        v1b = dev_f32_to_bf16_rn(v1v);
      }
      sK[kt][2 * lane] = k0b;
      sK[kt][2 * lane + 1] = k1b;
      sV_T[2 * lane][kt] = v0b;
      sV_T[2 * lane + 1][kt] = v1b;
    }
    __syncthreads();

    // 1. Hardware BF16 WMMA: S[16, 32] = Q[16, 64] @ K[32, 64]^T
    f32_vec8_t s_lo = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t s_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const bf16_vec16_t klo = dev_ld_bf16_frag16(&sK[l16][d * 16]);
      const bf16_vec16_t khi = dev_ld_bf16_frag16(&sK[16 + l16][d * 16]);
      s_lo = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[d], klo, s_lo);
      s_hi = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[d], khi, s_hi);
    }

    // 2. Causal + SWA mask + online softmax across 16 lanes (l16 = KV col 0..15).
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t row_in_wave = k * 2 + lhi;
      const int32_t qr = wave_r0 + row_in_wave;
      const int32_t qpos = tile.first_pos + qr;
      const int32_t t_lo = kb + l16;
      const int32_t t_hi = kb + 16 + l16;
      const bool v_lo = (qr < rcnt) && (l16 < klen) && (t_lo <= qpos) &&
                        (!is_swa || t_lo >= qpos - sliding_window + 1);
      const bool v_hi = (qr < rcnt) && (16 + l16 < klen) && (t_hi <= qpos) &&
                        (!is_swa || t_hi >= qpos - sliding_window + 1);
      const float slo = v_lo ? s_lo[k] : -1e30f;
      const float shi = v_hi ? s_hi[k] : -1e30f;

      float rmax = fmaxf(slo, shi);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 16));

      const float new_mx = fmaxf(mx[k], rmax);
      const float alpha = __expf(mx[k] - new_mx);
      const float plo = v_lo ? __expf(slo - new_mx) : 0.0f;
      const float phi = v_hi ? __expf(shi - new_mx) : 0.0f;

      float rsum = plo + phi;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) rsum += __shfl_xor(rsum, off, 16);

      den[k] = fmaf(den[k], alpha, rsum);
      mx[k] = new_mx;
#pragma unroll
      for (int d = 0; d < 4; ++d) o_acc[d][k] *= alpha;

      sP[wave][row_in_wave][l16] = dev_f32_to_bf16_rn(plo);
      sP[wave][row_in_wave][16 + l16] = dev_f32_to_bf16_rn(phi);
    }
    __syncthreads();

    // 3. Hardware BF16 WMMA: O[16, 64] += P[16, 32] @ V[32, 64]
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const bf16_vec16_t p_frag = dev_ld_bf16_frag16(&sP[wave][l16][ks * 16]);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const bf16_vec16_t v_frag = dev_ld_bf16_frag16(&sV_T[d * 16 + l16][ks * 16]);
        o_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[d]);
      }
    }
    __syncthreads();
  }

  // Normalize and write out (with fused inv_fwht64 via LDS transpose when TQ4/TQ8!).
  const bool apply_inv_fwht = (!is_swa && kv_quant_mode != 0);
  if (!apply_inv_fwht) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t qr = wave_r0 + k * 2 + lhi;
      if (qr >= rcnt) continue;
      const float inv_d = (den[k] > 0.0f) ? (1.0f / den[k]) : 0.0f;
      const size_t base =
          (static_cast<size_t>(tile.row_start + qr) * static_cast<size_t>(n_q_heads) + qh) * 64u;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float v = o_acc[d][k] * inv_d;
        const size_t idx = base + d * 16 + l16;
        O_out[idx] = v;
        if (O_bf16) O_bf16[idx] = dev_f32_to_bf16_rn(v);
      }
    }
  } else {
    // Race-free LDS staging (2 halves of 8 rows/wave) for exact Wave32 inv_fwht64!
    for (int half = 0; half < 2; ++half) {
      const int k_base = half * 4;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int k = k_base + kk;
        const int row_in_half = kk * 2 + lhi;  // 0..7
        const float inv_d = (den[k] > 0.0f) ? (1.0f / den[k]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          smem.sOut[wave][row_in_half][d * 16 + l16] = o_acc[d][k] * inv_d;
        }
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int32_t qr = wave_r0 + half * 8 + r;
        if (qr >= rcnt) break;
        float2 ov = make_float2(smem.sOut[wave][r][2 * lane], smem.sOut[wave][r][2 * lane + 1]);
        kps::keel::tq_kv::dev_fwht64_wave32_contig(ov, lane, /*inverse=*/true);
        const size_t base =
            (static_cast<size_t>(tile.row_start + qr) * static_cast<size_t>(n_q_heads) + qh) * 64u;
        O_out[base + 2 * lane] = ov.x;
        O_out[base + 2 * lane + 1] = ov.y;
        if (O_bf16) {
          O_bf16[base + 2 * lane] = dev_f32_to_bf16_rn(ov.x);
          O_bf16[base + 2 * lane + 1] = dev_f32_to_bf16_rn(ov.y);
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// 9B. Multi-CU Parallel F32 Router GEMV + Top-4 Softmax (5x faster at small M!).
// Grid GEMV: (ceil(E / 4), M, 1), Block: 128 (4 waves, 1 wave/expert, float4 loads).
// Grid Top4: (M, 1, 1), Block: 32 (1 wave selects exact Top-4 + softmax).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_router_f32_gemv(
    const float* __restrict__ X,
    const float* __restrict__ W_router,
    const float* __restrict__ b_router,
    float* __restrict__ router_logits,
    int32_t M,
    int32_t D,
    int32_t E) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t e = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (e >= E || m >= M) return;

  const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* w_row = W_router + static_cast<size_t>(e) * static_cast<size_t>(D);
  float acc = 0.0f;
  for (int32_t col = lane * 4; col < D; col += 128) {
    const float4 w4 = *reinterpret_cast<const float4*>(w_row + col);
    const float4 x4 = *reinterpret_cast<const float4*>(x_row + col);
    acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  if (lane == 0) {
    float v = acc + (b_router ? b_router[e] : 0.0f);
    if (!(v == v)) v = -1e29f;
    router_logits[static_cast<size_t>(m) * static_cast<size_t>(E) + e] = v;
  }
}

__global__ void __launch_bounds__(32) k_hearth_router_top4_softmax(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    int32_t E) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  const float* lg = router_logits + static_cast<size_t>(m) * static_cast<size_t>(E);
  const int32_t e0 = lane * 4;
  float sc[4] = {
      (e0 + 0 < E) ? lg[e0 + 0] : -1e30f,
      (e0 + 1 < E) ? lg[e0 + 1] : -1e30f,
      (e0 + 2 < E) ? lg[e0 + 2] : -1e30f,
      (e0 + 3 < E) ? lg[e0 + 3] : -1e30f};
  int32_t win_ids[4];
  float win_vals[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float bv = sc[0];
    int32_t bi = e0;
    if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
    if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
    if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    win_ids[k] = bi;
    win_vals[k] = bv;
    if ((bi >> 2) == lane) sc[bi & 3] = -1e30f;
  }
  if (lane == 0) {
    const float max_v = fmaxf(fmaxf(win_vals[0], win_vals[1]), fmaxf(win_vals[2], win_vals[3]));
    float ex[4];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ex[k] = __expf(win_vals[k] - max_v);
      sum += ex[k];
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.25f;
    int32_t* id_out = topk_ids + static_cast<size_t>(m) * 4u;
    float* w_out = topk_weights + static_cast<size_t>(m) * 4u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      id_out[k] = win_ids[k];
      w_out[k] = ex[k] * inv_s;
    }
  }
}

// ---------------------------------------------------------------------------
// 9. Fused F32 Router (D -> 128 + bias) + Exact Top-4 Softmax.
// Grid: (M, 1, 1), Block: 128 (1 thread per expert!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_router_f32_top4(
    const float* __restrict__ X,           // [M, D]
    const float* __restrict__ W_router,    // [E, D] F32
    const float* __restrict__ b_router,    // [E] F32
    int32_t* __restrict__ topk_ids,        // [M, 4]
    float* __restrict__ topk_weights,      // [M, 4]
    int32_t M,
    int32_t D,
    int32_t E) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t e = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  __shared__ float sX[2880];
  __shared__ float sLogits[128];

  const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(D);
  for (int32_t c = e; c < D; c += 128) sX[c] = x_row[c];
  __syncthreads();

  float lg = -1e30f;
  if (e < E) {
    lg = b_router ? b_router[e] : 0.0f;
    const float* w_row = W_router + static_cast<size_t>(e) * static_cast<size_t>(D);
    int32_t c = 0;
    for (; c + 3 < D; c += 4) {
      const float4 w4 = *reinterpret_cast<const float4*>(w_row + c);
      lg = fmaf(w4.x, sX[c + 0], lg);
      lg = fmaf(w4.y, sX[c + 1], lg);
      lg = fmaf(w4.z, sX[c + 2], lg);
      lg = fmaf(w4.w, sX[c + 3], lg);
    }
    for (; c < D; ++c) lg = fmaf(w_row[c], sX[c], lg);
    if (!(lg == lg)) lg = -1e29f;
  }
  sLogits[e] = lg;
  __syncthreads();

  // Wave 0 selects exact Top-4 (smallest expert ID breaks ties) and applies softmax.
  if (e < 32) {
    const int32_t lane = e;
    const int32_t e0 = lane * 4;
    float sc[4] = {sLogits[e0 + 0], sLogits[e0 + 1], sLogits[e0 + 2], sLogits[e0 + 3]};
    int32_t win_ids[4];
    float win_vals[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float bv = sc[0];
      int32_t bi = e0;
      if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
      if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
      if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      win_ids[k] = bi;
      win_vals[k] = bv;
      if ((bi >> 2) == lane) sc[bi & 3] = -1e30f;
    }
    if (lane == 0) {
      const float max_v = fmaxf(fmaxf(win_vals[0], win_vals[1]), fmaxf(win_vals[2], win_vals[3]));
      float ex[4];
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ex[k] = __expf(win_vals[k] - max_v);
        sum += ex[k];
      }
      const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.25f;
      int32_t* id_out = topk_ids + static_cast<size_t>(m) * 4u;
      float* w_out = topk_weights + static_cast<size_t>(m) * 4u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        id_out[k] = win_ids[k];
        w_out[k] = ex[k] * inv_s;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 10. GPU MoE Bucket & Tile Ticket Builder (Zero Host Sync!).
// Packs M*4 routed slots by expert_id and emits tiled tickets (tile_max = 8 or 64).
// Grid: (1, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_moe_bucket_build(
    const int32_t* __restrict__ topk_ids,   // [M * 4]
    HearthMoeTicket* __restrict__ tickets,  // [max_tickets]
    int32_t* __restrict__ bucket_token,     // [M * 4]
    int32_t* __restrict__ bucket_slot,      // [M * 4]
    int32_t* __restrict__ d_num_tickets,
    int32_t M,
    int32_t E,
    int32_t tile_max) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t sCount[128];
  __shared__ int32_t sOff[128];
  __shared__ int32_t sCursor[128];
  __shared__ int32_t sTileCount[128];
  __shared__ int32_t sTileOff[128];

  sCount[tid] = 0;
  __syncthreads();

  const int32_t total = M * 4;
  for (int32_t s = tid; s < total; s += 128) {
    const int32_t ex = topk_ids[s];
    if (ex >= 0 && ex < E) atomicAdd(&sCount[ex], 1);
  }
  __syncthreads();

  const int32_t c = (tid < E) ? sCount[tid] : 0;
  sTileCount[tid] = (c > 0) ? ((c + tile_max - 1) / tile_max) : 0;
  __syncthreads();

  if (tid == 0) {
    int32_t off = 0;
    int32_t toff = 0;
    for (int32_t e = 0; e < 128; ++e) {
      sOff[e] = off;
      sCursor[e] = off;
      off += sCount[e];
      sTileOff[e] = toff;
      toff += sTileCount[e];
    }
    *d_num_tickets = toff;
  }
  __syncthreads();

  // Scatter (token, slot) into per-expert buckets.
  for (int32_t s = tid; s < total; s += 128) {
    const int32_t ex = topk_ids[s];
    if (ex >= 0 && ex < E) {
      const int32_t pos = atomicAdd(&sCursor[ex], 1);
      bucket_token[pos] = s >> 2;
      bucket_slot[pos] = s;
    }
  }

  // Emit tickets for expert `tid`.
  if (tid < E && c > 0) {
    const int32_t nt = sTileCount[tid];
    const int32_t base_t = sTileOff[tid];
    const int32_t base_o = sOff[tid];
    for (int32_t t = 0; t < nt; ++t) {
      const int32_t start = t * tile_max;
      const int32_t cnt = min(tile_max, c - start);
      tickets[base_t + t] = HearthMoeTicket{tid, base_o + start, cnt, 0};
    }
  }
}

// ---------------------------------------------------------------------------
// 11. SOA 16-Byte-Aligned MXFP4 MoE Kernels (sPair[256] + Hardware fdot2!)
// Layout per expert:
//   W_qs: [rows, nblk * 16] uint8_t  (16-byte aligned per 32-elem block)
//   W_sc: [rows, sc_row_stride] uint8_t (1 byte E8M0 scale/block, 16B padded)
// ---------------------------------------------------------------------------

// 11A-1. Lean M==1 SOA MXFP4 MoE W13 (Gate + Up + Biases + Clamped SwiGLU).
// Grid: (ceil(inter / 4), 4, 1), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) k_hearth_moe_w13_mxfp4_soa_m1(
    const uint8_t* __restrict__ Wg_qs,
    const uint8_t* __restrict__ Wg_sc,
    const float* __restrict__ b_gate,
    const uint8_t* __restrict__ Wu_qs,
    const uint8_t* __restrict__ Wu_sc,
    const float* __restrict__ b_up,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const float* __restrict__ X,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t inter,
    float swiglu_alpha,
    float swiglu_limit) {
  using kps::keel::gpu_compat::fp16_vec2_t;
  __shared__ fp16_vec2_t sPair[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  __syncthreads();

  const int32_t k_slot = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_i = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row_i >= inter) return;

  const int32_t e = topk_ids[k_slot];
  const int32_t nblk = D >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint32_t* gq = reinterpret_cast<const uint32_t*>(
      Wg_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(row_i) * qs_row_bytes);
  const uint32_t* uq = reinterpret_cast<const uint32_t*>(
      Wu_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(row_i) * qs_row_bytes);
  const uint8_t* gs = Wg_sc + static_cast<size_t>(e) * sc_expert_stride +
                      static_cast<size_t>(row_i) * static_cast<size_t>(sc_row_stride);
  const uint8_t* us = Wu_sc + static_cast<size_t>(e) * sc_expert_stride +
                      static_cast<size_t>(row_i) * static_cast<size_t>(sc_row_stride);

  const int32_t grp = lane >> 2;  // 0..7
  const int32_t q = lane & 3;     // 0..3

  float ag = 0.0f, au = 0.0f;
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const uint32_t g4 = gq[b * 4 + q];
    const uint32_t u4 = uq[b * 4 + q];
    const float scg = dev_mxfp4_half_scale(gs[b]);
    const float scu = dev_mxfp4_half_scale(us[b]);
    const int32_t col = (b << 5) + q * 4;
    const float4 xlo = *reinterpret_cast<const float4*>(X + col);
    const float4 xhi = *reinterpret_cast<const float4*>(X + col + 16);
    fp16_vec2_t xp[4];
    dev_pack_f4x2_to_fp16x2(xlo, xhi, xp);
    ag = fmaf(scg, dev_dot_mxfp4x8_fdot2(g4, sPair, xp), ag);
    au = fmaf(scu, dev_dot_mxfp4x8_fdot2(u4, sPair, xp), au);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    ag += __shfl_xor(ag, off, 32);
    au += __shfl_xor(au, off, 32);
  }
  if (lane == 0) {
    const float bg = b_gate ? b_gate[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
    const float bu = b_up ? b_up[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
    mid_out[static_cast<size_t>(k_slot) * static_cast<size_t>(inter) + row_i] =
        dev_hearth_swiglu(ag + bg, au + bu, swiglu_alpha, swiglu_limit);
  }
}

// 11A-2. Lean M==1 2-Row-Per-Wave SOA MXFP4 MoE W2 (37 VGPRs, 322+ GB/s on gfx1151!).
// Grid: (ceil(D / 8), 4, 1), Block: 128.
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_m1(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const float* __restrict__ mid_in,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ down_out,
    int32_t inter,
    int32_t D) {
  using kps::keel::gpu_compat::fp16_vec2_t;
  __shared__ fp16_vec2_t sPair[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  __syncthreads();

  const int32_t k_slot = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (r0 >= D) return;
  const bool has1 = (r0 + 1 < D);

  const int32_t e = topk_ids[k_slot];
  const int32_t nblk = inter >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint32_t* dq0 = reinterpret_cast<const uint32_t*>(
      Wd_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(r0) * qs_row_bytes);
  const uint32_t* dq1 = has1 ? (dq0 + nblk * 4) : dq0;
  const uint8_t* ds0 = Wd_sc + static_cast<size_t>(e) * sc_expert_stride +
                       static_cast<size_t>(r0) * static_cast<size_t>(sc_row_stride);
  const uint8_t* ds1 = has1 ? (ds0 + sc_row_stride) : ds0;
  const float* m0 = mid_in + static_cast<size_t>(k_slot) * static_cast<size_t>(inter);

  const int32_t grp = lane >> 2;
  const int32_t q = lane & 3;

  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const uint32_t v0 = dq0[b * 4 + q];
    const uint32_t v1 = dq1[b * 4 + q];
    const float sc0 = dev_mxfp4_half_scale(ds0[b]);
    const float sc1 = dev_mxfp4_half_scale(ds1[b]);
    const int32_t col = (b << 5) + q * 4;
    const float4 xlo = *reinterpret_cast<const float4*>(m0 + col);
    const float4 xhi = *reinterpret_cast<const float4*>(m0 + col + 16);
    fp16_vec2_t xp[4];
    dev_pack_f4x2_to_fp16x2(xlo, xhi, xp);
    a0 = fmaf(sc0, dev_dot_mxfp4x8_fdot2(v0, sPair, xp), a0);
    a1 = fmaf(sc1, dev_dot_mxfp4x8_fdot2(v1, sPair, xp), a1);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    a1 += __shfl_xor(a1, off, 32);
  }
  if (lane == 0) {
    const float bd0 = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0] : 0.0f;
    const size_t base = static_cast<size_t>(k_slot) * static_cast<size_t>(D) + r0;
    down_out[base] = a0 + bd0;
    if (has1) {
      const float bd1 = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0 + 1] : 0.0f;
      down_out[base + 1] = a1 + bd1;
    }
  }
}

// 11B-1. Grouped SOA MXFP4 MoE W13 (Gate + Up + SwiGLU) Weight-Shared GEMV (tile_max = 8).
// Decodes W_gate & W_up ONCE via sPair[256] and reuses across up to 8 tokens via hardware fdot2!
// Grid: (ceil(inter / 4), max_tickets, 1), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) k_hearth_moe_w13_mxfp4_soa_gemv(
    const uint8_t* __restrict__ Wg_qs,
    const uint8_t* __restrict__ Wg_sc,
    const float* __restrict__ b_gate,
    const uint8_t* __restrict__ Wu_qs,
    const uint8_t* __restrict__ Wu_sc,
    const float* __restrict__ b_up,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const float* __restrict__ X,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t inter,
    float swiglu_alpha,
    float swiglu_limit) {
  const int32_t t_idx = static_cast<int32_t>(blockIdx.y);
  if (t_idx >= *d_num_tickets) return;

  using kps::keel::gpu_compat::fp16_vec2_t;
  __shared__ fp16_vec2_t sPair[256];
  __shared__ int32_t sTok[8];
  __shared__ int32_t sSlot[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const HearthMoeTicket tk = tickets[t_idx];
  const int32_t e = tk.expert_id;
  const int32_t cnt = tk.count;  // 1..8

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 8) {
    sTok[tid] = (tid < cnt) ? bucket_token[tk.offset + tid] : 0;
    sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  }
  __syncthreads();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_i = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row_i >= inter) return;

  const int32_t nblk = D >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint32_t* gq = reinterpret_cast<const uint32_t*>(
      Wg_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(row_i) * qs_row_bytes);
  const uint32_t* uq = reinterpret_cast<const uint32_t*>(
      Wu_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(row_i) * qs_row_bytes);
  const uint8_t* gs = Wg_sc + static_cast<size_t>(e) * sc_expert_stride +
                      static_cast<size_t>(row_i) * static_cast<size_t>(sc_row_stride);
  const uint8_t* us = Wu_sc + static_cast<size_t>(e) * sc_expert_stride +
                      static_cast<size_t>(row_i) * static_cast<size_t>(sc_row_stride);

  const int32_t grp = lane >> 2;
  const int32_t q = lane & 3;

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const uint32_t g4 = gq[b * 4 + q];
    const uint32_t u4 = uq[b * 4 + q];
    const float scg = dev_mxfp4_half_scale(gs[b]);
    const float scu = dev_mxfp4_half_scale(us[b]);
    const fp16_vec2_t gp0 = sPair[g4 & 0xffu];
    const fp16_vec2_t gp1 = sPair[(g4 >> 8u) & 0xffu];
    const fp16_vec2_t gp2 = sPair[(g4 >> 16u) & 0xffu];
    const fp16_vec2_t gp3 = sPair[(g4 >> 24u) & 0xffu];
    const fp16_vec2_t up0 = sPair[u4 & 0xffu];
    const fp16_vec2_t up1 = sPair[(u4 >> 8u) & 0xffu];
    const fp16_vec2_t up2 = sPair[(u4 >> 16u) & 0xffu];
    const fp16_vec2_t up3 = sPair[(u4 >> 24u) & 0xffu];
    const int32_t col = (b << 5) + q * 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < cnt) {
        const float* xk = X + static_cast<size_t>(sTok[k]) * static_cast<size_t>(D);
        const float4 xlo = *reinterpret_cast<const float4*>(xk + col);
        const float4 xhi = *reinterpret_cast<const float4*>(xk + col + 16);
        fp16_vec2_t xp[4];
        dev_pack_f4x2_to_fp16x2(xlo, xhi, xp);
        float dg = 0.0f, du = 0.0f;
        dg = __builtin_amdgcn_fdot2(gp0, xp[0], dg, false);
        dg = __builtin_amdgcn_fdot2(gp1, xp[1], dg, false);
        dg = __builtin_amdgcn_fdot2(gp2, xp[2], dg, false);
        dg = __builtin_amdgcn_fdot2(gp3, xp[3], dg, false);
        du = __builtin_amdgcn_fdot2(up0, xp[0], du, false);
        du = __builtin_amdgcn_fdot2(up1, xp[1], du, false);
        du = __builtin_amdgcn_fdot2(up2, xp[2], du, false);
        du = __builtin_amdgcn_fdot2(up3, xp[3], du, false);
        acc_g[k] = fmaf(scg, dg, acc_g[k]);
        acc_u[k] = fmaf(scu, du, acc_u[k]);
      }
    }
  }
  const float bg = b_gate ? b_gate[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
  const float bu = b_up ? b_up[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < cnt) {
      float sg = acc_g[k];
      float su = acc_u[k];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sg += __shfl_xor(sg, off, 32);
        su += __shfl_xor(su, off, 32);
      }
      if (lane == 0) {
        mid_out[static_cast<size_t>(sSlot[k]) * static_cast<size_t>(inter) + row_i] =
            dev_hearth_swiglu(sg + bg, su + bu, swiglu_alpha, swiglu_limit);
      }
    }
  }
}

// 11B-2. Grouped SOA MXFP4 MoE W2 (Down + Bias) 2-Row-Per-Wave GEMV (tile_max = 8).
// Grid: (ceil(D / 8), max_tickets, 1), Block: 128 (4 waves x 2 rows = 8 rows/blk).
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_gemv(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const float* __restrict__ mid_in,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_slot,
    float* __restrict__ down_out,
    int32_t inter,
    int32_t D) {
  const int32_t t_idx = static_cast<int32_t>(blockIdx.y);
  if (t_idx >= *d_num_tickets) return;

  using kps::keel::gpu_compat::fp16_vec2_t;
  __shared__ fp16_vec2_t sPair[256];
  __shared__ int32_t sSlot[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const HearthMoeTicket tk = tickets[t_idx];
  const int32_t e = tk.expert_id;
  const int32_t cnt = tk.count;  // 1..8

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 8) sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  __syncthreads();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  if (r0 >= D) return;
  const bool has1 = (r0 + 1 < D);

  const int32_t nblk = inter >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint32_t* dq0 = reinterpret_cast<const uint32_t*>(
      Wd_qs + static_cast<size_t>(e) * qs_expert_stride + static_cast<size_t>(r0) * qs_row_bytes);
  const uint32_t* dq1 = has1 ? (dq0 + nblk * 4) : dq0;
  const uint8_t* ds0 = Wd_sc + static_cast<size_t>(e) * sc_expert_stride +
                       static_cast<size_t>(r0) * static_cast<size_t>(sc_row_stride);
  const uint8_t* ds1 = has1 ? (ds0 + sc_row_stride) : ds0;
  const int32_t grp = lane >> 2;
  const int32_t q = lane & 3;

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const uint32_t v0 = dq0[b * 4 + q];
    const uint32_t v1 = dq1[b * 4 + q];
    const float sc0 = dev_mxfp4_half_scale(ds0[b]);
    const float sc1 = dev_mxfp4_half_scale(ds1[b]);
    const fp16_vec2_t p00 = sPair[v0 & 0xffu];
    const fp16_vec2_t p01 = sPair[(v0 >> 8u) & 0xffu];
    const fp16_vec2_t p02 = sPair[(v0 >> 16u) & 0xffu];
    const fp16_vec2_t p03 = sPair[(v0 >> 24u) & 0xffu];
    const fp16_vec2_t p10 = sPair[v1 & 0xffu];
    const fp16_vec2_t p11 = sPair[(v1 >> 8u) & 0xffu];
    const fp16_vec2_t p12 = sPair[(v1 >> 16u) & 0xffu];
    const fp16_vec2_t p13 = sPair[(v1 >> 24u) & 0xffu];
    const int32_t col = (b << 5) + q * 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < cnt) {
        const float* mk = mid_in + static_cast<size_t>(sSlot[k]) * static_cast<size_t>(inter);
        const float4 xlo = *reinterpret_cast<const float4*>(mk + col);
        const float4 xhi = *reinterpret_cast<const float4*>(mk + col + 16);
        fp16_vec2_t xp[4];
        dev_pack_f4x2_to_fp16x2(xlo, xhi, xp);
        float d0 = 0.0f, d1 = 0.0f;
        d0 = __builtin_amdgcn_fdot2(p00, xp[0], d0, false);
        d0 = __builtin_amdgcn_fdot2(p01, xp[1], d0, false);
        d0 = __builtin_amdgcn_fdot2(p02, xp[2], d0, false);
        d0 = __builtin_amdgcn_fdot2(p03, xp[3], d0, false);
        d1 = __builtin_amdgcn_fdot2(p10, xp[0], d1, false);
        d1 = __builtin_amdgcn_fdot2(p11, xp[1], d1, false);
        d1 = __builtin_amdgcn_fdot2(p12, xp[2], d1, false);
        d1 = __builtin_amdgcn_fdot2(p13, xp[3], d1, false);
        a0[k] = fmaf(sc0, d0, a0[k]);
        a1[k] = fmaf(sc1, d1, a1[k]);
      }
    }
  }
  const float bd0 = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0] : 0.0f;
  const float bd1 = (b_down && has1) ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0 + 1] : 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < cnt) {
      float s0 = a0[k], s1 = a1[k];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
      }
      if (lane == 0) {
        const size_t base = static_cast<size_t>(sSlot[k]) * static_cast<size_t>(D) + r0;
        down_out[base] = s0 + bd0;
        if (has1) down_out[base + 1] = s1 + bd1;
      }
    }
  }
}

// 11C-1. Grouped SOA MXFP4 MoE W13 Wave32 BF16 WMMA 64x64 (Prefill: tile_max = 64).
// Half-block coalesced uint2 SOA loads (zero redundant weight reads) + sPair[256] decode!
// Grid: (ceil(inter / 64), max_tickets, 1), Block: 128 (2x2 waves).
__global__ void __launch_bounds__(128) k_hearth_moe_w13_mxfp4_soa_wmma64(
    const uint8_t* __restrict__ Wg_qs,
    const uint8_t* __restrict__ Wg_sc,
    const float* __restrict__ b_gate,
    const uint8_t* __restrict__ Wu_qs,
    const uint8_t* __restrict__ Wu_sc,
    const float* __restrict__ b_up,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ X_bf16,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ mid_bf16,
    int32_t D,
    int32_t inter,
    float swiglu_alpha,
    float swiglu_limit) {
  const int32_t t_idx = static_cast<int32_t>(blockIdx.y);
  if (t_idx >= *d_num_tickets) return;

  const HearthMoeTicket tk = tickets[t_idx];
  const int32_t e = tk.expert_id;
  const int32_t cnt = tk.count;  // 1..64
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (tile_n >= inter) return;

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;

  const int32_t nblk = D >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint8_t* wg_q_e = Wg_qs + static_cast<size_t>(e) * qs_expert_stride;
  const uint8_t* wg_s_e = Wg_sc + static_cast<size_t>(e) * sc_expert_stride;
  const uint8_t* wu_q_e = Wu_qs + static_cast<size_t>(e) * qs_expert_stride;
  const uint8_t* wu_s_e = Wu_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sBg[64][40];
  __shared__ uint16_t sBu[64][40];
  __shared__ int32_t sTok[64];
  __shared__ int32_t sSlot[64];

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 64) {
    sTok[tid] = (tid < cnt) ? bucket_token[tk.offset + tid] : 0;
    sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  }
  __syncthreads();

  f32_vec8_t acc_g[2][2], acc_u[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc_g[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      acc_u[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t load_row = tid >> 1;   // 0..63
  const int32_t load_half = tid & 1;   // 0: bytes 0..7 -> cols 0..7 & 16..23; 1: bytes 8..15 -> cols 8..15 & 24..31
  const int32_t g_n = tile_n + load_row;
  const int32_t c_off = load_half * 8;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    if (load_row < cnt) {
      const uint4* xp4 = reinterpret_cast<const uint4*>(
          X_bf16 + static_cast<size_t>(sTok[load_row]) * static_cast<size_t>(D) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = xp4[0]; dp4[1] = xp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    if (g_n < inter) {
      const size_t q_off = static_cast<size_t>(g_n) * qs_row_bytes + static_cast<size_t>(blk) * 16u + c_off;
      const uint2 g8 = *reinterpret_cast<const uint2*>(wg_q_e + q_off);
      const uint2 u8 = *reinterpret_cast<const uint2*>(wu_q_e + q_off);
      const float scg = dev_mxfp4_half_scale(wg_s_e[static_cast<size_t>(g_n) * sc_row_stride + blk]);
      const float scu = dev_mxfp4_half_scale(wu_s_e[static_cast<size_t>(g_n) * sc_row_stride + blk]);
      const uint32_t gw[2] = {g8.x, g8.y};
      const uint32_t uw[2] = {u8.x, u8.y};
#pragma unroll
      for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const fp16_vec2_t gp = sPair[(gw[w] >> (8 * b)) & 0xffu];
          const fp16_vec2_t up = sPair[(uw[w] >> (8 * b)) & 0xffu];
          const int32_t c = c_off + w * 4 + b;
          sBg[load_row][c] = dev_f32_to_bf16_rn(scg * static_cast<float>(gp.x));
          sBg[load_row][c + 16] = dev_f32_to_bf16_rn(scg * static_cast<float>(gp.y));
          sBu[load_row][c] = dev_f32_to_bf16_rn(scu * static_cast<float>(up.x));
          sBu[load_row][c + 16] = dev_f32_to_bf16_rn(scu * static_cast<float>(up.y));
        }
      }
    } else {
      *reinterpret_cast<uint4*>(&sBg[load_row][c_off]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sBg[load_row][c_off + 16]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sBu[load_row][c_off]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sBu[load_row][c_off + 16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2], bg_frag[2], bu_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        bg_frag[j] = dev_ld_bf16_frag16(&sBg[wn + j * 16 + l16][ko]);
        bu_frag[j] = dev_ld_bf16_frag16(&sBu[wn + j * 16 + l16][ko]);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc_g[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], bg_frag[j], acc_g[i][j]);
          acc_u[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], bu_frag[j], acc_u[i][j]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= inter) continue;
      const float bg = b_gate ? b_gate[static_cast<size_t>(e) * static_cast<size_t>(inter) + out_n] : 0.0f;
      const float bu = b_up ? b_up[static_cast<size_t>(e) * static_cast<size_t>(inter) + out_n] : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = wm + i * 16 + k * 2 + lhi;
        if (out_m < cnt) {
          const float v = dev_hearth_swiglu(acc_g[i][j][k] + bg, acc_u[i][j][k] + bu, swiglu_alpha, swiglu_limit);
          mid_bf16[static_cast<size_t>(sSlot[out_m]) * static_cast<size_t>(inter) + out_n] = dev_f32_to_bf16_rn(v);
        }
      }
    }
  }
}

// 11C-2. Grouped SOA MXFP4 MoE W2 Wave32 BF16 WMMA 64x64 (Prefill: tile_max = 64).
// Grid: (ceil(D / 64), max_tickets, 1), Block: 128 (2x2 waves).
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_wmma64(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ mid_bf16,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_slot,
    float* __restrict__ down_out,
    int32_t inter,
    int32_t D) {
  const int32_t t_idx = static_cast<int32_t>(blockIdx.y);
  if (t_idx >= *d_num_tickets) return;

  const HearthMoeTicket tk = tickets[t_idx];
  const int32_t e = tk.expert_id;
  const int32_t cnt = tk.count;  // 1..64
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (tile_n >= D) return;

  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;

  const int32_t nblk = inter >> 5;
  const size_t qs_row_bytes = static_cast<size_t>(nblk) * 16u;
  const uint8_t* wd_q_e = Wd_qs + static_cast<size_t>(e) * qs_expert_stride;
  const uint8_t* wd_s_e = Wd_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];
  __shared__ int32_t sSlot[64];

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 64) sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  __syncthreads();

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int32_t load_row = tid >> 1;
  const int32_t load_half = tid & 1;
  const int32_t g_n = tile_n + load_row;
  const int32_t c_off = load_half * 8;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    if (load_row < cnt) {
      const uint4* mp4 = reinterpret_cast<const uint4*>(
          mid_bf16 + static_cast<size_t>(sSlot[load_row]) * static_cast<size_t>(inter) + k0 + load_half * 16);
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = mp4[0]; dp4[1] = mp4[1];
    } else {
      uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
      dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    if (g_n < D) {
      const size_t q_off = static_cast<size_t>(g_n) * qs_row_bytes + static_cast<size_t>(blk) * 16u + c_off;
      const uint2 d8 = *reinterpret_cast<const uint2*>(wd_q_e + q_off);
      const float scd = dev_mxfp4_half_scale(wd_s_e[static_cast<size_t>(g_n) * sc_row_stride + blk]);
      const uint32_t dw[2] = {d8.x, d8.y};
#pragma unroll
      for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const fp16_vec2_t dp = sPair[(dw[w] >> (8 * b)) & 0xffu];
          const int32_t c = c_off + w * 4 + b;
          sB[load_row][c] = dev_f32_to_bf16_rn(scd * static_cast<float>(dp.x));
          sB[load_row][c + 16] = dev_f32_to_bf16_rn(scd * static_cast<float>(dp.y));
        }
      }
    } else {
      *reinterpret_cast<uint4*>(&sB[load_row][c_off]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sB[load_row][c_off + 16]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2], b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) b_frag[j] = dev_ld_bf16_frag16(&sB[wn + j * 16 + l16][ko]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= D) continue;
      const float bd = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + out_n] : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = wm + i * 16 + k * 2 + lhi;
        if (out_m < cnt) {
          down_out[static_cast<size_t>(sSlot[out_m]) * static_cast<size_t>(D) + out_n] = acc[i][j][k] + bd;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 13. Weighted Top-4 MoE Residual Scatter-Add: h[m, c] += sum_{k=0..3} w[m,k] * down[m*4+k, c].
// Grid: (ceil(D / 128), M, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_moe_reduce_add(
    const float* __restrict__ down_out,
    const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || c >= D) return;

  const float* w = topk_weights + static_cast<size_t>(m) * 4u;
  const size_t base = static_cast<size_t>(m) * 4u * static_cast<size_t>(D) + c;
  float sum = 0.0f;
  sum = fmaf(w[0], down_out[base + 0u * static_cast<size_t>(D)], sum);
  sum = fmaf(w[1], down_out[base + 1u * static_cast<size_t>(D)], sum);
  sum = fmaf(w[2], down_out[base + 2u * static_cast<size_t>(D)], sum);
  sum = fmaf(w[3], down_out[base + 3u * static_cast<size_t>(D)], sum);
  h_inout[static_cast<size_t>(m) * static_cast<size_t>(D) + c] += sum;
}

// ---------------------------------------------------------------------------
// 14. Gather Logit Rows: compacts requested rows into contiguous [M_logit, D]
// before final RMSNorm + Q8_0 unembed (saves unembed compute during prefill!).
// Grid: (ceil(D / 128), M_logit, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_gather_rows(
    const float* __restrict__ h_in,
    const int32_t* __restrict__ row_indices,
    float* __restrict__ h_out,
    int32_t M_logit,
    int32_t D) {
  const int32_t o = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  if (o >= M_logit || c >= D) return;
  const int32_t src = row_indices[o];
  h_out[static_cast<size_t>(o) * static_cast<size_t>(D) + c] =
      h_in[static_cast<size_t>(src) * static_cast<size_t>(D) + c];
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::hearth_kernels
