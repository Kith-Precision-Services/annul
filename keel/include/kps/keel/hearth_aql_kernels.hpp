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

// Fast 128-bit LDS load of 16 FP16 elements (2x ds_read_b128) into an FP16 WMMA fragment.
__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t dev_ld_fp16_frag16(
    const uint16_t* aligned_lds) noexcept {
  kps::keel::gpu_compat::fp16_vec16_t frag{};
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

// Dot 16 aligned int8 values (one 128-bit uint4 load) against 16 aligned int8 values
// using RDNA3.5 hardware v_dot4_i32_iu8 (4 instructions = 16 MACs!).
__device__ __forceinline__ int32_t dev_sdot16(uint4 a, uint4 b) noexcept {
  int32_t acc = 0;
  acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a.x), true, static_cast<int32_t>(b.x), acc, false);
  acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a.y), true, static_cast<int32_t>(b.y), acc, false);
  acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a.z), true, static_cast<int32_t>(b.z), acc, false);
  acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a.w), true, static_cast<int32_t>(b.w), acc, false);
  return acc;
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
// 1b. Biweave Multimodal Vision Row Scatter: h_out[vis_rows[i], 0..D-1] = vis_embeds[i, 0..D-1]
// Grid: (vn, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_scatter_rows_f32(
    const float* __restrict__ vis_embeds,
    const int32_t* __restrict__ vis_rows,
    float* __restrict__ h_out,
    int32_t vn,
    int32_t D,
    int32_t M) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= vn) return;
  const int32_t row = vis_rows[i];
  if (row < 0 || row >= M) return;
  const float* src = vis_embeds + static_cast<size_t>(i) * static_cast<size_t>(D);
  float* dst = h_out + static_cast<size_t>(row) * static_cast<size_t>(D);
  for (int32_t col = static_cast<int32_t>(threadIdx.x); col < D; col += 256) {
    dst[col] = src[col];
  }
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm -> F32 + optional BF16 + optional FP16 + optional Q8_1 + optional FP16-paired.
// Grid: (M, 1, 1), Block: 256 (8 Wave32s, each wave owns full 32-elem blocks).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_rmsnorm_f32_bf16(
    const float* __restrict__ x_in,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ out_fp16,
    int8_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_d,
    uint32_t* __restrict__ out_fp16_paired,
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
  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int32_t c = tid; c < d4; c += 256) {
    const float4 v = x4[c];
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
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

  const int32_t nblk = D >> 5;
  float* yf = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(D);
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(D)) : nullptr;
  uint16_t* yh = out_fp16 ? (out_fp16 + static_cast<size_t>(m) * static_cast<size_t>(D)) : nullptr;
  int8_t* yq = out_q8_qs ? (out_q8_qs + static_cast<size_t>(m) * static_cast<size_t>(D)) : nullptr;
  float* yd = out_q8_d ? (out_q8_d + static_cast<size_t>(m) * static_cast<size_t>(nblk)) : nullptr;
  uint32_t* yfp = out_fp16_paired ? (out_fp16_paired + static_cast<size_t>(m) * static_cast<size_t>(D >> 1)) : nullptr;

  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t col = (b << 5) + lane;
    const float o = x[col] * inv_rms * weight[col];
    yf[col] = o;
    if (yb) yb[col] = dev_f32_to_bf16_rn(o);
    if (yh) yh[col] = dev_f32_to_f16(o);
    if (yq) {
      float amax = fabsf(o);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      yq[col] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(o * inv))));
      if (lane == 0) yd[b] = sc;
    }
    if (yfp) {
      const float o_hi = __shfl_xor(o, 16, 32);
      if (lane < 16) {
        const uint32_t lo16 = static_cast<uint32_t>(dev_f32_to_f16(o));
        const uint32_t hi16 = static_cast<uint32_t>(dev_f32_to_f16(o_hi));
        yfp[(b << 4) + lane] = lo16 | (hi16 << 16u);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3A. Lean M==1 2-Row-Per-Wave SOA Q8_0 x Q8_1 Fused Q+K+V GEMV (128-bit uint4 + sdot4!).
// Grid: (ceil((Nq + Nk + Nv) / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/blk).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_qkv_gemv_m1(
    const uint8_t* __restrict__ Wq_qs,
    const uint16_t* __restrict__ Wq_d,
    const float* __restrict__ bq,
    const uint8_t* __restrict__ Wk_qs,
    const uint16_t* __restrict__ Wk_d,
    const float* __restrict__ bk,
    const uint8_t* __restrict__ Wv_qs,
    const uint16_t* __restrict__ Wv_d,
    const float* __restrict__ bv,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int32_t Nq,
    int32_t Nk,
    int32_t Nv,
    int32_t K) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t g0 = wave_gid * 2;
  const int32_t total_N = Nq + Nk + Nv;
  if (g0 >= total_N) return;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  const float* B = nullptr;
  float* Y = nullptr;
  int32_t n0 = 0;
  int32_t N_out = 0;
  if (g0 < Nq) {
    Wq = Wq_qs; Wd = Wq_d; B = bq; Y = Yq; n0 = g0; N_out = Nq;
  } else if (g0 < Nq + Nk) {
    Wq = Wk_qs; Wd = Wk_d; B = bk; Y = Yk; n0 = g0 - Nq; N_out = Nk;
  } else {
    Wq = Wv_qs; Wd = Wv_d; B = bv; Y = Yv; n0 = g0 - Nq - Nk; N_out = Nv;
  }
  const bool has1 = (n0 + 1 < N_out);
  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(Wq + static_cast<size_t>(n0) * static_cast<size_t>(K));
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = Wd + static_cast<size_t>(n0) * static_cast<size_t>(d_row_stride);
  const uint16_t* wd1 = has1 ? (wd0 + static_cast<size_t>(d_row_stride)) : wd0;
  const uint4* xq = reinterpret_cast<const uint4*>(X_qs);

  const int32_t blk_off = lane >> 1;  // 0..15 (16 Q8 blocks = 512 bytes/iter, 100% coalesced!)
  const int32_t half = lane & 1;      // 0..1 (16 int8s = 1 uint4 load!)

  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int32_t b = blk_off; b < nblk; b += 16) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = wq0[idx16];
    const uint4 q1 = wq1[idx16];
    const uint4 xv = xq[idx16];
    const float xs = X_d[b];
    const float d0 = dev_f16_to_f32(wd0[b]) * xs;
    const float d1 = dev_f16_to_f32(wd1[b]) * xs;
    a0 = fmaf(d0, static_cast<float>(dev_sdot16(q0, xv)), a0);
    a1 = fmaf(d1, static_cast<float>(dev_sdot16(q1, xv)), a1);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    a1 += __shfl_xor(a1, off, 32);
  }
  if (lane == 0) {
    Y[n0] = a0 + (B ? B[n0] : 0.0f);
    if (has1) Y[n0 + 1] = a1 + (B ? B[n0 + 1] : 0.0f);
  }
}

// ---------------------------------------------------------------------------
// 3B. Fused Q+K+V Vectorized Multi-Row SOA Q8_0 x Q8_1 GEMV (M=2..16 SINGLE-PASS sdot4!).
// Grid: (ceil((Nq + Nk + Nv) / 4), 1, 1), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_qkv_gemv_multi(
    const uint8_t* __restrict__ Wq_qs,
    const uint16_t* __restrict__ Wq_d,
    const float* __restrict__ bq,
    const uint8_t* __restrict__ Wk_qs,
    const uint16_t* __restrict__ Wk_d,
    const float* __restrict__ bk,
    const uint8_t* __restrict__ Wv_qs,
    const uint16_t* __restrict__ Wv_d,
    const float* __restrict__ bv,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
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
  if (g_row >= total_N) return;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  const float* B = nullptr;
  float* Y = nullptr;
  int32_t n = 0;
  int32_t N_out = 0;
  if (g_row < Nq) {
    Wq = Wq_qs; Wd = Wq_d; B = bq; Y = Yq; n = g_row; N_out = Nq;
  } else if (g_row < Nq + Nk) {
    Wq = Wk_qs; Wd = Wk_d; B = bk; Y = Yk; n = g_row - Nq; N_out = Nk;
  } else {
    Wq = Wv_qs; Wd = Wv_d; B = bv; Y = Yv; n = g_row - Nq - Nk; N_out = Nv;
  }

  const int32_t nblk = K >> 5;
  const uint4* wq = reinterpret_cast<const uint4*>(Wq + static_cast<size_t>(n) * static_cast<size_t>(K));
  const uint16_t* wd = Wd + static_cast<size_t>(n) * static_cast<size_t>(d_row_stride);
  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  const float bv_val = B ? B[n] : 0.0f;

  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = blk_off; b < nblk; b += 16) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q16 = wq[idx16];
    const float d = dev_f16_to_f32(wd[b]);
#pragma unroll
    for (int32_t m = 0; m < 16; ++m) {
      if (m < M) {
        const uint4 xv = reinterpret_cast<const uint4*>(
            X_qs + static_cast<size_t>(m) * static_cast<size_t>(K))[idx16];
        const float xs = X_d[static_cast<size_t>(m) * static_cast<size_t>(nblk) + b];
        acc[m] = fmaf(d * xs, static_cast<float>(dev_sdot16(q16, xv)), acc[m]);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 16; ++m) {
    if (m < M) {
      float s = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
      if (lane == 0) Y[static_cast<size_t>(m) * static_cast<size_t>(N_out) + n] = s + bv_val;
    }
  }
}

// Universal 16-block LPDDR5X channel stagger for Q8_0 GEMV (covers K=1024/1536/3072/4096/12288).
__device__ __forceinline__ int32_t dev_q8_gemv_b_start(int32_t nblk, int32_t wave_gid) noexcept {
  if ((nblk & 15) != 0 || nblk < 32) return 0;
  const int32_t n_g16 = nblk >> 4;
  return ((n_g16 >= 8) ? (wave_gid & 7) : (wave_gid % n_g16)) << 4;
}

// ---------------------------------------------------------------------------
// 4A. Lean M==1 2-Row-Per-Wave SOA Q8_0 x Q8_1 GEMV (128-bit uint4 + sdot4 + universal K stagger!).
// Grid: (ceil(N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6) k_hearth_q8_0_gemv_m1(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const float* __restrict__ bias,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t n0 = wave_gid * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(n0) * static_cast<size_t>(K));
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = W_d + static_cast<size_t>(n0) * static_cast<size_t>(d_row_stride);
  const uint16_t* wd1 = has1 ? (wd0 + static_cast<size_t>(d_row_stride)) : wd0;
  const uint4* xq = reinterpret_cast<const uint4*>(X_qs);
  const int32_t blk_off = lane >> 1;  // 0..15
  const int32_t half = lane & 1;      // 0..1

  // Universal 16-block channel stagger (K=1024/1536/3072/4096/12288), with trailing 16-block tail for nblk%32==16!
  float a0 = 0.0f, a1 = 0.0f;
  if ((nblk & 15) == 0 && nblk >= 32) {
    const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);
    int32_t s = 0;
#pragma unroll 1
    for (; s + 32 <= nblk; s += 32) {
      int32_t b0_cur = b_start + s + blk_off;
      if (b0_cur >= nblk) b0_cur -= nblk;
      int32_t b1_cur = b_start + s + 16 + blk_off;
      if (b1_cur >= nblk) b1_cur -= nblk;
      const int32_t i0 = (b0_cur << 1) + half;
      const int32_t i1 = (b1_cur << 1) + half;
      const uint4 q0a = wq0[i0];
      const uint4 q1a = wq1[i0];
      const uint4 xva = xq[i0];
      const uint4 q0b = wq0[i1];
      const uint4 q1b = wq1[i1];
      const uint4 xvb = xq[i1];
      const float xsa = X_d[b0_cur];
      const float d0a = dev_f16_to_f32(wd0[b0_cur]) * xsa;
      const float d1a = dev_f16_to_f32(wd1[b0_cur]) * xsa;
      const float xsb = X_d[b1_cur];
      const float d0b = dev_f16_to_f32(wd0[b1_cur]) * xsb;
      const float d1b = dev_f16_to_f32(wd1[b1_cur]) * xsb;
      a0 = fmaf(d0a, static_cast<float>(dev_sdot16(q0a, xva)), a0);
      a1 = fmaf(d1a, static_cast<float>(dev_sdot16(q1a, xva)), a1);
      a0 = fmaf(d0b, static_cast<float>(dev_sdot16(q0b, xvb)), a0);
      a1 = fmaf(d1b, static_cast<float>(dev_sdot16(q1b, xvb)), a1);
    }
    if (s < nblk) {
      int32_t b0_cur = b_start + s + blk_off;
      if (b0_cur >= nblk) b0_cur -= nblk;
      const int32_t idx16 = (b0_cur << 1) + half;
      const uint4 q0 = wq0[idx16];
      const uint4 q1 = wq1[idx16];
      const uint4 xv = xq[idx16];
      const float xs = X_d[b0_cur];
      const float d0 = dev_f16_to_f32(wd0[b0_cur]) * xs;
      const float d1 = dev_f16_to_f32(wd1[b0_cur]) * xs;
      a0 = fmaf(d0, static_cast<float>(dev_sdot16(q0, xv)), a0);
      a1 = fmaf(d1, static_cast<float>(dev_sdot16(q1, xv)), a1);
    }
  } else {
    int32_t b = blk_off;
#pragma unroll 1
    for (; b + 16 < nblk; b += 32) {
      const int32_t i0 = (b << 1) + half;
      const int32_t i1 = ((b + 16) << 1) + half;
      const uint4 q0a = wq0[i0];
      const uint4 q1a = wq1[i0];
      const uint4 xva = xq[i0];
      const uint4 q0b = wq0[i1];
      const uint4 q1b = wq1[i1];
      const uint4 xvb = xq[i1];
      const float xsa = X_d[b];
      const float d0a = dev_f16_to_f32(wd0[b]) * xsa;
      const float d1a = dev_f16_to_f32(wd1[b]) * xsa;
      const float xsb = X_d[b + 16];
      const float d0b = dev_f16_to_f32(wd0[b + 16]) * xsb;
      const float d1b = dev_f16_to_f32(wd1[b + 16]) * xsb;
      a0 = fmaf(d0a, static_cast<float>(dev_sdot16(q0a, xva)), a0);
      a1 = fmaf(d1a, static_cast<float>(dev_sdot16(q1a, xva)), a1);
      a0 = fmaf(d0b, static_cast<float>(dev_sdot16(q0b, xvb)), a0);
      a1 = fmaf(d1b, static_cast<float>(dev_sdot16(q1b, xvb)), a1);
    }
    for (; b < nblk; b += 16) {
      const int32_t idx16 = (b << 1) + half;
      const uint4 q0 = wq0[idx16];
      const uint4 q1 = wq1[idx16];
      const uint4 xv = xq[idx16];
      const float xs = X_d[b];
      const float d0 = dev_f16_to_f32(wd0[b]) * xs;
      const float d1 = dev_f16_to_f32(wd1[b]) * xs;
      a0 = fmaf(d0, static_cast<float>(dev_sdot16(q0, xv)), a0);
      a1 = fmaf(d1, static_cast<float>(dev_sdot16(q1, xv)), a1);
    }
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
// 4B. Generic Vectorized 1-Row-Per-Wave SOA Q8_0 x Q8_1 GEMV (M=2..16 SINGLE-PASS sdot4!).
// Reads every Q8_0 weight ONCE across all M<=16 rows (eliminates double DRAM reads & M=9 cliff!).
// Grid: (ceil(N / 4), 1, 1), Block: 128 (4 waves = 4 rows/block).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_gemv_multi(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const float* __restrict__ bias,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (n >= N) return;

  const int32_t nblk = K >> 5;
  const uint4* wq = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(n) * static_cast<size_t>(K));
  const uint16_t* wd = W_d + static_cast<size_t>(n) * static_cast<size_t>(d_row_stride);
  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  const float b0 = bias ? bias[n] : 0.0f;

  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = blk_off; b < nblk; b += 16) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q16 = wq[idx16];
    const float d = dev_f16_to_f32(wd[b]);
#pragma unroll
    for (int32_t m = 0; m < 16; ++m) {
      if (m < M) {
        const uint4 xv = reinterpret_cast<const uint4*>(
            X_qs + static_cast<size_t>(m) * static_cast<size_t>(K))[idx16];
        const float xs = X_d[static_cast<size_t>(m) * static_cast<size_t>(nblk) + b];
        acc[m] = fmaf(d * xs, static_cast<float>(dev_sdot16(q16, xv)), acc[m]);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 16; ++m) {
    if (m < M) {
      float s = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * static_cast<size_t>(N) + n;
        Y[i0] = add_residual ? (Y[i0] + s + b0) : (s + b0);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4C. High-Occupancy 32-N-col Hardware INT8 WMMA 16x32 SOA Q8_0 x Q8_1 GEMM (M = 5..16, gfx1151).
// Block: 64 (2 Wave32s x 16 N-cols = 32 N-cols/WG), 7.25 KiB LDS, __launch_bounds__(64, 6), 0 spills.
// Grid: ((N + 31) / 32, (M + 15) / 16, 1), Block: 64.
// ---------------------------------------------------------------------------
#if !defined(__gfx1200__) && !defined(__gfx1201__) && !defined(__CUDACC__)
__global__ void __launch_bounds__(64, 6) k_hearth_q8_0_iu8_wmma16_32n(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const float* __restrict__ bias,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t bn = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_n = bn * 32;
  const int32_t tile_m = bm * 16;
  if (M <= 0 || tile_n >= N || tile_m >= M) return;

  const bool has_hi_m = (tile_m + 8 < M);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 5;

  __shared__ uint4 sA[16][8];
  __shared__ uint4 sB[32][8];
  __shared__ float sAd[16][4];
  __shared__ uint16_t sBd[32][16];

  f32_vec8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t r0 = tid >> 3;
  const int32_t c8 = tid & 7;
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t sub_b = c8 >> 1;
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + 8 + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 8 + r0;
  const int32_t gn2 = tile_n + 16 + r0;
  const int32_t gn3 = tile_n + 24 + r0;
  const int32_t ad_r = tid >> 2;
  const int32_t ad_sb = tid & 3;
  const int32_t bd_r = tid >> 1;
  const int32_t bd_h = tid & 1;

  if (!has_hi_m) {
    sA[8 + r0][st_sw] = make_uint4(0u, 0u, 0u, 0u);
  }

  const bool fast_d16 = ((nblk & 15) == 0) && ((d_row_stride & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(W_d) & 15u) == 0u);
  int32_t b0_stagger = 0;
  if (fast_d16) {
    const int32_t n_g16 = nblk >> 4;
    if (n_g16 >= 2) {
      const int32_t n_st = (n_g16 >= 8) ? 8 : n_g16;
      const int32_t g_step = (n_g16 >= 8) ? (n_g16 >> 3) : 1;
      b0_stagger = ((bn % n_st) * g_step) << 4;
    }
  }

  auto fetch_tile = [&](int32_t bs, bool need_wd,
                        uint4& xa0, uint4& xa1,
                        uint4& wb0, uint4& wb1, uint4& wb2, uint4& wb3,
                        float& ad_v, uint4& wd_vec, uint16_t& wd_s0, uint16_t& wd_s1)
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
    const int32_t k0 = (b0 << 5) + (c8 << 4);
    const bool in_k = (sub_b < blk_cnt);
    xa0 = (gm0 < M && in_k)
              ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm0) * K + k0)
              : make_uint4(0u, 0u, 0u, 0u);
    if (has_hi_m) {
      xa1 = (gm1 < M && in_k)
                ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm1) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
    }
    wb0 = (gn0 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb1 = (gn1 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb2 = (gn2 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn2) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb3 = (gn3 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn3) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    ad_v = ((tile_m + ad_r) < M && ad_sb < blk_cnt)
               ? X_d[static_cast<size_t>(tile_m + ad_r) * nblk + b0 + ad_sb]
               : 0.0f;
    if (fast_d16) {
      if (need_wd) {
        wd_vec = ((tile_n + bd_r) < N)
                     ? *reinterpret_cast<const uint4*>(
                           W_d + static_cast<size_t>(tile_n + bd_r) * d_row_stride + b0 + (bd_h << 3))
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int32_t d0 = bd_h << 1;
      wd_s0 = ((tile_n + bd_r) < N && d0 < blk_cnt)
                  ? W_d[static_cast<size_t>(tile_n + bd_r) * d_row_stride + b0 + d0]
                  : 0u;
      wd_s1 = ((tile_n + bd_r) < N && (d0 + 1) < blk_cnt)
                  ? W_d[static_cast<size_t>(tile_n + bd_r) * d_row_stride + b0 + d0 + 1]
                  : 0u;
    }
  };

  uint4 xa0, xa1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wb0, wb1, wb2, wb3, wd_vec = make_uint4(0u, 0u, 0u, 0u);
  float ad_v;
  uint16_t wd_s0 = 0u, wd_s1 = 0u;
  fetch_tile(0, true, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s0, wd_s1);

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

#pragma unroll 1
  for (int32_t bs = 0; bs < nblk; bs += 4) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
    const bool store_wd = fast_d16 && ((bs & 15) == 0);

    sA[r0][st_sw] = xa0;
    if (has_hi_m) sA[8 + r0][st_sw] = xa1;
    sB[r0][st_sw] = wb0;
    sB[8 + r0][st_sw] = wb1;
    sB[16 + r0][st_sw] = wb2;
    sB[24 + r0][st_sw] = wb3;
    sAd[ad_r][ad_sb] = ad_v;
    if (store_wd) {
      *reinterpret_cast<uint4*>(&sBd[bd_r][bd_h << 3]) = wd_vec;
    } else if (!fast_d16) {
      const int32_t d0 = bd_h << 1;
      sBd[bd_r][d0 + 0] = wd_s0;
      sBd[bd_r][d0 + 1] = wd_s1;
    }
    __syncthreads();

    if (bs + 4 < nblk) {
      fetch_tile(bs + 4, ((bs + 4) & 15) == 0, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s0, wd_s1);
    }

    const int32_t bd_base = fast_d16 ? (bs & 15) : 0;
#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t b0_lo = to_i32x4(sB[wn + l16][c_lo]);
      const i32_vec4_t b0_hi = to_i32x4(sB[wn + l16][c_hi]);
      const float wd0 = dev_f16_to_f32(sBd[wn + l16][bd_base + sb]);
      const i32_vec4_t a_lo = to_i32x4(sA[l16][c_lo]);
      const i32_vec4_t a_hi = to_i32x4(sA[l16][c_hi]);
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b0_lo, z0, false);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b0_hi, z0, false);
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const float xd = sAd[k * 2 + lhi][sb];
        acc[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[k]);
      }
      if (has_hi_m) {
#pragma unroll
        for (int32_t k = 4; k < 8; ++k) {
          const float xd = sAd[k * 2 + lhi][sb];
          acc[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[k]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t out_n = tile_n + wn + l16;
  if (out_n >= N) return;
  const float bv = bias ? bias[out_n] : 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t out_m = tile_m + k * 2 + lhi;
    if (out_m < M) {
      const size_t idx = static_cast<size_t>(out_m) * N + out_n;
      const float v = acc[k] + bv;
      Y[idx] = add_residual ? (Y[idx] + v) : v;
    }
  }
  if (has_hi_m) {
#pragma unroll
    for (int32_t k = 4; k < 8; ++k) {
      const int32_t out_m = tile_m + k * 2 + lhi;
      if (out_m < M) {
        const size_t idx = static_cast<size_t>(out_m) * N + out_n;
        const float v = acc[k] + bv;
        Y[idx] = add_residual ? (Y[idx] + v) : v;
      }
    }
  }
}

// 4D. Hardware RDNA3.5 INT8 WMMA 64x64 SOA Q8_0 x Q8_1 GEMM (M >= 17: QKV & Unembed).
// 2x RDNA3.5 peak TFLOP/s vs BF16 WMMA, zero BF16 conversion, 8.75 KiB LDS, 0 spills!
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 128 (2x2 waves, each 32x32).
__global__ void __launch_bounds__(128, 3) k_hearth_q8_0_iu8_wmma64(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const float* __restrict__ bias,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t bn = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_n = bn * 64;
  const int32_t tile_m = bm * 64;
  if (M <= 0 || tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;  // 0 or 32
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 3;
  const int32_t nblk = K >> 5;

  __shared__ uint4 sA[64][4];
  __shared__ uint4 sB[64][4];
  __shared__ float sAd[64][2];
  __shared__ float sBd[64][2];

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t r0 = tid >> 2;          // 0..31
  const int32_t r1 = r0 + 32;           // 32..63
  const int32_t c4 = tid & 3;           // 0..3 (4 uint4 = 64 int8 = 2 Q8 blocks)
  const int32_t sw0 = c4 ^ (r0 & 3);
  const int32_t sw1 = c4 ^ (r1 & 3);
  const int32_t sub_b = c4 >> 1;        // 0 or 1
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + r1;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + r1;
  const int32_t sr = tid >> 1;          // 0..63
  const int32_t sbi = tid & 1;          // 0..1

  // LPDDR5X channel stagger across N tiles.
  int32_t b0_stagger = 0;
  if (nblk >= 16) {
    const int32_t n_g8 = nblk >> 3;
    const int32_t n_st = (n_g8 >= 8) ? 8 : n_g8;
    const int32_t g_step = (n_g8 >= 8) ? (n_g8 >> 3) : 1;
    b0_stagger = ((bn % n_st) * g_step) << 3;
  }

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

#pragma unroll 1
  for (int32_t bs = 0; bs < nblk; bs += 2) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(2, nblk - b0);
    const bool in_k = (sub_b < blk_cnt);
    const int32_t k0 = (b0 << 5) + (c4 << 4);

    sA[r0][sw0] = (gm0 < M && in_k) ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    sA[r1][sw1] = (gm1 < M && in_k) ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    sB[r0][sw0] = (gn0 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    sB[r1][sw1] = (gn1 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);

    sAd[sr][sbi] = ((tile_m + sr) < M && sbi < blk_cnt)
                       ? X_d[static_cast<size_t>(tile_m + sr) * nblk + b0 + sbi]
                       : 0.0f;
    sBd[sr][sbi] = ((tile_n + sr) < N && sbi < blk_cnt)
                       ? dev_f16_to_f32(W_d[static_cast<size_t>(tile_n + sr) * d_row_stride + b0 + sbi])
                       : 0.0f;
    __syncthreads();

#pragma unroll
    for (int32_t sb = 0; sb < 2; ++sb) {
      if (sb >= blk_cnt) break;
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t a0_lo = to_i32x4(sA[wm + l16][c_lo]);
      const i32_vec4_t a0_hi = to_i32x4(sA[wm + l16][c_hi]);
      const i32_vec4_t a1_lo = to_i32x4(sA[wm + 16 + l16][c_lo]);
      const i32_vec4_t a1_hi = to_i32x4(sA[wm + 16 + l16][c_hi]);
      const i32_vec4_t b0_lo = to_i32x4(sB[wn + l16][c_lo]);
      const i32_vec4_t b0_hi = to_i32x4(sB[wn + l16][c_hi]);
      const i32_vec4_t b1_lo = to_i32x4(sB[wn + 16 + l16][c_lo]);
      const i32_vec4_t b1_hi = to_i32x4(sB[wn + 16 + l16][c_hi]);
      const float wd0 = sBd[wn + l16][sb];
      const float wd1 = sBd[wn + 16 + l16][sb];

      i32_vec8_t z00 = {0, 0, 0, 0, 0, 0, 0, 0};
      z00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_lo, true, b0_lo, z00, false);
      z00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_hi, true, b0_hi, z00, false);
      i32_vec8_t z01 = {0, 0, 0, 0, 0, 0, 0, 0};
      z01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_lo, true, b1_lo, z01, false);
      z01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_hi, true, b1_hi, z01, false);
      i32_vec8_t z10 = {0, 0, 0, 0, 0, 0, 0, 0};
      z10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_lo, true, b0_lo, z10, false);
      z10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_hi, true, b0_hi, z10, false);
      i32_vec8_t z11 = {0, 0, 0, 0, 0, 0, 0, 0};
      z11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_lo, true, b1_lo, z11, false);
      z11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_hi, true, b1_hi, z11, false);

#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float xd0 = sAd[wm + k * 2 + lhi][sb];
        const float xd1 = sAd[wm + 16 + k * 2 + lhi][sb];
        acc[0][0][k] = fmaf(wd0 * xd0, static_cast<float>(z00[k]), acc[0][0][k]);
        acc[0][1][k] = fmaf(wd1 * xd0, static_cast<float>(z01[k]), acc[0][1][k]);
        acc[1][0][k] = fmaf(wd0 * xd1, static_cast<float>(z10[k]), acc[1][0][k]);
        acc[1][1][k] = fmaf(wd1 * xd1, static_cast<float>(z11[k]), acc[1][1][k]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int in = 0; in < 2; ++in) {
    const int32_t out_n = tile_n + wn + in * 16 + l16;
    if (out_n >= N) continue;
    const float bv = bias ? bias[out_n] : 0.0f;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + im * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * N + out_n;
          const float v = acc[im][in][k] + bv;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// 5. Wave32 BF16 WMMA 64x64 SOA Q8_0 GEMM (M >= 17: C16/C28 decode & prefill).
// Uses single 128-bit aligned uint4 loads from SOA W_qs + W_d!
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 128 (2x2 waves, each 32x32).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_q8_0_wmma64(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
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

    if (g_n < N) {
      const float d = dev_f16_to_f32(W_d[static_cast<size_t>(g_n) * static_cast<size_t>(d_row_stride) + blk]);
      const uint4 q16 = *reinterpret_cast<const uint4*>(
          W_qs + static_cast<size_t>(g_n) * static_cast<size_t>(K) + k0 + load_half * 16);
      const uint32_t qw[4] = {q16.x, q16.y, q16.z, q16.w};
      uint16_t* dst = &sB[load_row][load_half * 16];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t q4 = qw[w];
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
          acc[i][j] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a_frag[i], b_frag[j], acc[i][j]);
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
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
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
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t n0 = wave_gid * 2;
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

  // Stagger starting 256-elem chunk across waves to defeat K=4096 (8192B) DRAM channel aliasing!
  const int32_t c_start = (K >= 4096) ? ((wave_gid & 15) * 256) : 0;
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int32_t col = c_start + lane * 8; col < K; col += 256) {
    const uint4 p0 = *reinterpret_cast<const uint4*>(w0 + col);
    const uint4 p1 = *reinterpret_cast<const uint4*>(w1 + col);
    const float4 xv0 = *reinterpret_cast<const float4*>(X + col);
    const float4 xv1 = *reinterpret_cast<const float4*>(X + col + 4);
    a0 += dot_bf16x4(make_uint2(p0.x, p0.y), xv0) + dot_bf16x4(make_uint2(p0.z, p0.w), xv1);
    a1 += dot_bf16x4(make_uint2(p1.x, p1.y), xv0) + dot_bf16x4(make_uint2(p1.z, p1.w), xv1);
  }
#pragma unroll 1
  for (int32_t col = lane * 8; col < c_start; col += 256) {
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
// 5B. BF16 2-Row-Per-Wave GEMV (supports M=2..16 via blockIdx.y 8-row tiles!).
// Grid GEMV: (ceil(N / 8), ceil(M / 8), 1), Block: 128.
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
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t m_cnt = min(8, M - m_base);
  if (n0 >= N || m_cnt <= 0) return;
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

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t col = lane * 4; col < K; col += 128) {
    const uint2 p0 = *reinterpret_cast<const uint2*>(w0 + col);
    const uint2 p1 = *reinterpret_cast<const uint2*>(w1 + col);
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < m_cnt) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(m_base + m) * static_cast<size_t>(K) + col);
        a0[m] += dot_bf16x4(p0, xv);
        a1[m] += dot_bf16x4(p1, xv);
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < m_cnt) {
      float s0 = a0[m], s1 = a1[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
      }
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m_base + m) * static_cast<size_t>(N) + n0;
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
          acc[i][j] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a_frag[i], b_frag[j], acc[i][j]);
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
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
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
    const float* __restrict__ attn_sinks,  // [n_q_heads] (used when n_splits == 1)
    float* __restrict__ O_out,             // [M_total, n_q_heads * 64] (used when n_splits == 1)
    uint16_t* __restrict__ O_bf16,         // optional [M_total, n_q_heads * 64] (n_splits == 1)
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
    if (n_splits == 1) {
      const size_t out_off = (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u + 2 * lane;
      O_out[out_off] = 0.0f;
      O_out[out_off + 1] = 0.0f;
      if (O_bf16) {
        O_bf16[out_off] = 0u;
        O_bf16[out_off + 1] = 0u;
      }
      return;
    }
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

  // When n_splits == 1, initialize directly with the per-head attention sink logit
  // and fuse normalization + inv_fwht64 + direct output write (skips reduce dispatch & barrier!).
  float mx = (n_splits == 1) ? attn_sinks[qh] : -1e30f;
  float den = (n_splits == 1) ? 1.0f : 0.0f;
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
      const uint32_t kp = *reinterpret_cast<const uint32_t*>(swa_k_pool + off);
      const float k0 = dev_f16_to_f32(static_cast<uint16_t>(kp & 0xffffu));
      const float k1 = dev_f16_to_f32(static_cast<uint16_t>(kp >> 16u));
      float dot = fmaf(q0, k0, q1 * k1);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
      const float new_mx = fmaxf(mx, dot);
      const float alpha = __expf(mx - new_mx);
      const float p = __expf(dot - new_mx);
      const uint32_t vp = *reinterpret_cast<const uint32_t*>(swa_v_pool + off);
      const float v0 = dev_f16_to_f32(static_cast<uint16_t>(vp & 0xffffu));
      const float v1 = dev_f16_to_f32(static_cast<uint16_t>(vp >> 16u));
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
        const uint32_t kp = *reinterpret_cast<const uint32_t*>(glob_k_pool + hs * 128u + 4 * lane);
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(glob_v_pool + hs * 128u + 4 * lane);
        k0 = dev_f16_to_f32(static_cast<uint16_t>(kp & 0xffffu));
        k1 = dev_f16_to_f32(static_cast<uint16_t>(kp >> 16u));
        v0 = dev_f16_to_f32(static_cast<uint16_t>(vp & 0xffffu));
        v1 = dev_f16_to_f32(static_cast<uint16_t>(vp >> 16u));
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

  if (n_splits == 1) {
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    float2 ov = make_float2(o0 * inv_den, o1 * inv_den);
    if (!is_swa && kv_quant_mode != 0) {
      kps::keel::tq_kv::dev_fwht64_wave32_contig(ov, lane, /*inverse=*/true);
    }
    const size_t out_off = (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u + 2 * lane;
    O_out[out_off] = ov.x;
    O_out[out_off + 1] = ov.y;
    if (O_bf16) {
      O_bf16[out_off] = dev_f32_to_bf16_rn(ov.x);
      O_bf16[out_off + 1] = dev_f32_to_bf16_rn(ov.y);
    }
    return;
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
    int8_t* __restrict__ O_q8_qs,           // optional [M_total, n_q_heads * 64]
    float* __restrict__ O_q8_d,             // optional [M_total, n_q_heads * 2]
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
  if (O_q8_qs) {
    float amax = fmaxf(fabsf(ov.x), fabsf(ov.y));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 16));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    O_q8_qs[out_off] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(ov.x * inv))));
    O_q8_qs[out_off + 1] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(ov.y * inv))));
    if ((lane & 15) == 0) {
      O_q8_d[(static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 2u + (lane >> 4)] = sc;
    }
  }
}

// ---------------------------------------------------------------------------
// 7C. Cooperative 4-Wave Single-Dispatch Decode Attention (n_splits == 1!).
// Launches 4 Wave32s per (qh, m) = 256 waves at M=1 (4x better CU occupancy!),
// reduces 4 partial splits in 1 KiB LDS + attn_sinks + fused inv_fwht64 + Q8_1 in ONE dispatch!
// Grid: (n_q_heads, M_decode, 1), Block: 128 (4 Wave32s).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_hearth_attn_decode_single(
    const float* __restrict__ Q,
    const HearthRowMeta* __restrict__ row_meta,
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
    int8_t* __restrict__ O_q8_qs,
    float* __restrict__ O_q8_d,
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
    int32_t kv_quant_mode) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  if (qh >= n_q_heads || m >= M_decode) return;

  const HearthRowMeta rm = row_meta[m];
  const int32_t t_end = rm.pos + 1;
  const int32_t t_win_start = is_swa ? max(0, t_end - sliding_window) : 0;
  const int32_t span = t_end - t_win_start;
  const int32_t chunk = (span + 3) >> 2;
  const int32_t t0 = t_win_start + wave * chunk;
  const int32_t t1 = min(t_end, t0 + chunk);

  __shared__ float sO[4][64];
  __shared__ float sM[4];
  __shared__ float sL[4];

  float mx = -1e30f;
  float den = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  if (t0 < t1) {
    const int32_t kvh = qh / (n_q_heads / n_kv_heads);
    const float* q_ptr = Q + (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u;
    constexpr float kInvSqrt64 = 0.125f;
    const float q0 = q_ptr[2 * lane] * kInvSqrt64;
    const float q1 = q_ptr[2 * lane + 1] * kInvSqrt64;

    if (is_swa) {
      const size_t slot_base =
          ((static_cast<size_t>(layer_pool_idx) * static_cast<size_t>(max_slots) + rm.slot) *
               static_cast<size_t>(n_kv_heads) +
           kvh) *
          static_cast<size_t>(swa_ring);
      for (int32_t t = t0; t < t1; ++t) {
        const int32_t rp = t % swa_ring;
        const size_t off = (slot_base + rp) * 64u + 2 * lane;
        const uint32_t kp = *reinterpret_cast<const uint32_t*>(swa_k_pool + off);
        const float k0 = dev_f16_to_f32(static_cast<uint16_t>(kp & 0xffffu));
        const float k1 = dev_f16_to_f32(static_cast<uint16_t>(kp >> 16u));
        float dot = fmaf(q0, k0, q1 * k1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
        const float new_mx = fmaxf(mx, dot);
        const float alpha = __expf(mx - new_mx);
        const float p = __expf(dot - new_mx);
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(swa_v_pool + off);
        const float v0 = dev_f16_to_f32(static_cast<uint16_t>(vp & 0xffffu));
        const float v1 = dev_f16_to_f32(static_cast<uint16_t>(vp >> 16u));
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
          const uint32_t kp = *reinterpret_cast<const uint32_t*>(glob_k_pool + hs * 128u + 4 * lane);
          const uint32_t vp = *reinterpret_cast<const uint32_t*>(glob_v_pool + hs * 128u + 4 * lane);
          k0 = dev_f16_to_f32(static_cast<uint16_t>(kp & 0xffffu));
          k1 = dev_f16_to_f32(static_cast<uint16_t>(kp >> 16u));
          v0 = dev_f16_to_f32(static_cast<uint16_t>(vp & 0xffffu));
          v1 = dev_f16_to_f32(static_cast<uint16_t>(vp >> 16u));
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
  }

  sO[wave][2 * lane] = o0;
  sO[wave][2 * lane + 1] = o1;
  if (lane == 0) {
    sM[wave] = mx;
    sL[wave] = den;
  }
  __syncthreads();

  if (wave == 0) {
    float gmx = attn_sinks[qh];
    float gden = 1.0f;
    float go0 = 0.0f;
    float go1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float sm = sM[w];
      const float sl = sL[w];
      if (sl <= 0.0f) continue;
      const float new_mx = fmaxf(gmx, sm);
      const float alpha = __expf(gmx - new_mx);
      const float beta = __expf(sm - new_mx);
      go0 = fmaf(go0, alpha, beta * sO[w][2 * lane]);
      go1 = fmaf(go1, alpha, beta * sO[w][2 * lane + 1]);
      gden = fmaf(gden, alpha, beta * sl);
      gmx = new_mx;
    }
    const float inv_den = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
    float2 ov = make_float2(go0 * inv_den, go1 * inv_den);
    if (!is_swa && kv_quant_mode != 0) {
      kps::keel::tq_kv::dev_fwht64_wave32_contig(ov, lane, /*inverse=*/true);
    }
    const size_t out_off = (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 64u + 2 * lane;
    O_out[out_off] = ov.x;
    O_out[out_off + 1] = ov.y;
    if (O_bf16) {
      O_bf16[out_off] = dev_f32_to_bf16_rn(ov.x);
      O_bf16[out_off + 1] = dev_f32_to_bf16_rn(ov.y);
    }
    if (O_q8_qs) {
      float amax = fmaxf(fabsf(ov.x), fabsf(ov.y));
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 16));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      O_q8_qs[out_off] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(ov.x * inv))));
      O_q8_qs[out_off + 1] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(ov.y * inv))));
      if ((lane & 15) == 0) {
        O_q8_d[(static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + qh) * 2u + (lane >> 4)] = sc;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Prefill Wave32 BF16 WMMA FlashAttn-2 (hd=64, Attention Sinks, Fused inv_fwht64).
// 1 Block (128 threads = 4 Wave32s) processes 64 Q rows (16 Q rows/wave) of 1 Q head
// against 32-token KV tiles in BF16 LDS using hardware 16x16x16 BF16 WMMA!
// Grid: (num_prefill_tiles, n_q_heads, 1), Block: 128.
// ---------------------------------------------------------------------------
#if !defined(__gfx1200__) && !defined(__gfx1201__)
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
#endif  // !gfx1200 && !gfx1201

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
// 9. Fused F32 Router (D -> 128 + bias) + Exact Top-4 Softmax (2 threads/expert, float4 LDS).
// Grid: (M, 1, 1), Block: 256 (8 waves, 2 threads per expert, ideal for M >= 16!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_router_f32_top4(
    const float* __restrict__ X,           // [M, D]
    const float* __restrict__ W_router,    // [E, D] F32
    const float* __restrict__ b_router,    // [E] F32
    int32_t* __restrict__ topk_ids,        // [M, 4]
    float* __restrict__ topk_weights,      // [M, 4]
    int32_t M,
    int32_t D,
    int32_t E) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  __shared__ float sX[2880];
  __shared__ float sLogits[128];

  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * static_cast<size_t>(D));
  float4* sx4 = reinterpret_cast<float4*>(sX);
  for (int32_t c = tid; c < d4; c += 256) sx4[c] = x4[c];
  __syncthreads();

  const int32_t e = tid >> 1;      // 0..127
  const int32_t half = tid & 1;    // 0..1
  float acc = 0.0f;
  if (e < E) {
    const float4* w4 = reinterpret_cast<const float4*>(W_router + static_cast<size_t>(e) * static_cast<size_t>(D));
    for (int32_t c = half; c < d4; c += 2) {
      const float4 wv = w4[c];
      const float4 xv = sx4[c];
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
  }
  acc += __shfl_xor(acc, 1, 32);
  if (half == 0) {
    float lg = -1e30f;
    if (e < E) {
      lg = acc + (b_router ? b_router[e] : 0.0f);
      if (!(lg == lg)) lg = -1e29f;
    }
    sLogits[e] = lg;
  }
  __syncthreads();

  // Wave 0 selects exact Top-4 (smallest expert ID breaks ties) and applies softmax.
  if (tid < 32) {
    const int32_t lane = tid;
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

// 11A-1. Lean M==1 SOA MXFP4 MoE W13 (32 VGPRs, 16 waves/CU, Pre-paired FP16 X -> 1x uint4 load!).
// Writes mid_fp16 (FP16) so W2 reads half the bytes with zero F32->FP16 conversion!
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
    const uint32_t* __restrict__ X_fp16_paired,
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ mid_fp16,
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
  const uint4* xp4 = reinterpret_cast<const uint4*>(X_fp16_paired);

  const int32_t grp = lane >> 2;  // 0..7
  const int32_t q = lane & 3;     // 0..3

  float ag = 0.0f, au = 0.0f;
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const int32_t idx = b * 4 + q;
    const uint32_t g4 = gq[idx];
    const uint32_t u4 = uq[idx];
    const float scg = dev_mxfp4_half_scale(gs[b]);
    const float scu = dev_mxfp4_half_scale(us[b]);
    const uint4 raw = xp4[idx];
    fp16_vec2_t xp[4];
    __builtin_memcpy(xp, &raw, 16);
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
    mid_fp16[static_cast<size_t>(k_slot) * static_cast<size_t>(inter) + row_i] =
        dev_f32_to_f16(dev_hearth_swiglu(ag + bg, au + bu, swiglu_alpha, swiglu_limit));
  }
}

// 11A-2. Lean M==1 2-Row-Per-Wave SOA MXFP4 MoE W2 (FP16 mid_in, zero F32->FP16 cvt!).
// Grid: (ceil(D / 8), 4, 1), Block: 128.
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_m1(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ mid_fp16,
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
  const uint16_t* m0 = mid_fp16 + static_cast<size_t>(k_slot) * static_cast<size_t>(inter);

  const int32_t grp = lane >> 2;
  const int32_t q = lane & 3;

  auto pk = [](uint32_t lo16, uint32_t hi16) __attribute__((always_inline)) -> fp16_vec2_t {
    const uint32_t u = (lo16 & 0xffffu) | ((hi16 & 0xffffu) << 16u);
    fp16_vec2_t r;
    __builtin_memcpy(&r, &u, 4);
    return r;
  };

  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const uint32_t v0 = dq0[b * 4 + q];
    const uint32_t v1 = dq1[b * 4 + q];
    const float sc0 = dev_mxfp4_half_scale(ds0[b]);
    const float sc1 = dev_mxfp4_half_scale(ds1[b]);
    const int32_t col = (b << 5) + q * 4;
    const uint2 xlo = *reinterpret_cast<const uint2*>(m0 + col);
    const uint2 xhi = *reinterpret_cast<const uint2*>(m0 + col + 16);
    fp16_vec2_t xp[4] = {
        pk(xlo.x, xhi.x),
        pk(xlo.x >> 16u, xhi.x >> 16u),
        pk(xlo.y, xhi.y),
        pk(xlo.y >> 16u, xhi.y >> 16u)};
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
// Uses pre-paired FP16 X (1x uint4 load per token, zero F32->FP16 cvt!) and writes FP16 mid_fp16!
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
    const uint32_t* __restrict__ X_fp16_paired,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ mid_fp16,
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
  const float bg = b_gate ? b_gate[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
  const float bu = b_up ? b_up[static_cast<size_t>(e) * static_cast<size_t>(inter) + row_i] : 0.0f;
  const size_t x_row_u4 = static_cast<size_t>(nblk) * 4u;

  if (cnt == 1) {
    const uint4* xp4 = reinterpret_cast<const uint4*>(X_fp16_paired) + static_cast<size_t>(sTok[0]) * x_row_u4;
    float ag = 0.0f, au = 0.0f;
#pragma unroll 1
    for (int32_t b = grp; b < nblk; b += 8) {
      const int32_t idx = b * 4 + q;
      const uint32_t g4 = gq[idx];
      const uint32_t u4 = uq[idx];
      const float scg = dev_mxfp4_half_scale(gs[b]);
      const float scu = dev_mxfp4_half_scale(us[b]);
      const uint4 raw = xp4[idx];
      fp16_vec2_t xp[4];
      __builtin_memcpy(xp, &raw, 16);
      ag = fmaf(scg, dev_dot_mxfp4x8_fdot2(g4, sPair, xp), ag);
      au = fmaf(scu, dev_dot_mxfp4x8_fdot2(u4, sPair, xp), au);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ag += __shfl_xor(ag, off, 32);
      au += __shfl_xor(au, off, 32);
    }
    if (lane == 0) {
      mid_fp16[static_cast<size_t>(sSlot[0]) * static_cast<size_t>(inter) + row_i] =
          dev_f32_to_f16(dev_hearth_swiglu(ag + bg, au + bu, swiglu_alpha, swiglu_limit));
    }
    return;
  }

  float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = grp; b < nblk; b += 8) {
    const int32_t idx = b * 4 + q;
    const uint32_t g4 = gq[idx];
    const uint32_t u4 = uq[idx];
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
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < cnt) {
        const uint4 raw = reinterpret_cast<const uint4*>(X_fp16_paired)[static_cast<size_t>(sTok[k]) * x_row_u4 + idx];
        fp16_vec2_t xp[4];
        __builtin_memcpy(xp, &raw, 16);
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
        mid_fp16[static_cast<size_t>(sSlot[k]) * static_cast<size_t>(inter) + row_i] =
            dev_f32_to_f16(dev_hearth_swiglu(sg + bg, su + bu, swiglu_alpha, swiglu_limit));
      }
    }
  }
}

// 11B-2. Grouped SOA MXFP4 MoE W2 (Down + Bias) 2-Row-Per-Wave GEMV (FP16 mid_in, tile_max = 8).
// Grid: (ceil(D / 8), max_tickets, 1), Block: 128 (4 waves x 2 rows = 8 rows/blk).
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_gemv(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ mid_fp16,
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
  const float bd0 = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0] : 0.0f;
  const float bd1 = (b_down && has1) ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + r0 + 1] : 0.0f;

  auto pk = [](uint32_t lo16, uint32_t hi16) __attribute__((always_inline)) -> fp16_vec2_t {
    const uint32_t u = (lo16 & 0xffffu) | ((hi16 & 0xffffu) << 16u);
    fp16_vec2_t r;
    __builtin_memcpy(&r, &u, 4);
    return r;
  };

  if (cnt == 1) {
    const uint16_t* m0 = mid_fp16 + static_cast<size_t>(sSlot[0]) * static_cast<size_t>(inter);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
    for (int32_t b = grp; b < nblk; b += 8) {
      const uint32_t v0 = dq0[b * 4 + q];
      const uint32_t v1 = dq1[b * 4 + q];
      const float sc0 = dev_mxfp4_half_scale(ds0[b]);
      const float sc1 = dev_mxfp4_half_scale(ds1[b]);
      const int32_t col = (b << 5) + q * 4;
      const uint2 xlo = *reinterpret_cast<const uint2*>(m0 + col);
      const uint2 xhi = *reinterpret_cast<const uint2*>(m0 + col + 16);
      fp16_vec2_t xp[4] = {
          pk(xlo.x, xhi.x), pk(xlo.x >> 16u, xhi.x >> 16u),
          pk(xlo.y, xhi.y), pk(xlo.y >> 16u, xhi.y >> 16u)};
      s0 = fmaf(sc0, dev_dot_mxfp4x8_fdot2(v0, sPair, xp), s0);
      s1 = fmaf(sc1, dev_dot_mxfp4x8_fdot2(v1, sPair, xp), s1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s0 += __shfl_xor(s0, off, 32);
      s1 += __shfl_xor(s1, off, 32);
    }
    if (lane == 0) {
      const size_t base = static_cast<size_t>(sSlot[0]) * static_cast<size_t>(D) + r0;
      down_out[base] = s0 + bd0;
      if (has1) down_out[base + 1] = s1 + bd1;
    }
    return;
  }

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
        const uint16_t* mk = mid_fp16 + static_cast<size_t>(sSlot[k]) * static_cast<size_t>(inter);
        const uint2 xlo = *reinterpret_cast<const uint2*>(mk + col);
        const uint2 xhi = *reinterpret_cast<const uint2*>(mk + col + 16);
        fp16_vec2_t xp[4] = {
            pk(xlo.x, xhi.x), pk(xlo.x >> 16u, xhi.x >> 16u),
            pk(xlo.y, xhi.y), pk(xlo.y >> 16u, xhi.y >> 16u)};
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

// 11C-0. Grouped SOA MXFP4 MoE W13 Scale-Outside FP16 WMMA 32x64 (tile_max = 32, K_TILE = 128).
// Loads 4 consecutive K-blocks (64 contiguous bytes = 1 full cache line per row!) across 4
// consecutive lanes (4 x uint4 = 100% coalesced DRAM!), caches 4-block E8M0 scales in LDS,
// and unpacks via 1-cycle wave32 __shfl + sPair[256] straight into FP16 WMMA (zero scalar cvt!).
// Grid: (ceil(inter / 64), max_tickets, 1), Block: 128 (2x2 waves: 16M x 32N per wave).
#if !defined(__gfx1200__) && !defined(__gfx1201__)
__global__ void __launch_bounds__(128, 2) k_hearth_moe_w13_mxfp4_soa_wmma32(
    const uint8_t* __restrict__ Wg_qs,
    const uint8_t* __restrict__ Wg_sc,
    const float* __restrict__ b_gate,
    const uint8_t* __restrict__ Wu_qs,
    const uint8_t* __restrict__ Wu_sc,
    const float* __restrict__ b_up,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ X_fp16,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ mid_fp16,
    int32_t D,
    int32_t inter,
    float swiglu_alpha,
    float swiglu_limit) {
  const int32_t t_idx = static_cast<int32_t>(blockIdx.y);
  if (t_idx >= *d_num_tickets) return;

  const HearthMoeTicket tk = tickets[t_idx];
  const int32_t e = tk.expert_id;
  const int32_t cnt = tk.count;  // 1..32
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (tile_n >= inter) return;

  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const bool wave_active = (wm < cnt);

  const int32_t nblk = D >> 5;
  const size_t qs_row_u4 = static_cast<size_t>(nblk);
  const uint4* wg_q_e = reinterpret_cast<const uint4*>(Wg_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wg_s_e = Wg_sc + static_cast<size_t>(e) * sc_expert_stride;
  const uint4* wu_q_e = reinterpret_cast<const uint4*>(Wu_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wu_s_e = Wu_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[32][136];
  __shared__ uint16_t sB[64][40];
  __shared__ uint8_t sSc[64][4];
  __shared__ int32_t sTok[32];
  __shared__ int32_t sSlot[32];

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 32) {
    sTok[tid] = (tid < cnt) ? bucket_token[tk.offset + tid] : 0;
    sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  }
  __syncthreads();

  f32_vec8_t acc_g[2], acc_u[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc_g[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int32_t a_row = tid >> 2;      // 0..31
  const int32_t a_q = (tid & 3) * 8;   // 0, 8, 16, 24
  const int32_t r0 = tid >> 2;         // 0..31 (4 consecutive lanes per row!)
  const int32_t r1 = r0 + 32;          // 32..63
  const int32_t q4 = tid & 3;          // 0..3
  const int32_t lane_base = lane & ~3;
  const int32_t g_n0 = tile_n + r0;
  const int32_t g_n1 = tile_n + r1;
  const uint32_t* sPair_u32 = reinterpret_cast<const uint32_t*>(sPair);

  auto unpack_4b_to_lds = [&](uint32_t w4, uint16_t* row_lds) __attribute__((always_inline)) {
    const uint32_t p0 = sPair_u32[w4 & 0xffu];
    const uint32_t p1 = sPair_u32[(w4 >> 8u) & 0xffu];
    const uint32_t p2 = sPair_u32[(w4 >> 16u) & 0xffu];
    const uint32_t p3 = sPair_u32[(w4 >> 24u) & 0xffu];
    *reinterpret_cast<uint2*>(row_lds + q4 * 4) =
        make_uint2((p0 & 0xffffu) | ((p1 & 0xffffu) << 16u), (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u));
    *reinterpret_cast<uint2*>(row_lds + q4 * 4 + 16) =
        make_uint2((p0 >> 16u) | ((p1 >> 16u) << 16u), (p2 >> 16u) | ((p3 >> 16u) << 16u));
  };
  auto pick_word = [&](uint4 v, int32_t src_lane) __attribute__((always_inline)) -> uint32_t {
    const uint32_t w0 = __shfl(v.x, src_lane, 32);
    const uint32_t w1 = __shfl(v.y, src_lane, 32);
    const uint32_t w2 = __shfl(v.z, src_lane, 32);
    const uint32_t w3 = __shfl(v.w, src_lane, 32);
    return (q4 == 0) ? w0 : ((q4 == 1) ? w1 : ((q4 == 2) ? w2 : w3));
  };

  for (int32_t blk0 = 0; blk0 < nblk; blk0 += 4) {
    const int32_t nb = min(4, nblk - blk0);
    const bool valid_b = (q4 < nb);
    // Load X for all nb blocks ONCE into sA[32][136] (zero reload between Gate and Up!).
    for (int32_t bi = 0; bi < nb; ++bi) {
      const int32_t k0 = (blk0 + bi) << 5;
      if (a_row < cnt) {
        *reinterpret_cast<uint4*>(&sA[a_row][bi * 32 + a_q]) = *reinterpret_cast<const uint4*>(
            X_fp16 + static_cast<size_t>(sTok[a_row]) * static_cast<size_t>(D) + k0 + a_q);
      } else {
        *reinterpret_cast<uint4*>(&sA[a_row][bi * 32 + a_q]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    // Pass 1: Gate (reuses sB[64][40] & sSc[64][4] -> halves VGPRs for 2x CU occupancy!).
    {
      const uint4 gq0 = (g_n0 < inter && valid_b) ? wg_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
      const uint4 gq1 = (g_n1 < inter && valid_b) ? wg_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
      sSc[r0][q4] = (g_n0 < inter && valid_b) ? wg_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
      sSc[r1][q4] = (g_n1 < inter && valid_b) ? wg_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;
#pragma unroll 1
      for (int32_t bi = 0; bi < nb; ++bi) {
        const int32_t src = lane_base + bi;
        unpack_4b_to_lds(pick_word(gq0, src), sB[r0]);
        unpack_4b_to_lds(pick_word(gq1, src), sB[r1]);
        __syncthreads();
        if (wave_active) {
          const int32_t ako = bi * 32;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int32_t local_n = wn + j * 16 + l16;
            f32_vec8_t tg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            tg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                dev_ld_fp16_frag16(&sA[wm + l16][ako]), dev_ld_fp16_frag16(&sB[local_n][0]), tg);
            tg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                dev_ld_fp16_frag16(&sA[wm + l16][ako + 16]), dev_ld_fp16_frag16(&sB[local_n][16]), tg);
            const float scg = dev_mxfp4_half_scale(sSc[local_n][bi]);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc_g[j][k] = fmaf(scg, tg[k], acc_g[j][k]);
          }
        }
        __syncthreads();
      }
    }

    // Pass 2: Up (reuses sA[32][136], sB[64][40], sSc[64][4], and the exact same VGPRs!).
    {
      const uint4 uq0 = (g_n0 < inter && valid_b) ? wu_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
      const uint4 uq1 = (g_n1 < inter && valid_b) ? wu_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
      sSc[r0][q4] = (g_n0 < inter && valid_b) ? wu_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
      sSc[r1][q4] = (g_n1 < inter && valid_b) ? wu_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;
#pragma unroll 1
      for (int32_t bi = 0; bi < nb; ++bi) {
        const int32_t src = lane_base + bi;
        unpack_4b_to_lds(pick_word(uq0, src), sB[r0]);
        unpack_4b_to_lds(pick_word(uq1, src), sB[r1]);
        __syncthreads();
        if (wave_active) {
          const int32_t ako = bi * 32;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int32_t local_n = wn + j * 16 + l16;
            f32_vec8_t tu = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            tu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                dev_ld_fp16_frag16(&sA[wm + l16][ako]), dev_ld_fp16_frag16(&sB[local_n][0]), tu);
            tu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                dev_ld_fp16_frag16(&sA[wm + l16][ako + 16]), dev_ld_fp16_frag16(&sB[local_n][16]), tu);
            const float scu = dev_mxfp4_half_scale(sSc[local_n][bi]);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc_u[j][k] = fmaf(scu, tu[k], acc_u[j][k]);
          }
        }
        __syncthreads();
      }
    }
  }

  if (!wave_active) return;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= inter) continue;
    const float bg = b_gate ? b_gate[static_cast<size_t>(e) * static_cast<size_t>(inter) + out_n] : 0.0f;
    const float bu = b_up ? b_up[static_cast<size_t>(e) * static_cast<size_t>(inter) + out_n] : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t out_m = wm + k * 2 + lhi;
      if (out_m < cnt) {
        const float v = dev_hearth_swiglu(acc_g[j][k] + bg, acc_u[j][k] + bu, swiglu_alpha, swiglu_limit);
        mid_fp16[static_cast<size_t>(sSlot[out_m]) * static_cast<size_t>(inter) + out_n] = dev_f32_to_f16(v);
      }
    }
  }
}

// 11C-0B. Grouped SOA MXFP4 MoE W2 Scale-Outside FP16 WMMA 32x64 (tile_max = 32, K_TILE = 128).
// 100% coalesced 64-byte cache-line DRAM loads + LDS scales + wave32 shuffle unpack!
// Grid: (ceil(D / 64), max_tickets, 1), Block: 128 (2x2 waves).
__global__ void __launch_bounds__(128, 2) k_hearth_moe_w2_mxfp4_soa_wmma32(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ mid_fp16,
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
  const int32_t cnt = tk.count;  // 1..32
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (tile_n >= D) return;

  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 32;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const bool wave_active = (wm < cnt);

  const int32_t nblk = inter >> 5;
  const size_t qs_row_u4 = static_cast<size_t>(nblk);
  const uint4* wd_q_e = reinterpret_cast<const uint4*>(Wd_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wd_s_e = Wd_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[32][40];
  __shared__ uint16_t sB[64][40];
  __shared__ uint8_t sSc[64][4];
  __shared__ int32_t sSlot[32];

  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  if (tid < 32) sSlot[tid] = (tid < cnt) ? bucket_slot[tk.offset + tid] : 0;
  __syncthreads();

  f32_vec8_t acc[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t a_row = tid >> 2;
  const int32_t a_q = (tid & 3) * 8;
  const int32_t r0 = tid >> 2;
  const int32_t r1 = r0 + 32;
  const int32_t q4 = tid & 3;
  const int32_t lane_base = lane & ~3;
  const int32_t g_n0 = tile_n + r0;
  const int32_t g_n1 = tile_n + r1;
  const uint32_t* sPair_u32 = reinterpret_cast<const uint32_t*>(sPair);

  auto unpack_4b_to_lds = [&](uint32_t w4, uint16_t* row_lds) __attribute__((always_inline)) {
    const uint32_t p0 = sPair_u32[w4 & 0xffu];
    const uint32_t p1 = sPair_u32[(w4 >> 8u) & 0xffu];
    const uint32_t p2 = sPair_u32[(w4 >> 16u) & 0xffu];
    const uint32_t p3 = sPair_u32[(w4 >> 24u) & 0xffu];
    *reinterpret_cast<uint2*>(row_lds + q4 * 4) =
        make_uint2((p0 & 0xffffu) | ((p1 & 0xffffu) << 16u), (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u));
    *reinterpret_cast<uint2*>(row_lds + q4 * 4 + 16) =
        make_uint2((p0 >> 16u) | ((p1 >> 16u) << 16u), (p2 >> 16u) | ((p3 >> 16u) << 16u));
  };
  auto pick_word = [&](uint4 v, int32_t src_lane) __attribute__((always_inline)) -> uint32_t {
    const uint32_t w0 = __shfl(v.x, src_lane, 32);
    const uint32_t w1 = __shfl(v.y, src_lane, 32);
    const uint32_t w2 = __shfl(v.z, src_lane, 32);
    const uint32_t w3 = __shfl(v.w, src_lane, 32);
    return (q4 == 0) ? w0 : ((q4 == 1) ? w1 : ((q4 == 2) ? w2 : w3));
  };

  for (int32_t blk0 = 0; blk0 < nblk; blk0 += 4) {
    const int32_t nb = min(4, nblk - blk0);
    const bool valid_b = (q4 < nb);
    const uint4 dq0 = (g_n0 < D && valid_b) ? wd_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 dq1 = (g_n1 < D && valid_b) ? wd_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    sSc[r0][q4] = (g_n0 < D && valid_b) ? wd_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
    sSc[r1][q4] = (g_n1 < D && valid_b) ? wd_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;

#pragma unroll 1
    for (int32_t bi = 0; bi < nb; ++bi) {
      const int32_t k0 = (blk0 + bi) << 5;
      if (a_row < cnt) {
        *reinterpret_cast<uint4*>(&sA[a_row][a_q]) = *reinterpret_cast<const uint4*>(
            mid_fp16 + static_cast<size_t>(sSlot[a_row]) * static_cast<size_t>(inter) + k0 + a_q);
      } else {
        *reinterpret_cast<uint4*>(&sA[a_row][a_q]) = make_uint4(0u, 0u, 0u, 0u);
      }
      const int32_t src = lane_base + bi;
      unpack_4b_to_lds(pick_word(dq0, src), sB[r0]);
      unpack_4b_to_lds(pick_word(dq1, src), sB[r1]);
      __syncthreads();

      if (wave_active) {
        const fp16_vec16_t a0 = dev_ld_fp16_frag16(&sA[wm + l16][0]);
        const fp16_vec16_t a1 = dev_ld_fp16_frag16(&sA[wm + l16][16]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int32_t local_n = wn + j * 16 + l16;
          f32_vec8_t td = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          td = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, dev_ld_fp16_frag16(&sB[local_n][0]), td);
          td = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, dev_ld_fp16_frag16(&sB[local_n][16]), td);
          const float scd = dev_mxfp4_half_scale(sSc[local_n][bi]);
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[j][k] = fmaf(scd, td[k], acc[j][k]);
        }
      }
      __syncthreads();
    }
  }

  if (!wave_active) return;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= D) continue;
    const float bd = b_down ? b_down[static_cast<size_t>(e) * static_cast<size_t>(D) + out_n] : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t out_m = wm + k * 2 + lhi;
      if (out_m < cnt) {
        down_out[static_cast<size_t>(sSlot[out_m]) * static_cast<size_t>(D) + out_n] = acc[j][k] + bd;
      }
    }
  }
}

// 11C-1. Grouped SOA MXFP4 MoE W13 Scale-Outside FP16 WMMA 64x64 (Prefill: tile_max = 64, K_TILE = 128).
// 100% coalesced 64-byte cache-line DRAM loads + LDS scales + wave32 shuffle unpack!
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
    const uint16_t* __restrict__ X_fp16,
    const HearthMoeTicket* __restrict__ tickets,
    const int32_t* __restrict__ d_num_tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ mid_fp16,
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

  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const bool wave_active = (wm < cnt);

  const int32_t nblk = D >> 5;
  const size_t qs_row_u4 = static_cast<size_t>(nblk);
  const uint4* wg_q_e = reinterpret_cast<const uint4*>(Wg_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wg_s_e = Wg_sc + static_cast<size_t>(e) * sc_expert_stride;
  const uint4* wu_q_e = reinterpret_cast<const uint4*>(Wu_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wu_s_e = Wu_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sBg[64][40];
  __shared__ uint16_t sBu[64][40];
  __shared__ uint8_t sScG[64][4];
  __shared__ uint8_t sScU[64][4];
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

  const int32_t load_row = tid >> 1;
  const int32_t load_half = tid & 1;
  const int32_t r0 = tid >> 2;
  const int32_t r1 = r0 + 32;
  const int32_t q4 = tid & 3;
  const int32_t lane_base = lane & ~3;
  const int32_t g_n0 = tile_n + r0;
  const int32_t g_n1 = tile_n + r1;
  const uint32_t* sPair_u32 = reinterpret_cast<const uint32_t*>(sPair);

  auto unpack_4b_to_lds = [&](uint32_t w4, uint16_t* row_lds) __attribute__((always_inline)) {
    const uint32_t p0 = sPair_u32[w4 & 0xffu];
    const uint32_t p1 = sPair_u32[(w4 >> 8u) & 0xffu];
    const uint32_t p2 = sPair_u32[(w4 >> 16u) & 0xffu];
    const uint32_t p3 = sPair_u32[(w4 >> 24u) & 0xffu];
    *reinterpret_cast<uint2*>(row_lds + q4 * 4) =
        make_uint2((p0 & 0xffffu) | ((p1 & 0xffffu) << 16u), (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u));
    *reinterpret_cast<uint2*>(row_lds + q4 * 4 + 16) =
        make_uint2((p0 >> 16u) | ((p1 >> 16u) << 16u), (p2 >> 16u) | ((p3 >> 16u) << 16u));
  };
  auto pick_word = [&](uint4 v, int32_t src_lane) __attribute__((always_inline)) -> uint32_t {
    const uint32_t w0 = __shfl(v.x, src_lane, 32);
    const uint32_t w1 = __shfl(v.y, src_lane, 32);
    const uint32_t w2 = __shfl(v.z, src_lane, 32);
    const uint32_t w3 = __shfl(v.w, src_lane, 32);
    return (q4 == 0) ? w0 : ((q4 == 1) ? w1 : ((q4 == 2) ? w2 : w3));
  };

  for (int32_t blk0 = 0; blk0 < nblk; blk0 += 4) {
    const int32_t nb = min(4, nblk - blk0);
    const bool valid_b = (q4 < nb);
    const uint4 gq0 = (g_n0 < inter && valid_b) ? wg_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 gq1 = (g_n1 < inter && valid_b) ? wg_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 uq0 = (g_n0 < inter && valid_b) ? wu_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 uq1 = (g_n1 < inter && valid_b) ? wu_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    sScG[r0][q4] = (g_n0 < inter && valid_b) ? wg_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
    sScG[r1][q4] = (g_n1 < inter && valid_b) ? wg_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;
    sScU[r0][q4] = (g_n0 < inter && valid_b) ? wu_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
    sScU[r1][q4] = (g_n1 < inter && valid_b) ? wu_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;

    for (int32_t bi = 0; bi < nb; ++bi) {
      const int32_t k0 = (blk0 + bi) << 5;
      if (load_row < cnt) {
        const uint4* xp4 = reinterpret_cast<const uint4*>(
            X_fp16 + static_cast<size_t>(sTok[load_row]) * static_cast<size_t>(D) + k0 + load_half * 16);
        uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
        dp4[0] = xp4[0]; dp4[1] = xp4[1];
      } else {
        uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
        dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      const int32_t src = lane_base + bi;
      unpack_4b_to_lds(pick_word(gq0, src), sBg[r0]);
      unpack_4b_to_lds(pick_word(gq1, src), sBg[r1]);
      unpack_4b_to_lds(pick_word(uq0, src), sBu[r0]);
      unpack_4b_to_lds(pick_word(uq1, src), sBu[r1]);
      __syncthreads();

      if (wave_active) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int32_t local_n = wn + j * 16 + l16;
          const float scg = dev_mxfp4_half_scale(sScG[local_n][bi]);
          const float scu = dev_mxfp4_half_scale(sScU[local_n][bi]);
          const fp16_vec16_t bg0 = dev_ld_fp16_frag16(&sBg[local_n][0]);
          const fp16_vec16_t bg1 = dev_ld_fp16_frag16(&sBg[local_n][16]);
          const fp16_vec16_t bu0 = dev_ld_fp16_frag16(&sBu[local_n][0]);
          const fp16_vec16_t bu1 = dev_ld_fp16_frag16(&sBu[local_n][16]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            if (wm + i * 16 < cnt) {
              const fp16_vec16_t a0 = dev_ld_fp16_frag16(&sA[wm + i * 16 + l16][0]);
              const fp16_vec16_t a1 = dev_ld_fp16_frag16(&sA[wm + i * 16 + l16][16]);
              f32_vec8_t tg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
              f32_vec8_t tu = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
              tg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, tg);
              tg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, tg);
              tu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, tu);
              tu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, tu);
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                acc_g[i][j][k] = fmaf(scg, tg[k], acc_g[i][j][k]);
                acc_u[i][j][k] = fmaf(scu, tu[k], acc_u[i][j][k]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (!wave_active) return;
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
          mid_fp16[static_cast<size_t>(sSlot[out_m]) * static_cast<size_t>(inter) + out_n] = dev_f32_to_f16(v);
        }
      }
    }
  }
}

// 11C-2. Grouped SOA MXFP4 MoE W2 Scale-Outside FP16 WMMA 64x64 (tile_max = 64, K_TILE = 128).
// 100% coalesced 64-byte cache-line DRAM loads + LDS scales + wave32 shuffle unpack!
// Grid: (ceil(D / 64), max_tickets, 1), Block: 128 (2x2 waves).
__global__ void __launch_bounds__(128) k_hearth_moe_w2_mxfp4_soa_wmma64(
    const uint8_t* __restrict__ Wd_qs,
    const uint8_t* __restrict__ Wd_sc,
    const float* __restrict__ b_down,
    size_t qs_expert_stride,
    size_t sc_expert_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ mid_fp16,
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

  using kps::keel::gpu_compat::f32_vec8_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const bool wave_active = (wm < cnt);

  const int32_t nblk = inter >> 5;
  const size_t qs_row_u4 = static_cast<size_t>(nblk);
  const uint4* wd_q_e = reinterpret_cast<const uint4*>(Wd_qs + static_cast<size_t>(e) * qs_expert_stride);
  const uint8_t* wd_s_e = Wd_sc + static_cast<size_t>(e) * sc_expert_stride;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];
  __shared__ uint8_t sSc[64][4];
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
  const int32_t r0 = tid >> 2;
  const int32_t r1 = r0 + 32;
  const int32_t q4 = tid & 3;
  const int32_t lane_base = lane & ~3;
  const int32_t g_n0 = tile_n + r0;
  const int32_t g_n1 = tile_n + r1;
  const uint32_t* sPair_u32 = reinterpret_cast<const uint32_t*>(sPair);

  auto unpack_4b_to_lds = [&](uint32_t w4, uint16_t* row_lds) __attribute__((always_inline)) {
    const uint32_t p0 = sPair_u32[w4 & 0xffu];
    const uint32_t p1 = sPair_u32[(w4 >> 8u) & 0xffu];
    const uint32_t p2 = sPair_u32[(w4 >> 16u) & 0xffu];
    const uint32_t p3 = sPair_u32[(w4 >> 24u) & 0xffu];
    *reinterpret_cast<uint2*>(row_lds + q4 * 4) =
        make_uint2((p0 & 0xffffu) | ((p1 & 0xffffu) << 16u), (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u));
    *reinterpret_cast<uint2*>(row_lds + q4 * 4 + 16) =
        make_uint2((p0 >> 16u) | ((p1 >> 16u) << 16u), (p2 >> 16u) | ((p3 >> 16u) << 16u));
  };
  auto pick_word = [&](uint4 v, int32_t src_lane) __attribute__((always_inline)) -> uint32_t {
    const uint32_t w0 = __shfl(v.x, src_lane, 32);
    const uint32_t w1 = __shfl(v.y, src_lane, 32);
    const uint32_t w2 = __shfl(v.z, src_lane, 32);
    const uint32_t w3 = __shfl(v.w, src_lane, 32);
    return (q4 == 0) ? w0 : ((q4 == 1) ? w1 : ((q4 == 2) ? w2 : w3));
  };

  for (int32_t blk0 = 0; blk0 < nblk; blk0 += 4) {
    const int32_t nb = min(4, nblk - blk0);
    const bool valid_b = (q4 < nb);
    const uint4 dq0 = (g_n0 < D && valid_b) ? wd_q_e[static_cast<size_t>(g_n0) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 dq1 = (g_n1 < D && valid_b) ? wd_q_e[static_cast<size_t>(g_n1) * qs_row_u4 + blk0 + q4] : make_uint4(0u, 0u, 0u, 0u);
    sSc[r0][q4] = (g_n0 < D && valid_b) ? wd_s_e[static_cast<size_t>(g_n0) * sc_row_stride + blk0 + q4] : 0u;
    sSc[r1][q4] = (g_n1 < D && valid_b) ? wd_s_e[static_cast<size_t>(g_n1) * sc_row_stride + blk0 + q4] : 0u;

#pragma unroll 1
    for (int32_t bi = 0; bi < nb; ++bi) {
      const int32_t k0 = (blk0 + bi) << 5;
      if (load_row < cnt) {
        const uint4* mp4 = reinterpret_cast<const uint4*>(
            mid_fp16 + static_cast<size_t>(sSlot[load_row]) * static_cast<size_t>(inter) + k0 + load_half * 16);
        uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
        dp4[0] = mp4[0]; dp4[1] = mp4[1];
      } else {
        uint4* dp4 = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
        dp4[0] = make_uint4(0u, 0u, 0u, 0u); dp4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      const int32_t src = lane_base + bi;
      unpack_4b_to_lds(pick_word(dq0, src), sB[r0]);
      unpack_4b_to_lds(pick_word(dq1, src), sB[r1]);
      __syncthreads();

      if (wave_active) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int32_t local_n = wn + j * 16 + l16;
          const float scd = dev_mxfp4_half_scale(sSc[local_n][bi]);
          const fp16_vec16_t b0 = dev_ld_fp16_frag16(&sB[local_n][0]);
          const fp16_vec16_t b1 = dev_ld_fp16_frag16(&sB[local_n][16]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            if (wm + i * 16 < cnt) {
              const fp16_vec16_t a0 = dev_ld_fp16_frag16(&sA[wm + i * 16 + l16][0]);
              const fp16_vec16_t a1 = dev_ld_fp16_frag16(&sA[wm + i * 16 + l16][16]);
              f32_vec8_t td = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
              td = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, td);
              td = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, td);
#pragma unroll
              for (int k = 0; k < 8; ++k) acc[i][j][k] = fmaf(scd, td[k], acc[i][j][k]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (!wave_active) return;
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
#endif  // !gfx1200 && !gfx1201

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
// 13B. Fused MoE Residual Reduce-Add + Next-Layer (or Final) RMSNorm -> F32 + BF16 + Q8_1!
// Eliminates 36 dispatches + 36 GPU barriers + 36 h_inout DRAM round-trips per frame!
// Grid: (M, 1, 1), Block: 256 (8 Wave32s).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_moe_reduce_rmsnorm(
    const float* __restrict__ down_out,
    const float* __restrict__ topk_weights,
    float* __restrict__ h_inout,
    const float* __restrict__ norm_weight,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_d,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* w = topk_weights + static_cast<size_t>(m) * 4u;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const size_t d_stride = static_cast<size_t>(D);
  const float* d0 = down_out + static_cast<size_t>(m) * 4u * d_stride;
  const float* d1 = d0 + d_stride;
  const float* d2 = d1 + d_stride;
  const float* d3 = d2 + d_stride;
  float* h = h_inout + static_cast<size_t>(m) * d_stride;

  const int32_t nblk = D >> 5;
  float ss = 0.0f;
  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t col = (b << 5) + lane;
    float hv = h[col];
    hv = fmaf(w0, d0[col], hv);
    hv = fmaf(w1, d1[col], hv);
    hv = fmaf(w2, d2[col], hv);
    hv = fmaf(w3, d3[col], hv);
    h[col] = hv;
    ss = fmaf(hv, hv, ss);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float total = s_wave[lane & 7];
#pragma unroll
  for (int32_t off = 4; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
  const float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

  float* yf = out_f32 + static_cast<size_t>(m) * d_stride;
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * d_stride) : nullptr;
  int8_t* yq = out_q8_qs ? (out_q8_qs + static_cast<size_t>(m) * d_stride) : nullptr;
  float* yd = out_q8_d ? (out_q8_d + static_cast<size_t>(m) * static_cast<size_t>(nblk)) : nullptr;

  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t col = (b << 5) + lane;
    const float o = h[col] * inv_rms * norm_weight[col];
    yf[col] = o;
    if (yb) yb[col] = dev_f32_to_bf16_rn(o);
    if (yq) {
      float amax = fabsf(o);
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      yq[col] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(o * inv))));
      if (lane == 0) yd[b] = sc;
    }
  }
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

// ---------------------------------------------------------------------------
// 15. Fast GPU Argmax over [M_logit, V] FP32 logits (smallest ID breaks ties).
// Runs while logits are hot in MALL/L2 so greedy decode/verify reads 4B/row instead of 804KB!
// Grid: (M_logit, 1, 1), Block: 256 (8 Wave32s, float4 vectorized).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_hearth_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t M_logit,
    int32_t V) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M_logit) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
  float bv = 0.0f;
  int32_t bi = V;

  // Bit-level finite check so -ffast-math (-ffinite-math-only) never drops NaN/Inf guards.
  auto consider = [&](float val, int32_t idx) __attribute__((always_inline)) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &val, 4);
    if ((bits & 0x7fffffffu) < 0x7f800000u &&
        (bi == V || val > bv || (val == bv && idx < bi))) {
      bv = val;
      bi = idx;
    }
  };

  if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
    const int32_t v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t c = tid; c < v4; c += 256) {
      const float4 x = row4[c];
      const int32_t base = c << 2;
      consider(x.x, base);
      consider(x.y, base + 1);
      consider(x.z, base + 2);
      consider(x.w, base + 3);
    }
    for (int32_t c = (v4 << 2) + tid; c < V; c += 256) {
      consider(row[c], c);
    }
  } else {
    for (int32_t c = tid; c < V; c += 256) {
      consider(row[c], c);
    }
  }

#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(bv, off, 32);
    const int32_t oi = __shfl_xor(bi, off, 32);
    if (oi < V && (bi == V || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }

  __shared__ float sVal[8];
  __shared__ int32_t sId[8];
  if (lane == 0) {
    sVal[wave] = bv;
    sId[wave] = bi;
  }
  __syncthreads();

  if (wave == 0) {
    float wv = (lane < 8) ? sVal[lane] : 0.0f;
    int32_t wi = (lane < 8) ? sId[lane] : V;
#pragma unroll
    for (int32_t off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor(wv, off, 32);
      const int32_t oi = __shfl_xor(wi, off, 32);
      if (oi < V && (wi == V || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) out_ids[m] = (wi < V) ? wi : 0;
  }
}

// ---------------------------------------------------------------------------
// 15. Hearth v9 / Airy v3 Gated Loop-Sidecar Kernels (Zero Spill, <= 32 VGPRs)
// ---------------------------------------------------------------------------

// 15a. Copy src -> dst_copy (optional) and/or write unweighted RMSNorm(src, eps) into dst_state[state_idx].
// Grid: (M, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) k_hearth_loop_copy_rms(
    const float* __restrict__ src,       // [M, D]
    float* __restrict__ dst_copy,        // [M, D] or nullptr
    float* __restrict__ dst_state,       // [S, M, D] or nullptr
    int32_t state_idx,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* x = src + row_off;
  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float ss = 0.0f;
  if (dst_copy) {
    float4* c4 = reinterpret_cast<float4*>(dst_copy + row_off);
    for (int32_t c = tid; c < d4; c += 256) {
      const float4 v = x4[c];
      c4[c] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else if (dst_state) {
    for (int32_t c = tid; c < d4; c += 256) {
      const float4 v = x4[c];
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  if (!dst_state) return;

  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
  __shared__ float sSum[8];
  if (lane == 0) sSum[wave] = ss;
  __syncthreads();
  __shared__ float sInv;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += sSum[w];
    sInv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv = sInv;
  float4* st4 = reinterpret_cast<float4*>(
      dst_state + (static_cast<size_t>(state_idx) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                      static_cast<size_t>(D));
  for (int32_t c = tid; c < d4; c += 256) {
    const float4 v = x4[c];
    st4[c] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
}

// 15b. Mix S previous-pass RMS-normed states [S, M, D] using query [4, D] -> msgs [4, M, D].
// scores[c, s] = dot(query[c], states[s, m]) / sqrt(D), softmax over s, weighted sum.
// Grid: (M, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) k_hearth_loop_messages(
    const float* __restrict__ states,    // [S, M, D]
    const float* __restrict__ query,     // [4, D]
    float* __restrict__ out_msgs,        // [4, M, D]
    int32_t M,
    int32_t S,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (m >= M) return;

  const int32_t d4 = D >> 2;
  const float scale = rsqrtf(static_cast<float>(D));
  __shared__ float sRed[8];
  __shared__ float sW[4][16];  // up to S <= 16 looped layers

  for (int32_t s = 0; s < S; ++s) {
    const float4* st4 = reinterpret_cast<const float4*>(
        states + (static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                     static_cast<size_t>(D));
    for (int32_t c = 0; c < 4; ++c) {
      const float4* q4 = reinterpret_cast<const float4*>(
          query + static_cast<size_t>(c) * static_cast<size_t>(D));
      float dot = 0.0f;
      for (int32_t i = tid; i < d4; i += 256) {
        const float4 sv = st4[i];
        const float4 qv = q4[i];
        dot = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, dot))));
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
      if (lane == 0) sRed[wave] = dot;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sRed[w];
        sW[c][s] = tot * scale;
      }
      __syncthreads();
    }
  }

  if (tid < 4) {
    const int32_t c = tid;
    float mx = sW[c][0];
    for (int32_t s = 1; s < S; ++s) mx = fmaxf(mx, sW[c][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < S; ++s) {
      const float e = expf(sW[c][s] - mx);
      sW[c][s] = e;
      sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(S));
    for (int32_t s = 0; s < S; ++s) sW[c][s] *= inv;
  }
  __syncthreads();

  for (int32_t i = tid; i < d4; i += 256) {
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t s = 0; s < S; ++s) {
      const float4* st4 = reinterpret_cast<const float4*>(
          states + (static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                       static_cast<size_t>(D));
      const float4 v = st4[i];
      const float w0 = sW[0][s], w1 = sW[1][s], w2 = sW[2][s], w3 = sW[3][s];
      acc0.x = fmaf(w0, v.x, acc0.x); acc0.y = fmaf(w0, v.y, acc0.y);
      acc0.z = fmaf(w0, v.z, acc0.z); acc0.w = fmaf(w0, v.w, acc0.w);
      acc1.x = fmaf(w1, v.x, acc1.x); acc1.y = fmaf(w1, v.y, acc1.y);
      acc1.z = fmaf(w1, v.z, acc1.z); acc1.w = fmaf(w1, v.w, acc1.w);
      acc2.x = fmaf(w2, v.x, acc2.x); acc2.y = fmaf(w2, v.y, acc2.y);
      acc2.z = fmaf(w2, v.z, acc2.z); acc2.w = fmaf(w2, v.w, acc2.w);
      acc3.x = fmaf(w3, v.x, acc3.x); acc3.y = fmaf(w3, v.y, acc3.y);
      acc3.z = fmaf(w3, v.z, acc3.z); acc3.w = fmaf(w3, v.w, acc3.w);
    }
    reinterpret_cast<float4*>(out_msgs + (0u * static_cast<size_t>(M) + m) * D)[i] = acc0;
    reinterpret_cast<float4*>(out_msgs + (1u * static_cast<size_t>(M) + m) * D)[i] = acc1;
    reinterpret_cast<float4*>(out_msgs + (2u * static_cast<size_t>(M) + m) * D)[i] = acc2;
    reinterpret_cast<float4*>(out_msgs + (3u * static_cast<size_t>(M) + m) * D)[i] = acc3;
  }
}

// 15c. Prepare concatenated RMS-normed inputs cat[m, 0..2D) = [rms(x, eps); rms(msg, eps)].
// Grid: (M, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) k_hearth_loop_ctrl_prep(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    float* __restrict__ out_cat,         // [M, 2*D]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (m >= M) return;

  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
  const float4* m4 = reinterpret_cast<const float4*>(msg + static_cast<size_t>(m) * D);
  float ssx = 0.0f, ssm = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    ssx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ssx))));
    ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    ssx += __shfl_xor(ssx, off, 32);
    ssm += __shfl_xor(ssm, off, 32);
  }
  __shared__ float sX[8], sM[8], sInvX, sInvM;
  if (lane == 0) { sX[wave] = ssx; sM[wave] = ssm; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
    for (int w = 0; w < 8; ++w) { tx += sX[w]; tm += sM[w]; }
    sInvX = rsqrtf(tx / static_cast<float>(D) + eps);
    sInvM = rsqrtf(tm / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float ix = sInvX, im = sInvM;
  float4* c0 = reinterpret_cast<float4*>(out_cat + static_cast<size_t>(m) * (2u * D));
  float4* c1 = reinterpret_cast<float4*>(out_cat + static_cast<size_t>(m) * (2u * D) + D);
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    c0[i] = make_float4(xv.x * ix, xv.y * ix, xv.z * ix, xv.w * ix);
    c1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
  }
}

// 15d. Bottleneck projection z[m, r] = dot(cat[m, 0..2D), down_w[r, 0..2D)).
// Grid: (R, M, 1), Block: 128.
__global__ void __launch_bounds__(128) k_hearth_loop_ctrl_down(
    const float* __restrict__ cat,       // [M, 2*D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t two_D) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (r >= R || m >= M) return;

  const int32_t k4 = two_D >> 2;
  const float4* c4 = reinterpret_cast<const float4*>(cat + static_cast<size_t>(m) * two_D);
  const float4* w4 = reinterpret_cast<const float4*>(down_w + static_cast<size_t>(r) * two_D);
  float acc = 0.0f;
  for (int32_t i = tid; i < k4; i += 128) {
    const float4 cv = c4[i];
    const float4 wv = w4[i];
    acc = fmaf(cv.x, wv.x, fmaf(cv.y, wv.y, fmaf(cv.z, wv.z, fmaf(cv.w, wv.w, acc))));
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  __shared__ float sRed[4];
  if (lane == 0) sRed[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    out_z[static_cast<size_t>(m) * R + r] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

// 15d-fused. Fused loop_ctrl_prep + loop_ctrl_down via dot-product linearity:
//   dot(x * inv_x, w0) + dot(msg * inv_m, w1) == inv_x * dot(x, w0) + inv_m * dot(msg, w1).
// Eliminates 32 AQL dispatches + barriers and cat[M, 2D] global traffic per step!
// Grid: (R, M, 1), Block: 128.
__global__ void __launch_bounds__(128) k_hearth_loop_ctrl_down_fused(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (r >= R || m >= M) return;

  const int32_t d4 = D >> 2;
  const size_t two_d = 2u * static_cast<size_t>(D);
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
  const float4* m4 = reinterpret_cast<const float4*>(msg + static_cast<size_t>(m) * D);
  const float4* w0 = reinterpret_cast<const float4*>(down_w + static_cast<size_t>(r) * two_d);
  const float4* w1 = reinterpret_cast<const float4*>(down_w + static_cast<size_t>(r) * two_d + D);
  float ssx = 0.0f, ssm = 0.0f, dx = 0.0f, dm = 0.0f;
  for (int32_t i = tid; i < d4; i += 128) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    const float4 u0 = w0[i];
    const float4 u1 = w1[i];
    ssx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ssx))));
    ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
    dx  = fmaf(xv.x, u0.x, fmaf(xv.y, u0.y, fmaf(xv.z, u0.z, fmaf(xv.w, u0.w, dx))));
    dm  = fmaf(mv.x, u1.x, fmaf(mv.y, u1.y, fmaf(mv.z, u1.z, fmaf(mv.w, u1.w, dm))));
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    ssx += __shfl_xor(ssx, off, 32);
    ssm += __shfl_xor(ssm, off, 32);
    dx  += __shfl_xor(dx,  off, 32);
    dm  += __shfl_xor(dm,  off, 32);
  }
  __shared__ float sRed[4][4];
  if (lane == 0) {
    sRed[0][wave] = ssx;
    sRed[1][wave] = ssm;
    sRed[2][wave] = dx;
    sRed[3][wave] = dm;
  }
  __syncthreads();
  if (tid == 0) {
    const float tx = sRed[0][0] + sRed[0][1] + sRed[0][2] + sRed[0][3];
    const float tm = sRed[1][0] + sRed[1][1] + sRed[1][2] + sRed[1][3];
    const float rx = sRed[2][0] + sRed[2][1] + sRed[2][2] + sRed[2][3];
    const float rm = sRed[3][0] + sRed[3][1] + sRed[3][2] + sRed[3][3];
    const float ix = rsqrtf(tx / static_cast<float>(D) + eps);
    const float im = rsqrtf(tm / static_cast<float>(D) + eps);
    out_z[static_cast<size_t>(m) * R + r] = ix * rx + im * rm;
  }
}

// 15e. Apply gain & forget gates:
//   g = tanh(dot(z[m], gain_w[d])), f = tanh(dot(z[m], forget_w[d]))
//   out[m, d] = x[m, d] - f * x[m, d] + g * msg[m, d]
// Grid: ((D + 3) / 4, M, 1), Block: 128 (4 waves = 4 output dims per WG).
__global__ void __launch_bounds__(128) k_hearth_loop_ctrl_apply(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ z,         // [M, R]
    const float* __restrict__ gain_w,    // [D, R]
    const float* __restrict__ forget_w,  // [D, R]
    float* __restrict__ out,             // [M, D]
    int32_t M,
    int32_t D,
    int32_t R) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (d >= D || m >= M) return;

  const float* zm = z + static_cast<size_t>(m) * R;
  const float* gw = gain_w + static_cast<size_t>(d) * R;
  const float* fw = forget_w + static_cast<size_t>(d) * R;
  float g_lin = 0.0f, f_lin = 0.0f;
  for (int32_t r = lane; r < R; r += 32) {
    const float zv = zm[r];
    g_lin = fmaf(zv, gw[r], g_lin);
    f_lin = fmaf(zv, fw[r], f_lin);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    g_lin += __shfl_xor(g_lin, off, 32);
    f_lin += __shfl_xor(f_lin, off, 32);
  }
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(m) * D + d;
    const float xv = x[idx];
    const float mv = msg[idx];
    const float g = tanhf(g_lin);
    const float f = tanhf(f_lin);
    out[idx] = xv - f * xv + g * mv;
  }
}

// ---------------------------------------------------------------------------
// 16. Per-Request Dynamic LoRA Kernels (Zero-Spill Wave32, Mixed-Batch Safe)
//     Applies y[m] += B_scaled[aid-1] @ (A[aid-1] @ x[m]) only on rows with
//     row_adapter_ids[m] in [1, num_adapters], leaving adapter_id == 0 untouched.
// ---------------------------------------------------------------------------

// 16a. Down projection: z[m, r] = dot(x[m, 0..K), A[aid-1, r, 0..K)) (0 if aid <= 0).
// Grid: (R, M, 1), Block: 128 (4 Wave32s). K must be a multiple of 4.
__global__ void __launch_bounds__(128) k_hearth_dyn_lora_down(
    const float* __restrict__ x,          // [M, K]
    const float* __restrict__ A,          // [num_adapters, R, K]
    const int32_t* __restrict__ row_aid,  // [M] (0 = off, 1..num_adapters)
    float* __restrict__ out_z,            // [M, R]
    int32_t M,
    int32_t R,
    int32_t K,
    int32_t num_adapters) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (r >= R || m >= M) return;

  const int32_t aid = row_aid[m];
  if (aid <= 0 || aid > num_adapters) {
    if (tid == 0) out_z[static_cast<size_t>(m) * R + r] = 0.0f;
    return;
  }

  const int32_t k4 = K >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
  const size_t a_row_off = (static_cast<size_t>(aid - 1) * static_cast<size_t>(R) + r) * K;
  const float4* a4 = reinterpret_cast<const float4*>(A + a_row_off);
  float acc = 0.0f;
  for (int32_t i = tid; i < k4; i += 128) {
    const float4 xv = x4[i];
    const float4 av = a4[i];
    acc = fmaf(xv.x, av.x, fmaf(xv.y, av.y, fmaf(xv.z, av.z, fmaf(xv.w, av.w, acc))));
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  __shared__ float sRed[4];
  if (lane == 0) sRed[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    out_z[static_cast<size_t>(m) * R + r] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

// 16b. Up projection + accumulate: y[m, n] += dot(z[m, 0..R), B_scaled[aid-1, n, 0..R)).
// Grid: ((N + 3) / 4, M, 1), Block: 128 (4 Wave32s = 4 output dims per WG).
__global__ void __launch_bounds__(128) k_hearth_dyn_lora_up_add(
    const float* __restrict__ z,          // [M, R]
    const float* __restrict__ B_scaled,   // [num_adapters, N, R] (eff_scale pre-folded)
    const int32_t* __restrict__ row_aid,  // [M] (0 = off, 1..num_adapters)
    float* __restrict__ y,                // [M, N] (in-place +=)
    int32_t M,
    int32_t N,
    int32_t R,
    int32_t num_adapters) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (n >= N || m >= M) return;

  const int32_t aid = row_aid[m];
  if (aid <= 0 || aid > num_adapters) return;

  const float* zm = z + static_cast<size_t>(m) * R;
  const size_t b_row_off = (static_cast<size_t>(aid - 1) * static_cast<size_t>(N) + n) * R;
  const float* bn = B_scaled + b_row_off;
  float acc = 0.0f;
  for (int32_t r = lane; r < R; r += 32) {
    acc = fmaf(zm[r], bn[r], acc);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  if (lane == 0) {
    y[static_cast<size_t>(m) * N + n] += acc;
  }
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::hearth_kernels
