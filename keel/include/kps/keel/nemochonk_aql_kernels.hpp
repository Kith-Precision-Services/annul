// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room NemoChonk (Mistral 5 Nano / Flash) Device Kernels (gfx1151 / Wave32).
//
// Composes with Hearth's proven zero-spill Q8_0 SOA sdot4/WMMA64, BF16 GEMV/WMMA64,
// argmax_f32, and OCP MXFP4 LDS pair-LUT fdot2 primitives, adding bespoke zero-spill
// RDNA3.5 (gfx1151) kernels for NemoChonk's hybrid architecture:
//   - Fused 3-stream Wide Residual Write + Dual Read + RMSNorm (+ Q8_1 / BF16 quant)
//   - Fused 24-WG 3-Householder Gated Delta Product (GDP): conv1d(4)+SiLU, L2Norm(Q,K),
//     decay/beta gates, 3-step delta rule in VGPRs, per-head-64 Mamba2 gated RMSNorm
//   - Fused DSA 4-head lightning indexer (LayerNorm + ReLU scoring + top-2048) &
//     16-head NoPE Sparse MQA-256 attention (full causal <=2048, sparse top-2048 up to 1M)
//   - Fused 512-expert score-bias Top-10 normalized-sigmoid router
//   - Zero-spill SOA MXFP4 Latent MoE (768 -> 4096 clamped ReLU^2 -> 768) via fdot2
//   - Native built-in MTP concat+norm helper.

#pragma once

#include "kps/keel/hearth_aql_kernels.hpp"

#include <cstdint>

namespace kps::keel::nemochonk_kernels {

inline constexpr int32_t kNcMaxStreams = 4;
inline constexpr int32_t kNcGdpMaxHouseholder = 4;
inline constexpr int32_t kNcDsaMaxTopK = 2048;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using hearth_kernels::dev_bf16_to_f32;
using hearth_kernels::dev_dot_mxfp4x8_fdot2;
using hearth_kernels::dev_f16_to_f32;
using hearth_kernels::dev_f32_to_bf16_rn;
using hearth_kernels::dev_f32_to_f16;
using hearth_kernels::dev_init_mxfp4_pair_lut;
using hearth_kernels::dev_mxfp4_half_scale;
using hearth_kernels::dev_pack_f4x2_to_fp16x2;
using hearth_kernels::dev_sdot16;

// Hardware 1-cycle v_perm_b32 exact OCP MXFP4 E2M1 (2x) pair -> packed IEEE-754 FP16x2!
// Every 2*E2M1 magnitude {0,1,2,3,4,6,8,12} has FP16 low byte 0x00 and high byte in
// {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}. Selector 0x0c emits literal 0x00. ZERO LDS!
__device__ __forceinline__ uint32_t nc_mxfp4_pair_to_fp16x2_perm(uint32_t n0, uint32_t n1) noexcept {
  const uint32_t sel = 0x000c000cu | ((n0 & 7u) << 8u) | ((n1 & 7u) << 24u);
  const uint32_t mag = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel);
  const uint32_t sgn = ((n0 & 8u) << 12u) | ((n1 & 8u) << 28u);
  return mag | sgn;
}

__device__ __forceinline__ uint32_t nc_mxfp4_byte_to_fp16x2_bits(uint32_t byte) noexcept {
  return nc_mxfp4_pair_to_fp16x2_perm(byte & 0xFu, (byte >> 4u) & 0xFu);
}

__device__ __forceinline__ float nc_dot_mxfp4x8_reg_fdot2(
    uint32_t b4,
    const kps::keel::gpu_compat::fp16_vec2_t xp[4]) noexcept {
  using kps::keel::gpu_compat::fp16_vec2_t;
  float s = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const uint32_t bits = nc_mxfp4_byte_to_fp16x2_bits((b4 >> (i * 8)) & 0xFFu);
    fp16_vec2_t w2;
    __builtin_memcpy(&w2, &bits, 4);
    s = __builtin_amdgcn_fdot2(w2, xp[i], s, false);
  }
  return s;
}

__device__ __forceinline__ float nc_silu_fast(float x) noexcept {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nc_sigmoid_fast(float x) noexcept {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nc_softplus_fast(float x) noexcept {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float nc_silu(float x) noexcept {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) noexcept {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_scale, float inv_clamp) noexcept {
  const float c = clamp_scale * tanhf(x * inv_clamp);
  const float r = fmaxf(0.0f, c);
  return r * r;
}

__device__ __forceinline__ float nc_wave_sum(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ void nc_wave_sum4(float& a, float& b, float& c, float& d) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    a += __shfl_xor(a, off, 32);
    b += __shfl_xor(b, off, 32);
    c += __shfl_xor(c, off, 32);
    d += __shfl_xor(d, off, 32);
  }
}

__device__ __forceinline__ float nc_wave_max(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
  return v;
}

// Quantize one 32-element block of F32 values (1 thread per element in a Wave32) to Q8_1 + BF16.
__device__ __forceinline__ void nc_quant_block32(
    float val,
    int32_t lane,
    int8_t* dst_qs,
    float* dst_d,
    uint16_t* dst_bf16) noexcept {
  if (dst_bf16) dst_bf16[lane] = dev_f32_to_bf16_rn(val);
  if (dst_qs && dst_d) {
    const float amax = nc_wave_max(fabsf(val));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(val * id)));
    dst_qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) *dst_d = d;
  }
}

// ---------------------------------------------------------------------------
// 1. Quantize F32 [M, K] -> Q8_1 (X_qs, X_d) + BF16 X_bf16 (K % 32 == 0).
// Grid: (M, 1, 1), Block: 256 (8 waves).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_quant_x_q8_1_bf16(
    const float* __restrict__ X,
    int8_t* __restrict__ X_qs,
    float* __restrict__ X_d,
    uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t nblk = K >> 5;
  const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
  int8_t* qm = X_qs ? (X_qs + static_cast<size_t>(m) * static_cast<size_t>(K)) : nullptr;
  float* dm = X_d ? (X_d + static_cast<size_t>(m) * static_cast<size_t>(nblk)) : nullptr;
  uint16_t* bm = X_bf16 ? (X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K)) : nullptr;
  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t col = (b << 5) + lane;
    nc_quant_block32(xm[col], lane,
                     qm ? (qm + (b << 5)) : nullptr,
                     dm ? (dm + b) : nullptr,
                     bm ? (bm + (b << 5)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 2. Embed token IDs (Q8_0 raw 34B/blk OR BF16) and replicate into [M, S, D].
// fmt: 0 = Q8_0 raw (34B/blk), 1 = BF16, 2 = F16, 3 = F32.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_embed_init_streams(
    const uint8_t* __restrict__ emb_w,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ streams,
    int32_t M,
    int32_t D,
    int32_t num_streams,
    int32_t fmt) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tok = tok_ids[m];
  const int32_t nblk = D >> 5;

  for (int32_t c = tid; c < D; c += 256) {
    float val = 0.0f;
    if (fmt == 0) {
      const int32_t b = c >> 5;
      const int32_t r = c & 31;
      const uint8_t* bp = emb_w + (static_cast<size_t>(tok) * static_cast<size_t>(nblk) + b) * 34u;
      uint16_t dbits;
      __builtin_memcpy(&dbits, bp, 2);
      const float d = dev_f16_to_f32(dbits);
      const int8_t q = static_cast<int8_t>(bp[2 + r]);
      val = d * static_cast<float>(q);
    } else if (fmt == 1) {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(emb_w) + static_cast<size_t>(tok) * D;
      val = dev_bf16_to_f32(row[c]);
    } else if (fmt == 2) {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(emb_w) + static_cast<size_t>(tok) * D;
      val = dev_f16_to_f32(row[c]);
    } else {
      const float* row = reinterpret_cast<const float*>(emb_w) + static_cast<size_t>(tok) * D;
      val = row[c];
    }
    for (int32_t s = 0; s < num_streams; ++s) {
      streams[(static_cast<size_t>(m) * num_streams + s) * D + c] = val;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Wide-Residual Read + RMSNorm -> F32 + Q8_1 + BF16.
// Supports optional dual-read (e.g., attention input + shortcut MoE input in 1 pass!).
// read_w[0..S-1] are pre-transformed sigmoid(read_logit) weights (F32).
// Grid: (M, 1, 1), Block: 256 (8 waves).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_wide_read_rms(
    const float* __restrict__ streams,
    const float* __restrict__ read_w1,
    const float* __restrict__ rms_w1,
    float* __restrict__ out1_f32,
    int8_t* __restrict__ out1_qs,
    float* __restrict__ out1_qd,
    uint16_t* __restrict__ out1_bf16,
    const float* __restrict__ read_w2,   // optional (nullable)
    const float* __restrict__ rms_w2,    // optional
    float* __restrict__ out2_f32,        // optional
    int8_t* __restrict__ out2_qs,        // optional
    float* __restrict__ out2_qd,         // optional
    uint16_t* __restrict__ out2_bf16,    // optional
    int32_t M,
    int32_t D,
    int32_t num_streams,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = D >> 5;
  const bool has2 = (read_w2 != nullptr && rms_w2 != nullptr);

  float r1[kNcMaxStreams];
  float r2[kNcMaxStreams];
  for (int32_t s = 0; s < num_streams; ++s) {
    r1[s] = read_w1[s];
    r2[s] = has2 ? read_w2[s] : 0.0f;
  }

  const float* base = streams + static_cast<size_t>(m) * num_streams * D;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    float v1 = 0.0f, v2 = 0.0f;
    for (int32_t s = 0; s < num_streams; ++s) {
      const float xs = base[static_cast<size_t>(s) * D + c];
      v1 = fmaf(r1[s], xs, v1);
      if (has2) v2 = fmaf(r2[s], xs, v2);
    }
    ss1 = fmaf(v1, v1, ss1);
    if (has2) ss2 = fmaf(v2, v2, ss2);
  }
  ss1 = nc_wave_sum(ss1);
  if (has2) ss2 = nc_wave_sum(ss2);

  __shared__ float s_ss1[8];
  __shared__ float s_ss2[8];
  if (lane == 0) {
    s_ss1[wave] = ss1;
    s_ss2[wave] = ss2;
  }
  __syncthreads();
  float inv1 = 0.0f, inv2 = 0.0f;
  if (tid < 8) {
    // trivial 8-elem sum in wave 0
  }
  float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    tot1 += s_ss1[w];
    if (has2) tot2 += s_ss2[w];
  }
  inv1 = rsqrtf(tot1 / static_cast<float>(D) + eps);
  if (has2) inv2 = rsqrtf(tot2 / static_cast<float>(D) + eps);

  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t c = (b << 5) + lane;
    float v1 = 0.0f, v2 = 0.0f;
    for (int32_t s = 0; s < num_streams; ++s) {
      const float xs = base[static_cast<size_t>(s) * D + c];
      v1 = fmaf(r1[s], xs, v1);
      if (has2) v2 = fmaf(r2[s], xs, v2);
    }
    const float y1 = v1 * inv1 * rms_w1[c];
    if (out1_f32) out1_f32[static_cast<size_t>(m) * D + c] = y1;
    nc_quant_block32(
        y1, lane,
        out1_qs ? (out1_qs + static_cast<size_t>(m) * D + (b << 5)) : nullptr,
        out1_qd ? (out1_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
        out1_bf16 ? (out1_bf16 + static_cast<size_t>(m) * D + (b << 5)) : nullptr);
    if (has2) {
      const float y2 = v2 * inv2 * rms_w2[c];
      if (out2_f32) out2_f32[static_cast<size_t>(m) * D + c] = y2;
      nc_quant_block32(
          y2, lane,
          out2_qs ? (out2_qs + static_cast<size_t>(m) * D + (b << 5)) : nullptr,
          out2_qd ? (out2_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
          out2_bf16 ? (out2_bf16 + static_cast<size_t>(m) * D + (b << 5)) : nullptr);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Wide-Residual Write: streams[m, s, c] = ret[s] * streams[m, s, c] + w[s] * (u1 + u2).
// ret_diag[s] = hc_*_mix[s * S + s]; write_w[s] = hc_*_write[s].
// Grid: (ceil(D / 256), M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_wide_write(
    float* __restrict__ streams,
    const float* __restrict__ upd1,
    const float* __restrict__ upd2,     // optional (e.g., routed + shared)
    const float* __restrict__ write_w,  // [S]
    const float* __restrict__ mix_mat,  // [S, S] diagonal retention
    int32_t M,
    int32_t D,
    int32_t num_streams) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (c >= D || m >= M) return;
  float u = upd1[static_cast<size_t>(m) * D + c];
  if (upd2) u += upd2[static_cast<size_t>(m) * D + c];
  float* base = streams + static_cast<size_t>(m) * num_streams * D;
  for (int32_t s = 0; s < num_streams; ++s) {
    const float ret = mix_mat[s * num_streams + s];
    const float ww = write_w[s];
    const size_t idx = static_cast<size_t>(s) * D + c;
    base[idx] = fmaf(ww, u, base[idx] * ret);
  }
}

// ---------------------------------------------------------------------------
// 4B. Fused Wide-Residual Write + Next Wide-Residual Read + RMSNorm -> F32 + Q8_1 + BF16!
// Deletes 80 kernel launches + 80 global MEC barriers per token!
// Grid: (M, 1, 1), Block: 256 (8 Wave32s).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_wide_write_read_rms(
    float* __restrict__ streams,
    const float* __restrict__ upd1,
    const float* __restrict__ upd2,     // optional
    const float* __restrict__ write_w,  // [S]
    const float* __restrict__ mix_mat,  // [S, S]
    const float* __restrict__ read_w1,
    const float* __restrict__ rms_w1,
    float* __restrict__ out1_f32,
    int8_t* __restrict__ out1_qs,
    float* __restrict__ out1_qd,
    uint16_t* __restrict__ out1_bf16,
    const float* __restrict__ read_w2,   // optional
    const float* __restrict__ rms_w2,    // optional
    float* __restrict__ out2_f32,        // optional
    int8_t* __restrict__ out2_qs,        // optional
    float* __restrict__ out2_qd,         // optional
    uint16_t* __restrict__ out2_bf16,    // optional
    int32_t M,
    int32_t D,
    int32_t num_streams,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = D >> 5;
  const bool has2 = (read_w2 != nullptr && rms_w2 != nullptr);

  float ret[kNcMaxStreams], ww[kNcMaxStreams], r1[kNcMaxStreams], r2[kNcMaxStreams];
  for (int32_t s = 0; s < num_streams; ++s) {
    ret[s] = mix_mat[s * num_streams + s];
    ww[s] = write_w[s];
    r1[s] = read_w1[s];
    r2[s] = has2 ? read_w2[s] : 0.0f;
  }

  float* base = streams + static_cast<size_t>(m) * num_streams * D;
  const float* u1p = upd1 + static_cast<size_t>(m) * D;
  const float* u2p = upd2 ? (upd2 + static_cast<size_t>(m) * D) : nullptr;

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    float u = u1p[c];
    if (u2p) u += u2p[c];
    float v1 = 0.0f, v2 = 0.0f;
    for (int32_t s = 0; s < num_streams; ++s) {
      const size_t idx = static_cast<size_t>(s) * D + c;
      const float xs = fmaf(ww[s], u, base[idx] * ret[s]);
      base[idx] = xs;
      v1 = fmaf(r1[s], xs, v1);
      if (has2) v2 = fmaf(r2[s], xs, v2);
    }
    ss1 = fmaf(v1, v1, ss1);
    if (has2) ss2 = fmaf(v2, v2, ss2);
  }
  ss1 = nc_wave_sum(ss1);
  if (has2) ss2 = nc_wave_sum(ss2);

  __shared__ float s_ss1[8];
  __shared__ float s_ss2[8];
  if (lane == 0) {
    s_ss1[wave] = ss1;
    s_ss2[wave] = ss2;
  }
  __syncthreads();
  float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    tot1 += s_ss1[w];
    if (has2) tot2 += s_ss2[w];
  }
  const float inv1 = rsqrtf(tot1 / static_cast<float>(D) + eps);
  const float inv2 = has2 ? rsqrtf(tot2 / static_cast<float>(D) + eps) : 0.0f;

  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t c = (b << 5) + lane;
    float v1 = 0.0f, v2 = 0.0f;
    for (int32_t s = 0; s < num_streams; ++s) {
      const float xs = base[static_cast<size_t>(s) * D + c];
      v1 = fmaf(r1[s], xs, v1);
      if (has2) v2 = fmaf(r2[s], xs, v2);
    }
    const float y1 = v1 * inv1 * rms_w1[c];
    if (out1_f32) out1_f32[static_cast<size_t>(m) * D + c] = y1;
    nc_quant_block32(
        y1, lane,
        out1_qs ? (out1_qs + static_cast<size_t>(m) * D + (b << 5)) : nullptr,
        out1_qd ? (out1_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
        out1_bf16 ? (out1_bf16 + static_cast<size_t>(m) * D + (b << 5)) : nullptr);
    if (has2) {
      const float y2 = v2 * inv2 * rms_w2[c];
      if (out2_f32) out2_f32[static_cast<size_t>(m) * D + c] = y2;
      nc_quant_block32(
          y2, lane,
          out2_qs ? (out2_qs + static_cast<size_t>(m) * D + (b << 5)) : nullptr,
          out2_qd ? (out2_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
          out2_bf16 ? (out2_bf16 + static_cast<size_t>(m) * D + (b << 5)) : nullptr);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Standalone RMSNorm (optional residual add) -> F32 + Q8_1 + BF16.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_rms_norm_q8_bf16(
    const float* __restrict__ X,
    const float* __restrict__ residual_add,  // optional: X = X + residual_add (written back to residual_out if non-null)
    float* __restrict__ residual_out,        // optional
    const float* __restrict__ rms_w,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t K,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;
  const float* xm = X + static_cast<size_t>(m) * K;
  const float* rm = residual_add ? (residual_add + static_cast<size_t>(m) * K) : nullptr;
  float* ro = residual_out ? (residual_out + static_cast<size_t>(m) * K) : nullptr;

  float ss = 0.0f;
  for (int32_t c = tid; c < K; c += 256) {
    const float v = rm ? (xm[c] + rm[c]) : xm[c];
    if (ro) ro[c] = v;
    ss = fmaf(v, v, ss);
  }
  ss = nc_wave_sum(ss);
  __shared__ float s_ss[8];
  if (lane == 0) s_ss[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) tot += s_ss[w];
  const float inv = rsqrtf(tot / static_cast<float>(K) + eps);

  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t c = (b << 5) + lane;
    const float v = ro ? ro[c] : (rm ? (xm[c] + rm[c]) : xm[c]);
    const float y = v * inv * rms_w[c];
    if (out_f32) out_f32[static_cast<size_t>(m) * K + c] = y;
    nc_quant_block32(
        y, lane,
        out_qs ? (out_qs + static_cast<size_t>(m) * K + (b << 5)) : nullptr,
        out_qd ? (out_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
        out_bf16 ? (out_bf16 + static_cast<size_t>(m) * K + (b << 5)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 6. Clamped ReLU^2 + Quantize to Q8_1 & BF16 (for dense FFN and shared expert).
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_clamped_relu2_q8_bf16(
    const float* __restrict__ X,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t K,
    float clamp_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t nblk = K >> 5;
  const float inv_c = 1.0f / clamp_scale;
  const float* xm = X + static_cast<size_t>(m) * K;
  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t c = (b << 5) + lane;
    const float y = nc_clamped_relu2(xm[c], clamp_scale, inv_c);
    if (out_f32) out_f32[static_cast<size_t>(m) * K + c] = y;
    nc_quant_block32(
        y, lane,
        out_qs ? (out_qs + static_cast<size_t>(m) * K + (b << 5)) : nullptr,
        out_qd ? (out_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
        out_bf16 ? (out_bf16 + static_cast<size_t>(m) * K + (b << 5)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 7. Generic F32/F16/BF16 weight GEMV (2 rows/wave + single-pass M<=4 weight reuse!).
// w_fmt: 0 = F32, 1 = F16, 2 = BF16.
// Grid: (ceil(N / 8), ceil(M / 4), 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_dense_gemv_any(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t w_fmt,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 4;
  if (n0 >= N || m0 >= M) return;
  const bool has1 = (n0 + 1 < N);
  const int32_t cnt = min(4, M - m0);

  if (w_fmt == 0 && (K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const float4* w0 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + static_cast<size_t>(n0) * K);
    const float4* w1 = has1 ? (w0 + k4) : w0;
    if (cnt == 1) {
      const float4* x0 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m0) * K);
      float a0 = 0.0f, a1 = 0.0f;
      for (int32_t c = lane; c < k4; c += 32) {
        const float4 xv = x0[c];
        const float4 v0 = w0[c];
        a0 = fmaf(v0.x, xv.x, fmaf(v0.y, xv.y, fmaf(v0.z, xv.z, fmaf(v0.w, xv.w, a0))));
        if (has1) {
          const float4 v1 = w1[c];
          a1 = fmaf(v1.x, xv.x, fmaf(v1.y, xv.y, fmaf(v1.z, xv.z, fmaf(v1.w, xv.w, a1))));
        }
      }
      a0 = nc_wave_sum(a0);
      if (has1) a1 = nc_wave_sum(a1);
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m0) * N + n0;
        Y[i0] = add_residual ? (Y[i0] + a0) : a0;
        if (has1) Y[i0 + 1] = add_residual ? (Y[i0 + 1] + a1) : a1;
      }
      return;
    }
    const float4* x0 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + 0) * K);
    const float4* x1 = (cnt > 1) ? reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + 1) * K) : x0;
    const float4* x2 = (cnt > 2) ? reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + 2) * K) : x0;
    const float4* x3 = (cnt > 3) ? reinterpret_cast<const float4*>(X + static_cast<size_t>(m0 + 3) * K) : x0;
    float a0[4] = {0.f, 0.f, 0.f, 0.f};
    float a1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int32_t c = lane; c < k4; c += 32) {
      const float4 v0 = w0[c];
      const float4 v1 = has1 ? w1[c] : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 xv0 = x0[c];
      a0[0] = fmaf(v0.x, xv0.x, fmaf(v0.y, xv0.y, fmaf(v0.z, xv0.z, fmaf(v0.w, xv0.w, a0[0]))));
      if (has1) a1[0] = fmaf(v1.x, xv0.x, fmaf(v1.y, xv0.y, fmaf(v1.z, xv0.z, fmaf(v1.w, xv0.w, a1[0]))));
      if (cnt > 1) {
        const float4 xv1 = x1[c];
        a0[1] = fmaf(v0.x, xv1.x, fmaf(v0.y, xv1.y, fmaf(v0.z, xv1.z, fmaf(v0.w, xv1.w, a0[1]))));
        if (has1) a1[1] = fmaf(v1.x, xv1.x, fmaf(v1.y, xv1.y, fmaf(v1.z, xv1.z, fmaf(v1.w, xv1.w, a1[1]))));
      }
      if (cnt > 2) {
        const float4 xv2 = x2[c];
        a0[2] = fmaf(v0.x, xv2.x, fmaf(v0.y, xv2.y, fmaf(v0.z, xv2.z, fmaf(v0.w, xv2.w, a0[2]))));
        if (has1) a1[2] = fmaf(v1.x, xv2.x, fmaf(v1.y, xv2.y, fmaf(v1.z, xv2.z, fmaf(v1.w, xv2.w, a1[2]))));
      }
      if (cnt > 3) {
        const float4 xv3 = x3[c];
        a0[3] = fmaf(v0.x, xv3.x, fmaf(v0.y, xv3.y, fmaf(v0.z, xv3.z, fmaf(v0.w, xv3.w, a0[3]))));
        if (has1) a1[3] = fmaf(v1.x, xv3.x, fmaf(v1.y, xv3.y, fmaf(v1.z, xv3.z, fmaf(v1.w, xv3.w, a1[3]))));
      }
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (j < cnt) {
        const float s0 = nc_wave_sum(a0[j]);
        const float s1 = has1 ? nc_wave_sum(a1[j]) : 0.f;
        if (lane == 0) {
          const size_t idx = static_cast<size_t>(m0 + j) * N + n0;
          Y[idx] = add_residual ? (Y[idx] + s0) : s0;
          if (has1) Y[idx + 1] = add_residual ? (Y[idx + 1] + s1) : s1;
        }
      }
    }
    return;
  }

  // Fallback for F16 / BF16 / unaligned K
  for (int32_t j = 0; j < cnt; ++j) {
    const float* xm = X + static_cast<size_t>(m0 + j) * K;
    for (int32_t r = 0; r < (has1 ? 2 : 1); ++r) {
      const int32_t n = n0 + r;
      float acc = 0.0f;
      if (w_fmt == 0) {
        const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(n) * K;
        for (int32_t c = lane; c < K; c += 32) acc = fmaf(wr[c], xm[c], acc);
      } else if (w_fmt == 1) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
        for (int32_t c = lane; c < K; c += 32) acc = fmaf(dev_f16_to_f32(wr[c]), xm[c], acc);
      } else {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
        for (int32_t c = lane; c < K; c += 32) acc = fmaf(dev_bf16_to_f32(wr[c]), xm[c], acc);
      }
      acc = nc_wave_sum(acc);
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(m0 + j) * N + n;
        Y[idx] = add_residual ? (Y[idx] + acc) : acc;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Fused 24-WG Zero-Spill 3-Householder Gated Delta Product (GDP) Kernel!
//
// Each WG = 256 threads (8 Wave32s) owns 1 head of S_h[v=64, k=128]:
//   - wave w (0..7) owns 8 rows of v (v = w*8 + 0..7)
//   - lane l (0..31) owns 4 cols of k (k = l*4 + 0..3)
//   -> 32 FP32 VGPRs per thread hold the ENTIRE [64, 128] state of head h!
//
// Across m = 0 .. M-1 tokens:
//   1. Causal conv1d (kernel=4) + SiLU on q, k[0..H-1], v[0..H-1] in LDS; updates conv_state.
//   2. L2-norm q (* rsqrt(128)) and k[u] (eps=1e-6).
//   3. decay_factor = exp(ssm_a[h] * softplus(decay[m,h] + dt_bias[h])) (optional clamp).
//   4. S *= decay_factor; for u=0..H-1: beta_u = sigmoid(beta[m,u,h]);
//      sk = S @ k_u; delta = beta_u * (v_u - sk); S += outer(delta, k_u).
//   5. o = S @ q; per-head-64 Mamba2 RMSNormGated(o * silu(gate)) * o_norm_w.
//   6. Stores S ONCE at end (or per-token snapshot into snap_ssm if non-null!).
//
// Conv layout matches GGUF concatenation:
//   conv_state: [3, total_conv_dim] (3 history taps: [t-3, t-2, t-1])
//   conv_w:     [total_conv_dim, 4] (F32, 4 taps [0..3])
//   total_conv_dim = Q_dim (3072) + K_dim (9216, update-major) + V_dim (4608, update-major)
//
// Grid: (n_heads=24, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_conv_delta3_norm_gate(
    const float* __restrict__ Q_in,       // [M, n_heads * 128]
    const float* __restrict__ K_in,       // [M, H * n_heads * 128] (update-major!)
    const float* __restrict__ V_in,       // [M, H * n_heads * 64]  (update-major!)
    const float* __restrict__ decay_in,   // [M, n_heads]
    const float* __restrict__ beta_in,    // [M, H * n_heads]       (update-major!)
    const float* __restrict__ gate_in,    // [M, n_heads * 64]
    const float* __restrict__ conv_w,     // [total_conv_dim, 4] F32
    const float* __restrict__ ssm_a,      // [n_heads] pre-transformed -exp(A_log)
    const float* __restrict__ dt_bias,    // [n_heads] (nullable)
    const float* __restrict__ o_norm_w,   // [n_heads * 64]
    float* __restrict__ conv_state,       // [3, total_conv_dim]
    float* __restrict__ ssm_state,        // [n_heads, 64, 128] F32
    float* __restrict__ out,              // [M, n_heads * 64]
    int8_t* __restrict__ out_qs,          // optional fused Q8_1 qs [M, n_heads * 64]
    float* __restrict__ out_qd,           // optional fused Q8_1 d  [M, n_heads * 2]
    uint16_t* __restrict__ out_bf16,      // optional fused BF16    [M, n_heads * 64]
    float* __restrict__ ssm_trace,        // optional [M, n_heads, 64, 128] for zero-replay MTP rollback
    float* __restrict__ conv_trace,       // optional [M, 3, total_conv_dim] for zero-replay MTP rollback
    int32_t M,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  if (h >= n_heads) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;  // 0..31

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  // Load head's [64, 128] state ONCE into 32 VGPRs/thread!
  float S[8][4];
  float* sh_base = ssm_state + static_cast<size_t>(h) * (kDv * kDk);
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    const float4 v4 = *reinterpret_cast<const float4*>(sh_base + v_idx * kDk + lane * 4);
    S[r][0] = v4.x;
    S[r][1] = v4.y;
    S[r][2] = v4.z;
    S[r][3] = v4.w;
  }

  // Keep conv_state 3-tap history IN LDS across all M tokens (zero private scratch, zero spills!).
  // Channel packing per head h: [0..127] = Q, [128..128+H*128-1] = K[0..H-1], [128+H*128..128+H*192-1] = V[0..H-1].
  // Max H=4 -> 128 + 512 + 256 = 896 channels x 3 taps x 4B = 10.5 KiB LDS!
  __shared__ float s_ch[3][896];
  __shared__ float s_q[kDk];
  __shared__ float s_k[kNcGdpMaxHouseholder][kDk];
  __shared__ float s_v[kNcGdpMaxHouseholder][kDv];
  __shared__ float s_og[kDv];
  __shared__ float s_norm_ss[8];

  const int32_t q_ch = h * kDk + tid;
  const int32_t v_base_lds = kDk + num_householder * kDk;
  if (tid < kDk) {
    s_ch[0][tid] = conv_state[0 * total_conv + q_ch];
    s_ch[1][tid] = conv_state[1 * total_conv + q_ch];
    s_ch[2][tid] = conv_state[2 * total_conv + q_ch];
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t c_ch = q_dim + (u * n_heads + h) * kDk + tid;
      const int32_t lc = kDk + u * kDk + tid;
      s_ch[0][lc] = conv_state[0 * total_conv + c_ch];
      s_ch[1][lc] = conv_state[1 * total_conv + c_ch];
      s_ch[2][lc] = conv_state[2 * total_conv + c_ch];
    }
  } else if (tid < 128 + kDv) {
    const int32_t vi = tid - 128;
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
      const int32_t lc = v_base_lds + u * kDv + vi;
      s_ch[0][lc] = conv_state[0 * total_conv + c_ch];
      s_ch[1][lc] = conv_state[1 * total_conv + c_ch];
      s_ch[2][lc] = conv_state[2 * total_conv + c_ch];
    }
  }

  const float a_h = ssm_a[h];
  const float bias_h = dt_bias ? dt_bias[h] : 0.0f;
  const float q_scale = rsqrtf(static_cast<float>(kDk));
  const float o_nw = (tid < kDv) ? o_norm_w[h * kDv + tid] : 0.0f;

  for (int32_t m = 0; m < M; ++m) {
    // Step 1: LDS-resident causal conv1d + SiLU on Q (128), K (H*128), V (H*64)
    if (tid < kDk) {
      const float xq = Q_in[static_cast<size_t>(m) * q_dim + q_ch];
      const float4 qw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(q_ch) * 4u);
      const float h0 = s_ch[0][tid], h1 = s_ch[1][tid], h2 = s_ch[2][tid];
      const float yq = fmaf(h0, qw4.x, fmaf(h1, qw4.y, fmaf(h2, qw4.z, xq * qw4.w)));
      s_ch[0][tid] = h1; s_ch[1][tid] = h2; s_ch[2][tid] = xq;
      s_q[tid] = nc_silu(yq);
      for (int32_t u = 0; u < num_householder; ++u) {
        const int32_t k_off = (u * n_heads + h) * kDk + tid;
        const int32_t c_ch = q_dim + k_off;
        const int32_t lc = kDk + u * kDk + tid;
        const float xk = K_in[static_cast<size_t>(m) * k_dim + k_off];
        const float4 kw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c_ch) * 4u);
        const float kh0 = s_ch[0][lc], kh1 = s_ch[1][lc], kh2 = s_ch[2][lc];
        const float yk = fmaf(kh0, kw4.x, fmaf(kh1, kw4.y, fmaf(kh2, kw4.z, xk * kw4.w)));
        s_ch[0][lc] = kh1; s_ch[1][lc] = kh2; s_ch[2][lc] = xk;
        s_k[u][tid] = nc_silu(yk);
      }
    } else if (tid < 128 + kDv) {
      const int32_t vi = tid - 128;
      for (int32_t u = 0; u < num_householder; ++u) {
        const int32_t v_off = (u * n_heads + h) * kDv + vi;
        const int32_t c_ch = q_dim + k_dim + v_off;
        const int32_t lc = v_base_lds + u * kDv + vi;
        const float xv = V_in[static_cast<size_t>(m) * v_dim + v_off];
        const float4 vw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c_ch) * 4u);
        const float vh0 = s_ch[0][lc], vh1 = s_ch[1][lc], vh2 = s_ch[2][lc];
        const float yv = fmaf(vh0, vw4.x, fmaf(vh1, vw4.y, fmaf(vh2, vw4.z, xv * vw4.w)));
        s_ch[0][lc] = vh1; s_ch[1][lc] = vh2; s_ch[2][lc] = xv;
        s_v[u][vi] = nc_silu(yv);
      }
    }
    __syncthreads();

    // Step 2: L2-normalize Q (* 1/sqrt(128)) and K[0..H-1] in LDS using waves 0..H
    if (wave == 0) {
      float sq = 0.0f;
      float qv[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        qv[j] = s_q[lane * 4 + j];
        sq = fmaf(qv[j], qv[j], sq);
      }
      const float inv = rsqrtf(nc_wave_sum(sq) + 1e-6f) * q_scale;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) s_q[lane * 4 + j] = qv[j] * inv;
    } else if (wave <= num_householder) {
      const int32_t u = wave - 1;
      float sk = 0.0f;
      float kv[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        kv[j] = s_k[u][lane * 4 + j];
        sk = fmaf(kv[j], kv[j], sk);
      }
      const float inv = rsqrtf(nc_wave_sum(sk) + 1e-6f);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) s_k[u][lane * 4 + j] = kv[j] * inv;
    }
    __syncthreads();

    // Step 3: Decay S once per token
    float log_g = a_h * nc_softplus(decay_in[static_cast<size_t>(m) * n_heads + h] + bias_h);
    if (has_decay_min && log_g < decay_min) log_g = decay_min;
    const float g_decay = expf(log_g);
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) S[r][j] *= g_decay;
    }

    // Step 4: H sequential Householder delta-rule updates 100% IN VGPRs (4-way interleaved shuffles!)
    for (int32_t u = 0; u < num_householder; ++u) {
      const float beta_u = nc_sigmoid(beta_in[static_cast<size_t>(m) * (num_householder * n_heads) + u * n_heads + h]);
      const float k0 = s_k[u][lane * 4 + 0];
      const float k1 = s_k[u][lane * 4 + 1];
      const float k2 = s_k[u][lane * 4 + 2];
      const float k3 = s_k[u][lane * 4 + 3];
#pragma unroll
      for (int32_t g = 0; g < 2; ++g) {
        const int32_t r0 = g * 4;
        float sk0 = fmaf(S[r0 + 0][0], k0, fmaf(S[r0 + 0][1], k1, fmaf(S[r0 + 0][2], k2, S[r0 + 0][3] * k3)));
        float sk1 = fmaf(S[r0 + 1][0], k0, fmaf(S[r0 + 1][1], k1, fmaf(S[r0 + 1][2], k2, S[r0 + 1][3] * k3)));
        float sk2 = fmaf(S[r0 + 2][0], k0, fmaf(S[r0 + 2][1], k1, fmaf(S[r0 + 2][2], k2, S[r0 + 2][3] * k3)));
        float sk3 = fmaf(S[r0 + 3][0], k0, fmaf(S[r0 + 3][1], k1, fmaf(S[r0 + 3][2], k2, S[r0 + 3][3] * k3)));
        nc_wave_sum4(sk0, sk1, sk2, sk3);
        const float d0 = beta_u * (s_v[u][wave * 8 + r0 + 0] - sk0);
        const float d1 = beta_u * (s_v[u][wave * 8 + r0 + 1] - sk1);
        const float d2 = beta_u * (s_v[u][wave * 8 + r0 + 2] - sk2);
        const float d3 = beta_u * (s_v[u][wave * 8 + r0 + 3] - sk3);
        S[r0 + 0][0] = fmaf(d0, k0, S[r0 + 0][0]); S[r0 + 0][1] = fmaf(d0, k1, S[r0 + 0][1]); S[r0 + 0][2] = fmaf(d0, k2, S[r0 + 0][2]); S[r0 + 0][3] = fmaf(d0, k3, S[r0 + 0][3]);
        S[r0 + 1][0] = fmaf(d1, k0, S[r0 + 1][0]); S[r0 + 1][1] = fmaf(d1, k1, S[r0 + 1][1]); S[r0 + 1][2] = fmaf(d1, k2, S[r0 + 1][2]); S[r0 + 1][3] = fmaf(d1, k3, S[r0 + 1][3]);
        S[r0 + 2][0] = fmaf(d2, k0, S[r0 + 2][0]); S[r0 + 2][1] = fmaf(d2, k1, S[r0 + 2][1]); S[r0 + 2][2] = fmaf(d2, k2, S[r0 + 2][2]); S[r0 + 2][3] = fmaf(d2, k3, S[r0 + 2][3]);
        S[r0 + 3][0] = fmaf(d3, k0, S[r0 + 3][0]); S[r0 + 3][1] = fmaf(d3, k1, S[r0 + 3][1]); S[r0 + 3][2] = fmaf(d3, k2, S[r0 + 3][2]); S[r0 + 3][3] = fmaf(d3, k3, S[r0 + 3][3]);
      }
    }

    // Optional per-token trace dump for zero-replay MTP verify rollback (M <= 4).
    if (ssm_trace) {
      float* st_dst = ssm_trace + (static_cast<size_t>(m) * n_heads + h) * (kDv * kDk);
#pragma unroll
      for (int32_t r = 0; r < 8; ++r) {
        const int32_t v_idx = wave * 8 + r;
        *reinterpret_cast<float4*>(st_dst + v_idx * kDk + lane * 4) =
            make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
      }
    }
    if (conv_trace) {
      float* ct_dst = conv_trace + static_cast<size_t>(m) * (3u * total_conv);
      if (tid < kDk) {
        ct_dst[0 * total_conv + q_ch] = s_ch[0][tid];
        ct_dst[1 * total_conv + q_ch] = s_ch[1][tid];
        ct_dst[2 * total_conv + q_ch] = s_ch[2][tid];
        for (int32_t u = 0; u < num_householder; ++u) {
          const int32_t c_ch = q_dim + (u * n_heads + h) * kDk + tid;
          const int32_t lc = kDk + u * kDk + tid;
          ct_dst[0 * total_conv + c_ch] = s_ch[0][lc];
          ct_dst[1 * total_conv + c_ch] = s_ch[1][lc];
          ct_dst[2 * total_conv + c_ch] = s_ch[2][lc];
        }
      } else if (tid < 128 + kDv) {
        const int32_t vi = tid - 128;
        for (int32_t u = 0; u < num_householder; ++u) {
          const int32_t c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
          const int32_t lc = v_base_lds + u * kDv + vi;
          ct_dst[0 * total_conv + c_ch] = s_ch[0][lc];
          ct_dst[1 * total_conv + c_ch] = s_ch[1][lc];
          ct_dst[2 * total_conv + c_ch] = s_ch[2][lc];
        }
      }
    }

    // Step 5: Query readout o = S @ q (4-way interleaved shuffles!) + Mamba2 gated RMSNorm
    const float q0 = s_q[lane * 4 + 0];
    const float q1 = s_q[lane * 4 + 1];
    const float q2 = s_q[lane * 4 + 2];
    const float q3 = s_q[lane * 4 + 3];
    float wave_ss = 0.0f;
#pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const int32_t r0 = g * 4;
      float ov0 = fmaf(S[r0 + 0][0], q0, fmaf(S[r0 + 0][1], q1, fmaf(S[r0 + 0][2], q2, S[r0 + 0][3] * q3)));
      float ov1 = fmaf(S[r0 + 1][0], q0, fmaf(S[r0 + 1][1], q1, fmaf(S[r0 + 1][2], q2, S[r0 + 1][3] * q3)));
      float ov2 = fmaf(S[r0 + 2][0], q0, fmaf(S[r0 + 2][1], q1, fmaf(S[r0 + 2][2], q2, S[r0 + 2][3] * q3)));
      float ov3 = fmaf(S[r0 + 3][0], q0, fmaf(S[r0 + 3][1], q1, fmaf(S[r0 + 3][2], q2, S[r0 + 3][3] * q3)));
      nc_wave_sum4(ov0, ov1, ov2, ov3);
      if (lane == 0) {
        const float ovs[4] = {ov0, ov1, ov2, ov3};
        const size_t gb = static_cast<size_t>(m) * (n_heads * kDv) + h * kDv + wave * 8 + r0;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float og = ovs[j] * nc_silu_fast(gate_in[gb + j]);
          s_og[wave * 8 + r0 + j] = og;
          wave_ss = fmaf(og, og, wave_ss);
        }
      }
    }
    if (lane == 0) s_norm_ss[wave] = wave_ss;
    __syncthreads();

    if (tid < kDv) {
      float tot = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += s_norm_ss[w];
      const float inv_rms = rsqrtf(tot / static_cast<float>(kDv) + rms_eps);
      const int32_t ch = h * kDv + tid;
      const float val = s_og[tid] * inv_rms * o_nw;
      out[static_cast<size_t>(m) * (n_heads * kDv) + ch] = val;
      if (out_qs) {
        const int32_t blk = h * 2 + wave;
        const int32_t nblk_out = n_heads * 2;
        nc_quant_block32(
            val, lane,
            out_qs + static_cast<size_t>(m) * (n_heads * kDv) + (blk << 5),
            out_qd + static_cast<size_t>(m) * nblk_out + blk,
            out_bf16 ? (out_bf16 + static_cast<size_t>(m) * (n_heads * kDv) + (blk << 5)) : nullptr);
      }
    }
    if (m + 1 < M) __syncthreads();
  }

  // Write updated conv_state and [64, 128] S ONCE back to UMA!
  if (tid < kDk) {
    conv_state[0 * total_conv + q_ch] = s_ch[0][tid];
    conv_state[1 * total_conv + q_ch] = s_ch[1][tid];
    conv_state[2 * total_conv + q_ch] = s_ch[2][tid];
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t c_ch = q_dim + (u * n_heads + h) * kDk + tid;
      const int32_t lc = kDk + u * kDk + tid;
      conv_state[0 * total_conv + c_ch] = s_ch[0][lc];
      conv_state[1 * total_conv + c_ch] = s_ch[1][lc];
      conv_state[2 * total_conv + c_ch] = s_ch[2][lc];
    }
  } else if (tid < 128 + kDv) {
    const int32_t vi = tid - 128;
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
      const int32_t lc = v_base_lds + u * kDv + vi;
      conv_state[0 * total_conv + c_ch] = s_ch[0][lc];
      conv_state[1 * total_conv + c_ch] = s_ch[1][lc];
      conv_state[2 * total_conv + c_ch] = s_ch[2][lc];
    }
  }
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    const float4 v4 = make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
    *reinterpret_cast<float4*>(sh_base + v_idx * kDk + lane * 4) = v4;
  }
}

// ---------------------------------------------------------------------------
// 9. LayerNorm (F32 -> F32 + optional Q8_1/BF16, or FP16 cache write for indexer K).
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_layernorm_f32(
    const float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16_cache,  // optional: write into cache[pos_start + m, K]
    int32_t pos_start,
    int32_t M,
    int32_t K,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xm = X + static_cast<size_t>(m) * K;

  float s1 = 0.0f, s2 = 0.0f;
  for (int32_t c = tid; c < K; c += 256) {
    const float v = xm[c];
    s1 += v;
    s2 = fmaf(v, v, s2);
  }
  s1 = nc_wave_sum(s1);
  s2 = nc_wave_sum(s2);
  __shared__ float sh1[8], sh2[8];
  if (lane == 0) {
    sh1[wave] = s1;
    sh2[wave] = s2;
  }
  __syncthreads();
  float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    t1 += sh1[i];
    t2 += sh2[i];
  }
  const float invK = 1.0f / static_cast<float>(K);
  const float mean = t1 * invK;
  const float var = fmaxf(0.0f, t2 * invK - mean * mean);
  const float inv = rsqrtf(var + eps);

  for (int32_t c = tid; c < K; c += 256) {
    float y = (xm[c] - mean) * inv * w[c];
    if (b) y += b[c];
    if (out_f32) out_f32[static_cast<size_t>(m) * K + c] = y;
    if (out_f16_cache) {
      out_f16_cache[static_cast<size_t>(pos_start + m) * K + c] = dev_f32_to_f16(y);
    }
  }
}

// ---------------------------------------------------------------------------
// 10. DSA 4-Head Lightning Indexer Scoring (for seq_len > topk).
// Computes score[m, t] = sum_{h=0..3} (weights[m, h] * scale) * max(0, q[m, h] . k_cache[t]).
// Grid: (ceil(max_kv / 64), M, 1), Block: 256 (4 waves = 4 keys per iter, 64 keys/WG).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores(
    const float* __restrict__ Q_idx,       // [M, 4, 128]
    const float* __restrict__ W_idx,       // [M, 4]
    const uint16_t* __restrict__ K_cache,  // [max_ctx, 128] FP16
    float* __restrict__ scores_out,        // [M, kv_stride]
    int32_t M,
    int32_t pos_start,
    int32_t kv_stride,
    float w_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t max_t = pos_start + m + 1;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;  // 0..31 -> 4 elems of 128

  __shared__ float sq[4][128];
  __shared__ float sw[4];
  if (tid < 4) sw[tid] = W_idx[m * 4 + tid] * w_scale;
  for (int32_t i = tid; i < 512; i += 256) {
    sq[i >> 7][i & 127] = Q_idx[static_cast<size_t>(m) * 512 + i];
  }
  __syncthreads();

  const int32_t t_base = static_cast<int32_t>(blockIdx.x) * 64;
  for (int32_t off = wave; off < 64; off += 8) {
    const int32_t t = t_base + off;
    if (t >= kv_stride) break;
    if (t >= max_t) {
      if (lane == 0) scores_out[static_cast<size_t>(m) * kv_stride + t] = -1e30f;
      continue;
    }
    const uint16_t* kt = K_cache + static_cast<size_t>(t) * 128 + lane * 4;
    const float k0 = dev_f16_to_f32(kt[0]);
    const float k1 = dev_f16_to_f32(kt[1]);
    const float k2 = dev_f16_to_f32(kt[2]);
    const float k3 = dev_f16_to_f32(kt[3]);
    float total = 0.0f;
#pragma unroll
    for (int32_t h = 0; h < 4; ++h) {
      float d = fmaf(sq[h][lane * 4 + 0], k0,
                fmaf(sq[h][lane * 4 + 1], k1,
                fmaf(sq[h][lane * 4 + 2], k2, sq[h][lane * 4 + 3] * k3)));
      d = nc_wave_sum(d);
      total = fmaf(sw[h], fmaxf(0.0f, d), total);
    }
    if (lane == 0) scores_out[static_cast<size_t>(m) * kv_stride + t] = total;
  }
}

// ---------------------------------------------------------------------------
// 11. Write MQA-256 K, V into single-KV-head FP16 cache + 16-Head Sparse/Full MQA-256 Attn!
//
// K_cache / V_cache: [max_ctx, 256] FP16 (1 KV head -> only 1 KiB/tok/layer!).
// When topk_idx == nullptr (or pos < topk), attends to all causal positions 0..pos.
// When topk_idx != nullptr && pos >= topk, attends to topk_idx[m, 0..topk-1].
//
// Grid: (n_heads=16, M, 1), Block: 256 (1 thread = 1 head_dim element -> 2 VGPRs for Q & O!).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_kv_write(
    const float* __restrict__ K_in,   // [M, 256]
    const float* __restrict__ V_in,   // [M, 256]
    uint16_t* __restrict__ K_cache,   // [max_ctx, 256] FP16
    uint16_t* __restrict__ V_cache,   // [max_ctx, 256] FP16
    int32_t pos_start,
    int32_t M) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (m >= M || d >= 256) return;
  const size_t dst = static_cast<size_t>(pos_start + m) * 256u + d;
  K_cache[dst] = dev_f32_to_f16(K_in[static_cast<size_t>(m) * 256u + d]);
  V_cache[dst] = dev_f32_to_f16(V_in[static_cast<size_t>(m) * 256u + d]);
}

extern "C" __global__ void __launch_bounds__(256) k_nc_sparse_mqa256_attn(
    const float* __restrict__ Q_in,       // [M, n_heads * 256]
    const uint16_t* __restrict__ K_cache, // [max_ctx, 256] FP16
    const uint16_t* __restrict__ V_cache, // [max_ctx, 256] FP16
    const int32_t* __restrict__ topk_idx, // optional [M, topk]
    float* __restrict__ out,              // [M, n_heads * 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= M) return;
  const int32_t d = static_cast<int32_t>(threadIdx.x);  // 0..255
  const int32_t wave = d >> 5;
  const int32_t lane = d & 31;

  const int32_t seq_len = pos_start + m + 1;
  const bool use_sparse = (topk_idx != nullptr && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;

  // 1/sqrt(256) = 0.0625f
  const float q_val = Q_in[(static_cast<size_t>(m) * n_heads + h) * 256u + d] * 0.0625f;

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc_o = 0.0f;

  __shared__ float s_dot[8];
  __shared__ float s_score;

  for (int32_t i = 0; i < n_attend; ++i) {
    const int32_t t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= seq_len) continue;
    const float kv = dev_f16_to_f32(K_cache[static_cast<size_t>(t) * 256u + d]);
    const float wdot = nc_wave_sum(q_val * kv);
    if (lane == 0) s_dot[wave] = wdot;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += s_dot[w];
      s_score = tot;
    }
    __syncthreads();

    const float score = s_score;
    const float new_max = fmaxf(run_max, score);
    const float alpha = expf(run_max - new_max);
    const float p = expf(score - new_max);
    const float vv = dev_f16_to_f32(V_cache[static_cast<size_t>(t) * 256u + d]);
    acc_o = fmaf(p, vv, acc_o * alpha);
    run_sum = fmaf(run_sum, alpha, p);
    run_max = new_max;
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  out[(static_cast<size_t>(m) * n_heads + h) * 256u + d] = acc_o * inv_sum;
}

// ---------------------------------------------------------------------------
// 12. 512-Expert Score-Bias Top-10 Normalized-Sigmoid Router.
// logits: [M, E] F32; bias: [E] F32 (nullable).
// bias_in_score_space=1: key = sigmoid(logit) + bias; else key = logit + bias.
// Outputs topk_ids [M, top_k] int32 and topk_weights [M, top_k] F32 (* routed_scale).
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_router_sigmoid_bias_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    int32_t E,
    int32_t top_k,
    float routed_scale,
    int32_t bias_in_score_space) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_key[512];
  __shared__ float s_score[512];
  __shared__ float s_wmax[8];
  __shared__ int32_t s_widx[8];
  __shared__ int32_t s_ids[16];
  __shared__ float s_ws[16];

  const float* lm = logits + static_cast<size_t>(m) * E;
  for (int32_t e = tid; e < E; e += 256) {
    const float lg = lm[e];
    const float sc = nc_sigmoid(lg);
    const float b = bias ? bias[e] : 0.0f;
    s_score[e] = sc;
    s_key[e] = bias_in_score_space ? (sc + b) : (lg + b);
  }
  __syncthreads();

  for (int32_t k = 0; k < top_k; ++k) {
    float best_v = -1e30f;
    int32_t best_e = -1;
    for (int32_t e = tid; e < E; e += 256) {
      const float v = s_key[e];
      if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
        best_v = v;
        best_e = e;
      }
    }
    // Wave reduce
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off, 32);
      const int32_t oe = __shfl_xor(best_e, off, 32);
      if (ov > best_v || (ov == best_v && oe >= 0 && (best_e < 0 || oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      s_wmax[wave] = best_v;
      s_widx[wave] = best_e;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = -1e30f;
      int32_t be = 0;
      for (int32_t w = 0; w < 8; ++w) {
        if (s_wmax[w] > bv || (s_wmax[w] == bv && s_widx[w] < be)) {
          bv = s_wmax[w];
          be = s_widx[w];
        }
      }
      s_ids[k] = be;
      s_ws[k] = s_score[be];
      s_key[be] = -1e30f;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) sum += s_ws[k];
    const float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
    topk_ids[static_cast<size_t>(m) * top_k + tid] = s_ids[tid];
    topk_weights[static_cast<size_t>(m) * top_k + tid] = s_ws[tid] * inv;
  }
}

// ---------------------------------------------------------------------------
// 13. Zero-Spill High-Occupancy SOA MXFP4 Latent MoE W1 + Clamped ReLU^2 -> Pre-Paired FP16!
// - 4 passes x 2 rows/wave = 8 rows/wave (32 rows/WG -> <=40 VGPRs, 6-8 waves/SIMD!)
// - Amortizes sX & sPair 4x while keeping exact 100% lane utilization on K=768 (24/8 = 3 iters)!
// - Writes pre-paired (j, j+16) FP16 so W2 loads xp in 128-bit uint4!
// Grid: (ceil(N / 32), top_k, M), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) k_nc_mxfp4_moe_w1_crelu2(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const float* __restrict__ X_lat,
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ act_out,  // Pre-paired FP16 [M, top_k, N]
    int32_t M,
    int32_t top_k,
    int32_t N,
    int32_t K,
    float clamp_scale) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t slot_k = static_cast<int32_t>(blockIdx.y);
  const int32_t m = static_cast<int32_t>(blockIdx.z);
  if (m >= M || slot_k >= top_k) return;

  __shared__ fp16_vec2_t sPair[256];
  __shared__ fp16_vec2_t sX[512];  // supports K <= 1024 (768 -> 384 pairs = 1.5 KiB)
  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  const int32_t nblk = K >> 5;
  const float* xm = X_lat + static_cast<size_t>(m) * K;
  const int32_t total_pairs = K >> 1;
  for (int32_t p = tid; p < total_pairs; p += 128) {
    const int32_t blk = p >> 4;
    const int32_t j = p & 15;
    sX[p] = fp16_vec2_t{static_cast<fp16_t>(xm[(blk << 5) + j]),
                        static_cast<fp16_t>(xm[(blk << 5) + 16 + j])};
  }
  __syncthreads();

  const int32_t eid = topk_ids[static_cast<size_t>(m) * top_k + slot_k];
  const uint8_t* eqs = W_qs + static_cast<size_t>(eid) * qs_exp_stride;
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;
  const size_t row_q_u32 = static_cast<size_t>(nblk) * 4u;
  const int32_t sub = lane & 3;
  const int32_t blk_l = lane >> 2;
  const float inv_c = 1.0f / clamp_scale;
  uint16_t* dst = act_out + (static_cast<size_t>(m) * top_k + slot_k) * N;

  auto pair_idx = [](int32_t n) -> int32_t {
    return (n & ~31) | ((n & 15) << 1) | ((n >> 4) & 1);
  };

#pragma unroll 1
  for (int32_t pass = 0; pass < 4; ++pass) {
    const int32_t n0 = wg_n + (pass * 4 + wave) * 2;
    if (n0 >= N) break;
    const bool has1 = (n0 + 1 < N);

    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(eqs) + static_cast<size_t>(n0) * row_q_u32;
    const uint32_t* q1 = has1 ? (q0 + row_q_u32) : q0;
    const uint8_t* s0 = esc + static_cast<size_t>(n0) * sc_row_stride;
    const uint8_t* s1 = has1 ? (s0 + sc_row_stride) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    for (int32_t b = blk_l; b < nblk; b += 8) {
      const int32_t xo = (b << 4) + (sub << 2);
      fp16_vec2_t xp[4];
      *reinterpret_cast<uint4*>(xp) = *reinterpret_cast<const uint4*>(&sX[xo]);
      const int32_t qo = (b << 2) + sub;
      const uint32_t w0 = q0[qo];
      const uint32_t w1 = q1[qo];
      a0 = fmaf(dev_mxfp4_half_scale(s0[b]), dev_dot_mxfp4x8_fdot2(w0, sPair, xp), a0);
      a1 = fmaf(dev_mxfp4_half_scale(s1[b]), dev_dot_mxfp4x8_fdot2(w1, sPair, xp), a1);
    }
    a0 = nc_wave_sum(a0);
    a1 = nc_wave_sum(a1);
    if (lane == 0) {
      dst[pair_idx(n0 + 0)] = dev_f32_to_f16(nc_clamped_relu2(a0, clamp_scale, inv_c));
      if (has1) dst[pair_idx(n0 + 1)] = dev_f32_to_f16(nc_clamped_relu2(a1, clamp_scale, inv_c));
    }
  }
}

// ---------------------------------------------------------------------------
// 14. Zero-Spill Staggered High-Occupancy 64-bit-Load SOA MXFP4 Latent MoE W2!
// - Grid: (ceil(N / 8), top_k, M), Block: 128 (960 WGs, <=42 VGPRs -> 6 waves/SIMD!).
// - 2 lanes/block (uint2 64-bit coalesced weight loads -> 256B/wave, 8 iters on K=4096)!
// - Defeats K=4096 (2048B/row!) power-of-2 DRAM channel aliasing via wave-staggered b_start!
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) k_nc_mxfp4_moe_w2_accum(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ act_in,   // Pre-paired FP16 [M, top_k, K]
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ lat_partial,       // F32 [M, top_k, N]
    int32_t M,
    int32_t top_k,
    int32_t N,
    int32_t K) {
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t n0 = wave_gid * 2;
  const int32_t slot_k = static_cast<int32_t>(blockIdx.y);
  const int32_t m = static_cast<int32_t>(blockIdx.z);
  if (m >= M || slot_k >= top_k) return;

  __shared__ fp16_vec2_t sPair[256];
  dev_init_mxfp4_pair_lut(sPair, tid, 128);
  __syncthreads();
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t eid = topk_ids[static_cast<size_t>(m) * top_k + slot_k];
  const float wk = topk_weights[static_cast<size_t>(m) * top_k + slot_k];
  const int32_t nblk = K >> 5;
  const size_t row_q_u2 = static_cast<size_t>(nblk) * 2u;
  const uint8_t* eqs = W_qs + static_cast<size_t>(eid) * qs_exp_stride;
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;
  const uint2* q0 = reinterpret_cast<const uint2*>(eqs) + static_cast<size_t>(n0) * row_q_u2;
  const uint2* q1 = has1 ? (q0 + row_q_u2) : q0;
  const uint8_t* s0 = esc + static_cast<size_t>(n0) * sc_row_stride;
  const uint8_t* s1 = has1 ? (s0 + sc_row_stride) : s0;
  const uint4* xk4 = reinterpret_cast<const uint4*>(
      act_in + (static_cast<size_t>(m) * top_k + slot_k) * K);

  const int32_t half = lane & 1;      // 0..1 (each reads 8B = 16 weights!)
  const int32_t blk_l = lane >> 1;    // 0..15 (16 blocks = 256B contiguous per wave!)
  const int32_t b_start = ((nblk & 127) == 0 && nblk >= 128) ? (((wave_gid + slot_k) & 7) << 4) : 0;
  float a0 = 0.0f, a1 = 0.0f;

#pragma unroll 1
  for (int32_t s = 0; s + blk_l < nblk; s += 16) {
    int32_t b = b_start + s + blk_l;
    if (b >= nblk) b -= nblk;
    const int32_t qidx = (b << 1) + half;
    const int32_t xidx = qidx << 1;
    fp16_vec2_t xp[4];
    const uint2 w0 = q0[qidx];
    const uint2 w1 = q1[qidx];
    const float sc0 = dev_mxfp4_half_scale(s0[b]);
    const float sc1 = dev_mxfp4_half_scale(s1[b]);
    *reinterpret_cast<uint4*>(xp) = xk4[xidx];
    float d0 = dev_dot_mxfp4x8_fdot2(w0.x, sPair, xp);
    float d1 = dev_dot_mxfp4x8_fdot2(w1.x, sPair, xp);
    *reinterpret_cast<uint4*>(xp) = xk4[xidx + 1];
    d0 += dev_dot_mxfp4x8_fdot2(w0.y, sPair, xp);
    d1 += dev_dot_mxfp4x8_fdot2(w1.y, sPair, xp);
    a0 = fmaf(sc0, d0, a0);
    a1 = fmaf(sc1, d1, a1);
  }

  a0 = nc_wave_sum(a0) * wk;
  a1 = nc_wave_sum(a1) * wk;

  if (lane == 0) {
    float* dst = lat_partial + (static_cast<size_t>(m) * top_k + slot_k) * N;
    dst[n0] = a0;
    if (has1) dst[n0 + 1] = a1;
  }
}

// ---------------------------------------------------------------------------
// 15. Fused MTP Concat+Norm: out[m, 0..D-1] = RMSNorm(emb, enorm),
//     out[m, D..2D-1] = RMSNorm(h, hnorm) -> F32 + Q8_1 + BF16!
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_mtp_concat_norm(
    const float* __restrict__ emb,
    const float* __restrict__ h_prev,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk_d = D >> 5;
  const int32_t nblk_2d = (2 * D) >> 5;
  const float* em = emb + static_cast<size_t>(m) * D;
  const float* hm = h_prev + static_cast<size_t>(m) * D;

  float sse = 0.0f, ssh = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    sse = fmaf(em[c], em[c], sse);
    ssh = fmaf(hm[c], hm[c], ssh);
  }
  sse = nc_wave_sum(sse);
  ssh = nc_wave_sum(ssh);
  __shared__ float s_e[8], s_h[8];
  if (lane == 0) {
    s_e[wave] = sse;
    s_h[wave] = ssh;
  }
  __syncthreads();
  float te = 0.0f, th = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) {
    te += s_e[w];
    th += s_h[w];
  }
  const float inve = rsqrtf(te / static_cast<float>(D) + eps);
  const float invh = rsqrtf(th / static_cast<float>(D) + eps);

  for (int32_t b = wave; b < nblk_d; b += 8) {
    const int32_t c = (b << 5) + lane;
    const float ye = em[c] * inve * enorm_w[c];
    const float yh = hm[c] * invh * hnorm_w[c];
    if (out_f32) {
      out_f32[static_cast<size_t>(m) * (2 * D) + c] = ye;
      out_f32[static_cast<size_t>(m) * (2 * D) + D + c] = yh;
    }
    nc_quant_block32(
        ye, lane,
        out_qs ? (out_qs + static_cast<size_t>(m) * (2 * D) + (b << 5)) : nullptr,
        out_qd ? (out_qd + static_cast<size_t>(m) * nblk_2d + b) : nullptr,
        out_bf16 ? (out_bf16 + static_cast<size_t>(m) * (2 * D) + (b << 5)) : nullptr);
    nc_quant_block32(
        yh, lane,
        out_qs ? (out_qs + static_cast<size_t>(m) * (2 * D) + D + (b << 5)) : nullptr,
        out_qd ? (out_qd + static_cast<size_t>(m) * nblk_2d + nblk_d + b) : nullptr,
        out_bf16 ? (out_bf16 + static_cast<size_t>(m) * (2 * D) + D + (b << 5)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 16. Elementwise F32 add: out[i] = a[i] + b[i].
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int32_t N) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i < N) out[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------
// 17. Fast GPU F32 copy (vectorized float4 for in-GPU GDP state snapshot/restore).
// Grid: (ceil(N_f32 / 1024), 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t N) {
  const int32_t idx4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t n4 = N >> 2;
  if (idx4 < n4) {
    reinterpret_cast<float4*>(dst)[idx4] = reinterpret_cast<const float4*>(src)[idx4];
  } else if (idx4 == n4) {
    for (int32_t i = (n4 << 2); i < N; ++i) dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------
// 18. Expert-Grouped MoE Prefill Counting Sort (1 WG, zero CPU sync!).
// Groups [M * top_k] assignments by expert id e in [0..E-1] (E <= 512).
// Grid: (1, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_moe_group_sort(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ g_off,     // [E + 1]
    int32_t* __restrict__ g_m,       // [M * top_k]
    int32_t* __restrict__ g_slot,    // [M * top_k]
    float* __restrict__ g_w,         // [M * top_k]
    int32_t M,
    int32_t E,
    int32_t top_k) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total = M * top_k;
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_pos[512];

  for (int32_t e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int32_t idx = tid; idx < total; idx += 256) {
    const int32_t eid = topk_ids[idx];
    if (eid >= 0 && eid < E) atomicAdd(&s_cnt[eid], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int32_t e = 0; e < E; ++e) {
      g_off[e] = acc;
      s_pos[e] = acc;
      acc += s_cnt[e];
    }
    g_off[E] = acc;
  }
  __syncthreads();

  for (int32_t idx = tid; idx < total; idx += 256) {
    const int32_t eid = topk_ids[idx];
    if (eid >= 0 && eid < E) {
      const int32_t pos = atomicAdd(&s_pos[eid], 1);
      g_m[pos] = idx / top_k;
      g_slot[pos] = idx % top_k;
      g_w[pos] = topk_w[idx];
    }
  }
}

// Helpers: Zero-LDS 1-cycle v_perm_b32 unpack of low-half (0..15) OR high-half (16..31) of one MXFP4 block!
// Unpacking lo & hi sequentially saves 16 VGPRs -> keeps grouped WMMA <=120 VGPRs (2 WGs/CU = 2x occupancy)!
__device__ __forceinline__ void nc_unpack_mxfp4x16_lo_perm(
    uint4 w4, kps::keel::gpu_compat::fp16_vec16_t& b_out) noexcept {
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
  uint32_t u_out[8];
#pragma unroll
  for (int32_t wi = 0; wi < 4; ++wi) {
    const uint32_t u = ws[wi];
    u_out[wi * 2 + 0] = nc_mxfp4_pair_to_fp16x2_perm(u & 0xfu, (u >> 8u) & 0xfu);
    u_out[wi * 2 + 1] = nc_mxfp4_pair_to_fp16x2_perm((u >> 16u) & 0xfu, (u >> 24u) & 0xfu);
  }
  __builtin_memcpy(&b_out, u_out, 32);
}

__device__ __forceinline__ void nc_unpack_mxfp4x16_hi_perm(
    uint4 w4, kps::keel::gpu_compat::fp16_vec16_t& b_out) noexcept {
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
  uint32_t u_out[8];
#pragma unroll
  for (int32_t wi = 0; wi < 4; ++wi) {
    const uint32_t u = ws[wi];
    u_out[wi * 2 + 0] = nc_mxfp4_pair_to_fp16x2_perm((u >> 4u) & 0xfu, (u >> 12u) & 0xfu);
    u_out[wi * 2 + 1] = nc_mxfp4_pair_to_fp16x2_perm((u >> 20u) & 0xfu, (u >> 28u) & 0xfu);
  }
  __builtin_memcpy(&b_out, u_out, 32);
}

// ---------------------------------------------------------------------------
// 19. Software-Pipelined 128-Thread 64-Row/WG 32-Token Zero-LDS-LUT MXFP4 MoE W1!
// - 4 waves x 16 rows = 64 rows/WG, <=64 VGPRs, 14 KiB LDS -> 4 WGs/WGP (2x occupancy!)
// - Padded sX[32][136] eliminates 16-way LDS bank conflicts on sX reads!
// - Software-pipelined DRAM prefetch of next 4-block weight tile overlaps 100% with WMMA!
// - Single v_perm_b32 unpack shared across acc0 & acc1 when has_hi!
// Grid: (ceil(N / 64), E, 1), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_mxfp4_moe_w1_grouped(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const float* __restrict__ X_lat,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    uint16_t* __restrict__ act_out,  // FP16 [M, top_k, N]
    int32_t top_k,
    int32_t N,
    int32_t K,
    float clamp_scale) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t t0 = g_off[eid];
  const int32_t t1 = g_off[eid + 1];
  if (t0 >= t1) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ fp16_t sX[32][136];   // 8.7 KiB (stride 272B = 4 banks -> breaks 16-way conflicts!)
  __shared__ uint4 sW[64][5];      // 5 KiB (stride 5 uint4 -> ZERO bank conflicts!)
  __shared__ uint8_t sSc[64][4];   // 256 B
  __shared__ int32_t s_m[32];
  __shared__ int32_t s_sl[32];

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;
  const float inv_c = 1.0f / clamp_scale;

  // 128 threads loading 64 x 4 uint4s = 2 uint4s/thread (100% 64B-coalesced)!
  const int32_t w_r0 = tid >> 2;           // 0..31
  const int32_t w_sb = tid & 3;            // 0..3
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  // 128 threads loading 16 x 128 FP16 = 16 FP16/thread (1 pass if cnt<=16, 2 passes if has_hi)
  const int32_t xm_r = tid >> 3;           // 0..15
  const int32_t xk_base = (tid & 7) << 4;  // 0,16..112

  auto prefetch_w = [&](int32_t b0, uint4& r0, uint4& r1, uint8_t& c0, uint8_t& c1)
      __attribute__((always_inline)) {
    const int32_t blk_cnt = min(4, nblk - b0);
    if (gn0 < N && w_sb < blk_cnt) {
      r0 = eqs[static_cast<size_t>(gn0) * nblk + b0 + w_sb];
      c0 = esc[static_cast<size_t>(gn0) * sc_row_stride + b0 + w_sb];
    } else {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      c0 = 0u;
    }
    if (gn1 < N && w_sb < blk_cnt) {
      r1 = eqs[static_cast<size_t>(gn1) * nblk + b0 + w_sb];
      c1 = esc[static_cast<size_t>(gn1) * sc_row_stride + b0 + w_sb];
    } else {
      r1 = make_uint4(0u, 0u, 0u, 0u);
      c1 = 0u;
    }
  };

  for (int32_t t = t0; t < t1; t += 32) {
    const int32_t cnt = min(32, t1 - t);
    const bool has_hi = (cnt > 16);
    if (tid < 32) {
      if (tid < cnt) {
        s_m[tid] = g_m[t + tid];
        s_sl[tid] = g_slot[t + tid];
      } else {
        s_m[tid] = -1;
        s_sl[tid] = 0;
      }
    }
    __syncthreads();

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 pf_w0, pf_w1;
    uint8_t pf_s0, pf_s1;
    prefetch_w(0, pf_w0, pf_w1, pf_s0, pf_s1);

    for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
      const int32_t blk_cnt = min(4, nblk - b0);
      const int32_t k0 = b0 << 5;

      // Store prefetched weights into LDS
      sW[w_r0][w_sb] = pf_w0;
      sW[32 + w_r0][w_sb] = pf_w1;
      sSc[w_r0][w_sb] = pf_s0;
      sSc[32 + w_r0][w_sb] = pf_s1;

      // Load X_lat tile (1 pass for cnt<=16, 2nd pass only when has_hi)
      const int32_t mi0 = s_m[xm_r];
      if (mi0 >= 0 && (xk_base < (blk_cnt << 5))) {
        const float* xp = X_lat + static_cast<size_t>(mi0) * K + k0 + xk_base;
#pragma unroll
        for (int32_t q = 0; q < 4; ++q) {
          const float4 v4 = *reinterpret_cast<const float4*>(xp + q * 4);
          sX[xm_r][xk_base + q * 4 + 0] = static_cast<fp16_t>(v4.x);
          sX[xm_r][xk_base + q * 4 + 1] = static_cast<fp16_t>(v4.y);
          sX[xm_r][xk_base + q * 4 + 2] = static_cast<fp16_t>(v4.z);
          sX[xm_r][xk_base + q * 4 + 3] = static_cast<fp16_t>(v4.w);
        }
      } else {
        uint4* dp = reinterpret_cast<uint4*>(&sX[xm_r][xk_base]);
        dp[0] = make_uint4(0u, 0u, 0u, 0u);
        dp[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (has_hi) {
        const int32_t mi1 = s_m[16 + xm_r];
        if (mi1 >= 0 && (xk_base < (blk_cnt << 5))) {
          const float* xp = X_lat + static_cast<size_t>(mi1) * K + k0 + xk_base;
#pragma unroll
          for (int32_t q = 0; q < 4; ++q) {
            const float4 v4 = *reinterpret_cast<const float4*>(xp + q * 4);
            sX[16 + xm_r][xk_base + q * 4 + 0] = static_cast<fp16_t>(v4.x);
            sX[16 + xm_r][xk_base + q * 4 + 1] = static_cast<fp16_t>(v4.y);
            sX[16 + xm_r][xk_base + q * 4 + 2] = static_cast<fp16_t>(v4.z);
            sX[16 + xm_r][xk_base + q * 4 + 3] = static_cast<fp16_t>(v4.w);
          }
        } else {
          uint4* dp = reinterpret_cast<uint4*>(&sX[16 + xm_r][xk_base]);
          dp[0] = make_uint4(0u, 0u, 0u, 0u);
          dp[1] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      // Overlap NEXT 4-block MXFP4 weight DRAM fetch with ALL 8-16 WMMAs!
      if (b0 + 4 < nblk) {
        prefetch_w(b0 + 4, pf_w0, pf_w1, pf_s0, pf_s1);
      }

      const int32_t lr = wave * 16 + l16;
#pragma unroll 1
      for (int32_t sb = 0; sb < blk_cnt; ++sb) {
        const uint4 w4 = sW[lr][sb];
        const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
        fp16_vec16_t a_half, b_half;
        f32_vec8_t z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        f32_vec8_t z1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        nc_unpack_mxfp4x16_lo_perm(w4, b_half);
        __builtin_memcpy(&a_half, &sX[l16][sb * 32 + 0], 32);
        z0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z0);
        if (has_hi) {
          __builtin_memcpy(&a_half, &sX[16 + l16][sb * 32 + 0], 32);
          z1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z1);
        }
        nc_unpack_mxfp4x16_hi_perm(w4, b_half);
        __builtin_memcpy(&a_half, &sX[l16][sb * 32 + 16], 32);
        z0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z0);
        if (has_hi) {
          __builtin_memcpy(&a_half, &sX[16 + l16][sb * 32 + 16], 32);
          z1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z1);
        }
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) acc0[k] = fmaf(hs, z0[k], acc0[k]);
        if (has_hi) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) acc1[k] = fmaf(hs, z1[k], acc1[k]);
        }
      }
      __syncthreads();
    }

    const int32_t out_n = wg_n + wave * 16 + l16;
    if (out_n < N) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = k * 2 + lhi;
        if (j0 < cnt) {
          uint16_t* dst = act_out + (static_cast<size_t>(s_m[j0]) * top_k + s_sl[j0]) * N;
          dst[out_n] = dev_f32_to_f16(nc_clamped_relu2(acc0[k], clamp_scale, inv_c));
        }
        if (has_hi) {
          const int32_t j1 = 16 + j0;
          if (j1 < cnt) {
            uint16_t* dst = act_out + (static_cast<size_t>(s_m[j1]) * top_k + s_sl[j1]) * N;
            dst[out_n] = dev_f32_to_f16(nc_clamped_relu2(acc1[k], clamp_scale, inv_c));
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 20. Software-Pipelined 128-Thread 64-Row/WG 32-Token Staggered MXFP4 MoE W2!
// Grid: (ceil(N / 64), E, 1), Block: 128 (4 waves).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_mxfp4_moe_w2_grouped(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const uint16_t* __restrict__ act_in,  // FP16 [M, top_k, K]
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    float* __restrict__ lat_partial,      // F32 [M, top_k, N]
    int32_t top_k,
    int32_t N,
    int32_t K) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t t0 = g_off[eid];
  const int32_t t1 = g_off[eid + 1];
  if (t0 >= t1) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ fp16_t sX[32][136];
  __shared__ uint4 sW[64][5];
  __shared__ uint8_t sSc[64][4];
  __shared__ int32_t s_m[32];
  __shared__ int32_t s_sl[32];
  __shared__ float s_w[32];

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_sb = tid & 3;
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  const int32_t xm_r = tid >> 3;
  const int32_t xk_base = (tid & 7) << 4;
  const int32_t b0_stagger = ((nblk & 127) == 0 && nblk >= 128)
                                 ? (((static_cast<int32_t>(blockIdx.x) + eid) & 7) << 4)
                                 : 0;

  auto prefetch_w = [&](int32_t bs, uint4& r0, uint4& r1, uint8_t& c0, uint8_t& c1)
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
    if (gn0 < N && w_sb < blk_cnt) {
      r0 = eqs[static_cast<size_t>(gn0) * nblk + b0 + w_sb];
      c0 = esc[static_cast<size_t>(gn0) * sc_row_stride + b0 + w_sb];
    } else {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      c0 = 0u;
    }
    if (gn1 < N && w_sb < blk_cnt) {
      r1 = eqs[static_cast<size_t>(gn1) * nblk + b0 + w_sb];
      c1 = esc[static_cast<size_t>(gn1) * sc_row_stride + b0 + w_sb];
    } else {
      r1 = make_uint4(0u, 0u, 0u, 0u);
      c1 = 0u;
    }
  };

  for (int32_t t = t0; t < t1; t += 32) {
    const int32_t cnt = min(32, t1 - t);
    const bool has_hi = (cnt > 16);
    if (tid < 32) {
      if (tid < cnt) {
        s_m[tid] = g_m[t + tid];
        s_sl[tid] = g_slot[t + tid];
        s_w[tid] = g_w[t + tid];
      } else {
        s_m[tid] = -1;
        s_sl[tid] = 0;
        s_w[tid] = 0.0f;
      }
    }
    __syncthreads();

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 pf_w0, pf_w1;
    uint8_t pf_s0, pf_s1;
    prefetch_w(0, pf_w0, pf_w1, pf_s0, pf_s1);

    for (int32_t bs = 0; bs < nblk; bs += 4) {
      int32_t b0 = bs + b0_stagger;
      if (b0 >= nblk) b0 -= nblk;
      const int32_t blk_cnt = min(4, nblk - b0);
      const int32_t k0 = b0 << 5;

      sW[w_r0][w_sb] = pf_w0;
      sW[32 + w_r0][w_sb] = pf_w1;
      sSc[w_r0][w_sb] = pf_s0;
      sSc[32 + w_r0][w_sb] = pf_s1;

      const int32_t mi0 = s_m[xm_r];
      uint4* dp0 = reinterpret_cast<uint4*>(&sX[xm_r][xk_base]);
      if (mi0 >= 0 && (xk_base < (blk_cnt << 5))) {
        const uint4* sp = reinterpret_cast<const uint4*>(
            act_in + (static_cast<size_t>(mi0) * top_k + s_sl[xm_r]) * K + k0 + xk_base);
        dp0[0] = sp[0];
        dp0[1] = sp[1];
      } else {
        dp0[0] = make_uint4(0u, 0u, 0u, 0u);
        dp0[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (has_hi) {
        const int32_t mi1 = s_m[16 + xm_r];
        uint4* dp1 = reinterpret_cast<uint4*>(&sX[16 + xm_r][xk_base]);
        if (mi1 >= 0 && (xk_base < (blk_cnt << 5))) {
          const uint4* sp = reinterpret_cast<const uint4*>(
              act_in + (static_cast<size_t>(mi1) * top_k + s_sl[16 + xm_r]) * K + k0 + xk_base);
          dp1[0] = sp[0];
          dp1[1] = sp[1];
        } else {
          dp1[0] = make_uint4(0u, 0u, 0u, 0u);
          dp1[1] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (bs + 4 < nblk) {
        prefetch_w(bs + 4, pf_w0, pf_w1, pf_s0, pf_s1);
      }

      const int32_t lr = wave * 16 + l16;
#pragma unroll 1
      for (int32_t sb = 0; sb < blk_cnt; ++sb) {
        const uint4 w4 = sW[lr][sb];
        const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
        fp16_vec16_t a_half, b_half;
        f32_vec8_t z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        f32_vec8_t z1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        nc_unpack_mxfp4x16_lo_perm(w4, b_half);
        __builtin_memcpy(&a_half, &sX[l16][sb * 32 + 0], 32);
        z0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z0);
        if (has_hi) {
          __builtin_memcpy(&a_half, &sX[16 + l16][sb * 32 + 0], 32);
          z1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z1);
        }
        nc_unpack_mxfp4x16_hi_perm(w4, b_half);
        __builtin_memcpy(&a_half, &sX[l16][sb * 32 + 16], 32);
        z0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z0);
        if (has_hi) {
          __builtin_memcpy(&a_half, &sX[16 + l16][sb * 32 + 16], 32);
          z1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_half, b_half, z1);
        }
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) acc0[k] = fmaf(hs, z0[k], acc0[k]);
        if (has_hi) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) acc1[k] = fmaf(hs, z1[k], acc1[k]);
        }
      }
      __syncthreads();
    }

    const int32_t out_n = wg_n + wave * 16 + l16;
    if (out_n < N) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = k * 2 + lhi;
        if (j0 < cnt) {
          float* dst = lat_partial + (static_cast<size_t>(s_m[j0]) * top_k + s_sl[j0]) * N;
          dst[out_n] = acc0[k] * s_w[j0];
        }
        if (has_hi) {
          const int32_t j1 = 16 + j0;
          if (j1 < cnt) {
            float* dst = lat_partial + (static_cast<size_t>(s_m[j1]) * top_k + s_sl[j1]) * N;
            dst[out_n] = acc1[k] * s_w[j1];
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 21. Reduce top_k weighted expert partials: out[m, c] = sum_k partial[m, k, c].
// Grid: (ceil(L / 256), M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_moe_reduce_topk(
    const float* __restrict__ lat_partial,  // [M, top_k, L]
    float* __restrict__ lat_out,            // [M, L]
    int32_t M,
    int32_t top_k,
    int32_t L) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || c >= L) return;
  float sum = 0.0f;
  const float* base = lat_partial + static_cast<size_t>(m) * top_k * L + c;
  for (int32_t k = 0; k < top_k; ++k) sum += base[static_cast<size_t>(k) * L];
  lat_out[static_cast<size_t>(m) * L + c] = sum;
}

// ---------------------------------------------------------------------------
// 22. 4-Query-Row Tiled MQA-256 Causal Prefill Attention (4x KV cache reuse!).
// Each WG (256 threads = 1 thread per head_dim) owns 1 head and up to 4 query rows!
// Loads each FP16 K[t] and V[t] ONCE for all 4 query rows -> 4x less KV bandwidth!
// Used when M >= 4 and (pos_start + M) <= topk (exact full causal prefill).
// Grid: (n_heads=16, ceil(M / 4), 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_prefill_tile4(
    const float* __restrict__ Q_in,       // [M, n_heads * 256]
    const uint16_t* __restrict__ K_cache, // [max_ctx, 256] FP16
    const uint16_t* __restrict__ V_cache, // [max_ctx, 256] FP16
    float* __restrict__ out,              // [M, n_heads * 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 4;
  if (h >= n_heads || m0 >= M) return;
  const int32_t cnt = min(4, M - m0);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = d >> 5;
  const int32_t lane = d & 31;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float rmax[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float rsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    if (j < cnt) {
      qv[j] = Q_in[(static_cast<size_t>(m0 + j) * n_heads + h) * 256u + d] * 0.0625f;
    }
  }

  __shared__ float s_dot[4][8];
  __shared__ float s_sc[4];

  const int32_t max_t = pos_start + m0 + cnt;
  for (int32_t t = 0; t < max_t; ++t) {
    const float kv = dev_f16_to_f32(K_cache[static_cast<size_t>(t) * 256u + d]);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float wd = nc_wave_sum(qv[j] * kv);
      if (lane == 0) s_dot[j][wave] = wd;
    }
    __syncthreads();
    if (d < 4) {
      float tot = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += s_dot[d][w];
      s_sc[d] = tot;
    }
    __syncthreads();

    const float vv = dev_f16_to_f32(V_cache[static_cast<size_t>(t) * 256u + d]);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (j < cnt && t <= pos_start + m0 + j) {
        const float sc = s_sc[j];
        const float nm = fmaxf(rmax[j], sc);
        const float al = expf(rmax[j] - nm);
        const float p = expf(sc - nm);
        acc[j] = fmaf(p, vv, acc[j] * al);
        rsum[j] = fmaf(rsum[j], al, p);
        rmax[j] = nm;
      }
    }
  }

#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    if (j < cnt) {
      const float inv = (rsum[j] > 0.0f) ? (1.0f / rsum[j]) : 0.0f;
      out[(static_cast<size_t>(m0 + j) * n_heads + h) * 256u + d] = acc[j] * inv;
    }
  }
}

// ---------------------------------------------------------------------------
// 23. Software-Pipelined 64x128x64 Native Hardware INT8 WMMA SOA Q8_0 x Q8_1 GEMM!
// - ZERO int8->bf16 dequantization! Direct uint4 global->LDS into v_wmma_i32_16x16x16_iu8!
// - 13.5 KiB XOR-swizzled bank-conflict-free LDS (HALF of BF16 WMMA -> 4 WGs/WGP!)
// - 2x RDNA3.5 INT8 WMMA throughput + exact Q8_0xQ8_1 integer dot product matching decode!
// Grid: (ceil(N / 128), ceil(M / 64), 1), Block: 256 (2x4 waves, each 32x32).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_wmma64(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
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

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..7
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t wm = (wave >> 2) * 32;   // 0 or 32
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 3;
  const int32_t nblk = K >> 5;

  // XOR-swizzled uint4 tiles: ZERO padding, ZERO LDS bank conflicts, only 13.5 KiB total!
  __shared__ uint4 sA[64][4];      // 4 KiB (64 rows x 64 int8 = 4 uint4/row)
  __shared__ uint4 sB[128][4];     // 8 KiB (128 rows x 64 int8 = 4 uint4/row)
  __shared__ float sAd[64][2];     // 512 B
  __shared__ float sBd[128][2];    // 1 KiB

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  // 256 threads: 1 uint4/thread for sA (64x4), 2 uint4/thread for sB (128x4) -> 100% 64B coalesced!
  const int32_t r0 = tid >> 2;         // 0..63
  const int32_t c4 = tid & 3;          // 0..3 (16 bytes each = 64B/row)
  const int32_t st_sw = c4 ^ (r0 & 3);
  const int32_t sub_b = c4 >> 1;       // 0..1
  const int32_t gm = tile_m + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 64 + r0;
  const int32_t ad_r = tid >> 1;       // 0..63 (for tid < 128)
  const int32_t ad_sb = tid & 1;       // 0..1
  const int32_t bd_r = tid >> 1;       // 0..127
  const int32_t bd_sb = tid & 1;       // 0..1

  const int32_t b0_stagger = ((nblk & 127) == 0 && nblk >= 128)
                                 ? ((static_cast<int32_t>(blockIdx.x) & 7) << 4)
                                 : 0;

  auto fetch_tile = [&](int32_t bs, uint4& xa, uint4& wb0, uint4& wb1,
                        float& ad_v, uint16_t& bd_v) __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(2, nblk - b0);
    const int32_t k0 = b0 << 5;
    const bool in_k = (sub_b < blk_cnt);
    xa = (gm < M && in_k)
             ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm) * K + k0 + (c4 << 4))
             : make_uint4(0u, 0u, 0u, 0u);
    wb0 = (gn0 < N && in_k)
              ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn0) * K + k0 + (c4 << 4))
              : make_uint4(0u, 0u, 0u, 0u);
    wb1 = (gn1 < N && in_k)
              ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn1) * K + k0 + (c4 << 4))
              : make_uint4(0u, 0u, 0u, 0u);
    ad_v = (tid < 128 && (tile_m + ad_r) < M && ad_sb < blk_cnt)
               ? X_d[static_cast<size_t>(tile_m + ad_r) * nblk + b0 + ad_sb]
               : 0.0f;
    bd_v = ((tile_n + bd_r) < N && bd_sb < blk_cnt)
               ? W_d[static_cast<size_t>(tile_n + bd_r) * d_row_stride + b0 + bd_sb]
               : 0u;
  };

  uint4 xa, wb0, wb1;
  float ad_v;
  uint16_t bd_v;
  fetch_tile(0, xa, wb0, wb1, ad_v, bd_v);

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  for (int32_t bs = 0; bs < nblk; bs += 2) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(2, nblk - b0);

    sA[r0][st_sw] = xa;
    sB[r0][st_sw] = wb0;
    sB[64 + r0][st_sw] = wb1;
    if (tid < 128) sAd[ad_r][ad_sb] = ad_v;
    sBd[bd_r][bd_sb] = dev_f16_to_f32(bd_v);
    __syncthreads();

    // Overlap NEXT K-tile global DRAM loads with ALL 16 hardware INT8 WMMAs!
    if (bs + 2 < nblk) {
      fetch_tile(bs + 2, xa, wb0, wb1, ad_v, bd_v);
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t b0_lo = to_i32x4(sB[wn +  0 + l16][c_lo]);
      const i32_vec4_t b0_hi = to_i32x4(sB[wn +  0 + l16][c_hi]);
      const i32_vec4_t b1_lo = to_i32x4(sB[wn + 16 + l16][c_lo]);
      const i32_vec4_t b1_hi = to_i32x4(sB[wn + 16 + l16][c_hi]);
      const float wd0 = sBd[wn +  0 + l16][sb];
      const float wd1 = sBd[wn + 16 + l16][sb];

#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
        const i32_vec4_t a_lo = to_i32x4(sA[wm + i * 16 + l16][c_lo]);
        const i32_vec4_t a_hi = to_i32x4(sA[wm + i * 16 + l16][c_hi]);
        i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b0_lo, z0, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b1_lo, z1, false);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b0_hi, z0, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b1_hi, z1, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const float xd = sAd[wm + i * 16 + k * 2 + lhi][sb];
          acc[i][0][k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[i][0][k]);
          acc[i][1][k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc[i][1][k]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * N + out_n;
          const float v = acc[i][j][k];
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 24. Hardware FP16 WMMA 16x16x16 MQA-256 FlashAttention (ALL 16 Q heads share 1 KV head!).
// - Each WG (128 threads = 4 waves) owns 1 query row m (ALL 16 Q heads!), 16x KV reuse!
// - Wave w (0..3) owns 64 D-columns [w*64 .. w*64+63] -> 4 WMMA Q@K^T + 4 WMMA P@V per 16-KV tile!
// - Supports BOTH dense causal (topk_idx == nullptr) AND sparse top-2048!
// Grid: (M, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_prefill_wmma(
    const float* __restrict__ Q_in,       // [M, 16 * 256]
    const uint16_t* __restrict__ K_cache, // [max_ctx, 256] FP16
    const uint16_t* __restrict__ V_cache, // [max_ctx, 256] FP16
    const int32_t* __restrict__ topk_idx, // optional [M, topk]
    float* __restrict__ out,              // [M, 16 * 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..3 (each owns 64 D-cols!)
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const int32_t seq_len = pos_start + m + 1;
  const bool use_sparse = (topk_idx != nullptr && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;

  // Load Q[m, head=l16, wave*64..wave*64+63] scaled by 1/sqrt(256) = 0.0625 ONCE into registers!
  fp16_vec16_t qf[4];
  const float* qh = (l16 < n_heads)
                        ? (Q_in + (static_cast<size_t>(m) * n_heads + l16) * 256u + wave * 64)
                        : nullptr;
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    if (qh) {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) qf[db][j] = static_cast<fp16_t>(qh[db * 16 + j] * 0.0625f);
    } else {
      qf[db] = {};
    }
  }

  f32_vec8_t o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ fp16_t sKV[16][264];    // 8.4 KiB (reused for K and V; 264 avoids bank conflicts!)
  __shared__ float sS[4][16][16];    // 4 KiB partial wave scores
  __shared__ fp16_t sP[16][16];      // 512 B attention probabilities
  __shared__ float sMax[16];
  __shared__ float sSum[16];
  __shared__ float sAlpha[16];
  __shared__ int32_t sT[16];

  if (tid < 16) {
    sMax[tid] = -1e30f;
    sSum[tid] = 0.0f;
  }
  __syncthreads();

  // Cooperative 128-bit load indices: 128 threads x 32 FP16 (4 uint4 = 64B) = 16 x 256 FP16!
  const int32_t kv_r = tid >> 3;        // 0..15
  const int32_t kv_d = (tid & 7) << 5;  // 0,32,64..224

  for (int32_t t0 = 0; t0 < n_attend; t0 += 16) {
    const int32_t kv_cnt = min(16, n_attend - t0);
    if (tid < 16) {
      int32_t t = -1;
      if (tid < kv_cnt) {
        t = use_sparse ? idx_row[t0 + tid] : (t0 + tid);
        if (t < 0 || t >= seq_len) t = -1;
      }
      sT[tid] = t;
    }
    __syncthreads();

    // 1. Load K[16, 256] FP16 into sKV (4 uint4 per thread = 100% coalesced 512B/row!)
    const int32_t tk = sT[kv_r];
    uint4* dst_kv = reinterpret_cast<uint4*>(&sKV[kv_r][kv_d]);
    if (tk >= 0) {
      const uint4* src_k = reinterpret_cast<const uint4*>(K_cache + static_cast<size_t>(tk) * 256u + kv_d);
      dst_kv[0] = src_k[0];
      dst_kv[1] = src_k[1];
      dst_kv[2] = src_k[2];
      dst_kv[3] = src_k[3];
    } else {
      dst_kv[0] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[1] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[2] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 2. Partial Q @ K^T across wave's 64 D-cols (4 FP16 WMMAs!)
    f32_vec8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      fp16_vec16_t kf;
      __builtin_memcpy(&kf, &sKV[l16][wave * 64 + db * 16], 32);
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[db], kf, s_acc);
    }
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      sS[wave][k * 2 + lhi][l16] = s_acc[k];
    }
    __syncthreads();

    // 3. Reduce across 4 waves + exact online softmax per head (16 heads in parallel!)
    if (tid < 16) {
      const int32_t h = tid;
      float sc[16];
      float tmax = -1e30f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        if (sT[j] >= 0) {
          const float v = sS[0][h][j] + sS[1][h][j] + sS[2][h][j] + sS[3][h][j];
          sc[j] = v;
          tmax = fmaxf(tmax, v);
        } else {
          sc[j] = -1e30f;
        }
      }
      const float old_m = sMax[h];
      const float new_m = fmaxf(old_m, tmax);
      const float al = expf(old_m - new_m);
      float psum = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const float p = (sT[j] >= 0) ? expf(sc[j] - new_m) : 0.0f;
        sP[h][j] = static_cast<fp16_t>(p);
        psum += p;
      }
      sMax[h] = new_m;
      sSum[h] = fmaf(sSum[h], al, psum);
      sAlpha[h] = al;
    }

    // 4. Load V[16, 256] FP16 into sKV (reuses sKV after all waves finished reading K!)
    if (tk >= 0) {
      const uint4* src_v = reinterpret_cast<const uint4*>(V_cache + static_cast<size_t>(tk) * 256u + kv_d);
      dst_kv[0] = src_v[0];
      dst_kv[1] = src_v[1];
      dst_kv[2] = src_v[2];
      dst_kv[3] = src_v[3];
    } else {
      dst_kv[0] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[1] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[2] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 5. Rescale O_acc by sAlpha + accumulate P @ V via 4 FP16 WMMAs!
    fp16_vec16_t pf;
    __builtin_memcpy(&pf, &sP[l16][0], 32);
    float alv[8];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) alv[k] = sAlpha[k * 2 + lhi];

#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) o_acc[db][k] *= alv[k];
      fp16_vec16_t vf;
      const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) vf[j] = sKV[j][d_col];
      o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_acc[db]);
    }
    __syncthreads();
  }

  // Finalize: out[m, h, d] = o_acc / sSum[h]
  float invs[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float sm = sSum[k * 2 + lhi];
    invs[k] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
  }
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t h = k * 2 + lhi;
      if (h < n_heads) {
        out[(static_cast<size_t>(m) * n_heads + h) * 256u + d_col] = o_acc[db][k] * invs[k];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 25. Lean 2-Row-Per-Wave SOA Q8_0 x Q8_1 GEMV for M=2..4 (MTP-1/2/3 verify!).
// Half the WGs & X reads vs generic M<=16 kernel, zero unused M=5..16 accumulators!
// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_q8_gemv_m4(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t n0 = wave_gid * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(n0) * K);
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = W_d + static_cast<size_t>(n0) * d_row_stride;
  const uint16_t* wd1 = has1 ? (wd0 + d_row_stride) : wd0;

  const uint4* xq0 = reinterpret_cast<const uint4*>(X_qs);
  const uint4* xq1 = (M > 1) ? reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(K)) : xq0;
  const uint4* xq2 = (M > 2) ? reinterpret_cast<const uint4*>(X_qs + 2u * static_cast<size_t>(K)) : xq0;
  const uint4* xq3 = (M > 3) ? reinterpret_cast<const uint4*>(X_qs + 3u * static_cast<size_t>(K)) : xq0;

  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  const int32_t b_start = ((nblk & 127) == 0 && nblk >= 128) ? ((wave_gid & 7) << 4) : 0;

  float a0[4] = {0.f, 0.f, 0.f, 0.f};
  float a1[4] = {0.f, 0.f, 0.f, 0.f};
  auto step_m4 = [&](int32_t b) __attribute__((always_inline)) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = wq0[idx16];
    const uint4 q1 = has1 ? wq1[idx16] : q0;
    const float d0 = dev_f16_to_f32(wd0[b]);
    const float d1 = has1 ? dev_f16_to_f32(wd1[b]) : 0.0f;

    const uint4 xv0 = xq0[idx16];
    const float xs0 = X_d[b];
    a0[0] = fmaf(d0 * xs0, static_cast<float>(dev_sdot16(q0, xv0)), a0[0]);
    if (has1) a1[0] = fmaf(d1 * xs0, static_cast<float>(dev_sdot16(q1, xv0)), a1[0]);

    if (M > 1) {
      const uint4 xv1 = xq1[idx16];
      const float xs1 = X_d[nblk + b];
      a0[1] = fmaf(d0 * xs1, static_cast<float>(dev_sdot16(q0, xv1)), a0[1]);
      if (has1) a1[1] = fmaf(d1 * xs1, static_cast<float>(dev_sdot16(q1, xv1)), a1[1]);
    }
    if (M > 2) {
      const uint4 xv2 = xq2[idx16];
      const float xs2 = X_d[2 * nblk + b];
      a0[2] = fmaf(d0 * xs2, static_cast<float>(dev_sdot16(q0, xv2)), a0[2]);
      if (has1) a1[2] = fmaf(d1 * xs2, static_cast<float>(dev_sdot16(q1, xv2)), a1[2]);
    }
    if (M > 3) {
      const uint4 xv3 = xq3[idx16];
      const float xs3 = X_d[3 * nblk + b];
      a0[3] = fmaf(d0 * xs3, static_cast<float>(dev_sdot16(q0, xv3)), a0[3]);
      if (has1) a1[3] = fmaf(d1 * xs3, static_cast<float>(dev_sdot16(q1, xv3)), a1[3]);
    }
  };
#pragma unroll 1
  for (int32_t b = b_start + blk_off; b < nblk; b += 16) step_m4(b);
#pragma unroll 1
  for (int32_t b = blk_off; b < b_start; b += 16) step_m4(b);
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
    if (m < M) {
      const float s0 = nc_wave_sum(a0[m]);
      const float s1 = has1 ? nc_wave_sum(a1[m]) : 0.f;
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * N + n0;
        Y[i0] = add_residual ? (Y[i0] + s0) : s0;
        if (has1) Y[i0 + 1] = add_residual ? (Y[i0 + 1] + s1) : s1;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 26. Fused Multi-Projection (up to 6 Q8_0 matrices) GEMV for M=1..4!
// Fuses all 6 GDP projections (Q,K,V,alpha,beta,gate) & all 4 DSA projections (Q,K,V,idx_k)
// into ONE single kernel launch: eliminates 180 barriers/tok & saturates all 40 CUs!
// Precondition: every non-zero N_p is a multiple of 2 (all real NemoChonk projections are %8==0).
// Grid: (ceil(total_N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_q8_multi_proj(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    int32_t M,
    int32_t K) {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t g_row = wave_gid * 2;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  float* Y = nullptr;
  int32_t n0 = 0;
  int32_t N_out = 0;

  int32_t off = 0;
  if (g_row < off + N0) { Wq = W0_qs; Wd = W0_d; Y = Y0; n0 = g_row - off; N_out = N0; }
  else if (off += N0, g_row < off + N1) { Wq = W1_qs; Wd = W1_d; Y = Y1; n0 = g_row - off; N_out = N1; }
  else if (off += N1, g_row < off + N2) { Wq = W2_qs; Wd = W2_d; Y = Y2; n0 = g_row - off; N_out = N2; }
  else if (off += N2, g_row < off + N3) { Wq = W3_qs; Wd = W3_d; Y = Y3; n0 = g_row - off; N_out = N3; }
  else if (off += N3, g_row < off + N4) { Wq = W4_qs; Wd = W4_d; Y = Y4; n0 = g_row - off; N_out = N4; }
  else if (off += N4, g_row < off + N5) { Wq = W5_qs; Wd = W5_d; Y = Y5; n0 = g_row - off; N_out = N5; }
  else { return; }

  const bool has1 = (n0 + 1 < N_out);
  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(Wq + static_cast<size_t>(n0) * K);
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = Wd + static_cast<size_t>(n0) * d_row_stride;
  const uint16_t* wd1 = has1 ? (wd0 + d_row_stride) : wd0;
  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;

  if (M == 1) {
    const uint4* xq = reinterpret_cast<const uint4*>(X_qs);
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
    a0 = nc_wave_sum(a0);
    a1 = nc_wave_sum(a1);
    if (lane == 0) {
      Y[n0] = a0;
      if (has1) Y[n0 + 1] = a1;
    }
    return;
  }

  const uint4* xq0 = reinterpret_cast<const uint4*>(X_qs);
  const uint4* xq1 = (M > 1) ? reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(K)) : xq0;
  const uint4* xq2 = (M > 2) ? reinterpret_cast<const uint4*>(X_qs + 2u * static_cast<size_t>(K)) : xq0;
  const uint4* xq3 = (M > 3) ? reinterpret_cast<const uint4*>(X_qs + 3u * static_cast<size_t>(K)) : xq0;
  float a0[4] = {0.f, 0.f, 0.f, 0.f};
  float a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = blk_off; b < nblk; b += 16) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = wq0[idx16];
    const uint4 q1 = has1 ? wq1[idx16] : q0;
    const float d0 = dev_f16_to_f32(wd0[b]);
    const float d1 = has1 ? dev_f16_to_f32(wd1[b]) : 0.0f;

    const uint4 xv0 = xq0[idx16];
    const float xs0 = X_d[b];
    a0[0] = fmaf(d0 * xs0, static_cast<float>(dev_sdot16(q0, xv0)), a0[0]);
    if (has1) a1[0] = fmaf(d1 * xs0, static_cast<float>(dev_sdot16(q1, xv0)), a1[0]);
    if (M > 1) {
      const uint4 xv1 = xq1[idx16];
      const float xs1 = X_d[nblk + b];
      a0[1] = fmaf(d0 * xs1, static_cast<float>(dev_sdot16(q0, xv1)), a0[1]);
      if (has1) a1[1] = fmaf(d1 * xs1, static_cast<float>(dev_sdot16(q1, xv1)), a1[1]);
    }
    if (M > 2) {
      const uint4 xv2 = xq2[idx16];
      const float xs2 = X_d[2 * nblk + b];
      a0[2] = fmaf(d0 * xs2, static_cast<float>(dev_sdot16(q0, xv2)), a0[2]);
      if (has1) a1[2] = fmaf(d1 * xs2, static_cast<float>(dev_sdot16(q1, xv2)), a1[2]);
    }
    if (M > 3) {
      const uint4 xv3 = xq3[idx16];
      const float xs3 = X_d[3 * nblk + b];
      a0[3] = fmaf(d0 * xs3, static_cast<float>(dev_sdot16(q0, xv3)), a0[3]);
      if (has1) a1[3] = fmaf(d1 * xs3, static_cast<float>(dev_sdot16(q1, xv3)), a1[3]);
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
    if (m < M) {
      const float s0 = nc_wave_sum(a0[m]);
      const float s1 = has1 ? nc_wave_sum(a1[m]) : 0.f;
      if (lane == 0) {
        Y[static_cast<size_t>(m) * N_out + n0] = s0;
        if (has1) Y[static_cast<size_t>(m) * N_out + n0 + 1] = s1;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 27. Lean M==1 Fused Multi-Projection Q8_0 GEMV (<=38 VGPRs -> 2x occupancy vs M<=4!).
// Grid: (ceil(total_N / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) k_nc_q8_multi_proj_m1(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    int32_t K) {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t g_row = wave_gid * 2;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  float* Y = nullptr;
  int32_t n0 = 0;
  int32_t N_out = 0;

  int32_t off = 0;
  if (g_row < off + N0) { Wq = W0_qs; Wd = W0_d; Y = Y0; n0 = g_row - off; N_out = N0; }
  else if (off += N0, g_row < off + N1) { Wq = W1_qs; Wd = W1_d; Y = Y1; n0 = g_row - off; N_out = N1; }
  else if (off += N1, g_row < off + N2) { Wq = W2_qs; Wd = W2_d; Y = Y2; n0 = g_row - off; N_out = N2; }
  else if (off += N2, g_row < off + N3) { Wq = W3_qs; Wd = W3_d; Y = Y3; n0 = g_row - off; N_out = N3; }
  else if (off += N3, g_row < off + N4) { Wq = W4_qs; Wd = W4_d; Y = Y4; n0 = g_row - off; N_out = N4; }
  else if (off += N4, g_row < off + N5) { Wq = W5_qs; Wd = W5_d; Y = Y5; n0 = g_row - off; N_out = N5; }
  else { return; }

  const bool has1 = (n0 + 1 < N_out);
  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(Wq + static_cast<size_t>(n0) * K);
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = Wd + static_cast<size_t>(n0) * d_row_stride;
  const uint16_t* wd1 = has1 ? (wd0 + d_row_stride) : wd0;
  const uint4* xq = reinterpret_cast<const uint4*>(X_qs);
  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;

  float a0 = 0.0f, a1 = 0.0f;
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
  a0 = nc_wave_sum(a0);
  a1 = nc_wave_sum(a1);
  if (lane == 0) {
    Y[n0] = a0;
    if (has1) Y[n0 + 1] = a1;
  }
}

// ---------------------------------------------------------------------------
// 28. High-Occupancy 1-Row/Wave Channel-Staggered Exact-Order BF16 Router GEMV (M=1..4)!
// - 4 rows/WG -> 128 WGs (512 waves) on N=512 router (2x CU saturation vs 64 WGs!)
// - Staggers K=3072 (6144B = 0 mod 2048B!) across all 8 LPDDR5X channels while preserving
//   100% identical per-row FMA order across M=1 and M=2..4 (exact mtp=0 == mtp=3!).
// Grid: (ceil(N / 4), 1, 1), Block: 128 (4 waves x 1 row = 4 rows/WG).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) k_nc_bf16_gemv_m4(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (n0 >= N) return;

  const uint16_t* w0 = W + static_cast<size_t>(n0) * K;
  const float* x0 = X;
  const float* x1 = (M > 1) ? (X + static_cast<size_t>(K)) : x0;
  const float* x2 = (M > 2) ? (X + 2u * static_cast<size_t>(K)) : x0;
  const float* x3 = (M > 3) ? (X + 3u * static_cast<size_t>(K)) : x0;

  auto dot_bf16x4 = [](uint2 p2, float4 xv) __attribute__((always_inline)) -> float {
    const float f0 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu));
    const float f1 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u));
    const float f2 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu));
    const float f3 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u));
    return fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
  };

  const int32_t c_start = (K >= 2048 && (K & 255) == 0) ? ((n0 & 7) << 8) : 0;
  float a0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t s = 0; s + lane * 8 < K; s += 256) {
    int32_t col = c_start + s + lane * 8;
    if (col >= K) col -= K;
    const uint4 p0 = *reinterpret_cast<const uint4*>(w0 + col);
    const uint2 p0a = make_uint2(p0.x, p0.y), p0b = make_uint2(p0.z, p0.w);

    const float4 xv0a = *reinterpret_cast<const float4*>(x0 + col);
    const float4 xv0b = *reinterpret_cast<const float4*>(x0 + col + 4);
    a0[0] += dot_bf16x4(p0a, xv0a) + dot_bf16x4(p0b, xv0b);
    if (M > 1) {
      const float4 xv1a = *reinterpret_cast<const float4*>(x1 + col);
      const float4 xv1b = *reinterpret_cast<const float4*>(x1 + col + 4);
      a0[1] += dot_bf16x4(p0a, xv1a) + dot_bf16x4(p0b, xv1b);
    }
    if (M > 2) {
      const float4 xv2a = *reinterpret_cast<const float4*>(x2 + col);
      const float4 xv2b = *reinterpret_cast<const float4*>(x2 + col + 4);
      a0[2] += dot_bf16x4(p0a, xv2a) + dot_bf16x4(p0b, xv2b);
    }
    if (M > 3) {
      const float4 xv3a = *reinterpret_cast<const float4*>(x3 + col);
      const float4 xv3b = *reinterpret_cast<const float4*>(x3 + col + 4);
      a0[3] += dot_bf16x4(p0a, xv3a) + dot_bf16x4(p0b, xv3b);
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
    if (m < M) {
      const float s0 = nc_wave_sum(a0[m]);
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * N + n0;
        Y[i0] = add_residual ? (Y[i0] + s0) : s0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 29. Fused MoE Top-K Reduce + Post-Expert Latent RMSNorm + Q8_1 + BF16 Quant!
// Deletes 36 kernel launches + 36 global barriers per token!
// Grid: (M, 1, 1), Block: 256 (8 Wave32s). Supports any L % 32 == 0.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_moe_reduce_rmsnorm(
    const float* __restrict__ lat_partial,  // [M, top_k, L]
    const float* __restrict__ norm_w,       // [L]
    float* __restrict__ out_f32,            // [M, L]
    int8_t* __restrict__ out_qs,            // [M, L]
    float* __restrict__ out_qd,             // [M, L / 32]
    uint16_t* __restrict__ out_bf16,        // [M, L]
    int32_t M,
    int32_t top_k,
    int32_t L,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* base = lat_partial + static_cast<size_t>(m) * top_k * L;

  float ss = 0.0f;
  for (int32_t c = tid; c < L; c += 256) {
    float s = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) s += base[static_cast<size_t>(k) * L + c];
    out_f32[static_cast<size_t>(m) * L + c] = s;
    ss = fmaf(s, s, ss);
  }
  ss = nc_wave_sum(ss);
  __shared__ float s_w[8];
  if (lane == 0) s_w[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) tot += s_w[w];
  const float inv_rms = rsqrtf(tot / static_cast<float>(L) + eps);

  const int32_t nblk = L >> 5;
  for (int32_t b = wave; b < nblk; b += 8) {
    const int32_t c = (b << 5) + lane;
    const float y = out_f32[static_cast<size_t>(m) * L + c] * inv_rms * norm_w[c];
    out_f32[static_cast<size_t>(m) * L + c] = y;
    nc_quant_block32(
        y, lane,
        out_qs ? (out_qs + static_cast<size_t>(m) * L + (b << 5)) : nullptr,
        out_qd ? (out_qd + static_cast<size_t>(m) * nblk + b) : nullptr,
        out_bf16 ? (out_bf16 + static_cast<size_t>(m) * L + (b << 5)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 30A. Sliding-Window Parallel GDP Prefill Pass 1: Conv1d (k=4) + SiLU + L2-Norm -> FP16!
// - Grid: (n_heads=24, ceil(M / 16), 1) = 768 WGs, Block: 128 (4 waves).
// - Each WG slides a 4-tap register window across 16 tokens: reads Q/K/V ~1.18x (was 4x!)
// - Writes FP16 Q_conv/K_conv/V_conv (~17 MB total -> fits 100% INSIDE 32 MB MALL cache!)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_gdp_prefill_conv_norm(
    const float* __restrict__ Q_in,       // [M, n_heads * 128]
    const float* __restrict__ K_in,       // [M, H * n_heads * 128]
    const float* __restrict__ V_in,       // [M, H * n_heads * 64]
    const float* __restrict__ conv_w,     // [total_conv, 4]
    const float* __restrict__ conv_state, // [3, total_conv]
    uint16_t* __restrict__ Q_conv,        // FP16 [M, n_heads * 128]
    uint16_t* __restrict__ K_conv,        // FP16 [M, H * n_heads * 128]
    uint16_t* __restrict__ V_conv,        // FP16 [M, H * n_heads * 64]
    int32_t M,
    int32_t n_heads,
    int32_t num_householder) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  if (h >= n_heads || m0 >= M) return;
  const int32_t m_end = min(M, m0 + 16);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
  const int32_t lane = tid & 31;

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  auto pack_f16x4 = [](float a, float b, float c, float d) __attribute__((always_inline)) -> uint2 {
    const uint32_t lo = static_cast<uint32_t>(dev_f32_to_f16(a)) |
                        (static_cast<uint32_t>(dev_f32_to_f16(b)) << 16u);
    const uint32_t hi = static_cast<uint32_t>(dev_f32_to_f16(c)) |
                        (static_cast<uint32_t>(dev_f32_to_f16(d)) << 16u);
    return make_uint2(lo, hi);
  };

  if (wave == 0) {
    const int32_t q_ch0 = h * kDk + lane * 4;
    float4 w[4];
    float h0[4], h1[4], h2[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t c = q_ch0 + j;
      w[j] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4u);
      h0[j] = (m0 >= 3) ? Q_in[static_cast<size_t>(m0 - 3) * q_dim + c] : conv_state[static_cast<size_t>(m0) * total_conv + c];
      h1[j] = (m0 >= 2) ? Q_in[static_cast<size_t>(m0 - 2) * q_dim + c] : conv_state[static_cast<size_t>(m0 + 1) * total_conv + c];
      h2[j] = (m0 >= 1) ? Q_in[static_cast<size_t>(m0 - 1) * q_dim + c] : conv_state[static_cast<size_t>(m0 + 2) * total_conv + c];
    }
    const float q_scale = rsqrtf(static_cast<float>(kDk));
    for (int32_t m = m0; m < m_end; ++m) {
      const float4 x4 = *reinterpret_cast<const float4*>(Q_in + static_cast<size_t>(m) * q_dim + q_ch0);
      const float xv[4] = {x4.x, x4.y, x4.z, x4.w};
      float qv[4];
      float sq = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float y = nc_silu_fast(fmaf(h0[j], w[j].x, fmaf(h1[j], w[j].y, fmaf(h2[j], w[j].z, xv[j] * w[j].w))));
        h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
        qv[j] = y;
        sq = fmaf(y, y, sq);
      }
      const float inv = rsqrtf(nc_wave_sum(sq) + 1e-6f) * q_scale;
      *reinterpret_cast<uint2*>(Q_conv + static_cast<size_t>(m) * q_dim + q_ch0) =
          pack_f16x4(qv[0] * inv, qv[1] * inv, qv[2] * inv, qv[3] * inv);
    }
  } else if (wave <= num_householder) {
    const int32_t u = wave - 1;
    const int32_t k_off0 = (u * n_heads + h) * kDk + lane * 4;
    const int32_t v_off0 = (u * n_heads + h) * kDv + lane * 2;
    float4 kw[4], vw[2];
    float kh0[4], kh1[4], kh2[4], vh0[2], vh1[2], vh2[2];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t ko = k_off0 + j;
      const int32_t cc = q_dim + ko;
      kw[j] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(cc) * 4u);
      kh0[j] = (m0 >= 3) ? K_in[static_cast<size_t>(m0 - 3) * k_dim + ko] : conv_state[static_cast<size_t>(m0) * total_conv + cc];
      kh1[j] = (m0 >= 2) ? K_in[static_cast<size_t>(m0 - 2) * k_dim + ko] : conv_state[static_cast<size_t>(m0 + 1) * total_conv + cc];
      kh2[j] = (m0 >= 1) ? K_in[static_cast<size_t>(m0 - 1) * k_dim + ko] : conv_state[static_cast<size_t>(m0 + 2) * total_conv + cc];
    }
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t vo = v_off0 + j;
      const int32_t cc = q_dim + k_dim + vo;
      vw[j] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(cc) * 4u);
      vh0[j] = (m0 >= 3) ? V_in[static_cast<size_t>(m0 - 3) * v_dim + vo] : conv_state[static_cast<size_t>(m0) * total_conv + cc];
      vh1[j] = (m0 >= 2) ? V_in[static_cast<size_t>(m0 - 2) * v_dim + vo] : conv_state[static_cast<size_t>(m0 + 1) * total_conv + cc];
      vh2[j] = (m0 >= 1) ? V_in[static_cast<size_t>(m0 - 1) * v_dim + vo] : conv_state[static_cast<size_t>(m0 + 2) * total_conv + cc];
    }
    for (int32_t m = m0; m < m_end; ++m) {
      const float4 xk4 = *reinterpret_cast<const float4*>(K_in + static_cast<size_t>(m) * k_dim + k_off0);
      const float xkv[4] = {xk4.x, xk4.y, xk4.z, xk4.w};
      float kv[4];
      float sk = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float y = nc_silu_fast(fmaf(kh0[j], kw[j].x, fmaf(kh1[j], kw[j].y, fmaf(kh2[j], kw[j].z, xkv[j] * kw[j].w))));
        kh0[j] = kh1[j]; kh1[j] = kh2[j]; kh2[j] = xkv[j];
        kv[j] = y;
        sk = fmaf(y, y, sk);
      }
      const float inv = rsqrtf(nc_wave_sum(sk) + 1e-6f);
      *reinterpret_cast<uint2*>(K_conv + static_cast<size_t>(m) * k_dim + k_off0) =
          pack_f16x4(kv[0] * inv, kv[1] * inv, kv[2] * inv, kv[3] * inv);

      const float2 xv2 = *reinterpret_cast<const float2*>(V_in + static_cast<size_t>(m) * v_dim + v_off0);
      const float yv0 = nc_silu_fast(fmaf(vh0[0], vw[0].x, fmaf(vh1[0], vw[0].y, fmaf(vh2[0], vw[0].z, xv2.x * vw[0].w))));
      const float yv1 = nc_silu_fast(fmaf(vh0[1], vw[1].x, fmaf(vh1[1], vw[1].y, fmaf(vh2[1], vw[1].z, xv2.y * vw[1].w))));
      vh0[0] = vh1[0]; vh1[0] = vh2[0]; vh2[0] = xv2.x;
      vh0[1] = vh1[1]; vh1[1] = vh2[1]; vh2[1] = xv2.y;
      const uint32_t vpk = static_cast<uint32_t>(dev_f32_to_f16(yv0)) |
                           (static_cast<uint32_t>(dev_f32_to_f16(yv1)) << 16u);
      *reinterpret_cast<uint32_t*>(V_conv + static_cast<size_t>(m) * v_dim + v_off0) = vpk;
    }
  }
}

// ---------------------------------------------------------------------------
// 30B. Parallel Barrier-Free 96-WG Register-Resident GDP Recurrence (M >= 16, FP16 MALL-Resident!)
// - Grid: (n_heads=24, 4, 1) = 96 WGs, Block: 128 (4 waves x 4 V-rows = 16 V-rows/WG).
// - ZERO __syncthreads() across ALL M tokens! Reads FP16 Q/K/V (17 MB -> 100% MALL hit!) + __expf!
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_nc_gdp_prefill_recur(
    const float* __restrict__ Q_in,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const uint16_t* __restrict__ Q_conv,
    const uint16_t* __restrict__ K_conv,
    const uint16_t* __restrict__ V_conv,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ raw_out,          // [M, n_heads * 64]
    int32_t M,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t row_tile = static_cast<int32_t>(blockIdx.y);  // 0..3 (16 V-rows/WG!)
  if (h >= n_heads || row_tile >= 4) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
  const int32_t lane = tid & 31;

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  if (row_tile == 0 && M >= 3) {
    for (int32_t tap = 0; tap < 3; ++tap) {
      const size_t ms = static_cast<size_t>(M - 3 + tap);
      const size_t cs = static_cast<size_t>(tap) * total_conv;
      const int32_t q_ch = h * kDk + tid;
      conv_state[cs + q_ch] = Q_in[ms * q_dim + q_ch];
      for (int32_t u = 0; u < num_householder; ++u) {
        const int32_t k_off = (u * n_heads + h) * kDk + tid;
        conv_state[cs + q_dim + k_off] = K_in[ms * k_dim + k_off];
      }
      if (tid < kDv) {
        for (int32_t u = 0; u < num_householder; ++u) {
          const int32_t v_off = (u * n_heads + h) * kDv + tid;
          conv_state[cs + q_dim + k_dim + v_off] = V_in[ms * v_dim + v_off];
        }
      }
    }
  }

  const int32_t v_base = row_tile * 16 + wave * 4;
  float S[4][4];
  float* sh_base = ssm_state + static_cast<size_t>(h) * (kDv * kDk);
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    const float4 v4 = *reinterpret_cast<const float4*>(sh_base + (v_base + r) * kDk + lane * 4);
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }

  const float a_h = ssm_a[h];
  const float bias_h = dt_bias ? dt_bias[h] : 0.0f;

  auto unpack_f16x4 = [](uint2 pk) __attribute__((always_inline)) -> float4 {
    return make_float4(dev_f16_to_f32(static_cast<uint16_t>(pk.x & 0xffffu)),
                       dev_f16_to_f32(static_cast<uint16_t>(pk.x >> 16u)),
                       dev_f16_to_f32(static_cast<uint16_t>(pk.y & 0xffffu)),
                       dev_f16_to_f32(static_cast<uint16_t>(pk.y >> 16u)));
  };

  for (int32_t m = 0; m < M; ++m) {
    float log_g = a_h * nc_softplus_fast(decay_in[static_cast<size_t>(m) * n_heads + h] + bias_h);
    if (has_decay_min && log_g < decay_min) log_g = decay_min;
    const float g_decay = __expf(log_g);
#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      S[r][0] *= g_decay; S[r][1] *= g_decay; S[r][2] *= g_decay; S[r][3] *= g_decay;
    }

    for (int32_t u = 0; u < num_householder; ++u) {
      const float beta_u = nc_sigmoid_fast(beta_in[static_cast<size_t>(m) * (num_householder * n_heads) + u * n_heads + h]);
      const float4 kv = unpack_f16x4(*reinterpret_cast<const uint2*>(
          K_conv + static_cast<size_t>(m) * k_dim + (u * n_heads + h) * kDk + lane * 4));
      const float4 vp4 = unpack_f16x4(*reinterpret_cast<const uint2*>(
          V_conv + static_cast<size_t>(m) * v_dim + (u * n_heads + h) * kDv + v_base));
      float sk0 = fmaf(S[0][0], kv.x, fmaf(S[0][1], kv.y, fmaf(S[0][2], kv.z, S[0][3] * kv.w)));
      float sk1 = fmaf(S[1][0], kv.x, fmaf(S[1][1], kv.y, fmaf(S[1][2], kv.z, S[1][3] * kv.w)));
      float sk2 = fmaf(S[2][0], kv.x, fmaf(S[2][1], kv.y, fmaf(S[2][2], kv.z, S[2][3] * kv.w)));
      float sk3 = fmaf(S[3][0], kv.x, fmaf(S[3][1], kv.y, fmaf(S[3][2], kv.z, S[3][3] * kv.w)));
      nc_wave_sum4(sk0, sk1, sk2, sk3);
      const float d0 = beta_u * (vp4.x - sk0);
      const float d1 = beta_u * (vp4.y - sk1);
      const float d2 = beta_u * (vp4.z - sk2);
      const float d3 = beta_u * (vp4.w - sk3);
      S[0][0] = fmaf(d0, kv.x, S[0][0]); S[0][1] = fmaf(d0, kv.y, S[0][1]); S[0][2] = fmaf(d0, kv.z, S[0][2]); S[0][3] = fmaf(d0, kv.w, S[0][3]);
      S[1][0] = fmaf(d1, kv.x, S[1][0]); S[1][1] = fmaf(d1, kv.y, S[1][1]); S[1][2] = fmaf(d1, kv.z, S[1][2]); S[1][3] = fmaf(d1, kv.w, S[1][3]);
      S[2][0] = fmaf(d2, kv.x, S[2][0]); S[2][1] = fmaf(d2, kv.y, S[2][1]); S[2][2] = fmaf(d2, kv.z, S[2][2]); S[2][3] = fmaf(d2, kv.w, S[2][3]);
      S[3][0] = fmaf(d3, kv.x, S[3][0]); S[3][1] = fmaf(d3, kv.y, S[3][1]); S[3][2] = fmaf(d3, kv.z, S[3][2]); S[3][3] = fmaf(d3, kv.w, S[3][3]);
    }

    const float4 qv = unpack_f16x4(*reinterpret_cast<const uint2*>(
        Q_conv + static_cast<size_t>(m) * q_dim + h * kDk + lane * 4));
    float ov0 = fmaf(S[0][0], qv.x, fmaf(S[0][1], qv.y, fmaf(S[0][2], qv.z, S[0][3] * qv.w)));
    float ov1 = fmaf(S[1][0], qv.x, fmaf(S[1][1], qv.y, fmaf(S[1][2], qv.z, S[1][3] * qv.w)));
    float ov2 = fmaf(S[2][0], qv.x, fmaf(S[2][1], qv.y, fmaf(S[2][2], qv.z, S[2][3] * qv.w)));
    float ov3 = fmaf(S[3][0], qv.x, fmaf(S[3][1], qv.y, fmaf(S[3][2], qv.z, S[3][3] * qv.w)));
    nc_wave_sum4(ov0, ov1, ov2, ov3);
    if (lane == 0) {
      *reinterpret_cast<float4*>(raw_out + static_cast<size_t>(m) * (n_heads * kDv) + h * kDv + v_base) =
          make_float4(ov0, ov1, ov2, ov3);
    }
  }

#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    *reinterpret_cast<float4*>(sh_base + (v_base + r) * kDk + lane * 4) =
        make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// ---------------------------------------------------------------------------
// 30C. Parallel GDP Prefill Pass 3: Per-Head-64 Mamba2 RMSNormGated + Fused Q8_1 + BF16 Quant!
// Grid: (n_heads=24, M, 1), Block: 64 (2 Wave32s = 2 exact Q8_1 blocks of 32!).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_nc_gdp_norm_gate_quant(
    const float* __restrict__ raw_out,
    const float* __restrict__ gate_in,
    const float* __restrict__ o_norm_w,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t n_heads,
    float rms_eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t inner = n_heads * 64;
  const int32_t ch = h * 64 + tid;
  const size_t idx = static_cast<size_t>(m) * inner + ch;

  const float og = raw_out[idx] * nc_silu(gate_in[idx]);
  float ss = nc_wave_sum(og * og);
  __shared__ float s_w[2];
  if (lane == 0) s_w[wave] = ss;
  __syncthreads();
  const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + rms_eps);
  const float val = og * inv_rms * o_norm_w[ch];
  out_f32[idx] = val;

  const int32_t blk = h * 2 + wave;
  const int32_t nblk = n_heads * 2;
  nc_quant_block32(
      val, lane,
      out_qs ? (out_qs + static_cast<size_t>(m) * inner + (blk << 5)) : nullptr,
      out_qd ? (out_qd + static_cast<size_t>(m) * nblk + blk) : nullptr,
      out_bf16 ? (out_bf16 + static_cast<size_t>(m) * inner + (blk << 5)) : nullptr);
}

// ---------------------------------------------------------------------------
// 31. Multi-Slot Continuous Batching & 1M-Context GPU-Resident DSA Top-K!
// ---------------------------------------------------------------------------

// 31A. Batched multi-slot 1-token GDP step (grid=(n_heads=24, B, 1), block=256).
// Each slot b has its own conv_state/ssm_state pointers so B concurrent requests
// run in ONE kernel launch across all 40 CUs!
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_step_slots(
    const float* __restrict__ Q_in,       // [B, n_heads * 128]
    const float* __restrict__ K_in,       // [B, H * n_heads * 128]
    const float* __restrict__ V_in,       // [B, H * n_heads * 64]
    const float* __restrict__ decay_in,   // [B, n_heads]
    const float* __restrict__ beta_in,    // [B, H * n_heads]
    const float* __restrict__ gate_in,    // [B, n_heads * 64]
    const float* __restrict__ conv_w,     // [total_conv_dim, 4] F32
    const float* __restrict__ ssm_a,      // [n_heads]
    const float* __restrict__ dt_bias,    // [n_heads] (nullable)
    const float* __restrict__ o_norm_w,   // [n_heads * 64]
    const uint64_t* __restrict__ conv_ptrs, // [B] device pointers to layer conv_state
    const uint64_t* __restrict__ ssm_ptrs,  // [B] device pointers to layer ssm_state
    float* __restrict__ out,              // [B, n_heads * 64]
    int8_t* __restrict__ out_qs,          // optional [B, n_heads * 64]
    float* __restrict__ out_qd,           // optional [B, n_heads * 2]
    int32_t B,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || b >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  float* conv_state = reinterpret_cast<float*>(conv_ptrs[b]);
  float* ssm_state = reinterpret_cast<float*>(ssm_ptrs[b]);
  float* sh_base = ssm_state + static_cast<size_t>(h) * (kDv * kDk);

  float S[8][4];
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    const float4 v4 = *reinterpret_cast<const float4*>(sh_base + v_idx * kDk + lane * 4);
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }

  __shared__ float s_q[kDk];
  __shared__ float s_k[kNcGdpMaxHouseholder][kDk];
  __shared__ float s_v[kNcGdpMaxHouseholder][kDv];
  __shared__ float s_og[kDv];
  __shared__ float s_norm_ss[8];

  const int32_t q_ch = h * kDk + tid;
  if (tid < kDk) {
    const float xq = Q_in[static_cast<size_t>(b) * q_dim + q_ch];
    const float4 qw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(q_ch) * 4u);
    const float h0 = conv_state[0 * total_conv + q_ch];
    const float h1 = conv_state[1 * total_conv + q_ch];
    const float h2 = conv_state[2 * total_conv + q_ch];
    s_q[tid] = nc_silu(fmaf(h0, qw4.x, fmaf(h1, qw4.y, fmaf(h2, qw4.z, xq * qw4.w))));
    conv_state[0 * total_conv + q_ch] = h1;
    conv_state[1 * total_conv + q_ch] = h2;
    conv_state[2 * total_conv + q_ch] = xq;
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t k_off = (u * n_heads + h) * kDk + tid;
      const int32_t c_ch = q_dim + k_off;
      const float xk = K_in[static_cast<size_t>(b) * k_dim + k_off];
      const float4 kw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c_ch) * 4u);
      const float kh0 = conv_state[0 * total_conv + c_ch];
      const float kh1 = conv_state[1 * total_conv + c_ch];
      const float kh2 = conv_state[2 * total_conv + c_ch];
      s_k[u][tid] = nc_silu(fmaf(kh0, kw4.x, fmaf(kh1, kw4.y, fmaf(kh2, kw4.z, xk * kw4.w))));
      conv_state[0 * total_conv + c_ch] = kh1;
      conv_state[1 * total_conv + c_ch] = kh2;
      conv_state[2 * total_conv + c_ch] = xk;
    }
  } else if (tid < 128 + kDv) {
    const int32_t vi = tid - 128;
    for (int32_t u = 0; u < num_householder; ++u) {
      const int32_t v_off = (u * n_heads + h) * kDv + vi;
      const int32_t c_ch = q_dim + k_dim + v_off;
      const float xv = V_in[static_cast<size_t>(b) * v_dim + v_off];
      const float4 vw4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c_ch) * 4u);
      const float vh0 = conv_state[0 * total_conv + c_ch];
      const float vh1 = conv_state[1 * total_conv + c_ch];
      const float vh2 = conv_state[2 * total_conv + c_ch];
      s_v[u][vi] = nc_silu(fmaf(vh0, vw4.x, fmaf(vh1, vw4.y, fmaf(vh2, vw4.z, xv * vw4.w))));
      conv_state[0 * total_conv + c_ch] = vh1;
      conv_state[1 * total_conv + c_ch] = vh2;
      conv_state[2 * total_conv + c_ch] = xv;
    }
  }
  __syncthreads();

  const float q_scale = rsqrtf(static_cast<float>(kDk));
  if (wave == 0) {
    float sq = 0.0f;
    float qv[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) { qv[j] = s_q[lane * 4 + j]; sq = fmaf(qv[j], qv[j], sq); }
    const float inv = rsqrtf(nc_wave_sum(sq) + 1e-6f) * q_scale;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) s_q[lane * 4 + j] = qv[j] * inv;
  } else if (wave <= num_householder) {
    const int32_t u = wave - 1;
    float sk = 0.0f;
    float kv[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) { kv[j] = s_k[u][lane * 4 + j]; sk = fmaf(kv[j], kv[j], sk); }
    const float inv = rsqrtf(nc_wave_sum(sk) + 1e-6f);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) s_k[u][lane * 4 + j] = kv[j] * inv;
  }
  __syncthreads();

  const float a_h = ssm_a[h];
  const float bias_h = dt_bias ? dt_bias[h] : 0.0f;
  float log_g = a_h * nc_softplus(decay_in[static_cast<size_t>(b) * n_heads + h] + bias_h);
  if (has_decay_min && log_g < decay_min) log_g = decay_min;
  const float g_decay = expf(log_g);
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) S[r][j] *= g_decay;
  }

  for (int32_t u = 0; u < num_householder; ++u) {
    const float beta_u = nc_sigmoid(beta_in[static_cast<size_t>(b) * (num_householder * n_heads) + u * n_heads + h]);
    const float k0 = s_k[u][lane * 4 + 0];
    const float k1 = s_k[u][lane * 4 + 1];
    const float k2 = s_k[u][lane * 4 + 2];
    const float k3 = s_k[u][lane * 4 + 3];
#pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const int32_t r0 = g * 4;
      float sk0 = fmaf(S[r0 + 0][0], k0, fmaf(S[r0 + 0][1], k1, fmaf(S[r0 + 0][2], k2, S[r0 + 0][3] * k3)));
      float sk1 = fmaf(S[r0 + 1][0], k0, fmaf(S[r0 + 1][1], k1, fmaf(S[r0 + 1][2], k2, S[r0 + 1][3] * k3)));
      float sk2 = fmaf(S[r0 + 2][0], k0, fmaf(S[r0 + 2][1], k1, fmaf(S[r0 + 2][2], k2, S[r0 + 2][3] * k3)));
      float sk3 = fmaf(S[r0 + 3][0], k0, fmaf(S[r0 + 3][1], k1, fmaf(S[r0 + 3][2], k2, S[r0 + 3][3] * k3)));
      nc_wave_sum4(sk0, sk1, sk2, sk3);
      const float d0 = beta_u * (s_v[u][wave * 8 + r0 + 0] - sk0);
      const float d1 = beta_u * (s_v[u][wave * 8 + r0 + 1] - sk1);
      const float d2 = beta_u * (s_v[u][wave * 8 + r0 + 2] - sk2);
      const float d3 = beta_u * (s_v[u][wave * 8 + r0 + 3] - sk3);
      S[r0 + 0][0] = fmaf(d0, k0, S[r0 + 0][0]); S[r0 + 0][1] = fmaf(d0, k1, S[r0 + 0][1]); S[r0 + 0][2] = fmaf(d0, k2, S[r0 + 0][2]); S[r0 + 0][3] = fmaf(d0, k3, S[r0 + 0][3]);
      S[r0 + 1][0] = fmaf(d1, k0, S[r0 + 1][0]); S[r0 + 1][1] = fmaf(d1, k1, S[r0 + 1][1]); S[r0 + 1][2] = fmaf(d1, k2, S[r0 + 1][2]); S[r0 + 1][3] = fmaf(d1, k3, S[r0 + 1][3]);
      S[r0 + 2][0] = fmaf(d2, k0, S[r0 + 2][0]); S[r0 + 2][1] = fmaf(d2, k1, S[r0 + 2][1]); S[r0 + 2][2] = fmaf(d2, k2, S[r0 + 2][2]); S[r0 + 2][3] = fmaf(d2, k3, S[r0 + 2][3]);
      S[r0 + 3][0] = fmaf(d3, k0, S[r0 + 3][0]); S[r0 + 3][1] = fmaf(d3, k1, S[r0 + 3][1]); S[r0 + 3][2] = fmaf(d3, k2, S[r0 + 3][2]); S[r0 + 3][3] = fmaf(d3, k3, S[r0 + 3][3]);
    }
  }

  const float q0 = s_q[lane * 4 + 0];
  const float q1 = s_q[lane * 4 + 1];
  const float q2 = s_q[lane * 4 + 2];
  const float q3 = s_q[lane * 4 + 3];
  float wave_ss = 0.0f;
#pragma unroll
  for (int32_t g = 0; g < 2; ++g) {
    const int32_t r0 = g * 4;
    float ov0 = fmaf(S[r0 + 0][0], q0, fmaf(S[r0 + 0][1], q1, fmaf(S[r0 + 0][2], q2, S[r0 + 0][3] * q3)));
    float ov1 = fmaf(S[r0 + 1][0], q0, fmaf(S[r0 + 1][1], q1, fmaf(S[r0 + 1][2], q2, S[r0 + 1][3] * q3)));
    float ov2 = fmaf(S[r0 + 2][0], q0, fmaf(S[r0 + 2][1], q1, fmaf(S[r0 + 2][2], q2, S[r0 + 2][3] * q3)));
    float ov3 = fmaf(S[r0 + 3][0], q0, fmaf(S[r0 + 3][1], q1, fmaf(S[r0 + 3][2], q2, S[r0 + 3][3] * q3)));
    nc_wave_sum4(ov0, ov1, ov2, ov3);
    if (lane == 0) {
      const float ovs[4] = {ov0, ov1, ov2, ov3};
      const size_t gb = static_cast<size_t>(b) * (n_heads * kDv) + h * kDv + wave * 8 + r0;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float og = ovs[j] * nc_silu_fast(gate_in[gb + j]);
        s_og[wave * 8 + r0 + j] = og;
        wave_ss = fmaf(og, og, wave_ss);
      }
    }
  }
  if (lane == 0) s_norm_ss[wave] = wave_ss;
  __syncthreads();

  if (tid < kDv) {
    float tot = 0.0f;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) tot += s_norm_ss[w];
    const float inv_rms = rsqrtf(tot / static_cast<float>(kDv) + rms_eps);
    const int32_t ch = h * kDv + tid;
    const float val = s_og[tid] * inv_rms * o_norm_w[ch];
    out[static_cast<size_t>(b) * (n_heads * kDv) + ch] = val;
    if (out_qs) {
      const int32_t blk = h * 2 + wave;
      const int32_t nblk_out = n_heads * 2;
      nc_quant_block32(val, lane,
                       out_qs + static_cast<size_t>(b) * (n_heads * kDv) + (blk << 5),
                       out_qd + static_cast<size_t>(b) * nblk_out + blk,
                       nullptr);
    }
  }

#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    *reinterpret_cast<float4*>(sh_base + v_idx * kDk + lane * 4) =
        make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// 31B. Batched multi-slot MQA-256 K/V cache write (grid=(B, 1, 1), block=256).
extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_kv_write_slots(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ pos_arr,
    int32_t B) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (b >= B || d >= 256) return;
  uint16_t* K_cache = reinterpret_cast<uint16_t*>(k_ptrs[b]);
  uint16_t* V_cache = reinterpret_cast<uint16_t*>(v_ptrs[b]);
  const size_t dst = static_cast<size_t>(pos_arr[b]) * 256u + d;
  K_cache[dst] = dev_f32_to_f16(K_in[static_cast<size_t>(b) * 256u + d]);
  V_cache[dst] = dev_f32_to_f16(V_in[static_cast<size_t>(b) * 256u + d]);
}

// 31C. Batched multi-slot DSA indexer K LayerNorm + FP16 cache write (grid=(B, 1, 1), block=256).
extern "C" __global__ void __launch_bounds__(256) k_nc_idx_k_write_slots(
    const float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b_vec,
    const uint64_t* __restrict__ idx_k_ptrs,
    const int32_t* __restrict__ pos_arr,
    int32_t B,
    int32_t K,
    float eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xr = X + static_cast<size_t>(row) * K;
  __shared__ float sw[8];
  float sum = 0.0f;
  for (int32_t i = tid; i < K; i += 256) sum += xr[i];
  sum = nc_wave_sum(sum);
  if (lane == 0) sw[wave] = sum;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t ww = 0; ww < 8; ++ww) tot += sw[ww];
  const float mean = tot / static_cast<float>(K);
  float var = 0.0f;
  for (int32_t i = tid; i < K; i += 256) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  var = nc_wave_sum(var);
  if (lane == 0) sw[wave] = var;
  __syncthreads();
  tot = 0.0f;
  for (int32_t ww = 0; ww < 8; ++ww) tot += sw[ww];
  const float inv = rsqrtf(tot / static_cast<float>(K) + eps);
  uint16_t* dst = reinterpret_cast<uint16_t*>(idx_k_ptrs[row]) + static_cast<size_t>(pos_arr[row]) * K;
  for (int32_t i = tid; i < K; i += 256) {
    const float bv = b_vec ? b_vec[i] : 0.0f;
    dst[i] = dev_f32_to_f16((xr[i] - mean) * inv * w[i] + bv);
  }
}

// 31D. Batched multi-slot Wave32 FP16 WMMA MQA-256 FlashAttention (grid=(B, 1, 1), block=128).
// Supports arbitrary mixed sequence lengths across slots (dense causal or sparse top-K per slot!).
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_slots_wmma(
    const float* __restrict__ Q_in,          // [B, 16 * 256]
    const uint64_t* __restrict__ k_ptrs,     // [B]
    const uint64_t* __restrict__ v_ptrs,     // [B]
    const int32_t* __restrict__ pos_arr,     // [B]
    const int32_t* __restrict__ topk_idx,    // [B, topk] (nullable)
    const int32_t* __restrict__ topk_row_arr,// [B]: <0 => dense causal, >=0 => sparse row in topk_idx
    float* __restrict__ out,                 // [B, 16 * 256]
    int32_t B,
    int32_t n_heads,
    int32_t topk) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const uint16_t* K_cache = reinterpret_cast<const uint16_t*>(k_ptrs[m]);
  const uint16_t* V_cache = reinterpret_cast<const uint16_t*>(v_ptrs[m]);
  const int32_t seq_len = pos_arr[m] + 1;
  const int32_t trow = (topk_idx && topk_row_arr) ? topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(trow) * topk) : nullptr;

  fp16_vec16_t qf[4];
  const float* qh = (l16 < n_heads)
                        ? (Q_in + (static_cast<size_t>(m) * n_heads + l16) * 256u + wave * 64)
                        : nullptr;
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    if (qh) {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) qf[db][j] = static_cast<fp16_t>(qh[db * 16 + j] * 0.0625f);
    } else {
      qf[db] = {};
    }
  }

  f32_vec8_t o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ fp16_t sKV[16][264];
  __shared__ float sS[4][16][16];
  __shared__ fp16_t sP[16][16];
  __shared__ float sMax[16];
  __shared__ float sSum[16];
  __shared__ float sAlpha[16];
  __shared__ int32_t sT[16];

  if (tid < 16) {
    sMax[tid] = -1e30f;
    sSum[tid] = 0.0f;
  }
  __syncthreads();

  const int32_t kv_r = tid >> 3;
  const int32_t kv_d = (tid & 7) << 5;

  for (int32_t t0 = 0; t0 < n_attend; t0 += 16) {
    const int32_t kv_cnt = min(16, n_attend - t0);
    if (tid < 16) {
      int32_t t = -1;
      if (tid < kv_cnt) {
        t = use_sparse ? idx_row[t0 + tid] : (t0 + tid);
        if (t < 0 || t >= seq_len) t = -1;
      }
      sT[tid] = t;
    }
    __syncthreads();

    const int32_t tk = sT[kv_r];
    uint4* dst_kv = reinterpret_cast<uint4*>(&sKV[kv_r][kv_d]);
    if (tk >= 0) {
      const uint4* src_k = reinterpret_cast<const uint4*>(K_cache + static_cast<size_t>(tk) * 256u + kv_d);
      dst_kv[0] = src_k[0]; dst_kv[1] = src_k[1]; dst_kv[2] = src_k[2]; dst_kv[3] = src_k[3];
    } else {
      dst_kv[0] = make_uint4(0u, 0u, 0u, 0u); dst_kv[1] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[2] = make_uint4(0u, 0u, 0u, 0u); dst_kv[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    f32_vec8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      fp16_vec16_t kf;
      __builtin_memcpy(&kf, &sKV[l16][wave * 64 + db * 16], 32);
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[db], kf, s_acc);
    }
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) sS[wave][k * 2 + lhi][l16] = s_acc[k];
    __syncthreads();

    if (tid < 16) {
      const int32_t h = tid;
      float sc[16];
      float tmax = -1e30f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        if (sT[j] >= 0) {
          const float v = sS[0][h][j] + sS[1][h][j] + sS[2][h][j] + sS[3][h][j];
          sc[j] = v;
          tmax = fmaxf(tmax, v);
        } else {
          sc[j] = -1e30f;
        }
      }
      const float old_m = sMax[h];
      const float new_m = fmaxf(old_m, tmax);
      const float al = expf(old_m - new_m);
      float psum = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const float p = (sT[j] >= 0) ? expf(sc[j] - new_m) : 0.0f;
        sP[h][j] = static_cast<fp16_t>(p);
        psum += p;
      }
      sMax[h] = new_m;
      sSum[h] = fmaf(sSum[h], al, psum);
      sAlpha[h] = al;
    }

    if (tk >= 0) {
      const uint4* src_v = reinterpret_cast<const uint4*>(V_cache + static_cast<size_t>(tk) * 256u + kv_d);
      dst_kv[0] = src_v[0]; dst_kv[1] = src_v[1]; dst_kv[2] = src_v[2]; dst_kv[3] = src_v[3];
    } else {
      dst_kv[0] = make_uint4(0u, 0u, 0u, 0u); dst_kv[1] = make_uint4(0u, 0u, 0u, 0u);
      dst_kv[2] = make_uint4(0u, 0u, 0u, 0u); dst_kv[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    fp16_vec16_t pf;
    __builtin_memcpy(&pf, &sP[l16][0], 32);
    float alv[8];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) alv[k] = sAlpha[k * 2 + lhi];
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) o_acc[db][k] *= alv[k];
      fp16_vec16_t vf;
      const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) vf[j] = sKV[j][d_col];
      o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o_acc[db]);
    }
    __syncthreads();
  }

  float invs[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float sm = sSum[k * 2 + lhi];
    invs[k] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
  }
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t h = k * 2 + lhi;
      if (h < n_heads) {
        out[(static_cast<size_t>(m) * n_heads + h) * 256u + d_col] = o_acc[db][k] * invs[k];
      }
    }
  }
}

// 31E. Tiled 8-Query-Row DSA Indexer Scorer (grid=(n_groups, ceil(M/8), 1), block=256).
// Reads K_cache[t, 128] ONCE per 8 query rows (8x less DRAM traffic at 1M context!)
// and grid-strides over t so Q_idx is staged into LDS once per WG!
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores_tile(
    const float* __restrict__ Q_idx,       // [M, 4, 128]
    const float* __restrict__ W_idx,       // [M, 4]
    const uint16_t* __restrict__ K_cache,  // [max_ctx, 128] FP16
    float* __restrict__ scores_out,        // [M, kv_stride]
    int32_t M,
    int32_t pos_start,
    int32_t kv_stride,
    float w_scale) {
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t bm = min(8, M - m0);
  if (bm <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;  // 0..31 -> 4 elems of 128

  __shared__ float sq[8][4][128];  // 16 KiB LDS
  __shared__ float sw[8][4];
  if (tid < bm * 4) {
    const int32_t lr = tid >> 2;
    const int32_t h = tid & 3;
    sw[lr][h] = W_idx[(m0 + lr) * 4 + h] * w_scale;
  }
  const int32_t total_q = bm * 512;
  for (int32_t i = tid; i < total_q; i += 256) {
    const int32_t lr = i >> 9;
    const int32_t rem = i & 511;
    sq[lr][rem >> 7][rem & 127] = Q_idx[static_cast<size_t>(m0 + lr) * 512u + rem];
  }
  __syncthreads();

  const int32_t max_kv = min(kv_stride, pos_start + m0 + bm);
  const int32_t stride_t = static_cast<int32_t>(gridDim.x) * 8;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * 8 + wave; t < max_kv; t += stride_t) {
    const uint2 pk = *reinterpret_cast<const uint2*>(K_cache + static_cast<size_t>(t) * 128u + lane * 4);
    const float k0 = dev_f16_to_f32(static_cast<uint16_t>(pk.x & 0xffffu));
    const float k1 = dev_f16_to_f32(static_cast<uint16_t>(pk.x >> 16u));
    const float k2 = dev_f16_to_f32(static_cast<uint16_t>(pk.y & 0xffffu));
    const float k3 = dev_f16_to_f32(static_cast<uint16_t>(pk.y >> 16u));
    for (int32_t lr = 0; lr < bm; ++lr) {
      const int32_t max_t = pos_start + m0 + lr + 1;
      if (t >= max_t) {
        if (lane == 0) scores_out[static_cast<size_t>(m0 + lr) * kv_stride + t] = -1e30f;
        continue;
      }
      float total = 0.0f;
#pragma unroll
      for (int32_t h = 0; h < 4; ++h) {
        float d = fmaf(sq[lr][h][lane * 4 + 0], k0,
                  fmaf(sq[lr][h][lane * 4 + 1], k1,
                  fmaf(sq[lr][h][lane * 4 + 2], k2, sq[lr][h][lane * 4 + 3] * k3)));
        d = nc_wave_sum(d);
        total = fmaf(sw[lr][h], fmaxf(0.0f, d), total);
      }
      if (lane == 0) scores_out[static_cast<size_t>(m0 + lr) * kv_stride + t] = total;
    }
  }
}

// 31F. Multi-slot DSA Indexer Scorer (grid=(n_groups, n_sparse, 1), block=256).
// Handles mixed context lengths across concurrent slots in one launch!
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores_slots(
    const float* __restrict__ Q_idx,           // [B, 4, 128]
    const float* __restrict__ W_idx,           // [B, 4]
    const uint64_t* __restrict__ idx_k_ptrs,   // [B]
    const int32_t* __restrict__ pos_arr,       // [B]
    const int32_t* __restrict__ sparse_slots,  // [n_sparse] -> batch row index b
    float* __restrict__ scores_out,            // [n_sparse, kv_stride]
    int32_t n_sparse,
    int32_t kv_stride,
    float w_scale) {
  const int32_t sr = static_cast<int32_t>(blockIdx.y);
  if (sr >= n_sparse) return;
  const int32_t b = sparse_slots[sr];
  const int32_t seq_len = pos_arr[b] + 1;
  const uint16_t* K_cache = reinterpret_cast<const uint16_t*>(idx_k_ptrs[b]);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float sq[4][128];
  __shared__ float sw[4];
  if (tid < 4) sw[tid] = W_idx[b * 4 + tid] * w_scale;
  for (int32_t i = tid; i < 512; i += 256) {
    sq[i >> 7][i & 127] = Q_idx[static_cast<size_t>(b) * 512u + i];
  }
  __syncthreads();

  const int32_t stride_t = static_cast<int32_t>(gridDim.x) * 8;
  float* out_row = scores_out + static_cast<size_t>(sr) * kv_stride;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * 8 + wave; t < seq_len; t += stride_t) {
    const uint2 pk = *reinterpret_cast<const uint2*>(K_cache + static_cast<size_t>(t) * 128u + lane * 4);
    const float k0 = dev_f16_to_f32(static_cast<uint16_t>(pk.x & 0xffffu));
    const float k1 = dev_f16_to_f32(static_cast<uint16_t>(pk.x >> 16u));
    const float k2 = dev_f16_to_f32(static_cast<uint16_t>(pk.y & 0xffffu));
    const float k3 = dev_f16_to_f32(static_cast<uint16_t>(pk.y >> 16u));
    float total = 0.0f;
#pragma unroll
    for (int32_t h = 0; h < 4; ++h) {
      float d = fmaf(sq[h][lane * 4 + 0], k0,
                fmaf(sq[h][lane * 4 + 1], k1,
                fmaf(sq[h][lane * 4 + 2], k2, sq[h][lane * 4 + 3] * k3)));
      d = nc_wave_sum(d);
      total = fmaf(sw[h], fmaxf(0.0f, d), total);
    }
    if (lane == 0) out_row[t] = total;
  }
}

// 31G. 100% GPU-Resident Exact 3-Pass (11/11/10-bit) Radix Top-K Selector!
// Zero CPU flush, zero sorting, exact top-K indices for any seq_len up to 1M+!
// state layout per row (8 x uint32_t):
//   [0]=prefix, [1]=cnt_gt, [2]=remaining, [3]=out_gt, [4]=out_eq, [5]=thresh, [6..7]=pad
__device__ __forceinline__ uint32_t nc_f32_to_ordered(float f) noexcept {
  if (!(f == f)) f = -1e30f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_topk_clear(
    uint32_t* __restrict__ hist,    // [n_rows, 2048]
    uint32_t* __restrict__ state,   // [n_rows, 8]
    int32_t n_rows,
    int32_t topk) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= n_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  uint32_t* hr = hist + static_cast<size_t>(r) * 2048u;
  for (int32_t i = tid; i < 2048; i += 256) hr[i] = 0u;
  if (tid == 0) {
    uint32_t* st = state + static_cast<size_t>(r) * 8u;
    st[0] = 0u;
    st[1] = 0u;
    st[2] = static_cast<uint32_t>(topk);
    st[3] = 0u;
    st[4] = 0u;
    st[5] = 0u;
    st[6] = 0u;
    st[7] = 0u;
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_topk_hist(
    const float* __restrict__ scores,    // [n_rows, kv_stride]
    const int32_t* __restrict__ seq_lens,// [n_rows]
    uint32_t* __restrict__ hist,         // [n_rows, 2048]
    const uint32_t* __restrict__ state,  // [n_rows, 8]
    int32_t kv_stride,
    int32_t topk,
    int32_t pass_idx) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_len = seq_lens[r];
  if (seq_len <= topk) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t n_bins = (pass_idx == 2) ? 1024 : 2048;
  const uint32_t shift = (pass_idx == 0) ? 21u : ((pass_idx == 1) ? 10u : 0u);
  const uint32_t mask = static_cast<uint32_t>(n_bins - 1);
  const uint32_t prev_shift = (pass_idx == 1) ? 21u : 10u;
  const uint32_t prefix = state[static_cast<size_t>(r) * 8u + 0u];

  __shared__ uint32_t s_hist[2048];
  for (int32_t i = tid; i < n_bins; i += 256) s_hist[i] = 0u;
  __syncthreads();

  const float* row = scores + static_cast<size_t>(r) * kv_stride;
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * 256 + tid; t < seq_len; t += stride) {
    const uint32_t u = nc_f32_to_ordered(row[t]);
    if (pass_idx == 0 || (u >> prev_shift) == prefix) {
      atomicAdd(&s_hist[(u >> shift) & mask], 1u);
    }
  }
  __syncthreads();

  uint32_t* hr = hist + static_cast<size_t>(r) * 2048u;
  for (int32_t i = tid; i < n_bins; i += 256) {
    const uint32_t c = s_hist[i];
    if (c > 0u) atomicAdd(&hr[i], c);
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_topk_pick(
    uint32_t* __restrict__ hist,         // [n_rows, 2048]
    const int32_t* __restrict__ seq_lens,// [n_rows]
    uint32_t* __restrict__ state,        // [n_rows, 8]
    int32_t topk,
    int32_t pass_idx) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (seq_lens[r] <= topk) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_bins = (pass_idx == 2) ? 1024 : 2048;
  const int32_t bits = (pass_idx == 2) ? 10 : 11;
  const int32_t n_active = n_bins >> 3;  // 128 or 256 threads x 8 bins each

  __shared__ uint32_t s_h[2048];
  __shared__ uint32_t s_w[8];
  __shared__ uint32_t s_found;
  __shared__ uint32_t s_bstar;
  __shared__ uint32_t s_gt_add;
  __shared__ uint32_t s_total;

  uint32_t* hr = hist + static_cast<size_t>(r) * 2048u;
  for (int32_t i = tid; i < n_bins; i += 256) {
    s_h[i] = hr[i];
    hr[i] = 0u;
  }
  if (tid == 0) { s_found = 0u; s_bstar = 0u; s_gt_add = 0u; s_total = 0u; }
  __syncthreads();

  uint32_t ts = 0u;
  if (tid < n_active) {
    const int32_t base_desc = (n_bins - 1) - tid * 8;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) ts += s_h[base_desc - j];
  }
  uint32_t incl = ts;
#pragma unroll
  for (int32_t d = 1; d < 32; d <<= 1) {
    const int32_t v = __shfl_up(static_cast<int32_t>(incl), d, 32);
    if (lane >= d) incl += static_cast<uint32_t>(v);
  }
  if (lane == 31) s_w[wave] = incl;
  __syncthreads();

  uint32_t wave_excl = 0u;
  for (int32_t w = 0; w < wave; ++w) wave_excl += s_w[w];
  if (tid == 0) {
    uint32_t tot = 0u;
    for (int32_t w = 0; w < 8; ++w) tot += s_w[w];
    s_total = tot;
  }
  const uint32_t rem = state[static_cast<size_t>(r) * 8u + 2u];
  if (tid < n_active) {
    uint32_t cur = wave_excl + (incl - ts);
    if (cur < rem && cur + ts >= rem) {
      const int32_t base_desc = (n_bins - 1) - tid * 8;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        const uint32_t bin = static_cast<uint32_t>(base_desc - j);
        const uint32_t c = s_h[bin];
        if (cur < rem && cur + c >= rem) {
          s_found = 1u;
          s_bstar = bin;
          s_gt_add = cur;
          break;
        }
        cur += c;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t* st = state + static_cast<size_t>(r) * 8u;
    if (s_found) {
      const uint32_t new_prefix = (pass_idx == 0) ? s_bstar : ((st[0] << bits) | s_bstar);
      st[0] = new_prefix;
      st[1] += s_gt_add;
      st[2] -= s_gt_add;
      if (pass_idx == 2) st[5] = new_prefix;
    } else {
      st[1] += s_total;
      st[2] = 0u;
      if (pass_idx == 2) st[5] = 0u;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_topk_emit(
    const float* __restrict__ scores,    // [n_rows, kv_stride]
    const int32_t* __restrict__ seq_lens,// [n_rows]
    uint32_t* __restrict__ state,        // [n_rows, 8]
    int32_t* __restrict__ topk_out,      // [n_rows, topk]
    int32_t kv_stride,
    int32_t topk) {
  // Deterministic ascending-position warp-ballot emit (1 WG per row):
  // zero atomics, bit-exact tie breaking, strictly ascending t order for K/V cache locality!
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_len = seq_lens[r];
  if (seq_len <= topk) return;
  const uint32_t* st = state + static_cast<size_t>(r) * 8u;
  const uint32_t thresh = st[5];
  const uint32_t cnt_gt = st[1];
  const float* row = scores + static_cast<size_t>(r) * kv_stride;
  int32_t* out_row = topk_out + static_cast<size_t>(r) * topk;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const uint64_t lt_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);

  __shared__ uint32_t s_gt[8];
  __shared__ uint32_t s_eq[8];
  uint32_t out_gt = 0u;
  uint32_t out_eq = 0u;

  for (int32_t base = 0; base < seq_len; base += 256) {
    const int32_t t = base + tid;
    const bool valid = (t < seq_len);
    const uint32_t u = valid ? nc_f32_to_ordered(row[t]) : 0u;
    const bool is_gt = valid && (u > thresh);
    const bool is_eq = valid && (u == thresh);
    const uint64_t m_gt = static_cast<uint64_t>(__ballot(is_gt ? 1 : 0));
    const uint64_t m_eq = static_cast<uint64_t>(__ballot(is_eq ? 1 : 0));
    if (lane == 0) {
      s_gt[wave] = static_cast<uint32_t>(__popcll(m_gt));
      s_eq[wave] = static_cast<uint32_t>(__popcll(m_eq));
    }
    __syncthreads();
    uint32_t gt_excl = 0u, gt_tot = 0u;
    uint32_t eq_excl = 0u, eq_tot = 0u;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      if (w < wave) { gt_excl += s_gt[w]; eq_excl += s_eq[w]; }
      gt_tot += s_gt[w];
      eq_tot += s_eq[w];
    }
    if (is_gt) {
      const uint32_t p = out_gt + gt_excl + static_cast<uint32_t>(__popcll(m_gt & lt_mask));
      if (p < static_cast<uint32_t>(topk)) out_row[p] = t;
    } else if (is_eq) {
      const uint32_t ep = out_eq + eq_excl + static_cast<uint32_t>(__popcll(m_eq & lt_mask));
      if (cnt_gt + ep < static_cast<uint32_t>(topk)) out_row[cnt_gt + ep] = t;
    }
    out_gt += gt_tot;
    out_eq += eq_tot;
    if (out_gt >= cnt_gt && (cnt_gt + out_eq) >= static_cast<uint32_t>(topk)) break;
    __syncthreads();
  }
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::nemochonk_kernels
