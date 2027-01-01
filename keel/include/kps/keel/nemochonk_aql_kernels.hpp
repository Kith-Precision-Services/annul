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
#include "kps/keel/turboquant_kv.hpp"

#include <cstdint>

namespace kps::keel::nemochonk_kernels {

inline constexpr int32_t kNcMaxStreams = 4;
inline constexpr int32_t kNcGdpMaxHouseholder = 4;
inline constexpr int32_t kNcDsaMaxTopK = 2048;
inline constexpr int32_t kNcTq4KvRowBytes = 144;
inline constexpr int32_t kNcTq4IdxKRowBytes = 80;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using hearth_kernels::dev_bf16_to_f32;
using hearth_kernels::dev_dot_mxfp4x8_fdot2;
using hearth_kernels::dev_f16_to_f32;
using hearth_kernels::dev_f32_to_bf16_rn;
using hearth_kernels::dev_f32_to_f16;
using hearth_kernels::dev_init_mxfp4_pair_lut;
using hearth_kernels::dev_mxfp4_half_scale;
using hearth_kernels::dev_pack_f4x2_to_fp16x2;
using hearth_kernels::dev_q8_gemv_b_start;
using hearth_kernels::dev_sdot16;

// Hardware 1-cycle v_perm_b32 exact OCP MXFP4 E2M1 (2x) pair -> packed IEEE-754 FP16x2!
// Every 2*E2M1 magnitude {0,1,2,3,4,6,8,12} has FP16 low byte 0x00 and high byte in
// {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}. Selector 0x0c emits literal 0x00. ZERO LDS!
__device__ __forceinline__ uint32_t nc_mxfp4_pair_to_fp16x2_perm(uint32_t n0, uint32_t n1) noexcept {
  const uint32_t sel = ((n0 & 7u) << 8u) | ((n1 & 7u) << 24u);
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

__device__ __forceinline__ uint64_t nc_ballot(bool pred) noexcept {
#if defined(__CUDACC__)
  return static_cast<uint64_t>(__ballot_sync(__activemask(), pred ? 1 : 0));
#else
  return static_cast<uint64_t>(__ballot(pred ? 1 : 0));
#endif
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

__device__ __forceinline__ bool nc_tree_allowed(
    int32_t t,
    int32_t seq_len,
    int32_t m,
    const uint32_t* ancestry_mask,
    int32_t tree_base_pos) noexcept {
  if (t < 0 || t >= seq_len) return false;
  if (ancestry_mask != nullptr && t >= tree_base_pos) {
    const int32_t ut = t - tree_base_pos;
    if (ut >= 32 || (((ancestry_mask[m] >> ut) & 1u) == 0u)) return false;
  }
  return true;
}

__device__ __forceinline__ void nc_init_mxfp4_i8pair_lut(
    uint16_t* sI8Pair, int32_t tid, int32_t nthreads) noexcept {
  static constexpr int8_t kI8_2x[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int32_t b = tid; b < 256; b += nthreads) {
    const uint16_t lo = static_cast<uint16_t>(static_cast<uint8_t>(kI8_2x[b & 15]));
    const uint16_t hi = static_cast<uint16_t>(static_cast<uint8_t>(kI8_2x[(b >> 4) & 15]));
    sI8Pair[b] = lo | static_cast<uint16_t>(hi << 8u);
  }
}

__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t nc_unpack_mxfp4x16_i8(
    uint4 w4, const uint16_t* sI8Pair) noexcept {
  auto lo_from_4bytes = [&](uint32_t u) __attribute__((always_inline)) -> int32_t {
    const uint32_t idx0 = (u & 0x0fu) | ((u >> 4u) & 0xf0u);
    const uint32_t idx1 = ((u >> 16u) & 0x0fu) | ((u >> 20u) & 0xf0u);
    const uint32_t p0 = static_cast<uint32_t>(sI8Pair[idx0]);
    const uint32_t p1 = static_cast<uint32_t>(sI8Pair[idx1]);
    return static_cast<int32_t>(p0 | (p1 << 16u));
  };
  return kps::keel::gpu_compat::i32_vec4_t{
      lo_from_4bytes(w4.x),
      lo_from_4bytes(w4.y),
      lo_from_4bytes(w4.z),
      lo_from_4bytes(w4.w)};
}

__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t nc_unpack_mxfp4x16_hi_i8(
    uint4 w4, const uint16_t* sI8Pair) noexcept {
  auto hi_from_4bytes = [&](uint32_t u) __attribute__((always_inline)) -> int32_t {
    const uint32_t idx0 = ((u >> 4u) & 0x0fu) | ((u >> 8u) & 0xf0u);
    const uint32_t idx1 = ((u >> 20u) & 0x0fu) | ((u >> 24u) & 0xf0u);
    const uint32_t p0 = static_cast<uint32_t>(sI8Pair[idx0]);
    const uint32_t p1 = static_cast<uint32_t>(sI8Pair[idx1]);
    return static_cast<int32_t>(p0 | (p1 << 16u));
  };
  return kps::keel::gpu_compat::i32_vec4_t{
      hi_from_4bytes(w4.x),
      hi_from_4bytes(w4.y),
      hi_from_4bytes(w4.z),
      hi_from_4bytes(w4.w)};
}

// Quantize a 128-element Wave32 vector (lane holds d = lane*4..lane*4+3) into
// TurboQuant FWHT-128 TQ4 (64 bytes packed nibbles + 1 FP16 alpha scale).
__device__ __forceinline__ void nc_tq4_quantize_128_wave(
    float4 u,
    int32_t lane,
    bool is_key,
    uint16_t* dst_lane_nibbles,
    uint16_t* dst_alpha,
    uint32_t fwht_salt = 0u) noexcept {
  kps::keel::tq_kv::dev_fwht128_wave32_contig(u, lane, /*inverse=*/false, fwht_salt);
  const float uu = u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
  const float uu_tot = nc_wave_sum(uu);
  const float rms = sqrtf(uu_tot * (1.0f / 128.0f));
  if (!(rms > 1e-12f)) {
    *dst_lane_nibbles = 0u;
    if (lane == 0) *dst_alpha = 0u;
    return;
  }
  const float inv_rms = 1.0f / rms;
  const uint32_t q0 = kps::keel::tq_kv::dev_tq4_quantize(u.x * inv_rms);
  const uint32_t q1 = kps::keel::tq_kv::dev_tq4_quantize(u.y * inv_rms);
  const uint32_t q2 = kps::keel::tq_kv::dev_tq4_quantize(u.z * inv_rms);
  const uint32_t q3 = kps::keel::tq_kv::dev_tq4_quantize(u.w * inv_rms);
  *dst_lane_nibbles = static_cast<uint16_t>(
      (q0 & 0xfu) | ((q1 & 0xfu) << 4u) | ((q2 & 0xfu) << 8u) | ((q3 & 0xfu) << 12u));
  const float c0 = kps::keel::tq_kv::dev_tq4_centroid(q0);
  const float c1 = kps::keel::tq_kv::dev_tq4_centroid(q1);
  const float c2 = kps::keel::tq_kv::dev_tq4_centroid(q2);
  const float c3 = kps::keel::tq_kv::dev_tq4_centroid(q3);
  const float uz_tot = nc_wave_sum(u.x * c0 + u.y * c1 + u.z * c2 + u.w * c3);
  const float zz_tot = nc_wave_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
  const float alpha = is_key ? ((uz_tot > 1e-12f) ? (uu_tot / uz_tot) : rms)
                             : ((zz_tot > 1e-12f) ? (uz_tot / zz_tot) : rms);
  if (lane == 0) *dst_alpha = dev_f32_to_f16(alpha);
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
    uint16_t* __restrict__ ssm_trace_bf16, // optional [M-1, n_heads, 64, 128] BF16 for zero-replay MTP rollback
    float* __restrict__ conv_trace,        // optional [M-1, 3, total_conv_dim] for zero-replay MTP rollback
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

    // Optional per-token BF16 trace dump for zero-replay MTP verify rollback (only m < M-1; m == M-1 is live state!).
    if (ssm_trace_bf16 && (m + 1 < M)) {
      uint16_t* st_dst = ssm_trace_bf16 + (static_cast<size_t>(m) * n_heads + h) * (kDv * kDk);
#pragma unroll
      for (int32_t r = 0; r < 8; ++r) {
        const int32_t v_idx = wave * 8 + r;
        const uint32_t b01 = static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][0])) |
                             (static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][1])) << 16u);
        const uint32_t b23 = static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][2])) |
                             (static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][3])) << 16u);
        *reinterpret_cast<uint2*>(st_dst + v_idx * kDk + lane * 4) = make_uint2(b01, b23);
      }
    }
    if (conv_trace && (m + 1 < M)) {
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
    float w_scale,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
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
    if (!nc_tree_allowed(t, max_t, m, ancestry_mask, tree_base_pos)) {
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
    int32_t M,
    const int32_t* __restrict__ stop_flag) {
  if (stop_flag != nullptr && *stop_flag != 0) return;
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
    int32_t topk,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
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
    if (!nc_tree_allowed(t, seq_len, m, ancestry_mask, tree_base_pos)) continue;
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
// 13. Zero-Spill High-Occupancy 4-Row/Wave 2x-Unrolled Reg-Perm MXFP4 MoE W1 -> Pre-Paired FP16!
// - 2 passes x 4 rows/wave = 8 rows/wave (32 rows/WG), ZERO sPair LDS, 2x K-unroll!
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

  __shared__ fp16_vec2_t sX[512];  // supports K <= 1024 (768 -> 384 pairs = 1.5 KiB)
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
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t n0 = wg_n + (pass * 4 + wave) * 4;
    if (n0 >= N) break;
    const bool has1 = (n0 + 1 < N);
    const bool has2 = (n0 + 2 < N);
    const bool has3 = (n0 + 3 < N);

    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(eqs) + static_cast<size_t>(n0) * row_q_u32;
    const uint32_t* q1 = has1 ? (q0 + row_q_u32) : q0;
    const uint32_t* q2 = has2 ? (q0 + 2u * row_q_u32) : q0;
    const uint32_t* q3 = has3 ? (q0 + 3u * row_q_u32) : q0;
    const uint8_t* s0 = esc + static_cast<size_t>(n0) * sc_row_stride;
    const uint8_t* s1 = has1 ? (s0 + sc_row_stride) : s0;
    const uint8_t* s2 = has2 ? (s0 + 2 * sc_row_stride) : s0;
    const uint8_t* s3 = has3 ? (s0 + 3 * sc_row_stride) : s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int32_t b = blk_l;
#pragma unroll 1
    for (; b + 8 < nblk; b += 16) {
      const int32_t xo_a = (b << 4) + (sub << 2);
      const int32_t xo_b = ((b + 8) << 4) + (sub << 2);
      fp16_vec2_t xpa[4], xpb[4];
      *reinterpret_cast<uint4*>(xpa) = *reinterpret_cast<const uint4*>(&sX[xo_a]);
      *reinterpret_cast<uint4*>(xpb) = *reinterpret_cast<const uint4*>(&sX[xo_b]);
      const int32_t qoa = (b << 2) + sub;
      const int32_t qob = ((b + 8) << 2) + sub;
      const uint32_t w0a = q0[qoa], w1a = q1[qoa], w2a = q2[qoa], w3a = q3[qoa];
      const uint32_t w0b = q0[qob], w1b = q1[qob], w2b = q2[qob], w3b = q3[qob];
      a0 = fmaf(dev_mxfp4_half_scale(s0[b]), nc_dot_mxfp4x8_reg_fdot2(w0a, xpa), a0);
      a1 = fmaf(dev_mxfp4_half_scale(s1[b]), nc_dot_mxfp4x8_reg_fdot2(w1a, xpa), a1);
      a2 = fmaf(dev_mxfp4_half_scale(s2[b]), nc_dot_mxfp4x8_reg_fdot2(w2a, xpa), a2);
      a3 = fmaf(dev_mxfp4_half_scale(s3[b]), nc_dot_mxfp4x8_reg_fdot2(w3a, xpa), a3);
      a0 = fmaf(dev_mxfp4_half_scale(s0[b + 8]), nc_dot_mxfp4x8_reg_fdot2(w0b, xpb), a0);
      a1 = fmaf(dev_mxfp4_half_scale(s1[b + 8]), nc_dot_mxfp4x8_reg_fdot2(w1b, xpb), a1);
      a2 = fmaf(dev_mxfp4_half_scale(s2[b + 8]), nc_dot_mxfp4x8_reg_fdot2(w2b, xpb), a2);
      a3 = fmaf(dev_mxfp4_half_scale(s3[b + 8]), nc_dot_mxfp4x8_reg_fdot2(w3b, xpb), a3);
    }
    for (; b < nblk; b += 8) {
      const int32_t xo = (b << 4) + (sub << 2);
      fp16_vec2_t xp[4];
      *reinterpret_cast<uint4*>(xp) = *reinterpret_cast<const uint4*>(&sX[xo]);
      const int32_t qo = (b << 2) + sub;
      const uint32_t w0 = q0[qo], w1 = q1[qo], w2 = q2[qo], w3 = q3[qo];
      a0 = fmaf(dev_mxfp4_half_scale(s0[b]), nc_dot_mxfp4x8_reg_fdot2(w0, xp), a0);
      a1 = fmaf(dev_mxfp4_half_scale(s1[b]), nc_dot_mxfp4x8_reg_fdot2(w1, xp), a1);
      a2 = fmaf(dev_mxfp4_half_scale(s2[b]), nc_dot_mxfp4x8_reg_fdot2(w2, xp), a2);
      a3 = fmaf(dev_mxfp4_half_scale(s3[b]), nc_dot_mxfp4x8_reg_fdot2(w3, xp), a3);
    }
    nc_wave_sum4(a0, a1, a2, a3);
    if (lane == 0) {
      dst[pair_idx(n0 + 0)] = dev_f32_to_f16(nc_clamped_relu2(a0, clamp_scale, inv_c));
      if (has1) dst[pair_idx(n0 + 1)] = dev_f32_to_f16(nc_clamped_relu2(a1, clamp_scale, inv_c));
      if (has2) dst[pair_idx(n0 + 2)] = dev_f32_to_f16(nc_clamped_relu2(a2, clamp_scale, inv_c));
      if (has3) dst[pair_idx(n0 + 3)] = dev_f32_to_f16(nc_clamped_relu2(a3, clamp_scale, inv_c));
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
  if (E > 512) return;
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
template <int32_t MTILE, bool SUPERTILE>
__device__ __forceinline__ void nc_q8_iu8_wmma_tile(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual,
    int32_t bn,
    int32_t bm) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tile_n = bn * 128;
  const int32_t tile_m = bm * MTILE;
  if (tile_n >= N || tile_m >= M) return;

  constexpr int32_t IM = (MTILE == 16) ? 1 : (MTILE == 48) ? 3 : 2;
  constexpr int32_t JN = (MTILE == 64) ? 2 : 1;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..7
  const int32_t lane = tid & 31;
  const int32_t wm = (MTILE == 64) ? ((wave >> 2) * 32) : 0;
  const int32_t wn = (MTILE == 64) ? ((wave & 3) * 32) : (wave * 16);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 5;

  // Full 128B cacheline/row (K_TILE=128 int8s = 4 Q8 blocks) + 16-block (32B sector) cached W_d!
  // LDS: 22.25 KiB (M16), 24.5 KiB (M32), 29.0 KiB (M64) -> 2 WG/CU, 0 bank conflicts, 0 spills.
  __shared__ uint4 sA[MTILE][8];
  __shared__ uint4 sB[128][8];
  __shared__ float sAd[MTILE][4];
  __shared__ uint16_t sBd[128][16];

  f32_vec8_t acc[IM][JN];
#pragma unroll
  for (int i = 0; i < IM; ++i) {
#pragma unroll
    for (int j = 0; j < JN; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t r0 = tid >> 3;         // 0..31
  const int32_t c8 = tid & 7;          // 0..7 (16B each = 128B contiguous cacheline/row!)
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t sub_b = c8 >> 1;       // 0..3
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + 32 + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 32 + r0;
  const int32_t gn2 = tile_n + 64 + r0;
  const int32_t gn3 = tile_n + 96 + r0;
  const int32_t ad_r = tid >> 2;       // 0..63
  const int32_t ad_sb = tid & 3;       // 0..3
  const int32_t bd_r = tid >> 1;       // 0..127
  const int32_t bd_h = tid & 1;        // 0..1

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
    if constexpr (MTILE == 16) {
      xa0 = (r0 < 16 && gm0 < M && in_k)
                ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm0) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
      xa1 = make_uint4(0u, 0u, 0u, 0u);
    } else {
      xa0 = (gm0 < M && in_k)
                ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm0) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (MTILE == 64) {
        xa1 = (gm1 < M && in_k)
                  ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm1) * K + k0)
                  : make_uint4(0u, 0u, 0u, 0u);
      } else if constexpr (MTILE == 48) {
        xa1 = (r0 < 16 && gm1 < M && in_k)
                  ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(gm1) * K + k0)
                  : make_uint4(0u, 0u, 0u, 0u);
      } else {
        xa1 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    wb0 = (gn0 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb1 = (gn1 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb2 = (gn2 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn2) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    wb3 = (gn3 < N && in_k) ? *reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(gn3) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    ad_v = (ad_r < MTILE && (tile_m + ad_r) < M && ad_sb < blk_cnt)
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

  uint4 xa0, xa1, wb0, wb1, wb2, wb3, wd_vec = make_uint4(0u, 0u, 0u, 0u);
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

    if constexpr (MTILE == 16) {
      if (r0 < 16) sA[r0][st_sw] = xa0;
    } else {
      sA[r0][st_sw] = xa0;
      if constexpr (MTILE == 64) {
        sA[32 + r0][st_sw] = xa1;
      } else if constexpr (MTILE == 48) {
        if (r0 < 16) sA[32 + r0][st_sw] = xa1;
      }
    }
    sB[r0][st_sw] = wb0;
    sB[32 + r0][st_sw] = wb1;
    sB[64 + r0][st_sw] = wb2;
    sB[96 + r0][st_sw] = wb3;
    if (ad_r < MTILE) sAd[ad_r][ad_sb] = ad_v;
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
      const i32_vec4_t b0_lo = to_i32x4(sB[wn + 0 + l16][c_lo]);
      const i32_vec4_t b0_hi = to_i32x4(sB[wn + 0 + l16][c_hi]);
      const float wd0 = dev_f16_to_f32(sBd[wn + 0 + l16][bd_base + sb]);
      i32_vec4_t b1_lo, b1_hi;
      float wd1 = 0.0f;
      if constexpr (JN == 2) {
        b1_lo = to_i32x4(sB[wn + 16 + l16][c_lo]);
        b1_hi = to_i32x4(sB[wn + 16 + l16][c_hi]);
        wd1 = dev_f16_to_f32(sBd[wn + 16 + l16][bd_base + sb]);
      }
#pragma unroll
      for (int32_t i = 0; i < IM; ++i) {
        const i32_vec4_t a_lo = to_i32x4(sA[wm + i * 16 + l16][c_lo]);
        const i32_vec4_t a_hi = to_i32x4(sA[wm + i * 16 + l16][c_hi]);
        i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b0_lo, z0, false);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b0_hi, z0, false);
        if constexpr (JN == 2) {
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b1_lo, z1, false);
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b1_hi, z1, false);
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const float xd = sAd[wm + i * 16 + k * 2 + lhi][sb];
            acc[i][0][k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[i][0][k]);
            acc[i][1][k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc[i][1][k]);
          }
        } else {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const float xd = sAd[wm + i * 16 + k * 2 + lhi][sb];
            acc[i][0][k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[i][0][k]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < IM; ++i) {
#pragma unroll
    for (int j = 0; j < JN; ++j) {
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

template <int32_t MTILE, bool SUPERTILE>
__device__ __forceinline__ void nc_q8_iu8_wmma_body(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) noexcept {
  int32_t bn = static_cast<int32_t>(blockIdx.x);
  int32_t bm = static_cast<int32_t>(blockIdx.y);
  if constexpr (SUPERTILE) {
    constexpr int32_t kGroupN = 18;
    const int32_t num_n_tiles = static_cast<int32_t>(gridDim.x);
    const int32_t num_m_tiles = static_cast<int32_t>(gridDim.y);
    if (num_m_tiles > 1) {
      const int32_t linear_id = bm * num_n_tiles + bn;
      const int32_t tiles_per_group = kGroupN * num_m_tiles;
      const int32_t group_id = linear_id / tiles_per_group;
      const int32_t in_group = linear_id - group_id * tiles_per_group;
      const int32_t group_width = min(kGroupN, num_n_tiles - group_id * kGroupN);
      bm = in_group / group_width;
      bn = group_id * kGroupN + (in_group - bm * group_width);
    }
  }
  nc_q8_iu8_wmma_tile<MTILE, SUPERTILE>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual, bn, bm);
}

// Shared dispatcher for fused up-to-6-way Q8_0 IU8 WMMA (128 N-cols/WG, reads X_qs/X_d cleanly per WG).
template <int32_t MTILE>
__device__ __forceinline__ void nc_q8_iu8_multi_wmma_dispatch(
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
    int32_t K) noexcept {
  if (M <= 0) return;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t g0 = (N0 + 127) >> 7;
  const int32_t g1 = (N1 + 127) >> 7;
  const int32_t g2 = (N2 + 127) >> 7;
  const int32_t g3 = (N3 + 127) >> 7;
  const int32_t g4 = (N4 + 127) >> 7;
  const int32_t g5 = (N5 + 127) >> 7;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  float* Y = nullptr;
  int32_t N = 0;
  int32_t bn = 0;
  int32_t off = 0;
  if (bx < off + g0) { Wq = W0_qs; Wd = W0_d; Y = Y0; N = N0; bn = bx - off; }
  else if (off += g0, bx < off + g1) { Wq = W1_qs; Wd = W1_d; Y = Y1; N = N1; bn = bx - off; }
  else if (off += g1, bx < off + g2) { Wq = W2_qs; Wd = W2_d; Y = Y2; N = N2; bn = bx - off; }
  else if (off += g2, bx < off + g3) { Wq = W3_qs; Wd = W3_d; Y = Y3; N = N3; bn = bx - off; }
  else if (off += g3, bx < off + g4) { Wq = W4_qs; Wd = W4_d; Y = Y4; N = N4; bn = bx - off; }
  else if (off += g4, bx < off + g5) { Wq = W5_qs; Wd = W5_d; Y = Y5; N = N5; bn = bx - off; }
  else { return; }

  nc_q8_iu8_wmma_tile<MTILE, false>(Wq, Wd, d_row_stride, X_qs, X_d, Y, M, N, K, 0, bn, bm);
}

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
  nc_q8_iu8_wmma_body<64, false>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_wmma48(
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
  if (M <= 0) return;
  nc_q8_iu8_wmma_body<48, false>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_wmma32(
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
  if (M <= 0) return;
  nc_q8_iu8_wmma_body<32, false>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_multi_wmma16(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride, const int8_t* __restrict__ X_qs, const float* __restrict__ X_d,
    int32_t M, int32_t K) {
  nc_q8_iu8_multi_wmma_dispatch<16>(
      W0_qs, W0_d, Y0, N0, W1_qs, W1_d, Y1, N1, W2_qs, W2_d, Y2, N2,
      W3_qs, W3_d, Y3, N3, W4_qs, W4_d, Y4, N4, W5_qs, W5_d, Y5, N5,
      d_row_stride, X_qs, X_d, M, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_multi_wmma32(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride, const int8_t* __restrict__ X_qs, const float* __restrict__ X_d,
    int32_t M, int32_t K) {
  nc_q8_iu8_multi_wmma_dispatch<32>(
      W0_qs, W0_d, Y0, N0, W1_qs, W1_d, Y1, N1, W2_qs, W2_d, Y2, N2,
      W3_qs, W3_d, Y3, N3, W4_qs, W4_d, Y4, N4, W5_qs, W5_d, Y5, N5,
      d_row_stride, X_qs, X_d, M, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_multi_wmma48(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride, const int8_t* __restrict__ X_qs, const float* __restrict__ X_d,
    int32_t M, int32_t K) {
  nc_q8_iu8_multi_wmma_dispatch<48>(
      W0_qs, W0_d, Y0, N0, W1_qs, W1_d, Y1, N1, W2_qs, W2_d, Y2, N2,
      W3_qs, W3_d, Y3, N3, W4_qs, W4_d, Y4, N4, W5_qs, W5_d, Y5, N5,
      d_row_stride, X_qs, X_d, M, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_multi_wmma64(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride, const int8_t* __restrict__ X_qs, const float* __restrict__ X_d,
    int32_t M, int32_t K) {
  nc_q8_iu8_multi_wmma_dispatch<64>(
      W0_qs, W0_d, Y0, N0, W1_qs, W1_d, Y1, N1, W2_qs, W2_d, Y2, N2,
      W3_qs, W3_d, Y3, N3, W4_qs, W4_d, Y4, N4, W5_qs, W5_d, Y5, N5,
      d_row_stride, X_qs, X_d, M, K);
}

// ---------------------------------------------------------------------------
// 23B. High-Occupancy 32-N-col Hardware INT8 WMMA 16x32 SOA Q8_0 GEMM (M = 5..16)!
// - Block: 64 (2 Wave32s x 16 N-cols = 32 N-cols/WG), 7.25 KiB LDS, __launch_bounds__(64, 6), 0 spills.
// - 4x more WGs vs 128-N WMMA16 -> saturates all 40 CUs even on small N=1024/1536/3072 projections.
// - has_hi_m = (tile_m + 8 < M) skips xa1 loads and upper-8 scale FMAs cleanly for M=5..8!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void nc_q8_iu8_wmma16_32n_tile(
    const uint8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual,
    int32_t bn,
    int32_t bm) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tile_n = bn * 32;
  const int32_t tile_m = bm * 16;
  if (M <= 0 || tile_n >= N || tile_m >= M) return;

  const bool has_hi_m = (tile_m + 8 < M);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..1
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 5;

  // LDS: 2048 + 4096 + 256 + 1024 = 7424 B (7.25 KiB <= 7.375 KiB) -> 6+ WGs/CU, 0 bank conflicts!
  __shared__ uint4 sA[16][8];
  __shared__ uint4 sB[32][8];
  __shared__ float sAd[16][4];
  __shared__ uint16_t sBd[32][16];

  f32_vec8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t r0 = tid >> 3;         // 0..7
  const int32_t c8 = tid & 7;          // 0..7 (16B each = 128B contiguous cacheline/row!)
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t sub_b = c8 >> 1;       // 0..3
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + 8 + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 8 + r0;
  const int32_t gn2 = tile_n + 16 + r0;
  const int32_t gn3 = tile_n + 24 + r0;
  const int32_t ad_r = tid >> 2;       // 0..15
  const int32_t ad_sb = tid & 3;       // 0..3
  const int32_t bd_r = tid >> 1;       // 0..31
  const int32_t bd_h = tid & 1;        // 0..1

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
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t out_m = tile_m + k * 2 + lhi;
    if (out_m < M) {
      const size_t idx = static_cast<size_t>(out_m) * N + out_n;
      const float v = acc[k];
      Y[idx] = add_residual ? (Y[idx] + v) : v;
    }
  }
  if (has_hi_m) {
#pragma unroll
    for (int32_t k = 4; k < 8; ++k) {
      const int32_t out_m = tile_m + k * 2 + lhi;
      if (out_m < M) {
        const size_t idx = static_cast<size_t>(out_m) * N + out_n;
        const float v = acc[k];
        Y[idx] = add_residual ? (Y[idx] + v) : v;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(64, 6) k_nc_q8_iu8_wmma16_32n(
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
  nc_q8_iu8_wmma16_32n_tile(
      W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual,
      static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y));
}

extern "C" __global__ void __launch_bounds__(64, 6) k_nc_q8_iu8_multi_wmma16_32n(
    const uint8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_d, float* __restrict__ Y0, int32_t N0,
    const uint8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_d, float* __restrict__ Y1, int32_t N1,
    const uint8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_d, float* __restrict__ Y2, int32_t N2,
    const uint8_t* __restrict__ W3_qs, const uint16_t* __restrict__ W3_d, float* __restrict__ Y3, int32_t N3,
    const uint8_t* __restrict__ W4_qs, const uint16_t* __restrict__ W4_d, float* __restrict__ Y4, int32_t N4,
    const uint8_t* __restrict__ W5_qs, const uint16_t* __restrict__ W5_d, float* __restrict__ Y5, int32_t N5,
    int32_t d_row_stride, const int8_t* __restrict__ X_qs, const float* __restrict__ X_d,
    int32_t M, int32_t K) {
  if (M <= 0) return;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t g0 = (N0 + 31) >> 5;
  const int32_t g1 = (N1 + 31) >> 5;
  const int32_t g2 = (N2 + 31) >> 5;
  const int32_t g3 = (N3 + 31) >> 5;
  const int32_t g4 = (N4 + 31) >> 5;
  const int32_t g5 = (N5 + 31) >> 5;

  const uint8_t* Wq = nullptr;
  const uint16_t* Wd = nullptr;
  float* Y = nullptr;
  int32_t N = 0;
  int32_t bn = 0;
  int32_t off = 0;
  if (bx < off + g0) { Wq = W0_qs; Wd = W0_d; Y = Y0; N = N0; bn = bx - off; }
  else if (off += g0, bx < off + g1) { Wq = W1_qs; Wd = W1_d; Y = Y1; N = N1; bn = bx - off; }
  else if (off += g1, bx < off + g2) { Wq = W2_qs; Wd = W2_d; Y = Y2; N = N2; bn = bx - off; }
  else if (off += g2, bx < off + g3) { Wq = W3_qs; Wd = W3_d; Y = Y3; N = N3; bn = bx - off; }
  else if (off += g3, bx < off + g4) { Wq = W4_qs; Wd = W4_d; Y = Y4; N = N4; bn = bx - off; }
  else if (off += g4, bx < off + g5) { Wq = W5_qs; Wd = W5_d; Y = Y5; N = N5; bn = bx - off; }
  else { return; }

  nc_q8_iu8_wmma16_32n_tile(Wq, Wd, d_row_stride, X_qs, X_d, Y, M, N, K, 0, bn, bm);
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
    int32_t topk,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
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
        if (!nc_tree_allowed(t, seq_len, m, ancestry_mask, tree_base_pos)) t = -1;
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
  const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);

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

// 25B. Vectorized 2-Rows-Per-Wave SOA Q8_0 x Q8_1 GEMV for M=5..8 (SoloSpec draft & tree verify).
// Reuses every W weight load across M<=8 inputs & every X load across 2 rows + CU b_start stagger!
// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
extern "C" __global__ void __launch_bounds__(128) k_nc_q8_gemv_m8(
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

  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto step_m8 = [&](int32_t b) __attribute__((always_inline)) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = wq0[idx16];
    const uint4 q1 = has1 ? wq1[idx16] : q0;
    const float d0 = dev_f16_to_f32(wd0[b]);
    const float d1 = has1 ? dev_f16_to_f32(wd1[b]) : 0.0f;
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const uint4 xv = reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(m) * K)[idx16];
        const float xs = X_d[static_cast<size_t>(m) * nblk + b];
        a0[m] = fmaf(d0 * xs, static_cast<float>(dev_sdot16(q0, xv)), a0[m]);
        if (has1) a1[m] = fmaf(d1 * xs, static_cast<float>(dev_sdot16(q1, xv)), a1[m]);
      }
    }
  };
#pragma unroll 1
  for (int32_t b = b_start + blk_off; b < nblk; b += 16) step_m8(b);
#pragma unroll 1
  for (int32_t b = blk_off; b < b_start; b += 16) step_m8(b);
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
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
  const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);

  if (M == 1) {
    const uint4* xq = reinterpret_cast<const uint4*>(X_qs);
    float a0 = 0.0f, a1 = 0.0f;
    auto step_m1 = [&](int32_t b) __attribute__((always_inline)) {
      const int32_t idx16 = (b << 1) + half;
      const uint4 q0 = wq0[idx16];
      const uint4 q1 = wq1[idx16];
      const uint4 xv = xq[idx16];
      const float xs = X_d[b];
      const float d0 = dev_f16_to_f32(wd0[b]) * xs;
      const float d1 = dev_f16_to_f32(wd1[b]) * xs;
      a0 = fmaf(d0, static_cast<float>(dev_sdot16(q0, xv)), a0);
      a1 = fmaf(d1, static_cast<float>(dev_sdot16(q1, xv)), a1);
    };
#pragma unroll 1
    for (int32_t b = b_start + blk_off; b < nblk; b += 16) step_m1(b);
#pragma unroll 1
    for (int32_t b = blk_off; b < b_start; b += 16) step_m1(b);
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
        Y[static_cast<size_t>(m) * N_out + n0] = s0;
        if (has1) Y[static_cast<size_t>(m) * N_out + n0 + 1] = s1;
      }
    }
  }
}

// 26B. Fused Multi-Projection Q8_0 GEMV for M=5..8 (2 rows/wave + CU b_start stagger).
// Grid: (ceil(total_N / 8), 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_nc_q8_multi_proj_m8(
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
  const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto step_m8 = [&](int32_t b) __attribute__((always_inline)) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = wq0[idx16];
    const uint4 q1 = has1 ? wq1[idx16] : q0;
    const float d0 = dev_f16_to_f32(wd0[b]);
    const float d1 = has1 ? dev_f16_to_f32(wd1[b]) : 0.0f;
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const uint4 xv = reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(m) * K)[idx16];
        const float xs = X_d[static_cast<size_t>(m) * nblk + b];
        a0[m] = fmaf(d0 * xs, static_cast<float>(dev_sdot16(q0, xv)), a0[m]);
        if (has1) a1[m] = fmaf(d1 * xs, static_cast<float>(dev_sdot16(q1, xv)), a1[m]);
      }
    }
  };
#pragma unroll 1
  for (int32_t b = b_start + blk_off; b < nblk; b += 16) step_m8(b);
#pragma unroll 1
  for (int32_t b = blk_off; b < b_start; b += 16) step_m8(b);
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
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

// Shared single-row GDP update keeping S[8][4] in registers so single-step and
// multi-token speculative verify share one exact implementation.
__device__ __forceinline__ void nc_gdp_step_row_in_regs(
    float S[8][4],
    float* __restrict__ conv_state,
    const float* __restrict__ Q_in,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ gate_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t row,
    int32_t h,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps,
    float* __restrict__ s_q,
    float s_k[kNcGdpMaxHouseholder][128],
    float s_v[kNcGdpMaxHouseholder][64],
    float* __restrict__ s_og,
    float* __restrict__ s_norm_ss) {
  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  const int32_t q_ch = h * kDk + tid;
  if (tid < kDk) {
    const float xq = Q_in[static_cast<size_t>(row) * q_dim + q_ch];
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
      const float xk = K_in[static_cast<size_t>(row) * k_dim + k_off];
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
      const float xv = V_in[static_cast<size_t>(row) * v_dim + v_off];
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
  float log_g = a_h * nc_softplus(decay_in[static_cast<size_t>(row) * n_heads + h] + bias_h);
  if (has_decay_min && log_g < decay_min) log_g = decay_min;
  const float g_decay = expf(log_g);
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) S[r][j] *= g_decay;
  }

  for (int32_t u = 0; u < num_householder; ++u) {
    const float beta_u = nc_sigmoid(beta_in[static_cast<size_t>(row) * (num_householder * n_heads) + u * n_heads + h]);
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
      const size_t gb = static_cast<size_t>(row) * (n_heads * kDv) + h * kDv + wave * 8 + r0;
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
    out[static_cast<size_t>(row) * (n_heads * kDv) + ch] = val;
    if (out_qs || out_bf16) {
      const int32_t blk = h * 2 + wave;
      const int32_t nblk_out = n_heads * 2;
      nc_quant_block32(val, lane,
                       out_qs ? (out_qs + static_cast<size_t>(row) * (n_heads * kDv) + (blk << 5)) : nullptr,
                       out_qd ? (out_qd + static_cast<size_t>(row) * nblk_out + blk) : nullptr,
                       out_bf16 ? (out_bf16 + static_cast<size_t>(row) * (n_heads * kDv) + (blk << 5)) : nullptr);
    }
  }
}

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
    uint16_t* __restrict__ out_bf16,      // optional [B, n_heads * 64]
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

  nc_gdp_step_row_in_regs(
      S, conv_state, Q_in, K_in, V_in, decay_in, beta_in, gate_in,
      conv_w, ssm_a, dt_bias, o_norm_w, out, out_qs, out_qd, out_bf16,
      b, h, tid, wave, lane, n_heads, num_householder, has_decay_min, decay_min, rms_eps,
      s_q, s_k, s_v, s_og, s_norm_ss);

#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    *reinterpret_cast<float4*>(sh_base + v_idx * kDk + lane * 4) =
        make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// 31A2. Batched multi-slot W-token speculative verify GDP step (grid=(n_heads=24, B, 1), block=256).
// Keeps S[8][4] in registers across w=0..W-1, writes snapshots w=0..W-2 to trace_conv/trace_ssm,
// and commits w=W-1 to live conv_state/ssm_state.
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_step_slots_verify(
    const float* __restrict__ Q_in,       // [B * W, n_heads * 128]
    const float* __restrict__ K_in,       // [B * W, H * n_heads * 128]
    const float* __restrict__ V_in,       // [B * W, H * n_heads * 64]
    const float* __restrict__ decay_in,   // [B * W, n_heads]
    const float* __restrict__ beta_in,    // [B * W, H * n_heads]
    const float* __restrict__ gate_in,    // [B * W, n_heads * 64]
    const float* __restrict__ conv_w,     // [total_conv_dim, 4] F32
    const float* __restrict__ ssm_a,      // [n_heads]
    const float* __restrict__ dt_bias,    // [n_heads] (nullable)
    const float* __restrict__ o_norm_w,   // [n_heads * 64]
    const uint64_t* __restrict__ conv_ptrs, // [B] device pointers to layer conv_state
    const uint64_t* __restrict__ ssm_ptrs,  // [B] device pointers to layer ssm_state
    float* __restrict__ trace_conv,       // [B, W - 1, 3 * total_conv]
    uint16_t* __restrict__ trace_ssm,     // [B, W - 1, n_heads * 64 * 128] BF16 snapshots (live state stays FP32!)
    float* __restrict__ out,              // [B * W, n_heads * 64]
    int8_t* __restrict__ out_qs,          // optional [B * W, n_heads * 64]
    float* __restrict__ out_qd,           // optional [B * W, n_heads * 2]
    uint16_t* __restrict__ out_bf16,      // optional [B * W, n_heads * 64]
    int32_t B,
    int32_t W,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || b >= B || W < 1) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;
  const size_t ssm_layer_elems = static_cast<size_t>(n_heads) * (kDv * kDk);
  const size_t conv_layer_elems = 3u * static_cast<size_t>(total_conv);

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

  const int32_t wm1 = W - 1;
  for (int32_t w = 0; w < W; ++w) {
    const int32_t row = b * W + w;
    nc_gdp_step_row_in_regs(
        S, conv_state, Q_in, K_in, V_in, decay_in, beta_in, gate_in,
        conv_w, ssm_a, dt_bias, o_norm_w, out, out_qs, out_qd, out_bf16,
        row, h, tid, wave, lane, n_heads, num_householder, has_decay_min, decay_min, rms_eps,
        s_q, s_k, s_v, s_og, s_norm_ss);

    if (w < wm1) {
      const size_t snap_idx = static_cast<size_t>(b) * static_cast<size_t>(wm1) + static_cast<size_t>(w);
      if (trace_ssm) {
        uint16_t* ts_base = trace_ssm + snap_idx * ssm_layer_elems + static_cast<size_t>(h) * (kDv * kDk);
#pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
          const int32_t v_idx = wave * 8 + r;
          const uint32_t b01 = static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][0])) |
                               (static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][1])) << 16u);
          const uint32_t b23 = static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][2])) |
                               (static_cast<uint32_t>(dev_f32_to_bf16_rn(S[r][3])) << 16u);
          *reinterpret_cast<uint2*>(ts_base + v_idx * kDk + lane * 4) = make_uint2(b01, b23);
        }
      }
      if (trace_conv) {
        float* tc = trace_conv + snap_idx * conv_layer_elems;
        if (tid < kDk) {
          const int32_t q_ch = h * kDk + tid;
          tc[0 * total_conv + q_ch] = conv_state[0 * total_conv + q_ch];
          tc[1 * total_conv + q_ch] = conv_state[1 * total_conv + q_ch];
          tc[2 * total_conv + q_ch] = conv_state[2 * total_conv + q_ch];
          for (int32_t u = 0; u < num_householder; ++u) {
            const int32_t c_ch = q_dim + (u * n_heads + h) * kDk + tid;
            tc[0 * total_conv + c_ch] = conv_state[0 * total_conv + c_ch];
            tc[1 * total_conv + c_ch] = conv_state[1 * total_conv + c_ch];
            tc[2 * total_conv + c_ch] = conv_state[2 * total_conv + c_ch];
          }
        } else if (tid < 128 + kDv) {
          const int32_t vi = tid - 128;
          for (int32_t u = 0; u < num_householder; ++u) {
            const int32_t c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
            tc[0 * total_conv + c_ch] = conv_state[0 * total_conv + c_ch];
            tc[1 * total_conv + c_ch] = conv_state[1 * total_conv + c_ch];
            tc[2 * total_conv + c_ch] = conv_state[2 * total_conv + c_ch];
          }
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t v_idx = wave * 8 + r;
    *reinterpret_cast<float4*>(sh_base + v_idx * kDk + lane * 4) =
        make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// 31A3. One-launch GDP trace rollback for all layers & rejected slots (grid=(n_heads, B, n_gdp_layers), block=256).
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_restore_slots_trace(
    const uint64_t* __restrict__ conv_ptrs, // [n_gdp_layers, ns_stride]
    const uint64_t* __restrict__ ssm_ptrs,  // [n_gdp_layers, ns_stride]
    const float* __restrict__ trace_conv,   // [n_gdp_layers, B, W - 1, 3 * total_conv]
    const uint16_t* __restrict__ trace_ssm, // [n_gdp_layers, B, W - 1, n_heads * 64 * 128] BF16 snapshots
    const int32_t* __restrict__ keep_arr,   // [B]
    int32_t B,
    int32_t ns_stride,
    int32_t W,
    int32_t n_heads,
    int32_t total_conv) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t g = static_cast<int32_t>(blockIdx.z);
  if (h >= n_heads || b >= B || W < 2) return;
  const int32_t keep = keep_arr[b];
  if (keep < 1 || keep >= W) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wm1 = W - 1;
  const size_t snap_global = (static_cast<size_t>(g) * static_cast<size_t>(B) + static_cast<size_t>(b)) *
                                 static_cast<size_t>(wm1) +
                             static_cast<size_t>(keep - 1);
  constexpr int32_t kHeadElems = 64 * 128;
  const size_t ssm_layer_elems = static_cast<size_t>(n_heads) * static_cast<size_t>(kHeadElems);
  const uint2* src_s = reinterpret_cast<const uint2*>(
      trace_ssm + snap_global * ssm_layer_elems + static_cast<size_t>(h) * static_cast<size_t>(kHeadElems));
  float4* dst_s = reinterpret_cast<float4*>(
      reinterpret_cast<float*>(ssm_ptrs[static_cast<size_t>(g) * static_cast<size_t>(ns_stride) + static_cast<size_t>(b)]) +
      static_cast<size_t>(h) * static_cast<size_t>(kHeadElems));
  for (int32_t i = tid; i < kHeadElems / 4; i += 256) {
    const uint2 p2 = src_s[i];
    dst_s[i] = make_float4(
        dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u)));
  }
  if (h == 0) {
    const int32_t conv_elems = 3 * total_conv;
    const float* src_c = trace_conv + snap_global * static_cast<size_t>(conv_elems);
    float* dst_c = reinterpret_cast<float*>(
        conv_ptrs[static_cast<size_t>(g) * static_cast<size_t>(ns_stride) + static_cast<size_t>(b)]);
    for (int32_t i = tid; i < conv_elems; i += 256) {
      dst_c[i] = src_c[i];
    }
  }
}

// 31A4. One-launch solo BF16 GDP trace rollback across all GDP layers (replaces 64 copy packets!).
// Grid: (n_heads, 1, n_gdp_layers), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_restore_solo_bf16_trace(
    float* __restrict__ conv_dst_base,          // [n_gdp_layers, 3 * total_conv]
    float* __restrict__ ssm_dst_base,           // [n_gdp_layers, n_heads * 64 * 128]
    const float* __restrict__ trace_conv_base,  // [n_gdp_layers, trace_slots, 3 * total_conv]
    const uint16_t* __restrict__ trace_ssm_bf16,// [n_gdp_layers, trace_slots, n_heads * 64 * 128]
    int32_t keep_idx,
    int32_t trace_slots,
    int32_t n_heads,
    int32_t total_conv) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t g = static_cast<int32_t>(blockIdx.z);
  if (h >= n_heads || keep_idx < 0 || keep_idx >= trace_slots) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr int32_t kHeadElems = 64 * 128;
  const size_t ssm_layer_elems = static_cast<size_t>(n_heads) * static_cast<size_t>(kHeadElems);
  const size_t snap_global = static_cast<size_t>(g) * static_cast<size_t>(trace_slots) +
                             static_cast<size_t>(keep_idx);
  const uint2* src_s = reinterpret_cast<const uint2*>(
      trace_ssm_bf16 + snap_global * ssm_layer_elems + static_cast<size_t>(h) * static_cast<size_t>(kHeadElems));
  float4* dst_s = reinterpret_cast<float4*>(
      ssm_dst_base + static_cast<size_t>(g) * ssm_layer_elems +
      static_cast<size_t>(h) * static_cast<size_t>(kHeadElems));
  for (int32_t i = tid; i < kHeadElems / 4; i += 256) {
    const uint2 p2 = src_s[i];
    dst_s[i] = make_float4(
        dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu)),
        dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u)));
  }
  if (h == 0) {
    const int32_t conv_elems = 3 * total_conv;
    const float* src_c = trace_conv_base + snap_global * static_cast<size_t>(conv_elems);
    float* dst_c = conv_dst_base + static_cast<size_t>(g) * static_cast<size_t>(conv_elems);
    for (int32_t i = tid; i < conv_elems; i += 256) {
      dst_c[i] = src_c[i];
    }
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
  // Separate mean and variance wave scratch avoids an intra-WG LDS WAR race
  // when waves with tid >= K skip the variance loop and overwrite sw[wave]
  // before active waves finish summing mean.
  __shared__ float sw_mean[8];
  __shared__ float sw_var[8];
  float sum = 0.0f;
  for (int32_t i = tid; i < K; i += 256) sum += xr[i];
  sum = nc_wave_sum(sum);
  if (lane == 0) sw_mean[wave] = sum;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t ww = 0; ww < 8; ++ww) tot += sw_mean[ww];
  const float mean = tot / static_cast<float>(K);
  float var = 0.0f;
  for (int32_t i = tid; i < K; i += 256) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  var = nc_wave_sum(var);
  if (lane == 0) sw_var[wave] = var;
  __syncthreads();
  tot = 0.0f;
  for (int32_t ww = 0; ww < 8; ++ww) tot += sw_var[ww];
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
    float w_scale,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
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
      if (!nc_tree_allowed(t, max_t, m0 + lr, ancestry_mask, tree_base_pos)) {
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
    const uint64_t m_gt = nc_ballot(is_gt);
    const uint64_t m_eq = nc_ballot(is_eq);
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

// ===========================================================================
// 32. R1: TurboQuant FWHT-128 TQ4 KV Cache Kernels (Pure NoPE, Zero RoPE)
//
// Packed row geometry:
//   - K / V row (head_dim=256 = 2x128 sub-blocks): 144 B/row
//       [0..63]: sb0 nibbles | [64..127]: sb1 nibbles | [128..129]: f16 alpha0 | [130..131]: f16 alpha1 | [132..143]: pad
//   - idx_k row (head_dim=128 = 1x128 sub-block): 80 B/row
//       [0..63]: sb0 nibbles | [64..65]: f16 alpha0 (is_key=true) | [66..79]: pad
// ===========================================================================

// 32A. Pre-rotate MQA-256 Q [M, n_heads, 256] (2x128 FWHT). Grid: (n_heads, M, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) k_nc_q_fwht256(
    const float* __restrict__ Q_in,
    float* __restrict__ Q_out,
    int32_t M,
    int32_t n_heads,
    int32_t inverse) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sb = tid >> 5;   // 0..1
  const int32_t lane = tid & 31; // 0..31 -> 4 elems
  const size_t off = (static_cast<size_t>(m) * n_heads + h) * 256u + sb * 128u + lane * 4u;
  float4 v = *reinterpret_cast<const float4*>(Q_in + off);
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      v, lane, inverse != 0, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
  *reinterpret_cast<float4*>(Q_out + off) = v;
}

// 32B. Pre-rotate DSA Indexer Q [M, n_idx_heads, 128] (1x128 FWHT). Grid: (M, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_nc_q_idx_fwht128(
    const float* __restrict__ Q_idx_in,
    float* __restrict__ Q_idx_out,
    int32_t M,
    int32_t n_idx_heads) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  for (int32_t h = wave; h < n_idx_heads; h += 4) {
    const size_t off = (static_cast<size_t>(m) * n_idx_heads + h) * 128u + lane * 4u;
    float4 v = *reinterpret_cast<const float4*>(Q_idx_in + off);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
    *reinterpret_cast<float4*>(Q_idx_out + off) = v;
  }
}

// 32C. Write K, V [M, 256] -> TQ4 cache (144 B/row). Grid: (M, 1, 1), Block: 128 (4 waves).
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_kv_write_tq4(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    uint8_t* __restrict__ K_cache,
    uint8_t* __restrict__ V_cache,
    int32_t pos_start,
    int32_t M,
    const int32_t* __restrict__ stop_flag) {
  if (stop_flag != nullptr && *stop_flag != 0) return;
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0=K0, 1=K1, 2=V0, 3=V1
  const int32_t lane = tid & 31;
  const bool is_key = (wave < 2);
  const int32_t sb = wave & 1;
  const float* src = (is_key ? K_in : V_in) + static_cast<size_t>(m) * 256u + sb * 128 + lane * 4;
  uint8_t* dst = (is_key ? K_cache : V_cache) + static_cast<size_t>(pos_start + m) * kNcTq4KvRowBytes;
  const float4 u = *reinterpret_cast<const float4*>(src);
  nc_tq4_quantize_128_wave(
      u, lane, is_key,
      reinterpret_cast<uint16_t*>(dst + sb * 64) + lane,
      reinterpret_cast<uint16_t*>(dst + 128) + sb,
      sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
}

// 32D. Multi-slot MQA-256 K/V -> TQ4 cache write. Grid: (B, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_kv_write_slots_tq4(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ pos_arr,
    int32_t B) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const bool is_key = (wave < 2);
  const int32_t sb = wave & 1;
  const float* src = (is_key ? K_in : V_in) + static_cast<size_t>(b) * 256u + sb * 128 + lane * 4;
  uint8_t* base = reinterpret_cast<uint8_t*>(is_key ? k_ptrs[b] : v_ptrs[b]);
  uint8_t* dst = base + static_cast<size_t>(pos_arr[b]) * kNcTq4KvRowBytes;
  const float4 u = *reinterpret_cast<const float4*>(src);
  nc_tq4_quantize_128_wave(
      u, lane, is_key,
      reinterpret_cast<uint16_t*>(dst + sb * 64) + lane,
      reinterpret_cast<uint16_t*>(dst + 128) + sb,
      sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
}

// 32E. Fused DSA indexer K LayerNorm (dim=128) + FWHT-128 TQ4 write (80 B/row). Grid: (M, 1, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) k_nc_idx_k_ln_write_tq4(
    const float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b_vec,
    uint8_t* __restrict__ K_idx_cache,
    int32_t pos_start,
    int32_t M,
    int32_t K,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d4 = lane * 4;
  const float4 xv = (d4 < K) ? *reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + d4)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float mean = nc_wave_sum(xv.x + xv.y + xv.z + xv.w) / static_cast<float>(K);
  const float dx = xv.x - mean, dy = xv.y - mean, dz = xv.z - mean, dw = xv.w - mean;
  const float var = nc_wave_sum(dx * dx + dy * dy + dz * dz + dw * dw) / static_cast<float>(K);
  const float inv = rsqrtf(var + eps);
  const float4 wv = *reinterpret_cast<const float4*>(w + d4);
  const float4 bv = b_vec ? *reinterpret_cast<const float4*>(b_vec + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 y4 = make_float4(
      fmaf(dx * inv, wv.x, bv.x),
      fmaf(dy * inv, wv.y, bv.y),
      fmaf(dz * inv, wv.z, bv.z),
      fmaf(dw * inv, wv.w, bv.w));
  uint8_t* dst = K_idx_cache + static_cast<size_t>(pos_start + m) * kNcTq4IdxKRowBytes;
  nc_tq4_quantize_128_wave(
      y4, lane, /*is_key=*/true,
      reinterpret_cast<uint16_t*>(dst) + lane,
      reinterpret_cast<uint16_t*>(dst + 64));
}

// 32F. Multi-slot DSA indexer K LayerNorm (dim=128) + FWHT-128 TQ4 write. Grid: (B, 1, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32) k_nc_idx_k_write_slots_tq4(
    const float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b_vec,
    const uint64_t* __restrict__ idx_k_ptrs,
    const int32_t* __restrict__ pos_arr,
    int32_t B,
    int32_t K,
    float eps) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d4 = lane * 4;
  const float4 xv = (d4 < K) ? *reinterpret_cast<const float4*>(X + static_cast<size_t>(b) * K + d4)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float mean = nc_wave_sum(xv.x + xv.y + xv.z + xv.w) / static_cast<float>(K);
  const float dx = xv.x - mean, dy = xv.y - mean, dz = xv.z - mean, dw = xv.w - mean;
  const float var = nc_wave_sum(dx * dx + dy * dy + dz * dz + dw * dw) / static_cast<float>(K);
  const float inv = rsqrtf(var + eps);
  const float4 wv = *reinterpret_cast<const float4*>(w + d4);
  const float4 bv = b_vec ? *reinterpret_cast<const float4*>(b_vec + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 y4 = make_float4(
      fmaf(dx * inv, wv.x, bv.x),
      fmaf(dy * inv, wv.y, bv.y),
      fmaf(dz * inv, wv.z, bv.z),
      fmaf(dw * inv, wv.w, bv.w));
  uint8_t* dst = reinterpret_cast<uint8_t*>(idx_k_ptrs[b]) +
                 static_cast<size_t>(pos_arr[b]) * kNcTq4IdxKRowBytes;
  nc_tq4_quantize_128_wave(
      y4, lane, /*is_key=*/true,
      reinterpret_cast<uint16_t*>(dst) + lane,
      reinterpret_cast<uint16_t*>(dst + 64));
}

// 32G. TQ4 DSA 4-Head Lightning Indexer Scoring (pre-rotated Q_idx_rot).
// Grid: (ceil(max_kv / 64), M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores_tq4(
    const float* __restrict__ Q_idx_rot,   // [M, 4, 128]
    const float* __restrict__ W_idx,       // [M, 4]
    const uint8_t* __restrict__ K_cache,   // [max_ctx, 80B] TQ4
    float* __restrict__ scores_out,        // [M, kv_stride]
    int32_t M,
    int32_t pos_start,
    int32_t kv_stride,
    float w_scale,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t max_t = pos_start + m + 1;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  __shared__ float sq[4][128];
  __shared__ float sw[4];
  if (tid < 4) sw[tid] = W_idx[m * 4 + tid] * w_scale;
  for (int32_t i = tid; i < 512; i += 256) {
    sq[i >> 7][i & 127] = Q_idx_rot[static_cast<size_t>(m) * 512u + i];
  }
  __syncthreads();

  const int32_t t_base = static_cast<int32_t>(blockIdx.x) * 64;
  for (int32_t off = wave; off < 64; off += 8) {
    const int32_t t = t_base + off;
    if (t >= kv_stride) break;
    if (!nc_tree_allowed(t, max_t, m, ancestry_mask, tree_base_pos)) {
      if (lane == 0) scores_out[static_cast<size_t>(m) * kv_stride + t] = -1e30f;
      continue;
    }
    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4IdxKRowBytes;
    const uint16_t nib4 = reinterpret_cast<const uint16_t*>(krow)[lane];
    const float alpha = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + 64));
    const float4 kv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(nib4, lut_reg, alpha);
    float total = 0.0f;
#pragma unroll
    for (int32_t h = 0; h < 4; ++h) {
      float d = fmaf(sq[h][lane * 4 + 0], kv.x,
                fmaf(sq[h][lane * 4 + 1], kv.y,
                fmaf(sq[h][lane * 4 + 2], kv.z, sq[h][lane * 4 + 3] * kv.w)));
      d = nc_wave_sum(d);
      total = fmaf(sw[h], fmaxf(0.0f, d), total);
    }
    if (lane == 0) scores_out[static_cast<size_t>(m) * kv_stride + t] = total;
  }
}

// 32H. Tiled 16-Query-Row FP16-fdot2 TQ4 DSA Indexer Scorer. Grid: (n_groups, ceil(M/16), 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores_tile_tq4(
    const float* __restrict__ Q_idx_rot,   // [M, 4, 128]
    const float* __restrict__ W_idx,       // [M, 4]
    const uint8_t* __restrict__ K_cache,   // [max_ctx, 80B] TQ4
    float* __restrict__ scores_out,        // [M, kv_stride]
    int32_t M,
    int32_t pos_start,
    int32_t kv_stride,
    float w_scale,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec2_t;

  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t bm = min(16, M - m0);
  if (bm <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  __shared__ fp16_vec2_t sq[16][4][64];  // 16 KiB LDS
  __shared__ float sw[16][4];
  if (tid < bm * 4) {
    const int32_t lr = tid >> 2;
    const int32_t h = tid & 3;
    sw[lr][h] = W_idx[(m0 + lr) * 4 + h] * w_scale;
  }
  const int32_t total_pairs = bm * 256;
  for (int32_t i = tid; i < total_pairs; i += 256) {
    const int32_t lr = i >> 8;
    const int32_t rem2 = i & 255;
    const float2 q2 = *reinterpret_cast<const float2*>(
        Q_idx_rot + static_cast<size_t>(m0 + lr) * 512u + rem2 * 2);
    sq[lr][rem2 >> 6][rem2 & 63] =
        fp16_vec2_t{static_cast<fp16_t>(q2.x), static_cast<fp16_t>(q2.y)};
  }
  __syncthreads();

  const int32_t max_kv = min(kv_stride, pos_start + m0 + bm);
  const int32_t stride_t = static_cast<int32_t>(gridDim.x) * 8;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * 8 + wave; t < max_kv; t += stride_t) {
    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4IdxKRowBytes;
    const uint16_t nib4 = reinterpret_cast<const uint16_t*>(krow)[lane];
    const float alpha = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + 64));
    const float4 kf = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(nib4, lut_reg, alpha);
    const fp16_vec2_t kv0{static_cast<fp16_t>(kf.x), static_cast<fp16_t>(kf.y)};
    const fp16_vec2_t kv1{static_cast<fp16_t>(kf.z), static_cast<fp16_t>(kf.w)};
    for (int32_t lr = 0; lr < bm; ++lr) {
      const int32_t max_t = pos_start + m0 + lr + 1;
      if (!nc_tree_allowed(t, max_t, m0 + lr, ancestry_mask, tree_base_pos)) {
        if (lane == 0) scores_out[static_cast<size_t>(m0 + lr) * kv_stride + t] = -1e30f;
        continue;
      }
      float total = 0.0f;
#pragma unroll
      for (int32_t h = 0; h < 4; ++h) {
        const fp16_vec2_t qv0 = sq[lr][h][lane * 2 + 0];
        const fp16_vec2_t qv1 = sq[lr][h][lane * 2 + 1];
        float d = __builtin_amdgcn_fdot2(qv0, kv0, 0.0f, false);
        d = __builtin_amdgcn_fdot2(qv1, kv1, d, false);
        d = nc_wave_sum(d);
        total = fmaf(sw[lr][h], fmaxf(0.0f, d), total);
      }
      if (lane == 0) scores_out[static_cast<size_t>(m0 + lr) * kv_stride + t] = total;
    }
  }
}

// 32I. Multi-slot TQ4 DSA Indexer Scorer. Grid: (n_groups, n_sparse, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_dsa_indexer_scores_slots_tq4(
    const float* __restrict__ Q_idx_rot,       // [B, 4, 128]
    const float* __restrict__ W_idx,           // [B, 4]
    const uint64_t* __restrict__ idx_k_ptrs,   // [B]
    const int32_t* __restrict__ pos_arr,       // [B]
    const int32_t* __restrict__ sparse_slots,  // [n_sparse]
    float* __restrict__ scores_out,            // [n_sparse, kv_stride]
    int32_t n_sparse,
    int32_t kv_stride,
    float w_scale) {
  const int32_t sr = static_cast<int32_t>(blockIdx.y);
  if (sr >= n_sparse) return;
  const int32_t b = sparse_slots[sr];
  const int32_t seq_len = pos_arr[b] + 1;
  const uint8_t* K_cache = reinterpret_cast<const uint8_t*>(idx_k_ptrs[b]);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  __shared__ float sq[4][128];
  __shared__ float sw[4];
  if (tid < 4) sw[tid] = W_idx[b * 4 + tid] * w_scale;
  for (int32_t i = tid; i < 512; i += 256) {
    sq[i >> 7][i & 127] = Q_idx_rot[static_cast<size_t>(b) * 512u + i];
  }
  __syncthreads();

  const int32_t stride_t = static_cast<int32_t>(gridDim.x) * 8;
  float* out_row = scores_out + static_cast<size_t>(sr) * kv_stride;
  for (int32_t t = static_cast<int32_t>(blockIdx.x) * 8 + wave; t < seq_len; t += stride_t) {
    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4IdxKRowBytes;
    const uint16_t nib4 = reinterpret_cast<const uint16_t*>(krow)[lane];
    const float alpha = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + 64));
    const float4 kv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(nib4, lut_reg, alpha);
    float total = 0.0f;
#pragma unroll
    for (int32_t h = 0; h < 4; ++h) {
      float d = fmaf(sq[h][lane * 4 + 0], kv.x,
                fmaf(sq[h][lane * 4 + 1], kv.y,
                fmaf(sq[h][lane * 4 + 2], kv.z, sq[h][lane * 4 + 3] * kv.w)));
      d = nc_wave_sum(d);
      total = fmaf(sw[h], fmaxf(0.0f, d), total);
    }
    if (lane == 0) out_row[t] = total;
  }
}

// 32J. Zero-Upcode Sparse/Causal TQ4 MQA-256 Attention (pre-rotated Q_rot, inverse FWHT once on O!).
// Grid: (n_heads=16, M, 1), Block: 64 (Wave 0 = sb0 0..127, Wave 1 = sb1 128..255; lane=32 -> 4 elems).
extern "C" __global__ void __launch_bounds__(64) k_nc_sparse_mqa256_attn_tq4(
    const float* __restrict__ Q_rot,      // [M, n_heads * 256]
    const uint8_t* __restrict__ K_cache,  // [max_ctx, 144B] TQ4
    const uint8_t* __restrict__ V_cache,  // [max_ctx, 144B] TQ4
    const int32_t* __restrict__ topk_idx, // optional [M, topk]
    float* __restrict__ out,              // [M, n_heads * 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sb = tid >> 5;   // 0..1
  const int32_t lane = tid & 31; // 0..31 -> 4 elems
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  const int32_t seq_len = pos_start + m + 1;
  const bool use_sparse = (topk_idx != nullptr && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;

  const size_t q_off = (static_cast<size_t>(m) * n_heads + h) * 256u + sb * 128u + lane * 4u;
  const float4 q_raw = *reinterpret_cast<const float4*>(Q_rot + q_off);
  const float4 qv = make_float4(
      q_raw.x * 0.0625f, q_raw.y * 0.0625f, q_raw.z * 0.0625f, q_raw.w * 0.0625f);

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  __shared__ float s_dot[2];

  for (int32_t i = 0; i < n_attend; ++i) {
    const int32_t t = use_sparse ? idx_row[i] : i;
    if (!nc_tree_allowed(t, seq_len, m, ancestry_mask, tree_base_pos)) continue;

    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t knib = reinterpret_cast<const uint16_t*>(krow + sb * 64)[lane];
    const float kalpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(krow + 128)[sb]);
    const float4 kv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(knib, lut_reg, kalpha);
    const float wdot = nc_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    if (lane == 0) s_dot[sb] = wdot;
    __syncthreads();

    const float score = s_dot[0] + s_dot[1];
    const float new_max = fmaxf(run_max, score);
    const float alpha = expf(run_max - new_max);
    const float p = expf(score - new_max);

    const uint8_t* vrow = V_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t vnib = reinterpret_cast<const uint16_t*>(vrow + sb * 64)[lane];
    const float valpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(vrow + 128)[sb]);
    const float4 vv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(vnib, lut_reg, valpha);
    acc_o.x = fmaf(p, vv.x, acc_o.x * alpha);
    acc_o.y = fmaf(p, vv.y, acc_o.y * alpha);
    acc_o.z = fmaf(p, vv.z, acc_o.z * alpha);
    acc_o.w = fmaf(p, vv.w, acc_o.w * alpha);
    run_sum = fmaf(run_sum, alpha, p);
    run_max = new_max;
    __syncthreads();
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  acc_o.x *= inv_sum;
  acc_o.y *= inv_sum;
  acc_o.z *= inv_sum;
  acc_o.w *= inv_sum;
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      acc_o, lane, /*inverse=*/true, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
  *reinterpret_cast<float4*>(out + q_off) = acc_o;
}

// Shared helper: 128 threads (4 waves) unpack up to 16 FP16 or TQ4 KV rows into sKV[16][264].
__device__ __forceinline__ void nc_load_fp16_sKV_128(
    kps::keel::gpu_compat::fp16_t sKV[16][264],
    const uint16_t* __restrict__ cache,
    const int32_t sT[16],
    int32_t tid) noexcept {
  const int32_t kv_r = tid >> 3;        // 0..15
  const int32_t kv_d = (tid & 7) << 5;  // 0,32..224
  const int32_t t = sT[kv_r];
  uint4* dst = reinterpret_cast<uint4*>(&sKV[kv_r][kv_d]);
  if (t >= 0) {
    const uint4* src = reinterpret_cast<const uint4*>(cache + static_cast<size_t>(t) * 256u + kv_d);
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
  } else {
    dst[0] = make_uint4(0u, 0u, 0u, 0u);
    dst[1] = make_uint4(0u, 0u, 0u, 0u);
    dst[2] = make_uint4(0u, 0u, 0u, 0u);
    dst[3] = make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void nc_tq4_unpack_sKV_128(
    kps::keel::gpu_compat::fp16_t sKV[16][264],
    const uint8_t* __restrict__ cache,
    const int32_t sT[16],
    int32_t wave,
    int32_t lane,
    float lut_reg) noexcept {
  const int32_t sb = lane >> 4;    // 0 (cols 0..127) or 1 (cols 128..255)
  const int32_t c16 = lane & 15;   // 16 chunks of 8 elems per sub-block
#pragma unroll
  for (int32_t pass = 0; pass < 4; ++pass) {
    const int32_t r = pass * 4 + wave;
    const int32_t t = sT[r];
    if (t >= 0) {
      const uint8_t* row = cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
      const uint32_t pack8 = reinterpret_cast<const uint32_t*>(row + sb * 64)[c16];
      const float alpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(row + 128)[sb]);
      *reinterpret_cast<uint4*>(&sKV[r][lane * 8]) =
          kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pack8, lut_reg, alpha);
    } else {
      *reinterpret_cast<uint4*>(&sKV[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Shared helper: 128-thread (4-wave) 16-head WMMA tile update on sKV[16][264].
// Note: requires sS[4][16][16], sP[16][16], sMax[16], sSum[16], sAlpha[16], sT[16].
__device__ __forceinline__ void nc_mqa256_wmma_qkt_softmax_128(
    const kps::keel::gpu_compat::fp16_vec16_t qf[4],
    const kps::keel::gpu_compat::fp16_t sKV[16][264],
    const int32_t sT[16],
    float sS[4][16][16],
    kps::keel::gpu_compat::fp16_t sP[16][16],
    float sMax[16],
    float sSum[16],
    float sAlpha[16],
    int32_t tid,
    int32_t wave,
    int32_t l16,
    int32_t lhi) noexcept {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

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
    uint32_t vmask = 0u;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      if (sT[j] >= 0) {
        const float v = sS[0][h][j] + sS[1][h][j] + sS[2][h][j] + sS[3][h][j];
        sc[j] = v;
        tmax = fmaxf(tmax, v);
        vmask |= (1u << j);
      } else {
        sc[j] = 0.0f;
      }
    }
    if (vmask != 0u) {
      const float old_m = sMax[h];
      const float new_m = fmaxf(old_m, tmax);
      const float al = expf(old_m - new_m);
      float psum = 0.0f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const float p = ((vmask >> j) & 1u) ? expf(sc[j] - new_m) : 0.0f;
        sP[h][j] = static_cast<fp16_t>(p);
        psum += p;
      }
      sMax[h] = new_m;
      sSum[h] = fmaf(sSum[h], al, psum);
      sAlpha[h] = al;
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) sP[h][j] = static_cast<fp16_t>(0.0f);
      sAlpha[h] = 1.0f;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void nc_mqa256_wmma_pv_128(
    kps::keel::gpu_compat::f32_vec8_t o_acc[4],
    const kps::keel::gpu_compat::fp16_t sKV[16][264],
    const kps::keel::gpu_compat::fp16_t sP[16][16],
    const float sAlpha[16],
    int32_t wave,
    int32_t l16,
    int32_t lhi) noexcept {
  using kps::keel::gpu_compat::fp16_vec16_t;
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
}

// Write 128-thread WMMA o_acc to global [out_row_base + h, 256], applying optional inverse FWHT via LDS!
__device__ __forceinline__ void nc_mqa256_wmma_finalize_128(
    const kps::keel::gpu_compat::f32_vec8_t o_acc[4],
    const float sSum[16],
    float* __restrict__ out_row_ptr,  // [n_heads, 256]
    int32_t n_heads,
    bool apply_inv_fwht,
    bool normalize_by_sum,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float sO_sb[16][128]) noexcept {
  float invs[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float sm = sSum[k * 2 + lhi];
    invs[k] = normalize_by_sum ? ((sm > 0.0f) ? (1.0f / sm) : 0.0f) : 1.0f;
  }
  if (!apply_inv_fwht) {
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t h = k * 2 + lhi;
        if (h < n_heads) out_row_ptr[static_cast<size_t>(h) * 256u + d_col] = o_acc[db][k] * invs[k];
      }
    }
    return;
  }
  // Sub-block 0 (waves 0..1 -> D 0..127) and sub-block 1 (waves 2..3 -> D 128..255)
  const int32_t sb = wave >> 1;
  const int32_t ws = wave & 1;
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_sb = ws * 64 + db * 16 + l16;
    if (sb == 0) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t h = k * 2 + lhi;
        if (h < n_heads) sO_sb[h][d_sb] = o_acc[db][k] * invs[k];
      }
    }
  }
  __syncthreads();
  for (int32_t h = wave; h < n_heads; h += 4) {
    float4 o4 = *reinterpret_cast<const float4*>(&sO_sb[h][lane * 4]);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(o4, lane, /*inverse=*/true);
    *reinterpret_cast<float4*>(out_row_ptr + static_cast<size_t>(h) * 256u + lane * 4u) = o4;
  }
  __syncthreads();
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_sb = ws * 64 + db * 16 + l16;
    if (sb == 1) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t h = k * 2 + lhi;
        if (h < n_heads) sO_sb[h][d_sb] = o_acc[db][k] * invs[k];
      }
    }
  }
  __syncthreads();
  for (int32_t h = wave; h < n_heads; h += 4) {
    float4 o4 = *reinterpret_cast<const float4*>(&sO_sb[h][lane * 4]);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        o4, lane, /*inverse=*/true, kps::keel::tq_kv::kFwhtSb1Salt);
    *reinterpret_cast<float4*>(out_row_ptr + static_cast<size_t>(h) * 256u + 128u + lane * 4u) = o4;
  }
}

// 32K. Multi-slot Wave32 TQ4 WMMA MQA-256 FlashAttention. Grid: (B, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_slots_wmma_tq4(
    const float* __restrict__ Q_rot,          // [B, 16 * 256]
    const uint64_t* __restrict__ k_ptrs,      // [B] -> uint8_t* TQ4 (144 B/row)
    const uint64_t* __restrict__ v_ptrs,      // [B] -> uint8_t* TQ4 (144 B/row)
    const int32_t* __restrict__ pos_arr,      // [B]
    const int32_t* __restrict__ topk_idx,     // [B, topk] (nullable)
    const int32_t* __restrict__ topk_row_arr, // [B]
    float* __restrict__ out,                  // [B, 16 * 256]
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
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  const uint8_t* K_cache = reinterpret_cast<const uint8_t*>(k_ptrs[m]);
  const uint8_t* V_cache = reinterpret_cast<const uint8_t*>(v_ptrs[m]);
  const int32_t seq_len = pos_arr[m] + 1;
  const int32_t trow = (topk_idx && topk_row_arr) ? topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(trow) * topk) : nullptr;

  fp16_vec16_t qf[4];
  const float* qh = (l16 < n_heads)
                        ? (Q_rot + (static_cast<size_t>(m) * n_heads + l16) * 256u + wave * 64)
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

  __shared__ union {
    struct {
      fp16_t sKV[16][264];
      float sS[4][16][16];
    } tile;
    float sO_sb[16][128];
  } smem;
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

    nc_tq4_unpack_sKV_128(smem.tile.sKV, K_cache, sT, wave, lane, lut_reg);
    __syncthreads();

    nc_mqa256_wmma_qkt_softmax_128(
        qf, smem.tile.sKV, sT, smem.tile.sS, sP, sMax, sSum, sAlpha, tid, wave, l16, lhi);

    nc_tq4_unpack_sKV_128(smem.tile.sKV, V_cache, sT, wave, lane, lut_reg);
    __syncthreads();

    nc_mqa256_wmma_pv_128(o_acc, smem.tile.sKV, sP, sAlpha, wave, l16, lhi);
    __syncthreads();
  }

  nc_mqa256_wmma_finalize_128(
      o_acc, sSum, out + static_cast<size_t>(m) * n_heads * 256u,
      n_heads, /*apply_inv_fwht=*/true, /*normalize_by_sum=*/true,
      wave, lane, l16, lhi, smem.sO_sb);
}

// 32L. Exact FP32 multi-slot MQA-256 TQ4 decode/MTP attention for small batch B <= 4
// (matches solo k_nc_sparse_mqa256_attn_tq4 to < 1e-5 while launching n_heads * B WGs across 40 CUs).
// Grid: (n_heads=16, B, 1), Block: 64 (Wave 0 = sb0 0..127, Wave 1 = sb1 128..255; lane=32 -> 4 elems).
extern "C" __global__ void __launch_bounds__(64) k_nc_mqa256_slots_attn_tq4(
    const float* __restrict__ Q_rot,          // [B, n_heads * 256]
    const uint64_t* __restrict__ k_ptrs,      // [B] -> uint8_t* TQ4 (144 B/row)
    const uint64_t* __restrict__ v_ptrs,      // [B] -> uint8_t* TQ4 (144 B/row)
    const int32_t* __restrict__ pos_arr,      // [B]
    const int32_t* __restrict__ topk_idx,     // [B, topk] (nullable)
    const int32_t* __restrict__ topk_row_arr, // [B]
    float* __restrict__ out,                  // [B, n_heads * 256]
    int32_t B,
    int32_t n_heads,
    int32_t topk) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sb = tid >> 5;   // 0..1
  const int32_t lane = tid & 31; // 0..31 -> 4 elems
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  const uint8_t* K_cache = reinterpret_cast<const uint8_t*>(k_ptrs[m]);
  const uint8_t* V_cache = reinterpret_cast<const uint8_t*>(v_ptrs[m]);
  const int32_t seq_len = pos_arr[m] + 1;
  const int32_t trow = (topk_idx && topk_row_arr) ? topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(trow) * topk) : nullptr;

  const size_t q_off = (static_cast<size_t>(m) * n_heads + h) * 256u + sb * 128u + lane * 4u;
  const float4 q_raw = *reinterpret_cast<const float4*>(Q_rot + q_off);
  const float4 qv = make_float4(
      q_raw.x * 0.0625f, q_raw.y * 0.0625f, q_raw.z * 0.0625f, q_raw.w * 0.0625f);

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  __shared__ float s_dot[2];

  for (int32_t i = 0; i < n_attend; ++i) {
    const int32_t t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= seq_len) continue;

    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t knib = reinterpret_cast<const uint16_t*>(krow + sb * 64)[lane];
    const float kalpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(krow + 128)[sb]);
    const float4 kv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(knib, lut_reg, kalpha);
    const float wdot = nc_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    if (lane == 0) s_dot[sb] = wdot;
    __syncthreads();

    const float score = s_dot[0] + s_dot[1];
    const float new_max = fmaxf(run_max, score);
    const float alpha = expf(run_max - new_max);
    const float p = expf(score - new_max);

    const uint8_t* vrow = V_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t vnib = reinterpret_cast<const uint16_t*>(vrow + sb * 64)[lane];
    const float valpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(vrow + 128)[sb]);
    const float4 vv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(vnib, lut_reg, valpha);
    acc_o.x = fmaf(p, vv.x, acc_o.x * alpha);
    acc_o.y = fmaf(p, vv.y, acc_o.y * alpha);
    acc_o.z = fmaf(p, vv.z, acc_o.z * alpha);
    acc_o.w = fmaf(p, vv.w, acc_o.w * alpha);
    run_sum = fmaf(run_sum, alpha, p);
    run_max = new_max;
    __syncthreads();
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  acc_o.x *= inv_sum;
  acc_o.y *= inv_sum;
  acc_o.z *= inv_sum;
  acc_o.w *= inv_sum;
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      acc_o, lane, /*inverse=*/true, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
  *reinterpret_cast<float4*>(out + q_off) = acc_o;
}

// ===========================================================================
// 33. R2: SoloSpec Engine & Tree-Verify Kernels
// ===========================================================================

// Shared helper for tree-step (parent_idx != nullptr) and read-only draft block (parent_idx == nullptr).
// Neither mutates root conv_state / ssm_state!
__device__ __forceinline__ void nc_gdp_ro_or_tree_impl(
    const float* __restrict__ Q_in,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ gate_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ conv_state,
    const float* __restrict__ ssm_state,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ ssm_trace,
    float* __restrict__ conv_trace,
    int32_t M,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) noexcept {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  if (h >= n_heads) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  constexpr int32_t kDk = 128;
  constexpr int32_t kDv = 64;
  const int32_t q_dim = n_heads * kDk;
  const int32_t k_dim = num_householder * n_heads * kDk;
  const int32_t v_dim = num_householder * n_heads * kDv;
  const int32_t total_conv = q_dim + k_dim + v_dim;

  float S[8][4];
  __shared__ float s_ch[3][896];
  __shared__ float s_q[kDk];
  __shared__ float s_k[kNcGdpMaxHouseholder][kDk];
  __shared__ float s_v[kNcGdpMaxHouseholder][kDv];
  __shared__ float s_og[kDv];
  __shared__ float s_norm_ss[8];
  __shared__ float s_ab[2];
  __shared__ uint64_t s_tr_ptrs[4];
  if (tid == 0) {
    s_ab[0] = ssm_a[h];
    s_ab[1] = dt_bias ? dt_bias[h] : 0.0f;
    s_tr_ptrs[0] = reinterpret_cast<uint64_t>(ssm_state);
    s_tr_ptrs[1] = reinterpret_cast<uint64_t>(conv_state);
    s_tr_ptrs[2] = reinterpret_cast<uint64_t>(ssm_trace);
    s_tr_ptrs[3] = reinterpret_cast<uint64_t>(conv_trace);
  }
  __syncthreads();

  const int32_t q_ch = h * kDk + tid;
  const int32_t v_base_lds = kDk + num_householder * kDk;

  auto load_state_from = [&](int32_t trace_idx) __attribute__((always_inline)) {
    const float* s_base = reinterpret_cast<const float*>(s_tr_ptrs[trace_idx < 0 ? 0 : 2]);
    const float* c_base = reinterpret_cast<const float*>(s_tr_ptrs[trace_idx < 0 ? 1 : 3]);
    const float* s_src = (trace_idx < 0)
                             ? (s_base + static_cast<size_t>(h) * (kDv * kDk))
                             : (s_base + (static_cast<size_t>(trace_idx) * n_heads + h) * (kDv * kDk));
    const float* c_src = (trace_idx < 0)
                             ? c_base
                             : (c_base + static_cast<size_t>(trace_idx) * (3u * total_conv));
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t v_idx = wave * 8 + r;
      const float4 v4 = *reinterpret_cast<const float4*>(s_src + v_idx * kDk + lane * 4);
      S[r][0] = v4.x;
      S[r][1] = v4.y;
      S[r][2] = v4.z;
      S[r][3] = v4.w;
    }
    if (tid < kDk) {
      s_ch[0][tid] = c_src[0 * total_conv + q_ch];
      s_ch[1][tid] = c_src[1 * total_conv + q_ch];
      s_ch[2][tid] = c_src[2 * total_conv + q_ch];
      for (int32_t u = 0; u < num_householder; ++u) {
        const int32_t c_ch = q_dim + (u * n_heads + h) * kDk + tid;
        const int32_t lc = kDk + u * kDk + tid;
        s_ch[0][lc] = c_src[0 * total_conv + c_ch];
        s_ch[1][lc] = c_src[1 * total_conv + c_ch];
        s_ch[2][lc] = c_src[2 * total_conv + c_ch];
      }
    } else if (tid < 128 + kDv) {
      const int32_t vi = tid - 128;
      for (int32_t u = 0; u < num_householder; ++u) {
        const int32_t c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
        const int32_t lc = v_base_lds + u * kDv + vi;
        s_ch[0][lc] = c_src[0 * total_conv + c_ch];
        s_ch[1][lc] = c_src[1 * total_conv + c_ch];
        s_ch[2][lc] = c_src[2 * total_conv + c_ch];
      }
    }
  };

  load_state_from(-1);
  __syncthreads();

  const float q_scale = rsqrtf(static_cast<float>(kDk));
  const float o_nw = (tid < kDv) ? o_norm_w[h * kDv + tid] : 0.0f;

  for (int32_t m = 0; m < M; ++m) {
    if (parent_idx != nullptr && m > 0) {
      const int32_t p = parent_idx[m];
      if (p != m - 1) {
        load_state_from(p);
        __syncthreads();
      }
    }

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

    float log_g = s_ab[0] * nc_softplus(decay_in[static_cast<size_t>(m) * n_heads + h] + s_ab[1]);
    if (has_decay_min && log_g < decay_min) log_g = decay_min;
    const float g_decay = expf(log_g);
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) S[r][j] *= g_decay;
    }

    for (int32_t u = 0; u < num_householder; ++u) {
      const float beta_u = nc_sigmoid(
          beta_in[static_cast<size_t>(m) * (num_householder * n_heads) + u * n_heads + h]);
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

    if (s_tr_ptrs[2] != 0ull) {
      float* st_dst = reinterpret_cast<float*>(s_tr_ptrs[2]) +
                      (static_cast<size_t>(m) * n_heads + h) * (kDv * kDk);
#pragma unroll
      for (int32_t r = 0; r < 8; ++r) {
        const int32_t v_idx = wave * 8 + r;
        *reinterpret_cast<float4*>(st_dst + v_idx * kDk + lane * 4) =
            make_float4(S[r][0], S[r][1], S[r][2], S[r][3]);
      }
    }
    if (s_tr_ptrs[3] != 0ull) {
      float* ct_dst = reinterpret_cast<float*>(s_tr_ptrs[3]) +
                      static_cast<size_t>(m) * (3u * total_conv);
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
}

// 33A. Topological tree-verify GDP step (preserves root conv_state/ssm_state, writes trace[0..M-1]).
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_tree_step(
    const float* __restrict__ Q_in,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ gate_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ conv_state,
    const float* __restrict__ ssm_state,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ ssm_trace,
    float* __restrict__ conv_trace,
    int32_t M,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) {
  nc_gdp_ro_or_tree_impl(
      Q_in, K_in, V_in, decay_in, beta_in, gate_in, conv_w, ssm_a, dt_bias, o_norm_w,
      conv_state, ssm_state, parent_idx, out, out_qs, out_qd, out_bf16, ssm_trace, conv_trace,
      M, n_heads, num_householder, has_decay_min, decay_min, rms_eps);
}

// 33B. Read-only causal GDP block recurrence for SoloSpec drafting (never mutates slot state).
extern "C" __global__ void __launch_bounds__(256) k_nc_gdp_draft_block(
    const float* __restrict__ Q_in,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ gate_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ conv_state,
    const float* __restrict__ ssm_state,
    float* __restrict__ out,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t n_heads,
    int32_t num_householder,
    int32_t has_decay_min,
    float decay_min,
    float rms_eps) {
  nc_gdp_ro_or_tree_impl(
      Q_in, K_in, V_in, decay_in, beta_in, gate_in, conv_w, ssm_a, dt_bias, o_norm_w,
      conv_state, ssm_state, nullptr, out, out_qs, out_qd, out_bf16, nullptr, nullptr,
      M, n_heads, num_householder, has_decay_min, decay_min, rms_eps);
}

// 33C. Low-rank LoRA residual add: Y[M, N] += ((X[M, K] @ A[r, K]^T) @ B[N, r]^T) * scale.
// Grid: (ceil(N / 256), M, 1), Block: 256 (supports arbitrary rank via 32-rank chunks).
extern "C" __global__ void __launch_bounds__(256) k_nc_lora_add(
    const float* __restrict__ X,
    const float* __restrict__ A,  // [rank, K] row-major
    const float* __restrict__ B,  // [N, rank] row-major
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t rank,
    float scale) {
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* xm = X + static_cast<size_t>(m) * K;
  __shared__ float s_tmp[32];
  float add_acc = 0.0f;

  for (int32_t r0 = 0; r0 < rank; r0 += 32) {
    const int32_t r_cnt = min(32, rank - r0);
    const int32_t rb = r0 + wave * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (rb < rank) {
      const float* A0 = A + static_cast<size_t>(rb + 0) * K;
      const float* A1 = (rb + 1 < rank) ? (A0 + K) : nullptr;
      const float* A2 = (rb + 2 < rank) ? (A0 + 2u * K) : nullptr;
      const float* A3 = (rb + 3 < rank) ? (A0 + 3u * K) : nullptr;
      for (int32_t k = lane; k < K; k += 32) {
        const float xv = xm[k];
        a0 = fmaf(xv, A0[k], a0);
        if (A1) a1 = fmaf(xv, A1[k], a1);
        if (A2) a2 = fmaf(xv, A2[k], a2);
        if (A3) a3 = fmaf(xv, A3[k], a3);
      }
      nc_wave_sum4(a0, a1, a2, a3);
      if (lane == 0) {
        const int32_t lr = wave * 4;
        if (lr + 0 < r_cnt) s_tmp[lr + 0] = a0 * scale;
        if (lr + 1 < r_cnt) s_tmp[lr + 1] = a1 * scale;
        if (lr + 2 < r_cnt) s_tmp[lr + 2] = a2 * scale;
        if (lr + 3 < r_cnt) s_tmp[lr + 3] = a3 * scale;
      }
    }
    __syncthreads();
    if (n < N) {
      const float* bn = B + static_cast<size_t>(n) * rank + r0;
      for (int32_t j = 0; j < r_cnt; ++j) {
        add_acc = fmaf(s_tmp[j], bn[j], add_acc);
      }
    }
    __syncthreads();
  }

  if (n < N) Y[static_cast<size_t>(m) * N + n] += add_acc;
}

// 33C-2step. Split-phase LoRA residual add for low-M blocks (M <= 16, rank <= 128, 4-aligned K/rank):
// Phase 1 reads A[rank, K] ONCE with coalesced float4 loads into tmp[M, rank].
// Grid: (rank, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_lora_down(
    const float* __restrict__ X,   // [M, K]
    const float* __restrict__ A,   // [rank, K] row-major
    float* __restrict__ tmp,       // [M, rank]
    int32_t M,
    int32_t K,
    int32_t rank,
    float scale) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rank || M <= 0 || M > 16) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;

  const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<size_t>(r) * K);
  const int32_t nk4 = K >> 2;
  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t k4 = tid; k4 < nk4; k4 += 256) {
    const float4 av = a4[k4];
#pragma unroll
    for (int32_t m = 0; m < 16; ++m) {
      if (m < M) {
        const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K)[k4];
        acc[m] = fmaf(av.x, xv.x, acc[m]);
        acc[m] = fmaf(av.y, xv.y, acc[m]);
        acc[m] = fmaf(av.z, xv.z, acc[m]);
        acc[m] = fmaf(av.w, xv.w, acc[m]);
      }
    }
  }

  __shared__ float s_w[8][16];
#pragma unroll
  for (int32_t m = 0; m < 16; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) s_w[wave][m] = v;
    }
  }
  __syncthreads();

  if (tid < M) {
    float tot = 0.0f;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) tot += s_w[w][tid];
    tmp[static_cast<size_t>(tid) * rank + r] = tot * scale;
  }
}

// Phase 2 reads B[N, rank] with 256B coalesced float4 loads across half-waves (16 rows/WG).
// Grid: (ceil(N / 16), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_lora_up(
    const float* __restrict__ tmp,  // [M, rank]
    const float* __restrict__ B,    // [N, rank] row-major
    float* __restrict__ Y,          // [M, N]
    int32_t M,
    int32_t N,
    int32_t rank) {
  if (M <= 0 || M > 16 || rank <= 0 || rank > 128) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ float s_tmp[16][132];
  const int32_t total = M * rank;
  for (int32_t idx = tid; idx < total; idx += 256) {
    s_tmp[idx / rank][idx % rank] = tmp[idx];
  }
  __syncthreads();

  const int32_t n = static_cast<int32_t>(blockIdx.x) * 16 + wave * 2 + lhi;
  if (n >= N) return;

  const float4* br = reinterpret_cast<const float4*>(B + static_cast<size_t>(n) * rank);
  const int32_t nr4 = rank >> 2;
  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t r4 = l16; r4 < nr4; r4 += 16) {
    const float4 bv = br[r4];
    const int32_t rb = r4 << 2;
#pragma unroll
    for (int32_t m = 0; m < 16; ++m) {
      if (m < M) {
        acc[m] = fmaf(s_tmp[m][rb + 0], bv.x, acc[m]);
        acc[m] = fmaf(s_tmp[m][rb + 1], bv.y, acc[m]);
        acc[m] = fmaf(s_tmp[m][rb + 2], bv.z, acc[m]);
        acc[m] = fmaf(s_tmp[m][rb + 3], bv.w, acc[m]);
      }
    }
  }

#pragma unroll
  for (int32_t m = 0; m < 16; ++m) {
    if (m < M) {
      float v = acc[m];
      v += __shfl_xor(v, 8, 32);
      v += __shfl_xor(v, 4, 32);
      v += __shfl_xor(v, 2, 32);
      v += __shfl_xor(v, 1, 32);
      if (l16 == 0) Y[static_cast<size_t>(m) * N + n] += v;
    }
  }
}

// 33D. Read-only prefix + bidirectional live-block MQA-256 Attention (FP16 prefix).
// Grid: (n_heads=16, B, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_draft_bidir(
    const float* __restrict__ Q_in,       // [B, n_heads * 256]
    const uint16_t* __restrict__ K_cache, // [max_ctx, 256] FP16 prefix
    const uint16_t* __restrict__ V_cache, // [max_ctx, 256] FP16 prefix
    const float* __restrict__ K_draft,    // [B, 256] FP32 live draft tokens
    const float* __restrict__ V_draft,    // [B, 256] FP32 live draft tokens
    const int32_t* __restrict__ topk_idx, // optional [B, topk] for prefix
    float* __restrict__ out,              // [B, n_heads * 256]
    int32_t B,
    int32_t n_heads,
    int32_t base_pos,
    int32_t topk) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= B) return;
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = d >> 5;
  const int32_t lane = d & 31;

  const bool use_sparse = (topk_idx != nullptr && base_pos > topk);
  const int32_t n_pref = use_sparse ? topk : base_pos;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;
  const float q_val = Q_in[(static_cast<size_t>(m) * n_heads + h) * 256u + d] * 0.0625f;

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc_o = 0.0f;
  __shared__ float s_dot[8];
  __shared__ float s_score;

  for (int32_t i = 0; i < n_pref; ++i) {
    const int32_t t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= base_pos) continue;
    const float kv = dev_f16_to_f32(K_cache[static_cast<size_t>(t) * 256u + d]);
    const float wd = nc_wave_sum(q_val * kv);
    if (lane == 0) s_dot[wave] = wd;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += s_dot[w];
      s_score = tot;
    }
    __syncthreads();
    const float sc = s_score;
    const float nm = fmaxf(run_max, sc);
    const float al = expf(run_max - nm);
    const float p = expf(sc - nm);
    const float vv = dev_f16_to_f32(V_cache[static_cast<size_t>(t) * 256u + d]);
    acc_o = fmaf(p, vv, acc_o * al);
    run_sum = fmaf(run_sum, al, p);
    run_max = nm;
    __syncthreads();
  }

  for (int32_t b = 0; b < B; ++b) {
    const float kv = K_draft[static_cast<size_t>(b) * 256u + d];
    const float wd = nc_wave_sum(q_val * kv);
    if (lane == 0) s_dot[wave] = wd;
    __syncthreads();
    if (d == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += s_dot[w];
      s_score = tot;
    }
    __syncthreads();
    const float sc = s_score;
    const float nm = fmaxf(run_max, sc);
    const float al = expf(run_max - nm);
    const float p = expf(sc - nm);
    const float vv = V_draft[static_cast<size_t>(b) * 256u + d];
    acc_o = fmaf(p, vv, acc_o * al);
    run_sum = fmaf(run_sum, al, p);
    run_max = nm;
    __syncthreads();
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  out[(static_cast<size_t>(m) * n_heads + h) * 256u + d] = acc_o * inv_sum;
}

// 33E. Read-only TQ4 prefix + bidirectional live-block MQA-256 Attention (pre-rotated Q_rot).
// Live draft K_draft/V_draft are FWHT-rotated on load in-register; single inverse FWHT on output!
// Grid: (n_heads=16, B, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) k_nc_mqa256_draft_bidir_tq4(
    const float* __restrict__ Q_rot,      // [B, n_heads * 256]
    const uint8_t* __restrict__ K_cache,  // [max_ctx, 144B] TQ4
    const uint8_t* __restrict__ V_cache,  // [max_ctx, 144B] TQ4
    const float* __restrict__ K_draft,    // [B, 256] FP32
    const float* __restrict__ V_draft,    // [B, 256] FP32
    const int32_t* __restrict__ topk_idx, // optional [B, topk]
    float* __restrict__ out,              // [B, n_heads * 256]
    int32_t B,
    int32_t n_heads,
    int32_t base_pos,
    int32_t topk) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sb = tid >> 5;
  const int32_t lane = tid & 31;
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  const bool use_sparse = (topk_idx != nullptr && base_pos > topk);
  const int32_t n_pref = use_sparse ? topk : base_pos;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;
  const size_t q_off = (static_cast<size_t>(m) * n_heads + h) * 256u + sb * 128u + lane * 4u;
  const float4 q_raw = *reinterpret_cast<const float4*>(Q_rot + q_off);
  const float4 qv = make_float4(
      q_raw.x * 0.0625f, q_raw.y * 0.0625f, q_raw.z * 0.0625f, q_raw.w * 0.0625f);

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  __shared__ float s_dot[2];

  for (int32_t i = 0; i < n_pref; ++i) {
    const int32_t t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= base_pos) continue;
    const uint8_t* krow = K_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t knib = reinterpret_cast<const uint16_t*>(krow + sb * 64)[lane];
    const float kalpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(krow + 128)[sb]);
    const float4 kv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(knib, lut_reg, kalpha);
    const float wd = nc_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    if (lane == 0) s_dot[sb] = wd;
    __syncthreads();
    const float sc = s_dot[0] + s_dot[1];
    const float nm = fmaxf(run_max, sc);
    const float al = expf(run_max - nm);
    const float p = expf(sc - nm);
    const uint8_t* vrow = V_cache + static_cast<size_t>(t) * kNcTq4KvRowBytes;
    const uint16_t vnib = reinterpret_cast<const uint16_t*>(vrow + sb * 64)[lane];
    const float valpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(vrow + 128)[sb]);
    const float4 vv = kps::keel::tq_kv::dev_tq4_unpack4_lut_f32(vnib, lut_reg, valpha);
    acc_o.x = fmaf(p, vv.x, acc_o.x * al);
    acc_o.y = fmaf(p, vv.y, acc_o.y * al);
    acc_o.z = fmaf(p, vv.z, acc_o.z * al);
    acc_o.w = fmaf(p, vv.w, acc_o.w * al);
    run_sum = fmaf(run_sum, al, p);
    run_max = nm;
    __syncthreads();
  }

  for (int32_t b = 0; b < B; ++b) {
    const size_t d_off = static_cast<size_t>(b) * 256u + sb * 128u + lane * 4u;
    float4 kv = *reinterpret_cast<const float4*>(K_draft + d_off);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        kv, lane, /*inverse=*/false, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
    const float wd = nc_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    if (lane == 0) s_dot[sb] = wd;
    __syncthreads();
    const float sc = s_dot[0] + s_dot[1];
    const float nm = fmaxf(run_max, sc);
    const float al = expf(run_max - nm);
    const float p = expf(sc - nm);
    float4 vv = *reinterpret_cast<const float4*>(V_draft + d_off);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        vv, lane, /*inverse=*/false, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
    acc_o.x = fmaf(p, vv.x, acc_o.x * al);
    acc_o.y = fmaf(p, vv.y, acc_o.y * al);
    acc_o.z = fmaf(p, vv.z, acc_o.z * al);
    acc_o.w = fmaf(p, vv.w, acc_o.w * al);
    run_sum = fmaf(run_sum, al, p);
    run_max = nm;
    __syncthreads();
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  acc_o.x *= inv_sum;
  acc_o.y *= inv_sum;
  acc_o.z *= inv_sum;
  acc_o.w *= inv_sum;
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      acc_o, lane, /*inverse=*/true, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
  *reinterpret_cast<float4*>(out + q_off) = acc_o;
}

// 33F. Block-shared MoE router for SoloSpec masked draft block [B <= 32, E <= 512, Ke <= 64].
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_router_block_shared(
    const float* __restrict__ logits,       // [B, E]
    const float* __restrict__ bias,         // [E] (nullable)
    const float* __restrict__ depth_w,      // [B] (nullable -> default 0.5^(i+1) scaled)
    int32_t* __restrict__ topk_ids,         // [B, Ke] (broadcast shared expert set S)
    float* __restrict__ topk_weights,       // [B, Ke]
    int32_t B,
    int32_t E,
    int32_t Ke,
    float eta,
    float routed_scale) {
  if (B <= 0 || E <= 0 || Ke <= 0 || Ke > E) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_nu[32];
  __shared__ float s_pooled[512];
  __shared__ float s_row[512];
  __shared__ uint8_t s_chosen[512];
  __shared__ int32_t s_sel[64];
  __shared__ float s_wmax[8];
  __shared__ int32_t s_widx[8];
  __shared__ int32_t s_picked;

  if (tid < B) {
    s_nu[tid] = depth_w ? depth_w[tid] : ((tid == 0) ? 1.0f : exp2f(-static_cast<float>(tid)));
  }
  if (tid == 0) s_picked = 0;
  __syncthreads();

  float nu_sum = 0.0f;
  for (int32_t i = 0; i < B; ++i) nu_sum += s_nu[i];
  if (nu_sum <= 0.0f) {
    if (tid == 0) s_nu[0] = 1.0f;
    nu_sum = 1.0f;
    __syncthreads();
  }

  for (int32_t e = tid; e < E; e += 256) {
    float acc = 0.0f;
    for (int32_t i = 0; i < B; ++i) {
      acc = fmaf(s_nu[i], nc_sigmoid(logits[static_cast<size_t>(i) * E + e]), acc);
    }
    const float b = bias ? bias[e] : 0.0f;
    s_pooled[e] = acc / nu_sum + b;
    s_chosen[e] = 0u;
  }
  __syncthreads();

  auto pick_best = [&](float* score_arr, bool from_row_topk) __attribute__((always_inline)) {
    float best_v = -1e30f;
    int32_t best_e = -1;
    for (int32_t e = tid; e < E; e += 256) {
      if (from_row_topk || s_chosen[e] == 0u) {
        const float v = score_arr[e];
        if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
          best_v = v;
          best_e = e;
        }
      }
    }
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
    if (tid == 0 && s_picked < Ke) {
      float bv = -1e30f;
      int32_t be = -1;
      for (int32_t w = 0; w < 8; ++w) {
        if (s_widx[w] >= 0 &&
            (s_wmax[w] > bv || (s_wmax[w] == bv && (be < 0 || s_widx[w] < be)))) {
          bv = s_wmax[w];
          be = s_widx[w];
        }
      }
      if (be >= 0) {
        if (from_row_topk) score_arr[be] = -1e30f;
        if (s_chosen[be] == 0u) {
          s_chosen[be] = 1u;
          s_sel[s_picked++] = be;
        }
      }
    }
    __syncthreads();
  };

  // Early-position reserve schedule: inspect ONLY top-k of each reserved row (matching select_block_shared_experts_host).
  const int32_t res_rows[4] = {1, 0, 2, 3};
  const int32_t res_cnts[4] = {2, 2, 1, 1};
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t row = res_rows[p];
    if (row < B && s_picked < Ke) {
      for (int32_t e = tid; e < E; e += 256) {
        s_row[e] = nc_sigmoid(logits[static_cast<size_t>(row) * E + e]) + (bias ? bias[e] : 0.0f);
      }
      __syncthreads();
      const int32_t klim = min(res_cnts[p], E);
      for (int32_t k = 0; k < klim; ++k) {
        if (s_picked < Ke) pick_best(s_row, true);
      }
    }
  }

  while (s_picked < Ke) {
    pick_best(s_pooled, false);
  }

  // Per-row gate renormalization onto the shared expert set S.
  for (int32_t i = 0; i < B; ++i) {
    float pval = 0.0f;
    if (tid < Ke) {
      const int32_t e = s_sel[tid];
      const float r = fmaxf(0.0f, nc_sigmoid(logits[static_cast<size_t>(i) * E + e]));
      pval = (r > 0.0f) ? __powf(r, eta) : 0.0f;
      s_row[tid] = pval;
    }
    __syncthreads();
    if (tid < Ke) {
      float denom = 0.0f;
      for (int32_t s = 0; s < Ke; ++s) denom += s_row[s];
      const float w = (denom > 0.0f) ? (pval / denom) : (1.0f / static_cast<float>(Ke));
      topk_ids[static_cast<size_t>(i) * Ke + tid] = s_sel[tid];
      topk_weights[static_cast<size_t>(i) * Ke + tid] = w * routed_scale;
    }
    __syncthreads();
  }
}

// 33G. Compact verified KV/idx_k tree rows across layers in one launch.
// accept_nodes[0..n_accept-1] MUST be strictly ascending with accept_nodes[j] >= j.
// Grid: (n_layers, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_nc_compact_kv_rows(
    const uint64_t* __restrict__ layer_ptrs, // [n_layers] device base pointers
    int32_t row_bytes,
    int32_t base_pos,
    const int32_t* __restrict__ accept_nodes,
    int32_t n_accept,
    int32_t n_layers) {
  const int32_t l = static_cast<int32_t>(blockIdx.x);
  if (l >= n_layers) return;
  uint8_t* base = reinterpret_cast<uint8_t*>(layer_ptrs[l]);
  if (!base) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool u4_ok = ((row_bytes & 15) == 0);
  const int32_t n_vec = row_bytes >> 4;
  for (int32_t j = 0; j < n_accept; ++j) {
    const int32_t src_rel = accept_nodes[j];
    if (src_rel == j) continue;
    const uint8_t* src = base + static_cast<size_t>(base_pos + src_rel) * row_bytes;
    uint8_t* dst = base + static_cast<size_t>(base_pos + j) * row_bytes;
    if (u4_ok) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      for (int32_t i = tid; i < n_vec; i += 128) d4[i] = s4[i];
    } else {
      for (int32_t i = tid; i < row_bytes; i += 128) dst[i] = src[i];
    }
    __syncthreads();
  }
}

// ===========================================================================
// 34. R3: Catalyst-AQL gfx1151 Performance Kernels
// ===========================================================================

// 34A. L2 Super-Tiled (kGroupN=18) 64x128x64 Native INT8 WMMA SOA Q8_0 x Q8_1 GEMM.
// <= 14 KiB LDS, keeps weight N-bands hot in 32 MiB MALL cache for large M prefill!
extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_wmma64_supertile(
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
  nc_q8_iu8_wmma_body<64, true>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

// 34B. Hardware INT8 WMMA Grouped MXFP4 MoE W1 + Clamped ReLU^2 + Inline Q8_1 Re-Quantization!
// - Weight nibble scaled 2*fp4 -> int8_t via sI8Pair (512 B LDS), exact dev_mxfp4_half_scale(w_sc) * x_d!
// - Outputs packed Q8_1 (act_qs [M, top_k, N], act_d [M, top_k, N/32]) using 512 B sWaveMax[32][4]!
// Grid: (ceil(N / 64), E, 1), Block: 128 (4 waves).
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_mxfp4_moe_w1_iu8_grouped(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const int8_t* __restrict__ X_qs,     // [M, K] Q8_1
    const float* __restrict__ X_d,       // [M, K/32] Q8_1 scales
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    int8_t* __restrict__ act_qs,         // [M, top_k, N] Q8_1
    float* __restrict__ act_d,           // [M, top_k, N/32] Q8_1 scales
    int32_t top_k,
    int32_t N,
    int32_t K,
    float clamp_scale) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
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

  __shared__ uint16_t sI8Pair[256];
  __shared__ uint4 sX[32][8];      // 4 KiB: 32 rows x 128 int8 (XOR-swizzled)
  __shared__ float sXd[32][4];     // 512 B
  __shared__ uint4 sW[64][4];      // 4 KiB
  __shared__ uint8_t sSc[64][4];   // 256 B
  __shared__ float sWaveMax[32][4];// 512 B
  __shared__ int32_t s_m[32];
  __shared__ int32_t s_sl[32];
  nc_init_mxfp4_i8pair_lut(sI8Pair, tid, 128);

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;
  const float inv_c = 1.0f / clamp_scale;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_sb = tid & 3;
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  const int32_t xm_r = tid >> 3;   // 0..15
  const int32_t xk_c = tid & 7;    // 0..7 (8 uint4 = 128 B = 4 Q8_1 blocks)
  const int32_t xk_sw = xk_c ^ (xm_r & 7);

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

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  const int32_t nblk_n = N >> 5;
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
      sW[w_r0][w_sb] = pf_w0;
      sW[32 + w_r0][w_sb] = pf_w1;
      sSc[w_r0][w_sb] = pf_s0;
      sSc[32 + w_r0][w_sb] = pf_s1;

      const int32_t mi0 = s_m[xm_r];
      const int32_t sb_idx = xk_c >> 1;
      sX[xm_r][xk_sw] = (mi0 >= 0 && sb_idx < blk_cnt)
                            ? *reinterpret_cast<const uint4*>(
                                  X_qs + static_cast<size_t>(mi0) * K + k0 + (xk_c << 4))
                            : make_uint4(0u, 0u, 0u, 0u);
      if (has_hi) {
        const int32_t mi1 = s_m[16 + xm_r];
        sX[16 + xm_r][xk_sw] = (mi1 >= 0 && sb_idx < blk_cnt)
                                   ? *reinterpret_cast<const uint4*>(
                                         X_qs + static_cast<size_t>(mi1) * K + k0 + (xk_c << 4))
                                   : make_uint4(0u, 0u, 0u, 0u);
      }
      if (w_sb < blk_cnt && w_r0 < cnt) {
        const int32_t ms = s_m[w_r0];
        sXd[w_r0][w_sb] = (ms >= 0) ? X_d[static_cast<size_t>(ms) * nblk + b0 + w_sb] : 0.0f;
      } else if (w_r0 < 32) {
        sXd[w_r0][w_sb] = 0.0f;
      }
      __syncthreads();

      if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_w0, pf_w1, pf_s0, pf_s1);

      const int32_t lr = wave * 16 + l16;
      const int32_t r_sw = l16 & 7;
#pragma unroll 1
      for (int32_t sb = 0; sb < blk_cnt; ++sb) {
        const uint4 w4 = sW[lr][sb];
        const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
        const i32_vec4_t b_lo = nc_unpack_mxfp4x16_i8(w4, sI8Pair);
        const i32_vec4_t b_hi = nc_unpack_mxfp4x16_hi_i8(w4, sI8Pair);
        const int32_t c_lo = (sb * 2 + 0) ^ r_sw;
        const int32_t c_hi = (sb * 2 + 1) ^ r_sw;

        i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[l16][c_lo]), true, b_lo, z0, false);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[l16][c_hi]), true, b_hi, z0, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          acc0[k] = fmaf(hs * sXd[k * 2 + lhi][sb], static_cast<float>(z0[k]), acc0[k]);
        }

        if (has_hi) {
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, to_i32x4(sX[16 + l16][c_lo]), true, b_lo, z1, false);
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, to_i32x4(sX[16 + l16][c_hi]), true, b_hi, z1, false);
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            acc1[k] = fmaf(hs * sXd[16 + k * 2 + lhi][sb], static_cast<float>(z1[k]), acc1[k]);
          }
        }
      }
      __syncthreads();
    }

    float v0[8], v1[8];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t j0 = k * 2 + lhi;
      v0[k] = (j0 < cnt && (wg_n + wave * 16 + l16) < N)
                  ? nc_clamped_relu2(acc0[k], clamp_scale, inv_c)
                  : 0.0f;
      float mx0 = v0[k];
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) mx0 = fmaxf(mx0, __shfl_xor(mx0, off, 32));
      if (l16 == 0 && j0 < cnt) sWaveMax[j0][wave] = mx0;

      if (has_hi) {
        const int32_t j1 = 16 + j0;
        v1[k] = (j1 < cnt && (wg_n + wave * 16 + l16) < N)
                    ? nc_clamped_relu2(acc1[k], clamp_scale, inv_c)
                    : 0.0f;
        float mx1 = v1[k];
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) mx1 = fmaxf(mx1, __shfl_xor(mx1, off, 32));
        if (l16 == 0 && j1 < cnt) sWaveMax[j1][wave] = mx1;
      }
    }
    __syncthreads();

    const int32_t out_n = wg_n + wave * 16 + l16;
    const int32_t pair = wave >> 1;  // 0: cols 0..31, 1: cols 32..63
    const int32_t blk_n = (wg_n >> 5) + pair;
    const bool is_scale_leader = ((wave & 1) == 0 && l16 == 0 && (blk_n < nblk_n));
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t j0 = k * 2 + lhi;
      if (j0 < cnt) {
        const float amax = fmaxf(sWaveMax[j0][pair * 2], sWaveMax[j0][pair * 2 + 1]);
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const size_t tok_idx = static_cast<size_t>(s_m[j0]) * top_k + s_sl[j0];
        if (out_n < N) {
          act_qs[tok_idx * N + out_n] =
              static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0[k] * inv_d))));
        }
        if (is_scale_leader) act_d[tok_idx * nblk_n + blk_n] = d;
      }
      if (has_hi) {
        const int32_t j1 = 16 + j0;
        if (j1 < cnt) {
          const float amax = fmaxf(sWaveMax[j1][pair * 2], sWaveMax[j1][pair * 2 + 1]);
          const float d = amax * (1.0f / 127.0f);
          const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          const size_t tok_idx = static_cast<size_t>(s_m[j1]) * top_k + s_sl[j1];
          if (out_n < N) {
            act_qs[tok_idx * N + out_n] =
                static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1[k] * inv_d))));
          }
          if (is_scale_leader) act_d[tok_idx * nblk_n + blk_n] = d;
        }
      }
    }
    __syncthreads();
  }
}

// 34C. Hardware INT8 WMMA Grouped MXFP4 MoE W2 (consumes Q8_1 act_qs/act_d from W1)!
// Grid: (ceil(N / 64), E, 1), Block: 128 (4 waves).
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_mxfp4_moe_w2_iu8_grouped(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    size_t qs_exp_stride,
    size_t sc_exp_stride,
    int32_t sc_row_stride,
    const int8_t* __restrict__ act_qs,   // [M, top_k, K] Q8_1
    const float* __restrict__ act_d,     // [M, top_k, K/32] Q8_1 scales
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    float* __restrict__ lat_partial,     // [M, top_k, N]
    int32_t top_k,
    int32_t N,
    int32_t K) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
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

  __shared__ uint16_t sI8Pair[256];
  __shared__ uint4 sX[32][8];      // 4 KiB
  __shared__ float sXd[32][4];     // 512 B
  __shared__ uint4 sW[64][4];      // 4 KiB
  __shared__ uint8_t sSc[64][4];   // 256 B
  __shared__ int32_t s_m[32];
  __shared__ int32_t s_sl[32];
  __shared__ float s_w[32];
  nc_init_mxfp4_i8pair_lut(sI8Pair, tid, 128);

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_sb = tid & 3;
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  const int32_t xm_r = tid >> 3;
  const int32_t xk_c = tid & 7;
  const int32_t xk_sw = xk_c ^ (xm_r & 7);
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

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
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
      const int32_t sb_idx = xk_c >> 1;
      sX[xm_r][xk_sw] = (mi0 >= 0 && sb_idx < blk_cnt)
                            ? *reinterpret_cast<const uint4*>(
                                  act_qs + (static_cast<size_t>(mi0) * top_k + s_sl[xm_r]) * K +
                                  k0 + (xk_c << 4))
                            : make_uint4(0u, 0u, 0u, 0u);
      if (has_hi) {
        const int32_t mi1 = s_m[16 + xm_r];
        sX[16 + xm_r][xk_sw] = (mi1 >= 0 && sb_idx < blk_cnt)
                                   ? *reinterpret_cast<const uint4*>(
                                         act_qs + (static_cast<size_t>(mi1) * top_k + s_sl[16 + xm_r]) * K +
                                         k0 + (xk_c << 4))
                                   : make_uint4(0u, 0u, 0u, 0u);
      }
      if (w_sb < blk_cnt && w_r0 < cnt) {
        const int32_t ms = s_m[w_r0];
        sXd[w_r0][w_sb] = (ms >= 0)
                              ? act_d[(static_cast<size_t>(ms) * top_k + s_sl[w_r0]) * nblk + b0 + w_sb]
                              : 0.0f;
      } else if (w_r0 < 32) {
        sXd[w_r0][w_sb] = 0.0f;
      }
      __syncthreads();

      if (bs + 4 < nblk) prefetch_w(bs + 4, pf_w0, pf_w1, pf_s0, pf_s1);

      const int32_t lr = wave * 16 + l16;
      const int32_t r_sw = l16 & 7;
#pragma unroll 1
      for (int32_t sb = 0; sb < blk_cnt; ++sb) {
        const uint4 w4 = sW[lr][sb];
        const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
        const i32_vec4_t b_lo = nc_unpack_mxfp4x16_i8(w4, sI8Pair);
        const i32_vec4_t b_hi = nc_unpack_mxfp4x16_hi_i8(w4, sI8Pair);
        const int32_t c_lo = (sb * 2 + 0) ^ r_sw;
        const int32_t c_hi = (sb * 2 + 1) ^ r_sw;

        i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[l16][c_lo]), true, b_lo, z0, false);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[l16][c_hi]), true, b_hi, z0, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          acc0[k] = fmaf(hs * sXd[k * 2 + lhi][sb], static_cast<float>(z0[k]), acc0[k]);
        }

        if (has_hi) {
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, to_i32x4(sX[16 + l16][c_lo]), true, b_lo, z1, false);
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, to_i32x4(sX[16 + l16][c_hi]), true, b_hi, z1, false);
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            acc1[k] = fmaf(hs * sXd[16 + k * 2 + lhi][sb], static_cast<float>(z1[k]), acc1[k]);
          }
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

// 34C-shared. Block-Shared MXFP4 MoE W1 + W2 (Grid: (ceil(N/64), Ke, 1), Block: 128).
// Launches ONLY Ke active expert WGs (eliminates 512-expert empty WG dispatch) + uses iu8 WMMA!
extern "C" __global__ void __launch_bounds__(128) k_nc_mxfp4_moe_w1_block_shared(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    uint64_t qs_exp_stride,
    uint64_t sc_exp_stride,
    int32_t sc_row_stride,
    const int8_t* __restrict__ X_qs,     // [B, K]
    const float* __restrict__ X_d,       // [B, K/32]
    const int32_t* __restrict__ topk_ids,// [B, Ke] (identical shared set across row 0..B-1)
    int8_t* __restrict__ act_qs,         // [B, Ke, N]
    float* __restrict__ act_d,           // [B, Ke, N/32]
    int32_t B,
    int32_t Ke,
    int32_t N,
    int32_t K,
    float clamp_scale) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= Ke || B <= 0) return;
  const int32_t eid = topk_ids[slot];
  if (eid < 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ uint16_t sI8Pair[256];
  __shared__ uint4 sX[32][8];      // 4 KiB
  __shared__ float sXd[32][4];     // 512 B
  __shared__ uint4 sW[64][4];      // 4 KiB
  __shared__ uint8_t sSc[64][4];   // 256 B
  __shared__ float sWaveMax[32][4];// 512 B
  nc_init_mxfp4_i8pair_lut(sI8Pair, tid, 128);

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;
  const float inv_c = 1.0f / clamp_scale;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_sb = tid & 3;
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  const int32_t xm_r = tid >> 3;   // 0..15
  const int32_t xk_c = tid & 7;    // 0..7
  const int32_t xk_sw = xk_c ^ (xm_r & 7);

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

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  const int32_t nblk_n = N >> 5;
  const int32_t cnt = min(32, B);
  const bool has_hi = (cnt > 16);

  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 pf_w0, pf_w1;
  uint8_t pf_s0, pf_s1;
  prefetch_w(0, pf_w0, pf_w1, pf_s0, pf_s1);

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
    const int32_t k0 = b0 << 5;
    sW[w_r0][w_sb] = pf_w0;
    sW[32 + w_r0][w_sb] = pf_w1;
    sSc[w_r0][w_sb] = pf_s0;
    sSc[32 + w_r0][w_sb] = pf_s1;

    const int32_t sb_idx = xk_c >> 1;
    sX[xm_r][xk_sw] = (xm_r < cnt && sb_idx < blk_cnt)
                          ? *reinterpret_cast<const uint4*>(
                                X_qs + static_cast<size_t>(xm_r) * K + k0 + (xk_c << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
    if (has_hi) {
      sX[16 + xm_r][xk_sw] = ((16 + xm_r) < cnt && sb_idx < blk_cnt)
                                 ? *reinterpret_cast<const uint4*>(
                                       X_qs + static_cast<size_t>(16 + xm_r) * K + k0 + (xk_c << 4))
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
    if (w_sb < blk_cnt && w_r0 < cnt) {
      sXd[w_r0][w_sb] = X_d[static_cast<size_t>(w_r0) * nblk + b0 + w_sb];
    } else if (w_r0 < 32) {
      sXd[w_r0][w_sb] = 0.0f;
    }
    __syncthreads();

    if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_w0, pf_w1, pf_s0, pf_s1);

    const int32_t lr = wave * 16 + l16;
    const int32_t r_sw = l16 & 7;
#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const uint4 w4 = sW[lr][sb];
      const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
      const i32_vec4_t b_lo = nc_unpack_mxfp4x16_i8(w4, sI8Pair);
      const i32_vec4_t b_hi = nc_unpack_mxfp4x16_hi_i8(w4, sI8Pair);
      const int32_t c_lo = (sb * 2 + 0) ^ r_sw;
      const int32_t c_hi = (sb * 2 + 1) ^ r_sw;

      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, to_i32x4(sX[l16][c_lo]), true, b_lo, z0, false);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, to_i32x4(sX[l16][c_hi]), true, b_hi, z0, false);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        acc0[k] = fmaf(hs * sXd[k * 2 + lhi][sb], static_cast<float>(z0[k]), acc0[k]);
      }

      if (has_hi) {
        i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[16 + l16][c_lo]), true, b_lo, z1, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[16 + l16][c_hi]), true, b_hi, z1, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          acc1[k] = fmaf(hs * sXd[16 + k * 2 + lhi][sb], static_cast<float>(z1[k]), acc1[k]);
        }
      }
    }
    __syncthreads();
  }

  float a0[8], a1[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float v0 = (k * 2 + lhi < cnt && (wg_n + wave * 16 + l16) < N)
                         ? nc_clamped_relu2(acc0[k], clamp_scale, inv_c)
                         : 0.0f;
    a0[k] = v0;
    const float m0a = fmaxf(v0, __shfl_xor(v0, 1, 32));
    const float m0b = fmaxf(m0a, __shfl_xor(m0a, 2, 32));
    const float m0c = fmaxf(m0b, __shfl_xor(m0b, 4, 32));
    const float m0d = fmaxf(m0c, __shfl_xor(m0c, 8, 32));
    if (l16 == 0 && (k * 2 + lhi) < cnt) sWaveMax[k * 2 + lhi][wave] = m0d;

    if (has_hi) {
      const float v1 = (16 + k * 2 + lhi < cnt && (wg_n + wave * 16 + l16) < N)
                           ? nc_clamped_relu2(acc1[k], clamp_scale, inv_c)
                           : 0.0f;
      a1[k] = v1;
      const float m1a = fmaxf(v1, __shfl_xor(v1, 1, 32));
      const float m1b = fmaxf(m1a, __shfl_xor(m1a, 2, 32));
      const float m1c = fmaxf(m1b, __shfl_xor(m1b, 4, 32));
      const float m1d = fmaxf(m1c, __shfl_xor(m1c, 8, 32));
      if (l16 == 0 && (16 + k * 2 + lhi) < cnt) sWaveMax[16 + k * 2 + lhi][wave] = m1d;
    } else {
      a1[k] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t out_n = wg_n + wave * 16 + l16;
  const int32_t nblk_wg = (wg_n >> 5) + (wave >> 1);
  const int32_t wbase = wave & 2;
  if (out_n < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t j0 = k * 2 + lhi;
      if (j0 < cnt) {
        const float amax = fmaxf(sWaveMax[j0][wbase], sWaveMax[j0][wbase + 1]);
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = max(-127, min(127, __float2int_rn(a0[k] * id)));
        const size_t row_idx = static_cast<size_t>(j0) * Ke + slot;
        act_qs[row_idx * N + out_n] = static_cast<int8_t>(q);
        if ((out_n & 31) == 0) act_d[row_idx * nblk_n + nblk_wg] = d;
      }
      if (has_hi) {
        const int32_t j1 = 16 + j0;
        if (j1 < cnt) {
          const float amax = fmaxf(sWaveMax[j1][wbase], sWaveMax[j1][wbase + 1]);
          const float d = amax * (1.0f / 127.0f);
          const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          const int32_t q = max(-127, min(127, __float2int_rn(a1[k] * id)));
          const size_t row_idx = static_cast<size_t>(j1) * Ke + slot;
          act_qs[row_idx * N + out_n] = static_cast<int8_t>(q);
          if ((out_n & 31) == 0) act_d[row_idx * nblk_n + nblk_wg] = d;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) k_nc_mxfp4_moe_w2_block_shared(
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_sc,
    uint64_t qs_exp_stride,
    uint64_t sc_exp_stride,
    int32_t sc_row_stride,
    const int8_t* __restrict__ act_qs,    // [B, Ke, K]
    const float* __restrict__ act_d,      // [B, Ke, K/32]
    const int32_t* __restrict__ topk_ids, // [B, Ke]
    const float* __restrict__ topk_w,     // [B, Ke]
    float* __restrict__ lat_partial,      // [B, Ke, N]
    int32_t B,
    int32_t Ke,
    int32_t N,
    int32_t K) {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  if (slot >= Ke || B <= 0) return;
  const int32_t eid = topk_ids[slot];
  if (eid < 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ uint16_t sI8Pair[256];
  __shared__ uint4 sX[32][8];      // 4 KiB
  __shared__ float sXd[32][4];     // 512 B
  __shared__ uint4 sW[64][4];      // 4 KiB
  __shared__ uint8_t sSc[64][4];   // 256 B
  __shared__ float s_w[32];        // 128 B
  nc_init_mxfp4_i8pair_lut(sI8Pair, tid, 128);

  const int32_t cnt = min(32, B);
  const bool has_hi = (cnt > 16);
  if (tid < 32) {
    s_w[tid] = (tid < cnt) ? topk_w[static_cast<size_t>(tid) * Ke + slot] : 0.0f;
  }
  __syncthreads();

  const int32_t nblk = K >> 5;
  const uint4* eqs = reinterpret_cast<const uint4*>(W_qs + static_cast<size_t>(eid) * qs_exp_stride);
  const uint8_t* esc = W_sc + static_cast<size_t>(eid) * sc_exp_stride;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_sb = tid & 3;
  const int32_t gn0 = wg_n + w_r0;
  const int32_t gn1 = wg_n + 32 + w_r0;
  const int32_t xm_r = tid >> 3;   // 0..15
  const int32_t xk_c = tid & 7;    // 0..7
  const int32_t xk_sw = xk_c ^ (xm_r & 7);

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

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 pf_w0, pf_w1;
  uint8_t pf_s0, pf_s1;
  prefetch_w(0, pf_w0, pf_w1, pf_s0, pf_s1);

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
    const int32_t k0 = b0 << 5;
    sW[w_r0][w_sb] = pf_w0;
    sW[32 + w_r0][w_sb] = pf_w1;
    sSc[w_r0][w_sb] = pf_s0;
    sSc[32 + w_r0][w_sb] = pf_s1;

    const int32_t sb_idx = xk_c >> 1;
    sX[xm_r][xk_sw] = (xm_r < cnt && sb_idx < blk_cnt)
                          ? *reinterpret_cast<const uint4*>(
                                act_qs + (static_cast<size_t>(xm_r) * Ke + slot) * K + k0 + (xk_c << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
    if (has_hi) {
      sX[16 + xm_r][xk_sw] = ((16 + xm_r) < cnt && sb_idx < blk_cnt)
                                 ? *reinterpret_cast<const uint4*>(
                                       act_qs + (static_cast<size_t>(16 + xm_r) * Ke + slot) * K + k0 + (xk_c << 4))
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
    if (w_sb < blk_cnt && w_r0 < cnt) {
      sXd[w_r0][w_sb] = act_d[(static_cast<size_t>(w_r0) * Ke + slot) * nblk + b0 + w_sb];
    } else if (w_r0 < 32) {
      sXd[w_r0][w_sb] = 0.0f;
    }
    __syncthreads();

    if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_w0, pf_w1, pf_s0, pf_s1);

    const int32_t lr = wave * 16 + l16;
    const int32_t r_sw = l16 & 7;
#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const uint4 w4 = sW[lr][sb];
      const float hs = dev_mxfp4_half_scale(sSc[lr][sb]);
      const i32_vec4_t b_lo = nc_unpack_mxfp4x16_i8(w4, sI8Pair);
      const i32_vec4_t b_hi = nc_unpack_mxfp4x16_hi_i8(w4, sI8Pair);
      const int32_t c_lo = (sb * 2 + 0) ^ r_sw;
      const int32_t c_hi = (sb * 2 + 1) ^ r_sw;

      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, to_i32x4(sX[l16][c_lo]), true, b_lo, z0, false);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, to_i32x4(sX[l16][c_hi]), true, b_hi, z0, false);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        acc0[k] = fmaf(hs * sXd[k * 2 + lhi][sb], static_cast<float>(z0[k]), acc0[k]);
      }

      if (has_hi) {
        i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[16 + l16][c_lo]), true, b_lo, z1, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, to_i32x4(sX[16 + l16][c_hi]), true, b_hi, z1, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          acc1[k] = fmaf(hs * sXd[16 + k * 2 + lhi][sb], static_cast<float>(z1[k]), acc1[k]);
        }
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
        lat_partial[(static_cast<size_t>(j0) * Ke + slot) * N + out_n] = acc0[k] * s_w[j0];
      }
      if (has_hi) {
        const int32_t j1 = 16 + j0;
        if (j1 < cnt) {
          lat_partial[(static_cast<size_t>(j1) * Ke + slot) * N + out_n] = acc1[k] * s_w[j1];
        }
      }
    }
  }
}

// 34D. FlashAttention-2 Q-Block (Bq=4, 15.1 KiB LDS <= 18 KiB) Dense/Tree Prefill (FP16 & TQ4).
// Grid: (ceil(M / 4), 1, 1), Block: 256 (8 waves x 32 D-cols -> 2 WMMAs/wave).
template <bool kTq4>
__device__ __forceinline__ void nc_mqa256_prefill_fa2_impl(
    const float* __restrict__ Q_in,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    float* __restrict__ out,
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) noexcept {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t m0 = static_cast<int32_t>(blockIdx.x) * 4;
  if (m0 >= M) return;
  const int32_t cnt = min(4, M - m0);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..7 -> 32 D-cols each
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float lut_reg = kTq4 ? kps::keel::tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  fp16_vec16_t qf[4][2];
  f32_vec8_t o_acc[4][2];
#pragma unroll
  for (int32_t q = 0; q < 4; ++q) {
    const float* qh = (q < cnt && l16 < n_heads)
                          ? (Q_in + (static_cast<size_t>(m0 + q) * n_heads + l16) * 256u + wave * 32)
                          : nullptr;
#pragma unroll
    for (int32_t db = 0; db < 2; ++db) {
      o_acc[q][db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (qh) {
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) qf[q][db][j] = static_cast<fp16_t>(qh[db * 16 + j] * 0.0625f);
      } else {
        qf[q][db] = {};
      }
    }
  }

  __shared__ union {
    struct {
      fp16_t sKV[16][264];    // 8448 B
      float sS[4][16][16];    // 4096 B
    } tile;
    float sO_sb[16][128];     // 8192 B (for TQ4 inverse FWHT writeback)
  } smem;
  __shared__ fp16_t sP[4][16][16]; // 2048 B
  __shared__ float sMax[4][16];    // 256 B
  __shared__ float sSum[4][16];    // 256 B
  __shared__ float sAlpha[4][16];  // 256 B
  __shared__ int32_t sT[16];       // 64 B

  if (tid < 64) {
    sMax[tid >> 4][tid & 15] = -1e30f;
    sSum[tid >> 4][tid & 15] = 0.0f;
  }
  __syncthreads();

  auto load_tile_256 = [&](const void* cache_ptr) __attribute__((always_inline)) {
    if constexpr (kTq4) {
      const uint8_t* c = reinterpret_cast<const uint8_t*>(cache_ptr);
      const int32_t kv_r = tid >> 4;    // 0..15
      const int32_t chunk8 = tid & 15;  // 0..15 -> 8 bytes (16 nibbles = 2 uint4 stores)
      const int32_t sb = chunk8 >> 3;   // 0..1
      const int32_t t = sT[kv_r];
      uint2 pk = make_uint2(0u, 0u);
      float alpha = 0.0f;
      if (t >= 0) {
        const uint8_t* row = c + static_cast<size_t>(t) * kNcTq4KvRowBytes;
        pk = *reinterpret_cast<const uint2*>(row + (chunk8 << 3));
        alpha = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(row + 128)[sb]);
      }
      // Execute LUT shfl wave-uniformly across all 32 lanes (EXEC=0xFFFFFFFF).
      const uint4 u0 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.x, lut_reg, alpha);
      const uint4 u1 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.y, lut_reg, alpha);
      uint4* dst = reinterpret_cast<uint4*>(&smem.tile.sKV[kv_r][chunk8 << 4]);
      dst[0] = (t >= 0) ? u0 : make_uint4(0u, 0u, 0u, 0u);
      dst[1] = (t >= 0) ? u1 : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const uint16_t* c = reinterpret_cast<const uint16_t*>(cache_ptr);
      const int32_t kv_r = tid >> 4;
      const int32_t kv_d = (tid & 15) << 4;  // 16 fp16 = 2 uint4
      const int32_t t = sT[kv_r];
      uint4* dst = reinterpret_cast<uint4*>(&smem.tile.sKV[kv_r][kv_d]);
      if (t >= 0) {
        const uint4* src = reinterpret_cast<const uint4*>(c + static_cast<size_t>(t) * 256u + kv_d);
        dst[0] = src[0];
        dst[1] = src[1];
      } else {
        dst[0] = make_uint4(0u, 0u, 0u, 0u);
        dst[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const int32_t max_t_all = pos_start + m0 + cnt;
  for (int32_t t0 = 0; t0 < max_t_all; t0 += 16) {
    const int32_t kv_cnt = min(16, max_t_all - t0);
    if (tid < 16) {
      sT[tid] = (tid < kv_cnt) ? (t0 + tid) : -1;
    }
    __syncthreads();

    load_tile_256(K_cache);
    __syncthreads();

#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      if (q >= cnt || (t0 >= pos_start + m0 + q + 1 && ancestry_mask == nullptr)) {
        if (tid < 16) sAlpha[q][tid] = 1.0f;
        continue;
      }
      f32_vec8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int32_t db = 0; db < 2; ++db) {
        fp16_vec16_t kf;
        __builtin_memcpy(&kf, &smem.tile.sKV[l16][wave * 32 + db * 16], 32);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[q][db], kf, s_acc);
      }
      if (wave < 4) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) smem.tile.sS[wave][k * 2 + lhi][l16] = s_acc[k];
      }
      __syncthreads();
      if (wave >= 4) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) smem.tile.sS[wave - 4][k * 2 + lhi][l16] += s_acc[k];
      }
      __syncthreads();

      if (tid < 16) {
        const int32_t h = tid;
        const int32_t seq_len_q = pos_start + m0 + q + 1;
        float sc[16];
        float tmax = -1e30f;
        uint32_t vmask = 0u;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t tj = sT[j];
          if (nc_tree_allowed(tj, seq_len_q, m0 + q, ancestry_mask, tree_base_pos)) {
            const float v = smem.tile.sS[0][h][j] + smem.tile.sS[1][h][j] +
                            smem.tile.sS[2][h][j] + smem.tile.sS[3][h][j];
            sc[j] = v;
            tmax = fmaxf(tmax, v);
            vmask |= (1u << j);
          } else {
            sc[j] = 0.0f;
          }
        }
        if (vmask != 0u) {
          const float old_m = sMax[q][h];
          const float new_m = fmaxf(old_m, tmax);
          const float al = expf(old_m - new_m);
          float psum = 0.0f;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) {
            const float p = ((vmask >> j) & 1u) ? expf(sc[j] - new_m) : 0.0f;
            sP[q][h][j] = static_cast<fp16_t>(p);
            psum += p;
          }
          sMax[q][h] = new_m;
          sSum[q][h] = fmaf(sSum[q][h], al, psum);
          sAlpha[q][h] = al;
        } else {
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) sP[q][h][j] = static_cast<fp16_t>(0.0f);
          sAlpha[q][h] = 1.0f;
        }
      }
      // The next query's scores go into the same sS: not before this one's are summed.
      __syncthreads();
    }
    __syncthreads();

    load_tile_256(V_cache);
    __syncthreads();

    fp16_vec16_t vf0, vf1;
    {
      const int32_t c0 = wave * 32 + l16;
      const int32_t c1 = wave * 32 + 16 + l16;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        vf0[j] = smem.tile.sKV[j][c0];
        vf1[j] = smem.tile.sKV[j][c1];
      }
    }
#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      if (q >= cnt || (t0 >= pos_start + m0 + q + 1 && ancestry_mask == nullptr)) continue;
      fp16_vec16_t pf;
      __builtin_memcpy(&pf, &sP[q][l16][0], 32);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float al = sAlpha[q][k * 2 + lhi];
        o_acc[q][0][k] *= al;
        o_acc[q][1][k] *= al;
      }
      o_acc[q][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf0, o_acc[q][0]);
      o_acc[q][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf1, o_acc[q][1]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int32_t q = 0; q < 4; ++q) {
    if (q < cnt) {
      float invs[8];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float sm = sSum[q][k * 2 + lhi];
        invs[k] = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
      }
      float* out_row = out + static_cast<size_t>(m0 + q) * n_heads * 256u;
      if constexpr (!kTq4) {
#pragma unroll
        for (int32_t db = 0; db < 2; ++db) {
          const int32_t d_col = wave * 32 + db * 16 + l16;
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const int32_t h = k * 2 + lhi;
            if (h < n_heads) out_row[static_cast<size_t>(h) * 256u + d_col] = o_acc[q][db][k] * invs[k];
          }
        }
      } else {
        const int32_t sb = wave >> 2;
        const int32_t ws = wave & 3;
        if (sb == 0) {
#pragma unroll
          for (int32_t db = 0; db < 2; ++db) {
            const int32_t d_sb = ws * 32 + db * 16 + l16;
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
              const int32_t h = k * 2 + lhi;
              if (h < n_heads) smem.sO_sb[h][d_sb] = o_acc[q][db][k] * invs[k];
            }
          }
        }
        __syncthreads();
        for (int32_t h = wave; h < n_heads; h += 8) {
          float4 o4 = *reinterpret_cast<const float4*>(&smem.sO_sb[h][lane * 4]);
          kps::keel::tq_kv::dev_fwht128_wave32_contig(o4, lane, /*inverse=*/true);
          *reinterpret_cast<float4*>(out_row + static_cast<size_t>(h) * 256u + lane * 4u) = o4;
        }
        __syncthreads();
        if (sb == 1) {
#pragma unroll
          for (int32_t db = 0; db < 2; ++db) {
            const int32_t d_sb = ws * 32 + db * 16 + l16;
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
              const int32_t h = k * 2 + lhi;
              if (h < n_heads) smem.sO_sb[h][d_sb] = o_acc[q][db][k] * invs[k];
            }
          }
        }
        __syncthreads();
        for (int32_t h = wave; h < n_heads; h += 8) {
          float4 o4 = *reinterpret_cast<const float4*>(&smem.sO_sb[h][lane * 4]);
          kps::keel::tq_kv::dev_fwht128_wave32_contig(
              o4, lane, /*inverse=*/true, kps::keel::tq_kv::kFwhtSb1Salt);
          *reinterpret_cast<float4*>(out_row + static_cast<size_t>(h) * 256u + 128u + lane * 4u) = o4;
        }
        __syncthreads();
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_prefill_fa2(
    const float* __restrict__ Q_in,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ out,
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  nc_mqa256_prefill_fa2_impl<false>(
      Q_in, K_cache, V_cache, out, M, n_heads, pos_start, ancestry_mask, tree_base_pos);
}

extern "C" __global__ void __launch_bounds__(256) k_nc_mqa256_prefill_fa2_tq4(
    const float* __restrict__ Q_rot,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    float* __restrict__ out,
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  nc_mqa256_prefill_fa2_impl<true>(
      Q_rot, K_cache, V_cache, out, M, n_heads, pos_start, ancestry_mask, tree_base_pos);
}

// 34D-sparse. Hardware FP16 WMMA 16x16x16 Sparse/Causal MQA-256 TQ4 Prefill (16x KV reuse!).
// Grid: (M, 1, 1), Block: 128 (4 waves x 64 D-cols).
extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_prefill_wmma_tq4(
    const float* __restrict__ Q_rot,      // [M, 16 * 256]
    const uint8_t* __restrict__ K_cache,  // [max_ctx, 144B] TQ4
    const uint8_t* __restrict__ V_cache,  // [max_ctx, 144B] TQ4
    const int32_t* __restrict__ topk_idx, // optional [M, topk]
    float* __restrict__ out,              // [M, 16 * 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;  // 0..3
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float lut_reg = kps::keel::tq_kv::dev_tq4_lut_init(lane);

  const int32_t seq_len = pos_start + m + 1;
  const bool use_sparse = (topk_idx != nullptr && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;

  fp16_vec16_t qf[4];
  const float* qh = (l16 < n_heads)
                        ? (Q_rot + (static_cast<size_t>(m) * n_heads + l16) * 256u + wave * 64)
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

  __shared__ union {
    struct {
      fp16_t sKV[16][264];    // 8448 B
      float sS[4][16][16];    // 4096 B
    } tile;
    float sO_sb[16][128];     // 8192 B (for inverse FWHT writeback)
  } smem;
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

  // 128 threads x 16B (32 FP16s) = 16 rows x 256 dims in ONE 128-bit load per thread!
  const int32_t kv_r = tid >> 3;        // 0..15
  const int32_t chunk16 = tid & 7;      // 0..7 -> 16B nibbles = 32 dims
  const int32_t kv_sb = chunk16 >> 2;   // 0..1
  const int32_t kv_off = chunk16 << 4;  // 0..112
  const int32_t kv_d = chunk16 << 5;    // 0..224

  auto load_tile_tq4 = [&](const uint8_t* cache_ptr) __attribute__((always_inline)) {
    const int32_t tk = sT[kv_r];
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    float sc = 0.0f;
    if (tk >= 0) {
      const uint8_t* row = cache_ptr + static_cast<size_t>(tk) * kNcTq4KvRowBytes;
      pk = *reinterpret_cast<const uint4*>(row + kv_off);
      sc = dev_f16_to_f32(reinterpret_cast<const uint16_t*>(row + 128)[kv_sb]);
    }
    // Execute LUT shfl wave-uniformly across all 32 lanes (EXEC=0xFFFFFFFF).
    const uint4 u0 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.x, lut_reg, sc);
    const uint4 u1 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.y, lut_reg, sc);
    const uint4 u2 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.z, lut_reg, sc);
    const uint4 u3 = kps::keel::tq_kv::dev_tq4_unpack8_lut_f16(pk.w, lut_reg, sc);
    uint4* dst = reinterpret_cast<uint4*>(&smem.tile.sKV[kv_r][kv_d]);
    dst[0] = (tk >= 0) ? u0 : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = (tk >= 0) ? u1 : make_uint4(0u, 0u, 0u, 0u);
    dst[2] = (tk >= 0) ? u2 : make_uint4(0u, 0u, 0u, 0u);
    dst[3] = (tk >= 0) ? u3 : make_uint4(0u, 0u, 0u, 0u);
  };

  for (int32_t t0 = 0; t0 < n_attend; t0 += 16) {
    const int32_t kv_cnt = min(16, n_attend - t0);
    if (tid < 16) {
      int32_t t = -1;
      if (tid < kv_cnt) {
        t = use_sparse ? idx_row[t0 + tid] : (t0 + tid);
        if (!nc_tree_allowed(t, seq_len, m, ancestry_mask, tree_base_pos)) t = -1;
      }
      sT[tid] = t;
    }
    __syncthreads();

    load_tile_tq4(K_cache);
    __syncthreads();

    f32_vec8_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      fp16_vec16_t kf;
      __builtin_memcpy(&kf, &smem.tile.sKV[l16][wave * 64 + db * 16], 32);
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[db], kf, s_acc);
    }
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      smem.tile.sS[wave][k * 2 + lhi][l16] = s_acc[k];
    }
    __syncthreads();

    if (tid < 16) {
      const int32_t h = tid;
      float sc[16];
      float tmax = -1e30f;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        if (sT[j] >= 0) {
          const float v = smem.tile.sS[0][h][j] + smem.tile.sS[1][h][j] +
                          smem.tile.sS[2][h][j] + smem.tile.sS[3][h][j];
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
    __syncthreads();

    load_tile_tq4(V_cache);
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
      for (int32_t j = 0; j < 16; ++j) vf[j] = smem.tile.sKV[j][d_col];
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
  float* out_row = out + static_cast<size_t>(m) * n_heads * 256u;
  const int32_t sb = wave >> 1;  // 0 for waves 0..1 (d=0..127), 1 for waves 2..3 (d=128..255)
  const int32_t ws = wave & 1;

  if (sb == 0) {
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      const int32_t d_sb = ws * 64 + db * 16 + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t h = k * 2 + lhi;
        if (h < n_heads) smem.sO_sb[h][d_sb] = o_acc[db][k] * invs[k];
      }
    }
  }
  __syncthreads();
  for (int32_t h = wave; h < n_heads; h += 4) {
    float4 o4 = *reinterpret_cast<const float4*>(&smem.sO_sb[h][lane * 4]);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(o4, lane, /*inverse=*/true);
    *reinterpret_cast<float4*>(out_row + static_cast<size_t>(h) * 256u + lane * 4u) = o4;
  }
  __syncthreads();

  if (sb == 1) {
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      const int32_t d_sb = ws * 64 + db * 16 + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t h = k * 2 + lhi;
        if (h < n_heads) smem.sO_sb[h][d_sb] = o_acc[db][k] * invs[k];
      }
    }
  }
  __syncthreads();
  for (int32_t h = wave; h < n_heads; h += 4) {
    float4 o4 = *reinterpret_cast<const float4*>(&smem.sO_sb[h][lane * 4]);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        o4, lane, /*inverse=*/true, kps::keel::tq_kv::kFwhtSb1Salt);
    *reinterpret_cast<float4*>(out_row + static_cast<size_t>(h) * 256u + 128u + lane * 4u) = o4;
  }
}

// 34E. FlashDecoding Split-K Attention (All 16 Q-heads via WMMA, n_attend >= 256!).
// Grid: (n_splits, M_or_B, 1), Block: 128. Writes part_m, part_l, part_o.
template <bool kTq4>
__device__ __forceinline__ void nc_mqa256_flash_split_single_impl(
    const float* __restrict__ Q_in,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ part_m,     // [M, n_splits, 16]
    float* __restrict__ part_l,     // [M, n_splits, 16]
    float* __restrict__ part_o,     // [M, n_splits, n_heads, 256]
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk,
    int32_t n_splits,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) noexcept {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (sk >= n_splits || m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float lut_reg = kTq4 ? kps::keel::tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  const int32_t seq_len = pos_start + m + 1;
  const bool use_sparse = (topk_idx != nullptr && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(m) * topk) : nullptr;
  const int32_t i_begin = static_cast<int32_t>((static_cast<int64_t>(n_attend) * sk) / n_splits);
  const int32_t i_end = static_cast<int32_t>((static_cast<int64_t>(n_attend) * (sk + 1)) / n_splits);

  const size_t ml_base = (static_cast<size_t>(m) * n_splits + sk) * 16u;
  float* po_row = part_o + (static_cast<size_t>(m) * n_splits + sk) * n_heads * 256u;

  if (i_begin >= i_end) {
    if (tid < 16) {
      part_m[ml_base + tid] = -1e30f;
      part_l[ml_base + tid] = 0.0f;
    }
    return;
  }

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

  for (int32_t t0 = i_begin; t0 < i_end; t0 += 16) {
    const int32_t kv_cnt = min(16, i_end - t0);
    if (tid < 16) {
      int32_t t = -1;
      if (tid < kv_cnt) {
        t = use_sparse ? idx_row[t0 + tid] : (t0 + tid);
        if (!nc_tree_allowed(t, seq_len, m, ancestry_mask, tree_base_pos)) t = -1;
      }
      sT[tid] = t;
    }
    __syncthreads();

    if constexpr (kTq4) {
      nc_tq4_unpack_sKV_128(sKV, reinterpret_cast<const uint8_t*>(K_cache), sT, wave, lane, lut_reg);
    } else {
      nc_load_fp16_sKV_128(sKV, reinterpret_cast<const uint16_t*>(K_cache), sT, tid);
    }
    __syncthreads();

    nc_mqa256_wmma_qkt_softmax_128(
        qf, sKV, sT, sS, sP, sMax, sSum, sAlpha, tid, wave, l16, lhi);

    if constexpr (kTq4) {
      nc_tq4_unpack_sKV_128(sKV, reinterpret_cast<const uint8_t*>(V_cache), sT, wave, lane, lut_reg);
    } else {
      nc_load_fp16_sKV_128(sKV, reinterpret_cast<const uint16_t*>(V_cache), sT, tid);
    }
    __syncthreads();

    nc_mqa256_wmma_pv_128(o_acc, sKV, sP, sAlpha, wave, l16, lhi);
    __syncthreads();
  }

  if (tid < 16) {
    part_m[ml_base + tid] = sMax[tid];
    part_l[ml_base + tid] = sSum[tid];
  }
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t h = k * 2 + lhi;
      if (h < n_heads) po_row[static_cast<size_t>(h) * 256u + d_col] = o_acc[db][k];
    }
  }
}

template <bool kTq4>
__device__ __forceinline__ void nc_mqa256_flash_split_slots_impl(
    const float* __restrict__ Q_in,
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_row_arr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_heads,
    int32_t topk,
    int32_t n_splits) noexcept {
  using kps::keel::gpu_compat::fp16_t;
  using kps::keel::gpu_compat::fp16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t sk = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (sk >= n_splits || m >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float lut_reg = kTq4 ? kps::keel::tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  const int32_t seq_len = pos_arr[m] + 1;
  const int32_t trow = (topk_idx && topk_row_arr) ? topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && seq_len > topk);
  const int32_t n_attend = use_sparse ? topk : seq_len;
  const int32_t* idx_row = use_sparse ? (topk_idx + static_cast<size_t>(trow) * topk) : nullptr;
  const int32_t i_begin = static_cast<int32_t>((static_cast<int64_t>(n_attend) * sk) / n_splits);
  const int32_t i_end = static_cast<int32_t>((static_cast<int64_t>(n_attend) * (sk + 1)) / n_splits);

  const size_t ml_base = (static_cast<size_t>(m) * n_splits + sk) * 16u;
  float* po_row = part_o + (static_cast<size_t>(m) * n_splits + sk) * n_heads * 256u;

  if (i_begin >= i_end) {
    if (tid < 16) {
      part_m[ml_base + tid] = -1e30f;
      part_l[ml_base + tid] = 0.0f;
    }
    return;
  }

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

  const uint64_t kp = k_ptrs[m];
  const uint64_t vp = v_ptrs[m];

  for (int32_t t0 = i_begin; t0 < i_end; t0 += 16) {
    const int32_t kv_cnt = min(16, i_end - t0);
    if (tid < 16) {
      int32_t t = -1;
      if (tid < kv_cnt) {
        t = use_sparse ? idx_row[t0 + tid] : (t0 + tid);
        if (t < 0 || t >= seq_len) t = -1;
      }
      sT[tid] = t;
    }
    __syncthreads();

    if constexpr (kTq4) {
      nc_tq4_unpack_sKV_128(sKV, reinterpret_cast<const uint8_t*>(kp), sT, wave, lane, lut_reg);
    } else {
      nc_load_fp16_sKV_128(sKV, reinterpret_cast<const uint16_t*>(kp), sT, tid);
    }
    __syncthreads();

    nc_mqa256_wmma_qkt_softmax_128(
        qf, sKV, sT, sS, sP, sMax, sSum, sAlpha, tid, wave, l16, lhi);

    if constexpr (kTq4) {
      nc_tq4_unpack_sKV_128(sKV, reinterpret_cast<const uint8_t*>(vp), sT, wave, lane, lut_reg);
    } else {
      nc_load_fp16_sKV_128(sKV, reinterpret_cast<const uint16_t*>(vp), sT, tid);
    }
    __syncthreads();

    nc_mqa256_wmma_pv_128(o_acc, sKV, sP, sAlpha, wave, l16, lhi);
    __syncthreads();
  }

  if (tid < 16) {
    part_m[ml_base + tid] = sMax[tid];
    part_l[ml_base + tid] = sSum[tid];
  }
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_col = wave * 64 + db * 16 + l16;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t h = k * 2 + lhi;
      if (h < n_heads) po_row[static_cast<size_t>(h) * 256u + d_col] = o_acc[db][k];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_flash_split(
    const float* __restrict__ Q_in,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk,
    int32_t n_splits,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  nc_mqa256_flash_split_single_impl<false>(
      Q_in, K_cache, V_cache, topk_idx, part_m, part_l, part_o,
      M, n_heads, pos_start, topk, n_splits, ancestry_mask, tree_base_pos);
}

extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_flash_split_tq4(
    const float* __restrict__ Q_rot,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const int32_t* __restrict__ topk_idx,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t M,
    int32_t n_heads,
    int32_t pos_start,
    int32_t topk,
    int32_t n_splits,
    const uint32_t* __restrict__ ancestry_mask,
    int32_t tree_base_pos) {
  nc_mqa256_flash_split_single_impl<true>(
      Q_rot, K_cache, V_cache, topk_idx, part_m, part_l, part_o,
      M, n_heads, pos_start, topk, n_splits, ancestry_mask, tree_base_pos);
}

extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_flash_split_slots(
    const float* __restrict__ Q_in,
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_row_arr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_heads,
    int32_t topk,
    int32_t n_splits) {
  nc_mqa256_flash_split_slots_impl<false>(
      Q_in, k_ptrs, v_ptrs, pos_arr, topk_idx, topk_row_arr, part_m, part_l, part_o,
      B, n_heads, topk, n_splits);
}

extern "C" __global__ void __launch_bounds__(128) k_nc_mqa256_flash_split_slots_tq4(
    const float* __restrict__ Q_rot,
    const uint64_t* __restrict__ k_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_row_arr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_heads,
    int32_t topk,
    int32_t n_splits) {
  nc_mqa256_flash_split_slots_impl<true>(
      Q_rot, k_ptrs, v_ptrs, pos_arr, topk_idx, topk_row_arr, part_m, part_l, part_o,
      B, n_heads, topk, n_splits);
}

// 34F. FlashDecoding Split-K Log-Sum-Exp Combine (+ Optional Inverse FWHT-128 for TQ4).
// Grid: (n_heads, M, 1), Block: 64 (Wave 0 = sb0 0..127, Wave 1 = sb1 128..255).
extern "C" __global__ void __launch_bounds__(64) k_nc_mqa256_flash_combine(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int32_t M,
    int32_t n_heads,
    int32_t n_splits,
    int32_t apply_inv_fwht) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t sb = tid >> 5;
  const int32_t lane = tid & 31;

  float global_m = -1e30f;
  for (int32_t sk = 0; sk < n_splits; ++sk) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_splits + sk) * 16u + h;
    if (part_l[ml_idx] > 0.0f) global_m = fmaxf(global_m, part_m[ml_idx]);
  }

  float sum_l = 0.0f;
  float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t d_in_head = static_cast<size_t>(sb) * 128u + lane * 4u;
  for (int32_t sk = 0; sk < n_splits; ++sk) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_splits + sk) * 16u + h;
    const float l_sk = part_l[ml_idx];
    if (l_sk <= 0.0f) continue;
    const float w = expf(part_m[ml_idx] - global_m);
    sum_l = fmaf(l_sk, w, sum_l);
    const size_t po_off =
        ((static_cast<size_t>(m) * n_splits + sk) * n_heads + h) * 256u + d_in_head;
    const float4 v4 = *reinterpret_cast<const float4*>(part_o + po_off);
    acc_o.x = fmaf(v4.x, w, acc_o.x);
    acc_o.y = fmaf(v4.y, w, acc_o.y);
    acc_o.z = fmaf(v4.z, w, acc_o.z);
    acc_o.w = fmaf(v4.w, w, acc_o.w);
  }

  const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
  acc_o.x *= inv_l;
  acc_o.y *= inv_l;
  acc_o.z *= inv_l;
  acc_o.w *= inv_l;
  if (apply_inv_fwht != 0) {
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        acc_o, lane, /*inverse=*/true, sb ? kps::keel::tq_kv::kFwhtSb1Salt : 0u);
  }
  *reinterpret_cast<float4*>(
      out + (static_cast<size_t>(m) * n_heads + h) * 256u + d_in_head) = acc_o;
}

// 35. Wave32 INT8 WMMA 16x64 SOA Q8_0 GEMM for 5 <= M <= 16 (SoloSpec draft & tree verify).
// Grid: (ceil(N / 64), 1, 1), Block: 128 (4 waves x 16 cols = 64 N-cols, 5.6 KiB LDS).
extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q8_iu8_wmma16(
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
  if (M <= 0) return;
  nc_q8_iu8_wmma_body<16, false>(W_qs, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

// 34A2. Ultra-Fast Draft-Only Q4_0 SoA Hardware INT8 WMMA (K_TILE=256 = 8 Q4 blocks = 128B/row!).
// Weight nibbles store u = q + 8 in [0..15] (j and j+16 packed per byte); decoded to exact signed int8
// in 2 ALU ops with zero carry: ((u & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080.
// Grid: (ceil(N / 128), ceil(M / MTILE), 1), Block: 256.
template <int32_t MTILE>
__device__ __forceinline__ void nc_q4_iu8_wmma_body(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t bn = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_n = bn * 128;
  const int32_t tile_m = bm * MTILE;
  if (tile_n >= N || tile_m >= M) return;

  constexpr int32_t IM = (MTILE == 16) ? 1 : 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..7
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;  // 0..112
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);

  // LDS: 24.5 KiB (M16), 29.0 KiB (M32) -> 2 WG/CU, 0 bank conflicts, 0 spills.
  __shared__ uint4 sA[MTILE][16];
  __shared__ uint4 sB[128][8];
  __shared__ float sAd[MTILE][8];
  __shared__ uint16_t sBd[128][16];

  f32_vec8_t acc[IM];
#pragma unroll
  for (int i = 0; i < IM; ++i) acc[i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t r0 = tid >> 3;         // 0..31
  const int32_t c8 = tid & 7;          // 0..7 (16B = 1 Q4_0 block per thread, 128B/row!)
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t ar = tid >> 4;         // 0..15
  const int32_t ac = tid & 15;         // 0..15 (16B/thread = 256B/row)
  const int32_t a_sw = ac ^ (ar & 7);
  const int32_t sub_ba = ac >> 1;      // 0..7
  const int32_t ad_r = tid >> 3;       // 0..31
  const int32_t ad_sb = tid & 7;       // 0..7
  const int32_t bd_r = tid >> 1;       // 0..127
  const int32_t bd_h = tid & 1;        // 0..1
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 32 + r0;
  const int32_t gn2 = tile_n + 64 + r0;
  const int32_t gn3 = tile_n + 96 + r0;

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
                        float& ad_v, uint4& wd_vec, uint16_t (&wd_s)[4])
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(8, nblk - b0);
    const size_t w_off = static_cast<size_t>(b0 << 4) + static_cast<size_t>(c8 << 4);
    const bool in_w = (c8 < blk_cnt);
    const int32_t k0_a = (b0 << 5) + (ac << 4);
    const bool in_a = (sub_ba < blk_cnt);
    xa0 = ((tile_m + ar) < M && in_a)
              ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(tile_m + ar) * K + k0_a)
              : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (MTILE == 32) {
      xa1 = ((tile_m + 16 + ar) < M && in_a)
                ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(tile_m + 16 + ar) * K + k0_a)
                : make_uint4(0u, 0u, 0u, 0u);
    } else {
      xa1 = make_uint4(0u, 0u, 0u, 0u);
    }
    wb0 = (gn0 < N && in_w) ? *reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gn0) * w_row_bytes + w_off) : make_uint4(0u, 0u, 0u, 0u);
    wb1 = (gn1 < N && in_w) ? *reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gn1) * w_row_bytes + w_off) : make_uint4(0u, 0u, 0u, 0u);
    wb2 = (gn2 < N && in_w) ? *reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gn2) * w_row_bytes + w_off) : make_uint4(0u, 0u, 0u, 0u);
    wb3 = (gn3 < N && in_w) ? *reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gn3) * w_row_bytes + w_off) : make_uint4(0u, 0u, 0u, 0u);
    ad_v = (ad_r < MTILE && (tile_m + ad_r) < M && ad_sb < blk_cnt)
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
      const int32_t d0 = bd_h << 2;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        wd_s[j] = ((tile_n + bd_r) < N && (d0 + j) < blk_cnt)
                      ? W_d[static_cast<size_t>(tile_n + bd_r) * d_row_stride + b0 + d0 + j]
                      : 0u;
      }
    }
  };

  uint4 xa0, xa1, wb0, wb1, wb2, wb3, wd_vec = make_uint4(0u, 0u, 0u, 0u);
  float ad_v = 0.0f;
  uint16_t wd_s[4] = {0u, 0u, 0u, 0u};
  fetch_tile(0, true, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s);

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
  auto q4_to_i8 = [](uint32_t nib) __attribute__((always_inline)) -> int32_t {
    return static_cast<int32_t>((nib + 0x78787878u) ^ 0x80808080u);
  };

#pragma unroll 1
  for (int32_t bs = 0; bs < nblk; bs += 8) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(8, nblk - b0);
    const bool store_wd = fast_d16 && ((bs & 15) == 0);

    sA[ar][a_sw] = xa0;
    if constexpr (MTILE == 32) sA[16 + ar][a_sw] = xa1;
    sB[r0][st_sw] = wb0;
    sB[32 + r0][st_sw] = wb1;
    sB[64 + r0][st_sw] = wb2;
    sB[96 + r0][st_sw] = wb3;
    if (ad_r < MTILE) sAd[ad_r][ad_sb] = ad_v;
    if (store_wd) {
      *reinterpret_cast<uint4*>(&sBd[bd_r][bd_h << 3]) = wd_vec;
    } else if (!fast_d16) {
      const int32_t d0 = bd_h << 2;
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) sBd[bd_r][d0 + j] = wd_s[j];
    }
    __syncthreads();

    if (bs + 8 < nblk) {
      fetch_tile(bs + 8, ((bs + 8) & 15) == 0, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s);
    }

    const int32_t bd_base = fast_d16 ? (bs & 15) : 0;
#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const uint4 bw = sB[wn + l16][sb ^ sw_l];
      constexpr uint32_t kM = 0x0F0F0F0Fu;
      const i32_vec4_t b_lo = {q4_to_i8(bw.x & kM), q4_to_i8(bw.y & kM),
                               q4_to_i8(bw.z & kM), q4_to_i8(bw.w & kM)};
      const i32_vec4_t b_hi = {q4_to_i8((bw.x >> 4u) & kM), q4_to_i8((bw.y >> 4u) & kM),
                               q4_to_i8((bw.z >> 4u) & kM), q4_to_i8((bw.w >> 4u) & kM)};
      const float wd = dev_f16_to_f32(sBd[wn + l16][bd_base + sb]);
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
#pragma unroll
      for (int32_t i = 0; i < IM; ++i) {
        const i32_vec4_t a_lo = to_i32x4(sA[i * 16 + l16][c_lo]);
        const i32_vec4_t a_hi = to_i32x4(sA[i * 16 + l16][c_hi]);
        i32_vec8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b_lo, z, false);
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b_hi, z, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const float xd = sAd[i * 16 + k * 2 + lhi][sb];
          acc[i][k] = fmaf(wd * xd, static_cast<float>(z[k]), acc[i][k]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t out_n = tile_n + wn + l16;
  if (out_n < N) {
#pragma unroll
    for (int32_t i = 0; i < IM; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + i * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * N + out_n;
          const float v = acc[i][k];
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q4_iu8_wmma16(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_iu8_wmma_body<16>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q4_iu8_wmma32(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_iu8_wmma_body<32>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

__device__ __forceinline__ int32_t nc_q4_nib4_to_i8x4(uint32_t nib) noexcept {
  return static_cast<int32_t>((nib + 0x78787878u) ^ 0x80808080u);
}

// Low-M (M = 1..8) 2-Rows-Per-Wave SOA Q4_0 x Q8_1 sdot4 GEMV (1 lane = 1 Q4_0 block = 32 elems).
// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
template <int32_t MAX_M>
__device__ __forceinline__ void nc_q4_gemv_body(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) noexcept {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t n0 = wave_gid * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const size_t w_row_u4 = static_cast<size_t>(nblk);
  const uint4* wq0 = reinterpret_cast<const uint4*>(W_q4) + static_cast<size_t>(n0) * w_row_u4;
  const uint4* wq1 = has1 ? (wq0 + w_row_u4) : wq0;
  const uint16_t* wd0 = W_d + static_cast<size_t>(n0) * d_row_stride;
  const uint16_t* wd1 = has1 ? (wd0 + d_row_stride) : wd0;

  int32_t b_start = 0;
  if ((nblk & 31) == 0 && nblk >= 64) {
    const int32_t n_g32 = nblk >> 5;
    b_start = ((n_g32 >= 4) ? (wave_gid & 3) : (wave_gid % n_g32)) << 5;
  } else if ((nblk & 15) == 0 && nblk >= 48) {
    b_start = (wave_gid % 3) << 4;
  }
  constexpr uint32_t kM = 0x0F0F0F0Fu;

  float a0[MAX_M];
  float a1[MAX_M];
#pragma unroll
  for (int32_t m = 0; m < MAX_M; ++m) {
    a0[m] = 0.0f;
    a1[m] = 0.0f;
  }

  auto unpack_q4 = [&](uint4 bw, uint4& lo, uint4& hi) __attribute__((always_inline)) {
    lo = make_uint4(
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4(bw.x & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4(bw.y & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4(bw.z & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4(bw.w & kM)));
    hi = make_uint4(
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4((bw.x >> 4u) & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4((bw.y >> 4u) & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4((bw.z >> 4u) & kM)),
        static_cast<uint32_t>(nc_q4_nib4_to_i8x4((bw.w >> 4u) & kM)));
  };

  auto step_b = [&](int32_t b) __attribute__((always_inline)) {
    uint4 b0_lo, b0_hi;
    unpack_q4(wq0[b], b0_lo, b0_hi);
    const float d0 = dev_f16_to_f32(wd0[b]);
    uint4 b1_lo, b1_hi;
    float d1 = 0.0f;
    if (has1) {
      unpack_q4(wq1[b], b1_lo, b1_hi);
      d1 = dev_f16_to_f32(wd1[b]);
    }
    const int32_t x_lo_idx = b << 1;
#pragma unroll
    for (int32_t m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* xm = reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(m) * K);
        const uint4 xv_lo = xm[x_lo_idx];
        const uint4 xv_hi = xm[x_lo_idx + 1];
        const float xs = X_d[static_cast<size_t>(m) * nblk + b];
        const int32_t s0 = dev_sdot16(b0_lo, xv_lo) + dev_sdot16(b0_hi, xv_hi);
        a0[m] = fmaf(d0 * xs, static_cast<float>(s0), a0[m]);
        if (has1) {
          const int32_t s1 = dev_sdot16(b1_lo, xv_lo) + dev_sdot16(b1_hi, xv_hi);
          a1[m] = fmaf(d1 * xs, static_cast<float>(s1), a1[m]);
        }
      }
    }
  };

#pragma unroll 1
  for (int32_t b = b_start + lane; b < nblk; b += 32) step_b(b);
#pragma unroll 1
  for (int32_t b = lane; b < b_start; b += 32) step_b(b);

#pragma unroll
  for (int32_t m = 0; m < MAX_M; ++m) {
    if (m < M) {
      const float s0 = nc_wave_sum(a0[m]);
      const float s1 = has1 ? nc_wave_sum(a1[m]) : 0.0f;
      if (lane == 0) {
        const size_t i0 = static_cast<size_t>(m) * N + n0;
        Y[i0] = add_residual ? (Y[i0] + s0) : s0;
        if (has1) Y[i0 + 1] = add_residual ? (Y[i0 + 1] + s1) : s1;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) k_nc_q4_gemv_m1(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  nc_q4_gemv_body<1>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, 1, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(128) k_nc_q4_gemv_m4(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_gemv_body<4>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(128) k_nc_q4_gemv_m8(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_gemv_body<8>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

// High-M (MTILE = 48 or 64) IU8 WMMA SOA Q4_0 x Q8_1 GEMM with K_STEP = 4 blocks (128 K-elems).
// LDS: 16.75 KiB (M48), 19.0 KiB (M64) -> 2 WG/CU, 0 bank conflicts, 0 spills.
template <int32_t MTILE>
__device__ __forceinline__ void nc_q4_iu8_wmma_hi_body(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t bn = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_n = bn * 128;
  const int32_t tile_m = bm * MTILE;
  if (tile_n >= N || tile_m >= M) return;

  constexpr int32_t IM = MTILE / 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l8 = l16 & 7;
  const int32_t sw_l4 = l16 & 3;
  const int32_t nblk = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[MTILE][8];
  __shared__ uint4 sB[128][4];
  __shared__ float sAd[MTILE][4];
  __shared__ uint16_t sBd[128][4];

  f32_vec8_t acc[IM];
#pragma unroll
  for (int32_t i = 0; i < IM; ++i) acc[i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t ar = tid >> 3;         // 0..31
  const int32_t ac = tid & 7;          // 0..7 (16B/thread = 128B/row = 4 blocks)
  const int32_t a_sw = ac ^ (ar & 7);
  const int32_t sub_ba = ac >> 1;      // 0..3
  const int32_t br = tid >> 2;         // 0..63
  const int32_t bc = tid & 3;          // 0..3 (16B = 1 Q4_0 block)
  const int32_t b_sw = bc ^ (br & 3);
  const int32_t bd_r = tid >> 1;       // 0..127
  const int32_t bd_h = tid & 1;        // 0..1

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

#pragma unroll 1
  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
    const bool in_a = (sub_ba < blk_cnt);
    const int32_t k0_a = (b0 << 5) + (ac << 4);
    sA[ar][a_sw] = ((tile_m + ar) < M && in_a)
                       ? *reinterpret_cast<const uint4*>(X_qs + static_cast<size_t>(tile_m + ar) * K + k0_a)
                       : make_uint4(0u, 0u, 0u, 0u);
    if (32 + ar < MTILE) {
      sA[32 + ar][a_sw] = ((tile_m + 32 + ar) < M && in_a)
                              ? *reinterpret_cast<const uint4*>(
                                    X_qs + static_cast<size_t>(tile_m + 32 + ar) * K + k0_a)
                              : make_uint4(0u, 0u, 0u, 0u);
    }

    const bool in_w = (bc < blk_cnt);
    const size_t w_off = static_cast<size_t>(b0 + bc) << 4;
    sB[br][b_sw] = ((tile_n + br) < N && in_w)
                       ? *reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(tile_n + br) * w_row_bytes + w_off)
                       : make_uint4(0u, 0u, 0u, 0u);
    sB[64 + br][b_sw] = ((tile_n + 64 + br) < N && in_w)
                            ? *reinterpret_cast<const uint4*>(
                                  W_q4 + static_cast<size_t>(tile_n + 64 + br) * w_row_bytes + w_off)
                            : make_uint4(0u, 0u, 0u, 0u);

    if (br < MTILE) {
      sAd[br][bc] = ((tile_m + br) < M && in_w)
                        ? X_d[static_cast<size_t>(tile_m + br) * nblk + b0 + bc]
                        : 0.0f;
    }
    const int32_t d0 = bd_h << 1;
    const int32_t gn_d = tile_n + bd_r;
    sBd[bd_r][d0 + 0] = (gn_d < N && (d0 + 0) < blk_cnt)
                            ? W_d[static_cast<size_t>(gn_d) * d_row_stride + b0 + d0 + 0]
                            : 0u;
    sBd[bd_r][d0 + 1] = (gn_d < N && (d0 + 1) < blk_cnt)
                            ? W_d[static_cast<size_t>(gn_d) * d_row_stride + b0 + d0 + 1]
                            : 0u;
    __syncthreads();

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const uint4 bw = sB[wn + l16][sb ^ sw_l4];
      constexpr uint32_t kM = 0x0F0F0F0Fu;
      const i32_vec4_t b_lo = {nc_q4_nib4_to_i8x4(bw.x & kM), nc_q4_nib4_to_i8x4(bw.y & kM),
                               nc_q4_nib4_to_i8x4(bw.z & kM), nc_q4_nib4_to_i8x4(bw.w & kM)};
      const i32_vec4_t b_hi = {nc_q4_nib4_to_i8x4((bw.x >> 4u) & kM), nc_q4_nib4_to_i8x4((bw.y >> 4u) & kM),
                               nc_q4_nib4_to_i8x4((bw.z >> 4u) & kM), nc_q4_nib4_to_i8x4((bw.w >> 4u) & kM)};
      const float wd = dev_f16_to_f32(sBd[wn + l16][sb]);
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l8;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l8;
#pragma unroll
      for (int32_t i = 0; i < IM; ++i) {
        const i32_vec4_t a_lo = to_i32x4(sA[i * 16 + l16][c_lo]);
        const i32_vec4_t a_hi = to_i32x4(sA[i * 16 + l16][c_hi]);
        i32_vec8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b_lo, z, false);
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b_hi, z, false);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const float xd = sAd[i * 16 + k * 2 + lhi][sb];
          acc[i][k] = fmaf(wd * xd, static_cast<float>(z[k]), acc[i][k]);
        }
      }
    }
    __syncthreads();
  }

  const int32_t out_n = tile_n + wn + l16;
  if (out_n < N) {
#pragma unroll
    for (int32_t i = 0; i < IM; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + i * 16 + k * 2 + lhi;
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * N + out_n;
          const float v = acc[i][k];
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q4_iu8_wmma48(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_iu8_wmma_hi_body<48>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_q4_iu8_wmma64(
    const uint8_t* __restrict__ W_q4,
    const uint16_t* __restrict__ W_d,
    int32_t d_row_stride,
    const int8_t* __restrict__ X_qs,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  if (M <= 0) return;
  nc_q4_iu8_wmma_hi_body<64>(W_q4, W_d, d_row_stride, X_qs, X_d, Y, M, N, K, add_residual);
}

// ===========================================================================
// 35. Fast BF16 Trunk Kernels for BF16-Pinned GDP / Indexer / Mouth Tensors
//     (k_nc_bf16_multi_proj, k_nc_bf16_wmma16, k_nc_bf16_wmma64_supertile)
// ===========================================================================

__device__ __forceinline__ float nc_dot_bf16x4(uint2 p2, float4 xv) noexcept {
  const float f0 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x & 0xffffu));
  const float f1 = dev_bf16_to_f32(static_cast<uint16_t>(p2.x >> 16u));
  const float f2 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y & 0xffffu));
  const float f3 = dev_bf16_to_f32(static_cast<uint16_t>(p2.y >> 16u));
  return fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
}

// 35A. Fused Multi-Projection BF16 GEMV for M=1..4 (2 rows/wave, 128-bit uint4 loads + K-stagger).
// Fuses all 6 GDP BF16 projections (Q,K,V,alpha,beta,gate) into 1 launch, deleting 160 launches/tok!
// Grid: (ceil(total_N / 8), 1, 1), Block: 128 (4 waves x 2 rows = 8 rows/WG).
extern "C" __global__ void __launch_bounds__(128, 6) k_nc_bf16_multi_proj(
    const uint16_t* __restrict__ W0, float* __restrict__ Y0, int32_t N0,
    const uint16_t* __restrict__ W1, float* __restrict__ Y1, int32_t N1,
    const uint16_t* __restrict__ W2, float* __restrict__ Y2, int32_t N2,
    const uint16_t* __restrict__ W3, float* __restrict__ Y3, int32_t N3,
    const uint16_t* __restrict__ W4, float* __restrict__ Y4, int32_t N4,
    const uint16_t* __restrict__ W5, float* __restrict__ Y5, int32_t N5,
    const float* __restrict__ X,
    int32_t M,
    int32_t K) {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t g_row = wave_gid * 2;

  const uint16_t* W = nullptr;
  float* Y = nullptr;
  int32_t n0 = 0;
  int32_t N_out = 0;

  int32_t off = 0;
  if (g_row < off + N0) { W = W0; Y = Y0; n0 = g_row - off; N_out = N0; }
  else if (off += N0, g_row < off + N1) { W = W1; Y = Y1; n0 = g_row - off; N_out = N1; }
  else if (off += N1, g_row < off + N2) { W = W2; Y = Y2; n0 = g_row - off; N_out = N2; }
  else if (off += N2, g_row < off + N3) { W = W3; Y = Y3; n0 = g_row - off; N_out = N3; }
  else if (off += N3, g_row < off + N4) { W = W4; Y = Y4; n0 = g_row - off; N_out = N4; }
  else if (off += N4, g_row < off + N5) { W = W5; Y = Y5; n0 = g_row - off; N_out = N5; }
  else { return; }

  const bool has1 = (n0 + 1 < N_out);
  const uint16_t* w0 = W + static_cast<size_t>(n0) * static_cast<size_t>(K);
  const uint16_t* w1 = has1 ? (w0 + static_cast<size_t>(K)) : w0;
  const int32_t n256 = K >> 8;
  const int32_t c_start = ((K & 255) == 0 && n256 >= 8) ? ((wave_gid & 7) << 8)
                        : ((K & 255) == 0 && n256 >= 4) ? ((wave_gid & 3) << 8) : 0;

  if (M == 1) {
    float a0 = 0.0f, a1 = 0.0f;
    int32_t s = 0;
#pragma unroll 1
    for (; s + 256 + lane * 8 < K; s += 512) {
      int32_t col0 = c_start + s + lane * 8;
      if (col0 >= K) col0 -= K;
      int32_t col1 = col0 + 256;
      if (col1 >= K) col1 -= K;
      const uint4 p0a = *reinterpret_cast<const uint4*>(w0 + col0);
      const uint4 p1a = *reinterpret_cast<const uint4*>(w1 + col0);
      const float4 xv0a = *reinterpret_cast<const float4*>(X + col0);
      const float4 xv1a = *reinterpret_cast<const float4*>(X + col0 + 4);
      const uint4 p0b = *reinterpret_cast<const uint4*>(w0 + col1);
      const uint4 p1b = *reinterpret_cast<const uint4*>(w1 + col1);
      const float4 xv0b = *reinterpret_cast<const float4*>(X + col1);
      const float4 xv1b = *reinterpret_cast<const float4*>(X + col1 + 4);
      a0 += nc_dot_bf16x4(make_uint2(p0a.x, p0a.y), xv0a) + nc_dot_bf16x4(make_uint2(p0a.z, p0a.w), xv1a);
      a1 += nc_dot_bf16x4(make_uint2(p1a.x, p1a.y), xv0a) + nc_dot_bf16x4(make_uint2(p1a.z, p1a.w), xv1a);
      a0 += nc_dot_bf16x4(make_uint2(p0b.x, p0b.y), xv0b) + nc_dot_bf16x4(make_uint2(p0b.z, p0b.w), xv1b);
      a1 += nc_dot_bf16x4(make_uint2(p1b.x, p1b.y), xv0b) + nc_dot_bf16x4(make_uint2(p1b.z, p1b.w), xv1b);
    }
    for (; s + lane * 8 < K; s += 256) {
      int32_t col = c_start + s + lane * 8;
      if (col >= K) col -= K;
      const uint4 p0 = *reinterpret_cast<const uint4*>(w0 + col);
      const uint4 p1 = *reinterpret_cast<const uint4*>(w1 + col);
      const float4 xv0 = *reinterpret_cast<const float4*>(X + col);
      const float4 xv1 = *reinterpret_cast<const float4*>(X + col + 4);
      a0 += nc_dot_bf16x4(make_uint2(p0.x, p0.y), xv0) + nc_dot_bf16x4(make_uint2(p0.z, p0.w), xv1);
      a1 += nc_dot_bf16x4(make_uint2(p1.x, p1.y), xv0) + nc_dot_bf16x4(make_uint2(p1.z, p1.w), xv1);
    }
    a0 = nc_wave_sum(a0);
    a1 = nc_wave_sum(a1);
    if (lane == 0) {
      Y[n0] = a0;
      if (has1) Y[n0 + 1] = a1;
    }
    return;
  }

  const float* x0 = X;
  const float* x1 = (M > 1) ? (X + static_cast<size_t>(K)) : x0;
  const float* x2 = (M > 2) ? (X + 2u * static_cast<size_t>(K)) : x0;
  const float* x3 = (M > 3) ? (X + 3u * static_cast<size_t>(K)) : x0;
  float a0[4] = {0.f, 0.f, 0.f, 0.f};
  float a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t s = 0; s + lane * 8 < K; s += 256) {
    int32_t col = c_start + s + lane * 8;
    if (col >= K) col -= K;
    const uint4 p0 = *reinterpret_cast<const uint4*>(w0 + col);
    const uint4 p1 = has1 ? *reinterpret_cast<const uint4*>(w1 + col) : p0;
    const uint2 p0a = make_uint2(p0.x, p0.y), p0b = make_uint2(p0.z, p0.w);
    const uint2 p1a = make_uint2(p1.x, p1.y), p1b = make_uint2(p1.z, p1.w);

    const float4 xv0a = *reinterpret_cast<const float4*>(x0 + col);
    const float4 xv0b = *reinterpret_cast<const float4*>(x0 + col + 4);
    a0[0] += nc_dot_bf16x4(p0a, xv0a) + nc_dot_bf16x4(p0b, xv0b);
    if (has1) a1[0] += nc_dot_bf16x4(p1a, xv0a) + nc_dot_bf16x4(p1b, xv0b);
    if (M > 1) {
      const float4 xv1a = *reinterpret_cast<const float4*>(x1 + col);
      const float4 xv1b = *reinterpret_cast<const float4*>(x1 + col + 4);
      a0[1] += nc_dot_bf16x4(p0a, xv1a) + nc_dot_bf16x4(p0b, xv1b);
      if (has1) a1[1] += nc_dot_bf16x4(p1a, xv1a) + nc_dot_bf16x4(p1b, xv1b);
    }
    if (M > 2) {
      const float4 xv2a = *reinterpret_cast<const float4*>(x2 + col);
      const float4 xv2b = *reinterpret_cast<const float4*>(x2 + col + 4);
      a0[2] += nc_dot_bf16x4(p0a, xv2a) + nc_dot_bf16x4(p0b, xv2b);
      if (has1) a1[2] += nc_dot_bf16x4(p1a, xv2a) + nc_dot_bf16x4(p1b, xv2b);
    }
    if (M > 3) {
      const float4 xv3a = *reinterpret_cast<const float4*>(x3 + col);
      const float4 xv3b = *reinterpret_cast<const float4*>(x3 + col + 4);
      a0[3] += nc_dot_bf16x4(p0a, xv3a) + nc_dot_bf16x4(p0b, xv3b);
      if (has1) a1[3] += nc_dot_bf16x4(p1a, xv3a) + nc_dot_bf16x4(p1b, xv3b);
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

// 35B. Fused Multi-Projection BF16 GEMV for M=1..8 (1 row/wave = 4 rows/WG, 128-bit uint4 loads).
// Eliminates 1-wave bf16_wmma16 CU starvation on small-N projections (ssm_alpha+beta N=96 -> 96 waves,
// ffn_gate_inp N=512 -> 512 waves across 80 SIMDs) and works for any N >= 1 with (K & 7) == 0.
// Grid: (ceil(total_N / 4), 1, 1), Block: 128 (4 waves x 1 row = 4 rows/WG).
extern "C" __global__ void __launch_bounds__(128) k_nc_bf16_multi_proj_m8(
    const uint16_t* __restrict__ W0, float* __restrict__ Y0, int32_t N0,
    const uint16_t* __restrict__ W1, float* __restrict__ Y1, int32_t N1,
    const uint16_t* __restrict__ W2, float* __restrict__ Y2, int32_t N2,
    const uint16_t* __restrict__ W3, float* __restrict__ Y3, int32_t N3,
    const uint16_t* __restrict__ W4, float* __restrict__ Y4, int32_t N4,
    const uint16_t* __restrict__ W5, float* __restrict__ Y5, int32_t N5,
    const float* __restrict__ X,
    int32_t M,
    int32_t K) {
  const int32_t wave = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 4 + wave;

  const uint16_t* W = nullptr;
  float* Y = nullptr;
  int32_t n0 = 0;
  int32_t N_out = 0;

  int32_t off = 0;
  if (g_row < off + N0) { W = W0; Y = Y0; n0 = g_row - off; N_out = N0; }
  else if (off += N0, g_row < off + N1) { W = W1; Y = Y1; n0 = g_row - off; N_out = N1; }
  else if (off += N1, g_row < off + N2) { W = W2; Y = Y2; n0 = g_row - off; N_out = N2; }
  else if (off += N2, g_row < off + N3) { W = W3; Y = Y3; n0 = g_row - off; N_out = N3; }
  else if (off += N3, g_row < off + N4) { W = W4; Y = Y4; n0 = g_row - off; N_out = N4; }
  else if (off += N4, g_row < off + N5) { W = W5; Y = Y5; n0 = g_row - off; N_out = N5; }
  else { return; }

  const uint16_t* wrow = W + static_cast<size_t>(n0) * static_cast<size_t>(K);
  const int32_t n256 = K >> 8;
  const int32_t c_start = ((K & 255) == 0 && n256 >= 8) ? ((g_row & 7) << 8)
                        : ((K & 255) == 0 && n256 >= 4) ? ((g_row & 3) << 8) : 0;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t s = 0; s + lane * 8 < K; s += 256) {
    int32_t col = c_start + s + lane * 8;
    if (col >= K) col -= K;
    const uint4 p = *reinterpret_cast<const uint4*>(wrow + col);
    const float f0 = dev_bf16_to_f32(static_cast<uint16_t>(p.x & 0xffffu));
    const float f1 = dev_bf16_to_f32(static_cast<uint16_t>(p.x >> 16u));
    const float f2 = dev_bf16_to_f32(static_cast<uint16_t>(p.y & 0xffffu));
    const float f3 = dev_bf16_to_f32(static_cast<uint16_t>(p.y >> 16u));
    const float f4 = dev_bf16_to_f32(static_cast<uint16_t>(p.z & 0xffffu));
    const float f5 = dev_bf16_to_f32(static_cast<uint16_t>(p.z >> 16u));
    const float f6 = dev_bf16_to_f32(static_cast<uint16_t>(p.w & 0xffffu));
    const float f7 = dev_bf16_to_f32(static_cast<uint16_t>(p.w >> 16u));
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K) + col;
        const float4 xv0 = *reinterpret_cast<const float4*>(xm);
        const float4 xv1 = *reinterpret_cast<const float4*>(xm + 4);
        float d = fmaf(f0, xv0.x, fmaf(f1, xv0.y, fmaf(f2, xv0.z, f3 * xv0.w)));
        d = fmaf(f4, xv1.x, fmaf(f5, xv1.y, fmaf(f6, xv1.z, fmaf(f7, xv1.w, d))));
        acc[m] += d;
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < M) {
      const float sm = nc_wave_sum(acc[m]);
      if (lane == 0) Y[static_cast<size_t>(m) * static_cast<size_t>(N_out) + n0] = sm;
    }
  }
}

__device__ __forceinline__ kps::keel::gpu_compat::bf16_vec16_t nc_ld_bf16_swizzled16_k64(
    const uint4 (&row)[8],
    int32_t row_sw,
    int32_t quarter) noexcept {
  kps::keel::gpu_compat::bf16_vec16_t frag{};
  const uint4 tmp[2] = {row[(quarter * 2 + 0) ^ row_sw], row[(quarter * 2 + 1) ^ row_sw]};
  __builtin_memcpy(&frag, tmp, 32);
  return frag;
}

// Shared Zero-Barrier 1-Wave (32-thread, 16-N-row, 4 KiB LDS) Full-Cacheline (128B/row, K_TILE=64) BF16 WMMA16!
// - Single Wave32 -> ZERO __syncthreads() across the entire K-loop (only 0-cycle wave LDS sync!)
// - 4 KiB LDS -> up to 16 WGs/CU; 16 N-rows/WG gives 1156 WGs on GDP-6proj & 192 WGs on attn_out (0% tail!)
// - Universal 8-channel b0_stagger covering K=1536, 3072, 4096, 12288!
__device__ __forceinline__ void nc_wave_lds_sync() noexcept {
#if defined(__CUDACC__)
  __syncwarp();
#elif defined(__gfx1200__) || defined(__gfx1201__)
  asm volatile("s_wait_dscnt 0" ::: "memory");
  __builtin_amdgcn_wave_barrier();
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  __builtin_amdgcn_s_waitcnt(0xFC07);
  __builtin_amdgcn_wave_barrier();
#endif
}

__device__ __forceinline__ void nc_bf16_wmma16_16n_body(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tile_n,
    int32_t bx,
    int32_t add_residual) noexcept {
  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 6;  // K / 64 (64 BF16 = 8 x uint4 = 128 B full cacheline!)

  __shared__ uint4 sA[16][8];  // 2 KiB
  __shared__ uint4 sB[16][8];  // 2 KiB (4 KiB total!)

  f32_vec8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t r0 = lane >> 3;  // 0..3
  const int32_t c8 = lane & 7;   // 0..7 (8 x uint4 = 128 B contiguous!)
  const int32_t st_sw0 = c8 ^ r0;         // rows r0, 8+r0
  const int32_t st_sw4 = c8 ^ (4 + r0);   // rows 4+r0, 12+r0
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 4 + r0;
  const int32_t gn2 = tile_n + 8 + r0;
  const int32_t gn3 = tile_n + 12 + r0;
  const int32_t b0_stagger = (nblk >= 16) ? ((bx & 7) * (nblk >> 3)) : 0;
  const bool has_hi_m = (M > 8);

  auto fetch_tile = [&](int32_t bs, uint4& xa0, uint4& xa1, uint4& xa2, uint4& xa3,
                        uint4& w0, uint4& w1, uint4& w2, uint4& w3)
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t k0 = (b0 << 6) + (c8 << 3);
    xa0 = (r0 < M)
              ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(r0) * K + k0)
              : make_uint4(0u, 0u, 0u, 0u);
    xa1 = (4 + r0 < M)
              ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(4 + r0) * K + k0)
              : make_uint4(0u, 0u, 0u, 0u);
    if (has_hi_m) {
      xa2 = (8 + r0 < M)
                ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(8 + r0) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
      xa3 = (12 + r0 < M)
                ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(12 + r0) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
    } else {
      xa2 = make_uint4(0u, 0u, 0u, 0u);
      xa3 = make_uint4(0u, 0u, 0u, 0u);
    }
    w0 = (gn0 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w1 = (gn1 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w2 = (gn2 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn2) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w3 = (gn3 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn3) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 xa0, xa1, xa2, xa3, w0, w1, w2, w3;
  fetch_tile(0, xa0, xa1, xa2, xa3, w0, w1, w2, w3);

#pragma unroll 1
  for (int32_t bs = 0; bs < nblk; ++bs) {
    sA[r0][st_sw0] = xa0;
    sA[4 + r0][st_sw4] = xa1;
    if (has_hi_m) {
      sA[8 + r0][st_sw0] = xa2;
      sA[12 + r0][st_sw4] = xa3;
    } else if (bs == 0) {
      sA[8 + r0][st_sw0] = make_uint4(0u, 0u, 0u, 0u);
      sA[12 + r0][st_sw4] = make_uint4(0u, 0u, 0u, 0u);
    }
    sB[r0][st_sw0] = w0;
    sB[4 + r0][st_sw4] = w1;
    sB[8 + r0][st_sw0] = w2;
    sB[12 + r0][st_sw4] = w3;

    if (bs + 1 < nblk) fetch_tile(bs + 1, xa0, xa1, xa2, xa3, w0, w1, w2, w3);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
    nc_wave_lds_sync();
#else
    __syncthreads();
#endif

#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      const bf16_vec16_t a_f = nc_ld_bf16_swizzled16_k64(sA[l16], sw_l, q);
      const bf16_vec16_t b_f = nc_ld_bf16_swizzled16_k64(sB[l16], sw_l, q);
      acc = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a_f, b_f, acc);
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
    nc_wave_lds_sync();
#else
    __syncthreads();
#endif
  }

  const int32_t out_n = tile_n + l16;
  if (out_n < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t out_m = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (out_m < M) {
        const size_t idx = static_cast<size_t>(out_m) * N + out_n;
        const float v = acc[k];
        Y[idx] = add_residual ? (Y[idx] + v) : v;
      }
    }
  }
}

// 35B. Zero-Barrier 1-Wave Full-Cacheline (128B/row, K_TILE=64) Hardware BF16 WMMA16 for M=2..16!
// Grid: (ceil(N / 16), 1, 1), Block: 32 (1 wave = 16 N-cols, 4 KiB LDS, ZERO __syncthreads()!).
extern "C" __global__ void __launch_bounds__(32, 16) k_nc_bf16_wmma16(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_n = bx * 16;
  if (tile_n >= N || M <= 0 || M > 16) return;
  nc_bf16_wmma16_16n_body(W, X_bf16, Y, M, N, K, tile_n, bx, add_residual);
}

// 35B2. Fused 6-Way Zero-Barrier 1-Wave Full-Cacheline (128B/row, K_TILE=64) BF16 Multi-WMMA16!
// Grid: (sum_p ceil(N_p / 16), 1, 1), Block: 32 (1 wave = 16 N-cols, 4 KiB LDS).
extern "C" __global__ void __launch_bounds__(32, 16) k_nc_bf16_multi_wmma16(
    const uint16_t* __restrict__ W0, float* __restrict__ Y0, int32_t N0,
    const uint16_t* __restrict__ W1, float* __restrict__ Y1, int32_t N1,
    const uint16_t* __restrict__ W2, float* __restrict__ Y2, int32_t N2,
    const uint16_t* __restrict__ W3, float* __restrict__ Y3, int32_t N3,
    const uint16_t* __restrict__ W4, float* __restrict__ Y4, int32_t N4,
    const uint16_t* __restrict__ W5, float* __restrict__ Y5, int32_t N5,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t g0 = (N0 + 15) >> 4;
  const int32_t g1 = (N1 + 15) >> 4;
  const int32_t g2 = (N2 + 15) >> 4;
  const int32_t g3 = (N3 + 15) >> 4;
  const int32_t g4 = (N4 + 15) >> 4;
  const int32_t g5 = (N5 + 15) >> 4;

  const uint16_t* W = nullptr;
  float* Y = nullptr;
  int32_t N = 0;
  int32_t tile_n = 0;
  int32_t off = 0;
  if (bx < off + g0) { W = W0; Y = Y0; N = N0; tile_n = (bx - off) * 16; }
  else if (off += g0, bx < off + g1) { W = W1; Y = Y1; N = N1; tile_n = (bx - off) * 16; }
  else if (off += g1, bx < off + g2) { W = W2; Y = Y2; N = N2; tile_n = (bx - off) * 16; }
  else if (off += g2, bx < off + g3) { W = W3; Y = Y3; N = N3; tile_n = (bx - off) * 16; }
  else if (off += g3, bx < off + g4) { W = W4; Y = Y4; N = N4; tile_n = (bx - off) * 16; }
  else if (off += g4, bx < off + g5) { W = W5; Y = Y5; N = N5; tile_n = (bx - off) * 16; }
  else { return; }

  if (tile_n >= N || M <= 0 || M > 16) return;
  nc_bf16_wmma16_16n_body(W, X_bf16, Y, M, N, K, tile_n, bx, 0);
}

// 35C. L2 Super-Tiled (kGroupN=18) 64x128x64 Full-Cacheline (128B/row) Hardware BF16 WMMA64 Prefill GEMM!
// 24 KiB XOR-swizzled LDS, register double-buffered, universal 8-channel stagger (K=1536/3072/4096/12288)!
// Grid: (ceil(N / 128), ceil(M / 64), 1), Block: 256 (8 waves x 32x32 = 64x128).
__device__ __forceinline__ void nc_bf16_wmma64_body(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bn,
    int32_t bm,
    int32_t add_residual) noexcept {
  using kps::keel::gpu_compat::bf16_vec16_t;
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tile_n = bn * 128;
  const int32_t tile_m = bm * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;
  const int32_t wn = (wave & 3) * 32;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 6;  // K / 64 (128B full cacheline per row!)

  __shared__ uint4 sA[64][8];   // 8 KiB
  __shared__ uint4 sB[128][8];  // 16 KiB

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int32_t r0 = tid >> 3;  // 0..31
  const int32_t c8 = tid & 7;   // 0..7 (8 x uint4 = 128 B contiguous!)
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + 32 + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 32 + r0;
  const int32_t gn2 = tile_n + 64 + r0;
  const int32_t gn3 = tile_n + 96 + r0;
  const int32_t b0_stagger = (nblk >= 16) ? ((bn & 7) * (nblk >> 3)) : 0;

  auto fetch_tile = [&](int32_t bs, uint4& xa0, uint4& xa1, uint4& w0, uint4& w1, uint4& w2, uint4& w3)
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t k0 = (b0 << 6) + (c8 << 3);
    xa0 = (gm0 < M) ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(gm0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    xa1 = (gm1 < M) ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(gm1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w0  = (gn0 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w1  = (gn1 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w2  = (gn2 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn2) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
    w3  = (gn3 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn3) * K + k0) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 xa0, xa1, w0, w1, w2, w3;
  fetch_tile(0, xa0, xa1, w0, w1, w2, w3);

#pragma unroll 1
  for (int32_t bs = 0; bs < nblk; ++bs) {
    sA[r0][st_sw] = xa0;
    sA[32 + r0][st_sw] = xa1;
    sB[r0][st_sw] = w0;
    sB[32 + r0][st_sw] = w1;
    sB[64 + r0][st_sw] = w2;
    sB[96 + r0][st_sw] = w3;
    __syncthreads();

    if (bs + 1 < nblk) fetch_tile(bs + 1, xa0, xa1, w0, w1, w2, w3);

#pragma unroll
    for (int32_t q = 0; q < 4; ++q) {
      const bf16_vec16_t b0 = nc_ld_bf16_swizzled16_k64(sB[wn +  0 + l16], sw_l, q);
      const bf16_vec16_t b1 = nc_ld_bf16_swizzled16_k64(sB[wn + 16 + l16], sw_l, q);
      const bf16_vec16_t a0 = nc_ld_bf16_swizzled16_k64(sA[wm +  0 + l16], sw_l, q);
      const bf16_vec16_t a1 = nc_ld_bf16_swizzled16_k64(sA[wm + 16 + l16], sw_l, q);
      acc[0][0] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a0, b0, acc[0][0]);
      acc[0][1] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a0, b1, acc[0][1]);
      acc[1][0] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a1, b0, acc[1][0]);
      acc[1][1] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a1, b1, acc[1][1]);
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
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * N + out_n;
          const float v = acc[i][j][k];
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_bf16_wmma64_supertile(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual) {
  constexpr int32_t kGroupN = 18;
  const int32_t num_n_tiles = static_cast<int32_t>(gridDim.x);
  const int32_t num_m_tiles = static_cast<int32_t>(gridDim.y);
  int32_t bn = static_cast<int32_t>(blockIdx.x);
  int32_t bm = static_cast<int32_t>(blockIdx.y);
  if (num_m_tiles > 1) {
    const int32_t linear_id = bm * num_n_tiles + bn;
    const int32_t tiles_per_group = kGroupN * num_m_tiles;
    const int32_t group_id = linear_id / tiles_per_group;
    const int32_t in_group = linear_id - group_id * tiles_per_group;
    const int32_t group_width = min(kGroupN, num_n_tiles - group_id * kGroupN);
    bm = in_group / group_width;
    bn = group_id * kGroupN + (in_group - bm * group_width);
  }
  nc_bf16_wmma64_body(W, X_bf16, Y, M, N, K, bn, bm, add_residual);
}

// 35D. Fused 6-Way BF16 WMMA64 (eliminates tiny 1-2 WG GDP alpha/beta launches + 5 barriers/layer!).
// Grid: (sum_p ceil(N_p / 128), ceil(M / 64), 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) k_nc_bf16_multi_wmma64(
    const uint16_t* __restrict__ W0, float* __restrict__ Y0, int32_t N0,
    const uint16_t* __restrict__ W1, float* __restrict__ Y1, int32_t N1,
    const uint16_t* __restrict__ W2, float* __restrict__ Y2, int32_t N2,
    const uint16_t* __restrict__ W3, float* __restrict__ Y3, int32_t N3,
    const uint16_t* __restrict__ W4, float* __restrict__ Y4, int32_t N4,
    const uint16_t* __restrict__ W5, float* __restrict__ Y5, int32_t N5,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t g0 = (N0 + 127) >> 7;
  const int32_t g1 = (N1 + 127) >> 7;
  const int32_t g2 = (N2 + 127) >> 7;
  const int32_t g3 = (N3 + 127) >> 7;
  const int32_t g4 = (N4 + 127) >> 7;
  const int32_t g5 = (N5 + 127) >> 7;

  const uint16_t* W = nullptr;
  float* Y = nullptr;
  int32_t N = 0;
  int32_t bn = 0;
  int32_t off = 0;
  if (bx < off + g0) { W = W0; Y = Y0; N = N0; bn = bx - off; }
  else if (off += g0, bx < off + g1) { W = W1; Y = Y1; N = N1; bn = bx - off; }
  else if (off += g1, bx < off + g2) { W = W2; Y = Y2; N = N2; bn = bx - off; }
  else if (off += g2, bx < off + g3) { W = W3; Y = Y3; N = N3; bn = bx - off; }
  else if (off += g3, bx < off + g4) { W = W4; Y = Y4; N = N4; bn = bx - off; }
  else if (off += g4, bx < off + g5) { W = W5; Y = Y5; N = N5; bn = bx - off; }
  else { return; }

  nc_bf16_wmma64_body(W, X_bf16, Y, M, N, K, bn, bm, 0);
}

// ===========================================================================
// 36. Native Zero-LDS FITQ2 ("FM2E" / "FTQ2") Latent MoE Kernels (gfx1151)
//     - Zero-barrier wave32 H_128 FWHT + int8x128 quantizer (k_nc_fitq2_prep_act)
//     - Coalesced double-buffered sdot4 decode W1/W2 (M < 8)
//     - Half-wave cooperative SWAR + v_wmma_i32_16x16x16_iu8 grouped (M >= 8)
//       and SoloSpec block-shared (B >= 4) kernels!
// ===========================================================================

struct NcFm2eEntry {
  uint64_t byte_offset;
  uint32_t byte_len;
  uint32_t rows;
  uint32_t cols;
  uint32_t live_dim;
  uint8_t code_id;
  uint8_t pad[7];
};

inline constexpr float kNcFitq2SyAvBiasI8 = 128.0f - (32347.0f / 256.0f);

__device__ __forceinline__ uint32_t nc_fitq2_tile_words(uint32_t cid) noexcept {
  return (cid == 0u) ? 16u : (cid == 1u) ? 20u : (cid == 2u) ? 24u : 28u;
}

__device__ __forceinline__ uint32_t nc_fitq2_align_u32(
    uint32_t hi,
    uint32_t lo,
    uint32_t bo) noexcept {
#if defined(__CUDACC__)
  return __funnelshift_l(lo, hi, bo);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __builtin_amdgcn_alignbit(hi, lo, 32u - bo);
#else
  return (bo == 0u) ? hi : ((hi << bo) | (lo >> (32u - bo)));
#endif
}

__device__ __forceinline__ uint32_t nc_fitq2_syav_kt_i8x4(uint32_t st, uint32_t kt) noexcept {
  const uint32_t r1 = st * kt;
  const uint32_t t = r1 & 0x87878787u;
  return (((t << 4u) | t) + r1) ^ 0x80808080u;
}

__device__ __forceinline__ void nc_fitq2_wave_lds_sync() noexcept {
  nc_wave_lds_sync();
}

// 1-cycle DPP cross-half-wave swap on RDNA3/4 (replaces ds_bpermute_b32 LDS shuffle).
__device__ __forceinline__ uint32_t nc_shfl_xor16(uint32_t v) noexcept {
#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
#else
  return __shfl_xor(v, 16, 32);
#endif
}

template <int CODE_ID>
struct NcFitq2KSupWords;

template <>
struct NcFitq2KSupWords<0> {
  uint4 a;
};

template <>
struct NcFitq2KSupWords<1> {
  uint4 a;
  uint32_t b;
};

template <>
struct NcFitq2KSupWords<2> {
  uint4 a;
  uint2 b;
};

template <>
struct NcFitq2KSupWords<3> {
  uint4 a;
  uint2 b;
  uint32_t c;
};

template <int CODE_ID, bool USE_NT = false>
__device__ __forceinline__ NcFitq2KSupWords<CODE_ID> nc_fitq2_load_ksup_vec(
    const uint32_t* __restrict__ tbase,
    int32_t lane) noexcept {
  NcFitq2KSupWords<CODE_ID> kw{};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  if constexpr (USE_NT) {
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    const u32x4 a = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tbase) + lane);
    kw.a = make_uint4(a.x, a.y, a.z, a.w);
    if constexpr (CODE_ID == 1) {
      kw.b = __builtin_nontemporal_load(tbase + 128 + lane);
    } else if constexpr (CODE_ID == 2) {
      const u32x2 b = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(tbase + 128) + lane);
      kw.b = make_uint2(b.x, b.y);
    } else if constexpr (CODE_ID == 3) {
      const u32x2 b = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(tbase + 128) + lane);
      kw.b = make_uint2(b.x, b.y);
      kw.c = __builtin_nontemporal_load(tbase + 192 + lane);
    }
    return kw;
  }
#endif
  kw.a = reinterpret_cast<const uint4*>(tbase)[lane];
  if constexpr (CODE_ID == 1) {
    kw.b = tbase[128 + lane];
  } else if constexpr (CODE_ID == 2) {
    kw.b = reinterpret_cast<const uint2*>(tbase + 128)[lane];
  } else if constexpr (CODE_ID == 3) {
    kw.b = reinterpret_cast<const uint2*>(tbase + 128)[lane];
    kw.c = tbase[192 + lane];
  }
  return kw;
}

template <int CODE_ID>
__device__ __forceinline__ void nc_fitq2_store_ksup_lds(
    uint32_t* __restrict__ sw,
    const NcFitq2KSupWords<CODE_ID>& kw,
    int32_t lane) noexcept {
  *reinterpret_cast<uint4*>(sw + (lane << 2)) = kw.a;
  if constexpr (CODE_ID == 1) {
    sw[128 + lane] = kw.b;
  } else if constexpr (CODE_ID == 2) {
    *reinterpret_cast<uint2*>(sw + 128 + (lane << 1)) = kw.b;
  } else if constexpr (CODE_ID == 3) {
    *reinterpret_cast<uint2*>(sw + 128 + (lane << 1)) = kw.b;
    sw[192 + lane] = kw.c;
  }
}

struct NcFitq2LanePlan {
  uint32_t w0_0;
  uint32_t w1_0;
  uint32_t bo_0;
  uint32_t w1_1;
  uint32_t bo_1;
  uint32_t kt0;
  uint32_t kt1;
  uint32_t fsh0;
  uint32_t fsh1;
  bool sel_a;
};

template <int CODE_ID>
__device__ __forceinline__ NcFitq2LanePlan nc_fitq2_make_plan(uint32_t l16, uint32_t lhi) noexcept {
  constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : (CODE_ID == 2) ? 12u : 6u;
  constexpr uint32_t kW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 12u;
  constexpr uint32_t kWin = (CODE_ID == 3) ? 24u : 32u;
  constexpr uint32_t kTotalBits = 64u * kS;
  const uint32_t p0 = lhi << 1u;
  const uint32_t p1 = p0 + 1u;
  const uint32_t t0 = (l16 << 2u) | p0;
  const uint32_t t1 = t0 + 1u;
  const uint32_t eb0 = (t0 + 1u) * kS;
  const uint32_t sb0 = (eb0 >= kWin) ? (eb0 - kWin) : (eb0 + (kTotalBits - kWin));
  const uint32_t w0_0 = sb0 >> 5u;
  const uint32_t bo_0 = sb0 & 31u;
  const uint32_t w1_0 = (bo_0 == 0u) ? w0_0 : ((w0_0 + 1u == kW) ? 0u : (w0_0 + 1u));
  const uint32_t eb1 = (t1 + 1u) * kS;
  const uint32_t sb1 = (eb1 >= kWin) ? (eb1 - kWin) : (eb1 + (kTotalBits - kWin));
  const uint32_t w0_1 = sb1 >> 5u;
  const uint32_t bo_1 = sb1 & 31u;
  const uint32_t w1_1 = (bo_1 == 0u) ? w0_1 : ((w0_1 + 1u == kW) ? 0u : (w0_1 + 1u));
  const uint32_t kt0 = (CODE_ID == 3)
      ? ((p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du)
      : ((p0 == 0u) ? 0x229C08B7u : 0x1CBE79B1u);
  const uint32_t kt1 = (CODE_ID == 3)
      ? ((p0 == 0u) ? 0x56A38BFBu : 0xED744423u)
      : ((p0 == 0u) ? 0x1721C301u : 0xEF93FDEDu);
  return NcFitq2LanePlan{w0_0, w1_0, bo_0, w1_1, bo_1, kt0, kt1, p0 << 1u, p1 << 1u, (w0_1 == w0_0)};
}

template <int CODE_ID>
__device__ __forceinline__ void nc_fitq2_decode_pair_lds(
    const uint32_t* __restrict__ tw,
    uint32_t l16,
    const NcFitq2LanePlan& pl,
    uint32_t& w0,
    uint32_t& w1) noexcept {
  const uint32_t a = tw[pl.w0_0];
  const uint32_t b = tw[pl.w1_0];
  const uint32_t c = tw[pl.w1_1];
  const uint32_t st0 = nc_fitq2_align_u32(a, b, pl.bo_0);
  const uint32_t st1 = nc_fitq2_align_u32(pl.sel_a ? a : b, c, pl.bo_1);
  if constexpr (CODE_ID == 3) {
    const uint32_t fw = tw[12u + l16];
    const uint32_t A0 = (st0 >> 8u) * pl.kt0;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f0 = (fw >> pl.fsh0) & 0x03030303u;
    w0 = ((c0 + (f0 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
    const uint32_t A1 = (st1 >> 8u) * pl.kt1;
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f1 = (fw >> pl.fsh1) & 0x03030303u;
    w1 = ((c1 + (f1 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
  } else {
    w0 = nc_fitq2_syav_kt_i8x4(st0, pl.kt0);
    w1 = nc_fitq2_syav_kt_i8x4(st1, pl.kt1);
  }
}

template <int CODE_ID>
__device__ __forceinline__ int32_t nc_fitq2_eval_ksup_lds(
    const uint32_t* __restrict__ sw,
    const uint32_t* __restrict__ sx,
    uint32_t l16,
    uint32_t lhi,
    const NcFitq2LanePlan& pl) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  int32_t isum_a = 0;
  int32_t isum_b = 0;
#pragma unroll 4
  for (int32_t S = 0; S < 8; ++S) {
    const uint2 xq = *reinterpret_cast<const uint2*>(sx + (static_cast<uint32_t>(S) << 2u) + (lhi << 1u));
    uint32_t w0, w1;
    nc_fitq2_decode_pair_lds<CODE_ID>(sw + static_cast<uint32_t>(S) * kTW, l16, pl, w0, w1);
    isum_a = kps::keel::gpu_compat::dot4_i8(xq.x, w0, isum_a);
    isum_b = kps::keel::gpu_compat::dot4_i8(xq.y, w1, isum_b);
  }
  return isum_a + isum_b;
}

template <int CODE_ID, int N_WAVES, bool USE_NT = true>
__device__ __forceinline__ void nc_fitq2_gemv_body(
    const uint32_t* __restrict__ row_tiles0,
    const uint32_t* __restrict__ row_tiles1,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint32_t* __restrict__ sw,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float& acc0,
    float& acc1) noexcept {
  if (wave >= n_ksup) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : kNcFitq2SyAvBiasI8;

  const NcFitq2LanePlan pl = nc_fitq2_make_plan<CODE_ID>(static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi));
  const bool has1 = (row_tiles1 != nullptr);
  uint32_t* sx = sw + kSupU32;

  uint32_t x_cur = reinterpret_cast<const uint32_t*>(x_q8 + (wave << 7))[lane];
  float2 ds_cur = (lane == 0) ? x_ds[wave] : make_float2(0.0f, 0.0f);
  NcFitq2KSupWords<CODE_ID> next0 =
      nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles0 + static_cast<size_t>(wave) * kSupU32, lane);
  NcFitq2KSupWords<CODE_ID> next1{};
  if (has1) {
    next1 = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles1 + static_cast<size_t>(wave) * kSupU32, lane);
  }

#pragma unroll 1
  for (int32_t ks = wave; ks < n_ksup; ks += N_WAVES) {
    const NcFitq2KSupWords<CODE_ID> cur0 = next0;
    const NcFitq2KSupWords<CODE_ID> cur1 = next1;
    sx[lane] = x_cur;
    if (lane == 0) *reinterpret_cast<float2*>(sx + 32) = ds_cur;
    nc_fitq2_store_ksup_lds<CODE_ID>(sw, cur0, lane);
    if (ks + N_WAVES < n_ksup) {
      x_cur = reinterpret_cast<const uint32_t*>(x_q8 + ((ks + N_WAVES) << 7))[lane];
      if (lane == 0) ds_cur = x_ds[ks + N_WAVES];
      next0 = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(
          row_tiles0 + static_cast<size_t>(ks + N_WAVES) * kSupU32, lane);
      if (has1) {
        next1 = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(
            row_tiles1 + static_cast<size_t>(ks + N_WAVES) * kSupU32, lane);
      }
    }

    nc_fitq2_wave_lds_sync();
    const float2 ds = *reinterpret_cast<const float2*>(sx + 32);
    const int32_t isum0 = nc_fitq2_eval_ksup_lds<CODE_ID>(
        sw, sx, static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi), pl);
    acc0 = fmaf(ds.x, static_cast<float>(isum0), acc0);
    if constexpr (CODE_ID != 3) {
      if (lhi == 0) acc0 = fmaf(kBias, ds.y, acc0);
    }

    if (has1) {
      nc_fitq2_wave_lds_sync();
      nc_fitq2_store_ksup_lds<CODE_ID>(sw, cur1, lane);
      nc_fitq2_wave_lds_sync();
      const int32_t isum1 = nc_fitq2_eval_ksup_lds<CODE_ID>(
          sw, sx, static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi), pl);
      acc1 = fmaf(ds.x, static_cast<float>(isum1), acc1);
      if constexpr (CODE_ID != 3) {
        if (lhi == 0) acc1 = fmaf(kBias, ds.y, acc1);
      }
    }
    nc_fitq2_wave_lds_sync();
  }
}

// 36A0. Active-Expert Compacting Counting Sort for Low/Mid-M Grouped FITQ2 MoE (1 WG, zero CPU sync!).
// Packs active expert IDs into g_active_eids[0..n_active-1] and pads with -1 up to min(E, M * top_k),
// deleting 85-92% of empty expert WGs at M=4..16!
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_fitq2_group_sort(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ g_off,          // [E + 1]
    int32_t* __restrict__ g_m,            // [M * top_k]
    int32_t* __restrict__ g_slot,         // [M * top_k]
    float* __restrict__ g_w,              // [M * top_k]
    int32_t* __restrict__ g_active_eids,  // [E]
    int32_t M,
    int32_t E,
    int32_t top_k) {
  if (E > 512) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total = M * top_k;
  const int32_t cap = (total < E) ? total : E;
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
    int32_t n_act = 0;
    for (int32_t e = 0; e < E; ++e) {
      const int32_t c = s_cnt[e];
      g_off[e] = acc;
      s_pos[e] = acc;
      acc += c;
      if (c > 0) g_active_eids[n_act++] = e;
    }
    g_off[E] = acc;
    for (int32_t i = n_act; i < cap; ++i) g_active_eids[i] = -1;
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

// Shared Wave32 H_128 FWHT (with optional suh sign bitmask) + symmetric int8x128 quantizer.
// Composed by both k_nc_fitq2_prep_act (FM2E MoE) and k_nc_fitq2_dense_prep_x (single-matrix FTQ2).
__device__ __forceinline__ void nc_fitq2_had128_quant_store_wave(
    float4 v,
    const uint8_t* __restrict__ suh,
    bool has_suh,
    uint32_t c0,
    uint32_t sb,
    int32_t lane,
    int8_t* __restrict__ dst_q8,
    float2* __restrict__ dst_ds) noexcept {
  if (has_suh && suh != nullptr) {
    const uint32_t bits = (static_cast<uint32_t>(suh[c0 >> 3u]) >> (c0 & 7u)) & 0xFu;
    if (bits & 1u) v.x = -v.x;
    if (bits & 2u) v.y = -v.y;
    if (bits & 4u) v.z = -v.z;
    if (bits & 8u) v.w = -v.w;
    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    v = make_float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
#pragma unroll
    for (int32_t mask = 1; mask < 32; mask <<= 1) {
      const float o0 = __shfl_xor(v.x, mask, 32);
      const float o1 = __shfl_xor(v.y, mask, 32);
      const float o2 = __shfl_xor(v.z, mask, 32);
      const float o3 = __shfl_xor(v.w, mask, 32);
      const bool hi = (lane & mask) != 0;
      v.x = hi ? (o0 - v.x) : (v.x + o0);
      v.y = hi ? (o1 - v.y) : (v.y + o1);
      v.z = hi ? (o2 - v.z) : (v.z + o2);
      v.w = hi ? (o3 - v.w) : (v.w + o3);
    }
    v.x *= 0.08838834764831845f;
    v.y *= 0.08838834764831845f;
    v.z *= 0.08838834764831845f;
    v.w *= 0.08838834764831845f;
  }

  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
  if (lane == 0) dst_ds[sb] = make_float2(d, d * static_cast<float>(qsum));
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(dst_q8 + c0) = pk;
}

// 36A. Zero-Barrier, Zero-LDS Wave32 H_128 FWHT + Symmetric Int8x128 Pre-Rotation for FM2E MoE!
// Grid: (top_k, M, 1), Block: 256 (8 waves).
extern "C" __global__ void __launch_bounds__(256) k_nc_fitq2_prep_act(
    const uint8_t* __restrict__ fm2e_blob,
    const float* __restrict__ X_f32,       // [M, K_stride] when is_f32_in != 0
    const uint16_t* __restrict__ X_h16,    // [M, top_k, K_stride] FP16 when is_f32_in == 0
    const int32_t* __restrict__ topk_ids,  // [M, top_k]
    int8_t* __restrict__ X_q8_out,         // [M, top_k, K_stride]
    float2* __restrict__ X_ds_out,         // [M, top_k, K_stride / 128]
    int32_t M,
    int32_t top_k,
    int32_t K_stride,
    int32_t is_f32_in) {
  const int32_t slot_k = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || slot_k >= top_k) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;

  const size_t pair_idx = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(slot_k);
  const int32_t eid = topk_ids[pair_idx];
  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t tw = nc_fitq2_tile_words(static_cast<uint32_t>(ent.code_id));
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const uint32_t n_sb = ent.cols >> 7u;
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint8_t* suh = ftq + scales_off + static_cast<size_t>(ent.rows) * 4u;
  const bool has_suh = (ftq[7] & 1u) != 0u;

  const float* xf = (is_f32_in != 0) ? (X_f32 + static_cast<size_t>(m) * static_cast<size_t>(K_stride)) : nullptr;
  const uint16_t* xh = (is_f32_in == 0) ? (X_h16 + pair_idx * static_cast<size_t>(K_stride)) : nullptr;
  int8_t* dst_q8 = X_q8_out + pair_idx * static_cast<size_t>(K_stride);
  const size_t n_sb_stride = static_cast<size_t>(K_stride >> 7);
  float2* dst_ds = X_ds_out + pair_idx * n_sb_stride;

  for (uint32_t sb = static_cast<uint32_t>(wave); sb < n_sb; sb += 8u) {
    const uint32_t c0 = (sb << 7u) + (static_cast<uint32_t>(lane) << 2u);
    float4 v;
    if (is_f32_in != 0) {
      v = *reinterpret_cast<const float4*>(xf + c0);
    } else {
      const uint2 h4 = *reinterpret_cast<const uint2*>(xh + c0);
      v.x = (c0 + 0u < ent.live_dim) ? dev_f16_to_f32(static_cast<uint16_t>(h4.x & 0xffffu)) : 0.0f;
      v.y = (c0 + 1u < ent.live_dim) ? dev_f16_to_f32(static_cast<uint16_t>(h4.x >> 16u)) : 0.0f;
      v.z = (c0 + 2u < ent.live_dim) ? dev_f16_to_f32(static_cast<uint16_t>(h4.y & 0xffffu)) : 0.0f;
      v.w = (c0 + 3u < ent.live_dim) ? dev_f16_to_f32(static_cast<uint16_t>(h4.y >> 16u)) : 0.0f;
    }
    nc_fitq2_had128_quant_store_wave(v, suh, has_suh, c0, sb, lane, dst_q8, dst_ds);
  }
}

// 36B. Low-M (M < 4) Zero-Spill Double-Buffered sdot4 FITQ2 MoE W1 + CReLU2 + Dead-Neuron Skip!
// 6 waves (Block=192) -> 100% wave utilization on L=768 (6 K-superblocks, zero wave-2 idle!).
// Grid: (ceil(max_N / 32), top_k, M), Block: 192 (6 waves, 2 tile-rows = 32 rows/WG).
extern "C" __global__ void __launch_bounds__(192, 4) k_nc_fitq2_moe_w1_crelu2(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,       // [M, top_k, K]
    const float2* __restrict__ X_ds,       // [M, top_k, K / 128]
    const int32_t* __restrict__ topk_ids,  // [M, top_k]
    uint16_t* __restrict__ act_out,        // FP16 [M, top_k, max_N]
    int32_t M,
    int32_t top_k,
    int32_t max_N,
    int32_t K,
    float clamp_scale) {
  const int32_t r_tile0 = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t r0 = r_tile0 * 16;
  const int32_t slot_k = static_cast<int32_t>(blockIdx.y);
  const int32_t m = static_cast<int32_t>(blockIdx.z);
  if (m >= M || slot_k >= top_k || r0 >= max_N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const size_t pair_idx = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(slot_k);
  const int32_t eid = topk_ids[pair_idx];
  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  uint16_t* dst = act_out + pair_idx * static_cast<size_t>(max_N);

  if (static_cast<uint32_t>(r0) >= ent.rows) {
    if (tid < 32 && r0 + tid < max_N) dst[r0 + tid] = 0u;
    return;
  }

  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t code_id = static_cast<uint32_t>(ent.code_id);
  const uint32_t tw = nc_fitq2_tile_words(code_id);
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const int32_t n_ksup = static_cast<int32_t>(ent.cols >> 7u);
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const size_t row_stride_u32 = static_cast<size_t>(tc) * static_cast<size_t>(tw);
  const uint32_t* row0 = tiles + static_cast<size_t>(r_tile0) * row_stride_u32;
  const uint32_t* row1 = (static_cast<uint32_t>(r_tile0 + 1) < tr) ? (row0 + row_stride_u32) : nullptr;

  const int8_t* xq = X_q8 + pair_idx * static_cast<size_t>(K);
  const float2* xds = X_ds + pair_idx * static_cast<size_t>(K >> 7);

  alignas(16) __shared__ uint32_t s_w[6][260];
  __shared__ float s_part[6][32];

  float acc0 = 0.0f, acc1 = 0.0f;
  switch (code_id) {
    case 3u: nc_fitq2_gemv_body<3, 6>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 2u: nc_fitq2_gemv_body<2, 6>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 1u: nc_fitq2_gemv_body<1, 6>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    default: nc_fitq2_gemv_body<0, 6>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
  }

  acc0 += __shfl_xor(acc0, 16, 32);
  acc1 += __shfl_xor(acc1, 16, 32);
  if (lane < 16) {
    s_part[wave][lane] = acc0;
    s_part[wave][16 + lane] = acc1;
  }
  __syncthreads();

  if (tid < 32) {
    const uint32_t out_n = static_cast<uint32_t>(r0 + tid);
    if (out_n < static_cast<uint32_t>(max_N)) {
      if (out_n < ent.live_dim && out_n < ent.rows) {
        const float sum = ((s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid])) +
                          (s_part[4][tid] + s_part[5][tid]);
        const float inv_c = 1.0f / clamp_scale;
        dst[out_n] = dev_f32_to_f16(nc_clamped_relu2(sum * s_eff[out_n], clamp_scale, inv_c));
      } else {
        dst[out_n] = 0u;
      }
    }
  }
}

// 36C. Low-M (M < 4) Zero-Spill Double-Buffered sdot4 FITQ2 MoE W2 + Weight Scale!
// Grid: (ceil(N / 32), top_k, M), Block: 256 (8 waves, 2 tile-rows = 32 rows/WG).
extern "C" __global__ void __launch_bounds__(256, 2) k_nc_fitq2_moe_w2_accum(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,       // [M, top_k, max_K]
    const float2* __restrict__ X_ds,       // [M, top_k, max_K / 128]
    const int32_t* __restrict__ topk_ids,  // [M, top_k]
    const float* __restrict__ topk_weights,// [M, top_k]
    float* __restrict__ lat_partial,       // F32 [M, top_k, N]
    int32_t M,
    int32_t top_k,
    int32_t N,
    int32_t max_K) {
  const int32_t r_tile0 = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t r0 = r_tile0 * 16;
  const int32_t slot_k = static_cast<int32_t>(blockIdx.y);
  const int32_t m = static_cast<int32_t>(blockIdx.z);
  if (m >= M || slot_k >= top_k || r0 >= N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const size_t pair_idx = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(slot_k);
  const int32_t eid = topk_ids[pair_idx];
  const float wk = topk_weights[pair_idx];
  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t code_id = static_cast<uint32_t>(ent.code_id);
  const uint32_t tw = nc_fitq2_tile_words(code_id);
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const int32_t n_ksup = static_cast<int32_t>(ent.cols >> 7u);
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const size_t row_stride_u32 = static_cast<size_t>(tc) * static_cast<size_t>(tw);
  const uint32_t* row0 = tiles + static_cast<size_t>(r_tile0) * row_stride_u32;
  const uint32_t* row1 = (static_cast<uint32_t>(r_tile0 + 1) < tr) ? (row0 + row_stride_u32) : nullptr;

  const int8_t* xq = X_q8 + pair_idx * static_cast<size_t>(max_K);
  const float2* xds = X_ds + pair_idx * static_cast<size_t>(max_K >> 7);

  alignas(16) __shared__ uint32_t s_w[8][260];
  __shared__ float s_part[8][32];

  float acc0 = 0.0f, acc1 = 0.0f;
  switch (code_id) {
    case 3u: nc_fitq2_gemv_body<3, 8>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 2u: nc_fitq2_gemv_body<2, 8>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 1u: nc_fitq2_gemv_body<1, 8>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    default: nc_fitq2_gemv_body<0, 8>(row0, row1, xq, xds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
  }

  acc0 += __shfl_xor(acc0, 16, 32);
  acc1 += __shfl_xor(acc1, 16, 32);
  if (lane < 16) {
    s_part[wave][lane] = acc0;
    s_part[wave][16 + lane] = acc1;
  }
  __syncthreads();

  if (tid < 32) {
    const uint32_t out_n = static_cast<uint32_t>(r0 + tid);
    if (out_n < static_cast<uint32_t>(N)) {
      const float sum = ((s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid])) +
                        ((s_part[4][tid] + s_part[5][tid]) + (s_part[6][tid] + s_part[7][tid]));
      float* dst = lat_partial + pair_idx * static_cast<size_t>(N);
      dst[out_n] = (out_n < ent.rows) ? (sum * s_eff[out_n] * wk) : 0.0f;
    }
  }
}

// Shared core for BOTH Grouped (M >= 4) and SoloSpec Block-Shared (B >= 4) Hardware IU8 WMMA FITQ2 MoE!
// ALLOW_HI=false (M<=16 / B<=16): half LDS (5.7 KiB), zero acc1/z1 VGPRs, 2x occupancy (<=112 VGPRs)!
// Cold CODE_ID 0/1 (t2/t2p5) marked noinline so hot t3p5/t3 stay ultra-compact and 0-spill!
template <int CODE_ID, bool ALLOW_HI, bool USE_NT = false>
__device__ __forceinline__ void nc_fitq2_wmma_chunk_body(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ s_pidx,   // [ALLOW_HI ? 32 : 16] pair_idx (-1 if inactive)
    uint4 (*sX)[8],
    float2* sXd,
    uint32_t (&sW)[4][224],
    bool has_hi,
    int32_t wg_rt,
    uint32_t tr,
    uint32_t tc,
    int32_t K_stride,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;

  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : kNcFitq2SyAvBiasI8;

  const int32_t n_ksup = static_cast<int32_t>(tc >> 3u);
  const int32_t n_sb_stride = K_stride >> 7;
  const int32_t rt_w = wg_rt + wave;
  const bool valid_w = (static_cast<uint32_t>(rt_w) < tr);
  const uint32_t* row_tiles = valid_w ? (tiles + static_cast<size_t>(rt_w) * static_cast<size_t>(tc) * static_cast<size_t>(kTW)) : nullptr;

  const NcFitq2LanePlan pl = nc_fitq2_make_plan<CODE_ID>(static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi));
  const int32_t xm_r = tid >> 3;  // 0..15
  const int32_t xk_c = tid & 7;   // 0..7
  const int32_t xk_sw = xk_c ^ (xm_r & 7);
  const int32_t r_sw = l16 & 7;

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  const int32_t sb_stagger = (n_ksup >= 16) ? (((wg_rt >> 2) & 7) * 2)
                           : (n_ksup >= 8)  ? ((wg_rt >> 2) & 7)
                           : (n_ksup >= 4)  ? ((wg_rt >> 2) & 3) : 0;
  NcFitq2KSupWords<CODE_ID> pf_w{};
  if (valid_w && n_ksup > 0) {
    pf_w = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles + static_cast<size_t>(sb_stagger) * kSupU32, lane);
  }

#pragma unroll 1
  for (int32_t sbi = 0; sbi < n_ksup; ++sbi) {
    int32_t sb = sbi + sb_stagger;
    if (sb >= n_ksup) sb -= n_ksup;
    const int32_t k0 = sb << 7;
    if (valid_w) nc_fitq2_store_ksup_lds<CODE_ID>(sW[wave], pf_w, lane);

    const int32_t p0 = s_pidx[xm_r];
    sX[xm_r][xk_sw] = (p0 >= 0)
                          ? *reinterpret_cast<const uint4*>(
                                X_q8 + static_cast<size_t>(p0) * static_cast<size_t>(K_stride) + k0 + (xk_c << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (ALLOW_HI) {
      if (has_hi) {
        const int32_t p1 = s_pidx[16 + xm_r];
        sX[16 + xm_r][xk_sw] = (p1 >= 0)
                                   ? *reinterpret_cast<const uint4*>(
                                         X_q8 + static_cast<size_t>(p1) * static_cast<size_t>(K_stride) + k0 + (xk_c << 4))
                                   : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < (ALLOW_HI ? 32 : 16)) {
      const int32_t ps = s_pidx[tid];
      sXd[tid] = (ps >= 0) ? X_ds[static_cast<size_t>(ps) * static_cast<size_t>(n_sb_stride) + sb]
                           : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (valid_w && sbi + 1 < n_ksup) {
      int32_t sb_n = sbi + 1 + sb_stagger;
      if (sb_n >= n_ksup) sb_n -= n_ksup;
      pf_w = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles + static_cast<size_t>(sb_n) * kSupU32, lane);
    }

    if (valid_w) {
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int32_t S = 0; S < 8; ++S) {
        uint32_t v0, v1;
        nc_fitq2_decode_pair_lds<CODE_ID>(sW[wave] + static_cast<uint32_t>(S) * kTW, static_cast<uint32_t>(l16), pl, v0, v1);
        const uint32_t o0 = nc_shfl_xor16(v0);
        const uint32_t o1 = nc_shfl_xor16(v1);
        const i32_vec4_t b_frag = (lhi == 0)
            ? i32_vec4_t{static_cast<int32_t>(v0), static_cast<int32_t>(v1),
                         static_cast<int32_t>(o0), static_cast<int32_t>(o1)}
            : i32_vec4_t{static_cast<int32_t>(o0), static_cast<int32_t>(o1),
                         static_cast<int32_t>(v0), static_cast<int32_t>(v1)};
        const int32_t c_sw = S ^ r_sw;
        z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
            to_i32x4(sX[l16][c_sw]), b_frag, z0);
        if constexpr (ALLOW_HI) {
          if (has_hi) {
            z1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
                to_i32x4(sX[16 + l16][c_sw]), b_frag, z1);
          }
        }
      }
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float2 ds0 = sXd[kps::keel::gpu_compat::wmma_row_off(lhi, k)];
        acc0[k] = fmaf(ds0.x, static_cast<float>(z0[k]), acc0[k]);
        if constexpr (CODE_ID != 3) acc0[k] = fmaf(kBias, ds0.y, acc0[k]);
      }
      if constexpr (ALLOW_HI) {
        if (has_hi) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const float2 ds1 = sXd[16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
            acc1[k] = fmaf(ds1.x, static_cast<float>(z1[k]), acc1[k]);
            if constexpr (CODE_ID != 3) acc1[k] = fmaf(kBias, ds1.y, acc1[k]);
          }
        }
      }
    }
    __syncthreads();
  }
}

template <bool ALLOW_HI>
__device__ __forceinline__ void nc_fitq2_wmma_chunk_dispatch(
    uint32_t code_id,
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ s_pidx,
    uint4 (*sX)[8],
    float2* sXd,
    uint32_t (&sW)[4][224],
    bool has_hi,
    int32_t wg_rt,
    uint32_t tr,
    uint32_t tc,
    int32_t K_stride,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1) noexcept {
  switch (code_id) {
    case 3u: nc_fitq2_wmma_chunk_body<3, ALLOW_HI>(tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, has_hi, wg_rt, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc1); break;
    case 2u: nc_fitq2_wmma_chunk_body<2, ALLOW_HI>(tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, has_hi, wg_rt, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc1); break;
    case 1u: nc_fitq2_wmma_chunk_body<1, ALLOW_HI>(tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, has_hi, wg_rt, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc1); break;
    default: nc_fitq2_wmma_chunk_body<0, ALLOW_HI>(tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, has_hi, wg_rt, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc1); break;
  }
}

// Zero-Barrier Wave-Private sdot4 Fast Path for Grouped FITQ2 Experts with cnt <= 2 tokens!
// Avoids 16x16 WMMA overhead & eliminates ALL WG __syncthreads() in the K-loop when cnt in 1..2;
// cnt >= 3 routes to hardware IU8 WMMA (measured faster across both W1 and W2 on gfx1151).
template <int CODE_ID, bool SINGLE_TOK = false, bool USE_NT = false>
__device__ __forceinline__ void nc_fitq2_grouped_sdot4_body(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ s_pidx,
    uint32_t* __restrict__ sxw,      // wave-private [4][32] aliased inside sX
    uint32_t* __restrict__ sw,       // wave-private [224]
    int32_t cnt,
    int32_t wg_rt,
    uint32_t tr,
    uint32_t tc,
    int32_t K_stride,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float (&acc)[4]) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : kNcFitq2SyAvBiasI8;

  const int32_t rt_w = wg_rt + wave;
  if (static_cast<uint32_t>(rt_w) >= tr) return;
  const int32_t n_ksup = static_cast<int32_t>(tc >> 3u);
  const int32_t n_sb_stride = K_stride >> 7;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(rt_w) * static_cast<size_t>(tc) * static_cast<size_t>(kTW);
  const NcFitq2LanePlan pl = nc_fitq2_make_plan<CODE_ID>(static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi));

  const int32_t p0 = s_pidx[0];
  const uint32_t* x0 = reinterpret_cast<const uint32_t*>(X_q8 + static_cast<size_t>(p0) * static_cast<size_t>(K_stride));
  const uint32_t* x1 = nullptr;
  const uint32_t* x2 = nullptr;
  const uint32_t* x3 = nullptr;
  int32_t p1 = p0, p2 = p0, p3 = p0;
  if constexpr (!SINGLE_TOK) {
    p1 = (cnt > 1) ? s_pidx[1] : p0;
    p2 = (cnt > 2) ? s_pidx[2] : p0;
    p3 = (cnt > 3) ? s_pidx[3] : p0;
    x1 = reinterpret_cast<const uint32_t*>(X_q8 + static_cast<size_t>(p1) * static_cast<size_t>(K_stride));
    x2 = reinterpret_cast<const uint32_t*>(X_q8 + static_cast<size_t>(p2) * static_cast<size_t>(K_stride));
    x3 = reinterpret_cast<const uint32_t*>(X_q8 + static_cast<size_t>(p3) * static_cast<size_t>(K_stride));
  }

  const int32_t sb_stagger = (n_ksup >= 16) ? ((rt_w & 7) * 2)
                           : (n_ksup >= 8)  ? (rt_w & 7)
                           : (n_ksup >= 4)  ? (rt_w & 3) : 0;
  NcFitq2KSupWords<CODE_ID> pf_w{};
  if (n_ksup > 0) {
    pf_w = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles + static_cast<size_t>(sb_stagger) * kSupU32, lane);
  }

#pragma unroll 1
  for (int32_t sbi = 0; sbi < n_ksup; ++sbi) {
    int32_t sb = sbi + sb_stagger;
    if (sb >= n_ksup) sb -= n_ksup;
    const int32_t x_off = (sb << 5) + lane;
    nc_fitq2_store_ksup_lds<CODE_ID>(sw, pf_w, lane);
    sxw[0 * 32 + lane] = x0[x_off];
    if constexpr (!SINGLE_TOK) {
      if (cnt > 1) sxw[1 * 32 + lane] = x1[x_off];
      if (cnt > 2) sxw[2 * 32 + lane] = x2[x_off];
      if (cnt > 3) sxw[3 * 32 + lane] = x3[x_off];
    }
    if (sbi + 1 < n_ksup) {
      int32_t sb_n = sbi + 1 + sb_stagger;
      if (sb_n >= n_ksup) sb_n -= n_ksup;
      pf_w = nc_fitq2_load_ksup_vec<CODE_ID, USE_NT>(row_tiles + static_cast<size_t>(sb_n) * kSupU32, lane);
    }
    nc_fitq2_wave_lds_sync();

    int32_t isum0 = 0, isum1 = 0, isum2 = 0, isum3 = 0;
#pragma unroll 2
    for (int32_t S = 0; S < 8; ++S) {
      uint32_t w0, w1;
      nc_fitq2_decode_pair_lds<CODE_ID>(sw + static_cast<uint32_t>(S) * kTW, static_cast<uint32_t>(l16), pl, w0, w1);
      const uint32_t x_idx = (static_cast<uint32_t>(S) << 2u) + (static_cast<uint32_t>(lhi) << 1u);
      const uint2 q0 = *reinterpret_cast<const uint2*>(sxw + 0 * 32 + x_idx);
      isum0 = kps::keel::gpu_compat::dot4_i8(q0.x, w0, isum0);
      isum0 = kps::keel::gpu_compat::dot4_i8(q0.y, w1, isum0);
      if constexpr (!SINGLE_TOK) {
        if (cnt > 1) {
          const uint2 q1 = *reinterpret_cast<const uint2*>(sxw + 1 * 32 + x_idx);
          isum1 = kps::keel::gpu_compat::dot4_i8(q1.x, w0, isum1);
          isum1 = kps::keel::gpu_compat::dot4_i8(q1.y, w1, isum1);
        }
        if (cnt > 2) {
          const uint2 q2 = *reinterpret_cast<const uint2*>(sxw + 2 * 32 + x_idx);
          isum2 = kps::keel::gpu_compat::dot4_i8(q2.x, w0, isum2);
          isum2 = kps::keel::gpu_compat::dot4_i8(q2.y, w1, isum2);
        }
        if (cnt > 3) {
          const uint2 q3 = *reinterpret_cast<const uint2*>(sxw + 3 * 32 + x_idx);
          isum3 = kps::keel::gpu_compat::dot4_i8(q3.x, w0, isum3);
          isum3 = kps::keel::gpu_compat::dot4_i8(q3.y, w1, isum3);
        }
      }
    }
    const float2 ds0 = X_ds[static_cast<size_t>(p0) * static_cast<size_t>(n_sb_stride) + sb];
    acc[0] = fmaf(ds0.x, static_cast<float>(isum0), acc[0]);
    if constexpr (CODE_ID != 3) { if (lhi == 0) acc[0] = fmaf(kBias, ds0.y, acc[0]); }
    if constexpr (!SINGLE_TOK) {
      if (cnt > 1) {
        const float2 ds1 = X_ds[static_cast<size_t>(p1) * static_cast<size_t>(n_sb_stride) + sb];
        acc[1] = fmaf(ds1.x, static_cast<float>(isum1), acc[1]);
        if constexpr (CODE_ID != 3) { if (lhi == 0) acc[1] = fmaf(kBias, ds1.y, acc[1]); }
      }
      if (cnt > 2) {
        const float2 ds2 = X_ds[static_cast<size_t>(p2) * static_cast<size_t>(n_sb_stride) + sb];
        acc[2] = fmaf(ds2.x, static_cast<float>(isum2), acc[2]);
        if constexpr (CODE_ID != 3) { if (lhi == 0) acc[2] = fmaf(kBias, ds2.y, acc[2]); }
      }
      if (cnt > 3) {
        const float2 ds3 = X_ds[static_cast<size_t>(p3) * static_cast<size_t>(n_sb_stride) + sb];
        acc[3] = fmaf(ds3.x, static_cast<float>(isum3), acc[3]);
        if constexpr (CODE_ID != 3) { if (lhi == 0) acc[3] = fmaf(kBias, ds3.y, acc[3]); }
      }
    }
    nc_fitq2_wave_lds_sync();
  }
}

__device__ __forceinline__ void nc_fitq2_moe_m16_tile_body(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t eid,
    int32_t wg_n,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    uint4 (&sX)[16][8],
    float2 (&sXd)[16],
    uint32_t (&sW)[4][224],
    int32_t (&s_pidx)[16],
    float (&s_w)[16]) noexcept {
  using kps::keel::gpu_compat::f32_vec8_t;

  if (eid < 0 || wg_n >= N_stride) return;
  const int32_t t0 = g_off[eid];
  const int32_t t1 = g_off[eid + 1];
  if (t0 >= t1) return;

  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const bool is_w1 = (clamp_scale > 0.0f);

  if (is_w1 && static_cast<uint32_t>(wg_n) >= ent.rows) {
    if (tid < 64 && wg_n + tid < N_stride) {
      for (int32_t t = t0; t < t1; ++t) {
        const size_t pidx = static_cast<size_t>(g_m[t]) * static_cast<size_t>(top_k) + static_cast<size_t>(g_slot[t]);
        act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(wg_n + tid)] = 0u;
      }
    }
    return;
  }

  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t code_id = static_cast<uint32_t>(ent.code_id);
  const uint32_t tw = nc_fitq2_tile_words(code_id);
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const float inv_c = is_w1 ? (1.0f / clamp_scale) : 0.0f;

  const int32_t out_n = wg_n + wave * 16 + l16;
  const float se = (static_cast<uint32_t>(out_n) < ent.rows) ? s_eff[out_n] : 0.0f;

  const int32_t total_cnt = t1 - t0;
  if (total_cnt <= 4) {
    if (tid < total_cnt) {
      s_pidx[tid] = g_m[t0 + tid] * top_k + g_slot[t0 + tid];
      s_w[tid] = is_w1 ? 1.0f : g_w[t0 + tid];
    }
    __syncthreads();

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t* sxw = reinterpret_cast<uint32_t*>(&sX[0][0]) + wave * 128;
    if (total_cnt == 1) {
      switch (code_id) {
        case 3u: nc_fitq2_grouped_sdot4_body<3, true, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], 1, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        case 2u: nc_fitq2_grouped_sdot4_body<2, true, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], 1, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        case 1u: nc_fitq2_grouped_sdot4_body<1, true, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], 1, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        default: nc_fitq2_grouped_sdot4_body<0, true, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], 1, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
      }
    } else {
      switch (code_id) {
        case 3u: nc_fitq2_grouped_sdot4_body<3, false, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], total_cnt, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        case 2u: nc_fitq2_grouped_sdot4_body<2, false, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], total_cnt, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        case 1u: nc_fitq2_grouped_sdot4_body<1, false, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], total_cnt, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
        default: nc_fitq2_grouped_sdot4_body<0, false, true>(tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], total_cnt, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc); break;
      }
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (j < total_cnt) {
        acc[j] += __shfl_xor(acc[j], 16, 32);
        if (lhi == 0 && out_n < N_stride) {
          const size_t pidx = static_cast<size_t>(s_pidx[j]);
          const float y = acc[j] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j];
          }
        }
      }
    }
    return;
  }

  for (int32_t t = t0; t < t1; t += 16) {
    const int32_t cnt = min(16, t1 - t);
    if (tid < 16) {
      if (tid < cnt) {
        s_pidx[tid] = g_m[t + tid] * top_k + g_slot[t + tid];
        s_w[tid] = is_w1 ? 1.0f : g_w[t + tid];
      } else {
        s_pidx[tid] = -1;
        s_w[tid] = 0.0f;
      }
    }
    __syncthreads();

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc_unused = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nc_fitq2_wmma_chunk_dispatch<false>(
        code_id, tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, false,
        wg_n >> 4, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc_unused);

    if (out_n < N_stride) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (j0 < cnt) {
          const size_t pidx = static_cast<size_t>(s_pidx[j0]);
          const float y = acc0[k] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j0];
          }
        }
      }
    }
    __syncthreads();
  }
}

// 36D0. Ultra-Compact High-Occupancy M<=16 Active-Only Grouped FITQ2 MoE (M=4..16)!
// Grid: (ceil(N_stride / 64), min(E, M * top_k), 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  __shared__ uint4 sX[16][8];
  __shared__ float2 sXd[16];
  alignas(16) __shared__ uint32_t sW[4][224];
  __shared__ int32_t s_pidx[16];
  __shared__ float s_w[16];
  nc_fitq2_moe_m16_tile_body(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, act_out, lat_partial,
      g_active_eids[blockIdx.y], static_cast<int32_t>(blockIdx.x) * 64,
      top_k, N_stride, K_stride, clamp_scale, tid, wave, lane, lane & 15, lane >> 4,
      sX, sXd, sW, s_pidx, s_w);
}

// Specialized uniform code_id (2 or 3) active-only grouped FITQ2 kernel:
// Cuts VGPRs 143->94..117 (0 spills) and shrinks I-cache footprint ~4x.
// cnt <= 4 routes to zero-barrier wave-private sdot4 (eliminating WMMA padding waste);
// when USE_NT=true, non-temporal streaming loads preserve trunk/GDP/activations in MALL L3;
// when COAL_W1=true, 4 waves stage [cnt][64] FP16 in sW for 128B full-cacheline stores.
template <int CODE_ID, bool USE_NT, bool COAL_W1>
__device__ __forceinline__ void nc_fitq2_moe_m16_code_body(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) noexcept {
  using kps::keel::gpu_compat::f32_vec8_t;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  const int32_t eid = g_active_eids[blockIdx.y];
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (eid < 0 || wg_n >= N_stride) return;
  const int32_t t0 = g_off[eid];
  const int32_t t1 = g_off[eid + 1];
  if (t0 >= t1) return;

  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const bool is_w1 = (clamp_scale > 0.0f);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (is_w1 && static_cast<uint32_t>(wg_n) >= ent.rows) {
    if (tid < 64 && wg_n + tid < N_stride) {
      for (int32_t t = t0; t < t1; ++t) {
        const size_t pidx = static_cast<size_t>(g_m[t]) * static_cast<size_t>(top_k) + static_cast<size_t>(g_slot[t]);
        act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(wg_n + tid)] = 0u;
      }
    }
    return;
  }

  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(kTW) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const float inv_c = is_w1 ? (1.0f / clamp_scale) : 0.0f;

  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t out_n = wg_n + wave * 16 + l16;
  const float se = (static_cast<uint32_t>(out_n) < ent.rows) ? s_eff[out_n] : 0.0f;

  __shared__ uint4 sX[16][8];
  __shared__ float2 sXd[16];
  alignas(16) __shared__ uint32_t sW[4][224];
  __shared__ int32_t s_pidx[16];
  __shared__ float s_w[16];

  auto flush_coal_w1 = [&](int32_t cnt) __attribute__((always_inline)) {
    __syncthreads();
    const uint16_t* s_out = reinterpret_cast<const uint16_t*>(&sW[0][0]);
    const int32_t total_u2 = cnt * 16;  // 16 uint2 = 64 FP16 = 128 B cacheline per token
    for (int32_t idx = tid; idx < total_u2; idx += 128) {
      const int32_t j = idx >> 4;
      const int32_t c = idx & 15;
      reinterpret_cast<uint2*>(
          act_out + static_cast<size_t>(s_pidx[j]) * static_cast<size_t>(N_stride) + wg_n)[c] =
          reinterpret_cast<const uint2*>(s_out + j * 64)[c];
    }
  };

  const int32_t total_cnt = t1 - t0;
  if (total_cnt <= 4) {
    if (tid < total_cnt) {
      s_pidx[tid] = g_m[t0 + tid] * top_k + g_slot[t0 + tid];
      s_w[tid] = is_w1 ? 1.0f : g_w[t0 + tid];
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t* sxw = reinterpret_cast<uint32_t*>(&sX[0][0]) + wave * 128;
    if (total_cnt == 1) {
      nc_fitq2_grouped_sdot4_body<CODE_ID, true, USE_NT>(
          tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], 1, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc);
    } else {
      nc_fitq2_grouped_sdot4_body<CODE_ID, false, USE_NT>(
          tiles, X_q8, X_ds, s_pidx, sxw, sW[wave], total_cnt, wg_n >> 4, tr, tc, K_stride, wave, lane, l16, lhi, acc);
    }
    if constexpr (COAL_W1) {
      if (is_w1 && (wg_n + 64 <= N_stride) && ((N_stride & 3) == 0)) {
        __syncthreads();
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&sW[0][0]);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          if (j < total_cnt) {
            acc[j] += __shfl_xor(acc[j], 16, 32);
            if (lhi == 0) {
              s_out[j * 64 + wave * 16 + l16] =
                  (static_cast<uint32_t>(out_n) < ent.live_dim)
                      ? dev_f32_to_f16(nc_clamped_relu2(acc[j] * se, clamp_scale, inv_c))
                      : 0u;
            }
          }
        }
        flush_coal_w1(total_cnt);
        return;
      }
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (j < total_cnt) {
        acc[j] += __shfl_xor(acc[j], 16, 32);
        if (lhi == 0 && out_n < N_stride) {
          const size_t pidx = static_cast<size_t>(s_pidx[j]);
          const float y = acc[j] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j];
          }
        }
      }
    }
    return;
  }

  for (int32_t t = t0; t < t1; t += 16) {
    const int32_t cnt = min(16, t1 - t);
    if (tid < 16) {
      if (tid < cnt) {
        s_pidx[tid] = g_m[t + tid] * top_k + g_slot[t + tid];
        s_w[tid] = is_w1 ? 1.0f : g_w[t + tid];
      } else {
        s_pidx[tid] = -1;
        s_w[tid] = 0.0f;
      }
    }
    __syncthreads();
    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc_unused = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nc_fitq2_wmma_chunk_body<CODE_ID, false, USE_NT>(
        tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, false,
        wg_n >> 4, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc_unused);
    if constexpr (COAL_W1) {
      if (is_w1 && (wg_n + 64 <= N_stride) && ((N_stride & 3) == 0)) {
        uint16_t* s_out = reinterpret_cast<uint16_t*>(&sW[0][0]);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (j0 < cnt) {
            s_out[j0 * 64 + wave * 16 + l16] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(acc0[k] * se, clamp_scale, inv_c))
                    : 0u;
          }
        }
        flush_coal_w1(cnt);
        if (t + 16 < t1) __syncthreads();
        continue;
      }
    }
    if (out_n < N_stride) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (j0 < cnt) {
          const size_t pidx = static_cast<size_t>(s_pidx[j0]);
          const float y = acc0[k] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j0];
          }
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16_c3_w1(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  nc_fitq2_moe_m16_code_body<3, true, true>(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, g_active_eids,
      act_out, lat_partial, top_k, N_stride, K_stride, clamp_scale);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16_c3_nt(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  nc_fitq2_moe_m16_code_body<3, true, false>(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, g_active_eids,
      act_out, lat_partial, top_k, N_stride, K_stride, clamp_scale);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16_c3(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  nc_fitq2_moe_m16_code_body<3, false, false>(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, g_active_eids,
      act_out, lat_partial, top_k, N_stride, K_stride, clamp_scale);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16_c2_w1(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  nc_fitq2_moe_m16_code_body<2, true, true>(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, g_active_eids,
      act_out, lat_partial, top_k, N_stride, K_stride, clamp_scale);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped_m16_c2(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_m,
    const int32_t* __restrict__ g_slot,
    const float* __restrict__ g_w,
    const int32_t* __restrict__ g_active_eids,
    uint16_t* __restrict__ act_out,
    float* __restrict__ lat_partial,
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  nc_fitq2_moe_m16_code_body<2, true, false>(
      fm2e_blob, X_q8, X_ds, g_off, g_m, g_slot, g_w, g_active_eids,
      act_out, lat_partial, top_k, N_stride, K_stride, clamp_scale);
}

// 36D. Hardware IU8 WMMA Grouped FITQ2 MoE for Prefill (M > 16) — BOTH W1 and W2!
// Grid: (ceil(N_stride / 64), E, 1), Block: 128 (4 waves = 64 N-rows, 7.8 KiB LDS).
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_grouped(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,       // [M, top_k, K_stride]
    const float2* __restrict__ X_ds,       // [M, top_k, K_stride / 128]
    const int32_t* __restrict__ g_off,     // [E + 1]
    const int32_t* __restrict__ g_m,       // [M * top_k]
    const int32_t* __restrict__ g_slot,    // [M * top_k]
    const float* __restrict__ g_w,         // [M * top_k] (used by W2)
    uint16_t* __restrict__ act_out,        // W1 FP16 [M, top_k, N_stride]
    float* __restrict__ lat_partial,       // W2 F32 [M, top_k, N_stride]
    int32_t top_k,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t eid = static_cast<int32_t>(blockIdx.y);
  const int32_t t0 = g_off[eid];
  const int32_t t1 = g_off[eid + 1];
  if (t0 >= t1) return;

  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N_stride) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const bool is_w1 = (clamp_scale > 0.0f);

  if (is_w1 && static_cast<uint32_t>(wg_n) >= ent.rows) {
    if (tid < 64 && wg_n + tid < N_stride) {
      for (int32_t t = t0; t < t1; ++t) {
        const size_t pidx = static_cast<size_t>(g_m[t]) * static_cast<size_t>(top_k) + static_cast<size_t>(g_slot[t]);
        act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(wg_n + tid)] = 0u;
      }
    }
    return;
  }

  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t code_id = static_cast<uint32_t>(ent.code_id);
  const uint32_t tw = nc_fitq2_tile_words(code_id);
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const float inv_c = is_w1 ? (1.0f / clamp_scale) : 0.0f;

  __shared__ uint4 sX[32][8];      // 4 KiB
  __shared__ float2 sXd[32];       // 256 B
  alignas(16) __shared__ uint32_t sW[4][224];  // 3.5 KiB
  __shared__ int32_t s_pidx[32];   // 128 B
  __shared__ float s_w[32];        // 128 B

  const int32_t out_n = wg_n + wave * 16 + l16;
  const float se = (static_cast<uint32_t>(out_n) < ent.rows) ? s_eff[out_n] : 0.0f;

  for (int32_t t = t0; t < t1; t += 32) {
    const int32_t cnt = min(32, t1 - t);
    const bool has_hi = (cnt > 16);
    if (tid < 32) {
      if (tid < cnt) {
        s_pidx[tid] = g_m[t + tid] * top_k + g_slot[t + tid];
        s_w[tid] = is_w1 ? 1.0f : g_w[t + tid];
      } else {
        s_pidx[tid] = -1;
        s_w[tid] = 0.0f;
      }
    }
    __syncthreads();

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nc_fitq2_wmma_chunk_dispatch<true>(
        code_id, tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, has_hi,
        wg_n >> 4, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc1);

    if (out_n < N_stride) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (j0 < cnt) {
          const size_t pidx = static_cast<size_t>(s_pidx[j0]);
          const float y = acc0[k] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j0];
          }
        }
        if (has_hi) {
          const int32_t j1 = 16 + j0;
          if (j1 < cnt) {
            const size_t pidx = static_cast<size_t>(s_pidx[j1]);
            const float y = acc1[k] * se;
            if (is_w1) {
              act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                  (static_cast<uint32_t>(out_n) < ent.live_dim)
                      ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                      : 0u;
            } else {
              lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j1];
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// 36E. SoloSpec Block-Shared High-Occupancy Hardware IU8 WMMA FITQ2 MoE (B <= 16, <=112 VGPRs)!
// Grid: (ceil(N_stride / 64), Ke, 1), Block: 128 (4 waves = 64 N-rows, 5.7 KiB LDS).
extern "C" __global__ void __launch_bounds__(128, 4) k_nc_fitq2_moe_iu8_block_shared(
    const uint8_t* __restrict__ fm2e_blob,
    const int8_t* __restrict__ X_q8,       // [B, Ke, K_stride]
    const float2* __restrict__ X_ds,       // [B, Ke, K_stride / 128]
    const int32_t* __restrict__ topk_ids,  // [B, Ke] (broadcast shared set)
    const float* __restrict__ topk_w,      // [B, Ke] (used by W2)
    uint16_t* __restrict__ act_out,        // W1 FP16 [B, Ke, N_stride]
    float* __restrict__ lat_partial,       // W2 F32 [B, Ke, N_stride]
    int32_t B,
    int32_t Ke,
    int32_t N_stride,
    int32_t K_stride,
    float clamp_scale) {
  using kps::keel::gpu_compat::f32_vec8_t;

  const int32_t slot = static_cast<int32_t>(blockIdx.y);
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (slot >= Ke || B <= 0 || wg_n >= N_stride) return;
  const int32_t eid = topk_ids[slot];
  if (eid < 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const NcFm2eEntry ent = reinterpret_cast<const NcFm2eEntry*>(fm2e_blob + 16u)[eid];
  const bool is_w1 = (clamp_scale > 0.0f);

  if (is_w1 && static_cast<uint32_t>(wg_n) >= ent.rows) {
    if (tid < 64 && wg_n + tid < N_stride) {
      for (int32_t j = 0; j < B; ++j) {
        const size_t pidx = static_cast<size_t>(j) * static_cast<size_t>(Ke) + static_cast<size_t>(slot);
        act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(wg_n + tid)] = 0u;
      }
    }
    return;
  }

  const uint8_t* ftq = fm2e_blob + ent.byte_offset;
  const uint32_t code_id = static_cast<uint32_t>(ent.code_id);
  const uint32_t tw = nc_fitq2_tile_words(code_id);
  const uint32_t tr = ent.rows >> 4u;
  const uint32_t tc = ent.cols >> 4u;
  const size_t tiles_bytes = static_cast<size_t>(tr) * static_cast<size_t>(tc) * static_cast<size_t>(tw) * 4u;
  const size_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<size_t>(31u);
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(ftq + 32u);
  const float* s_eff = reinterpret_cast<const float*>(ftq + scales_off);
  const float inv_c = is_w1 ? (1.0f / clamp_scale) : 0.0f;

  __shared__ uint4 sX[16][8];      // 2 KiB
  __shared__ float2 sXd[16];       // 128 B
  alignas(16) __shared__ uint32_t sW[4][224];  // 3.5 KiB
  __shared__ int32_t s_pidx[16];   // 64 B
  __shared__ float s_w[16];        // 64 B

  const int32_t out_n = wg_n + wave * 16 + l16;
  const float se = (static_cast<uint32_t>(out_n) < ent.rows) ? s_eff[out_n] : 0.0f;

  for (int32_t b0 = 0; b0 < B; b0 += 16) {
    const int32_t cnt = min(16, B - b0);
    if (tid < 16) {
      if (tid < cnt) {
        s_pidx[tid] = (b0 + tid) * Ke + slot;
        s_w[tid] = is_w1 ? 1.0f : topk_w[static_cast<size_t>(b0 + tid) * static_cast<size_t>(Ke) + static_cast<size_t>(slot)];
      } else {
        s_pidx[tid] = -1;
        s_w[tid] = 0.0f;
      }
    }
    __syncthreads();

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc_unused = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    nc_fitq2_wmma_chunk_dispatch<false>(
        code_id, tiles, X_q8, X_ds, s_pidx, sX, sXd, sW, false,
        wg_n >> 4, tr, tc, K_stride, tid, wave, lane, l16, lhi, acc0, acc_unused);

    if (out_n < N_stride) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (j0 < cnt) {
          const size_t pidx = static_cast<size_t>(b0 + j0) * static_cast<size_t>(Ke) + static_cast<size_t>(slot);
          const float y = acc0[k] * se;
          if (is_w1) {
            act_out[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] =
                (static_cast<uint32_t>(out_n) < ent.live_dim)
                    ? dev_f32_to_f16(nc_clamped_relu2(y, clamp_scale, inv_c))
                    : 0u;
          } else {
            lat_partial[pidx * static_cast<size_t>(N_stride) + static_cast<size_t>(out_n)] = y * s_w[j0];
          }
        }
      }
    }
    __syncthreads();
  }
}

// 37. Fast GPU sparse min_p + argmax extractor for lossless speculative sampling.
// Replaces 32-96 MiB CPU logits memcpy + 262K-elem scalar scans with <= 8 KiB/row!
// When row_deltas[r] >= 0.0f (greedy) only best_id/max_logit are written.
// Grid: (n_rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_logits_minp_extract(
    const float* __restrict__ logits,     // [n_rows, V]
    const float* __restrict__ row_deltas, // [n_rows] negative floor offset (T*log(min_p)-1e-4) or >=0 for greedy
    int32_t* __restrict__ out_cnt,        // [n_rows]
    int32_t* __restrict__ out_ovf,        // [n_rows]
    int32_t* __restrict__ out_best,       // [n_rows]
    float* __restrict__ out_max,          // [n_rows]
    int32_t* __restrict__ out_ids,        // [n_rows, max_cands]
    float* __restrict__ out_logits,       // [n_rows, max_cands]
    int32_t n_rows,
    int32_t V,
    int32_t max_cands) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= n_rows || V <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(V);

  float best_v = -3.402823466e+38f;
  int32_t best_i = 0;
  const int32_t v4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (V & ~3) : 0;
  for (int32_t c = tid * 4; c < v4; c += 1024) {
    const float4 x = *reinterpret_cast<const float4*>(row + c);
    if (x.x > best_v || (x.x == best_v && c < best_i)) { best_v = x.x; best_i = c; }
    if (x.y > best_v || (x.y == best_v && c + 1 < best_i)) { best_v = x.y; best_i = c + 1; }
    if (x.z > best_v || (x.z == best_v && c + 2 < best_i)) { best_v = x.z; best_i = c + 2; }
    if (x.w > best_v || (x.w == best_v && c + 3 < best_i)) { best_v = x.w; best_i = c + 3; }
  }
  for (int32_t c = v4 + tid; c < V; c += 256) {
    const float x = row[c];
    if (x > best_v || (x == best_v && c < best_i)) { best_v = x; best_i = c; }
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off, 32);
    const int32_t oi = __shfl_xor(best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  __shared__ float s_max[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_cnt;
  __shared__ int32_t s_ovf;
  if (lane == 0) {
    s_max[wave] = best_v;
    s_idx[wave] = best_i;
    if (wave == 0) { s_cnt = 0; s_ovf = 0; }
  }
  __syncthreads();

  float g_max = s_max[0];
  int32_t g_idx = s_idx[0];
#pragma unroll
  for (int32_t w = 1; w < 8; ++w) {
    if (s_max[w] > g_max || (s_max[w] == g_max && s_idx[w] < g_idx)) {
      g_max = s_max[w];
      g_idx = s_idx[w];
    }
  }
  const float delta = row_deltas ? row_deltas[r] : 0.0f;
  if (tid == 0) {
    out_best[r] = g_idx;
    out_max[r] = g_max;
  }
  if (delta >= 0.0f || max_cands <= 0 || !isfinite(g_max)) {
    if (tid == 0) { out_cnt[r] = 0; out_ovf[r] = 0; }
    return;
  }

  const double floor_l = static_cast<double>(g_max) + static_cast<double>(delta);
  int32_t* dst_i = out_ids + static_cast<size_t>(r) * static_cast<size_t>(max_cands);
  float* dst_v = out_logits + static_cast<size_t>(r) * static_cast<size_t>(max_cands);
  auto push_cand = [&](int32_t id, float val) __attribute__((always_inline)) {
    if (static_cast<double>(val) >= floor_l && isfinite(val)) {
      const int32_t pos = atomicAdd(&s_cnt, 1);
      if (pos < max_cands) {
        dst_i[pos] = id;
        dst_v[pos] = val;
      } else {
        s_ovf = 1;
      }
    }
  };
  for (int32_t c = tid * 4; c < v4; c += 1024) {
    const float4 x = *reinterpret_cast<const float4*>(row + c);
    if (static_cast<double>(x.x) >= floor_l || static_cast<double>(x.y) >= floor_l ||
        static_cast<double>(x.z) >= floor_l || static_cast<double>(x.w) >= floor_l) {
      push_cand(c, x.x);
      push_cand(c + 1, x.y);
      push_cand(c + 2, x.z);
      push_cand(c + 3, x.w);
    }
  }
  for (int32_t c = v4 + tid; c < V; c += 256) {
    const float x = row[c];
    if (static_cast<double>(x) >= floor_l) push_cand(c, x);
  }
  __syncthreads();
  if (tid == 0) {
    const int32_t c = s_cnt;
    out_cnt[r] = (c < max_cands) ? c : max_cands;
    out_ovf[r] = (s_ovf != 0 || c > max_cands) ? 1 : 0;
  }
}

// 37. On-GPU MTP Draft Chain Token Advance + Early-Exit conf_stop (1-burst D-step blk.40 chaining!).
// Reads raw argmax token from argmax_in[0], remaps through optional d2t_lut[raw] if d2t_size > 0,
// writes remapped token into tok_out[0] (for next blk.40 step), draft_chain_out[step_idx], and
// valid_count_dev[0]. When *conf_stop_ptr > 0.0f, computes exact top-1 softmax probability
// p_top1 = 1 / sum_v exp(logits[v] - max_l) in parallel across 256 threads and sets *stop_flag_dev = 1
// when p_top1 < conf_stop so subsequent chained blk.40 KV writes and advance steps fast-exit cleanly!
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_mtp_step_advance(
    const int32_t* __restrict__ argmax_in,
    const int32_t* __restrict__ d2t_lut,
    int32_t* __restrict__ tok_out,
    int32_t* __restrict__ draft_chain_out,
    const float* __restrict__ logits_in,      // [head_v] optional when conf_stop > 0
    const float* __restrict__ conf_stop_ptr,  // [1] optional device threshold
    int32_t* __restrict__ stop_flag_dev,      // [1] optional in/out early-stop flag
    int32_t* __restrict__ valid_count_dev,    // [1] optional valid drafted token count
    const float* __restrict__ mtp_last_h_in,  // [D_dim] optional current blk.40 hidden state
    float* __restrict__ mtp_saved_h_out,      // [D_dim] optional saved hidden state of last valid draft
    int32_t d2t_size,
    int32_t step_idx,
    int32_t D_draft,
    int32_t head_v,
    int32_t min_drafts,
    int32_t D_dim) {
  if (blockIdx.x != 0) return;
  if (stop_flag_dev != nullptr && *stop_flag_dev != 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float conf_stop = (conf_stop_ptr != nullptr) ? *conf_stop_ptr : 0.0f;
  const bool check_before_emit = (min_drafts <= 0);
  const bool need_prob =
      (conf_stop > 0.0f && logits_in != nullptr && head_v > 0 &&
       (check_before_emit || (step_idx + 1 >= min_drafts && step_idx + 1 < D_draft)));

  __shared__ float s_max[8];
  __shared__ double s_dsum[256];
  __shared__ float s_p_top1;

  if (need_prob) {
    float lmax = -3.402823466e+38f;
    for (int32_t i = tid; i < head_v; i += 256) {
      lmax = fmaxf(lmax, logits_in[i]);
    }
    lmax = nc_wave_max(lmax);
    if (lane == 0) s_max[wave] = lmax;
    __syncthreads();
    float gmax = s_max[0];
#pragma unroll
    for (int32_t w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);

    double lsum = 0.0;
    for (int32_t i = tid; i < head_v; i += 256) {
      lsum += static_cast<double>(expf(logits_in[i] - gmax));
    }
    s_dsum[tid] = lsum;
    __syncthreads();
#pragma unroll
    for (int32_t stride = 128; stride >= 1; stride >>= 1) {
      if (tid < stride) s_dsum[tid] += s_dsum[tid + stride];
      __syncthreads();
    }
    if (tid == 0) {
      const double tot = s_dsum[0];
      s_p_top1 = (tot > 0.0) ? static_cast<float>(1.0 / tot) : 0.0f;
    }
    __syncthreads();
  }

  const bool low_conf = need_prob && (s_p_top1 < conf_stop);
  const bool emit_this = !(check_before_emit && low_conf);
  const bool set_stop = low_conf;

  if (emit_this && mtp_last_h_in != nullptr && mtp_saved_h_out != nullptr && D_dim > 0) {
    for (int32_t i = tid; i < D_dim; i += 256) {
      mtp_saved_h_out[i] = mtp_last_h_in[i];
    }
  }
  if (tid == 0) {
    if (emit_this) {
      int32_t tok = argmax_in[0];
      if (d2t_lut != nullptr && d2t_size > 0) {
        tok = (tok >= 0 && tok < d2t_size) ? d2t_lut[tok] : d2t_lut[0];
      }
      if (tok_out) tok_out[0] = tok;
      if (draft_chain_out) draft_chain_out[step_idx] = tok;
      if (valid_count_dev) *valid_count_dev = step_idx + 1;
    }
    if (set_stop && stop_flag_dev != nullptr) {
      *stop_flag_dev = 1;
    }
  }
}

// ---------------------------------------------------------------------------
// 38. Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist for Target Verify (M = 1..8).
// Composes kps::keel::lm_head_sl (Plane 0 sign + Plane 1 Lloyd-Max magnitude + FP16 row_scale)
// with non-temporal streaming loads and hardware v_dot4_i32_i8 against Q8_1 activations.
// Cuts 855.6 MB Q8_0 lm_head traffic to ~123 MB (1b->K1->2b->K2+forced->exact Q8/BF16 gather)
// with built-in boundary overflow detection for 100% lossless full-vocab fallback!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nc_ld_nt_u32(const uint32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __builtin_nontemporal_load(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint16_t nc_ld_nt_u16(const uint16_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __builtin_nontemporal_load(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint4 nc_ld_nt_v4_u32(const uint4* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t nc_unpack_1b_nibble_i8x4(uint32_t s4) noexcept {
  const uint32_t s_spread = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t s_neg = (~s_spread) & 0x01010101u;
  return (s_neg * 0xFEu) | 0x01010101u;
}

__device__ __forceinline__ uint32_t nc_unpack_2b_nibble_i8x4(uint32_t s4, uint32_t m4) noexcept {
  const uint32_t s_spread = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t m_spread = ((m4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t s_neg = (~s_spread) & 0x01010101u;
  const uint32_t mag = m_spread * 7u + 0x03030303u;
  return (mag ^ (s_neg * 0xFFu)) + s_neg;
}

__device__ __forceinline__ bool nc_sl_is_finite_f32(float x) noexcept {
  return (__float_as_uint(x) & 0x7FFFFFFFu) < 0x7F800000u;
}

// Ordered uint32_t key matching kps::keel::lm_head_sl::float_to_ordered_u32:
// maps NaN/Inf to 0u strictly below all finite floats; strictly monotone across finite FP32.
__device__ __forceinline__ uint32_t nc_sl_float_to_ordered_u32(float v) noexcept {
  const uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) return 0u;
  const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return bits ^ mask;
}

__device__ __forceinline__ float nc_sl_ordered_u32_to_float(uint32_t key) noexcept {
  const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(key ^ mask);
}

template <bool TWO_BIT>
__device__ __forceinline__ void nc_lm_head_bp_score_m8_body(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (r >= V || M <= 0) return;

  const int32_t nblk = words_per_row;
  const int32_t K = nblk << 5;
  const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(nblk);
  const uint32_t* p0 = plane0 + row_off;
  const uint32_t* p1 = TWO_BIT ? (plane1 + row_off) : nullptr;
  constexpr float kScale = TWO_BIT ? 0.1510f : 0.7978845608f;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t b = lane; b < nblk; b += 32) {
    const uint32_t sw = nc_ld_nt_u32(&p0[b]);
    const uint32_t mw = TWO_BIT ? nc_ld_nt_u32(&p1[b]) : 0u;
    uint32_t w[8];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      w[k] = TWO_BIT ? nc_unpack_2b_nibble_i8x4(sw >> (k * 4), mw >> (k * 4))
                     : nc_unpack_1b_nibble_i8x4(sw >> (k * 4));
    }
    const int32_t i0 = b << 1;
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const uint4* xq = reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(m) * K);
        const uint4 xv0 = xq[i0];
        const uint4 xv1 = xq[i0 + 1];
        int32_t bsum = 0;
        bsum = kps::keel::gpu_compat::dot4_i8(w[0], xv0.x, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[1], xv0.y, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[2], xv0.z, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[3], xv0.w, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[4], xv1.x, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[5], xv1.y, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[6], xv1.z, bsum);
        bsum = kps::keel::gpu_compat::dot4_i8(w[7], xv1.w, bsum);
        acc[m] = fmaf(x_qd[static_cast<size_t>(m) * nblk + b], static_cast<float>(bsum), acc[m]);
      }
    }
  }
  const float rs = dev_f16_to_f32(nc_ld_nt_u16(&row_scale[r])) * kScale;
#pragma unroll
  for (int32_t m = 0; m < 8; ++m) {
    if (m < M) {
      const float s = nc_wave_sum(acc[m]);
      if (lane == 0) out_scores[static_cast<size_t>(m) * V + r] = s * rs;
    }
  }
}

// 38A. Batched M=1..8 1-bit sign scoring across full vocab (reads 100.7 MB plane0 ONCE!).
// Grid: ((V + 3) / 4, 1, 1), Block: 128 (4 waves x 1 row/wave).
extern "C" __global__ void __launch_bounds__(128) k_nc_lm_head_1b_score_m8(
    const uint32_t* __restrict__ plane0,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
  nc_lm_head_bp_score_m8_body<false>(plane0, nullptr, row_scale, words_per_row, x_qs, x_qd, out_scores, M, V);
}

// 38B. Batched M=1..8 direct 2-bit Lloyd-Max scoring across full vocab (reads plane0+plane1 ONCE).
// Grid: ((V + 3) / 4, 1, 1), Block: 128 (4 waves x 1 row/wave).
extern "C" __global__ void __launch_bounds__(128) k_nc_lm_head_2b_score_m8(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
  nc_lm_head_bp_score_m8_body<true>(plane0, plane1, row_scale, words_per_row, x_qs, x_qd, out_scores, M, V);
}

// 38C. Stage-2 2-bit Lloyd-Max refinement on K1 candidates per row m=0..M-1.
// Grid: ((N_in + 3) / 4, M, 1), Block: 128 (4 waves x 1 candidate/wave).
extern "C" __global__ void __launch_bounds__(128) k_nc_lm_head_2b_score_gather(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const int32_t* __restrict__ in_ids,  // [M, N_in]
    const int8_t* __restrict__ x_qs,     // [M, K]
    const float* __restrict__ x_qd,      // [M, words_per_row]
    float* __restrict__ out_scores,      // [M, N_in]
    int32_t M,
    int32_t N_in) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (m >= M || idx >= N_in) return;

  const int32_t r = in_ids[static_cast<size_t>(m) * N_in + idx];
  const int32_t nblk = words_per_row;
  const int32_t K = nblk << 5;
  const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(nblk);
  const uint32_t* p0 = plane0 + row_off;
  const uint32_t* p1 = plane1 + row_off;
  const uint4* xq = reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(m) * K);
  const float* xd = x_qd + static_cast<size_t>(m) * nblk;

  float acc = 0.0f;
#pragma unroll 1
  for (int32_t b = lane; b < nblk; b += 32) {
    const uint32_t sw = nc_ld_nt_u32(&p0[b]);
    const uint32_t mw = nc_ld_nt_u32(&p1[b]);
    const uint4 xv0 = xq[b << 1];
    const uint4 xv1 = xq[(b << 1) + 1];
    int32_t bsum = 0;
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw, mw), xv0.x, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 4u, mw >> 4u), xv0.y, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 8u, mw >> 8u), xv0.z, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 12u, mw >> 12u), xv0.w, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 16u, mw >> 16u), xv1.x, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 20u, mw >> 20u), xv1.y, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 24u, mw >> 24u), xv1.z, bsum);
    bsum = kps::keel::gpu_compat::dot4_i8(nc_unpack_2b_nibble_i8x4(sw >> 28u, mw >> 28u), xv1.w, bsum);
    acc = fmaf(xd[b], static_cast<float>(bsum), acc);
  }
  acc = nc_wave_sum(acc);
  if (lane == 0) {
    out_scores[static_cast<size_t>(m) * N_in + idx] =
        acc * dev_f16_to_f32(nc_ld_nt_u16(&row_scale[r])) * 0.1510f;
  }
}

// 38D. Exact 3-pass 32-bit ordered-uint32 radix top-K selector (11 + 11 + 10 = 32 bits)
// with per-row in_ids and automatic deduplication of forced draft token IDs.
// Mathematically guarantees exact wr == min(K, id_stride) before appending unseen force_ids
// with zero epsilon rounding, zero double-counting, and one fewer full-vocab pass!
// Grid: (M, 1, 1), Block: 256. Shared memory: ~8.4 KiB.
extern "C" __global__ void __launch_bounds__(256) k_nc_lm_head_topk_radix(
    const float* __restrict__ scores,     // [M, N_in]
    const int32_t* __restrict__ in_ids,   // nullable [M, N_in]
    const int32_t* __restrict__ force_ids,// nullable [<=32]
    int32_t n_force_scalar,
    int32_t* __restrict__ out_ids,        // [M, id_stride]
    int32_t* __restrict__ out_counts,     // nullable [M]
    float* __restrict__ out_margins,      // nullable [M]
    int32_t M,
    int32_t N_in,
    int32_t K,
    int32_t id_stride,
    int32_t vocab_size) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_max_u[8];
  __shared__ int32_t s_force[32];
  __shared__ uint32_t s_seen_force[32];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_thr_key;
  __shared__ uint32_t s_gmax_key;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_gt;
  __shared__ uint32_t s_eq;
  __shared__ int32_t s_n_force;

  const float* row = scores + static_cast<size_t>(m) * static_cast<size_t>(N_in);
  const int32_t* in_row = (in_ids != nullptr) ? (in_ids + static_cast<size_t>(m) * static_cast<size_t>(N_in)) : nullptr;
  int32_t* out_row = out_ids + static_cast<size_t>(m) * static_cast<size_t>(id_stride);
  const uint32_t target_k = static_cast<uint32_t>(max(0, min(K, min(N_in, id_stride))));

  if (tid == 0) {
    int32_t raw_nf = (force_ids != nullptr) ? max(0, min(32, n_force_scalar)) : 0;
    int32_t uniq_nf = 0;
    for (int32_t i = 0; i < raw_nf; ++i) {
      const int32_t fid = force_ids[i];
      if (fid < 0 || fid >= vocab_size) continue;
      bool dup = false;
      for (int32_t j = 0; j < uniq_nf; ++j) {
        if (s_force[j] == fid) { dup = true; break; }
      }
      if (!dup) {
        s_force[uniq_nf] = fid;
        s_seen_force[uniq_nf] = 0u;
        ++uniq_nf;
      }
    }
    s_n_force = uniq_nf;
    s_rem = target_k;
    s_gt = 0u;
    s_eq = 0u;
    s_prefix = 0u;
    s_thr_key = 0u;
    s_gmax_key = 0u;
  }
  __syncthreads();
  const int32_t nf = s_n_force;

  if (N_in <= K || target_k == 0u) {
    const int32_t n_emit = static_cast<int32_t>(target_k);
    for (int32_t i = tid; i < n_emit; i += 256) {
      const int32_t tok = (in_row != nullptr) ? in_row[i] : i;
      out_row[i] = tok;
      for (int32_t j = 0; j < nf; ++j) {
        if (s_force[j] == tok) s_seen_force[j] = 1u;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t wr = n_emit;
      for (int32_t j = 0; j < nf && wr < id_stride; ++j) {
        if (s_seen_force[j] == 0u) out_row[wr++] = s_force[j];
      }
      if (out_counts != nullptr) out_counts[m] = wr;
      if (out_margins != nullptr) out_margins[m] = 1e30f;
    }
    return;
  }

  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  const int32_t n4 = aligned4 ? (N_in >> 2) : 0;
  const float4* row4 = reinterpret_cast<const float4*>(row);

  // Pass 0: top 11 bits (key >> 21), 2048 bins; also computes global max ordered key.
  for (int32_t h = tid; h < 2048; h += 256) s_hist[h] = 0u;
  __syncthreads();
  uint32_t lmax_u = 0u;
  for (int32_t i = tid; i < n4; i += 256) {
    const float4 v = row4[i];
    const uint32_t k0 = nc_sl_float_to_ordered_u32(v.x);
    const uint32_t k1 = nc_sl_float_to_ordered_u32(v.y);
    const uint32_t k2 = nc_sl_float_to_ordered_u32(v.z);
    const uint32_t k3 = nc_sl_float_to_ordered_u32(v.w);
    lmax_u = max(lmax_u, max(max(k0, k1), max(k2, k3)));
    atomicAdd(&s_hist[k0 >> 21u], 1u);
    atomicAdd(&s_hist[k1 >> 21u], 1u);
    atomicAdd(&s_hist[k2 >> 21u], 1u);
    atomicAdd(&s_hist[k3 >> 21u], 1u);
  }
  for (int32_t i = (n4 << 2) + tid; i < N_in; i += 256) {
    const uint32_t k = nc_sl_float_to_ordered_u32(row[i]);
    lmax_u = max(lmax_u, k);
    atomicAdd(&s_hist[k >> 21u], 1u);
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    lmax_u = max(lmax_u, __shfl_xor(lmax_u, off, 32));
  }
  if (lane == 0) s_max_u[wave] = lmax_u;
  __syncthreads();
  if (tid == 0) {
    uint32_t gmx = s_max_u[0];
    for (int32_t w = 1; w < 8; ++w) gmx = max(gmx, s_max_u[w]);
    s_gmax_key = gmx;
    const uint32_t rem = s_rem;
    uint32_t cum = 0u;
    uint32_t pick0 = 0u;
    for (int32_t b = 2047; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (cum + cnt >= rem) { pick0 = static_cast<uint32_t>(b); break; }
      cum += cnt;
    }
    s_prefix = pick0;
    s_rem = rem - cum;
  }
  __syncthreads();

  // Pass 1: middle 11 bits ((key >> 10) & 2047), 2048 bins where (key >> 21) == pick0.
  const uint32_t p0 = s_prefix;
  for (int32_t h = tid; h < 2048; h += 256) s_hist[h] = 0u;
  __syncthreads();
  for (int32_t i = tid; i < n4; i += 256) {
    const float4 v = row4[i];
    const uint32_t k0 = nc_sl_float_to_ordered_u32(v.x);
    const uint32_t k1 = nc_sl_float_to_ordered_u32(v.y);
    const uint32_t k2 = nc_sl_float_to_ordered_u32(v.z);
    const uint32_t k3 = nc_sl_float_to_ordered_u32(v.w);
    if ((k0 >> 21u) == p0) atomicAdd(&s_hist[(k0 >> 10u) & 2047u], 1u);
    if ((k1 >> 21u) == p0) atomicAdd(&s_hist[(k1 >> 10u) & 2047u], 1u);
    if ((k2 >> 21u) == p0) atomicAdd(&s_hist[(k2 >> 10u) & 2047u], 1u);
    if ((k3 >> 21u) == p0) atomicAdd(&s_hist[(k3 >> 10u) & 2047u], 1u);
  }
  for (int32_t i = (n4 << 2) + tid; i < N_in; i += 256) {
    const uint32_t k = nc_sl_float_to_ordered_u32(row[i]);
    if ((k >> 21u) == p0) atomicAdd(&s_hist[(k >> 10u) & 2047u], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t rem = s_rem;
    uint32_t cum = 0u;
    uint32_t pick1 = 0u;
    for (int32_t b = 2047; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (cum + cnt >= rem) { pick1 = static_cast<uint32_t>(b); break; }
      cum += cnt;
    }
    s_prefix = (p0 << 11u) | pick1;
    s_rem = rem - cum;
  }
  __syncthreads();

  // Pass 2: low 10 bits (key & 1023), 1024 bins where (key >> 10) == prefix1.
  const uint32_t p1 = s_prefix;
  for (int32_t h = tid; h < 1024; h += 256) s_hist[h] = 0u;
  __syncthreads();
  for (int32_t i = tid; i < n4; i += 256) {
    const float4 v = row4[i];
    const uint32_t k0 = nc_sl_float_to_ordered_u32(v.x);
    const uint32_t k1 = nc_sl_float_to_ordered_u32(v.y);
    const uint32_t k2 = nc_sl_float_to_ordered_u32(v.z);
    const uint32_t k3 = nc_sl_float_to_ordered_u32(v.w);
    if ((k0 >> 10u) == p1) atomicAdd(&s_hist[k0 & 1023u], 1u);
    if ((k1 >> 10u) == p1) atomicAdd(&s_hist[k1 & 1023u], 1u);
    if ((k2 >> 10u) == p1) atomicAdd(&s_hist[k2 & 1023u], 1u);
    if ((k3 >> 10u) == p1) atomicAdd(&s_hist[k3 & 1023u], 1u);
  }
  for (int32_t i = (n4 << 2) + tid; i < N_in; i += 256) {
    const uint32_t k = nc_sl_float_to_ordered_u32(row[i]);
    if ((k >> 10u) == p1) atomicAdd(&s_hist[k & 1023u], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t rem = s_rem;
    uint32_t cum = 0u;
    uint32_t pick2 = 0u;
    for (int32_t b = 1023; b >= 0; --b) {
      const uint32_t cnt = s_hist[b];
      if (cum + cnt >= rem) { pick2 = static_cast<uint32_t>(b); break; }
      cum += cnt;
    }
    s_thr_key = (p1 << 10u) | pick2;
  }
  __syncthreads();

  const uint32_t thr_key = s_thr_key;

  // Emit Loop 1: strictly greater than thr_key (guaranteed n_gt < target_k).
  for (int32_t i = tid; i < N_in; i += 256) {
    const uint32_t key = nc_sl_float_to_ordered_u32(row[i]);
    if (key > thr_key) {
      const uint32_t pos = atomicAdd(&s_gt, 1u);
      if (pos < target_k) {
        const int32_t tok = (in_row != nullptr) ? in_row[i] : i;
        out_row[pos] = tok;
        for (int32_t j = 0; j < nf; ++j) {
          if (s_force[j] == tok) s_seen_force[j] = 1u;
        }
      }
    }
  }
  __syncthreads();

  // Emit Loop 2: exact ties == thr_key filling remaining slots up to target_k.
  const uint32_t n_gt = min(s_gt, target_k);
  if (n_gt < target_k) {
    for (int32_t i = tid; i < N_in; i += 256) {
      const uint32_t key = nc_sl_float_to_ordered_u32(row[i]);
      if (key == thr_key) {
        const uint32_t p = atomicAdd(&s_eq, 1u);
        const uint32_t pos = n_gt + p;
        if (pos < target_k) {
          const int32_t tok = (in_row != nullptr) ? in_row[i] : i;
          out_row[pos] = tok;
          for (int32_t j = 0; j < nf; ++j) {
            if (s_force[j] == tok) s_seen_force[j] = 1u;
          }
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    int32_t wr = static_cast<int32_t>(min(n_gt + s_eq, target_k));
    for (int32_t j = 0; j < nf && wr < id_stride; ++j) {
      if (s_seen_force[j] == 0u) out_row[wr++] = s_force[j];
    }
    if (out_counts != nullptr) out_counts[m] = wr;
    if (out_margins != nullptr) {
      out_margins[m] = (s_gmax_key != 0u && thr_key != 0u)
                           ? (nc_sl_ordered_u32_to_float(s_gmax_key) - nc_sl_ordered_u32_to_float(thr_key))
                           : 0.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// 38E. Split-K 4-Banked Full-Vocab Radix Top-K (N_in > 16384, reuses dead DSA scratch!).
// Eliminates single-WG LDS atomic contention on clustered 1b/2b LM-head scores:
// - 4-banked interleaved s_hist[2048][4] (exact 32 KiB LDS -> 2 WGs/CU, 0 bank conflicts)
// - 16..32 WGs/row in hist + single-pass wave-ballot Split-K emit -> saturates all 40 CUs!
// State layout [M, 8]: [0]=prefix/thr_key, [1]=rem, [2]=gmax_key, [3]=cnt_gt,
//                      [4]=emit_gt_wr, [5]=emit_eq_wr, [6]=target_k, [7]=reserved.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_lm_head_topk_clear(
    uint32_t* __restrict__ hist,          // [M, 2048]
    uint32_t* __restrict__ state,         // [M, 8]
    int32_t M,
    int32_t N_in,
    int32_t K,
    int32_t id_stride) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  uint32_t* hr = hist + static_cast<size_t>(m) * 2048u;
  for (int32_t i = tid; i < 2048; i += 256) hr[i] = 0u;
  if (tid == 0) {
    const uint32_t target_k = static_cast<uint32_t>(max(0, min(K, min(N_in, id_stride))));
    uint32_t* st = state + static_cast<size_t>(m) * 8u;
    st[0] = 0u;
    st[1] = target_k;
    st[2] = 0u;
    st[3] = 0u;
    st[4] = 0u;
    st[5] = 0u;
    st[6] = target_k;
    st[7] = 0u;
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_lm_head_topk_hist(
    const float* __restrict__ scores,     // [M, N_in]
    uint32_t* __restrict__ hist,          // [M, 2048]
    uint32_t* __restrict__ state,         // [M, 8]
    int32_t M,
    int32_t N_in,
    int32_t pass_idx) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t bank = tid & 3;
  const int32_t n_bins = (pass_idx == 2) ? 1024 : 2048;
  const uint32_t shift = (pass_idx == 0) ? 21u : ((pass_idx == 1) ? 10u : 0u);
  const uint32_t mask = static_cast<uint32_t>(n_bins - 1);
  const uint32_t prev_shift = (pass_idx == 1) ? 21u : 10u;
  uint32_t* st = state + static_cast<size_t>(m) * 8u;
  const uint32_t prefix = st[0];

  // Exact 32 KiB interleaved 4-bank LDS histogram -> 2 WGs/CU, 4 distinct banks per hot bin!
  __shared__ uint32_t s_hist[2048][4];
  uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
  for (int32_t i = tid; i < n_bins; i += 256) sh4[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  const float* row = scores + static_cast<size_t>(m) * static_cast<size_t>(N_in);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  uint32_t lmax_u = 0u;

  auto acc_key = [&](uint32_t k) __attribute__((always_inline)) {
    if (pass_idx == 0) {
      lmax_u = max(lmax_u, k);
      atomicAdd(&s_hist[k >> 21u][bank], 1u);
    } else if ((k >> prev_shift) == prefix) {
      atomicAdd(&s_hist[(k >> shift) & mask][bank], 1u);
    }
  };

  if (aligned4) {
    const int32_t n4 = N_in >> 2;
    const int32_t chunk4 = (n4 + gx - 1) / gx;
    const int32_t i4_start = bx * chunk4;
    const int32_t i4_end = min(n4, i4_start + chunk4);
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int32_t i = i4_start + tid; i < i4_end; i += 256) {
      const float4 v = row4[i];
      acc_key(nc_sl_float_to_ordered_u32(v.x));
      acc_key(nc_sl_float_to_ordered_u32(v.y));
      acc_key(nc_sl_float_to_ordered_u32(v.z));
      acc_key(nc_sl_float_to_ordered_u32(v.w));
    }
    if (bx == 0) {
      for (int32_t i = (n4 << 2) + tid; i < N_in; i += 256) {
        acc_key(nc_sl_float_to_ordered_u32(row[i]));
      }
    }
  } else {
    const int32_t chunk = (N_in + gx - 1) / gx;
    const int32_t i_start = bx * chunk;
    const int32_t i_end = min(N_in, i_start + chunk);
    for (int32_t i = i_start + tid; i < i_end; i += 256) {
      acc_key(nc_sl_float_to_ordered_u32(row[i]));
    }
  }

  if (pass_idx == 0) {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      lmax_u = max(lmax_u, __shfl_xor(lmax_u, off, 32));
    }
    if (lane == 0 && lmax_u > 0u) atomicMax(&st[2], lmax_u);
  }
  __syncthreads();

  uint32_t* hr = hist + static_cast<size_t>(m) * 2048u;
  for (int32_t i = tid; i < n_bins; i += 256) {
    const uint4 v = sh4[i];
    const uint32_t c = v.x + v.y + v.z + v.w;
    if (c > 0u) atomicAdd(&hr[i], c);
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_lm_head_topk_pick(
    uint32_t* __restrict__ hist,          // [M, 2048]
    uint32_t* __restrict__ state,         // [M, 8]
    int32_t M,
    int32_t pass_idx) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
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

  uint32_t* hr = hist + static_cast<size_t>(m) * 2048u;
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
  uint32_t* st = state + static_cast<size_t>(m) * 8u;
  const uint32_t rem = st[1];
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
    if (s_found) {
      st[0] = (pass_idx == 0) ? s_bstar : ((st[0] << bits) | s_bstar);
      st[3] += s_gt_add;
      st[1] -= s_gt_add;
    } else {
      st[0] = (pass_idx == 0) ? 0u : (st[0] << bits);
      st[3] += s_total;
      st[1] = 0u;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_lm_head_topk_emit(
    const float* __restrict__ scores,     // [M, N_in]
    const int32_t* __restrict__ in_ids,   // nullable [M, N_in]
    uint32_t* __restrict__ state,         // [M, 8]
    int32_t* __restrict__ out_ids,        // [M, id_stride]
    int32_t M,
    int32_t N_in,
    int32_t id_stride) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  uint32_t* st = state + static_cast<size_t>(m) * 8u;
  const uint32_t thr_key = st[0];
  const uint32_t cnt_gt = st[3];
  const uint32_t target_k = st[6];
  if (target_k == 0u) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const uint64_t lt_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t chunk = (N_in + gx - 1) / gx;
  const int32_t i_start = bx * chunk;
  const int32_t i_end = min(N_in, i_start + chunk);

  const float* row = scores + static_cast<size_t>(m) * static_cast<size_t>(N_in);
  const int32_t* in_row = (in_ids != nullptr) ? (in_ids + static_cast<size_t>(m) * static_cast<size_t>(N_in)) : nullptr;
  int32_t* out_row = out_ids + static_cast<size_t>(m) * static_cast<size_t>(id_stride);

  for (int32_t base = i_start; base < i_end; base += 256) {
    const int32_t i = base + tid;
    const bool valid = (i < i_end);
    const uint32_t key = valid ? nc_sl_float_to_ordered_u32(row[i]) : 0u;
    const bool is_gt = valid && (key > thr_key);
    const bool is_eq = valid && (key == thr_key);
    const uint64_t m_gt = nc_ballot(is_gt);
    if (m_gt != 0ull) {
      uint32_t wbase = 0u;
      if (lane == 0) wbase = atomicAdd(&st[4], static_cast<uint32_t>(__popcll(m_gt)));
      wbase = static_cast<uint32_t>(__shfl(static_cast<int32_t>(wbase), 0, 32));
      if (is_gt) {
        const uint32_t pos = wbase + static_cast<uint32_t>(__popcll(m_gt & lt_mask));
        if (pos < target_k) {
          out_row[pos] = (in_row != nullptr) ? in_row[i] : i;
        }
      }
    }
    if (cnt_gt < target_k) {
      const uint64_t m_eq = nc_ballot(is_eq);
      if (m_eq != 0ull) {
        uint32_t wbase = 0u;
        if (lane == 0) wbase = atomicAdd(&st[5], static_cast<uint32_t>(__popcll(m_eq)));
        wbase = static_cast<uint32_t>(__shfl(static_cast<int32_t>(wbase), 0, 32));
        if (is_eq) {
          const uint32_t pos = cnt_gt + wbase + static_cast<uint32_t>(__popcll(m_eq & lt_mask));
          if (pos < target_k) {
            out_row[pos] = (in_row != nullptr) ? in_row[i] : i;
          }
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_nc_lm_head_topk_finalize(
    const uint32_t* __restrict__ state,   // [M, 8]
    const int32_t* __restrict__ force_ids,// nullable [<=32]
    int32_t n_force_scalar,
    int32_t* __restrict__ out_ids,        // [M, id_stride]
    int32_t* __restrict__ out_counts,     // nullable [M]
    float* __restrict__ out_margins,      // nullable [M]
    int32_t M,
    int32_t id_stride,
    int32_t vocab_size) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  __shared__ int32_t s_force[32];
  __shared__ uint32_t s_seen_force[32];
  __shared__ int32_t s_n_force;

  const uint32_t* st = state + static_cast<size_t>(m) * 8u;
  const uint32_t thr_key = st[0];
  const uint32_t gmax_key = st[2];
  const uint32_t target_k = st[6];
  const uint32_t n_gt = min(st[4], target_k);
  const int32_t wr0 = static_cast<int32_t>(min(n_gt + st[5], target_k));
  int32_t* out_row = out_ids + static_cast<size_t>(m) * static_cast<size_t>(id_stride);

  if (tid == 0) {
    const int32_t raw_nf = (force_ids != nullptr) ? max(0, min(32, n_force_scalar)) : 0;
    int32_t uniq_nf = 0;
    for (int32_t i = 0; i < raw_nf; ++i) {
      const int32_t fid = force_ids[i];
      if (fid < 0 || fid >= vocab_size) continue;
      bool dup = false;
      for (int32_t j = 0; j < uniq_nf; ++j) {
        if (s_force[j] == fid) { dup = true; break; }
      }
      if (!dup) {
        s_force[uniq_nf] = fid;
        s_seen_force[uniq_nf] = 0u;
        ++uniq_nf;
      }
    }
    s_n_force = uniq_nf;
  }
  __syncthreads();
  const int32_t nf = s_n_force;

  if (nf > 0) {
    for (int32_t i = tid; i < wr0; i += 256) {
      const int32_t tok = out_row[i];
      for (int32_t j = 0; j < nf; ++j) {
        if (s_force[j] == tok) s_seen_force[j] = 1u;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    int32_t wr = wr0;
    for (int32_t j = 0; j < nf && wr < id_stride; ++j) {
      if (s_seen_force[j] == 0u) out_row[wr++] = s_force[j];
    }
    if (out_counts != nullptr) out_counts[m] = wr;
    if (out_margins != nullptr) {
      out_margins[m] = (gmax_key != 0u && thr_key != 0u)
                           ? (nc_sl_ordered_u32_to_float(gmax_key) - nc_sl_ordered_u32_to_float(thr_key))
                           : 0.0f;
    }
  }
}

// 38E. Exact Q8_0 SOA x Q8_1 gather on shortlisted rows only -> compact logits.
// Grid: ((id_stride + 3) / 4, M, 1), Block: 128 (4 waves x 1 candidate/wave).
extern "C" __global__ void __launch_bounds__(128) k_nc_q8_gemv_gather(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_counts,
    int32_t id_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ out_compact_logits,
    int32_t M,
    int32_t V,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t ci = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (m >= M || ci >= cand_counts[m]) return;
  const int32_t tok = cand_ids[static_cast<size_t>(m) * id_stride + ci];
  if (tok < 0 || tok >= V) return;

  const int32_t nblk = K >> 5;
  const uint4* wq = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(tok) * K);
  const uint16_t* wd = w_d + static_cast<size_t>(tok) * d_stride;
  const uint4* xq = reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(m) * K);
  const float* xd = x_qd + static_cast<size_t>(m) * nblk;

  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  float acc = 0.0f;
#pragma unroll 1
  for (int32_t b = blk_off; b < nblk; b += 16) {
    const int32_t idx16 = (b << 1) + half;
    const uint4 q0 = nc_ld_nt_v4_u32(&wq[idx16]);
    const uint4 x0 = xq[idx16];
    acc = fmaf(dev_f16_to_f32(nc_ld_nt_u16(&wd[b])) * xd[b], static_cast<float>(dev_sdot16(q0, x0)), acc);
  }
  acc = nc_wave_sum(acc);
  if (lane == 0) {
    out_compact_logits[static_cast<size_t>(m) * id_stride + ci] = acc;
  }
}

// 38F. Exact BF16 x F32 gather on shortlisted rows only -> compact logits.
// Grid: ((id_stride + 3) / 4, M, 1), Block: 128 (4 waves x 1 candidate/wave).
extern "C" __global__ void __launch_bounds__(128) k_nc_bf16_gemv_gather(
    const uint16_t* __restrict__ w_bf16,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_counts,
    int32_t id_stride,
    const float* __restrict__ x_f32,
    float* __restrict__ out_compact_logits,
    int32_t M,
    int32_t V,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t ci = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (m >= M || ci >= cand_counts[m]) return;
  const int32_t tok = cand_ids[static_cast<size_t>(m) * id_stride + ci];
  if (tok < 0 || tok >= V) return;

  const uint16_t* wr = w_bf16 + static_cast<size_t>(tok) * K;
  const float* xr = x_f32 + static_cast<size_t>(m) * K;
  float acc = 0.0f;
  const int32_t k4 = K & ~3;
#pragma unroll 1
  for (int32_t c = lane * 4; c < k4; c += 128) {
    const uint2 w4 = *reinterpret_cast<const uint2*>(wr + c);
    const float4 x4 = *reinterpret_cast<const float4*>(xr + c);
    acc = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu)), x4.x, acc);
    acc = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u)), x4.y, acc);
    acc = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu)), x4.z, acc);
    acc = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u)), x4.w, acc);
  }
  for (int32_t c = k4 + lane; c < K; c += 32) {
    acc = fmaf(dev_bf16_to_f32(wr[c]), xr[c], acc);
  }
  acc = nc_wave_sum(acc);
  if (lane == 0) {
    out_compact_logits[static_cast<size_t>(m) * id_stride + ci] = acc;
  }
}

// 38G. Compact shortlist min_p + argmax extractor with lossless boundary overflow detection.
// Scans only cnt <= id_stride shortlisted rows (~4 KB/row instead of 1.05 MB/row).
// Sets out_ovf[r] = 1 whenever the min_p tail reaches the shortlist boundary, exceeds max_cands,
// or coarse margin < margin_min so host seamlessly falls back to exact full-vocab lm_head.
// Grid: (n_rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_nc_shortlist_minp_extract(
    const int32_t* __restrict__ cand_ids,     // [n_rows, id_stride]
    const float* __restrict__ cand_logits,    // [n_rows, id_stride]
    const int32_t* __restrict__ cand_counts,  // [n_rows]
    const float* __restrict__ sl_margins,     // nullable [n_rows]
    const float* __restrict__ row_deltas,     // nullable [n_rows] (<0 for min_p, >=0 for greedy)
    int32_t* __restrict__ out_cnt,            // [n_rows]
    int32_t* __restrict__ out_ovf,            // [n_rows]
    int32_t* __restrict__ out_best,           // [n_rows]
    float* __restrict__ out_max,              // [n_rows]
    int32_t* __restrict__ out_ids,            // [n_rows, max_cands]
    float* __restrict__ out_logits,           // [n_rows, max_cands]
    int32_t n_rows,
    int32_t id_stride,
    int32_t k2,
    int32_t max_cands,
    float margin_min) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= n_rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t cnt = min(cand_counts[r], id_stride);
  const int32_t* c_ids = cand_ids + static_cast<size_t>(r) * id_stride;
  const float* c_vals = cand_logits + static_cast<size_t>(r) * id_stride;

  float best_v = -3.402823466e+38f;
  int32_t best_i = 0;
  float min_k2 = 3.402823466e+38f;
  const int32_t k2_lim = min(cnt, k2);
  for (int32_t ci = tid; ci < cnt; ci += 256) {
    const float x = c_vals[ci];
    const int32_t tok = c_ids[ci];
    if (x > best_v || (x == best_v && tok < best_i)) {
      best_v = x;
      best_i = tok;
    }
    if (ci < k2_lim && nc_sl_is_finite_f32(x) && x < min_k2) {
      min_k2 = x;
    }
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off, 32);
    const int32_t oi = __shfl_xor(best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    min_k2 = fminf(min_k2, __shfl_xor(min_k2, off, 32));
  }

  __shared__ float s_max[8];
  __shared__ int32_t s_idx[8];
  __shared__ float s_mink2[8];
  __shared__ int32_t s_cnt;
  __shared__ int32_t s_ovf;
  if (lane == 0) {
    s_max[wave] = best_v;
    s_idx[wave] = best_i;
    s_mink2[wave] = min_k2;
    if (wave == 0) { s_cnt = 0; s_ovf = 0; }
  }
  __syncthreads();

  float g_max = s_max[0];
  int32_t g_idx = s_idx[0];
  float g_min_k2 = s_mink2[0];
#pragma unroll
  for (int32_t w = 1; w < 8; ++w) {
    if (s_max[w] > g_max || (s_max[w] == g_max && s_idx[w] < g_idx)) {
      g_max = s_max[w];
      g_idx = s_idx[w];
    }
    g_min_k2 = fminf(g_min_k2, s_mink2[w]);
  }
  const float delta = row_deltas ? row_deltas[r] : 0.0f;
  const bool margin_low = (margin_min > 0.0f && sl_margins != nullptr && sl_margins[r] < margin_min);
  if (tid == 0) {
    out_best[r] = g_idx;
    out_max[r] = g_max;
  }
  if (delta >= 0.0f || max_cands <= 0 || !nc_sl_is_finite_f32(g_max) || cnt <= 0) {
    if (tid == 0) {
      out_cnt[r] = 0;
      out_ovf[r] = (margin_low || cnt <= 0 || !nc_sl_is_finite_f32(g_max)) ? 1 : 0;
    }
    return;
  }

  const double floor_l = static_cast<double>(g_max) + static_cast<double>(delta);
  int32_t* dst_i = out_ids + static_cast<size_t>(r) * static_cast<size_t>(max_cands);
  float* dst_v = out_logits + static_cast<size_t>(r) * static_cast<size_t>(max_cands);
  for (int32_t ci = tid; ci < cnt; ci += 256) {
    const float val = c_vals[ci];
    if (static_cast<double>(val) >= floor_l && nc_sl_is_finite_f32(val)) {
      const int32_t pos = atomicAdd(&s_cnt, 1);
      if (pos < max_cands) {
        dst_i[pos] = c_ids[ci];
        dst_v[pos] = val;
      } else {
        s_ovf = 1;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int32_t c = s_cnt;
    const bool tail_hit_edge = (k2_lim > 0 && static_cast<double>(g_min_k2) >= floor_l);
    const bool flat_tail = (k2_lim >= 32 && c >= (k2_lim >> 3));
    out_cnt[r] = (c < max_cands) ? c : max_cands;
    out_ovf[r] = (s_ovf != 0 || c > max_cands || margin_low || tail_hit_edge || flat_tail) ? 1 : 0;
  }
}

// ===========================================================================
// 39. Dense-Trunk Single-Matrix FITQ2 ("FTQ2", Hadamard-128, code_id 0..3) Kernels
//     Composes nc_fitq2_* primitives:
//       - k_nc_fitq2_dense_prep_x : Wave32 H_128 + suh + symmetric int8x128 quant
//       - k_nc_fitq2_dense_gemv_m1: M == 1 peak-bandwidth double-buffered sdot4 GEMV
//       - k_nc_fitq2_dense_gemv_m8: M == 2..8 shared-sX 1x-weight-decode sdot4 GEMV
//       - k_nc_fitq2_dense_wmma16/32/48/64: M >= 9 zero-spill IU8 WMMA GEMM
// ===========================================================================

// 39A. Single-Matrix FITQ2 H_128 + int8x128 Activation Prep.
// Grid: (ceil((K / 128) / 8), M, 1), Block: 256 (8 waves).
extern "C" __global__ void __launch_bounds__(256) k_nc_fitq2_dense_prep_x(
    const float* __restrict__ X_f32,     // [M, K]
    const uint8_t* __restrict__ suh_bits,// optional [K / 8]
    int8_t* __restrict__ X_q8_out,       // [M, K]
    float2* __restrict__ X_ds_out,       // [M, K / 128]
    int32_t M,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const uint32_t n_sb = static_cast<uint32_t>(K >> 7);
  const uint32_t sb = static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(wave);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || sb >= n_sb) return;

  const uint32_t c0 = (sb << 7u) + (static_cast<uint32_t>(lane) << 2u);
  const float* xf = X_f32 + static_cast<size_t>(m) * static_cast<size_t>(K);
  const float4 v = *reinterpret_cast<const float4*>(xf + c0);
  int8_t* dst_q8 = X_q8_out + static_cast<size_t>(m) * static_cast<size_t>(K);
  float2* dst_ds = X_ds_out + static_cast<size_t>(m) * static_cast<size_t>(n_sb);
  nc_fitq2_had128_quant_store_wave(v, suh_bits, suh_bits != nullptr, c0, sb, lane, dst_q8, dst_ds);
}

// 39B. M == 1 Single-Matrix Dense FITQ2 Peak-Bandwidth sdot4 GEMV.
// Grid: (ceil(N / 32), 1, 1), Block: 256 (8 waves, 2 tile-rows = 32 outputs/WG).
template <int CODE_ID>
__device__ __forceinline__ void nc_fitq2_dense_gemv_m1_dispatch(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    uint32_t* __restrict__ sw,
    int32_t r_tile0,
    int32_t tr,
    int32_t tc,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float& acc0,
    float& acc1) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  const size_t row_stride = static_cast<size_t>(tc) * static_cast<size_t>(kTW);
  const uint32_t* rt0 = tiles + static_cast<size_t>(r_tile0) * row_stride;
  const uint32_t* rt1 = (r_tile0 + 1 < tr) ? (rt0 + row_stride) : nullptr;
  nc_fitq2_gemv_body<CODE_ID, 8, false>(rt0, rt1, X_q8, X_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1);
}

extern "C" __global__ void __launch_bounds__(256) k_nc_fitq2_dense_gemv_m1(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  const int32_t r_tile0 = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t tr = N >> 4;
  if (r_tile0 >= tr) return;
  const int32_t tc = K >> 4;
  const int32_t n_ksup = tc >> 3;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  alignas(16) __shared__ uint32_t sW[8][260];
  __shared__ float sRed[8][32];
  float acc0 = 0.0f, acc1 = 0.0f;
  switch (code_id) {
    case 3: nc_fitq2_dense_gemv_m1_dispatch<3>(tiles, X_q8, X_ds, sW[wave], r_tile0, tr, tc, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 2: nc_fitq2_dense_gemv_m1_dispatch<2>(tiles, X_q8, X_ds, sW[wave], r_tile0, tr, tc, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 1: nc_fitq2_dense_gemv_m1_dispatch<1>(tiles, X_q8, X_ds, sW[wave], r_tile0, tr, tc, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    default: nc_fitq2_dense_gemv_m1_dispatch<0>(tiles, X_q8, X_ds, sW[wave], r_tile0, tr, tc, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
  }

  acc0 += __shfl_xor(acc0, 16, 32);
  acc1 += __shfl_xor(acc1, 16, 32);
  if (lhi == 0) {
    sRed[wave][l16] = acc0;
    sRed[wave][16 + l16] = acc1;
  }
  __syncthreads();
  if (tid < 32) {
    const int32_t out_n = r_tile0 * 16 + tid;
    if (out_n < N) {
      float sum = sRed[0][tid];
#pragma unroll
      for (int32_t w = 1; w < 8; ++w) sum += sRed[w][tid];
      const float v = sum * s_eff[out_n];
      Y[out_n] = add_residual ? (Y[out_n] + v) : v;
    }
  }
}

// 39C. M == 2..8 Single-Matrix Dense FITQ2 Shared-sX sdot4 GEMV (1x weight decode amortized over M tokens).
// Grid: (ceil(N / 64), 1, 1), Block: 128 (4 waves x 16 rows = 64 rows/WG).
template <int CODE_ID>
__device__ __forceinline__ void nc_fitq2_dense_gemv_m8_body(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    uint32_t (&sW)[4][224],
    uint32_t (&sX)[8][32],
    float2 (&sXd)[8],
    int32_t M,
    int32_t wg_rt,
    int32_t tr,
    int32_t tc,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float (&acc)[8]) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : kNcFitq2SyAvBiasI8;

  const int32_t rt_w = wg_rt + wave;
  const bool valid_w = (rt_w < tr);
  const int32_t n_ksup = tc >> 3;
  const int32_t K = tc << 4;
  const uint32_t* row_tiles =
      valid_w ? (tiles + static_cast<size_t>(rt_w) * static_cast<size_t>(tc) * static_cast<size_t>(kTW)) : nullptr;
  const NcFitq2LanePlan pl = nc_fitq2_make_plan<CODE_ID>(static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi));

  const int32_t sb_stagger = (n_ksup >= 16) ? ((wg_rt & 7) * 2)
                           : (n_ksup >= 8)  ? (wg_rt & 7)
                           : (n_ksup >= 4)  ? (wg_rt & 3) : 0;
  NcFitq2KSupWords<CODE_ID> pf_w{};
  if (valid_w && n_ksup > 0) {
    pf_w = nc_fitq2_load_ksup_vec<CODE_ID, false>(row_tiles + static_cast<size_t>(sb_stagger) * kSupU32, lane);
  }

  const int32_t xm_r = tid >> 5;  // 0..3
  const int32_t xm_c = tid & 31;  // 0..31 (32 uint32 = 128 int8)

#pragma unroll 1
  for (int32_t sbi = 0; sbi < n_ksup; ++sbi) {
    int32_t sb = sbi + sb_stagger;
    if (sb >= n_ksup) sb -= n_ksup;
    if (valid_w) nc_fitq2_store_ksup_lds<CODE_ID>(sW[wave], pf_w, lane);
    if (xm_r < M) {
      sX[xm_r][xm_c] = reinterpret_cast<const uint32_t*>(
          X_q8 + static_cast<size_t>(xm_r) * static_cast<size_t>(K) + (sb << 7))[xm_c];
    }
    if (xm_r + 4 < M) {
      sX[xm_r + 4][xm_c] = reinterpret_cast<const uint32_t*>(
          X_q8 + static_cast<size_t>(xm_r + 4) * static_cast<size_t>(K) + (sb << 7))[xm_c];
    }
    if (tid < M) {
      sXd[tid] = X_ds[static_cast<size_t>(tid) * static_cast<size_t>(n_ksup) + sb];
    }
    __syncthreads();

    if (valid_w && sbi + 1 < n_ksup) {
      int32_t sb_n = sbi + 1 + sb_stagger;
      if (sb_n >= n_ksup) sb_n -= n_ksup;
      pf_w = nc_fitq2_load_ksup_vec<CODE_ID, false>(row_tiles + static_cast<size_t>(sb_n) * kSupU32, lane);
    }

    if (valid_w) {
      int32_t isum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int32_t S = 0; S < 8; ++S) {
        uint32_t w0, w1;
        nc_fitq2_decode_pair_lds<CODE_ID>(sW[wave] + static_cast<uint32_t>(S) * kTW, static_cast<uint32_t>(l16), pl, w0, w1);
        const uint32_t x_idx = (static_cast<uint32_t>(S) << 2u) + (static_cast<uint32_t>(lhi) << 1u);
#pragma unroll
        for (int32_t m = 0; m < 8; ++m) {
          if (m < M) {
            const uint2 qm = *reinterpret_cast<const uint2*>(sX[m] + x_idx);
            isum[m] = kps::keel::gpu_compat::dot4_i8(qm.x, w0, isum[m]);
            isum[m] = kps::keel::gpu_compat::dot4_i8(qm.y, w1, isum[m]);
          }
        }
      }
#pragma unroll
      for (int32_t m = 0; m < 8; ++m) {
        if (m < M) {
          const float2 ds = sXd[m];
          acc[m] = fmaf(ds.x, static_cast<float>(isum[m]), acc[m]);
          if constexpr (CODE_ID != 3) {
            if (lhi == 0) acc[m] = fmaf(kBias, ds.y, acc[m]);
          }
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128) k_nc_fitq2_dense_gemv_m8(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  if (M <= 0) return;
  const int32_t wg_rt = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t tr = N >> 4;
  if (wg_rt >= tr) return;
  const int32_t tc = K >> 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  alignas(16) __shared__ uint32_t sW[4][224];
  __shared__ uint32_t sX[8][32];
  __shared__ float2 sXd[8];
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  switch (code_id) {
    case 3: nc_fitq2_dense_gemv_m8_body<3>(tiles, X_q8, X_ds, sW, sX, sXd, M, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    case 2: nc_fitq2_dense_gemv_m8_body<2>(tiles, X_q8, X_ds, sW, sX, sXd, M, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    case 1: nc_fitq2_dense_gemv_m8_body<1>(tiles, X_q8, X_ds, sW, sX, sXd, M, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    default: nc_fitq2_dense_gemv_m8_body<0>(tiles, X_q8, X_ds, sW, sX, sXd, M, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
  }

  const int32_t out_n = (wg_rt + wave) * 16 + l16;
  if (out_n < N) {
    const float se = s_eff[out_n];
#pragma unroll
    for (int32_t m = 0; m < 8; ++m) {
      if (m < M) {
        const float sum = acc[m] + __shfl_xor(acc[m], 16, 32);
        if (lhi == 0) {
          const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(out_n);
          const float v = sum * se;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

// 39D. High-M (M >= 9) Single-Matrix Dense FITQ2 IU8 WMMA GEMM (MTILE = 16, 32, 48, 64).
// Grid: (ceil(N / 128), ceil(M / MTILE), 1), Block: 256 (8 waves x 16 rows = 128 N-rows/WG).
// Uses a single z-accumulator tile per 16-row M-slice so VGPRs stay low and spills == 0 even at MTILE=64!
template <int CODE_ID, int32_t MTILE>
__device__ __forceinline__ void nc_fitq2_dense_wmma_body(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    uint4 (*sX)[8],
    float2* sXd,
    uint32_t (&sW)[8][224],
    int32_t M,
    int32_t tile_m,
    int32_t wg_rt,
    int32_t tr,
    int32_t tc,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t (&acc)[MTILE / 16]) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 28u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : kNcFitq2SyAvBiasI8;
  constexpr int32_t IM = MTILE / 16;

  const int32_t rt_w = wg_rt + wave;
  const bool valid_w = (rt_w < tr);
  const int32_t n_ksup = tc >> 3;
  const int32_t K = tc << 4;
  const uint32_t* row_tiles =
      valid_w ? (tiles + static_cast<size_t>(rt_w) * static_cast<size_t>(tc) * static_cast<size_t>(kTW)) : nullptr;
  const NcFitq2LanePlan pl = nc_fitq2_make_plan<CODE_ID>(static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi));

  const int32_t xm_r = tid >> 3;        // 0..31
  const int32_t xk_c = tid & 7;         // 0..7 (16B/thread = 128B/row)
  const int32_t xk_sw = xk_c ^ (xm_r & 7);
  const int32_t r_sw = l16 & 7;

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

  const int32_t sb_stagger = (n_ksup >= 16) ? ((wg_rt & 7) * 2)
                           : (n_ksup >= 8)  ? (wg_rt & 7)
                           : (n_ksup >= 4)  ? (wg_rt & 3) : 0;
  NcFitq2KSupWords<CODE_ID> pf_w{};
  if (valid_w && n_ksup > 0) {
    pf_w = nc_fitq2_load_ksup_vec<CODE_ID, false>(row_tiles + static_cast<size_t>(sb_stagger) * kSupU32, lane);
  }

#pragma unroll 1
  for (int32_t sbi = 0; sbi < n_ksup; ++sbi) {
    int32_t sb = sbi + sb_stagger;
    if (sb >= n_ksup) sb -= n_ksup;
    const int32_t k0 = sb << 7;
    if (valid_w) nc_fitq2_store_ksup_lds<CODE_ID>(sW[wave], pf_w, lane);

    if (xm_r < MTILE) {
      const int32_t gm0 = tile_m + xm_r;
      sX[xm_r][xk_sw] = (gm0 < M)
                            ? *reinterpret_cast<const uint4*>(
                                  X_q8 + static_cast<size_t>(gm0) * static_cast<size_t>(K) + k0 + (xk_c << 4))
                            : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (MTILE > 32) {
      if (32 + xm_r < MTILE) {
        const int32_t gm1 = tile_m + 32 + xm_r;
        sX[32 + xm_r][xk_sw] = (gm1 < M)
                                   ? *reinterpret_cast<const uint4*>(
                                         X_q8 + static_cast<size_t>(gm1) * static_cast<size_t>(K) + k0 + (xk_c << 4))
                                   : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < MTILE) {
      const int32_t gm = tile_m + tid;
      sXd[tid] = (gm < M) ? X_ds[static_cast<size_t>(gm) * static_cast<size_t>(n_ksup) + sb]
                          : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (valid_w && sbi + 1 < n_ksup) {
      int32_t sb_n = sbi + 1 + sb_stagger;
      if (sb_n >= n_ksup) sb_n -= n_ksup;
      pf_w = nc_fitq2_load_ksup_vec<CODE_ID, false>(row_tiles + static_cast<size_t>(sb_n) * kSupU32, lane);
    }

    if (valid_w) {
      if constexpr (IM <= 2) {
        i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
        for (int32_t S = 0; S < 8; ++S) {
          uint32_t v0, v1;
          nc_fitq2_decode_pair_lds<CODE_ID>(sW[wave] + static_cast<uint32_t>(S) * kTW, static_cast<uint32_t>(l16), pl, v0, v1);
          const uint32_t o0 = nc_shfl_xor16(v0);
          const uint32_t o1 = nc_shfl_xor16(v1);
          const i32_vec4_t b_frag = (lhi == 0)
              ? i32_vec4_t{static_cast<int32_t>(v0), static_cast<int32_t>(v1),
                           static_cast<int32_t>(o0), static_cast<int32_t>(o1)}
              : i32_vec4_t{static_cast<int32_t>(o0), static_cast<int32_t>(o1),
                           static_cast<int32_t>(v0), static_cast<int32_t>(v1)};
          const int32_t c_sw = S ^ r_sw;
          z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
              to_i32x4(sX[l16][c_sw]), b_frag, z0);
          if constexpr (IM == 2) {
            z1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
                to_i32x4(sX[16 + l16][c_sw]), b_frag, z1);
          }
        }
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const float2 ds0 = sXd[kps::keel::gpu_compat::wmma_row_off(lhi, k)];
          acc[0][k] = fmaf(ds0.x, static_cast<float>(z0[k]), acc[0][k]);
          if constexpr (CODE_ID != 3) acc[0][k] = fmaf(kBias, ds0.y, acc[0][k]);
        }
        if constexpr (IM == 2) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const float2 ds1 = sXd[16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
            acc[1][k] = fmaf(ds1.x, static_cast<float>(z1[k]), acc[1][k]);
            if constexpr (CODE_ID != 3) acc[1][k] = fmaf(kBias, ds1.y, acc[1][k]);
          }
        }
      } else {
        // IM == 3 (MTILE=48) or IM == 4 (MTILE=64): process 2 M-tiles per pass to stay <= 72 VGPRs (0 spills!).
#pragma unroll
        for (int32_t i0 = 0; i0 < IM; i0 += 2) {
          const bool has_i1 = (i0 + 1 < IM);
          i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
          for (int32_t S = 0; S < 8; ++S) {
            uint32_t v0, v1;
            nc_fitq2_decode_pair_lds<CODE_ID>(sW[wave] + static_cast<uint32_t>(S) * kTW, static_cast<uint32_t>(l16), pl, v0, v1);
            const uint32_t o0 = nc_shfl_xor16(v0);
            const uint32_t o1 = nc_shfl_xor16(v1);
            const i32_vec4_t b_frag = (lhi == 0)
                ? i32_vec4_t{static_cast<int32_t>(v0), static_cast<int32_t>(v1),
                             static_cast<int32_t>(o0), static_cast<int32_t>(o1)}
                : i32_vec4_t{static_cast<int32_t>(o0), static_cast<int32_t>(o1),
                             static_cast<int32_t>(v0), static_cast<int32_t>(v1)};
            const int32_t c_sw = S ^ r_sw;
            z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
                to_i32x4(sX[i0 * 16 + l16][c_sw]), b_frag, z0);
            if (has_i1) {
              z1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
                  to_i32x4(sX[(i0 + 1) * 16 + l16][c_sw]), b_frag, z1);
            }
          }
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const float2 ds0 = sXd[i0 * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
            acc[i0][k] = fmaf(ds0.x, static_cast<float>(z0[k]), acc[i0][k]);
            if constexpr (CODE_ID != 3) acc[i0][k] = fmaf(kBias, ds0.y, acc[i0][k]);
          }
          if (has_i1) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
              const float2 ds1 = sXd[(i0 + 1) * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
              acc[i0 + 1][k] = fmaf(ds1.x, static_cast<float>(z1[k]), acc[i0 + 1][k]);
              if constexpr (CODE_ID != 3) acc[i0 + 1][k] = fmaf(kBias, ds1.y, acc[i0 + 1][k]);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

template <int32_t MTILE>
__device__ __forceinline__ void nc_fitq2_dense_wmma_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) noexcept {
  if (M <= 0) return;
  const int32_t wg_rt = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * MTILE;
  const int32_t tr = N >> 4;
  if (wg_rt >= tr || tile_m >= M) return;
  const int32_t tc = K >> 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ uint4 sX[MTILE][8];
  __shared__ float2 sXd[MTILE];
  alignas(16) __shared__ uint32_t sW[8][224];

  constexpr int32_t IM = MTILE / 16;
  kps::keel::gpu_compat::f32_vec8_t acc[IM];
#pragma unroll
  for (int32_t i = 0; i < IM; ++i) acc[i] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  switch (code_id) {
    case 3: nc_fitq2_dense_wmma_body<3, MTILE>(tiles, X_q8, X_ds, sX, sXd, sW, M, tile_m, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    case 2: nc_fitq2_dense_wmma_body<2, MTILE>(tiles, X_q8, X_ds, sX, sXd, sW, M, tile_m, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    case 1: nc_fitq2_dense_wmma_body<1, MTILE>(tiles, X_q8, X_ds, sX, sXd, sW, M, tile_m, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
    default: nc_fitq2_dense_wmma_body<0, MTILE>(tiles, X_q8, X_ds, sX, sXd, sW, M, tile_m, wg_rt, tr, tc, tid, wave, lane, l16, lhi, acc); break;
  }

  const int32_t out_n = (wg_rt + wave) * 16 + l16;
  if (out_n < N) {
    const float se = s_eff[out_n];
#pragma unroll
    for (int32_t i = 0; i < IM; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + static_cast<size_t>(out_n);
          const float v = acc[i][k] * se;
          Y[idx] = add_residual ? (Y[idx] + v) : v;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_fitq2_dense_wmma16(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  nc_fitq2_dense_wmma_entry<16>(tiles, s_eff, X_q8, X_ds, Y, M, N, K, code_id, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_fitq2_dense_wmma32(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  nc_fitq2_dense_wmma_entry<32>(tiles, s_eff, X_q8, X_ds, Y, M, N, K, code_id, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_fitq2_dense_wmma48(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  nc_fitq2_dense_wmma_entry<48>(tiles, s_eff, X_q8, X_ds, Y, M, N, K, code_id, add_residual);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_nc_fitq2_dense_wmma64(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ X_q8,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t code_id,
    int32_t add_residual) {
  nc_fitq2_dense_wmma_entry<64>(tiles, s_eff, X_q8, X_ds, Y, M, N, K, code_id, add_residual);
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::nemochonk_kernels
