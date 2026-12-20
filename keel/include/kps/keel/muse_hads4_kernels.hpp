// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Native Single-Quant Had128+g128 h75 MSE (s4 + FP16 scale) Kernels.
//
// Composes `muse_aql_kernels.hpp` helpers so one clean-room Apache-2.0 header
// compiles identically for AMD RDNA3.5 (gfx1151 .hsaco) and NVIDIA sm_86+/sm_120 (.cubin).
//
// Weight encoding (`AMUSE001 v2`, `Had128S4H75`):
//   For each 128-element group along K (after normalized orthogonal FWHT-128):
//     d_w  = fp16(scale)   (stored as uint16_t, [N, K / 128])
//     q_w  = clamp(floor(w / d_w), -8, 7)  (two's-complement 4-bit nibble, [N, K / 2])
//     w_hat = (q_w + 0.5) * d_w
//
// Exact dot-product identity with symmetric quantized activations x_hat = q_x * d_x:
//   w . x = d_w * d_x * (dot(q_w, q_x) + 0.5 * sum_{k=0..127}(q_x[k]))
// With activation quantizers storing `gsum_x = 0.5f * sum(q_x)`:
//   acc = fmaf(d_w * d_x, static_cast<float>(dot) + gsum_x, acc)
//
// Zero double-quant, zero MXFP4 LUT unpack, zero prefill shadow VRAM.

#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace kps::keel::muse_kernels {

// Branchless exact two's-complement signed 4-bit nibble [-8..7] sign-extension
// across 4 packed bytes (bit 3 in each nibble -> 0xF8 mask, zero cross-byte carry).
__device__ __forceinline__ uint32_t muse_sext_s4x4_to_i8x4(uint32_t x) noexcept {
  const uint32_t m = x & 0x0F0F0F0Fu;
  const uint32_t s = m & 0x08080808u;
  return (m & 0x07070707u) | (s * 0x1Fu);
}

// Unpacks 8 contiguous signed 4-bit nibbles (dims 0..7) into 2 packed int8x4 words.
__device__ __forceinline__ void muse_unpack_s4x8_i8x2(
    uint32_t w, uint32_t& out0, uint32_t& out1) noexcept {
  const uint32_t ev = muse_sext_s4x4_to_i8x4(w);
  const uint32_t od = muse_sext_s4x4_to_i8x4(w >> 4u);
#if defined(__CUDACC__)
  out0 = __byte_perm(ev, od, 0x5140u);
  out1 = __byte_perm(ev, od, 0x7362u);
#else
  out0 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  out1 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
#endif
}

__device__ __forceinline__ int32_t muse_dot_s4x32_q8(uint4 wq, uint4 xa, uint4 xb) noexcept {
  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  muse_unpack_s4x8_i8x2(wq.x, w0, w1);
  muse_unpack_s4x8_i8x2(wq.y, w2, w3);
  muse_unpack_s4x8_i8x2(wq.z, w4, w5);
  muse_unpack_s4x8_i8x2(wq.w, w6, w7);
  int32_t s = 0;
  s = muse_sdot4(w0, xa.x, s);
  s = muse_sdot4(w1, xa.y, s);
  s = muse_sdot4(w2, xa.z, s);
  s = muse_sdot4(w3, xa.w, s);
  s = muse_sdot4(w4, xb.x, s);
  s = muse_sdot4(w5, xb.y, s);
  s = muse_sdot4(w6, xb.z, s);
  s = muse_sdot4(w7, xb.w, s);
  return s;
}

__device__ __forceinline__ int32_t muse_wave_sum_i32(int32_t v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

// Shared Wave32 helper: orthogonal FWHT-128 -> symmetric signed int8 [-127..+127]
// + FP32 scale + gsum_x = 0.5f * sum(q_x).
__device__ __forceinline__ void muse_fwht128_pack_s8_gsum_wave32(
    float4 v,
    int32_t lane,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum) noexcept {
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = muse_wave_max(amax);
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
  const int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
  const int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
  const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);
  *reinterpret_cast<uint32_t*>(out_q8 + static_cast<size_t>(lane) * 4u) = pk;
  const int32_t qsum = muse_wave_sum_i32(q0 + q1 + q2 + q3);
  if (lane == 0) {
    *out_d = d;
    *out_gsum = 0.5f * static_cast<float>(qsum);
  }
}

// Shared Wave32 helper: orthogonal FWHT-128 -> symmetric signed int4 [-7..+7]
// + FP32 scale + gsum_x = 0.5f * sum(q_x).
__device__ __forceinline__ void muse_fwht128_pack_s4_gsum_wave32(
    float4 v,
    int32_t lane,
    float clip,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum) noexcept {
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = muse_wave_max(amax);
  const float eff_clip = (clip > 0.0f) ? clip : 1.0f;
  const float range = amax * eff_clip;
  const float d = range * (1.0f / 7.0f);
  const float inv = (range > 1e-30f) ? (7.0f / range) : 0.0f;
  const int32_t q0 = max(-7, min(7, __float2int_rn(v.x * inv)));
  const int32_t q1 = max(-7, min(7, __float2int_rn(v.y * inv)));
  const int32_t q2 = max(-7, min(7, __float2int_rn(v.z * inv)));
  const int32_t q3 = max(-7, min(7, __float2int_rn(v.w * inv)));
  const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFu) |
                      ((static_cast<uint32_t>(q1) & 0xFu) << 4u) |
                      ((static_cast<uint32_t>(q2) & 0xFu) << 8u) |
                      ((static_cast<uint32_t>(q3) & 0xFu) << 12u);
  *reinterpret_cast<uint16_t*>(out_q4 + static_cast<size_t>(lane) * 2u) =
      static_cast<uint16_t>(pk);
  const int32_t qsum = muse_wave_sum_i32(q0 + q1 + q2 + q3);
  if (lane == 0) {
    *out_d = d;
    *out_gsum = 0.5f * static_cast<float>(qsum);
  }
}

// ---------------------------------------------------------------------------
// 1. Activation quantizers (fused FWHT-128 + quant + gsum_x)
// ---------------------------------------------------------------------------

// Grid: (((K / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_had128_q8_gsum(
    const float* __restrict__ x,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t x_off = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 128u +
                       static_cast<size_t>(lane) * 4u;
  const float4 v = *reinterpret_cast<const float4*>(x + x_off);
  const size_t q_off = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 128u;
  const size_t s_off = static_cast<size_t>(m) * n_grp + g;
  muse_fwht128_pack_s8_gsum_wave32(v, lane, out_q8 + q_off, out_d + s_off, out_gsum + s_off);
}

// Fused SwiGLU + FWHT-128 + Q8 + gsum: gu[M, 2*H] (H % 128 == 0).
// Grid: (((H / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu_had128_q8_gsum(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = H >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t col = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float4 gt = *reinterpret_cast<const float4*>(row + col);
  const float4 up = *reinterpret_cast<const float4*>(row + H + col);
  const float4 v = make_float4(
      muse_silu(gt.x) * up.x,
      muse_silu(gt.y) * up.y,
      muse_silu(gt.z) * up.z,
      muse_silu(gt.w) * up.w);
  if (out_f32) {
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H + col) = v;
  }
  const size_t q_off = static_cast<size_t>(m) * H + static_cast<size_t>(g) * 128u;
  const size_t s_off = static_cast<size_t>(m) * n_grp + g;
  muse_fwht128_pack_s8_gsum_wave32(v, lane, out_q8 + q_off, out_d + s_off, out_gsum + s_off);
}

// Grid: (((K / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_had128_s4_gsum(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t K,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t x_off = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 128u +
                       static_cast<size_t>(lane) * 4u;
  const float4 v = *reinterpret_cast<const float4*>(x + x_off);
  const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(K >> 1) +
                       static_cast<size_t>(g) * 64u;
  const size_t s_off = static_cast<size_t>(m) * n_grp + g;
  muse_fwht128_pack_s4_gsum_wave32(
      v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
}

// Fused SwiGLU + FWHT-128 + s4 + gsum: gu[M, 2*H] (H % 128 == 0).
// Grid: (((H / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu_had128_s4_gsum(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = H >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t col = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float4 gt = *reinterpret_cast<const float4*>(row + col);
  const float4 up = *reinterpret_cast<const float4*>(row + H + col);
  const float4 v = make_float4(
      muse_silu(gt.x) * up.x,
      muse_silu(gt.y) * up.y,
      muse_silu(gt.z) * up.z,
      muse_silu(gt.w) * up.w);
  if (out_f32) {
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H + col) = v;
  }
  const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(H >> 1) +
                       static_cast<size_t>(g) * 64u;
  const size_t s_off = static_cast<size_t>(m) * n_grp + g;
  muse_fwht128_pack_s4_gsum_wave32(
      v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
}

// ---------------------------------------------------------------------------
// 2. Decode M=1 GEMV & fused MLP gate+up+SwiGLU+FWHT128+Q8+gsum
// ---------------------------------------------------------------------------

// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 rows/WG, 512 B coalesced bursts).
extern "C" __global__ void __launch_bounds__(128) k_muse_had128s4_gemv_m1_q8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (wave_gid >= N) return;

  const int32_t n_sub = K >> 5;  // 32-elem chunks = 4 per 128-elem group
  const int32_t n_grp = K >> 7;
  const uint4* wrow = reinterpret_cast<const uint4*>(
      w_q4 + static_cast<size_t>(wave_gid) * static_cast<size_t>(K >> 1));
  const uint16_t* srow = w_sc + static_cast<size_t>(wave_gid) * sc_stride;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
  const bool is_grp_lead = ((lane & 3) == 0);

  auto step_sub = [&](int32_t b) __attribute__((always_inline)) -> float {
    const int32_t g = b >> 2;
    const uint4 wq = muse_ld_cs_v4_u32(&wrow[b]);
    const float hs = dev_f16_to_f32(muse_ld_cs_u16(&srow[g])) * x_qd[g];
    const float gsum = is_grp_lead ? x_gsum[g] : 0.0f;
    const uint4 xa = x4[b * 2 + 0];
    const uint4 xb = x4[b * 2 + 1];
    return hs * (static_cast<float>(muse_dot_s4x32_q8(wq, xa, xb)) + gsum);
  };

  float acc = 0.0f;
#if !defined(__CUDACC__)
  if ((n_grp & 31) == 0 && n_grp >= 32) {
    const int32_t b_start = (wave_gid & 3) << 5;
    int32_t b = b_start + lane;
#pragma unroll 1
    for (; b + 32 < n_sub; b += 64) {
      acc += step_sub(b) + step_sub(b + 32);
    }
    if (b < n_sub) acc += step_sub(b);
    b = lane;
#pragma unroll 1
    for (; b + 32 < b_start; b += 64) {
      acc += step_sub(b) + step_sub(b + 32);
    }
    if (b < b_start) acc += step_sub(b);
  } else
#endif
  {
    int32_t b = lane;
#pragma unroll 1
    for (; b + 32 < n_sub; b += 64) {
      const int32_t g0 = b >> 2;
      const int32_t g1 = (b + 32) >> 2;
      const uint4 wq0 = muse_ld_cs_v4_u32(&wrow[b]);
      const uint4 wq1 = muse_ld_cs_v4_u32(&wrow[b + 32]);
      const float hs0 = dev_f16_to_f32(muse_ld_cs_u16(&srow[g0])) * x_qd[g0];
      const float hs1 = dev_f16_to_f32(muse_ld_cs_u16(&srow[g1])) * x_qd[g1];
      const float gs0 = is_grp_lead ? x_gsum[g0] : 0.0f;
      const float gs1 = is_grp_lead ? x_gsum[g1] : 0.0f;
      const uint4 xa0 = x4[b * 2 + 0], xb0 = x4[b * 2 + 1];
      const uint4 xa1 = x4[(b + 32) * 2 + 0], xb1 = x4[(b + 32) * 2 + 1];
      acc = fmaf(hs0, static_cast<float>(muse_dot_s4x32_q8(wq0, xa0, xb0)) + gs0, acc);
      acc = fmaf(hs1, static_cast<float>(muse_dot_s4x32_q8(wq1, xa1, xb1)) + gs1, acc);
    }
    for (; b < n_sub; b += 32) {
      acc += step_sub(b);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    y[wave_gid] = add_res ? (y[wave_gid] + acc) : acc;
  }
}

// Fused M=1 MLP [gate, up] -> SiLU(gate)*up -> FWHT-128 -> Q8 + d + gsum for mlp_down!
// 128 output rows per workgroup (1 full Had128 group), 8 waves x 16 pairs/wave.
// Grid: ((H + 127) / 128, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_mlp_gu_swiglu_m1_q8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ out_f32,     // nullable [H]
    int8_t* __restrict__ out_q8,     // [H] in Had128 space
    float* __restrict__ out_d,       // [H / 128]
    float* __restrict__ out_gsum,    // [H / 128]
    int32_t H,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_out = static_cast<int32_t>(blockIdx.x);
  const int32_t h_base = g_out * 128;
  if (h_base >= H) return;

  const int32_t n_sub = K >> 5;
  const size_t row_bytes = static_cast<size_t>(K >> 1);
  const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
  const bool is_grp_lead = ((lane & 3) == 0);

  __shared__ float s_v[128];

  for (int32_t p = 0; p < 16; ++p) {
    const int32_t local_r = p * 8 + wave;
    const int32_t r = h_base + local_r;
    if (r < H) {
      const uint4* wg_ptr = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(r) * row_bytes);
      const uint4* wu_ptr = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(r + H) * row_bytes);
      const uint16_t* sg_ptr = w_sc + static_cast<size_t>(r) * sc_stride;
      const uint16_t* su_ptr = w_sc + static_cast<size_t>(r + H) * sc_stride;

      float ag = 0.0f;
      float au = 0.0f;
#pragma unroll 1
      for (int32_t b = lane; b < n_sub; b += 32) {
        const int32_t g = b >> 2;
        const uint4 wg = muse_ld_cs_v4_u32(&wg_ptr[b]);
        const uint4 wu = muse_ld_cs_v4_u32(&wu_ptr[b]);
        const float xd = x_qd[g];
        const float gs = is_grp_lead ? x_gsum[g] : 0.0f;
        const float hsg = dev_f16_to_f32(muse_ld_cs_u16(&sg_ptr[g])) * xd;
        const float hsu = dev_f16_to_f32(muse_ld_cs_u16(&su_ptr[g])) * xd;
        const uint4 xa = x4[b * 2 + 0];
        const uint4 xb = x4[b * 2 + 1];
        ag = fmaf(hsg, static_cast<float>(muse_dot_s4x32_q8(wg, xa, xb)) + gs, ag);
        au = fmaf(hsu, static_cast<float>(muse_dot_s4x32_q8(wu, xa, xb)) + gs, au);
      }
      ag = muse_wave_sum(ag);
      au = muse_wave_sum(au);
      if (lane == 0) {
        const float val = muse_silu(ag) * au;
        s_v[local_r] = val;
        if (out_f32) out_f32[r] = val;
      }
    } else if (lane == 0) {
      s_v[local_r] = 0.0f;
    }
  }
  __syncthreads();

  if (wave == 0) {
    const float4 v = *reinterpret_cast<const float4*>(s_v + lane * 4);
    muse_fwht128_pack_s8_gsum_wave32(
        v, lane, out_q8 + h_base, out_d + g_out, out_gsum + g_out);
  }
}

// ---------------------------------------------------------------------------
// 3. Batched INT8 WMMA GEMMs (M <= 16, M <= 32, 33 <= M <= 127)
//    Direct s4 -> s8 unpack into sB once per 128-K group; 1 FP32 scale FMA
//    per 128-K group (4x fewer scale FMAs than MXFP4 g32!).
// ---------------------------------------------------------------------------

template <int32_t M_TILE>
__device__ __forceinline__ void muse_had128s4_wmma_int8_m16_body(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  static_assert(M_TILE == 16, "M_TILE must be 16");
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[16][8];
  __shared__ uint4 sB[64][8];
  __shared__ float sAd[16];
  __shared__ float sAg[16];
  __shared__ float sBd[64];

  // A load: 16 rows x 8 uint4 (128 bytes/row) = 128 threads x 1 uint4.
  const int32_t ar = tid >> 3;  // 0..15
  const int32_t ac = tid & 7;   // 0..7
  const int32_t a_sw = ac ^ (ar & 7);

  // B load: 64 rows x 4 uint4 (64 bytes/row of s4) = 128 threads x 2 uint4.
  const int32_t wr0 = tid >> 2;  // 0..31
  const int32_t wb = tid & 3;    // 0..3
  const int32_t gr0 = wg_n + wr0;
  const int32_t gr1 = wg_n + 32 + wr0;
  const uint4* wp0 = (gr0 < N) ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(gr0) * row_bytes) : nullptr;
  const uint4* wp1 = (gr1 < N) ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(gr1) * row_bytes) : nullptr;
  const uint16_t* sp0 = (gr0 < N) ? (w_sc + static_cast<size_t>(gr0) * sc_stride) : nullptr;
  const uint16_t* sp1 = (gr1 < N) ? (w_sc + static_cast<size_t>(gr1) * sc_stride) : nullptr;

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t wn = wave * 16;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t ar_ld = lane & 15;
  const int32_t br_ld = wn + ((lane >> 4) << 3) + (lane & 7);
  const int32_t k_half_a = lane >> 4;
  const int32_t k_half_b = (lane >> 3) & 1;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wn = wave * 16;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  auto unpack_s4_row = [&](int32_t row_idx, uint4 q) __attribute__((always_inline)) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_s4x8_i8x2(q.x, u0, u1);
    muse_unpack_s4x8_i8x2(q.y, u2, u3);
    muse_unpack_s4x8_i8x2(q.z, u4, u5);
    muse_unpack_s4x8_i8x2(q.w, u6, u7);
    sB[row_idx][(wb * 2 + 0) ^ (row_idx & 7)] = make_uint4(u0, u1, u2, u3);
    sB[row_idx][(wb * 2 + 1) ^ (row_idx & 7)] = make_uint4(u4, u5, u6, u7);
  };

  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t k0 = g << 7;
    sA[ar][a_sw] = (ar < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(ar) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q0 = wp0 ? muse_ld_cs_v4_u32(&wp0[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1 = wp1 ? muse_ld_cs_v4_u32(&wp1[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    unpack_s4_row(wr0, q0);
    unpack_s4_row(32 + wr0, q1);
    if (tid < 16) {
      sAd[tid] = (tid < M) ? x_qd[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
      sAg[tid] = (tid < M) ? x_gsum[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
    }
    if (wb == 0) {
      sBd[wr0] = sp0 ? dev_f16_to_f32(muse_ld_cs_u16(&sp0[g])) : 0.0f;
      sBd[32 + wr0] = sp1 ? dev_f16_to_f32(muse_ld_cs_u16(&sp1[g])) : 0.0f;
    }
    __syncthreads();

#if defined(__CUDACC__)
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      muse_cuda_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[ar_ld][(sb * 2 + k_half_a) ^ (ar_ld & 7)]);
      muse_cuda_ldmatrix_x4_b16(b00, b01, b10, b11, &sB[br_ld][(sb * 2 + k_half_b) ^ (br_ld & 7)]);
#else
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      a0 = reinterpret_cast<const uint32_t*>(&sA[gid][cb0])[tid4];
      a1 = reinterpret_cast<const uint32_t*>(&sA[gid + 8][cb0])[tid4];
      a2 = reinterpret_cast<const uint32_t*>(&sA[gid][cb1])[tid4];
      a3 = reinterpret_cast<const uint32_t*>(&sA[gid + 8][cb1])[tid4];
      b00 = reinterpret_cast<const uint32_t*>(&sB[wn + gid][cb0])[tid4];
      b01 = reinterpret_cast<const uint32_t*>(&sB[wn + gid][cb1])[tid4];
      b10 = reinterpret_cast<const uint32_t*>(&sB[wn + 8 + gid][cb0])[tid4];
      b11 = reinterpret_cast<const uint32_t*>(&sB[wn + 8 + gid][cb1])[tid4];
#endif
      muse_cuda_mma_m16n8k32_s32_s8(d0, a0, a1, a2, a3, b00, b01, d0);
      muse_cuda_mma_m16n8k32_s32_s8(d1, a0, a1, a2, a3, b10, b11, d1);
    }
    const float xd0 = sAd[gid], xd1 = sAd[gid + 8];
    const float xg0 = sAg[gid], xg1 = sAg[gid + 8];
    const float hs00 = sBd[wn + tid4 * 2 + 0], hs01 = sBd[wn + tid4 * 2 + 1];
    const float hs10 = sBd[wn + 8 + tid4 * 2 + 0], hs11 = sBd[wn + 8 + tid4 * 2 + 1];
    acc[0][0] = fmaf(hs00 * xd0, static_cast<float>(d0[0]) + xg0, acc[0][0]);
    acc[0][1] = fmaf(hs01 * xd0, static_cast<float>(d0[1]) + xg0, acc[0][1]);
    acc[0][2] = fmaf(hs00 * xd1, static_cast<float>(d0[2]) + xg1, acc[0][2]);
    acc[0][3] = fmaf(hs01 * xd1, static_cast<float>(d0[3]) + xg1, acc[0][3]);
    acc[1][0] = fmaf(hs10 * xd0, static_cast<float>(d1[0]) + xg0, acc[1][0]);
    acc[1][1] = fmaf(hs11 * xd0, static_cast<float>(d1[1]) + xg0, acc[1][1]);
    acc[1][2] = fmaf(hs10 * xd1, static_cast<float>(d1[2]) + xg1, acc[1][2]);
    acc[1][3] = fmaf(hs11 * xd1, static_cast<float>(d1[3]) + xg1, acc[1][3]);
#else
    i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t a0 = to_i32x4(sA[l16][c_lo]);
      const i32_vec4_t b0 = to_i32x4(sB[wn + l16][c_lo]);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, z0, false);
      const i32_vec4_t a1 = to_i32x4(sA[l16][c_hi]);
      const i32_vec4_t b1 = to_i32x4(sB[wn + l16][c_hi]);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, z0, false);
    }
    const float hs0 = sBd[wn + l16];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t mr = k * 2 + lhi;
      acc0[k] = fmaf(hs0 * sAd[mr], static_cast<float>(z0[k]) + sAg[mr], acc0[k]);
    }
#endif
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, 0, wg_n + wn + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t out_n0 = wg_n + wn + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// Grid: ((N + 63) / 64, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_had128s4_wmma16_int8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_had128s4_wmma_int8_m16_body<16>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
}

// Double-buffered 32x32 INT8 WMMA GEMM (2x2 waves, 1 barrier/128-K group,
// 1 FP32 scale FMA per 128-K group).
// Grid: ((N + 31) / 32, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 3) k_muse_had128s4_wmma32_int8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 32;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  if (n_grp <= 0) return;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[2][32][8];
  __shared__ uint4 sB[2][32][8];
  __shared__ float sAd[2][32];
  __shared__ float sAg[2][32];
  __shared__ float sBd[2][32];

  const int32_t wr0 = tid >> 2;  // 0..31
  const int32_t wb = tid & 3;    // 0..3
  const int32_t gr = wg_n + wr0;
  const uint4* wp = (gr < N) ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const uint16_t* sp = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;

  auto prefetch_w = [&](int32_t g, uint4& q, uint16_t& sc) __attribute__((always_inline)) {
    if (g < n_grp && wp) {
      q = muse_ld_cs_v4_u32(&wp[g * 4 + wb]);
      sc = (wb == 0) ? muse_ld_cs_u16(&sp[g]) : 0u;
    } else {
      q = make_uint4(0u, 0u, 0u, 0u);
      sc = 0u;
    }
  };
  auto unpack_w_to_sb = [&](int32_t st, uint4 q, uint16_t sc) __attribute__((always_inline)) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_s4x8_i8x2(q.x, u0, u1);
    muse_unpack_s4x8_i8x2(q.y, u2, u3);
    muse_unpack_s4x8_i8x2(q.z, u4, u5);
    muse_unpack_s4x8_i8x2(q.w, u6, u7);
    sB[st][wr0][(wb * 2 + 0) ^ (wr0 & 7)] = make_uint4(u0, u1, u2, u3);
    sB[st][wr0][(wb * 2 + 1) ^ (wr0 & 7)] = make_uint4(u4, u5, u6, u7);
    if (wb == 0) sBd[st][wr0] = dev_f16_to_f32(sc);
  };

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t m_base = (wave >> 1) * 16;
  const int32_t n_base = (wave & 1) * 16;
  const int32_t g_stagger = 0;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t ar_ld = m_base + (lane & 15);
  const int32_t br_ld = n_base + ((lane >> 4) << 3) + (lane & 7);
  const int32_t k_half_a = lane >> 4;
  const int32_t k_half_b = (lane >> 3) & 1;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t m_base = (wave >> 1) * 16;
  const int32_t n_base = (wave & 1) * 16;
  const int32_t g_stagger = ((n_grp & 3) == 0 && n_grp >= 32)
      ? ((static_cast<int32_t>(blockIdx.x) & 7) << 2) % n_grp : 0;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  const int32_t ar0 = tid >> 3;  // 0..15
  const int32_t ac = tid & 7;    // 0..7
  const int32_t a_st_sw = ac ^ (ar0 & 7);

  auto load_a_stage = [&](int32_t st, int32_t g) __attribute__((always_inline)) {
    const int32_t k0 = g << 7;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t ar = ar0 + p * 16;
      const bool ok = (ar < M);
      const uint8_t* gptr = ok ? (reinterpret_cast<const uint8_t*>(x_q8) + static_cast<size_t>(ar) * K + k0 + (ac << 4))
                               : reinterpret_cast<const uint8_t*>(x_q8);
      muse_cuda_cp_async_16b(&sA[st][ar][a_st_sw], gptr, ok ? 16 : 0);
    }
    muse_cuda_cp_async_commit();
#else
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t ar = ar0 + p * 16;
      sA[st][ar][a_st_sw] = (ar < M)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(ar) * K + k0 + (ac << 4))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#endif
    if (tid < 32) {
      sAd[st][tid] = (tid < M) ? x_qd[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
      sAg[st][tid] = (tid < M) ? x_gsum[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
    }
  };

  uint4 pf_q;
  uint16_t pf_s;
  prefetch_w(g_stagger, pf_q, pf_s);
  load_a_stage(0, g_stagger);
  unpack_w_to_sb(0, pf_q, pf_s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_wait<0>();
#endif
  __syncthreads();

  for (int32_t gs = 0; gs < n_grp; ++gs) {
    const int32_t cur = gs & 1;
    const int32_t nxt = cur ^ 1;
    const bool has_next = (gs + 1 < n_grp);
    if (has_next) {
      int32_t g_next = gs + 1 + g_stagger;
      if (g_next >= n_grp) g_next -= n_grp;
      prefetch_w(g_next, pf_q, pf_s);
      load_a_stage(nxt, g_next);
    }

#if defined(__CUDACC__)
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      muse_cuda_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[cur][ar_ld][(sb * 2 + k_half_a) ^ (ar_ld & 7)]);
      muse_cuda_ldmatrix_x4_b16(b00, b01, b10, b11, &sB[cur][br_ld][(sb * 2 + k_half_b) ^ (br_ld & 7)]);
#else
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      a0 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid][cb0])[tid4];
      a1 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid + 8][cb0])[tid4];
      a2 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid][cb1])[tid4];
      a3 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid + 8][cb1])[tid4];
      b00 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + gid][cb0])[tid4];
      b01 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + gid][cb1])[tid4];
      b10 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + 8 + gid][cb0])[tid4];
      b11 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + 8 + gid][cb1])[tid4];
#endif
      muse_cuda_mma_m16n8k32_s32_s8(d0, a0, a1, a2, a3, b00, b01, d0);
      muse_cuda_mma_m16n8k32_s32_s8(d1, a0, a1, a2, a3, b10, b11, d1);
    }
    const float xd0 = sAd[cur][m_base + gid], xd1 = sAd[cur][m_base + gid + 8];
    const float xg0 = sAg[cur][m_base + gid], xg1 = sAg[cur][m_base + gid + 8];
    const float hs00 = sBd[cur][n_base + tid4 * 2 + 0], hs01 = sBd[cur][n_base + tid4 * 2 + 1];
    const float hs10 = sBd[cur][n_base + 8 + tid4 * 2 + 0], hs11 = sBd[cur][n_base + 8 + tid4 * 2 + 1];
    acc[0][0] = fmaf(hs00 * xd0, static_cast<float>(d0[0]) + xg0, acc[0][0]);
    acc[0][1] = fmaf(hs01 * xd0, static_cast<float>(d0[1]) + xg0, acc[0][1]);
    acc[0][2] = fmaf(hs00 * xd1, static_cast<float>(d0[2]) + xg1, acc[0][2]);
    acc[0][3] = fmaf(hs01 * xd1, static_cast<float>(d0[3]) + xg1, acc[0][3]);
    acc[1][0] = fmaf(hs10 * xd0, static_cast<float>(d1[0]) + xg0, acc[1][0]);
    acc[1][1] = fmaf(hs11 * xd0, static_cast<float>(d1[1]) + xg0, acc[1][1]);
    acc[1][2] = fmaf(hs10 * xd1, static_cast<float>(d1[2]) + xg1, acc[1][2]);
    acc[1][3] = fmaf(hs11 * xd1, static_cast<float>(d1[3]) + xg1, acc[1][3]);
#else
    i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int32_t sb = 0; sb < 4; ++sb) {
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t a0 = to_i32x4(sA[cur][m_base + l16][c_lo]);
      const i32_vec4_t b0 = to_i32x4(sB[cur][n_base + l16][c_lo]);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, z0, false);
      const i32_vec4_t a1 = to_i32x4(sA[cur][m_base + l16][c_hi]);
      const i32_vec4_t b1 = to_i32x4(sB[cur][n_base + l16][c_hi]);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, z0, false);
    }
    const float hs0 = sBd[cur][n_base + l16];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t mr = m_base + k * 2 + lhi;
      acc0[k] = fmaf(hs0 * sAd[cur][mr], static_cast<float>(z0[k]) + sAg[cur][mr], acc0[k]);
    }
#endif

    if (has_next) {
      unpack_w_to_sb(nxt, pf_q, pf_s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
    }
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, m_base, wg_n + n_base + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t out_n0 = wg_n + n_base + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = m_base + k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// 64x128 INT8 WMMA GEMM for 33 <= M <= 127 (or non-iu4 prefill).
// 2x4 waves (32x32 per wave), 256 threads, 25 KiB LDS/SMEM.
// Grid: ((N + 127) / 128, (M + 63) / 64, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_had128s4_wmma64_int8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (wg_n >= N || wg_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[64][8];
  __shared__ uint4 sB[128][8];
  __shared__ float sAd[64];
  __shared__ float sAg[64];
  __shared__ float sBd[128];

  const int32_t ar0 = tid >> 3;  // 0..31
  const int32_t ac = tid & 7;    // 0..7
  const int32_t a_sw0 = ac ^ (ar0 & 7);
  const int32_t wr0 = tid >> 2;  // 0..63
  const int32_t wb = tid & 3;    // 0..3

  const uint4* wp0 = (wg_n + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(wg_n + wr0) * row_bytes) : nullptr;
  const uint4* wp1 = (wg_n + 64 + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(wg_n + 64 + wr0) * row_bytes) : nullptr;
  const uint16_t* sp0 = (wg_n + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + wr0) * sc_stride) : nullptr;
  const uint16_t* sp1 = (wg_n + 64 + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + 64 + wr0) * sc_stride) : nullptr;

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc0[4][4], acc1[4][4];
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    acc0[t][0] = 0.f; acc0[t][1] = 0.f; acc0[t][2] = 0.f; acc0[t][3] = 0.f;
    acc1[t][0] = 0.f; acc1[t][1] = 0.f; acc1[t][2] = 0.f; acc1[t][3] = 0.f;
  }
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wm = (wave >> 2) * 32;
  const int32_t wn = (wave & 3) * 32;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  auto unpack_s4_row = [&](int32_t row_idx, uint4 q) __attribute__((always_inline)) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_s4x8_i8x2(q.x, u0, u1);
    muse_unpack_s4x8_i8x2(q.y, u2, u3);
    muse_unpack_s4x8_i8x2(q.z, u4, u5);
    muse_unpack_s4x8_i8x2(q.w, u6, u7);
    sB[row_idx][(wb * 2 + 0) ^ (row_idx & 7)] = make_uint4(u0, u1, u2, u3);
    sB[row_idx][(wb * 2 + 1) ^ (row_idx & 7)] = make_uint4(u4, u5, u6, u7);
  };

  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t k0 = g << 7;
    sA[ar0][a_sw0] = (wg_m + ar0 < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(wg_m + ar0) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    sA[32 + ar0][a_sw0] = (wg_m + 32 + ar0 < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(wg_m + 32 + ar0) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q0 = wp0 ? muse_ld_cs_v4_u32(&wp0[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1 = wp1 ? muse_ld_cs_v4_u32(&wp1[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    unpack_s4_row(wr0, q0);
    unpack_s4_row(64 + wr0, q1);
    if (wb == 0) {
      sBd[wr0] = sp0 ? dev_f16_to_f32(muse_ld_cs_u16(&sp0[g])) : 0.0f;
      sBd[64 + wr0] = sp1 ? dev_f16_to_f32(muse_ld_cs_u16(&sp1[g])) : 0.0f;
    }
    if (tid < 64) {
      sAd[tid] = (wg_m + tid < M) ? x_qd[static_cast<size_t>(wg_m + tid) * n_grp + g] : 0.0f;
      sAg[tid] = (wg_m + tid < M) ? x_gsum[static_cast<size_t>(wg_m + tid) * n_grp + g] : 0.0f;
    }
    __syncthreads();

#if defined(__CUDACC__)
    auto do_half_m64_cuda = [&](int32_t m, float (&acc_m)[4][4]) __attribute__((always_inline)) {
      int32_t d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      const int32_t mr = wm + m * 16;
#pragma unroll 1
      for (int32_t sb = 0; sb < 4; ++sb) {
        const int32_t sw_g = gid & 7;
        const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
        const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[mr + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[mr + gid + 8][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[mr + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[mr + gid + 8][cb1])[tid4];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t nr = wn + t * 8 + gid;
          const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sB[nr][cb0])[tid4];
          const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sB[nr][cb1])[tid4];
          muse_cuda_mma_m16n8k32_s32_s8(d[t], a0, a1, a2, a3, b0, b1, d[t]);
        }
      }
      const float xd0 = sAd[mr + gid], xd1 = sAd[mr + gid + 8];
      const float xg0 = sAg[mr + gid], xg1 = sAg[mr + gid + 8];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const float hs0 = sBd[wn + t * 8 + tid4 * 2 + 0];
        const float hs1 = sBd[wn + t * 8 + tid4 * 2 + 1];
        acc_m[t][0] = fmaf(hs0 * xd0, static_cast<float>(d[t][0]) + xg0, acc_m[t][0]);
        acc_m[t][1] = fmaf(hs1 * xd0, static_cast<float>(d[t][1]) + xg0, acc_m[t][1]);
        acc_m[t][2] = fmaf(hs0 * xd1, static_cast<float>(d[t][2]) + xg1, acc_m[t][2]);
        acc_m[t][3] = fmaf(hs1 * xd1, static_cast<float>(d[t][3]) + xg1, acc_m[t][3]);
      }
    };
    do_half_m64_cuda(0, acc0);
    do_half_m64_cuda(1, acc1);
#else
    auto do_half_m64_amd = [&](int32_t i, f32_vec8_t& a_j0, f32_vec8_t& a_j1) __attribute__((always_inline)) {
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int32_t sb = 0; sb < 4; ++sb) {
        const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
        const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
        const i32_vec4_t a0 = to_i32x4(sA[wm + i * 16 + l16][c_lo]);
        const i32_vec4_t b00 = to_i32x4(sB[wn + l16][c_lo]);
        const i32_vec4_t b01 = to_i32x4(sB[wn + 16 + l16][c_lo]);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b00, z0, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b01, z1, false);
        const i32_vec4_t a1 = to_i32x4(sA[wm + i * 16 + l16][c_hi]);
        const i32_vec4_t b10 = to_i32x4(sB[wn + l16][c_hi]);
        const i32_vec4_t b11 = to_i32x4(sB[wn + 16 + l16][c_hi]);
        z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b10, z0, false);
        z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b11, z1, false);
      }
      const float bd0 = sBd[wn + l16];
      const float bd1 = sBd[wn + 16 + l16];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t mr = wm + i * 16 + k * 2 + lhi;
        const float ad = sAd[mr];
        const float ag = sAg[mr];
        a_j0[k] = fmaf(ad * bd0, static_cast<float>(z0[k]) + ag, a_j0[k]);
        a_j1[k] = fmaf(ad * bd1, static_cast<float>(z1[k]) + ag, a_j1[k]);
      }
    };
    do_half_m64_amd(0, acc00, acc01);
    do_half_m64_amd(1, acc10, acc11);
#endif
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    muse_cuda_store_m16n8(y, M, N, wg_m + wm, wg_n + wn + t * 8, gid, tid4, acc0[t], add_res);
    muse_cuda_store_m16n8(y, M, N, wg_m + wm + 16, wg_n + wn + t * 8, gid, tid4, acc1[t], add_res);
  }
#else
  auto store_col_amd = [&](int32_t j, const f32_vec8_t& a0, const f32_vec8_t& a1) __attribute__((always_inline)) {
    const int32_t out_n = wg_n + wn + j * 16 + l16;
    if (out_n >= N) return;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t out_m0 = wg_m + wm + k * 2 + lhi;
      if (out_m0 < M) {
        float& dst = y[static_cast<size_t>(out_m0) * N + out_n];
        dst = add_res ? (dst + a0[k]) : a0[k];
      }
      const int32_t out_m1 = out_m0 + 16;
      if (out_m1 < M) {
        float& dst = y[static_cast<size_t>(out_m1) * N + out_n];
        dst = add_res ? (dst + a1[k]) : a1[k];
      }
    }
  };
  store_col_amd(0, acc00, acc10);
  store_col_amd(1, acc01, acc11);
#endif
}

// ---------------------------------------------------------------------------
// 4. Native Zero-Shadow Had128+g128 INT4 Tensor Core GEMM (128x128x128 tile)
//    Reads AMUSE001 v2 weights (s4 nibbles + FP16 scales) DIRECTLY.
//    - CUDA: mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 + cp.async double-buffer
//    - AMD:  v_wmma_i32_16x16x16_iu4_w32, half-M folded (iacc[4] = 32 VGPRs) to
//            stay well below 128 VGPRs with 0 spills!
// Grid: ((N + 127) / 128, (M + 127) / 128, 1), Block: 256.
// ---------------------------------------------------------------------------

#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_had128s4_wmma128x128_iu4(
#else
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_had128s4_wmma128x128_iu4(
#endif
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 16;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_m = m_tile * 128;
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= N) return;

#if defined(__CUDACC__)
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t sw_g = gid & 3;
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 64;   // 0, 64
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[2][128][4];
  __shared__ uint4 sB[2][128][4];
  __shared__ float sAd[2][128];
  __shared__ float sAg[2][128];
  __shared__ float sBd[2][128];

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t sw_a1 = ac ^ ((64 + ar) & 3);
  const bool valid_x0 = (tile_m + ar < M);
  const bool valid_x1 = (tile_m + 64 + ar < M);
  const bool valid_w0 = (tile_n + ar < N);
  const bool valid_w1 = (tile_n + 64 + ar < N);
  const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
  const uint8_t* x_ptr1 = valid_x1 ? (x_q4 + static_cast<size_t>(tile_m + 64 + ar) * row_bytes + (ac << 4)) : x_q4;
  const uint8_t* w_ptr0 = valid_w0 ? (w_q4 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : w_q4;
  const uint8_t* w_ptr1 = valid_w1 ? (w_q4 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : w_q4;
  const float* xd_ptr = (tid < 128 && tile_m + tid < M) ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const float* xg_ptr = (tid < 128 && tile_m + tid < M) ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const uint16_t* wd_ptr = (tid >= 128 && tile_n + (tid - 128) < N)
      ? (w_sc + static_cast<size_t>(tile_n + (tid - 128)) * sc_stride) : nullptr;

  float acc0[8][4], acc1[8][4];
#pragma unroll
  for (int32_t t = 0; t < 8; ++t) {
    acc0[t][0] = 0.f; acc0[t][1] = 0.f; acc0[t][2] = 0.f; acc0[t][3] = 0.f;
    acc1[t][0] = 0.f; acc1[t][1] = 0.f; acc1[t][2] = 0.f; acc1[t][3] = 0.f;
  }

  auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
    const size_t g_off = static_cast<size_t>(g) * 64u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + g_off, valid_x0 ? 16 : 0);
    muse_cuda_cp_async_16b(&sA[buf][64 + ar][sw_a1], x_ptr1 + g_off, valid_x1 ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][ar][sw_a0], w_ptr0 + g_off, valid_w0 ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][64 + ar][sw_a1], w_ptr1 + g_off, valid_w1 ? 16 : 0);
    muse_cuda_cp_async_commit();
#else
    sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    sA[buf][64 + ar][sw_a1] = valid_x1 ? *reinterpret_cast<const uint4*>(x_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    sB[buf][ar][sw_a0] = valid_w0 ? *reinterpret_cast<const uint4*>(w_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    sB[buf][64 + ar][sw_a1] = valid_w1 ? *reinterpret_cast<const uint4*>(w_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
#endif
  };

  float vsc = 0.f;
  float vgs = 0.f;
  if (n_grp > 0) {
    issue_grp(0, 0);
    if (tid < 128) {
      vsc = xd_ptr ? xd_ptr[0] : 0.f;
      vgs = xg_ptr ? xg_ptr[0] : 0.f;
    } else {
      vsc = wd_ptr ? dev_f16_to_f32(wd_ptr[0]) : 0.f;
    }
  }

#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t cur = g & 1;
    if (tid < 128) {
      sAd[cur][tid] = vsc;
      sAg[cur][tid] = vgs;
    } else {
      sBd[cur][tid - 128] = vsc;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_wait<0>();
#endif
    __syncthreads();
    if (g + 1 < n_grp) {
      issue_grp(cur ^ 1, g + 1);
      if (tid < 128) {
        vsc = xd_ptr ? xd_ptr[g + 1] : 0.f;
        vgs = xg_ptr ? xg_ptr[g + 1] : 0.f;
      } else {
        vsc = wd_ptr ? dev_f16_to_f32(wd_ptr[g + 1]) : 0.f;
      }
    }

    auto do_half_m_cuda = [&](int32_t m, float (&acc_m)[8][4]) __attribute__((always_inline)) {
      int32_t iacc[8][4];
#pragma unroll
      for (int32_t t = 0; t < 8; ++t) {
        iacc[t][0] = 0; iacc[t][1] = 0; iacc[t][2] = 0; iacc[t][3] = 0;
      }
      const int32_t mr = wm + m * 16 + gid;
#pragma unroll
      for (int32_t u = 0; u < 2; ++u) {
        const int32_t cb0 = (u * 2 + 0) ^ sw_g;
        const int32_t cb1 = (u * 2 + 1) ^ sw_g;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[cur][mr][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[cur][mr + 8][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[cur][mr][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[cur][mr + 8][cb1])[tid4];
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          const int32_t nr = wn + t * 8 + gid;
          const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sB[cur][nr][cb0])[tid4];
          const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sB[cur][nr][cb1])[tid4];
          muse_cuda_mma_m16n8k64_s32_s4(iacc[t], a0, a1, a2, a3, b0, b1, iacc[t]);
        }
      }
      const float ad0 = sAd[cur][mr];
      const float ad1 = sAd[cur][mr + 8];
      const float ag0 = sAg[cur][mr];
      const float ag1 = sAg[cur][mr + 8];
#pragma unroll
      for (int32_t t = 0; t < 8; ++t) {
        const float bd0 = sBd[cur][wn + t * 8 + tid4 * 2 + 0];
        const float bd1 = sBd[cur][wn + t * 8 + tid4 * 2 + 1];
        acc_m[t][0] = fmaf(ad0 * bd0, static_cast<float>(iacc[t][0]) + ag0, acc_m[t][0]);
        acc_m[t][1] = fmaf(ad0 * bd1, static_cast<float>(iacc[t][1]) + ag0, acc_m[t][1]);
        acc_m[t][2] = fmaf(ad1 * bd0, static_cast<float>(iacc[t][2]) + ag1, acc_m[t][2]);
        acc_m[t][3] = fmaf(ad1 * bd1, static_cast<float>(iacc[t][3]) + ag1, acc_m[t][3]);
      }
    };
    do_half_m_cuda(0, acc0);
    do_half_m_cuda(1, acc1);
  }

  auto store_half_m_cuda = [&](int32_t m, const float (&acc_m)[8][4]) __attribute__((always_inline)) {
    const int32_t om0 = tile_m + wm + m * 16 + gid;
    const int32_t om1 = om0 + 8;
#pragma unroll
    for (int32_t t = 0; t < 8; ++t) {
      const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2 + 0;
      const int32_t on1 = on0 + 1;
      if (om0 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc_m[t][0]) : acc_m[t][0]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc_m[t][1]) : acc_m[t][1]; }
      }
      if (om1 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc_m[t][2]) : acc_m[t][2]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc_m[t][3]) : acc_m[t][3]; }
      }
    }
  };
  store_half_m_cuda(0, acc0);
  store_half_m_cuda(1, acc1);
#else
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using kps::keel::gpu_compat::i32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 64;   // 0, 64
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  // 21.5 KiB LDS -> up to 2-3 WGs/CU on gfx1151 (64 KiB LDS/CU).
  __shared__ uint4 sA[128][5];
  __shared__ uint4 sB[128][5];
  __shared__ float sAd[128];
  __shared__ float sAg[128];
  __shared__ float sBd[128];

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const uint8_t* x_ptr0 = (tile_m + ar < M) ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : nullptr;
  const uint8_t* x_ptr1 = (tile_m + 64 + ar < M) ? (x_q4 + static_cast<size_t>(tile_m + 64 + ar) * row_bytes + (ac << 4)) : nullptr;
  const uint8_t* w_ptr0 = (tile_n + ar < N) ? (w_q4 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : nullptr;
  const uint8_t* w_ptr1 = (tile_n + 64 + ar < N) ? (w_q4 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : nullptr;
  const float* xd_ptr = (tid < 128 && tile_m + tid < M) ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const float* xg_ptr = (tid < 128 && tile_m + tid < M) ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const uint16_t* wd_ptr = (tid >= 128 && tile_n + (tid - 128) < N)
      ? (w_sc + static_cast<size_t>(tile_n + (tid - 128)) * sc_stride) : nullptr;

  f32_vec8_t acc0[4], acc1[4];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    acc0[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc1[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    const size_t g_off = static_cast<size_t>(g) * 64u;
    sA[ar][ac] = x_ptr0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    sA[64 + ar][ac] = x_ptr1 ? *reinterpret_cast<const uint4*>(x_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    sB[ar][ac] = w_ptr0 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr0 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
    sB[64 + ar][ac] = w_ptr1 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr1 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
    if (tid < 128) {
      sAd[tid] = xd_ptr ? xd_ptr[g] : 0.f;
      sAg[tid] = xg_ptr ? xg_ptr[g] : 0.f;
    } else {
      sBd[tid - 128] = wd_ptr ? dev_f16_to_f32(wd_ptr[g]) : 0.f;
    }
    __syncthreads();

    // Fold one 16-row M half at a time with scalarized acc0/acc1 (0 scratch!).
    auto do_half_m_amd = [&](int32_t i, f32_vec8_t (&acc_m)[4]) __attribute__((always_inline)) {
      i32_vec8_t iacc[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        iacc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
      }
#pragma unroll 1
      for (int32_t u = 0; u < 4; ++u) {
        const uint4 ua = sA[wm + i * 16 + l16][u];
        const i32_vec2_t a_lo = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
        const i32_vec2_t a_hi = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const uint4 ub = sB[wn + j * 16 + l16][u];
          const i32_vec2_t b_lo = {static_cast<int32_t>(ub.x), static_cast<int32_t>(ub.y)};
          const i32_vec2_t b_hi = {static_cast<int32_t>(ub.z), static_cast<int32_t>(ub.w)};
          iacc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_lo, true, b_lo, iacc[j], false);
          iacc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_hi, true, b_hi, iacc[j], false);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
      float bd[4];
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) bd[j] = sBd[wn + j * 16 + l16];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t mr = wm + i * 16 + k * 2 + lhi;
        const float ad = sAd[mr];
        const float ag = sAg[mr];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          acc_m[j][k] = fmaf(ad * bd[j], static_cast<float>(iacc[j][k]) + ag, acc_m[j][k]);
        }
      }
    };
    do_half_m_amd(0, acc0);
    do_half_m_amd(1, acc1);
    if (g + 1 < n_grp) __syncthreads();
  }

#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= N) continue;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t out_m0 = tile_m + wm + k * 2 + lhi;
      if (out_m0 < M) {
        float& dst = y[static_cast<size_t>(out_m0) * N + out_n];
        dst = add_res ? (dst + acc0[j][k]) : acc0[j][k];
      }
      const int32_t out_m1 = out_m0 + 16;
      if (out_m1 < M) {
        float& dst = y[static_cast<size_t>(out_m1) * N + out_n];
        dst = add_res ? (dst + acc1[j][k]) : acc1[j][k];
      }
    }
  }
#endif
}

}  // namespace kps::keel::muse_kernels

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
