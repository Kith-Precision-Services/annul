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

// Zero-sign-extend Had128S4H75 unpack: flip bit 3 (u_w = q_w ^ 8 in [0..15]),
// which fits directly in positive signed int8 without sign-extension or IMUL.
// Exact dot-product identity with gsum_x = 0.5f * sum(q_x):
//   dot(q_w + 0.5, q_x) == dot(u_w, q_x) - 15.0f * gsum_x.
//
// On CUDA (`__CUDACC__`), Had128S4H75 weights are repacked in-place on load into
// Q(k) nibble-interleaved MMA-B lane order (`[N/8][K/128][lane]` uint4, pre-XOR'd
// with 0x88888888u, scales `[N/8][K/128][gid]` uint16_t) with zero extra VRAM
// and zero disk format change. All CUDA kernels (M=1..1024, incl. s4.u4 iu4)
// read that single buffer with zero SHFL, zero PRMT, zero XOR, and zero sB SMEM.
//
// AMD `gfx1151` consumes row-order raw s4 nibbles unchanged (iu4 uses `+gsum_x`).
#if defined(__CUDACC__)
__device__ __forceinline__ int32_t muse_dot_inter_u4_q8(
    uint4 qw, const uint32_t* x_base, int32_t tid4) noexcept {
  int32_t s = 0;
  s = muse_sdot4(qw.x & 0x0F0F0F0Fu,         __ldg(&x_base[0  + tid4]), s);
  s = muse_sdot4((qw.x >> 4u) & 0x0F0F0F0Fu, __ldg(&x_base[4  + tid4]), s);
  s = muse_sdot4(qw.y & 0x0F0F0F0Fu,         __ldg(&x_base[8  + tid4]), s);
  s = muse_sdot4((qw.y >> 4u) & 0x0F0F0F0Fu, __ldg(&x_base[12 + tid4]), s);
  s = muse_sdot4(qw.z & 0x0F0F0F0Fu,         __ldg(&x_base[16 + tid4]), s);
  s = muse_sdot4((qw.z >> 4u) & 0x0F0F0F0Fu, __ldg(&x_base[20 + tid4]), s);
  s = muse_sdot4(qw.w & 0x0F0F0F0Fu,         __ldg(&x_base[24 + tid4]), s);
  s = muse_sdot4((qw.w >> 4u) & 0x0F0F0F0Fu, __ldg(&x_base[28 + tid4]), s);
  return s;
}
#else
__device__ __forceinline__ void muse_unpack_u4x8_i8x2(
    uint32_t w, uint32_t& out0, uint32_t& out1) noexcept {
  const uint32_t wx = w ^ 0x88888888u;
  const uint32_t ev = wx & 0x0F0F0F0Fu;
  const uint32_t od = (wx >> 4u) & 0x0F0F0F0Fu;
  out0 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  out1 = __builtin_amdgcn_perm(od, ev, 0x07030602u);
}

__device__ __forceinline__ int32_t muse_dot_u4x32_q8(uint4 wq, uint4 xa, uint4 xb) noexcept {
  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  muse_unpack_u4x8_i8x2(wq.x, w0, w1);
  muse_unpack_u4x8_i8x2(wq.y, w2, w3);
  muse_unpack_u4x8_i8x2(wq.z, w4, w5);
  muse_unpack_u4x8_i8x2(wq.w, w6, w7);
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
#endif

// Cached FP16 weight-scale load (avoids non-temporal L0/L1 bypass).
__device__ __forceinline__ uint16_t muse_ld_cached_u16(const uint16_t* ptr) noexcept {
#if defined(__CUDACC__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

#if !defined(__CUDACC__)
__device__ __forceinline__ uint4 muse_ld_nt_v4_u32_amd(const uint4* ptr) noexcept {
#if defined(ANNUL_AMD_GFX12) && ANNUL_AMD_GFX12
  // RDNA4 (64 MiB Infinity Cache): keep weight loads cached so M-blocks reuse N-tiles in MALL.
  return *ptr;
#else
  using u32_vec4_t = uint32_t __attribute__((ext_vector_type(4)));
  const u32_vec4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32_vec4_t*>(ptr));
  return make_uint4(v.x, v.y, v.z, v.w);
#endif
}

// Shared AMD non-temporal pipelined dot product over one Had128S4H75 weight row.
// Composed by both k_muse_had128s4_gemv_m1_q8 and k_muse_had128s4_mlp_gu_swiglu_m1_q8.
// Uses sequential coalesced 512-byte wave bursts (b += 32) bypassing MALL/L2 so
// x_q8 stays hot in L0/L1 and up to PIPE cache lines stay in flight per wave.
template <int32_t PIPE>
__device__ __forceinline__ float muse_dot_row_had128s4_nt_amd(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint4* __restrict__ x4,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    int32_t row,
    int32_t K,
    int32_t lane,
    bool is_grp_lead) noexcept {
  const int32_t n_sub = K >> 5;
  const uint4* wr = reinterpret_cast<const uint4*>(
      w_q4 + static_cast<size_t>(row) * static_cast<size_t>(K >> 1));
  const uint16_t* sr = w_sc + static_cast<size_t>(row) * sc_stride;
  float acc = 0.0f;
  int32_t b = lane;
#pragma unroll 1
  for (; b + (PIPE - 1) * 32 < n_sub; b += PIPE * 32) {
    uint4 wv[PIPE];
#pragma unroll
    for (int32_t p = 0; p < PIPE; ++p) {
      wv[p] = muse_ld_nt_v4_u32_amd(&wr[b + p * 32]);
    }
#pragma unroll
    for (int32_t p = 0; p < PIPE; ++p) {
      const int32_t bp = b + p * 32;
      const int32_t g = bp >> 2;
      acc = fmaf(dev_f16_to_f32(muse_ld_cached_u16(&sr[g])) * x_qd[g],
                 static_cast<float>(muse_dot_u4x32_q8(wv[p], x4[bp * 2], x4[bp * 2 + 1])) +
                     (is_grp_lead ? (-15.0f * x_gsum[g]) : 0.0f),
                 acc);
    }
  }
  for (; b < n_sub; b += 32) {
    const uint4 wq = muse_ld_nt_v4_u32_amd(&wr[b]);
    const int32_t g = b >> 2;
    acc = fmaf(dev_f16_to_f32(muse_ld_cached_u16(&sr[g])) * x_qd[g],
               static_cast<float>(muse_dot_u4x32_q8(wq, x4[b * 2], x4[b * 2 + 1])) +
                   (is_grp_lead ? (-15.0f * x_gsum[g]) : 0.0f),
               acc);
  }
  return muse_wave_sum(acc);
}
#endif

// muse_wave_sum_i32 is defined once in muse_aql_kernels.hpp and composed here.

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
#if defined(__CUDACC__)
  // Q(k) nibble interleave matching repacked MMA-B uint4 words (lo=t, hi=t+16).
  const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, pk, 4, 32);
  if ((lane & 4) == 0) {
    const uint32_t w =
        ((pk & 0x000Fu)         | ((other & 0x000Fu) << 4u))  |
        (((pk & 0x00F0u) << 4u) | ((other & 0x00F0u) << 8u))  |
        (((pk & 0x0F00u) << 8u) | ((other & 0x0F00u) << 12u)) |
        (((pk & 0xF000u) << 12u) | ((other & 0xF000u) << 16u));
    reinterpret_cast<uint32_t*>(out_q4)[(lane >> 3) * 4 + (lane & 3)] = w;
  }
#else
  *reinterpret_cast<uint16_t*>(out_q4 + static_cast<size_t>(lane) * 2u) =
      static_cast<uint16_t>(pk);
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Shared Wave32 helper: scale normalized row[m, :] by pre_w and emit FWHT-128
// packed activations (s4 when use_iu4 != 0, else q8) + scale + gsum_x.
// Composed by k_muse_centered_rmsnorm_had128 and k_muse_post_res_pre_norm_had128.
__device__ __forceinline__ void muse_norm_emit_had128_wave32(
    const float* __restrict__ src_row,
    const float* __restrict__ pre_w,
    float* __restrict__ out_f32_row,
    uint8_t* __restrict__ out_q_row,
    float* __restrict__ out_d_row,
    float* __restrict__ out_gs_row,
    int32_t D,
    float inv,
    int32_t pre_centered,
    int32_t use_iu4,
    float clip,
    int32_t wave,
    int32_t lane) noexcept {
  const int32_t n_grp = D >> 7;
  for (int32_t g = wave; g < n_grp; g += 8) {
    const int32_t col = (g << 7) + (lane << 2);
    const float4 xv = *reinterpret_cast<const float4*>(src_row + col);
    const float4 wv = *reinterpret_cast<const float4*>(pre_w + col);
    const float b = pre_centered ? 1.0f : 0.0f;
    const float4 y = make_float4(
        xv.x * inv * (b + wv.x),
        xv.y * inv * (b + wv.y),
        xv.z * inv * (b + wv.z),
        xv.w * inv * (b + wv.w));
    if (out_f32_row) {
      *reinterpret_cast<float4*>(out_f32_row + col) = y;
    }
    if (use_iu4) {
      muse_fwht128_pack_s4_gsum_wave32(
          y, lane, clip, out_q_row + static_cast<size_t>(g) * 64u, out_d_row + g, out_gs_row + g);
    } else {
      muse_fwht128_pack_s8_gsum_wave32(
          y, lane, reinterpret_cast<int8_t*>(out_q_row) + static_cast<size_t>(g) * 128u,
          out_d_row + g, out_gs_row + g);
    }
  }
}

// Fused Centered RMSNorm + FWHT-128 + (q8 or s4) + gsum.
// Eliminates global norm_f32 write+read round-trip when out_f32 is null.
// Requires D % 128 == 0 and 16-byte aligned row buffers. Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm_had128(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,   // nullable
    uint8_t* __restrict__ out_q,   // q8 [M, D] or packed s4 [M, D/2]
    float* __restrict__ out_d,     // [M, D/128]
    float* __restrict__ out_gsum,  // [M, D/128]
    int32_t M,
    int32_t D,
    float eps,
    int32_t use_iu4,
    float clip) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_wave[8];
  const float* xm = x + static_cast<size_t>(m) * D;
  const float4* x4 = reinterpret_cast<const float4*>(xm);
  const int32_t d4 = D >> 2;
  float ss = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 v = x4[i];
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];

  const int32_t n_grp = D >> 7;
  const size_t q_stride = use_iu4 ? static_cast<size_t>(D >> 1) : static_cast<size_t>(D);
  muse_norm_emit_had128_wave32(
      xm, w,
      out_f32 ? (out_f32 + static_cast<size_t>(m) * D) : nullptr,
      out_q + static_cast<size_t>(m) * q_stride,
      out_d + static_cast<size_t>(m) * n_grp,
      out_gsum + static_cast<size_t>(m) * n_grp,
      D, inv, /*pre_centered=*/1, use_iu4, clip, wave, lane);
}

// Fused Post-Centered-RMSNorm + Residual Add + Pre-Norm + FWHT-128 + (q8 or s4) + gsum.
// Eliminates global norm_f32 write+read round-trip and separate quant kernel launch.
// Requires D % 128 == 0 and 16-byte aligned row buffers. Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_post_res_pre_norm_had128(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,       // nullable
    float* __restrict__ out_f32,           // nullable
    uint8_t* __restrict__ out_q,           // q8 [M, D] or packed s4 [M, D/2]
    float* __restrict__ out_d,             // [M, D/128]
    float* __restrict__ out_gsum,          // [M, D/128]
    float* __restrict__ tap_dst,           // nullable
    uint16_t* __restrict__ tap_f16_dst,    // nullable
    int32_t tap_stride,
    int32_t M,
    int32_t D,
    float post_eps,
    float pre_eps,
    int32_t pre_centered,
    int32_t use_iu4,
    float clip) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_wave[8];
  float* rm = res + static_cast<size_t>(m) * D;
  const float* dm = delta + static_cast<size_t>(m) * D;
  float4* r4 = reinterpret_cast<float4*>(rm);
  const float4* d4p = reinterpret_cast<const float4*>(dm);
  const float4* pw4 = reinterpret_cast<const float4*>(post_w);
  const int32_t d4 = D >> 2;

  float ss1 = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 d = d4p[i];
    ss1 = fmaf(d.x, d.x, ss1);
    ss1 = fmaf(d.y, d.y, ss1);
    ss1 = fmaf(d.z, d.z, ss1);
    ss1 = fmaf(d.w, d.w, ss1);
  }
  ss1 = muse_wave_sum(ss1);
  if (lane == 0) s_wave[wave] = ss1;
  __syncthreads();
  float t1 = (tid < 8) ? s_wave[tid] : 0.0f;
  t1 = muse_wave_sum(t1);
  if (tid == 0) s_wave[0] = rsqrtf(t1 / static_cast<float>(D) + post_eps);
  __syncthreads();
  const float inv1 = s_wave[0];

  float* tapm = tap_dst ? (tap_dst + static_cast<size_t>(m) * tap_stride) : nullptr;
  uint16_t* tap16m = tap_f16_dst ? (tap_f16_dst + static_cast<size_t>(m) * tap_stride) : nullptr;
  float ss2 = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 r = r4[i];
    const float4 d = d4p[i];
    const float4 pw = pw4[i];
    const float4 h = make_float4(
        fmaf(d.x * inv1, 1.0f + pw.x, r.x),
        fmaf(d.y * inv1, 1.0f + pw.y, r.y),
        fmaf(d.z * inv1, 1.0f + pw.z, r.z),
        fmaf(d.w * inv1, 1.0f + pw.w, r.w));
    r4[i] = h;
    if (tapm) *reinterpret_cast<float4*>(tapm + (i << 2)) = h;
    if (tap16m) {
      const int32_t c = i << 2;
      tap16m[c + 0] = dev_f32_to_f16(h.x);
      tap16m[c + 1] = dev_f32_to_f16(h.y);
      tap16m[c + 2] = dev_f32_to_f16(h.z);
      tap16m[c + 3] = dev_f32_to_f16(h.w);
    }
    ss2 = fmaf(h.x, h.x, ss2);
    ss2 = fmaf(h.y, h.y, ss2);
    ss2 = fmaf(h.z, h.z, ss2);
    ss2 = fmaf(h.w, h.w, ss2);
  }
  if (!pre_w) return;

  ss2 = muse_wave_sum(ss2);
  if (lane == 0) s_wave[wave] = ss2;
  __syncthreads();
  float t2 = (tid < 8) ? s_wave[tid] : 0.0f;
  t2 = muse_wave_sum(t2);
  if (tid == 0) s_wave[0] = rsqrtf(t2 / static_cast<float>(D) + pre_eps);
  __syncthreads();
  const float inv2 = s_wave[0];

  const int32_t n_grp = D >> 7;
  const size_t q_stride = use_iu4 ? static_cast<size_t>(D >> 1) : static_cast<size_t>(D);
  muse_norm_emit_had128_wave32(
      rm, pre_w,
      out_f32 ? (out_f32 + static_cast<size_t>(m) * D) : nullptr,
      out_q + static_cast<size_t>(m) * q_stride,
      out_d + static_cast<size_t>(m) * n_grp,
      out_gsum + static_cast<size_t>(m) * n_grp,
      D, inv2, pre_centered, use_iu4, clip, wave, lane);
}

// ---------------------------------------------------------------------------
// 2. Decode M=1 GEMV & fused MLP gate+up+SwiGLU+FWHT128+Q8+gsum
// ---------------------------------------------------------------------------

// Grid:
//   CUDA: ((N + 7) / 8, 1, 1), Block: 128 (4 warps split K-groups over 1 N8 tile).
//   AMD:  ((N + 7) / 8, 1, 1), Block: 256 (8 rows/WG, 512 B NT bursts, PIPE=8).
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(128) k_muse_had128s4_gemv_m1_q8(
#else
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_gemv_m1_q8(
#endif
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
#if defined(__CUDACC__)
  (void)sc_stride;
  const int32_t n_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t out_n = n_blk * 8;
  if (out_n >= N) return;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t n_grp = K >> 7;
  const uint4* wp = reinterpret_cast<const uint4*>(w_q4) + static_cast<size_t>(n_blk) * n_grp * 32u;
  const uint16_t* sp = w_sc + static_cast<size_t>(n_blk) * n_grp * 8u;
  const uint32_t* xi = reinterpret_cast<const uint32_t*>(x_q8);
  const bool is_grp_lead = (tid4 == 0);
  float acc = 0.0f;
  int32_t g = wave;
#pragma unroll 1
  for (; g + 4 < n_grp; g += 8) {
    const uint4 q0 = muse_ld_cs_v4_u32(&wp[g * 32 + lane]);
    const uint4 q1 = muse_ld_cs_v4_u32(&wp[(g + 4) * 32 + lane]);
    const float hs0 = dev_f16_to_f32(__ldg(&sp[g * 8 + gid])) * __ldg(&x_qd[g]);
    const float hs1 = dev_f16_to_f32(__ldg(&sp[(g + 4) * 8 + gid])) * __ldg(&x_qd[g + 4]);
    const float gs0 = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g])) : 0.0f;
    const float gs1 = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g + 4])) : 0.0f;
    acc = fmaf(hs0, static_cast<float>(muse_dot_inter_u4_q8(q0, xi + g * 32, tid4)) + gs0, acc);
    acc = fmaf(hs1, static_cast<float>(muse_dot_inter_u4_q8(q1, xi + (g + 4) * 32, tid4)) + gs1, acc);
  }
  if (g < n_grp) {
    const uint4 q0 = muse_ld_cs_v4_u32(&wp[g * 32 + lane]);
    const float hs0 = dev_f16_to_f32(__ldg(&sp[g * 8 + gid])) * __ldg(&x_qd[g]);
    const float gs0 = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g])) : 0.0f;
    acc = fmaf(hs0, static_cast<float>(muse_dot_inter_u4_q8(q0, xi + g * 32, tid4)) + gs0, acc);
  }
  acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 32);
  acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 32);
  __shared__ float s_part[4][8];
  if (is_grp_lead) s_part[wave][gid] = acc;
  __syncthreads();
  if (tid < 8 && out_n + tid < N) {
    const float v = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
    y[out_n + tid] = add_res ? (y[out_n + tid] + v) : v;
  }
#else
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (wave_gid >= N) return;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
  const bool is_grp_lead = ((lane & 3) == 0);
  const float acc = muse_dot_row_had128s4_nt_amd<8>(
      w_q4, w_sc, sc_stride, x4, x_qd, x_gsum, wave_gid, K, lane, is_grp_lead);
  if (lane == 0) {
    y[wave_gid] = add_res ? (y[wave_gid] + acc) : acc;
  }
#endif
}

// Fused M=1 MLP [gate, up] -> SiLU(gate)*up -> FWHT-128 -> Q8 + gsum for mlp_down!
// 128 output rows per workgroup (1 full Had128 group).
// Grid: ((H + 127) / 128, 1, 1), Block: 256 (CUDA) / 128 (AMD).
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_mlp_gu_swiglu_m1_q8(
#else
extern "C" __global__ void __launch_bounds__(128) k_muse_had128s4_mlp_gu_swiglu_m1_q8(
#endif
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

  __shared__ float s_v[128];

#if defined(__CUDACC__)
  (void)sc_stride;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t n_grp = K >> 7;
  const int32_t h_blks = H >> 3;
  const uint4* wb = reinterpret_cast<const uint4*>(w_q4);
  const uint32_t* xi = reinterpret_cast<const uint32_t*>(x_q8);
  const bool is_grp_lead = (tid4 == 0);
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t nb = (h_base >> 3) + p * 8 + wave;
    const int32_t local_base = (p * 8 + wave) * 8;
    const int32_t r = nb * 8 + gid;
    if (nb * 8 < H) {
      const uint4* wgp = wb + static_cast<size_t>(nb) * n_grp * 32u;
      const uint4* wup = wb + static_cast<size_t>(nb + h_blks) * n_grp * 32u;
      const uint16_t* sgp = w_sc + static_cast<size_t>(nb) * n_grp * 8u;
      const uint16_t* sup = w_sc + static_cast<size_t>(nb + h_blks) * n_grp * 8u;
      float ag = 0.0f;
      float au = 0.0f;
      auto step_g = [&](int32_t g) __attribute__((always_inline)) {
        const uint4 qg = muse_ld_cs_v4_u32(&wgp[g * 32 + lane]);
        const uint4 qu = muse_ld_cs_v4_u32(&wup[g * 32 + lane]);
        const float xd = __ldg(&x_qd[g]);
        const float gs = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g])) : 0.0f;
        const uint32_t* xb = xi + g * 32;
        ag = fmaf(dev_f16_to_f32(__ldg(&sgp[g * 8 + gid])) * xd,
                  static_cast<float>(muse_dot_inter_u4_q8(qg, xb, tid4)) + gs, ag);
        au = fmaf(dev_f16_to_f32(__ldg(&sup[g * 8 + gid])) * xd,
                  static_cast<float>(muse_dot_inter_u4_q8(qu, xb, tid4)) + gs, au);
      };
      int32_t g = 0;
#pragma unroll 1
      for (; g + 1 < n_grp; g += 2) {
        const uint4 qg0 = muse_ld_cs_v4_u32(&wgp[g * 32 + lane]);
        const uint4 qu0 = muse_ld_cs_v4_u32(&wup[g * 32 + lane]);
        const uint4 qg1 = muse_ld_cs_v4_u32(&wgp[(g + 1) * 32 + lane]);
        const uint4 qu1 = muse_ld_cs_v4_u32(&wup[(g + 1) * 32 + lane]);
        const float xd0 = __ldg(&x_qd[g]);
        const float xd1 = __ldg(&x_qd[g + 1]);
        const float gs0 = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g])) : 0.0f;
        const float gs1 = is_grp_lead ? (-15.0f * __ldg(&x_gsum[g + 1])) : 0.0f;
        const uint32_t* xb0 = xi + g * 32;
        const uint32_t* xb1 = xi + (g + 1) * 32;
        ag = fmaf(dev_f16_to_f32(__ldg(&sgp[g * 8 + gid])) * xd0,
                  static_cast<float>(muse_dot_inter_u4_q8(qg0, xb0, tid4)) + gs0, ag);
        au = fmaf(dev_f16_to_f32(__ldg(&sup[g * 8 + gid])) * xd0,
                  static_cast<float>(muse_dot_inter_u4_q8(qu0, xb0, tid4)) + gs0, au);
        ag = fmaf(dev_f16_to_f32(__ldg(&sgp[(g + 1) * 8 + gid])) * xd1,
                  static_cast<float>(muse_dot_inter_u4_q8(qg1, xb1, tid4)) + gs1, ag);
        au = fmaf(dev_f16_to_f32(__ldg(&sup[(g + 1) * 8 + gid])) * xd1,
                  static_cast<float>(muse_dot_inter_u4_q8(qu1, xb1, tid4)) + gs1, au);
      }
      if (g < n_grp) step_g(g);
      ag += __shfl_down_sync(0xFFFFFFFFu, ag, 2, 32);
      ag += __shfl_down_sync(0xFFFFFFFFu, ag, 1, 32);
      au += __shfl_down_sync(0xFFFFFFFFu, au, 2, 32);
      au += __shfl_down_sync(0xFFFFFFFFu, au, 1, 32);
      if (is_grp_lead) {
        const float val = (r < H) ? (muse_silu(ag) * au) : 0.0f;
        s_v[local_base + gid] = val;
        if (out_f32 && r < H) out_f32[r] = val;
      }
    } else if (is_grp_lead) {
      s_v[local_base + gid] = 0.0f;
    }
  }
#else
  const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
  const bool is_grp_lead = ((lane & 3) == 0);
  // Split gate/up passes across 4 waves (128t): each wave streams 32 contiguous
  // gate rows then 32 contiguous up rows (linear DRAM prefetcher + halved live
  // VGPRs), reusing s_v[128] for gate intermediates with zero extra LDS.
  const int32_t wave_local = wave << 5;
  for (int32_t i = 0; i < 32; ++i) {
    const int32_t local_r = wave_local + i;
    const int32_t r = h_base + local_r;
    if (r < H) {
      const float ag = muse_dot_row_had128s4_nt_amd<8>(
          w_q4, w_sc, sc_stride, x4, x_qd, x_gsum, r, K, lane, is_grp_lead);
      if (lane == 0) s_v[local_r] = ag;
    } else if (lane == 0) {
      s_v[local_r] = 0.0f;
    }
  }
  for (int32_t i = 0; i < 32; ++i) {
    const int32_t local_r = wave_local + i;
    const int32_t r = h_base + local_r;
    if (r < H) {
      const float au = muse_dot_row_had128s4_nt_amd<8>(
          w_q4, w_sc, sc_stride, x4, x_qd, x_gsum, r + H, K, lane, is_grp_lead);
      if (lane == 0) {
        const float val = muse_silu(s_v[local_r]) * au;
        s_v[local_r] = val;
        if (out_f32) out_f32[r] = val;
      }
    }
  }
#endif
  __syncthreads();

  if (wave == 0) {
    const float4 v = *reinterpret_cast<const float4*>(s_v + lane * 4);
    muse_fwht128_pack_s8_gsum_wave32(
        v, lane, out_q8 + h_base, out_d + g_out, out_gsum + g_out);
  }
}

// ---------------------------------------------------------------------------
// 3. Batched INT8 / Bit-Sliced IU4 WMMA GEMMs (M <= 16, M <= 32, 33 <= M <= 127)
//    - CUDA sm_86+/sm_120 (M <= 32): Direct register-B s4 -> s8 unpack into
//      mma.m16n8k32.s8 (zero sB SMEM, zero sB barriers, 6-op half-unpack,
//      cp.async.ca sA pipeline, cached __ldg FP16 scales, 1-warp-per-N8 across
//      all M rows, deterministic 2-stage Split-K via gridDim.y > 1).
//    - AMD gfx1151 (M <= 32): Bit-exact s4 x (16*s4_hi + u4_lo) on native
//      v_wmma_i32_16x16x16_iu4_w32 (N_TILE=64, zero weight unpack, 2x smaller
//      sB LDS, cached uint4 FP16 scales, 12-16 waves/SIMD, 0 scratch).
// ---------------------------------------------------------------------------

#if defined(__CUDACC__)
// Zero-SHFL, zero-PRMT, zero-XOR, zero-sB register-B MMA body for repacked
// Q(k) nibble-interleaved Had128S4H75 (`[N/8][K/128][lane]` uint4, scales `[N/8][K/128][gid]`).
// WAR-safe: issues `cp.async` for the next stage AFTER `__syncthreads()`.
template <int32_t M_TILE, int32_t WARPS, int32_t NPW, int32_t STAGES, int32_t PF_W>
__device__ __forceinline__ void muse_had128s4_regb_mma_body(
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
  static_assert(M_TILE == 16 || M_TILE == 32, "M_TILE must be 16 or 32");
  (void)sc_stride;
  constexpr int32_t N_TILE = WARPS * NPW * 8;
  constexpr int32_t THREADS = WARPS * 32;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * N_TILE;
  if (wg_n >= N || M <= 0) return;
  const int32_t n_grp = K >> 7;
  if (n_grp <= 0) return;

  const bool is_splitk = (gridDim.y > 1u);
  int32_t g_beg = 0;
  int32_t g_end = n_grp;
  float* out_y = y;
  int32_t eff_add_res = add_res;
  if (is_splitk) {
    const int32_t k_splits = static_cast<int32_t>(gridDim.y);
    const int32_t ks = static_cast<int32_t>(blockIdx.y);
    const int32_t chunk = (n_grp + k_splits - 1) / k_splits;
    g_beg = ks * chunk;
    g_end = min(n_grp, g_beg + chunk);
    out_y = y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N);
    eff_add_res = 0;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t out_n0 = wg_n + wave * NPW * 8;
  if (g_beg >= g_end) {
    const float z[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t p = 0; p < NPW; ++p) {
      muse_cuda_store_m16n8(out_y, M, N, 0, out_n0 + p * 8, gid, tid4, z, 0);
      if constexpr (M_TILE == 32) muse_cuda_store_m16n8(out_y, M, N, 16, out_n0 + p * 8, gid, tid4, z, 0);
    }
    return;
  }

  const int32_t n_blk0 = out_n0 >> 3;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);
  const uint4* wp[NPW];
  const uint16_t* sp[NPW];
#pragma unroll
  for (int32_t p = 0; p < NPW; ++p) {
    const bool ok = (out_n0 + p * 8 < N);
    wp[p] = ok ? (w_base + static_cast<size_t>(n_blk0 + p) * n_grp * 32u + lane) : nullptr;
    sp[p] = ok ? (w_sc + static_cast<size_t>(n_blk0 + p) * n_grp * 8u + gid) : nullptr;
  }

  __shared__ uint4 sA[STAGES][M_TILE][8];
  __shared__ float sAd[STAGES][M_TILE];
  __shared__ float sAg[STAGES][M_TILE];

  const int32_t ar_ld = lane & 15;
  const int32_t k_half_a = lane >> 4;
  constexpr int32_t A_VEC_TOTAL = M_TILE * 8;
  constexpr int32_t A_ITERS = (A_VEC_TOTAL + THREADS - 1) / THREADS;

  auto issue_a = [&](int32_t st, int32_t g) __attribute__((always_inline)) {
    const int32_t k0 = g << 7;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
    for (int32_t it = 0; it < A_ITERS; ++it) {
      const int32_t idx = tid + it * THREADS;
      if (idx < A_VEC_TOTAL) {
        const int32_t ar = idx >> 3;
        const int32_t ac = idx & 7;
        const bool ok = (ar < M);
        const void* gptr = ok
            ? static_cast<const void*>(x_q8 + static_cast<size_t>(ar) * K + k0 + (ac << 4))
            : static_cast<const void*>(x_q8);
        muse_cuda_cp_async_ca_16b(&sA[st][ar][ac ^ (ar & 7)], gptr, ok ? 16 : 0);
      }
    }
    muse_cuda_cp_async_commit();
#else
#pragma unroll
    for (int32_t it = 0; it < A_ITERS; ++it) {
      const int32_t idx = tid + it * THREADS;
      if (idx < A_VEC_TOTAL) {
        const int32_t ar = idx >> 3;
        const int32_t ac = idx & 7;
        sA[st][ar][ac ^ (ar & 7)] = (ar < M)
            ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(ar) * K + k0 + (ac << 4))
            : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#endif
    if (tid < M_TILE) {
      sAd[st][tid] = (tid < M) ? x_qd[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
      sAg[st][tid] = (tid < M) ? x_gsum[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
    }
  };

  auto load_w = [&](int32_t g, uint4 (&q)[NPW], float (&dw)[NPW]) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t p = 0; p < NPW; ++p) {
      if (g < g_end && wp[p]) {
        q[p] = muse_ld_cs_v4_u32(wp[p] + static_cast<size_t>(g) * 32u);
        dw[p] = dev_f16_to_f32(__ldg(sp[p] + static_cast<size_t>(g) * 8u));
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        dw[p] = 0.0f;
      }
    }
  };

  uint4 q_cur[NPW];
  float dw_cur[NPW];
  load_w(g_beg, q_cur, dw_cur);
#pragma unroll
  for (int32_t s = 0; s < STAGES - 1; ++s) {
    if (g_beg + s < g_end) issue_a(s, g_beg + s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    else muse_cuda_cp_async_commit();
#endif
  }

  float acc0[NPW][4];
  float acc1[NPW][4];
#pragma unroll
  for (int32_t p = 0; p < NPW; ++p) {
    acc0[p][0] = acc0[p][1] = acc0[p][2] = acc0[p][3] = 0.f;
    acc1[p][0] = acc1[p][1] = acc1[p][2] = acc1[p][3] = 0.f;
  }

  const int32_t n_iters = g_end - g_beg;
  for (int32_t it = 0; it < n_iters; ++it) {
    const int32_t cur = (STAGES == 2) ? (it & 1) : (it % STAGES);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STAGES == 2) muse_cuda_cp_async_wait<0>();
    else muse_cuda_cp_async_wait<STAGES - 2>();
#endif
    __syncthreads();
    const int32_t g_nxt_a = g_beg + it + (STAGES - 1);
    if (g_nxt_a < g_end) {
      issue_a((STAGES == 2) ? (cur ^ 1) : ((it + STAGES - 1) % STAGES), g_nxt_a);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    else {
      muse_cuda_cp_async_commit();
    }
#endif

    uint4 q_nxt[NPW];
    float dw_nxt[NPW];
    if constexpr (PF_W == 1) {
      if (g_beg + it + 1 < g_end) load_w(g_beg + it + 1, q_nxt, dw_nxt);
    }

    int32_t d0[NPW][4];
    int32_t d1[NPW][4];
#pragma unroll
    for (int32_t p = 0; p < NPW; ++p) {
      d0[p][0] = d0[p][1] = d0[p][2] = d0[p][3] = 0;
      d1[p][0] = d1[p][1] = d1[p][2] = d1[p][3] = 0;
    }

#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      uint32_t a0_0, a1_0, a2_0, a3_0;
      uint32_t a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      muse_cuda_ldmatrix_x4_b16(
          a0_0, a1_0, a2_0, a3_0, &sA[cur][ar_ld][(sb * 2 + k_half_a) ^ (ar_ld & 7)]);
      if constexpr (M_TILE == 32) {
        muse_cuda_ldmatrix_x4_b16(
            a0_1, a1_1, a2_1, a3_1, &sA[cur][16 + ar_ld][(sb * 2 + k_half_a) ^ (ar_ld & 7)]);
      }
#else
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      a0_0 = reinterpret_cast<const uint32_t*>(&sA[cur][gid][cb0])[tid4];
      a1_0 = reinterpret_cast<const uint32_t*>(&sA[cur][gid + 8][cb0])[tid4];
      a2_0 = reinterpret_cast<const uint32_t*>(&sA[cur][gid][cb1])[tid4];
      a3_0 = reinterpret_cast<const uint32_t*>(&sA[cur][gid + 8][cb1])[tid4];
      if constexpr (M_TILE == 32) {
        a0_1 = reinterpret_cast<const uint32_t*>(&sA[cur][16 + gid][cb0])[tid4];
        a1_1 = reinterpret_cast<const uint32_t*>(&sA[cur][24 + gid][cb0])[tid4];
        a2_1 = reinterpret_cast<const uint32_t*>(&sA[cur][16 + gid][cb1])[tid4];
        a3_1 = reinterpret_cast<const uint32_t*>(&sA[cur][24 + gid][cb1])[tid4];
      }
#endif
#pragma unroll
      for (int32_t p = 0; p < NPW; ++p) {
        const uint32_t w = (sb == 0) ? q_cur[p].x
                         : (sb == 1) ? q_cur[p].y
                         : (sb == 2) ? q_cur[p].z
                                     : q_cur[p].w;
        const uint32_t b0 = w & 0x0F0F0F0Fu;
        const uint32_t b1 = (w >> 4u) & 0x0F0F0F0Fu;
        muse_cuda_mma_m16n8k32_s32_s8(d0[p], a0_0, a1_0, a2_0, a3_0, b0, b1, d0[p]);
        if constexpr (M_TILE == 32) {
          muse_cuda_mma_m16n8k32_s32_s8(d1[p], a0_1, a1_1, a2_1, a3_1, b0, b1, d1[p]);
        }
      }
    }

    const float xd0 = sAd[cur][gid], xd1 = sAd[cur][gid + 8];
    const float xg0 = -15.0f * sAg[cur][gid], xg1 = -15.0f * sAg[cur][gid + 8];
    float xd2 = 0.f, xd3 = 0.f, xg2 = 0.f, xg3 = 0.f;
    if constexpr (M_TILE == 32) {
      xd2 = sAd[cur][16 + gid]; xd3 = sAd[cur][24 + gid];
      xg2 = -15.0f * sAg[cur][16 + gid]; xg3 = -15.0f * sAg[cur][24 + gid];
    }
#pragma unroll
    for (int32_t p = 0; p < NPW; ++p) {
      const float s0 = __shfl_sync(0xFFFFFFFFu, dw_cur[p], (tid4 * 2 + 0) * 4, 32);
      const float s1 = __shfl_sync(0xFFFFFFFFu, dw_cur[p], (tid4 * 2 + 1) * 4, 32);
      acc0[p][0] = fmaf(s0 * xd0, static_cast<float>(d0[p][0]) + xg0, acc0[p][0]);
      acc0[p][1] = fmaf(s1 * xd0, static_cast<float>(d0[p][1]) + xg0, acc0[p][1]);
      acc0[p][2] = fmaf(s0 * xd1, static_cast<float>(d0[p][2]) + xg1, acc0[p][2]);
      acc0[p][3] = fmaf(s1 * xd1, static_cast<float>(d0[p][3]) + xg1, acc0[p][3]);
      if constexpr (M_TILE == 32) {
        acc1[p][0] = fmaf(s0 * xd2, static_cast<float>(d1[p][0]) + xg2, acc1[p][0]);
        acc1[p][1] = fmaf(s1 * xd2, static_cast<float>(d1[p][1]) + xg2, acc1[p][1]);
        acc1[p][2] = fmaf(s0 * xd3, static_cast<float>(d1[p][2]) + xg3, acc1[p][2]);
        acc1[p][3] = fmaf(s1 * xd3, static_cast<float>(d1[p][3]) + xg3, acc1[p][3]);
      }
      if constexpr (PF_W == 1) {
        q_cur[p] = q_nxt[p];
        dw_cur[p] = dw_nxt[p];
      }
    }
    if constexpr (PF_W == 0) {
      if (g_beg + it + 1 < g_end) load_w(g_beg + it + 1, q_cur, dw_cur);
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_wait<0>();
#endif

#pragma unroll
  for (int32_t p = 0; p < NPW; ++p) {
    muse_cuda_store_m16n8(out_y, M, N, 0, out_n0 + p * 8, gid, tid4, acc0[p], eff_add_res);
    if constexpr (M_TILE == 32) {
      muse_cuda_store_m16n8(out_y, M, N, 16, out_n0 + p * 8, gid, tid4, acc1[p], eff_add_res);
    }
  }
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k32_s32_s8_u8(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, const int32_t c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// Bit-exact nibble unpack for Blackwell (sm_120+/sm_121a), where s4.u4 MMA is
// software-emulated via CALL.REL.NOINC (~38.6 TOPS) while IMMA.16832.S8.U8 runs
// natively in hardware (~250.7 TOPS, 6.5x faster). Even/odd split preserves exact
// matching k-indices across A and B with zero shuffles or cross-byte borrows.
__device__ __forceinline__ uint32_t muse_unpack_u4_even_u8(uint32_t v) noexcept {
  return v & 0x0F0F0F0Fu;
}
__device__ __forceinline__ uint32_t muse_unpack_u4_odd_u8(uint32_t v) noexcept {
  return (v >> 4u) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ uint32_t muse_unpack_s4_even_s8(uint32_t v) noexcept {
  const uint32_t lo = v & 0x0F0F0F0Fu;
  const uint32_t neg = v & 0x08080808u;
  return lo + (neg * 0x1Eu);
}
__device__ __forceinline__ uint32_t muse_unpack_s4_odd_s8(uint32_t v) noexcept {
  const uint32_t hi = (v >> 4u) & 0x0F0F0F0Fu;
  const uint32_t neg = hi & 0x08080808u;
  return hi + (neg * 0x1Eu);
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k64_s32_s4_u4(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, const int32_t c[4]) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  muse_cuda_mma_m16n8k32_s32_s8_u8(
      d, muse_unpack_s4_even_s8(a0), muse_unpack_s4_even_s8(a1),
      muse_unpack_s4_even_s8(a2), muse_unpack_s4_even_s8(a3),
      muse_unpack_u4_even_u8(b0), muse_unpack_u4_even_u8(b1), c);
  muse_cuda_mma_m16n8k32_s32_s8_u8(
      d, muse_unpack_s4_odd_s8(a0), muse_unpack_s4_odd_s8(a1),
      muse_unpack_s4_odd_s8(a2), muse_unpack_s4_odd_s8(a3),
      muse_unpack_u4_odd_u8(b0), muse_unpack_u4_odd_u8(b1), d);
#else
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#endif
}

#else  // AMD HIP / RDNA3.5 (gfx1151)

// Branchless register-only extraction of uint16_t[idx] from cached uint4 (0 scratch).
__device__ __forceinline__ uint16_t muse_extract_u16_from_u4(uint4 v, int32_t idx) noexcept {
  const uint32_t w = (idx & 4) ? ((idx & 2) ? v.w : v.z) : ((idx & 2) ? v.y : v.x);
  return static_cast<uint16_t>((idx & 1) ? (w >> 16u) : (w & 0xFFFFu));
}

__device__ __forceinline__ uint32_t muse_amd_bfi_b32(
    uint32_t mask, uint32_t a, uint32_t b) noexcept {
  uint32_t r;
  asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(r) : "s"(mask), "v"(a), "v"(b));
  return r;
}

// Exact algebraic bit-slice of 16 signed int8 activations into s4_hi + u4_lo
// where q_x == 16 * s4_hi + u4_lo for every q_x in [-128..+127].
// Uses v_bfi_b32 + v_perm_b32 (bytes 1 and 3 are discarded by selector 0x06040200).
__device__ __forceinline__ void muse_split_i8x16_to_hilo_u2(
    uint4 v, uint2& hi, uint2& lo) noexcept {
  constexpr uint32_t kLoNibMask = 0x000F000Fu;
  auto pack2 = [](uint32_t w0, uint32_t w1, uint32_t& ohi, uint32_t& olo)
      __attribute__((always_inline)) {
    const uint32_t s4_0 = w0 >> 4u;
    const uint32_t s4_1 = w1 >> 4u;
    const uint32_t s8_0 = w0 >> 8u;
    const uint32_t s8_1 = w1 >> 8u;
    const uint32_t t0_lo = muse_amd_bfi_b32(kLoNibMask, w0, s4_0);
    const uint32_t t1_lo = muse_amd_bfi_b32(kLoNibMask, w1, s4_1);
    const uint32_t t0_hi = muse_amd_bfi_b32(kLoNibMask, s4_0, s8_0);
    const uint32_t t1_hi = muse_amd_bfi_b32(kLoNibMask, s4_1, s8_1);
    olo = __builtin_amdgcn_perm(t1_lo, t0_lo, 0x06040200u);
    ohi = __builtin_amdgcn_perm(t1_hi, t0_hi, 0x06040200u);
  };
  pack2(v.x, v.y, hi.x, lo.x);
  pack2(v.z, v.w, hi.y, lo.y);
}

template <int32_t M_TILE, int32_t STAGES = 2>
__device__ __forceinline__ void muse_had128s4_amd_iu4_slice_body(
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
  static_assert(M_TILE == 16 || M_TILE == 32, "M_TILE must be 16 or 32");
  static_assert(STAGES == 1 || STAGES == 2, "STAGES must be 1 or 2");
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using kps::keel::gpu_compat::i32_vec8_t;

  constexpr int32_t W_PASSES = (M_TILE == 16) ? 2 : 1;
  constexpr int32_t W_ROWS = (M_TILE == 16) ? 32 : 64;
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  if (n_grp <= 0) return;
  const size_t row_bytes = static_cast<size_t>(K >> 1);
  const bool sc_aligned8 = ((sc_stride & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_sc) & 15u) == 0u);

  // STAGES=2: 15,616 B (M16) / 20,480 B (M32), 1 barrier/group.
  // STAGES=1:  7,808 B (M16) / 10,240 B (M32), 2 barriers/group (higher WGs/CU).
  __shared__ uint2 sA_hi[STAGES][M_TILE][9];
  __shared__ uint2 sA_lo[STAGES][M_TILE][9];
  __shared__ uint4 sB[STAGES][64][5];
  __shared__ float sAd[STAGES][M_TILE];
  __shared__ float sAg[STAGES][M_TILE];
  __shared__ float sBd[STAGES][64];

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[W_PASSES];
  const uint16_t* sp[W_PASSES];
#pragma unroll
  for (int32_t p = 0; p < W_PASSES; ++p) {
    const int32_t gr = wg_n + p * W_ROWS + wr0;
    wp[p] = (gr < N)
        ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(gr) * row_bytes) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  const int32_t ar = tid >> 3;
  const int32_t ac = tid & 7;
  const int32_t m_base = (M_TILE == 16) ? 0 : ((wave >> 2) * 16);
  const int32_t n_base = (M_TILE == 16) ? (wave * 16) : ((wave & 3) * 16);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t g_stagger = ((n_grp & 3) == 0 && n_grp >= 32)
      ? ((static_cast<int32_t>(blockIdx.x) & 7) << 2) % n_grp : 0;

  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 pf_q[W_PASSES];
  uint4 sc_vec[W_PASSES];
  uint16_t pf_s[W_PASSES];
#pragma unroll
  for (int32_t p = 0; p < W_PASSES; ++p) {
    pf_q[p] = make_uint4(0u, 0u, 0u, 0u);
    sc_vec[p] = make_uint4(0u, 0u, 0u, 0u);
    pf_s[p] = 0u;
  }

  auto g_at = [&](int32_t s) __attribute__((always_inline)) -> int32_t {
    int32_t g = s + g_stagger;
    if (g >= n_grp) g -= n_grp;
    return g;
  };
  auto fetch_w = [&](int32_t g) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t p = 0; p < W_PASSES; ++p) {
      if (wp[p]) {
        pf_q[p] = muse_ld_cs_v4_u32(&wp[p][g * 4 + wb]);
        if (wb == 0) {
          if (sc_aligned8) {
            if ((g & 7) == 0 || g == g_stagger) {
              sc_vec[p] = *reinterpret_cast<const uint4*>(&sp[p][g & ~7]);
            }
            pf_s[p] = muse_extract_u16_from_u4(sc_vec[p], g & 7);
          } else {
            pf_s[p] = sp[p][g];
          }
        }
      }
    }
  };
  auto stage_write = [&](int32_t st, int32_t g) __attribute__((always_inline)) {
    const uint4 xv = (ar < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(ar) * K + (g << 7) + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    uint2 xhi, xlo;
    muse_split_i8x16_to_hilo_u2(xv, xhi, xlo);
    sA_hi[st][ar][ac] = xhi;
    sA_lo[st][ar][ac] = xlo;
#pragma unroll
    for (int32_t p = 0; p < W_PASSES; ++p) sB[st][p * W_ROWS + wr0][wb] = pf_q[p];
    if (tid < M_TILE) {
      sAd[st][tid] = (tid < M) ? x_qd[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
      sAg[st][tid] = (tid < M) ? x_gsum[static_cast<size_t>(tid) * n_grp + g] : 0.0f;
    }
    if (wb == 0) {
#pragma unroll
      for (int32_t p = 0; p < W_PASSES; ++p) {
        sBd[st][p * W_ROWS + wr0] = dev_f16_to_f32(pf_s[p]);
      }
    }
  };

  fetch_w(g_at(0));
  if constexpr (STAGES == 2) {
    stage_write(0, g_at(0));
    __syncthreads();
    if (n_grp > 1) fetch_w(g_at(1));
  }
#pragma unroll 1
  for (int32_t gs = 0; gs < n_grp; ++gs) {
    const int32_t cur = (STAGES == 2) ? (gs & 1) : 0;
    const int32_t nxt = (STAGES == 2) ? (cur ^ 1) : 0;
    if constexpr (STAGES == 1) {
      stage_write(0, g_at(gs));
      __syncthreads();
      if (gs + 1 < n_grp) fetch_w(g_at(gs + 1));
    } else if (gs + 1 < n_grp) {
      stage_write(nxt, g_at(gs + 1));
      if (gs + 2 < n_grp) fetch_w(g_at(gs + 2));
    }

    const float hs0 = sBd[cur][n_base + l16];
    i32_vec8_t zhi = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int32_t u = 0; u < 4; ++u) {
      const uint4 ub = sB[cur][n_base + l16][u];
      const uint2 ah0 = sA_hi[cur][m_base + l16][u * 2 + 0];
      const uint2 ah1 = sA_hi[cur][m_base + l16][u * 2 + 1];
      zhi = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
          i32_vec2_t{static_cast<int32_t>(ah0.x), static_cast<int32_t>(ah0.y)},
          i32_vec2_t{static_cast<int32_t>(ub.x), static_cast<int32_t>(ub.y)}, zhi);
      zhi = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
          i32_vec2_t{static_cast<int32_t>(ah1.x), static_cast<int32_t>(ah1.y)},
          i32_vec2_t{static_cast<int32_t>(ub.z), static_cast<int32_t>(ub.w)}, zhi);
    }
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t mr = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      acc0[k] = fmaf(hs0 * sAd[cur][mr], static_cast<float>(zhi[k] << 4) + sAg[cur][mr], acc0[k]);
    }
    i32_vec8_t zlo = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int32_t u = 0; u < 4; ++u) {
      const uint4 ub = sB[cur][n_base + l16][u];
      const uint2 al0 = sA_lo[cur][m_base + l16][u * 2 + 0];
      const uint2 al1 = sA_lo[cur][m_base + l16][u * 2 + 1];
      zlo = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
          i32_vec2_t{static_cast<int32_t>(al0.x), static_cast<int32_t>(al0.y)},
          i32_vec2_t{static_cast<int32_t>(ub.x), static_cast<int32_t>(ub.y)}, zlo);
      zlo = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
          i32_vec2_t{static_cast<int32_t>(al1.x), static_cast<int32_t>(al1.y)},
          i32_vec2_t{static_cast<int32_t>(ub.z), static_cast<int32_t>(ub.w)}, zlo);
    }
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t mr = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      acc0[k] = fmaf(hs0 * sAd[cur][mr], static_cast<float>(zlo[k]), acc0[k]);
    }
    if (gs + 1 < n_grp) __syncthreads();
  }

  const int32_t out_n0 = wg_n + n_base + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
}

#endif

// Deterministic Split-K partial-sum reduction (zero atomics, graph-exact).
// Grid: (((M * N + 3) / 4 + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_splitk_reduce(
    const float* __restrict__ partial,
    float* __restrict__ y,
    int32_t total,
    int32_t k_splits) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t i4 = tid * 4;
  if (i4 >= total) return;
  if ((total & 3) == 0 && i4 + 3 < total) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int32_t s = 0; s < k_splits; ++s) {
      const float4 v = *reinterpret_cast<const float4*>(
          partial + static_cast<size_t>(s) * static_cast<size_t>(total) + i4);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    *reinterpret_cast<float4*>(y + i4) = acc;
  } else {
    for (int32_t i = i4; i < total && i < i4 + 4; ++i) {
      float acc = 0.f;
      for (int32_t s = 0; s < k_splits; ++s) {
        acc += partial[static_cast<size_t>(s) * static_cast<size_t>(total) + i];
      }
      y[i] = acc;
    }
  }
}

// Grid:
//   CUDA: ((N + 63) / 64, k_splits, 1), Block: 256.
//   AMD:  ((N + 63) / 64, 1, 1),        Block: 128.
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 4) k_muse_had128s4_wmma16_int8(
#else
extern "C" __global__ void __launch_bounds__(128) k_muse_had128s4_wmma16_int8(
#endif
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
#if defined(__CUDACC__)
  muse_had128s4_regb_mma_body<16, 8, 1, 2, 1>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
#else
  muse_had128s4_amd_iu4_slice_body<16>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
#endif
}

// Grid:
//   CUDA: ((N + 63) / 64, k_splits, 1), Block: 128 (4 warps x N16, sA reuse).
//   AMD:  ((N + 63) / 64, 1, 1),        Block: 256.
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_had128s4_wmma32_int8(
#else
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_wmma32_int8(
#endif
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
#if defined(__CUDACC__)
  muse_had128s4_regb_mma_body<32, 4, 2, 2, 1>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
#else
  muse_had128s4_amd_iu4_slice_body<32, 1>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
#endif
}

#if defined(__CUDACC__)
// Wide M<=32 GEMM for large N (e.g. mlp_gu N=39936): N_TILE=128, 4 warps x N32.
// Grid: ((N + 127) / 128, k_splits, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_had128s4_wmma32_wide(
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
  muse_had128s4_regb_mma_body<32, 4, 4, 2, 0>(
      w_q4, w_sc, sc_stride, x_q8, x_qd, x_gsum, y, M, N, K, add_res);
}
#endif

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
#if defined(__CUDACC__)
  (void)sc_stride;
  const int32_t nb_tile = wg_n >> 3;
  const int32_t nb_ld = tid >> 5;   // 0..7 -> 8 n_blks per pass x 2 passes = 16 n_blks
  const int32_t ln_ld = tid & 31;
  const int32_t gid_ld = ln_ld >> 2;
  const int32_t tid4_ld = ln_ld & 3;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);
  const uint4* wp0 = (wg_n + nb_ld * 8 < N)
      ? (w_base + static_cast<size_t>(nb_tile + nb_ld) * n_grp * 32u + ln_ld) : nullptr;
  const uint4* wp1 = (wg_n + (8 + nb_ld) * 8 < N)
      ? (w_base + static_cast<size_t>(nb_tile + 8 + nb_ld) * n_grp * 32u + ln_ld) : nullptr;
  const uint16_t* sp0 = (wg_n + nb_ld * 8 < N)
      ? (w_sc + static_cast<size_t>(nb_tile + nb_ld) * n_grp * 8u + gid_ld) : nullptr;
  const uint16_t* sp1 = (wg_n + (8 + nb_ld) * 8 < N)
      ? (w_sc + static_cast<size_t>(nb_tile + 8 + nb_ld) * n_grp * 8u + gid_ld) : nullptr;
#else
  const int32_t wr0 = tid >> 2;  // 0..63
  const int32_t wb = tid & 3;    // 0..3

  const uint4* wp0 = (wg_n + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(wg_n + wr0) * row_bytes) : nullptr;
  const uint4* wp1 = (wg_n + 64 + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(wg_n + 64 + wr0) * row_bytes) : nullptr;
  const uint16_t* sp0 = (wg_n + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + wr0) * sc_stride) : nullptr;
  const uint16_t* sp1 = (wg_n + 64 + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + 64 + wr0) * sc_stride) : nullptr;
#endif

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

#if defined(__CUDACC__)
  auto scatter_inter_u4 = [&](int32_t row_idx, uint4 q) __attribute__((always_inline)) {
    const int32_t sw = row_idx & 7;
    reinterpret_cast<uint32_t*>(&sB[row_idx][0 ^ sw])[tid4_ld] = q.x & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][1 ^ sw])[tid4_ld] = (q.x >> 4u) & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][2 ^ sw])[tid4_ld] = q.y & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][3 ^ sw])[tid4_ld] = (q.y >> 4u) & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][4 ^ sw])[tid4_ld] = q.z & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][5 ^ sw])[tid4_ld] = (q.z >> 4u) & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][6 ^ sw])[tid4_ld] = q.w & 0x0F0F0F0Fu;
    reinterpret_cast<uint32_t*>(&sB[row_idx][7 ^ sw])[tid4_ld] = (q.w >> 4u) & 0x0F0F0F0Fu;
  };
#else
  auto unpack_u4_row = [&](int32_t row_idx, uint4 q) __attribute__((always_inline)) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_u4x8_i8x2(q.x, u0, u1);
    muse_unpack_u4x8_i8x2(q.y, u2, u3);
    muse_unpack_u4x8_i8x2(q.z, u4, u5);
    muse_unpack_u4x8_i8x2(q.w, u6, u7);
    sB[row_idx][(wb * 2 + 0) ^ (row_idx & 7)] = make_uint4(u0, u1, u2, u3);
    sB[row_idx][(wb * 2 + 1) ^ (row_idx & 7)] = make_uint4(u4, u5, u6, u7);
  };
#endif

  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t k0 = g << 7;
    sA[ar0][a_sw0] = (wg_m + ar0 < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(wg_m + ar0) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    sA[32 + ar0][a_sw0] = (wg_m + 32 + ar0 < M)
        ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(wg_m + 32 + ar0) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDACC__)
    const uint4 q0 = wp0 ? muse_ld_cs_v4_u32(wp0 + static_cast<size_t>(g) * 32u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1 = wp1 ? muse_ld_cs_v4_u32(wp1 + static_cast<size_t>(g) * 32u) : make_uint4(0u, 0u, 0u, 0u);
    scatter_inter_u4(nb_ld * 8 + gid_ld, q0);
    scatter_inter_u4(64 + nb_ld * 8 + gid_ld, q1);
    if (tid4_ld == 0) {
      sBd[nb_ld * 8 + gid_ld] = sp0 ? dev_f16_to_f32(__ldg(sp0 + static_cast<size_t>(g) * 8u)) : 0.0f;
      sBd[64 + nb_ld * 8 + gid_ld] = sp1 ? dev_f16_to_f32(__ldg(sp1 + static_cast<size_t>(g) * 8u)) : 0.0f;
    }
#else
    const uint4 q0 = wp0 ? muse_ld_cs_v4_u32(&wp0[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1 = wp1 ? muse_ld_cs_v4_u32(&wp1[g * 4 + wb]) : make_uint4(0u, 0u, 0u, 0u);
    unpack_u4_row(wr0, q0);
    unpack_u4_row(64 + wr0, q1);
    if (wb == 0) {
      sBd[wr0] = sp0 ? dev_f16_to_f32(muse_ld_cached_u16(&sp0[g])) : 0.0f;
      sBd[64 + wr0] = sp1 ? dev_f16_to_f32(muse_ld_cached_u16(&sp1[g])) : 0.0f;
    }
#endif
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
      const float xg0 = -15.0f * sAg[mr + gid], xg1 = -15.0f * sAg[mr + gid + 8];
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
        z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b00, z0);
        z1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b01, z1);
        const i32_vec4_t a1 = to_i32x4(sA[wm + i * 16 + l16][c_hi]);
        const i32_vec4_t b10 = to_i32x4(sB[wn + l16][c_hi]);
        const i32_vec4_t b11 = to_i32x4(sB[wn + 16 + l16][c_hi]);
        z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b10, z0);
        z1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b11, z1);
      }
      const float bd0 = sBd[wn + l16];
      const float bd1 = sBd[wn + 16 + l16];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t mr = wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float ad = sAd[mr];
        const float ag = -15.0f * sAg[mr];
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
      const int32_t out_m0 = wg_m + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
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
//    - CUDA: mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 + cp.async pipeline (64x128, Block: 256)
//    - AMD:  v_wmma_i32_16x16x16_iu4_w32, 128x128, Block: 512 (16 waves),
//            register-batched 4-group scales (float4 xd/xg, uint2 wd) -> 0 spills!
// Grid:
//   CUDA: ((N + 127) / 128, (M + 63) / 64, 1), Block: 256.
//   AMD:  ((N + 127) / 128, (M + 127) / 128, 1), Block: 512.
// ---------------------------------------------------------------------------

#if defined(__CUDACC__)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void muse_cuda_cp_async_ca_8b(
    void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) noexcept {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
#endif
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_had128s4_wmma128x128_iu4(
#else
using muse_i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));

// Shared AMD (kTileM in {64, 128}) x 128 Had128S4H75 WMMA accumulation helper
// (STAGES=2, Block=kTileM*4, padded LDS, register-batched 4-group scales).
// Composed by k_muse_had128s4_wmma128x128_iu4 and k_muse_had128s4_wmma64x128_iu4.
template <int32_t kTileM = 128>
__device__ __forceinline__ void muse_had128s4_wmma128x128_acc_amd(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tile_m,
    int32_t tile_n,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t l16,
    int32_t lhi,
    uint4 (&sA)[2][kTileM][5],
    uint4 (&sB)[2][128][5],
    float (&sAd)[2][kTileM],
    float (&sAg)[2][kTileM],
    float (&sBd)[2][128],
    f32_vec8_t (&acc)[2][2]) noexcept {
  static_assert(kTileM == 64 || kTileM == 128, "kTileM must be 64 or 128");
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);
  const int32_t ar = tid >> 2;  // 0..kTileM-1
  const int32_t ac = tid & 3;   // 0..3
  const int32_t ra0 = wm + l16;
  const int32_t ra1 = wm + 16 + l16;
  const int32_t rb0 = wn + l16;
  const int32_t rb1 = wn + 16 + l16;
  const bool full_fast = (tile_m + kTileM <= M) && (tile_n + 128 <= N) &&
                         ((n_grp & 3) == 0) && ((sc_stride & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x_q4d) | reinterpret_cast<uintptr_t>(x_gsum)) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_sc) & 7u) == 0u);

  auto run_k_loop = [&](auto full_fast_tag) __attribute__((always_inline)) {
    constexpr bool kFast = (sizeof(full_fast_tag) == 1);
    const uint8_t* x_ptr = (kFast || tile_m + ar < M)
        ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : nullptr;
    const uint8_t* w_ptr0 = (kFast || tile_n + ar < N)
        ? (w_q4 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : nullptr;
    const uint8_t* w_ptr1 = (kTileM == 64 && (kFast || tile_n + 64 + ar < N))
        ? (w_q4 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : nullptr;
    const float* xd_ptr = (tid < kTileM && (kFast || tile_m + tid < M))
        ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
    const float* xg_ptr = (tid < kTileM && (kFast || tile_m + tid < M))
        ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
    const uint16_t* wd_ptr = (tid >= 128 && tid < 256 && (kFast || tile_n + (tid - 128) < N))
        ? (w_sc + static_cast<size_t>(tile_n + (tid - 128)) * sc_stride) : nullptr;

    uint4 va0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 vb0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 vb1 = make_uint4(0u, 0u, 0u, 0u);
    float rxd[4] = {0.f, 0.f, 0.f, 0.f};
    float rxg[4] = {0.f, 0.f, 0.f, 0.f};
    uint16_t rwd[4] = {0u, 0u, 0u, 0u};

    auto fetch_ab = [&](int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
      if constexpr (kFast) {
        va0 = *reinterpret_cast<const uint4*>(x_ptr + g_off);
        vb0 = muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr0 + g_off));
        if constexpr (kTileM == 64) {
          vb1 = muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr1 + g_off));
        }
      } else {
        va0 = x_ptr ? *reinterpret_cast<const uint4*>(x_ptr + g_off) : make_uint4(0u, 0u, 0u, 0u);
        vb0 = w_ptr0 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr0 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kTileM == 64) {
          vb1 = w_ptr1 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr1 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    auto fetch_sc4 = [&](int32_t g0) __attribute__((always_inline)) {
      if (tid < kTileM) {
        if constexpr (kFast) {
          const float4 d4 = *reinterpret_cast<const float4*>(xd_ptr + g0);
          const float4 g4 = *reinterpret_cast<const float4*>(xg_ptr + g0);
          rxd[0] = d4.x; rxd[1] = d4.y; rxd[2] = d4.z; rxd[3] = d4.w;
          rxg[0] = g4.x; rxg[1] = g4.y; rxg[2] = g4.z; rxg[3] = g4.w;
        } else {
#pragma unroll
          for (int32_t s = 0; s < 4; ++s) {
            const int32_t gs = g0 + s;
            const bool ok = (xd_ptr != nullptr && gs < n_grp);
            rxd[s] = ok ? xd_ptr[gs] : 0.f;
            rxg[s] = ok ? xg_ptr[gs] : 0.f;
          }
        }
      } else if (tid >= 128 && tid < 256) {
        if constexpr (kFast) {
          const uint2 w2 = *reinterpret_cast<const uint2*>(wd_ptr + g0);
          const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w2);
          rwd[0] = wp[0]; rwd[1] = wp[1]; rwd[2] = wp[2]; rwd[3] = wp[3];
        } else {
#pragma unroll
          for (int32_t s = 0; s < 4; ++s) {
            const int32_t gs = g0 + s;
            rwd[s] = (wd_ptr != nullptr && gs < n_grp) ? wd_ptr[gs] : 0u;
          }
        }
      }
    };
    auto store_all = [&](int32_t st, int32_t g_s) __attribute__((always_inline)) {
      sA[st][ar][ac] = va0;
      sB[st][ar][ac] = vb0;
      if constexpr (kTileM == 64) {
        sB[st][64 + ar][ac] = vb1;
      }
      const int32_t sp = g_s & 3;
      if (tid < kTileM) {
        sAd[st][tid] = rxd[sp];
        sAg[st][tid] = rxg[sp];
      } else if (tid >= 128 && tid < 256) {
        sBd[st][tid - 128] = dev_f16_to_f32(rwd[sp]);
      }
    };

    if (n_grp > 0) {
      fetch_ab(0);
      fetch_sc4(0);
      store_all(0, 0);
    }
    __syncthreads();

#pragma unroll 1
    for (int32_t g = 0; g < n_grp; ++g) {
      const int32_t cur = g & 1;
      const int32_t nxt = cur ^ 1;
      if (g + 1 < n_grp) {
        fetch_ab(g + 1);
        if (((g + 1) & 3) == 0) fetch_sc4(g + 1);
      }

      i32_vec8_t ia00 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia01 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia10 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int32_t u = 0; u < 4; ++u) {
        const uint4 ua0 = sA[cur][ra0][u];
        const uint4 ua1 = sA[cur][ra1][u];
        const uint4 ub0 = sB[cur][rb0][u];
        const uint4 ub1 = sB[cur][rb1][u];
        const muse_i32_vec2_t a0_lo = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y)};
        const muse_i32_vec2_t a1_lo = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y)};
        const muse_i32_vec2_t b0_lo = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
        const muse_i32_vec2_t b1_lo = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
        ia00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_lo, b0_lo, ia00);
        ia01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_lo, b1_lo, ia01);
        ia10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_lo, b0_lo, ia10);
        ia11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_lo, b1_lo, ia11);
        const muse_i32_vec2_t a0_hi = {static_cast<int32_t>(ua0.z), static_cast<int32_t>(ua0.w)};
        const muse_i32_vec2_t a1_hi = {static_cast<int32_t>(ua1.z), static_cast<int32_t>(ua1.w)};
        const muse_i32_vec2_t b0_hi = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
        const muse_i32_vec2_t b1_hi = {static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
        ia00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_hi, b0_hi, ia00);
        ia01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_hi, b1_hi, ia01);
        ia10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_hi, b0_hi, ia10);
        ia11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_hi, b1_hi, ia11);
      }

      const float bd0 = sBd[cur][wn + l16];
      const float bd1 = sBd[cur][wn + 16 + l16];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t mr0 = wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const int32_t mr1 = mr0 + 16;
        const float ad0 = sAd[cur][mr0], ag0 = sAg[cur][mr0];
        const float ad1 = sAd[cur][mr1], ag1 = sAg[cur][mr1];
        acc[0][0][k] = fmaf(ad0 * bd0, static_cast<float>(ia00[k]) + ag0, acc[0][0][k]);
        acc[0][1][k] = fmaf(ad0 * bd1, static_cast<float>(ia01[k]) + ag0, acc[0][1][k]);
        acc[1][0][k] = fmaf(ad1 * bd0, static_cast<float>(ia10[k]) + ag1, acc[1][0][k]);
        acc[1][1][k] = fmaf(ad1 * bd1, static_cast<float>(ia11[k]) + ag1, acc[1][1][k]);
      }
      if (g + 1 < n_grp) {
        store_all(nxt, g + 1);
        __syncthreads();
      }
    }
  };
  struct BoolTrue { char _[1]; };
  struct BoolFalse { char _[2]; };
  if (full_fast) run_k_loop(BoolTrue{});
  else run_k_loop(BoolFalse{});
}

extern "C" __global__ void __launch_bounds__(512) k_muse_had128s4_wmma128x128_iu4(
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

#if defined(__CUDACC__)
  const int32_t tile_m = m_tile * 64;
#else
  const int32_t tile_m = m_tile * 128;
#endif
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= N) return;

  const int32_t n_grp_tot = K >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t g_chunk = (k_splits > 1) ? ((((n_grp_tot + k_splits - 1) / k_splits) + 3) & ~3) : n_grp_tot;
  const int32_t g_start = (k_splits > 1) ? min(n_grp_tot, split_id * g_chunk) : 0;
  const int32_t g_end = (k_splits > 1) ? min(n_grp_tot, g_start + g_chunk) : n_grp_tot;
  const int32_t g_cnt = g_end - g_start;

#if defined(__CUDACC__)
  (void)sc_stride;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  // 2x4 warps -> 32x32 output per warp (2x2 tiles -> 32 acc + 16 iacc regs!).
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nb_tile = tile_n >> 3;
  const int32_t nb_wave = wn >> 3;
  const int32_t n_grp = n_grp_tot;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  constexpr int32_t kStages = 3;
  // 36 KiB raw buffer shared cleanly by STAGES=3 sA/sB and coalesced float4 sY epilogue (32 KiB).
  // sB is repacked [kStages][16 n_blk][32 lanes] uint4; sBd_h is 768 B -> 40.75 KiB total SMEM.
  __shared__ alignas(16) uint8_t smem_ab[kStages * (64 + 128) * 4 * sizeof(uint4)];
  __shared__ alignas(16) float sAd4[2][64][4];
  __shared__ alignas(16) float sAg4[2][64][4];
  __shared__ alignas(16) uint16_t sBd_h[kStages][128];
  uint4 (*const sA)[64][4] = reinterpret_cast<uint4(*)[64][4]>(smem_ab);
  uint4 (*const sB)[16][32] = reinterpret_cast<uint4(*)[16][32]>(smem_ab + kStages * 64 * 4 * sizeof(uint4));

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t nb_ld = tid >> 5;
  const int32_t ln_ld = tid & 31;
  const int32_t sc_nb = tid - 128;
  const bool full_fast = (tile_m + 64 <= M) && (tile_n + 128 <= N) &&
                         ((g_start & 3) == 0) && ((g_cnt & 3) == 0) && ((n_grp & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x_q4d) | reinterpret_cast<uintptr_t>(x_gsum)) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_sc) & 15u) == 0u);

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }

  auto run_k_loop = [&](auto full_fast_tag) __attribute__((always_inline)) {
    constexpr bool kFullFast = (sizeof(full_fast_tag) == 1);
    const bool valid_x0 = kFullFast ? true : (tile_m + ar < M);
    const bool valid_nb0 = kFullFast ? true : ((nb_tile + nb_ld) * 8 < N);
    const bool valid_nb1 = kFullFast ? true : ((nb_tile + 8 + nb_ld) * 8 < N);
    const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
    const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);
    const uint4* wp0 = valid_nb0 ? (w_base + static_cast<size_t>(nb_tile + nb_ld) * n_grp * 32u + ln_ld) : w_base;
    const uint4* wp1 = valid_nb1 ? (w_base + static_cast<size_t>(nb_tile + 8 + nb_ld) * n_grp * 32u + ln_ld) : w_base;
    const bool valid_xd = (tid < 64) && (kFullFast || (tile_m + tid < M));
    const bool valid_wd = (tid >= 128 && tid < 144) && (kFullFast || ((nb_tile + sc_nb) * 8 < N));
    const float* xd_ptr = valid_xd ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q4d;
    const float* xg_ptr = valid_xd ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : x_gsum;
    const uint16_t* wd_ptr = valid_wd ? (w_sc + static_cast<size_t>(nb_tile + sc_nb) * n_grp * 8u) : w_sc;

    auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + g_off, kFullFast ? 16 : (valid_x0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][nb_ld][ln_ld], wp0 + static_cast<size_t>(g) * 32u, kFullFast ? 16 : (valid_nb0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][8 + nb_ld][ln_ld], wp1 + static_cast<size_t>(g) * 32u, kFullFast ? 16 : (valid_nb1 ? 16 : 0));
      const int32_t sb = (g >> 2) & 1;
      if constexpr (kFullFast) {
        if ((g & 3) == 0 && tid < 64) {
          muse_cuda_cp_async_ca_16b(&sAd4[sb][tid][0], xd_ptr + g, 16);
          muse_cuda_cp_async_ca_16b(&sAg4[sb][tid][0], xg_ptr + g, 16);
        }
        if (tid >= 128 && tid < 144) {
          muse_cuda_cp_async_ca_16b(&sBd_h[buf][sc_nb * 8], wd_ptr + static_cast<size_t>(g) * 8u, 16);
        }
      } else {
        const int32_t sg = g & 3;
        if (tid < 64) {
          muse_cuda_cp_async_ca_4b(&sAd4[sb][tid][sg], xd_ptr + g, valid_xd ? 4 : 0);
          muse_cuda_cp_async_ca_4b(&sAg4[sb][tid][sg], xg_ptr + g, valid_xd ? 4 : 0);
        } else if (tid >= 128 && tid < 144) {
          muse_cuda_cp_async_ca_16b(&sBd_h[buf][sc_nb * 8], wd_ptr + static_cast<size_t>(g) * 8u, valid_wd ? 16 : 0);
        }
      }
      muse_cuda_cp_async_commit();
#else
      sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][nb_ld][ln_ld] = valid_nb0 ? wp0[static_cast<size_t>(g) * 32u] : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][8 + nb_ld][ln_ld] = valid_nb1 ? wp1[static_cast<size_t>(g) * 32u] : make_uint4(0u, 0u, 0u, 0u);
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
      if (tid < 64) {
        sAd4[sb][tid][sg] = valid_xd ? xd_ptr[g] : 0.f;
        sAg4[sb][tid][sg] = valid_xd ? xg_ptr[g] : 0.f;
      } else if (tid >= 128 && tid < 144) {
        *reinterpret_cast<uint4*>(&sBd_h[buf][sc_nb * 8]) =
            valid_wd ? *reinterpret_cast<const uint4*>(wd_ptr + static_cast<size_t>(g) * 8u) : make_uint4(0u, 0u, 0u, 0u);
      }
#endif
    };

    muse_cuda_pdl_wait();
    if (g_cnt > 0) issue_grp(0, g_start);
    if (g_cnt > 1) issue_grp(1, g_start + 1);

#pragma unroll 1
    for (int32_t gi = 0; gi < g_cnt; ++gi) {
      const int32_t g = g_start + gi;
      const int32_t cur = gi % kStages;
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (gi + 1 < g_cnt) muse_cuda_cp_async_wait<1>();
      else muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
      if (gi + 2 < g_cnt) issue_grp((gi + 2) % kStages, g + 2);

      int32_t iacc[2][4][4];
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          iacc[m][t][0] = 0; iacc[m][t][1] = 0; iacc[m][t][2] = 0; iacc[m][t][3] = 0;
        }
      }

#pragma unroll
      for (int32_t u = 0; u < 2; ++u) {
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int32_t row_a0 = wm + (lane & 15);
        const int32_t row_a1 = wm + 16 + (lane & 15);
        const int32_t col_a0 = (u * 2 + (lane >> 4)) ^ (row_a0 & 3);
        const int32_t col_a1 = (u * 2 + (lane >> 4)) ^ (row_a1 & 3);
        muse_cuda_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sA[cur][row_a0][col_a0]);
        muse_cuda_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sA[cur][row_a1][col_a1]);
#else
        const int32_t sw_g = gid & 3;
        const int32_t cb0 = (u * 2 + 0) ^ sw_g;
        const int32_t cb1 = (u * 2 + 1) ^ sw_g;
        a0_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb0])[tid4];
        a1_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb0])[tid4];
        a2_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb1])[tid4];
        a3_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb1])[tid4];
        a0_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb0])[tid4];
        a1_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb0])[tid4];
        a2_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb1])[tid4];
        a3_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb1])[tid4];
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        // Blackwell sm_120+/sm_121a: unpack A once per M-tile and B once per N-tile
        // into native hardware IMMA.16832.S8.U8 (250.7 TOPS vs 38.6 TOPS emulated s4.u4).
        uint2 b_raw[4];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          b_raw[t] = reinterpret_cast<const uint2*>(&sB[cur][nb_wave + t][lane])[u];
        }
        {
          const uint32_t ae0_0 = muse_unpack_s4_even_s8(a0_0), ae1_0 = muse_unpack_s4_even_s8(a1_0);
          const uint32_t ae2_0 = muse_unpack_s4_even_s8(a2_0), ae3_0 = muse_unpack_s4_even_s8(a3_0);
          const uint32_t ae0_1 = muse_unpack_s4_even_s8(a0_1), ae1_1 = muse_unpack_s4_even_s8(a1_1);
          const uint32_t ae2_1 = muse_unpack_s4_even_s8(a2_1), ae3_1 = muse_unpack_s4_even_s8(a3_1);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            const uint32_t be0 = muse_unpack_u4_even_u8(b_raw[t].x);
            const uint32_t be1 = muse_unpack_u4_even_u8(b_raw[t].y);
            muse_cuda_mma_m16n8k32_s32_s8_u8(iacc[0][t], ae0_0, ae1_0, ae2_0, ae3_0, be0, be1, iacc[0][t]);
            muse_cuda_mma_m16n8k32_s32_s8_u8(iacc[1][t], ae0_1, ae1_1, ae2_1, ae3_1, be0, be1, iacc[1][t]);
          }
        }
        {
          const uint32_t ao0_0 = muse_unpack_s4_odd_s8(a0_0), ao1_0 = muse_unpack_s4_odd_s8(a1_0);
          const uint32_t ao2_0 = muse_unpack_s4_odd_s8(a2_0), ao3_0 = muse_unpack_s4_odd_s8(a3_0);
          const uint32_t ao0_1 = muse_unpack_s4_odd_s8(a0_1), ao1_1 = muse_unpack_s4_odd_s8(a1_1);
          const uint32_t ao2_1 = muse_unpack_s4_odd_s8(a2_1), ao3_1 = muse_unpack_s4_odd_s8(a3_1);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            const uint32_t bo0 = muse_unpack_u4_odd_u8(b_raw[t].x);
            const uint32_t bo1 = muse_unpack_u4_odd_u8(b_raw[t].y);
            muse_cuda_mma_m16n8k32_s32_s8_u8(iacc[0][t], ao0_0, ao1_0, ao2_0, ao3_0, bo0, bo1, iacc[0][t]);
            muse_cuda_mma_m16n8k32_s32_s8_u8(iacc[1][t], ao0_1, ao1_1, ao2_1, ao3_1, bo0, bo1, iacc[1][t]);
          }
        }
#else
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint2 b01 = reinterpret_cast<const uint2*>(&sB[cur][nb_wave + t][lane])[u];
          muse_cuda_mma_m16n8k64_s32_s4_u4(iacc[0][t], a0_0, a1_0, a2_0, a3_0, b01.x, b01.y, iacc[0][t]);
          muse_cuda_mma_m16n8k64_s32_s4_u4(iacc[1][t], a0_1, a1_1, a2_1, a3_1, b01.x, b01.y, iacc[1][t]);
        }
#endif
      }

      float bd0_a[4], bd1_a[4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        bd0_a[t] = dev_f16_to_f32(sBd_h[cur][wn + t * 8 + tid4 * 2 + 0]);
        bd1_a[t] = dev_f16_to_f32(sBd_h[cur][wn + t * 8 + tid4 * 2 + 1]);
      }
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const float ad0 = sAd4[sb][wm + m * 16 + gid][sg];
        const float ad1 = sAd4[sb][wm + m * 16 + gid + 8][sg];
        const float ag0 = -15.0f * sAg4[sb][wm + m * 16 + gid][sg];
        const float ag1 = -15.0f * sAg4[sb][wm + m * 16 + gid + 8][sg];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          acc[m][t][0] = fmaf(ad0 * bd0_a[t], static_cast<float>(iacc[m][t][0]) + ag0, acc[m][t][0]);
          acc[m][t][1] = fmaf(ad0 * bd1_a[t], static_cast<float>(iacc[m][t][1]) + ag0, acc[m][t][1]);
          acc[m][t][2] = fmaf(ad1 * bd0_a[t], static_cast<float>(iacc[m][t][2]) + ag1, acc[m][t][2]);
          acc[m][t][3] = fmaf(ad1 * bd1_a[t], static_cast<float>(iacc[m][t][3]) + ag1, acc[m][t][3]);
        }
      }
    }
  };
  struct BoolTrue { char _[1]; };
  struct BoolFalse { char _[2]; };
  if (g_cnt > 0) {
    if (full_fast) run_k_loop(BoolTrue{});
    else run_k_loop(BoolFalse{});
  }

  float* const y_out = (k_splits > 1) ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(M) * static_cast<size_t>(N)) : y;
  const int32_t eff_add_res = (k_splits > 1) ? 0 : add_res;
  if (tile_m + 64 <= M && tile_n + 128 <= N && ((N & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u)) {
    __syncthreads();
    float* sY = reinterpret_cast<float*>(smem_ab);
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t c0 = wn + t * 8 + tid4 * 2;
        sY[r0 * 128 + c0 + 0] = acc[m][t][0];
        sY[r0 * 128 + c0 + 1] = acc[m][t][1];
        sY[(r0 + 8) * 128 + c0 + 0] = acc[m][t][2];
        sY[(r0 + 8) * 128 + c0 + 1] = acc[m][t][3];
      }
    }
    __syncthreads();
    muse_cuda_pdl_launch_dependents();
    const int32_t col4 = (tid & 31) * 4;
    const int32_t row0 = tid >> 5;
#pragma unroll
    for (int32_t rr = 0; rr < 64; rr += 8) {
      float4 v = *reinterpret_cast<const float4*>(&sY[(rr + row0) * 128 + col4]);
      float4* dst = reinterpret_cast<float4*>(y_out + static_cast<size_t>(tile_m + rr + row0) * N + tile_n + col4);
      if (eff_add_res) {
        const float4 prev = *dst;
        v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
      }
      *dst = v;
    }
  } else {
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t om0 = tile_m + wm + m * 16 + gid;
      const int32_t om1 = om0 + 8;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2 + 0;
        const int32_t on1 = on0 + 1;
        if (om0 < M) {
          if (on0 < N) { float& dst = y_out[static_cast<size_t>(om0) * N + on0]; dst = eff_add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
          if (on1 < N) { float& dst = y_out[static_cast<size_t>(om0) * N + on1]; dst = eff_add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
        }
        if (om1 < M) {
          if (on0 < N) { float& dst = y_out[static_cast<size_t>(om1) * N + on0]; dst = eff_add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
          if (on1 < N) { float& dst = y_out[static_cast<size_t>(om1) * N + on1]; dst = eff_add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
        }
      }
    }
  }
#else
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  // 4x4 waves (512 threads = 16 wave32s, 8 waves/SIMD on RDNA) -> 32x32 per wave.
  const int32_t wm = (wave >> 2) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

  // STAGES=2 double-buffered LDS (44,032 B total, 1 WG/CU = 8 waves/SIMD on 64 KiB LDS/CU).
  __shared__ uint4 sA[2][128][5];
  __shared__ uint4 sB[2][128][5];
  __shared__ float sAd[2][128];
  __shared__ float sAg[2][128];
  __shared__ float sBd[2][128];

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  muse_had128s4_wmma128x128_acc_amd(
      w_q4, w_sc, sc_stride, x_q4, x_q4d, x_gsum, M, N, K,
      tile_m, tile_n, tid, wm, wn, l16, lhi, sA, sB, sAd, sAg, sBd, acc);

  if (add_res) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (out_m < M) {
            y[static_cast<size_t>(out_m) * N + out_n] += acc[i][j][k];
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (out_m < M) {
            y[static_cast<size_t>(out_m) * N + out_n] = acc[i][j][k];
          }
        }
      }
    }
  }
#endif
}

#if defined(__CUDACC__)
// Shared 4x4 warp-tile MMA step (64x32 per warp, K=128) composed by both
// k_muse_had128s4_wmma128x128_iu4_m128 and k_muse_had128s4_mlp_gu_swiglu_iu4_m128.
__device__ __forceinline__ void muse_had128s4_cuda_mma_4x4_k128(
    const uint4 (&sA_cur)[128][4],
    const uint4 (&sB_cur)[16][32],
    int32_t wm,
    int32_t nb_wave,
    int32_t lane,
    int32_t gid,
    int32_t tid4,
    int32_t (&iacc)[4][4][4]) noexcept {
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      iacc[m][t][0] = 0; iacc[m][t][1] = 0; iacc[m][t][2] = 0; iacc[m][t][3] = 0;
    }
  }
#pragma unroll
  for (int32_t u = 0; u < 2; ++u) {
    uint32_t a[4][4];
#pragma unroll
    for (int32_t m = 0; m < 4; ++m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const int32_t row_a = wm + m * 16 + (lane & 15);
      const int32_t col_a = (u * 2 + (lane >> 4)) ^ (row_a & 3);
      muse_cuda_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &sA_cur[row_a][col_a]);
#else
      const int32_t sw_g = gid & 3;
      const int32_t cb0 = (u * 2 + 0) ^ sw_g;
      const int32_t cb1 = (u * 2 + 1) ^ sw_g;
      a[m][0] = reinterpret_cast<const uint32_t*>(&sA_cur[wm + m * 16 + gid][cb0])[tid4];
      a[m][1] = reinterpret_cast<const uint32_t*>(&sA_cur[wm + m * 16 + gid + 8][cb0])[tid4];
      a[m][2] = reinterpret_cast<const uint32_t*>(&sA_cur[wm + m * 16 + gid][cb1])[tid4];
      a[m][3] = reinterpret_cast<const uint32_t*>(&sA_cur[wm + m * 16 + gid + 8][cb1])[tid4];
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    {
      uint32_t ae[4][4];
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        ae[m][0] = muse_unpack_s4_even_s8(a[m][0]);
        ae[m][1] = muse_unpack_s4_even_s8(a[m][1]);
        ae[m][2] = muse_unpack_s4_even_s8(a[m][2]);
        ae[m][3] = muse_unpack_s4_even_s8(a[m][3]);
      }
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const uint2 b = reinterpret_cast<const uint2*>(&sB_cur[nb_wave + t][lane])[u];
        const uint32_t be0 = muse_unpack_u4_even_u8(b.x);
        const uint32_t be1 = muse_unpack_u4_even_u8(b.y);
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          muse_cuda_mma_m16n8k32_s32_s8_u8(
              iacc[m][t], ae[m][0], ae[m][1], ae[m][2], ae[m][3], be0, be1, iacc[m][t]);
        }
      }
    }
    {
      uint32_t ao[4][4];
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        ao[m][0] = muse_unpack_s4_odd_s8(a[m][0]);
        ao[m][1] = muse_unpack_s4_odd_s8(a[m][1]);
        ao[m][2] = muse_unpack_s4_odd_s8(a[m][2]);
        ao[m][3] = muse_unpack_s4_odd_s8(a[m][3]);
      }
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const uint2 b = reinterpret_cast<const uint2*>(&sB_cur[nb_wave + t][lane])[u];
        const uint32_t bo0 = muse_unpack_u4_odd_u8(b.x);
        const uint32_t bo1 = muse_unpack_u4_odd_u8(b.y);
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          muse_cuda_mma_m16n8k32_s32_s8_u8(
              iacc[m][t], ao[m][0], ao[m][1], ao[m][2], ao[m][3], bo0, bo1, iacc[m][t]);
        }
      }
    }
#else
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const uint2 b = reinterpret_cast<const uint2*>(&sB_cur[nb_wave + t][lane])[u];
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        muse_cuda_mma_m16n8k64_s32_s4_u4(
            iacc[m][t], a[m][0], a[m][1], a[m][2], a[m][3], b.x, b.y, iacc[m][t]);
      }
    }
#endif
  }
}

// True BM=128 x BN=128 CUDA Had128S4H75 IU4 Prefill GEMM (M >= 128):
// Block=256, lb(256,1) -> 255 regs/thread (0 spills!), 2x4 warps = 64x32/warp = 4x4 tiles:
//   - 4x B-unpack reuse across 4 M-tiles + 4x A-unpack reuse across 4 N-tiles
//   - 2x lower W DRAM traffic than 64x128
//   - STAGES=2 cp.async (40.5 KiB static SMEM < 48 KiB) + Blackwell PDL!
// Grid: ((N + 127) / 128, (M + 127) / 128, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_had128s4_wmma128x128_iu4_m128(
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
  (void)sc_stride;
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

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 2) * 64;  // 0, 64
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nb_tile = tile_n >> 3;
  const int32_t nb_wave = wn >> 3;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  constexpr int32_t kStages = 2;
  __shared__ alignas(16) uint8_t smem_ab[kStages * (128 + 128) * 4 * sizeof(uint4)];
  __shared__ alignas(16) float sAd4[2][128][4];
  __shared__ alignas(16) float sAg4[2][128][4];
  __shared__ alignas(16) uint16_t sBd_h[kStages][128];
  uint4 (*const sA)[128][4] = reinterpret_cast<uint4(*)[128][4]>(smem_ab);
  uint4 (*const sB)[16][32] = reinterpret_cast<uint4(*)[16][32]>(smem_ab + kStages * 128 * 4 * sizeof(uint4));

  const int32_t ar = tid >> 2;   // 0..63
  const int32_t ac = tid & 3;    // 0..3
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t nb_ld = tid >> 5; // 0..7
  const int32_t ln_ld = tid & 31;
  const int32_t sc_nb = tid - 128;

  const bool full_fast = (tile_m + 128 <= M) && (tile_n + 128 <= N) &&
                         ((n_grp & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x_q4d) | reinterpret_cast<uintptr_t>(x_gsum)) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_sc) & 15u) == 0u);

  float acc[4][4][4];
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }

  auto run_k_loop = [&](auto full_fast_tag) __attribute__((always_inline)) {
    constexpr bool kFullFast = (sizeof(full_fast_tag) == 1);
    const bool valid_x0 = kFullFast ? true : (tile_m + ar < M);
    const bool valid_x1 = kFullFast ? true : (tile_m + 64 + ar < M);
    const bool valid_nb0 = kFullFast ? true : ((nb_tile + nb_ld) * 8 < N);
    const bool valid_nb1 = kFullFast ? true : ((nb_tile + 8 + nb_ld) * 8 < N);
    const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
    const uint8_t* x_ptr1 = valid_x1 ? (x_q4 + static_cast<size_t>(tile_m + 64 + ar) * row_bytes + (ac << 4)) : x_q4;
    const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);
    const uint4* wp0 = valid_nb0 ? (w_base + static_cast<size_t>(nb_tile + nb_ld) * n_grp * 32u + ln_ld) : w_base;
    const uint4* wp1 = valid_nb1 ? (w_base + static_cast<size_t>(nb_tile + 8 + nb_ld) * n_grp * 32u + ln_ld) : w_base;
    const bool valid_xd = (tid < 128) && (kFullFast || (tile_m + tid < M));
    const bool valid_wd = (tid >= 128 && tid < 144) && (kFullFast || ((nb_tile + sc_nb) * 8 < N));
    const float* xd_ptr = valid_xd ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q4d;
    const float* xg_ptr = valid_xd ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : x_gsum;
    const uint16_t* wd_ptr = valid_wd ? (w_sc + static_cast<size_t>(nb_tile + sc_nb) * n_grp * 8u) : w_sc;

    auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
      const size_t wg_off = static_cast<size_t>(g) * 32u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + g_off, kFullFast ? 16 : (valid_x0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sA[buf][64 + ar][sw_a0], x_ptr1 + g_off, kFullFast ? 16 : (valid_x1 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][nb_ld][ln_ld], wp0 + wg_off, kFullFast ? 16 : (valid_nb0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][8 + nb_ld][ln_ld], wp1 + wg_off, kFullFast ? 16 : (valid_nb1 ? 16 : 0));
      const int32_t sb = (g >> 2) & 1;
      if constexpr (kFullFast) {
        if ((g & 3) == 0 && tid < 128) {
          muse_cuda_cp_async_ca_16b(&sAd4[sb][tid][0], xd_ptr + g, 16);
          muse_cuda_cp_async_ca_16b(&sAg4[sb][tid][0], xg_ptr + g, 16);
        }
        if (tid >= 128 && tid < 144) {
          muse_cuda_cp_async_ca_16b(&sBd_h[buf][sc_nb * 8], wd_ptr + static_cast<size_t>(g) * 8u, 16);
        }
      } else {
        const int32_t sg = g & 3;
        if (tid < 128) {
          muse_cuda_cp_async_ca_4b(&sAd4[sb][tid][sg], xd_ptr + g, valid_xd ? 4 : 0);
          muse_cuda_cp_async_ca_4b(&sAg4[sb][tid][sg], xg_ptr + g, valid_xd ? 4 : 0);
        } else if (tid < 144) {
          muse_cuda_cp_async_ca_16b(&sBd_h[buf][sc_nb * 8], wd_ptr + static_cast<size_t>(g) * 8u, valid_wd ? 16 : 0);
        }
      }
      muse_cuda_cp_async_commit();
#else
      sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sA[buf][64 + ar][sw_a0] = valid_x1 ? *reinterpret_cast<const uint4*>(x_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][nb_ld][ln_ld] = valid_nb0 ? wp0[wg_off] : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][8 + nb_ld][ln_ld] = valid_nb1 ? wp1[wg_off] : make_uint4(0u, 0u, 0u, 0u);
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
      if (tid < 128) {
        sAd4[sb][tid][sg] = valid_xd ? xd_ptr[g] : 0.f;
        sAg4[sb][tid][sg] = valid_xd ? xg_ptr[g] : 0.f;
      } else if (tid < 144) {
        *reinterpret_cast<uint4*>(&sBd_h[buf][sc_nb * 8]) =
            valid_wd ? *reinterpret_cast<const uint4*>(wd_ptr + static_cast<size_t>(g) * 8u) : make_uint4(0u, 0u, 0u, 0u);
      }
#endif
    };

    muse_cuda_pdl_wait();
    if (n_grp > 0) issue_grp(0, 0);

#pragma unroll 1
    for (int32_t g = 0; g < n_grp; ++g) {
      const int32_t cur = g & 1;
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
      if (g + 1 < n_grp) issue_grp(cur ^ 1, g + 1);

      int32_t iacc[4][4][4];
      muse_had128s4_cuda_mma_4x4_k128(sA[cur], sB[cur], wm, nb_wave, lane, gid, tid4, iacc);

      float ad0[4], ad1[4], ag0[4], ag1[4];
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        ad0[m] = sAd4[sb][wm + m * 16 + gid][sg];
        ad1[m] = sAd4[sb][wm + m * 16 + gid + 8][sg];
        ag0[m] = -15.0f * sAg4[sb][wm + m * 16 + gid][sg];
        ag1[m] = -15.0f * sAg4[sb][wm + m * 16 + gid + 8][sg];
      }
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const float bd0 = dev_f16_to_f32(sBd_h[cur][wn + t * 8 + tid4 * 2 + 0]);
        const float bd1 = dev_f16_to_f32(sBd_h[cur][wn + t * 8 + tid4 * 2 + 1]);
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          acc[m][t][0] = fmaf(ad0[m] * bd0, static_cast<float>(iacc[m][t][0]) + ag0[m], acc[m][t][0]);
          acc[m][t][1] = fmaf(ad0[m] * bd1, static_cast<float>(iacc[m][t][1]) + ag0[m], acc[m][t][1]);
          acc[m][t][2] = fmaf(ad1[m] * bd0, static_cast<float>(iacc[m][t][2]) + ag1[m], acc[m][t][2]);
          acc[m][t][3] = fmaf(ad1[m] * bd1, static_cast<float>(iacc[m][t][3]) + ag1[m], acc[m][t][3]);
        }
      }
    }
  };

  if (full_fast) {
    run_k_loop(uint8_t{});
  } else {
    run_k_loop(uint16_t{});
  }

  muse_cuda_pdl_launch_dependents();
  if (full_fast && ((N & 3) == 0)) {
    float* sY = reinterpret_cast<float*>(smem_ab);
    const int32_t col4 = (tid & 31) * 4;
    const int32_t row0 = tid >> 5;
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
      __syncthreads();
      if ((wave >> 2) == half) {
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          const int32_t r0 = m * 16 + gid;
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            const int32_t c0 = wn + t * 8 + tid4 * 2;
            sY[r0 * 128 + c0 + 0] = acc[m][t][0];
            sY[r0 * 128 + c0 + 1] = acc[m][t][1];
            sY[(r0 + 8) * 128 + c0 + 0] = acc[m][t][2];
            sY[(r0 + 8) * 128 + c0 + 1] = acc[m][t][3];
          }
        }
      }
      __syncthreads();
      const int32_t base_m = tile_m + half * 64;
#pragma unroll
      for (int32_t rr = 0; rr < 64; rr += 8) {
        float4 v = *reinterpret_cast<const float4*>(&sY[(rr + row0) * 128 + col4]);
        float4* dst = reinterpret_cast<float4*>(y + static_cast<size_t>(base_m + rr + row0) * N + tile_n + col4);
        if (add_res) {
          const float4 prev = *dst;
          v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
        }
        *dst = v;
      }
    }
  } else {
#pragma unroll
    for (int32_t m = 0; m < 4; ++m) {
      const int32_t om0 = tile_m + wm + m * 16 + gid;
      const int32_t om1 = om0 + 8;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2 + 0;
        const int32_t on1 = on0 + 1;
        if (om0 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
        }
        if (om1 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
        }
      }
    }
  }
}

// Fused CUDA Had128S4H75 mlp_gu + SwiGLU + FWHT-128 + s4 + gsum (64x128 tile for M <= 64):
// Block=256, lb(256,1) -> 255 regs/thread (0 spills!), 2x4 warps = 32x32/warp (2x4 tiles):
// 2x B-unpack reuse + 8x A-unpack reuse across gate & up, STAGES=2 cp.async (42 KiB static SMEM), PDL!
// Grid: (H / 128, (M + 63) / 64, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_had128s4_mlp_gu_swiglu_iu4(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    int32_t K,
    float clip) {
  (void)sc_stride;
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

  const int32_t tile_m = m_tile * 64;
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= H) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nb_g = tile_n >> 3;
  const int32_t nb_u = (H + tile_n) >> 3;
  const int32_t nb_wave = wn >> 3;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  constexpr int32_t kStages = 2;
  __shared__ alignas(16) uint8_t smem_ab[kStages * (64 + 256) * 4 * sizeof(uint4)];
  __shared__ alignas(16) float sAd[kStages][64];
  __shared__ alignas(16) float sAg[kStages][64];
  __shared__ alignas(16) uint16_t sBd_g[kStages][128];
  __shared__ alignas(16) uint16_t sBd_u[kStages][128];
  uint4 (*const sA)[64][4] = reinterpret_cast<uint4(*)[64][4]>(smem_ab);
  uint4 (*const sBg)[16][32] = reinterpret_cast<uint4(*)[16][32]>(smem_ab + kStages * 64 * 4 * sizeof(uint4));
  uint4 (*const sBu)[16][32] = reinterpret_cast<uint4(*)[16][32]>(smem_ab + kStages * (64 + 128) * 4 * sizeof(uint4));

  const int32_t ar = tid >> 2;          // 0..63
  const int32_t ac = tid & 3;
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t nb_ld = tid >> 5;       // 0..7
  const int32_t ln_ld = tid & 31;
  const int32_t sc_nb = tid - 64;

  const bool valid_x0 = (tile_m + ar < M);
  const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);
  const uint4* wpg0 = w_base + static_cast<size_t>(nb_g + nb_ld) * n_grp * 32u + ln_ld;
  const uint4* wpg1 = w_base + static_cast<size_t>(nb_g + 8 + nb_ld) * n_grp * 32u + ln_ld;
  const uint4* wpu0 = w_base + static_cast<size_t>(nb_u + nb_ld) * n_grp * 32u + ln_ld;
  const uint4* wpu1 = w_base + static_cast<size_t>(nb_u + 8 + nb_ld) * n_grp * 32u + ln_ld;
  const bool valid_xd = (tid < 64) && (tile_m + tid < M);
  const float* xd_ptr = valid_xd ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q4d;
  const float* xg_ptr = valid_xd ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : x_gsum;
  const uint16_t* wdg_ptr = (sc_nb >= 0 && sc_nb < 16) ? (w_sc + static_cast<size_t>(nb_g + sc_nb) * n_grp * 8u) : w_sc;
  const uint16_t* wdu_ptr = (sc_nb >= 0 && sc_nb < 16) ? (w_sc + static_cast<size_t>(nb_u + sc_nb) * n_grp * 8u) : w_sc;

  auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
    const size_t wg_off = static_cast<size_t>(g) * 32u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + static_cast<size_t>(g) * 64u, valid_x0 ? 16 : 0);
    muse_cuda_cp_async_16b(&sBg[buf][nb_ld][ln_ld], wpg0 + wg_off, 16);
    muse_cuda_cp_async_16b(&sBg[buf][8 + nb_ld][ln_ld], wpg1 + wg_off, 16);
    muse_cuda_cp_async_16b(&sBu[buf][nb_ld][ln_ld], wpu0 + wg_off, 16);
    muse_cuda_cp_async_16b(&sBu[buf][8 + nb_ld][ln_ld], wpu1 + wg_off, 16);
    if (tid < 64) {
      muse_cuda_cp_async_ca_4b(&sAd[buf][tid], xd_ptr + g, valid_xd ? 4 : 0);
      muse_cuda_cp_async_ca_4b(&sAg[buf][tid], xg_ptr + g, valid_xd ? 4 : 0);
    } else if (sc_nb < 16) {
      muse_cuda_cp_async_ca_16b(&sBd_g[buf][sc_nb * 8], wdg_ptr + static_cast<size_t>(g) * 8u, 16);
      muse_cuda_cp_async_ca_16b(&sBd_u[buf][sc_nb * 8], wdu_ptr + static_cast<size_t>(g) * 8u, 16);
    }
    muse_cuda_cp_async_commit();
#else
    sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + static_cast<size_t>(g) * 64u) : make_uint4(0u, 0u, 0u, 0u);
    sBg[buf][nb_ld][ln_ld] = wpg0[wg_off];
    sBg[buf][8 + nb_ld][ln_ld] = wpg1[wg_off];
    sBu[buf][nb_ld][ln_ld] = wpu0[wg_off];
    sBu[buf][8 + nb_ld][ln_ld] = wpu1[wg_off];
    if (tid < 64) {
      sAd[buf][tid] = valid_xd ? xd_ptr[g] : 0.f;
      sAg[buf][tid] = valid_xd ? xg_ptr[g] : 0.f;
    } else if (sc_nb < 16) {
      *reinterpret_cast<uint4*>(&sBd_g[buf][sc_nb * 8]) = *reinterpret_cast<const uint4*>(wdg_ptr + static_cast<size_t>(g) * 8u);
      *reinterpret_cast<uint4*>(&sBd_u[buf][sc_nb * 8]) = *reinterpret_cast<const uint4*>(wdu_ptr + static_cast<size_t>(g) * 8u);
    }
#endif
  };

  float acc_g[2][4][4], acc_u[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc_g[m][t][0] = 0.f; acc_g[m][t][1] = 0.f; acc_g[m][t][2] = 0.f; acc_g[m][t][3] = 0.f;
      acc_u[m][t][0] = 0.f; acc_u[m][t][1] = 0.f; acc_u[m][t][2] = 0.f; acc_u[m][t][3] = 0.f;
    }
  }

  muse_cuda_pdl_wait();
  if (n_grp > 0) issue_grp(0, 0);
#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t cur = g & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_wait<0>();
#endif
    __syncthreads();
    if (g + 1 < n_grp) issue_grp(cur ^ 1, g + 1);

    int32_t ig[2][4][4], iu[2][4][4];
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        ig[m][t][0] = 0; ig[m][t][1] = 0; ig[m][t][2] = 0; ig[m][t][3] = 0;
        iu[m][t][0] = 0; iu[m][t][1] = 0; iu[m][t][2] = 0; iu[m][t][3] = 0;
      }
    }

#pragma unroll
    for (int32_t u = 0; u < 2; ++u) {
      uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const int32_t ra0 = wm + (lane & 15);
      const int32_t ra1 = wm + 16 + (lane & 15);
      const int32_t ca0 = (u * 2 + (lane >> 4)) ^ (ra0 & 3);
      const int32_t ca1 = (u * 2 + (lane >> 4)) ^ (ra1 & 3);
      muse_cuda_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sA[cur][ra0][ca0]);
      muse_cuda_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sA[cur][ra1][ca1]);
#else
      const int32_t sw_g = gid & 3;
      const int32_t cb0 = (u * 2 + 0) ^ sw_g;
      const int32_t cb1 = (u * 2 + 1) ^ sw_g;
      a0_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb0])[tid4];
      a1_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb0])[tid4];
      a2_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb1])[tid4];
      a3_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb1])[tid4];
      a0_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb0])[tid4];
      a1_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb0])[tid4];
      a2_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb1])[tid4];
      a3_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb1])[tid4];
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
      {
        const uint32_t ae0_0 = muse_unpack_s4_even_s8(a0_0), ae1_0 = muse_unpack_s4_even_s8(a1_0);
        const uint32_t ae2_0 = muse_unpack_s4_even_s8(a2_0), ae3_0 = muse_unpack_s4_even_s8(a3_0);
        const uint32_t ae0_1 = muse_unpack_s4_even_s8(a0_1), ae1_1 = muse_unpack_s4_even_s8(a1_1);
        const uint32_t ae2_1 = muse_unpack_s4_even_s8(a2_1), ae3_1 = muse_unpack_s4_even_s8(a3_1);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint2 bg = reinterpret_cast<const uint2*>(&sBg[cur][nb_wave + t][lane])[u];
          const uint32_t bge0 = muse_unpack_u4_even_u8(bg.x), bge1 = muse_unpack_u4_even_u8(bg.y);
          muse_cuda_mma_m16n8k32_s32_s8_u8(ig[0][t], ae0_0, ae1_0, ae2_0, ae3_0, bge0, bge1, ig[0][t]);
          muse_cuda_mma_m16n8k32_s32_s8_u8(ig[1][t], ae0_1, ae1_1, ae2_1, ae3_1, bge0, bge1, ig[1][t]);
          const uint2 bu = reinterpret_cast<const uint2*>(&sBu[cur][nb_wave + t][lane])[u];
          const uint32_t bue0 = muse_unpack_u4_even_u8(bu.x), bue1 = muse_unpack_u4_even_u8(bu.y);
          muse_cuda_mma_m16n8k32_s32_s8_u8(iu[0][t], ae0_0, ae1_0, ae2_0, ae3_0, bue0, bue1, iu[0][t]);
          muse_cuda_mma_m16n8k32_s32_s8_u8(iu[1][t], ae0_1, ae1_1, ae2_1, ae3_1, bue0, bue1, iu[1][t]);
        }
      }
      {
        const uint32_t ao0_0 = muse_unpack_s4_odd_s8(a0_0), ao1_0 = muse_unpack_s4_odd_s8(a1_0);
        const uint32_t ao2_0 = muse_unpack_s4_odd_s8(a2_0), ao3_0 = muse_unpack_s4_odd_s8(a3_0);
        const uint32_t ao0_1 = muse_unpack_s4_odd_s8(a0_1), ao1_1 = muse_unpack_s4_odd_s8(a1_1);
        const uint32_t ao2_1 = muse_unpack_s4_odd_s8(a2_1), ao3_1 = muse_unpack_s4_odd_s8(a3_1);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint2 bg = reinterpret_cast<const uint2*>(&sBg[cur][nb_wave + t][lane])[u];
          const uint32_t bgo0 = muse_unpack_u4_odd_u8(bg.x), bgo1 = muse_unpack_u4_odd_u8(bg.y);
          muse_cuda_mma_m16n8k32_s32_s8_u8(ig[0][t], ao0_0, ao1_0, ao2_0, ao3_0, bgo0, bgo1, ig[0][t]);
          muse_cuda_mma_m16n8k32_s32_s8_u8(ig[1][t], ao0_1, ao1_1, ao2_1, ao3_1, bgo0, bgo1, ig[1][t]);
          const uint2 bu = reinterpret_cast<const uint2*>(&sBu[cur][nb_wave + t][lane])[u];
          const uint32_t buo0 = muse_unpack_u4_odd_u8(bu.x), buo1 = muse_unpack_u4_odd_u8(bu.y);
          muse_cuda_mma_m16n8k32_s32_s8_u8(iu[0][t], ao0_0, ao1_0, ao2_0, ao3_0, buo0, buo1, iu[0][t]);
          muse_cuda_mma_m16n8k32_s32_s8_u8(iu[1][t], ao0_1, ao1_1, ao2_1, ao3_1, buo0, buo1, iu[1][t]);
        }
      }
#else
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const uint2 bg = reinterpret_cast<const uint2*>(&sBg[cur][nb_wave + t][lane])[u];
        muse_cuda_mma_m16n8k64_s32_s4_u4(ig[0][t], a0_0, a1_0, a2_0, a3_0, bg.x, bg.y, ig[0][t]);
        muse_cuda_mma_m16n8k64_s32_s4_u4(ig[1][t], a0_1, a1_1, a2_1, a3_1, bg.x, bg.y, ig[1][t]);
        const uint2 bu = reinterpret_cast<const uint2*>(&sBu[cur][nb_wave + t][lane])[u];
        muse_cuda_mma_m16n8k64_s32_s4_u4(iu[0][t], a0_0, a1_0, a2_0, a3_0, bu.x, bu.y, iu[0][t]);
        muse_cuda_mma_m16n8k64_s32_s4_u4(iu[1][t], a0_1, a1_1, a2_1, a3_1, bu.x, bu.y, iu[1][t]);
      }
#endif
    }

    const float ad0_0 = sAd[cur][wm + gid],      ad1_0 = sAd[cur][wm + gid + 8];
    const float ag0_0 = -15.0f * sAg[cur][wm + gid], ag1_0 = -15.0f * sAg[cur][wm + gid + 8];
    const float ad0_1 = sAd[cur][wm + 16 + gid], ad1_1 = sAd[cur][wm + 16 + gid + 8];
    const float ag0_1 = -15.0f * sAg[cur][wm + 16 + gid], ag1_1 = -15.0f * sAg[cur][wm + 16 + gid + 8];
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const float bg0 = dev_f16_to_f32(sBd_g[cur][wn + t * 8 + tid4 * 2 + 0]);
      const float bg1 = dev_f16_to_f32(sBd_g[cur][wn + t * 8 + tid4 * 2 + 1]);
      const float bu0 = dev_f16_to_f32(sBd_u[cur][wn + t * 8 + tid4 * 2 + 0]);
      const float bu1 = dev_f16_to_f32(sBd_u[cur][wn + t * 8 + tid4 * 2 + 1]);
      acc_g[0][t][0] = fmaf(ad0_0 * bg0, static_cast<float>(ig[0][t][0]) + ag0_0, acc_g[0][t][0]);
      acc_g[0][t][1] = fmaf(ad0_0 * bg1, static_cast<float>(ig[0][t][1]) + ag0_0, acc_g[0][t][1]);
      acc_g[0][t][2] = fmaf(ad1_0 * bg0, static_cast<float>(ig[0][t][2]) + ag1_0, acc_g[0][t][2]);
      acc_g[0][t][3] = fmaf(ad1_0 * bg1, static_cast<float>(ig[0][t][3]) + ag1_0, acc_g[0][t][3]);
      acc_g[1][t][0] = fmaf(ad0_1 * bg0, static_cast<float>(ig[1][t][0]) + ag0_1, acc_g[1][t][0]);
      acc_g[1][t][1] = fmaf(ad0_1 * bg1, static_cast<float>(ig[1][t][1]) + ag0_1, acc_g[1][t][1]);
      acc_g[1][t][2] = fmaf(ad1_1 * bg0, static_cast<float>(ig[1][t][2]) + ag1_1, acc_g[1][t][2]);
      acc_g[1][t][3] = fmaf(ad1_1 * bg1, static_cast<float>(ig[1][t][3]) + ag1_1, acc_g[1][t][3]);
      acc_u[0][t][0] = fmaf(ad0_0 * bu0, static_cast<float>(iu[0][t][0]) + ag0_0, acc_u[0][t][0]);
      acc_u[0][t][1] = fmaf(ad0_0 * bu1, static_cast<float>(iu[0][t][1]) + ag0_0, acc_u[0][t][1]);
      acc_u[0][t][2] = fmaf(ad1_0 * bu0, static_cast<float>(iu[0][t][2]) + ag1_0, acc_u[0][t][2]);
      acc_u[0][t][3] = fmaf(ad1_0 * bu1, static_cast<float>(iu[0][t][3]) + ag1_0, acc_u[0][t][3]);
      acc_u[1][t][0] = fmaf(ad0_1 * bu0, static_cast<float>(iu[1][t][0]) + ag0_1, acc_u[1][t][0]);
      acc_u[1][t][1] = fmaf(ad0_1 * bu1, static_cast<float>(iu[1][t][1]) + ag0_1, acc_u[1][t][1]);
      acc_u[1][t][2] = fmaf(ad1_1 * bu0, static_cast<float>(iu[1][t][2]) + ag1_1, acc_u[1][t][2]);
      acc_u[1][t][3] = fmaf(ad1_1 * bu1, static_cast<float>(iu[1][t][3]) + ag1_1, acc_u[1][t][3]);
    }
  }

  __syncthreads();
  muse_cuda_pdl_launch_dependents();
  float* sY = reinterpret_cast<float*>(smem_ab);
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
    const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t c0 = wn + t * 8 + tid4 * 2;
      sY[r0 * 128 + c0 + 0] = muse_silu(acc_g[m][t][0]) * acc_u[m][t][0];
      sY[r0 * 128 + c0 + 1] = muse_silu(acc_g[m][t][1]) * acc_u[m][t][1];
      sY[(r0 + 8) * 128 + c0 + 0] = muse_silu(acc_g[m][t][2]) * acc_u[m][t][2];
      sY[(r0 + 8) * 128 + c0 + 1] = muse_silu(acc_g[m][t][3]) * acc_u[m][t][3];
    }
  }
  __syncthreads();

  const int32_t n_grp_h = H >> 7;
  const int32_t g_out = n_tile;
#pragma unroll
  for (int32_t rr = 0; rr < 64; rr += 8) {
    const int32_t r_loc = rr + wave;
    const int32_t out_m = tile_m + r_loc;
    if (out_m < M) {
      const float4 v = *reinterpret_cast<const float4*>(&sY[r_loc * 128 + (lane << 2)]);
      const size_t q_off = static_cast<size_t>(out_m) * static_cast<size_t>(H >> 1) +
                           static_cast<size_t>(g_out) * 64u;
      const size_t s_off = static_cast<size_t>(out_m) * n_grp_h + g_out;
      muse_fwht128_pack_s4_gsum_wave32(v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
    }
  }
}

// True BM=128 x BN=128 Fused CUDA Had128S4H75 mlp_gu + SwiGLU + FWHT-128 + s4 + gsum (M >= 128):
// Two-pass FP32-exact SwiGLU (gate -> silu(gate) in 64 KiB sY, up -> sY *= up -> FWHT-128+s4+gsum):
//   - Block=256, lb(256,1), 2x4 warps = 64x32/warp (4x4 tiles) -> ~225/255 regs -> ZERO SPILLS!
//   - 4x B-unpack reuse + 4x A-unpack reuse on BOTH gate & up!
//   - 2x lower W DRAM traffic than 64x128; x (256 KB) hits 100% in GB10 24 MB L2 on Pass 2!
//   - 100,864 B (98.5 KiB <= 99 KiB opt-in) dynamic SMEM: sY(64 KiB) + STAGES=2 sA/sB/scales(34.5 KiB).
// Grid: (H / 128, (M + 127) / 128, 1), Block: 256, Dynamic SMEM: 100864 B.
extern "C" __global__ void __launch_bounds__(256, 1) k_muse_had128s4_mlp_gu_swiglu_iu4_m128(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    int32_t K,
    float clip) {
  (void)sc_stride;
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
  if (tile_m >= M || tile_n >= H) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 2) * 64;  // 0, 64
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nb_wave = wn >> 3;
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  // 100,864 B dynamic SMEM (98.5 KiB):
  //   0..65535:     sY[128][128] float (persists silu(gate) across Pass 2!)
  //   65536..81919: sA[2][128][4] uint4
  //   81920..98303: sB[2][16][32] uint4
  //   98304..99327: sAd[2][128] float
  //   99328..100351: sAg[2][128] float
  //   100352..100863: sBd[2][128] uint16
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  float* const sY = reinterpret_cast<float*>(dyn_smem);
  uint4 (*const sA)[128][4] = reinterpret_cast<uint4(*)[128][4]>(dyn_smem + 65536);
  uint4 (*const sB)[16][32] = reinterpret_cast<uint4(*)[16][32]>(dyn_smem + 81920);
  float (*const sAd)[128] = reinterpret_cast<float(*)[128]>(dyn_smem + 98304);
  float (*const sAg)[128] = reinterpret_cast<float(*)[128]>(dyn_smem + 99328);
  uint16_t (*const sBd)[128] = reinterpret_cast<uint16_t(*)[128]>(dyn_smem + 100352);

  const int32_t ar = tid >> 2;
  const int32_t ac = tid & 3;
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t nb_ld = tid >> 5;
  const int32_t ln_ld = tid & 31;
  const int32_t sc_nb = tid - 128;

  const bool valid_x0 = (tile_m + ar < M);
  const bool valid_x1 = (tile_m + 64 + ar < M);
  const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
  const uint8_t* x_ptr1 = valid_x1 ? (x_q4 + static_cast<size_t>(tile_m + 64 + ar) * row_bytes + (ac << 4)) : x_q4;
  const bool valid_xd = (tid < 128) && (tile_m + tid < M);
  const float* xd_ptr = valid_xd ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q4d;
  const float* xg_ptr = valid_xd ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : x_gsum;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_q4);

  muse_cuda_pdl_wait();

  // Pass 0 = gate (nb_base = tile_n >> 3), Pass 1 = up (nb_base = (H + tile_n) >> 3).
#pragma unroll 1
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t nb_base = (pass == 0) ? (tile_n >> 3) : ((H + tile_n) >> 3);
    const uint4* wp0 = w_base + static_cast<size_t>(nb_base + nb_ld) * n_grp * 32u + ln_ld;
    const uint4* wp1 = w_base + static_cast<size_t>(nb_base + 8 + nb_ld) * n_grp * 32u + ln_ld;
    const uint16_t* wd_ptr = (sc_nb >= 0 && sc_nb < 16)
                                 ? (w_sc + static_cast<size_t>(nb_base + sc_nb) * n_grp * 8u) : w_sc;

    auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
      const size_t wg_off = static_cast<size_t>(g) * 32u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + g_off, valid_x0 ? 16 : 0);
      muse_cuda_cp_async_16b(&sA[buf][64 + ar][sw_a0], x_ptr1 + g_off, valid_x1 ? 16 : 0);
      muse_cuda_cp_async_16b(&sB[buf][nb_ld][ln_ld], wp0 + wg_off, 16);
      muse_cuda_cp_async_16b(&sB[buf][8 + nb_ld][ln_ld], wp1 + wg_off, 16);
      if (tid < 128) {
        muse_cuda_cp_async_ca_4b(&sAd[buf][tid], xd_ptr + g, valid_xd ? 4 : 0);
        muse_cuda_cp_async_ca_4b(&sAg[buf][tid], xg_ptr + g, valid_xd ? 4 : 0);
      } else if (sc_nb < 16) {
        muse_cuda_cp_async_ca_16b(&sBd[buf][sc_nb * 8], wd_ptr + static_cast<size_t>(g) * 8u, 16);
      }
      muse_cuda_cp_async_commit();
#else
      sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sA[buf][64 + ar][sw_a0] = valid_x1 ? *reinterpret_cast<const uint4*>(x_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][nb_ld][ln_ld] = wp0[wg_off];
      sB[buf][8 + nb_ld][ln_ld] = wp1[wg_off];
      if (tid < 128) {
        sAd[buf][tid] = valid_xd ? xd_ptr[g] : 0.f;
        sAg[buf][tid] = valid_xd ? xg_ptr[g] : 0.f;
      } else if (sc_nb < 16) {
        *reinterpret_cast<uint4*>(&sBd[buf][sc_nb * 8]) = *reinterpret_cast<const uint4*>(wd_ptr + static_cast<size_t>(g) * 8u);
      }
#endif
    };

    float acc[4][4][4];
#pragma unroll
    for (int32_t m = 0; m < 4; ++m) {
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
      }
    }

    if (n_grp > 0) issue_grp(0, 0);
#pragma unroll 1
    for (int32_t g = 0; g < n_grp; ++g) {
      const int32_t cur = g & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
      if (g + 1 < n_grp) issue_grp(cur ^ 1, g + 1);

      int32_t iacc[4][4][4];
      muse_had128s4_cuda_mma_4x4_k128(sA[cur], sB[cur], wm, nb_wave, lane, gid, tid4, iacc);

      float ad0[4], ad1[4], ag0[4], ag1[4];
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        ad0[m] = sAd[cur][wm + m * 16 + gid];
        ad1[m] = sAd[cur][wm + m * 16 + gid + 8];
        ag0[m] = -15.0f * sAg[cur][wm + m * 16 + gid];
        ag1[m] = -15.0f * sAg[cur][wm + m * 16 + gid + 8];
      }
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const float bd0 = dev_f16_to_f32(sBd[cur][wn + t * 8 + tid4 * 2 + 0]);
        const float bd1 = dev_f16_to_f32(sBd[cur][wn + t * 8 + tid4 * 2 + 1]);
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          acc[m][t][0] = fmaf(ad0[m] * bd0, static_cast<float>(iacc[m][t][0]) + ag0[m], acc[m][t][0]);
          acc[m][t][1] = fmaf(ad0[m] * bd1, static_cast<float>(iacc[m][t][1]) + ag0[m], acc[m][t][1]);
          acc[m][t][2] = fmaf(ad1[m] * bd0, static_cast<float>(iacc[m][t][2]) + ag1[m], acc[m][t][2]);
          acc[m][t][3] = fmaf(ad1[m] * bd1, static_cast<float>(iacc[m][t][3]) + ag1[m], acc[m][t][3]);
        }
      }
    }

    if (pass == 0) {
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t c0 = wn + t * 8 + tid4 * 2;
          sY[r0 * 128 + c0 + 0] = muse_silu(acc[m][t][0]);
          sY[r0 * 128 + c0 + 1] = muse_silu(acc[m][t][1]);
          sY[(r0 + 8) * 128 + c0 + 0] = muse_silu(acc[m][t][2]);
          sY[(r0 + 8) * 128 + c0 + 1] = muse_silu(acc[m][t][3]);
        }
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t c0 = wn + t * 8 + tid4 * 2;
          sY[r0 * 128 + c0 + 0] *= acc[m][t][0];
          sY[r0 * 128 + c0 + 1] *= acc[m][t][1];
          sY[(r0 + 8) * 128 + c0 + 0] *= acc[m][t][2];
          sY[(r0 + 8) * 128 + c0 + 1] *= acc[m][t][3];
        }
      }
    }
  }

  __syncthreads();
  muse_cuda_pdl_launch_dependents();
  const int32_t n_grp_h = H >> 7;
  const int32_t g_out = n_tile;
#pragma unroll
  for (int32_t rr = 0; rr < 128; rr += 8) {
    const int32_t r_loc = rr + wave;
    const int32_t out_m = tile_m + r_loc;
    if (out_m < M) {
      const float4 v = *reinterpret_cast<const float4*>(&sY[r_loc * 128 + (lane << 2)]);
      const size_t q_off = static_cast<size_t>(out_m) * static_cast<size_t>(H >> 1) +
                           static_cast<size_t>(g_out) * 64u;
      const size_t s_off = static_cast<size_t>(out_m) * n_grp_h + g_out;
      muse_fwht128_pack_s4_gsum_wave32(v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
    }
  }
}
#else
// Fused AMD Had128S4H75 mlp_gu + SwiGLU + FWHT-128 + s4 + gsum (M >= 128, H % 128 == 0).
// STAGES=2 128x128 tile + kGroupN=16 M-major CTA swizzle (13.6 MB weight working set fits
// inside Strix Halo's 32 MB MALL L3 cache across M-tiles, cutting mlp_gu DRAM traffic up to 4x!).
// Grid: (H / 128, (M + 127) / 128, 1), Block: 512.
extern "C" __global__ void __launch_bounds__(512) k_muse_had128s4_mlp_gu_swiglu_iu4(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    int32_t K,
    float clip) {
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
  const int32_t g_out = gn_start + (rem - m_tile * gn_len);
  const int32_t tile_m = m_tile * 128;
  const int32_t tile_n_g = g_out * 128;
  if (tile_m >= M || tile_n_g >= H) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

  __shared__ union {
    struct {
      uint4 sA[2][128][5];
      uint4 sB[2][128][5];
    } ab;
    float sY[64][128];
  } smem;
  __shared__ float sAd[2][128];
  __shared__ float sAg[2][128];
  __shared__ float sBd[2][128];

  f32_vec8_t acc_g[2][2];
  f32_vec8_t acc_u[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      acc_g[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      acc_u[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  muse_had128s4_wmma128x128_acc_amd(
      w_q4, w_sc, sc_stride, x_q4, x_q4d, x_gsum, M, 2 * H, K,
      tile_m, tile_n_g, tid, wm, wn, l16, lhi,
      smem.ab.sA, smem.ab.sB, sAd, sAg, sBd, acc_g);
  __syncthreads();
  muse_had128s4_wmma128x128_acc_amd(
      w_q4, w_sc, sc_stride, x_q4, x_q4d, x_gsum, M, 2 * H, K,
      tile_m, H + tile_n_g, tid, wm, wn, l16, lhi,
      smem.ab.sA, smem.ab.sB, sAd, sAg, sBd, acc_u);

#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        acc_g[i][j][k] = muse_silu(acc_g[i][j][k]) * acc_u[i][j][k];
      }
    }
  }

  const int32_t n_hgrp = H >> 7;
  for (int32_t half = 0; half < 2; ++half) {
    __syncthreads();
    const int32_t wm_h = wm - half * 64;
    if (wm_h >= 0 && wm_h < 64) {
#pragma unroll
      for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
        for (int32_t j = 0; j < 2; ++j) {
          const int32_t c = wn + j * 16 + l16;
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            smem.sY[wm_h + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)][c] = acc_g[i][j][k];
          }
        }
      }
    }
    __syncthreads();
    for (int32_t rr = wave; rr < 64; rr += 16) {
      const int32_t m = tile_m + half * 64 + rr;
      if (m < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem.sY[rr][lane * 4]);
        const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(H >> 1) +
                             static_cast<size_t>(g_out) * 64u;
        const size_t s_off = static_cast<size_t>(m) * n_hgrp + g_out;
        muse_fwht128_pack_s4_gsum_wave32(
            v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
      }
    }
  }
}

// AMD 64x128 Had128S4H75 iu4 GEMM (Block=256, STAGES=2, register-batched 4-group scales).
// Eliminates 50% wasted M-rows at M=64 TreeVerify.
extern "C" __global__ void __launch_bounds__(256) k_muse_had128s4_wmma64x128_iu4(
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
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_m >= M || tile_n >= N) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  __shared__ uint4 sA[2][64][5];
  __shared__ uint4 sB[2][128][5];
  __shared__ float sAd[2][64];
  __shared__ float sAg[2][64];
  __shared__ float sBd[2][128];
  f32_vec8_t acc[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  muse_had128s4_wmma128x128_acc_amd<64>(
      w_q4, w_sc, sc_stride, x_q4, x_q4d, x_gsum, M, N, K,
      tile_m, tile_n, tid, wm, wn, l16, lhi, sA, sB, sAd, sAg, sBd, acc);
#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= N) continue;
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          float& dst = y[static_cast<size_t>(out_m) * N + out_n];
          dst = add_res ? (dst + acc[i][j][k]) : acc[i][j][k];
        }
      }
    }
  }
}

// Single-loop shared-sA AMD 64x128 fused gate+up+SwiGLU+FWHT-128+s4+gsum for M <= 64 TreeVerify.
// Block=512 (2x8 waves = 32x16/wave, 145 VGPRs vs 181, 32 KiB exact union LDS, half x_q4/sA/barriers!).
// Grid: (H / 128, (M + 63) / 64, 1), Block: 512.
extern "C" __global__ void __launch_bounds__(512) k_muse_had128s4_mlp_gu_swiglu64_iu4(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    const float* __restrict__ x_gsum,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    int32_t K,
    float clip) {
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t g_out = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tile_n_g = g_out * 128;
  const int32_t tile_n_u = H + tile_n_g;
  if (tile_m >= M || tile_n_g >= H) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 3) * 32;  // 0, 32
  const int32_t wn = (wave & 7) * 16;   // 0, 16, 32, 48, 64, 80, 96, 112

  __shared__ union {
    struct {
      uint4 sA[64][5];
      uint4 sBg[128][5];
      uint4 sBu[128][5];
      float sAd[64];
      float sAg[64];
      float sBdg[128];
      float sBdu[128];
    } ab;
    float sY[64][128];
  } smem;

  f32_vec8_t acc_g0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc_g1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc_u0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc_u1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);
  const int32_t ar = tid >> 2;  // 0..127
  const int32_t ac = tid & 3;   // 0..3
  const int32_t ra0 = wm + l16;
  const int32_t ra1 = wm + 16 + l16;
  const int32_t rb = wn + l16;
  const bool full_fast = (tile_m + 64 <= M) && (tile_n_g + 128 <= H) &&
                         ((n_grp & 3) == 0) && ((sc_stride & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x_q4d) | reinterpret_cast<uintptr_t>(x_gsum)) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_sc) & 7u) == 0u);

  auto run_fused_k = [&](auto full_fast_tag) __attribute__((always_inline)) {
    constexpr bool kFast = (sizeof(full_fast_tag) == 1);
    const uint8_t* x_ptr = (tid < 256 && (kFast || tile_m + ar < M))
        ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : nullptr;
    const uint8_t* wg_ptr = (kFast || tile_n_g + ar < H)
        ? (w_q4 + static_cast<size_t>(tile_n_g + ar) * row_bytes + (ac << 4)) : nullptr;
    const uint8_t* wu_ptr = (kFast || tile_n_g + ar < H)
        ? (w_q4 + static_cast<size_t>(tile_n_u + ar) * row_bytes + (ac << 4)) : nullptr;
    const float* xd_ptr = (tid < 64 && (kFast || tile_m + tid < M))
        ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
    const float* xg_ptr = (tid < 64 && (kFast || tile_m + tid < M))
        ? (x_gsum + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
    const uint16_t* wdg_ptr = (tid >= 128 && tid < 256 && (kFast || tile_n_g + (tid - 128) < H))
        ? (w_sc + static_cast<size_t>(tile_n_g + (tid - 128)) * sc_stride) : nullptr;
    const uint16_t* wdu_ptr = (tid >= 256 && tid < 384 && (kFast || tile_n_g + (tid - 256) < H))
        ? (w_sc + static_cast<size_t>(tile_n_u + (tid - 256)) * sc_stride) : nullptr;

    uint4 va0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 vbg = make_uint4(0u, 0u, 0u, 0u);
    uint4 vbu = make_uint4(0u, 0u, 0u, 0u);
    float rxd[4] = {0.f, 0.f, 0.f, 0.f};
    float rxg[4] = {0.f, 0.f, 0.f, 0.f};
    uint16_t rw[4] = {0u, 0u, 0u, 0u};

    auto fetch_ab = [&](int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
      if constexpr (kFast) {
        if (tid < 256) va0 = *reinterpret_cast<const uint4*>(x_ptr + g_off);
        vbg = muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(wg_ptr + g_off));
        vbu = muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(wu_ptr + g_off));
      } else {
        if (tid < 256) va0 = x_ptr ? *reinterpret_cast<const uint4*>(x_ptr + g_off) : make_uint4(0u, 0u, 0u, 0u);
        vbg = wg_ptr ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(wg_ptr + g_off)) : make_uint4(0u, 0u, 0u, 0u);
        vbu = wu_ptr ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(wu_ptr + g_off)) : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto fetch_sc4 = [&](int32_t g0) __attribute__((always_inline)) {
      if (tid < 64) {
        if constexpr (kFast) {
          const float4 d4 = *reinterpret_cast<const float4*>(xd_ptr + g0);
          const float4 g4 = *reinterpret_cast<const float4*>(xg_ptr + g0);
          rxd[0] = d4.x; rxd[1] = d4.y; rxd[2] = d4.z; rxd[3] = d4.w;
          rxg[0] = g4.x; rxg[1] = g4.y; rxg[2] = g4.z; rxg[3] = g4.w;
        } else {
#pragma unroll
          for (int32_t s = 0; s < 4; ++s) {
            const int32_t gs = g0 + s;
            const bool ok = (xd_ptr != nullptr && gs < n_grp);
            rxd[s] = ok ? xd_ptr[gs] : 0.f;
            rxg[s] = ok ? xg_ptr[gs] : 0.f;
          }
        }
      } else if (tid >= 128 && tid < 384) {
        const uint16_t* wp_src = (tid < 256) ? wdg_ptr : wdu_ptr;
        if constexpr (kFast) {
          const uint2 w2 = *reinterpret_cast<const uint2*>(wp_src + g0);
          const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w2);
          rw[0] = wp[0]; rw[1] = wp[1]; rw[2] = wp[2]; rw[3] = wp[3];
        } else {
#pragma unroll
          for (int32_t s = 0; s < 4; ++s) {
            const int32_t gs = g0 + s;
            rw[s] = (wp_src != nullptr && gs < n_grp) ? wp_src[gs] : 0u;
          }
        }
      }
    };

    if (n_grp > 0) {
      fetch_ab(0);
      fetch_sc4(0);
    }
#pragma unroll 1
    for (int32_t g = 0; g < n_grp; ++g) {
      if (tid < 256) smem.ab.sA[ar][ac] = va0;
      smem.ab.sBg[ar][ac] = vbg;
      smem.ab.sBu[ar][ac] = vbu;
      const int32_t sp = g & 3;
      if (tid < 64) {
        smem.ab.sAd[tid] = rxd[sp];
        smem.ab.sAg[tid] = rxg[sp];
      } else if (tid >= 128 && tid < 256) {
        smem.ab.sBdg[tid - 128] = dev_f16_to_f32(rw[sp]);
      } else if (tid >= 256 && tid < 384) {
        smem.ab.sBdu[tid - 256] = dev_f16_to_f32(rw[sp]);
      }
      __syncthreads();

      if (g + 1 < n_grp) {
        fetch_ab(g + 1);
        if (((g + 1) & 3) == 0) fetch_sc4(g + 1);
      }

      i32_vec8_t ig0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ig1 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t iu0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t iu1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int32_t u = 0; u < 4; ++u) {
        const uint4 ua0 = smem.ab.sA[ra0][u];
        const uint4 ua1 = smem.ab.sA[ra1][u];
        const uint4 ubg = smem.ab.sBg[rb][u];
        const uint4 ubu = smem.ab.sBu[rb][u];
        const muse_i32_vec2_t a0_lo = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y)};
        const muse_i32_vec2_t a1_lo = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y)};
        const muse_i32_vec2_t bg_lo = {static_cast<int32_t>(ubg.x), static_cast<int32_t>(ubg.y)};
        const muse_i32_vec2_t bu_lo = {static_cast<int32_t>(ubu.x), static_cast<int32_t>(ubu.y)};
        ig0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_lo, bg_lo, ig0);
        iu0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_lo, bu_lo, iu0);
        ig1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_lo, bg_lo, ig1);
        iu1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_lo, bu_lo, iu1);
        const muse_i32_vec2_t a0_hi = {static_cast<int32_t>(ua0.z), static_cast<int32_t>(ua0.w)};
        const muse_i32_vec2_t a1_hi = {static_cast<int32_t>(ua1.z), static_cast<int32_t>(ua1.w)};
        const muse_i32_vec2_t bg_hi = {static_cast<int32_t>(ubg.z), static_cast<int32_t>(ubg.w)};
        const muse_i32_vec2_t bu_hi = {static_cast<int32_t>(ubu.z), static_cast<int32_t>(ubu.w)};
        ig0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_hi, bg_hi, ig0);
        iu0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a0_hi, bu_hi, iu0);
        ig1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_hi, bg_hi, ig1);
        iu1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a1_hi, bu_hi, iu1);
      }

      const float bdg = smem.ab.sBdg[rb];
      const float bdu = smem.ab.sBdu[rb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t mr0 = wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const int32_t mr1 = mr0 + 16;
        const float ad0 = smem.ab.sAd[mr0], ag0 = smem.ab.sAg[mr0];
        const float ad1 = smem.ab.sAd[mr1], ag1 = smem.ab.sAg[mr1];
        acc_g0[k] = fmaf(ad0 * bdg, static_cast<float>(ig0[k]) + ag0, acc_g0[k]);
        acc_u0[k] = fmaf(ad0 * bdu, static_cast<float>(iu0[k]) + ag0, acc_u0[k]);
        acc_g1[k] = fmaf(ad1 * bdg, static_cast<float>(ig1[k]) + ag1, acc_g1[k]);
        acc_u1[k] = fmaf(ad1 * bdu, static_cast<float>(iu1[k]) + ag1, acc_u1[k]);
      }
      if (g + 1 < n_grp) __syncthreads();
    }
  };
  struct BoolTrue { char _[1]; };
  struct BoolFalse { char _[2]; };
  if (full_fast) run_fused_k(BoolTrue{});
  else run_fused_k(BoolFalse{});

  __syncthreads();
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t mr0 = wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
    smem.sY[mr0][rb] = muse_silu(acc_g0[k]) * acc_u0[k];
    smem.sY[mr0 + 16][rb] = muse_silu(acc_g1[k]) * acc_u1[k];
  }
  __syncthreads();

  const int32_t n_hgrp = H >> 7;
  for (int32_t rr = wave; rr < 64; rr += 16) {
    const int32_t m = tile_m + rr;
    if (m < M) {
      const float4 v = *reinterpret_cast<const float4*>(&smem.sY[rr][lane * 4]);
      const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(H >> 1) +
                           static_cast<size_t>(g_out) * 64u;
      const size_t s_off = static_cast<size_t>(m) * n_hgrp + g_out;
      muse_fwht128_pack_s4_gsum_wave32(
          v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
    }
  }
}

// Shared split-nibble iu4 WMMA step for a pair of N-tiles (zero weight unpack/XOR).
__device__ __forceinline__ void muse_wmma_pair_i8_iu4(
    const uint4& ah,
    const uint4& al,
    const uint4& b0,
    const uint4& b1,
    kps::keel::gpu_compat::i32_vec8_t& zh0,
    kps::keel::gpu_compat::i32_vec8_t& zl0,
    kps::keel::gpu_compat::i32_vec8_t& zh1,
    kps::keel::gpu_compat::i32_vec8_t& zl1) {
  zh0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)},
      muse_i32_vec2_t{static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y)}, zh0);
  zl0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(al.x), static_cast<int32_t>(al.y)},
      muse_i32_vec2_t{static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y)}, zl0);
  zh1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)},
      muse_i32_vec2_t{static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y)}, zh1);
  zl1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(al.x), static_cast<int32_t>(al.y)},
      muse_i32_vec2_t{static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y)}, zl1);
  zh0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(ah.z), static_cast<int32_t>(ah.w)},
      muse_i32_vec2_t{static_cast<int32_t>(b0.z), static_cast<int32_t>(b0.w)}, zh0);
  zl0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(al.z), static_cast<int32_t>(al.w)},
      muse_i32_vec2_t{static_cast<int32_t>(b0.z), static_cast<int32_t>(b0.w)}, zl0);
  zh1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(ah.z), static_cast<int32_t>(ah.w)},
      muse_i32_vec2_t{static_cast<int32_t>(b1.z), static_cast<int32_t>(b1.w)}, zh1);
  zl1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<false, true, false>(
      muse_i32_vec2_t{static_cast<int32_t>(al.z), static_cast<int32_t>(al.w)},
      muse_i32_vec2_t{static_cast<int32_t>(b1.z), static_cast<int32_t>(b1.w)}, zl1);
}

// Fully unrolled combine helper (avoids v_movrels/v_movreld dynamic VGPR indexing).
// ChunkSize=8 batches all scale loads in parallel; ChunkSize=2 bounds peak VGPRs.
template <int32_t ChunkSize>
__device__ __forceinline__ void muse_combine_pair_i8_iu4(
    const float* __restrict__ sAd,
    const float* __restrict__ sAg,
    int32_t mbase,
    int32_t lhi,
    float bd0,
    float bd1,
    const kps::keel::gpu_compat::i32_vec8_t& zh0,
    const kps::keel::gpu_compat::i32_vec8_t& zl0,
    const kps::keel::gpu_compat::i32_vec8_t& zh1,
    const kps::keel::gpu_compat::i32_vec8_t& zl1,
    f32_vec8_t& a0,
    f32_vec8_t& a1) {
#pragma unroll
  for (int32_t k0 = 0; k0 < 8; k0 += ChunkSize) {
#pragma unroll
    for (int32_t dk = 0; dk < ChunkSize; ++dk) {
      const int32_t k = k0 + dk;
      const int32_t mr = mbase + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      const float ad = sAd[mr];
      const float ag = sAg[mr];
      a0[k] = fmaf(ad * bd0, static_cast<float>((zh0[k] << 4) + zl0[k]) + ag, a0[k]);
      a1[k] = fmaf(ad * bd1, static_cast<float>((zh1[k] << 4) + zl1[k]) + ag, a1[k]);
    }
    if constexpr (ChunkSize < 8) {
      if (k0 + ChunkSize < 8) __builtin_amdgcn_sched_barrier(0);
    }
  }
}

// Exact INT8-activation 64x128 Had128S4H75 GEMM via split-nibble iu4 WMMA (V6).
// Block=256 (2x4 waves = 32x32/wave), 21,504 B LDS, <=120 VGPRs (6 WGs/WGP = 3 WGs/CU),
// zero movrel, normal cached global_load_b128 with weight-only register prefetch
// (activations stay hot in L2/MALL), single-rounding FP32 gsum combine, and
// deterministic Split-K via gridDim.z > 1 (zero atomics).
// Grid: ((N + 127) / 128, (M + 63) / 64, k_splits), Block: 256.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12)))
k_muse_had128s4_wmma64x128_i8(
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
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_m >= M || tile_n >= N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

  const int32_t n_grp_tot = K >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t g_chunk = (k_splits > 1)
      ? ((n_grp_tot + k_splits - 1) / k_splits) : n_grp_tot;
  const int32_t g_start = (k_splits > 1) ? min(n_grp_tot, split_id * g_chunk) : 0;
  const int32_t g_end = (k_splits > 1) ? min(n_grp_tot, g_start + g_chunk) : n_grp_tot;

  __shared__ uint4 sAh[64][5];
  __shared__ uint4 sAl[64][5];
  __shared__ uint4 sB[128][5];
  __shared__ float sAd[64];
  __shared__ float sAg[64];
  __shared__ float sBd[128];

  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const size_t w_row_bytes = static_cast<size_t>(K >> 1);
  const size_t x_row_bytes = static_cast<size_t>(K);
  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int32_t rb0 = wn + l16;
  const int32_t rb1 = wn + 16 + l16;

  uint4 vb0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vb1 = make_uint4(0u, 0u, 0u, 0u);
  const bool x_ok = (tile_m + ar < M);
  const bool w0_ok = (tile_n + ar < N);
  const bool w1_ok = (tile_n + 64 + ar < N);
  auto fetch_w = [&](int32_t g) __attribute__((always_inline)) {
    const size_t gw = static_cast<size_t>(g) << 6;
    vb0 = w0_ok
        ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(
              w_q4 + static_cast<size_t>(tile_n + ar) * w_row_bytes +
              gw + (static_cast<size_t>(ac) << 4)))
        : make_uint4(0u, 0u, 0u, 0u);
    vb1 = w1_ok
        ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(
              w_q4 + static_cast<size_t>(tile_n + 64 + ar) * w_row_bytes +
              gw + (static_cast<size_t>(ac) << 4)))
        : make_uint4(0u, 0u, 0u, 0u);
  };

  if (g_start < g_end) fetch_w(g_start);
#pragma unroll 1
  for (int32_t g = g_start; g < g_end; ++g) {
    uint4 vx0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 vx1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_ok) {
      const int8_t* xp = x_q8 + static_cast<size_t>(tile_m + ar) * x_row_bytes +
                         (static_cast<size_t>(g) << 7) + (static_cast<size_t>(ac) << 5);
      vx0 = *reinterpret_cast<const uint4*>(xp);
      vx1 = *reinterpret_cast<const uint4*>(xp + 16u);
    }
    uint2 h0, l0, h1, l1;
    muse_split_i8x16_to_hilo_u2(vx0, h0, l0);
    muse_split_i8x16_to_hilo_u2(vx1, h1, l1);
    sAh[ar][ac] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    sAl[ar][ac] = make_uint4(l0.x, l0.y, l1.x, l1.y);
    sB[ar][ac] = vb0;
    sB[64 + ar][ac] = vb1;
    if (tid < 64) {
      if (tile_m + tid < M) {
        const size_t xso = static_cast<size_t>(tile_m + tid) * n_grp_tot + g;
        sAd[tid] = x_qd[xso];
        sAg[tid] = x_gsum[xso];
      } else {
        sAd[tid] = 0.0f;
        sAg[tid] = 0.0f;
      }
    } else if (tid >= 128) {
      const int32_t nr = tile_n + (tid - 128);
      sBd[tid - 128] = (nr < N)
          ? dev_f16_to_f32(w_sc[static_cast<size_t>(nr) * sc_stride + g])
          : 0.0f;
    }
    __syncthreads();

    if (g + 1 < g_end) fetch_w(g + 1);

    const float bd0 = sBd[rb0];
    const float bd1 = sBd[rb1];
#pragma unroll 1
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t ra = wm + i * 16 + l16;
      i32_vec8_t zh0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t zl0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t zh1 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t zl1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int32_t u = 0; u < 4; ++u) {
        muse_wmma_pair_i8_iu4(
            sAh[ra][u], sAl[ra][u], sB[rb0][u], sB[rb1][u], zh0, zl0, zh1, zl1);
      }
      if (i == 0) {
        muse_combine_pair_i8_iu4<8>(sAd, sAg, wm, lhi, bd0, bd1, zh0, zl0, zh1, zl1, acc00, acc01);
      } else {
        muse_combine_pair_i8_iu4<8>(sAd, sAg, wm + 16, lhi, bd0, bd1, zh0, zl0, zh1, zl1, acc10, acc11);
      }
    }
    if (g + 1 < g_end) __syncthreads();
  }

  float* const y_out = (k_splits > 1)
      ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(M) * static_cast<size_t>(N))
      : y;
  const int32_t eff_add_res = (k_splits > 1) ? 0 : add_res;
  const int32_t n0 = tile_n + rb0;
  const int32_t n1 = tile_n + rb1;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t m0 = tile_m + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
    const int32_t m1 = m0 + 16;
    if (m0 < M) {
      if (n0 < N) { float& dst = y_out[static_cast<size_t>(m0) * N + n0]; dst = eff_add_res ? (dst + acc00[k]) : acc00[k]; }
      if (n1 < N) { float& dst = y_out[static_cast<size_t>(m0) * N + n1]; dst = eff_add_res ? (dst + acc01[k]) : acc01[k]; }
    }
    if (m1 < M) {
      if (n0 < N) { float& dst = y_out[static_cast<size_t>(m1) * N + n0]; dst = eff_add_res ? (dst + acc10[k]) : acc10[k]; }
      if (n1 < N) { float& dst = y_out[static_cast<size_t>(m1) * N + n1]; dst = eff_add_res ? (dst + acc11[k]) : acc11[k]; }
    }
  }
}

// Single-loop shared-sA exact INT8 64x128 fused gate+up+SwiGLU+FWHT-128+s8+gsum (V6).
// Block=256 (2x4 waves = 32x32 gate + 32x32 up per wave), time-muxed sB[128][5] and
// two-half sY[32][128] epilogue unioned into 21,504 B LDS, <=144 VGPRs (5 WGs/WGP =
// 2.5 WGs/CU), zero spills/scratch, zero movrel, normal cached global_load_b128 with
// weight-only register prefetch (W_up overlaps gate WMMA; W_gate(g+1) overlaps up WMMA).
// Callers ensure H * K < 2^32, M * K < 2^32, and 2 * H * sc_stride < 2^32 for 32-bit offsets.
// Grid: (H / 128, (M + 63) / 64, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 10)))
k_muse_had128s4_mlp_gu_swiglu64_i8(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_qd,
    const float* __restrict__ x_gsum,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t M,
    int32_t H,
    int32_t K) {
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t g_out = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tile_n_g = g_out * 128;
  const int32_t tile_n_u = H + tile_n_g;
  if (tile_m >= M || tile_n_g >= H) return;

  const uint32_t n_grp = static_cast<uint32_t>(K >> 7);
  const uint32_t w_row = static_cast<uint32_t>(K >> 1);
  const uint32_t x_row = static_cast<uint32_t>(K);
  const uint32_t gu_off = static_cast<uint32_t>(H) * w_row;

  __shared__ union {
    struct {
      uint4 sAh[64][5];
      uint4 sAl[64][5];
      uint4 sB[128][5];
      float sAd[64];
      float sAg[64];
      float sBd[128];
    } ab;
    float sY[32][128];
  } smem;

  f32_vec8_t ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t ar = tid >> 2;          // 0..63
  const int32_t ac = tid & 3;           // 0..3
  const int32_t rb0 = wn + l16;
  const int32_t rb1 = wn + 16 + l16;

  const uint32_t ar_w_off = static_cast<uint32_t>(tile_n_g + ar) * w_row +
                            (static_cast<uint32_t>(ac) << 4);
  const uint32_t ar_x_off = static_cast<uint32_t>(tile_m + ar) * x_row +
                            (static_cast<uint32_t>(ac) << 5);
  const uint32_t w64_off = 64u * w_row;
  const bool x_ok = (tile_m + ar < M);
  const bool w0_ok = (tile_n_g + ar < H);
  const bool w1_ok = (tile_n_g + 64 + ar < H);

  uint4 vb0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vb1 = make_uint4(0u, 0u, 0u, 0u);
  auto fetch_w = [&](bool is_u, uint32_t g) __attribute__((always_inline)) {
    const uint32_t off = ar_w_off + (g << 6) + (is_u ? gu_off : 0u);
    vb0 = w0_ok ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_q4 + off))
                : make_uint4(0u, 0u, 0u, 0u);
    vb1 = w1_ok ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_q4 + off + w64_off))
                : make_uint4(0u, 0u, 0u, 0u);
  };

  if (n_grp > 0u) fetch_w(false, 0u);
#pragma unroll 1
  for (uint32_t g = 0u; g < n_grp; ++g) {
    uint4 vx0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 vx1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_ok) {
      const int8_t* xp = x_q8 + ar_x_off + (g << 7);
      vx0 = *reinterpret_cast<const uint4*>(xp);
      vx1 = *reinterpret_cast<const uint4*>(xp + 16u);
    }
    uint2 h0, l0, h1, l1;
    muse_split_i8x16_to_hilo_u2(vx0, h0, l0);
    muse_split_i8x16_to_hilo_u2(vx1, h1, l1);
    smem.ab.sAh[ar][ac] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    smem.ab.sAl[ar][ac] = make_uint4(l0.x, l0.y, l1.x, l1.y);
    smem.ab.sB[ar][ac] = vb0;
    smem.ab.sB[64 + ar][ac] = vb1;
    if (tid < 64) {
      if (tile_m + tid < M) {
        const uint32_t xso = static_cast<uint32_t>(tile_m + tid) * n_grp + g;
        smem.ab.sAd[tid] = x_qd[xso];
        smem.ab.sAg[tid] = x_gsum[xso];
      } else {
        smem.ab.sAd[tid] = 0.0f;
        smem.ab.sAg[tid] = 0.0f;
      }
    } else if (tid >= 128) {
      const int32_t nr = tid - 128;
      smem.ab.sBd[nr] = (tile_n_g + nr < H)
          ? dev_f16_to_f32(w_sc[static_cast<uint32_t>(tile_n_g + nr) * static_cast<uint32_t>(sc_stride) + g])
          : 0.0f;
    }
    __syncthreads();

    fetch_w(true, g);
    {
      const float bd0 = smem.ab.sBd[rb0];
      const float bd1 = smem.ab.sBd[rb1];
#pragma unroll 1
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t ra = wm + i * 16 + l16;
        i32_vec8_t zh0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zl0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zh1 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zl1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int32_t u = 0; u < 4; ++u) {
          muse_wmma_pair_i8_iu4(
              smem.ab.sAh[ra][u], smem.ab.sAl[ra][u],
              smem.ab.sB[rb0][u], smem.ab.sB[rb1][u], zh0, zl0, zh1, zl1);
        }
        if (i == 0) {
          muse_combine_pair_i8_iu4<2>(
              smem.ab.sAd, smem.ab.sAg, wm, lhi, bd0, bd1, zh0, zl0, zh1, zl1, ag00, ag01);
        } else {
          muse_combine_pair_i8_iu4<2>(
              smem.ab.sAd, smem.ab.sAg, wm + 16, lhi, bd0, bd1, zh0, zl0, zh1, zl1, ag10, ag11);
        }
      }
    }
    __syncthreads();

    smem.ab.sB[ar][ac] = vb0;
    smem.ab.sB[64 + ar][ac] = vb1;
    if (tid >= 128) {
      const int32_t nr = tid - 128;
      smem.ab.sBd[nr] = (tile_n_g + nr < H)
          ? dev_f16_to_f32(w_sc[static_cast<uint32_t>(tile_n_u + nr) * static_cast<uint32_t>(sc_stride) + g])
          : 0.0f;
    }
    __syncthreads();

    if (g + 1u < n_grp) fetch_w(false, g + 1u);
    {
      const float bd0 = smem.ab.sBd[rb0];
      const float bd1 = smem.ab.sBd[rb1];
#pragma unroll 1
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t ra = wm + i * 16 + l16;
        i32_vec8_t zh0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zl0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zh1 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t zl1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int32_t u = 0; u < 4; ++u) {
          muse_wmma_pair_i8_iu4(
              smem.ab.sAh[ra][u], smem.ab.sAl[ra][u],
              smem.ab.sB[rb0][u], smem.ab.sB[rb1][u], zh0, zl0, zh1, zl1);
        }
        if (i == 0) {
          muse_combine_pair_i8_iu4<2>(
              smem.ab.sAd, smem.ab.sAg, wm, lhi, bd0, bd1, zh0, zl0, zh1, zl1, au00, au01);
        } else {
          muse_combine_pair_i8_iu4<2>(
              smem.ab.sAd, smem.ab.sAg, wm + 16, lhi, bd0, bd1, zh0, zl0, zh1, zl1, au10, au11);
        }
      }
    }
    if (g + 1u < n_grp) __syncthreads();
  }

  const int32_t n_hgrp = H >> 7;
#pragma unroll 1
  for (int32_t mh = 0; mh < 2; ++mh) {
    __syncthreads();
    if ((wave >> 2) == mh) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        smem.sY[r0][rb0] = muse_silu(ag00[k]) * au00[k];
        smem.sY[r0][rb1] = muse_silu(ag01[k]) * au01[k];
        smem.sY[r0 + 16][rb0] = muse_silu(ag10[k]) * au10[k];
        smem.sY[r0 + 16][rb1] = muse_silu(ag11[k]) * au11[k];
      }
    }
    __syncthreads();
    for (int32_t rr = wave; rr < 32; rr += 8) {
      const int32_t m = tile_m + mh * 32 + rr;
      if (m < M) {
        const float4 v = *reinterpret_cast<const float4*>(&smem.sY[rr][lane * 4]);
        const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(H) +
                             static_cast<size_t>(g_out) * 128u;
        const size_t s_off = static_cast<size_t>(m) * n_hgrp + g_out;
        muse_fwht128_pack_s8_gsum_wave32(
            v, lane, out_q8 + q_off, out_d + s_off, out_gsum + s_off);
      }
    }
  }
}
#endif

// Fused TQ4 prefill FA2 (8 waves/WG) + exact FWHT-128 + s4 + FP32 gsum epilogue.
// Eliminates intermediate attn_out/act_f16/act_bf16 DRAM writes/reads and the
// standalone k_muse_quant_x_had128_s4_gsum launch on Had128S4H75 o_proj layers.
extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8_hads4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    float* __restrict__ out_gsum,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float clip,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq4_w8_impl(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t n_heads_v, int32_t lane, int32_t /*d4*/, float4 v) __attribute__((always_inline)) {
        const size_t q_off = static_cast<size_t>(r_abs) * static_cast<size_t>(qdim >> 1) +
                             static_cast<size_t>(qh) * 64u;
        const size_t s_off = static_cast<size_t>(r_abs) * static_cast<size_t>(n_heads_v) +
                             static_cast<size_t>(qh);
        muse_fwht128_pack_s4_gsum_wave32(
            v, lane, clip, out_q4 + q_off, out_d + s_off, out_gsum + s_off);
      });
}

}  // namespace kps::keel::muse_kernels

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
