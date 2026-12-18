// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Milestone 1 MoE Prefill Optimizations for RDNA3.5 (gfx1151):
//   1. <= 24 KiB LDS, 256-thread 128x64 INT4 WMMA kernels for IQ2_S & IQ3_S (w13 & w2)
//      targeting 2-3 WGs/CU, <= 144 VGPRs, zero scratch/spill:
//        - w13 uses intra-warp Wave32 __shfl SOA staging (eliminating 6.4-6.9 KiB
//          staging LDS and keeping total LDS at 21.0-21.5 KiB with 2 barriers/tile).
//        - w2 uses 1-subblock-per-thread decoding and 32 acc VGPRs/lane (20.9 KiB LDS).
//   2. Fused w13 situ_f32 -> blk64 INT4 quant epilogue + blk64 INT4 support in w2
//      (eliminating the 134 MB/layer d_mid_bf16 write/read + blk128 quant pass).
//   3. Coalesced bucket_order uint4 stores in w2 paired with slot_to_bucket variants
//      of k_vellum_moe_reduce_sconv_prefill_u4_bf16 and commit.

#pragma once

#include "kps/keel/vellum_hip_ops.hpp"
#include "kps/keel/vellum_moe_soa.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kps::keel::vellum_moe_prefill_opt {

// ---------------------------------------------------------------------------
// 1. Unified blk64 Symmetric INT4 Layout Helpers & Host Reference
// ---------------------------------------------------------------------------
// Layout for [R, K] (K % 64 == 0, nblk64 = K >> 6):
//   [0 .. R * nblk64 * 32)               : packed signed INT4 nibbles (2 x uint4 / blk64)
//   [R * nblk64 * 32 .. R * nblk64 * 36) : FP32 per-64-element least-squares scales

[[nodiscard]] constexpr size_t tq4_blk64_q_bytes(int32_t rows, int32_t cols) noexcept {
  return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6) * 32u;
}

[[nodiscard]] constexpr size_t tq4_blk64_total_bytes(int32_t rows, int32_t cols) noexcept {
  return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 6) * 36u;
}

inline bool host_i4_blk64_quant_f32(
    const float* src,
    uint8_t* dst_i4,
    int32_t R,
    int32_t K) noexcept {
  if (!src || !dst_i4 || R < 0 || K <= 0 || (K & 63) != 0) return false;
  const int32_t nblk64 = K >> 6;
  float* dst_sc = reinterpret_cast<float*>(dst_i4 + tq4_blk64_q_bytes(R, K));
  for (int32_t r = 0; r < R; ++r) {
    const float* row = src + static_cast<size_t>(r) * static_cast<size_t>(K);
    for (int32_t blk = 0; blk < nblk64; ++blk) {
      const float* xb = row + static_cast<size_t>(blk) * 64u;
      float mx = 0.0f;
      for (int32_t i = 0; i < 64; ++i) {
        mx = std::max(mx, std::fabs(xb[i]));
      }
      const float inv = (mx > 1e-30f) ? (7.0f / mx) : 0.0f;
      int32_t q[64];
      float xq = 0.0f;
      float qq = 0.0f;
      for (int32_t i = 0; i < 64; ++i) {
        const float scaled = std::max(-7.0f, std::min(7.0f, xb[i] * inv));
        const int32_t qi = static_cast<int32_t>(std::lrintf(scaled));
        q[i] = qi;
        const float fq = static_cast<float>(qi);
        xq += xb[i] * fq;
        qq += fq * fq;
      }
      const size_t blk_idx = static_cast<size_t>(r) * static_cast<size_t>(nblk64) +
                             static_cast<size_t>(blk);
      uint8_t* q_out = dst_i4 + blk_idx * 32u;
      for (int32_t j = 0; j < 32; ++j) {
        q_out[j] = static_cast<uint8_t>(
            (static_cast<uint32_t>(q[2 * j]) & 0xfu) |
            ((static_cast<uint32_t>(q[2 * j + 1]) & 0xfu) << 4u));
      }
      dst_sc[blk_idx] = (qq > 0.0f) ? (xq / qq) : 0.0f;
    }
  }
  return true;
}

inline bool host_i4_blk64_dequant_f32(
    const uint8_t* src_i4,
    float* dst,
    int32_t R,
    int32_t K) noexcept {
  if (!src_i4 || !dst || R < 0 || K <= 0 || (K & 63) != 0) return false;
  const int32_t nblk64 = K >> 6;
  const float* src_sc = reinterpret_cast<const float*>(src_i4 + tq4_blk64_q_bytes(R, K));
  auto sign_ext4 = [](uint32_t nib) noexcept -> float {
    const int32_t v = static_cast<int32_t>(nib & 0xfu);
    return static_cast<float>((v >= 8) ? (v - 16) : v);
  };
  for (int32_t r = 0; r < R; ++r) {
    float* row = dst + static_cast<size_t>(r) * static_cast<size_t>(K);
    for (int32_t blk = 0; blk < nblk64; ++blk) {
      const size_t blk_idx = static_cast<size_t>(r) * static_cast<size_t>(nblk64) +
                             static_cast<size_t>(blk);
      const uint8_t* q_in = src_i4 + blk_idx * 32u;
      const float sc = src_sc[blk_idx];
      float* xb = row + static_cast<size_t>(blk) * 64u;
      for (int32_t j = 0; j < 32; ++j) {
        const uint8_t packed = q_in[j];
        xb[2 * j] = sign_ext4(packed & 0xfu) * sc;
        xb[2 * j + 1] = sign_ext4(packed >> 4u) * sc;
      }
    }
  }
  return true;
}

// Host reference verifying fused w13 SiTU -> blk64 INT4 -> w2 (bucket_order) ->
// ShortConv4 + weighted reduction (slot_to_bucket).
inline bool host_moe_w13_blk64_w2_bucket_sconv_reduce(
    const hip_gemm_moe::MixAExpertLayerView& layer,
    const float* X,
    const float* topk_weights,
    const hip_gemm_moe::ExpertBucketPlan& plan,
    const int32_t* slot_to_bucket,
    const float* post_ffn_conv,
    const float* hist3_f32,  // [3, D] or nullptr (zeros)
    float* y_inout) noexcept {
  const int32_t M = plan.n_tokens;
  const int32_t D = layer.hidden;
  const int32_t inter = layer.logical_inter;
  const int32_t dn_cols = layer.stored_dn_inter;
  const int32_t top_k = layer.top_k;
  if (!layer.gu_base || !layer.dn_base || !X || !topk_weights || !slot_to_bucket || !y_inout) {
    return false;
  }
  if (D <= 0 || inter <= 0 || (inter & 63) != 0 || dn_cols < inter) return false;

  const size_t gu_row_b = quant_row_bytes(layer.gu_fmt, static_cast<size_t>(D));
  const size_t dn_row_b = quant_row_bytes(layer.dn_fmt, static_cast<size_t>(dn_cols));
  if (gu_row_b == 0 || dn_row_b == 0) return false;

  const int32_t total_slots = M * top_k;
  std::vector<float> mid_situ(static_cast<size_t>(total_slots) * static_cast<size_t>(inter), 0.0f);
  std::vector<uint8_t> mid_i4(tq4_blk64_total_bytes(total_slots, inter), 0u);
  std::vector<float> mid_deq(static_cast<size_t>(total_slots) * static_cast<size_t>(inter), 0.0f);
  std::vector<uint16_t> bucket_out_bf16(static_cast<size_t>(total_slots) * static_cast<size_t>(D), 0u);

  std::vector<float> wg_row(static_cast<size_t>(D));
  std::vector<float> wu_row(static_cast<size_t>(D));
  std::vector<float> wd_row(static_cast<size_t>(dn_cols));

  for (const auto& tk : plan.tiles) {
    const int32_t e = tk.expert_id;
    const uint8_t* gu_exp = layer.gu_base + static_cast<size_t>(e) * layer.gu_expert_stride;
    for (int32_t i = 0; i < inter; ++i) {
      const size_t g_idx = layer.interleaved_gu ? static_cast<size_t>(2 * i) : static_cast<size_t>(i);
      const size_t u_idx = layer.interleaved_gu ? static_cast<size_t>(2 * i + 1)
                                                : static_cast<size_t>(inter + i);
      if (!hip_gemm_moe::host_decode_quant_row(
              layer.gu_fmt, gu_exp + g_idx * gu_row_b, wg_row.data(), static_cast<size_t>(D),
              layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb) ||
          !hip_gemm_moe::host_decode_quant_row(
              layer.gu_fmt, gu_exp + u_idx * gu_row_b, wu_row.data(), static_cast<size_t>(D),
              layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb)) {
        return false;
      }
      for (int32_t t = 0; t < tk.count; ++t) {
        const int32_t bkt = tk.bucket_start + t;
        const int32_t m = plan.bucket_token[static_cast<size_t>(bkt)];
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
        float g = 0.0f;
        float u = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
          g += wg_row[static_cast<size_t>(d)] * xm[d];
          u += wu_row[static_cast<size_t>(d)] * xm[d];
        }
        mid_situ[static_cast<size_t>(bkt) * static_cast<size_t>(inter) + static_cast<size_t>(i)] =
            hip_gemm_moe::situ_f32(g, u, layer.situ_beta, layer.situ_linear_beta);
      }
    }
  }

  if (!host_i4_blk64_quant_f32(mid_situ.data(), mid_i4.data(), total_slots, inter)) return false;
  if (!host_i4_blk64_dequant_f32(mid_i4.data(), mid_deq.data(), total_slots, inter)) return false;

  for (const auto& tk : plan.tiles) {
    const int32_t e = tk.expert_id;
    const uint8_t* dn_exp = layer.dn_base + static_cast<size_t>(e) * layer.dn_expert_stride;
    for (int32_t d = 0; d < D; ++d) {
      if (!hip_gemm_moe::host_decode_quant_row(
              layer.dn_fmt, dn_exp + static_cast<size_t>(d) * dn_row_b, wd_row.data(),
              static_cast<size_t>(dn_cols), layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb)) {
        return false;
      }
      for (int32_t t = 0; t < tk.count; ++t) {
        const int32_t bkt = tk.bucket_start + t;
        const float* mt = mid_deq.data() + static_cast<size_t>(bkt) * static_cast<size_t>(inter);
        float acc = 0.0f;
        for (int32_t i = 0; i < inter; ++i) {
          acc += wd_row[static_cast<size_t>(i)] * mt[i];
        }
        bucket_out_bf16[static_cast<size_t>(bkt) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
            quant::f32_to_bf16(acc);
      }
    }
  }

  std::vector<float> reduced(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t d = 0; d < D; ++d) {
      float sum = 0.0f;
      for (int32_t k = 0; k < top_k; ++k) {
        const int32_t slot = m * top_k + k;
        const int32_t bkt = slot_to_bucket[slot];
        const float v = quant::bf16_to_f32(
            bucket_out_bf16[static_cast<size_t>(bkt) * static_cast<size_t>(D) + static_cast<size_t>(d)]);
        sum = std::fma(topk_weights[slot], v, sum);
      }
      reduced[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(d)] = sum;
    }
  }

  constexpr float kInvNorm = 0.4472135955f;
  for (int32_t m = 0; m < M; ++m) {
    auto tap = [&](int32_t row, int32_t d) -> float {
      if (row < 0) {
        return hist3_f32 ? hist3_f32[static_cast<size_t>(row + 3) * static_cast<size_t>(D) +
                                     static_cast<size_t>(d)]
                         : 0.0f;
      }
      return reduced[static_cast<size_t>(row) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    };
    for (int32_t d = 0; d < D; ++d) {
      const float x0 = tap(m - 3, d);
      const float x1 = tap(m - 2, d);
      const float x2 = tap(m - 1, d);
      const float x3 = tap(m, d);
      const float* w4 = post_ffn_conv ? (post_ffn_conv + static_cast<size_t>(d) * 4u) : nullptr;
      const float scv = w4 ? ((w4[0] * x0 + w4[1] * x1 + w4[2] * x2 + w4[3] * x3 + x3) * kInvNorm)
                           : x3;
      y_inout[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(d)] += scv;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. AMD ROCm/HIP RDNA3.5 (gfx1151) Prefill MoE Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using f32_vec8_t = hip_gemm_moe::hip_kernels::f32_vec8_t;

// Wave32 blk64 symmetric INT4 [-7..+7] quantizer with least-squares scale.
// Each lane holds 2 contiguous elements: x[2*lane], x[2*lane + 1].
__device__ __forceinline__ void dev_i4_blk64_quant_wave32(
    float2 v,
    uint8_t& out_u8,
    float& out_scale) noexcept {
  float mx = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor(mx, off, 32));
  }
  const float inv = (mx > 1e-30f) ? (7.0f / mx) : 0.0f;
  const int32_t q0 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.x * inv)));
  const int32_t q1 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.y * inv)));
  const float f0 = static_cast<float>(q0);
  const float f1 = static_cast<float>(q1);
  float xq = fmaf(v.x, f0, v.y * f1);
  float qq = fmaf(f0, f0, f1 * f1);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    xq += __shfl_xor(xq, off, 32);
    qq += __shfl_xor(qq, off, 32);
  }
  out_u8 = static_cast<uint8_t>(
      (static_cast<uint32_t>(q0) & 0xfu) |
      ((static_cast<uint32_t>(q1) & 0xfu) << 4u));
  out_scale = (qq > 0.0f) ? (xq / qq) : 0.0f;
}

// Shared W13 128x64 INT4 WMMA K=128 inner step (gate + up).
__device__ __forceinline__ void dev_w13_128x64_wmma_step(
    const uint4 sX[128][4],
    const uint4 sWg[64][4],
    const uint4 sWu[64][4],
    const float sSx[128],
    const float sSwg[64],
    const float sSwu[64],
    int32_t cnt,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    f32_vec8_t acc_g[4],
    f32_vec8_t acc_u[4]) noexcept {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
  if (wm >= cnt) return;
#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const float swg0 = sSwg[wn + t4];
  const float swg1 = sSwg[wn + t4 + 1];
  const float swg2 = sSwg[wn + t4 + 8];
  const float swg3 = sSwg[wn + t4 + 9];
  const float swu0 = sSwu[wn + t4];
  const float swu1 = sSwu[wn + t4 + 1];
  const float swu2 = sSwu[wn + t4 + 8];
  const float swu3 = sSwu[wn + t4 + 9];
#else
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;
  const float swg = sSwg[wn + col16];
  const float swu = sSwu[wn + col16];
  const int32_t rb = wn + row16;
#endif

  auto do_im = [&](int32_t im, f32_vec8_t& cg, f32_vec8_t& cu) __attribute__((always_inline)) {
    if (wm + im * 16 >= cnt) return;
    i32_vec8_t tg = {}, tu = {};
#if !defined(__CUDACC__)
    const int32_t ra = wm + im * 16 + row16;
#endif
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
      uint32_t a0, a1, bgl, bgh, bul, buh;
      ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
      ld_ampere_i4_b_swiz4(sWg, wn, q, lane, bgl, bgh);
      ld_ampere_i4_b_swiz4(sWu, wn, q, lane, bul, buh);
      ampere_mma_s4_16x16x32_acc(a0, a1, bgl, bgh, tg);
      ampere_mma_s4_16x16x32_acc(a0, a1, bul, buh, tu);
#else
      const int32_t sq = q ^ sw_r;
      const uint4 aq = sX[ra][sq];
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sWg[rb][sq], tg);
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sWu[rb][sq], tu);
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
#if defined(__CUDACC__)
    const float sx_lo = sSx[wm + im * 16 + gid];
    const float sx_hi = sSx[wm + im * 16 + gid + 8];
    ampere_i4_scale_acc(tg, sx_lo, sx_hi, swg0, swg1, swg2, swg3, cg);
    ampere_i4_scale_acc(tu, sx_lo, sx_hi, swu0, swu1, swu2, swu3, cu);
#else
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float sx = sSx[wm + im * 16 + i * 2 + half];
      cg[i] = fmaf(sx * swg, static_cast<float>(tg[i]), cg[i]);
      cu[i] = fmaf(sx * swu, static_cast<float>(tu[i]), cu[i]);
    }
#endif
  };
  do_im(0, acc_g[0], acc_u[0]);
  do_im(1, acc_g[1], acc_u[1]);
  do_im(2, acc_g[2], acc_u[2]);
  do_im(3, acc_g[3], acc_u[3]);
#else
  (void)sX; (void)sWg; (void)sWu; (void)sSx; (void)sSwg; (void)sSwu;
  (void)cnt; (void)wm; (void)wn; (void)lane; (void)acc_g; (void)acc_u;
#endif
}

// Shared W2 128x64 INT4 WMMA K=128 inner step (supports both blk128 and blk64 scales).
template <bool kBlk64>
__device__ __forceinline__ void dev_w2_128x64_wmma_step(
    const uint4 sX[128][4],
    const uint4 sW[64][4],
    const float2 sSx2[128],
    const float sSw[64],
    int32_t cnt,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    f32_vec8_t acc[4]) noexcept {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
  if (wm >= cnt) return;
#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const float sw0 = sSw[wn + t4];
  const float sw1 = sSw[wn + t4 + 1];
  const float sw2 = sSw[wn + t4 + 8];
  const float sw3 = sSw[wn + t4 + 9];
#else
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;
  const float sw = sSw[wn + col16];
  const int32_t rb = wn + row16;
#endif

  auto do_im = [&](int32_t im, f32_vec8_t& c) __attribute__((always_inline)) {
    if (wm + im * 16 >= cnt) return;
#if !defined(__CUDACC__)
    const int32_t ra = wm + im * 16 + row16;
#endif
    if constexpr (kBlk64) {
      {
        i32_vec8_t t0 = {};
#pragma unroll 1
        for (int32_t q = 0; q < 2; ++q) {
#if defined(__CUDACC__)
          uint32_t a0, a1, bl, bh;
          ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
          ld_ampere_i4_b_swiz4(sW, wn, q, lane, bl, bh);
          ampere_mma_s4_16x16x32_acc(a0, a1, bl, bh, t0);
#else
          const int32_t sq = q ^ sw_r;
          kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, sX[ra][sq], true, sW[rb][sq], t0);
          __builtin_amdgcn_sched_barrier(0);
#endif
        }
#if defined(__CUDACC__)
        const float sx0_lo = sSx2[wm + im * 16 + gid].x;
        const float sx0_hi = sSx2[wm + im * 16 + gid + 8].x;
        ampere_i4_scale_acc(t0, sx0_lo, sx0_hi, sw0, sw1, sw2, sw3, c);
#else
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx0 = sSx2[wm + im * 16 + i * 2 + half].x;
          c[i] = fmaf(sx0 * sw, static_cast<float>(t0[i]), c[i]);
        }
#endif
      }
      {
        i32_vec8_t t1 = {};
#pragma unroll 1
        for (int32_t q = 2; q < 4; ++q) {
#if defined(__CUDACC__)
          uint32_t a0, a1, bl, bh;
          ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
          ld_ampere_i4_b_swiz4(sW, wn, q, lane, bl, bh);
          ampere_mma_s4_16x16x32_acc(a0, a1, bl, bh, t1);
#else
          const int32_t sq = q ^ sw_r;
          kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, sX[ra][sq], true, sW[rb][sq], t1);
          __builtin_amdgcn_sched_barrier(0);
#endif
        }
#if defined(__CUDACC__)
        const float sx1_lo = sSx2[wm + im * 16 + gid].y;
        const float sx1_hi = sSx2[wm + im * 16 + gid + 8].y;
        ampere_i4_scale_acc(t1, sx1_lo, sx1_hi, sw0, sw1, sw2, sw3, c);
#else
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx1 = sSx2[wm + im * 16 + i * 2 + half].y;
          c[i] = fmaf(sx1 * sw, static_cast<float>(t1[i]), c[i]);
        }
#endif
      }
    } else {
      i32_vec8_t t0 = {};
#pragma unroll 1
      for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
        uint32_t a0, a1, bl, bh;
        ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
        ld_ampere_i4_b_swiz4(sW, wn, q, lane, bl, bh);
        ampere_mma_s4_16x16x32_acc(a0, a1, bl, bh, t0);
#else
        const int32_t sq = q ^ sw_r;
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, sX[ra][sq], true, sW[rb][sq], t0);
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#if defined(__CUDACC__)
      const float sx_lo = sSx2[wm + im * 16 + gid].x;
      const float sx_hi = sSx2[wm + im * 16 + gid + 8].x;
      ampere_i4_scale_acc(t0, sx_lo, sx_hi, sw0, sw1, sw2, sw3, c);
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float sx = sSx2[wm + im * 16 + i * 2 + half].x;
        c[i] = fmaf(sx * sw, static_cast<float>(t0[i]), c[i]);
      }
#endif
    }
  };
  do_im(0, acc[0]);
  do_im(1, acc[1]);
  do_im(2, acc[2]);
  do_im(3, acc[3]);
#else
  (void)sX; (void)sW; (void)sSx2; (void)sSw; (void)cnt;
  (void)wm; (void)wn; (void)lane; (void)acc;
#endif
}

// Shared W13 epilogue helper: writes either blk64 INT4 (quantized via shared s_epi[64][64])
// or BF16 directly from registers.
template <bool kFusedTq4Blk64>
__device__ __forceinline__ void dev_w13_128x64_emit_epilogue(
    const f32_vec8_t acc_g[4],
    const f32_vec8_t acc_u[4],
    float s_epi[64][64],
    void* __restrict__ mid_out_ptr,
    int32_t bucket_start,
    int32_t cnt,
    int32_t total_slots,
    int32_t logical_inter,
    int32_t tile_n,
    int32_t tid,
    float situ_beta,
    float situ_lb) noexcept {
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;

  if constexpr (kFusedTq4Blk64) {
    uint8_t* mid_out_u8 = static_cast<uint8_t*>(mid_out_ptr);
    const int32_t nblk64 = logical_inter >> 6;
    const int32_t blk64_idx = tile_n >> 6;
    float* dst_sc = reinterpret_cast<float*>(
        mid_out_u8 + tq4_blk64_q_bytes(total_slots, logical_inter));
    const int32_t s_r_base = (wave >> 2) * 32;

#pragma unroll
    for (int32_t im_half = 0; im_half < 2; ++im_half) {
      if (wm < cnt) {
#pragma unroll
        for (int32_t lim = 0; lim < 2; ++lim) {
          const int32_t im = (im_half << 1) | lim;
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
            const int32_t dr = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
            const int32_t dc = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
            const int32_t tm = wm + im * 16 + dr;
            if (tm < cnt) {
              const float v = (tile_n + wn + dc < logical_inter)
                                  ? hip_gemm_moe::situ_f32(
                                        acc_g[im][i], acc_u[im][i], situ_beta, situ_lb)
                                  : 0.0f;
              s_epi[s_r_base + lim * 16 + dr][wn + dc] = v;
            }
#else
            const int32_t tm = wm + im * 16 + i * 2 + half;
            if (tm < cnt) {
              const float v = (tile_n + wn + col16 < logical_inter)
                                  ? hip_gemm_moe::situ_f32(
                                        acc_g[im][i], acc_u[im][i], situ_beta, situ_lb)
                                  : 0.0f;
              s_epi[s_r_base + lim * 16 + i * 2 + half][wn + col16] = v;
            }
#endif
          }
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();

      const int32_t w_m_hi = wave >> 2;
      const int32_t w_sub = wave & 3;
#pragma unroll
      for (int32_t p = 0; p < 8; ++p) {
        const int32_t s_r = w_m_hi * 32 + w_sub * 8 + p;
        const int32_t gm = (w_m_hi << 6) + (im_half << 5) + (w_sub << 3) + p;
        if (gm < cnt) {
          const float2 v2 = *reinterpret_cast<const float2*>(&s_epi[s_r][lane * 2]);
          uint8_t q8 = 0u;
          float sc = 0.0f;
          dev_i4_blk64_quant_wave32(v2, q8, sc);
          const uint32_t q_u32 =
              static_cast<uint32_t>(q8) |
              (__shfl_down(static_cast<uint32_t>(q8), 1, 32) << 8u) |
              (__shfl_down(static_cast<uint32_t>(q8), 2, 32) << 16u) |
              (__shfl_down(static_cast<uint32_t>(q8), 3, 32) << 24u);
          const uint32_t q1 = __shfl_down(q_u32, 4, 32);
          const uint32_t q2 = __shfl_down(q_u32, 8, 32);
          const uint32_t q3 = __shfl_down(q_u32, 12, 32);
          const size_t blk_idx =
              static_cast<size_t>(bucket_start + gm) * static_cast<size_t>(nblk64) +
              static_cast<size_t>(blk64_idx);
          if ((lane & 15) == 0) {
            reinterpret_cast<uint4*>(mid_out_u8 + blk_idx * 32u)[lane >> 4] =
                make_uint4(q_u32, q1, q2, q3);
          }
          if (lane == 0) {
            dst_sc[blk_idx] = sc;
          }
        }
      }
      if (im_half == 0) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  } else {
    (void)s_epi;
    (void)total_slots;
    if (wm >= cnt) return;
    uint16_t* mid_out_bf16 = static_cast<uint16_t*>(mid_out_ptr);
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(bucket_start + tm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
#else
    const int32_t gn = tile_n + wn + col16;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(bucket_start + tm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
          }
        }
      }
    }
#endif
  }
}

// Shared W2 128x64 epilogue helper: coalesced uint4 bucket_order stores OR bucket_slot stores.
template <bool kBucketOrder>
__device__ __forceinline__ void dev_w2_128x64_emit_epilogue(
    const f32_vec8_t acc[4],
    uint16_t s_out[64][64 + 8],
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t bucket_start,
    int32_t cnt,
    int32_t D,
    int32_t tile_n,
    int32_t tid) noexcept {
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;

  if constexpr (kBucketOrder) {
    (void)bucket_slot;
    const int32_t s_r_base = (wave >> 2) * 32;
    const int32_t r_out = tid >> 3;
    const int32_t col8 = (tid & 7) << 3;
    const int32_t gn = tile_n + col8;

#pragma unroll
    for (int32_t im_half = 0; im_half < 2; ++im_half) {
      if (wm < cnt) {
#pragma unroll
        for (int32_t lim = 0; lim < 2; ++lim) {
          const int32_t im = (im_half << 1) | lim;
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
            const int32_t dr = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
            const int32_t dc = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
            const int32_t tm = wm + im * 16 + dr;
            if (tm < cnt) {
              s_out[s_r_base + lim * 16 + dr][wn + dc] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][i]);
            }
#else
            const int32_t tm = wm + im * 16 + i * 2 + half;
            if (tm < cnt) {
              s_out[s_r_base + lim * 16 + i * 2 + half][wn + col16] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][i]);
            }
#endif
          }
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll
      for (int32_t p = 0; p < 2; ++p) {
        const int32_t s_r = r_out + p * 32;
        const int32_t gm = p * 64 + im_half * 32 + r_out;
        if (gm < cnt && gn < D) {
          uint16_t* dst = slot_out_bf16 +
                          static_cast<size_t>(bucket_start + gm) * static_cast<size_t>(D) +
                          static_cast<size_t>(gn);
          if (gn + 8 <= D) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&s_out[s_r][col8]);
          } else {
            for (int32_t j = 0; j < 8 && (gn + j) < D; ++j) {
              dst[j] = s_out[s_r][col8 + j];
            }
          }
        }
      }
      if (im_half == 0) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  } else {
    (void)s_out;
    if (wm >= cnt) return;
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < cnt && gn < D) {
          const int32_t slot = bucket_slot[bucket_start + gm];
          slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) +
                        static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][i]);
        }
      }
    }
#else
    const int32_t gn = tile_n + wn + col16;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half;
          if (gm < cnt) {
            const int32_t slot = bucket_slot[bucket_start + gm];
            slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) +
                          static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][i]);
          }
        }
      }
    }
#endif
  }
}

// ---------------------------------------------------------------------------
// 2A. 128x64 (256t, <= 24 KiB LDS) Direct E8-Lattice W13 IQ2_S Prefill
//     Uses intra-warp Wave32 __shfl SOA staging (0 B staging LDS, 2 barriers/tile)
// ---------------------------------------------------------------------------
template <bool kFusedTq4Blk64>
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma128x64(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb,
    void* __restrict__ mid_out_ptr,
    int32_t M_tokens,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 16,384 + 1,024 + 4,096 + 32 + 512 = 22,048 B (21.53 KiB <= 24 KiB -> 2 WGs/CU).
  __shared__ union {
    struct {
      alignas(16) uint4 sX[128][4];
      alignas(16) uint4 sWg[64][4];
      alignas(16) uint4 sWu[64][4];
    } tile;
    alignas(16) float s_epi[64][64];
  } lds_u;
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq2SW13SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t g_in_wave = lane >> 3;
  const int32_t sub_u4 = lane & 7;
  const int32_t base_lane = g_in_wave << 3;
  const int32_t rg_glob = (tile_n >> 1) + (wave << 2) + g_in_wave;
  const bool rg_valid = ((rg_glob << 1) < logical_inter);

  const int32_t is_up = sub_u4 >> 2;
  const int32_t row_in_grp = (sub_u4 >> 1) & 1;
  const int32_t w_sub = sub_u4 & 1;
  const int32_t w_sr = (row_in_grp << 1) | is_up;
  const int32_t w_r = (wave << 3) + (g_in_wave << 1) + row_in_grp;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  uint4 cur_qsg = z4;
  uint2 cur_meta = make_uint2(0u, 0u);
  uint2 cur_d = make_uint2(0u, 0u);

  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb);
      const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
      cur_qsg = reinterpret_cast<const uint4*>(blk320)[sub_u4];
      cur_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
      if (sub_u4 == 0) cur_d = d_slab_u2[rgb];
    }
  }

  const bool w_hi_row = (w_sr >= 2);
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0) {
      const uint32_t dx = __shfl(cur_d.x, base_lane, 32);
      const uint32_t dy = __shfl(cur_d.y, base_lane, 32);
      const uint32_t d_pair = w_hi_row ? dy : dx;
      const uint32_t d16 = (w_sr & 1) ? (d_pair >> 16u) : (d_pair & 0xffffu);
      d_reg = w_valid ? hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16))
                      : 0.0f;
    }

    lds_u.tile.sX[xr0][x_swz] = pf_x0;
    lds_u.tile.sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    {
      uint32_t qw_a = 0u, qw_b = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const int32_t src_lane = base_lane + ib_base + s;
        const uint32_t mx = __shfl(cur_meta.x, src_lane, 32);
        const uint32_t my = __shfl(cur_meta.y, src_lane, 32);
        const uint32_t m_pair = w_hi_row ? my : mx;
        const uint32_t qws = (w_sr & 1) ? (m_pair >> 16u) : (m_pair & 0xffffu);
        if (s == (w_sub << 1)) qw_a = qws;
        if (s == ((w_sub << 1) | 1)) qw_b = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        const float sw128 =
            w_valid ? (d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale)
                    : 0.0f;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_ls << 4u;
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      auto emit_sub = [&](int32_t s, uint32_t qws) __attribute__((always_inline)) {
        const int32_t u4_0 = s << 1;
        const uint32_t q0x = __shfl(cur_qsg.x, base_lane + u4_0, 32);
        const uint32_t q0y = __shfl(cur_qsg.y, base_lane + u4_0, 32);
        const uint32_t q0z = __shfl(cur_qsg.z, base_lane + u4_0, 32);
        const uint32_t q0w = __shfl(cur_qsg.w, base_lane + u4_0, 32);
        const uint32_t q1x = __shfl(cur_qsg.x, base_lane + (u4_0 | 1), 32);
        const uint32_t q1y = __shfl(cur_qsg.y, base_lane + (u4_0 | 1), 32);
        const uint32_t q1z = __shfl(cur_qsg.z, base_lane + (u4_0 | 1), 32);
        const uint32_t q1w = __shfl(cur_qsg.w, base_lane + (u4_0 | 1), 32);
        const uint32_t p0a_pair = w_hi_row ? q0y : q0x;
        const uint32_t p0b_pair = w_hi_row ? q0w : q0z;
        const uint32_t p1a_pair = w_hi_row ? q1y : q1x;
        const uint32_t p1b_pair = w_hi_row ? q1w : q1z;
        uint4 out_w = z4;
        if (w_valid) {
          const uint32_t qh = qws & 0xffu;
          const uint32_t sc = (qws >> 8u) & 0xffu;
          const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
          const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
          const uint32_t p0a = (w_sr & 1) ? (p0a_pair >> 16u) : (p0a_pair & 0xffffu);
          const uint32_t p0b = (w_sr & 1) ? (p0b_pair >> 16u) : (p0b_pair & 0xffffu);
          const uint32_t p1a = (w_sr & 1) ? (p1a_pair >> 16u) : (p1a_pair & 0xffffu);
          const uint32_t p1b = (w_sr & 1) ? (p1b_pair >> 16u) : (p1b_pair & 0xffffu);
          out_w = make_uint4(
              dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla),
              dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla),
              dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb),
              dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb));
        }
        const int32_t w_swz = s ^ (w_r & 3);
        if (is_up) lds_u.tile.sWu[w_r][w_swz] = out_w;
        else lds_u.tile.sWg[w_r][w_swz] = out_w;
      };
      emit_sub(w_sub << 1, qw_a);
      emit_sub((w_sub << 1) | 1, qw_b);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        cur_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          cur_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) cur_d = d_slab_u2[rgb];
        }
      }
    }

    dev_w13_128x64_wmma_step(
        lds_u.tile.sX, lds_u.tile.sWg, lds_u.tile.sWu, sSx, sSwg, sSwu,
        cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }

  if constexpr (kFusedTq4Blk64) {
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
  dev_w13_128x64_emit_epilogue<kFusedTq4Blk64>(
      acc_g, acc_u, lds_u.s_epi, mid_out_ptr, tk.bucket_start, cnt, total_slots,
      logical_inter, tile_n, tid, situ_beta, situ_lb);
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq2s_cb; (void)mid_out_ptr; (void)M_tokens; (void)total_slots; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// ---------------------------------------------------------------------------
// 2B. 128x64 (256t, <= 24 KiB LDS) Direct D4 Odd-Lattice W13 IQ3_S Prefill
//     Uses intra-warp Wave32 __shfl SOA staging (0 B staging LDS, 2 barriers/tile)
// ---------------------------------------------------------------------------
template <bool kFusedTq4Blk64>
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma128x64(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb,
    void* __restrict__ mid_out_ptr,
    int32_t M_tokens,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 16,384 + 1,024 + 4,096 + 32 = 21,536 B (21.03 KiB <= 21,845 B <= 24 KiB).
  __shared__ union {
    struct {
      alignas(16) uint4 sX[128][4];
      alignas(16) uint4 sWg[64][4];
      alignas(16) uint4 sWu[64][4];
    } tile;
    alignas(16) float s_epi[64][64];
  } lds_u;
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t g_in_wave = lane >> 3;
  const int32_t sub_u4 = lane & 7;
  const int32_t base_lane = g_in_wave << 3;
  const int32_t rg_glob = (tile_n >> 1) + (wave << 2) + g_in_wave;
  const bool rg_valid = ((rg_glob << 1) < logical_inter);

  const int32_t is_up = sub_u4 >> 2;
  const int32_t row_in_grp = (sub_u4 >> 1) & 1;
  const int32_t w_sub = sub_u4 & 1;
  const int32_t w_sr = (row_in_grp << 1) | is_up;
  const int32_t w_r = (wave << 3) + (g_in_wave << 1) + row_in_grp;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  uint4 cur_qs = z4;
  uint4 cur_aux = z4;

  auto prefetch_iq3s = [&](int32_t b_idx) __attribute__((always_inline)) {
    if (!rg_valid) {
      cur_qs = z4;
      if (sub_u4 < 4) cur_aux = z4;
      else cur_aux.x = 0u;
      return;
    }
    const int32_t sb = b_idx >> 1;
    const int32_t hb = b_idx & 1;
    const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb);
    const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
    cur_qs = reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb) * 128u)[sub_u4];
    if (sub_u4 < 4) {
      cur_aux = reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb) * 64u)[sub_u4];
    } else {
      const int32_t s_i = sub_u4 - 4;
      cur_aux.x = reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb) * 16u)[s_i];
      if (hb == 0) {
        cur_aux.y = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
        if (s_i == 2) {
          const uint2 dv = d_slab_u2[rgb];
          cur_aux.z = dv.x;
          cur_aux.w = dv.y;
        }
      }
    }
  };

  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    prefetch_iq3s(0);
  }

  const bool w_hi_row = (w_sr >= 2);
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0) {
      const uint32_t dz = __shfl(cur_aux.z, base_lane + 6, 32);
      const uint32_t dw = __shfl(cur_aux.w, base_lane + 6, 32);
      const uint32_t d_pair = w_hi_row ? dw : dz;
      const uint32_t d16 = (w_sr & 1) ? (d_pair >> 16u) : (d_pair & 0xffffu);
      d_reg = w_valid ? hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16))
                      : 0.0f;
    }

    lds_u.tile.sX[xr0][x_swz] = pf_x0;
    lds_u.tile.sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    {
      const int32_t ip0 = half_blk << 1;
      const uint32_t sc0_all = __shfl(cur_aux.y, base_lane + 4 + ip0, 32);
      const uint32_t sc1_all = __shfl(cur_aux.y, base_lane + 5 + ip0, 32);
      const uint32_t sb0 = (sc0_all >> (w_sr * 8)) & 0xffu;
      const uint32_t sb1 = (sc1_all >> (w_sr * 8)) & 0xffu;
      const uint32_t n0 = sb0 & 0x0fu;
      const uint32_t n1 = sb0 >> 4u;
      const uint32_t n2 = sb1 & 0x0fu;
      const uint32_t n3 = sb1 >> 4u;
      uint32_t max_nib = (n0 > n1) ? n0 : n1;
      if (n2 > max_nib) max_nib = n2;
      if (n3 > max_nib) max_nib = n3;
      if (w_sub == 0) {
        const float sw128 =
            w_valid ? (d_reg * static_cast<float>(1u + 2u * max_nib) * tq_kv::kD4Iq3sBlk128Int4SubScale)
                    : 0.0f;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_nib << 4u;
      auto dec_sub32 = [&](int32_t s) __attribute__((always_inline)) -> uint4 {
        const uint32_t qh_all = __shfl(cur_aux.x, base_lane + 4 + s, 32);
        const uint32_t sg_w0 = __shfl(cur_aux.x, base_lane + s, 32);
        const uint32_t sg_w1 = __shfl(cur_aux.y, base_lane + s, 32);
        const uint32_t sg_w2 = __shfl(cur_aux.z, base_lane + s, 32);
        const uint32_t sg_w3 = __shfl(cur_aux.w, base_lane + s, 32);
        const uint32_t q0x = __shfl(cur_qs.x, base_lane + (s << 1), 32);
        const uint32_t q0y = __shfl(cur_qs.y, base_lane + (s << 1), 32);
        const uint32_t q0z = __shfl(cur_qs.z, base_lane + (s << 1), 32);
        const uint32_t q0w = __shfl(cur_qs.w, base_lane + (s << 1), 32);
        const uint32_t q1x = __shfl(cur_qs.x, base_lane + ((s << 1) | 1), 32);
        const uint32_t q1y = __shfl(cur_qs.y, base_lane + ((s << 1) | 1), 32);
        const uint32_t q1z = __shfl(cur_qs.z, base_lane + ((s << 1) | 1), 32);
        const uint32_t q1w = __shfl(cur_qs.w, base_lane + ((s << 1) | 1), 32);
        const uint32_t q0p = w_hi_row ? q0y : q0x;
        const uint32_t q1p = w_hi_row ? q0w : q0z;
        const uint32_t q2p = w_hi_row ? q1y : q1x;
        const uint32_t q3p = w_hi_row ? q1w : q1z;
        if (!w_valid) return z4;
        const uint32_t nib_s = (s < 2) ? ((s == 0) ? n0 : n1) : ((s == 2) ? n2 : n3);
        const uint2 ql = s_qlut3[lut_row | nib_s];
        const uint32_t qh = (qh_all >> (w_sr * 8)) & 0xffu;
        auto dec8 = [&](uint32_t q12, uint32_t sg_byte, uint32_t sh1, uint32_t sh2)
            __attribute__((always_inline)) -> uint32_t {
          const uint32_t idx1 = (q12 & 0xffu) | ((qh << sh1) & 0x100u);
          const uint32_t idx2 = (q12 >> 8u) | ((qh << sh2) & 0x100u);
          const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg_byte & 15u]) |
                               (static_cast<uint32_t>(s_nmask1[sg_byte >> 4u]) << 16u);
          return tq_kv::dev_d4_iq3s_scale_sign_i4(s_cb3_sel[idx1], s_cb3_sel[idx2], ql, sm1);
        };
        const uint32_t q0 = (w_sr & 1) ? (q0p >> 16u) : (q0p & 0xffffu);
        const uint32_t q1 = (w_sr & 1) ? (q1p >> 16u) : (q1p & 0xffffu);
        const uint32_t q2 = (w_sr & 1) ? (q2p >> 16u) : (q2p & 0xffffu);
        const uint32_t q3 = (w_sr & 1) ? (q3p >> 16u) : (q3p & 0xffffu);
        return make_uint4(
            dec8(q0, (sg_w0 >> (w_sr * 8)) & 0xffu, 8u, 7u),
            dec8(q1, (sg_w1 >> (w_sr * 8)) & 0xffu, 6u, 5u),
            dec8(q2, (sg_w2 >> (w_sr * 8)) & 0xffu, 4u, 3u),
            dec8(q3, (sg_w3 >> (w_sr * 8)) & 0xffu, 2u, 1u));
      };
      const int32_t s0 = w_sub << 1;
      const int32_t s1 = s0 | 1;
      const uint4 wv0 = dec_sub32(s0);
      const uint4 wv1 = dec_sub32(s1);
      const int32_t sw0 = s0 ^ (w_r & 3);
      const int32_t sw1 = s1 ^ (w_r & 3);
      if (is_up) {
        lds_u.tile.sWu[w_r][sw0] = wv0;
        lds_u.tile.sWu[w_r][sw1] = wv1;
      } else {
        lds_u.tile.sWg[w_r][sw0] = wv0;
        lds_u.tile.sWg[w_r][sw1] = wv1;
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      prefetch_iq3s(nb_b);
    }

    dev_w13_128x64_wmma_step(
        lds_u.tile.sX, lds_u.tile.sWg, lds_u.tile.sWu, sSx, sSwg, sSwu,
        cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }

  if constexpr (kFusedTq4Blk64) {
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
  dev_w13_128x64_emit_epilogue<kFusedTq4Blk64>(
      acc_g, acc_u, lds_u.s_epi, mid_out_ptr, tk.bucket_start, cnt, total_slots,
      logical_inter, tile_n, tid, situ_beta, situ_lb);
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq3s_cb; (void)mid_out_ptr; (void)M_tokens; (void)total_slots; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// ---------------------------------------------------------------------------
// 2C. 128x64 (256t, <= 21.4 KiB LDS, 32 acc VGPRs/lane) W2 IQ2_S Prefill
//     Supports both blk128 & blk64 input, and bucket_slot & coalesced bucket_order output.
// ---------------------------------------------------------------------------
template <bool kBlk64, bool kBucketOrder>
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x64(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 12,288 + 1,024 + 256 + 3,200 + 4,640 = 21,408 B (20.91 KiB <= 21,845 B).
  __shared__ union {
    struct {
      alignas(16) uint4 sX[128][4];
      alignas(16) uint4 sW[64][4];
    } tile;
    alignas(16) uint16_t s_out[64][64 + 8];
  } lds_u;
  alignas(16) __shared__ float2 sSx2[128];
  alignas(16) __shared__ float sSw[64];
  alignas(16) __shared__ uint4 s_qsg[16][8];
  alignas(16) __shared__ uint2 s_meta[16][8];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    inkwell_moe_soa::kIq2SW2SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const size_t q_bytes = kBlk64 ? tq4_blk64_q_bytes(total_slots, logical_inter)
                                : tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter);
  const float2* Sx2 = reinterpret_cast<const float2*>(mid_in_i4 + q_bytes);
  const float* Sx1 = reinterpret_cast<const float*>(mid_in_i4 + q_bytes);

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc[im][i] = 0.0f;
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 4;
  const int32_t sub_idx = tid & 15;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_idx ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = (sub_idx - 8) ^ (sub_rg & 7);

  const int32_t w_r = tid >> 2;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float2 pf_sx2 = make_float2(0.0f, 0.0f);

  if (0 < nblk) {
    if (xr0 < cnt) {
      pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    }
    if (xr0 + 64 < cnt) {
      pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + static_cast<size_t>(xc4)];
    }
    if (tid < 128 && tid < cnt) {
      const size_t s_idx = static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk);
      if constexpr (kBlk64) pf_sx2 = Sx2[s_idx];
      else pf_sx2.x = Sx1[s_idx];
    }
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored);
      const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
      if (sub_idx < 8) {
        s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_idx];
      } else {
        s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_idx - 8];
        if (sub_idx == 8) s_d[sub_rg] = d_slab_u2[rgb];
      }
    } else {
      if (sub_idx < 8) {
        s_qsg[sub_rg][qsg_st_swiz] = z4;
      } else {
        s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
        if (sub_idx == 8) s_d[sub_rg] = make_uint2(0u, 0u);
      }
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    lds_u.tile.sX[xr0][x_swz] = pf_x0;
    lds_u.tile.sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx2[tid] = pf_sx2;

    if (w_valid) {
      uint32_t qw_a = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 =
            reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if (s == w_sub) qw_a = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        sSw[w_r] = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
      }
      const uint32_t lut_row = max_ls << 4u;
      const uint32_t qh = qw_a & 0xffu;
      const uint32_t sc = (qw_a >> 8u) & 0xffu;
      const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
      const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      const int32_t u4_0 = w_sub << 1;
      const uint16_t* q16_0 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
      const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
      const uint32_t w0 = dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla);
      const uint32_t w1 = dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla);
      const uint16_t* q16_1 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
      const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
      const uint32_t w2 = dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb);
      const uint32_t w3 = dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb);
      lds_u.tile.sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(w0, w1, w2, w3);
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      lds_u.tile.sW[w_r][w_sub ^ (w_r & 3)] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + b_off];
      if (tid < 128 && tid < cnt) {
        const size_t s_idx =
            static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) +
            static_cast<size_t>(nb_b);
        if constexpr (kBlk64) pf_sx2 = Sx2[s_idx];
        else pf_sx2.x = Sx1[s_idx];
      }
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb =
            static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) +
            static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
        if (sub_idx < 8) {
          pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_idx];
        } else if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_idx - 8];
          if (sub_idx == 8) pf_d = d_slab_u2[rgb];
        }
      }
    }

    dev_w2_128x64_wmma_step<kBlk64>(
        lds_u.tile.sX, lds_u.tile.sW, sSx2, sSw, cnt, wm, wn, lane, acc);

    if (nb_b < nblk) {
      if (rg_valid) {
        if (sub_idx < 8) {
          s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
        } else if ((nb_b & 1) == 0) {
          s_meta[sub_rg][meta_st_swiz] = pf_meta;
          if (sub_idx == 8) s_d[sub_rg] = pf_d;
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if constexpr (kBucketOrder) {
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
  dev_w2_128x64_emit_epilogue<kBucketOrder>(
      acc, lds_u.s_out, bucket_slot, slot_out_bf16, tk.bucket_start, cnt, D, tile_n, tid);
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq2s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

// ---------------------------------------------------------------------------
// 2D. 128x64 (256t, <= 21.4 KiB LDS, 32 acc VGPRs/lane) W2 IQ3_S Prefill
//     Supports both blk128 & blk64 input, and bucket_slot & coalesced bucket_order output.
// ---------------------------------------------------------------------------
template <bool kBlk64, bool kBucketOrder>
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x64(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 12,288 + 1,024 + 256 + 3,712 + 4,128 = 21,408 B (20.91 KiB <= 21,845 B).
  __shared__ union {
    struct {
      alignas(16) uint4 sX[128][4];
      alignas(16) uint4 sW[64][4];
    } tile;
    alignas(16) uint16_t s_out[64][64 + 8];
  } lds_u;
  alignas(16) __shared__ float2 sSx2[128];
  alignas(16) __shared__ float sSw[64];
  alignas(16) __shared__ uint4 s_qs[16][8];
  alignas(16) __shared__ uint4 s_sg[16][4];
  alignas(16) __shared__ uint32_t s_qh[16][4];
  alignas(16) __shared__ uint32_t s_sc[16][4];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const size_t q_bytes = kBlk64 ? tq4_blk64_q_bytes(total_slots, logical_inter)
                                : tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter);
  const float2* Sx2 = reinterpret_cast<const float2*>(mid_in_i4 + q_bytes);
  const float* Sx1 = reinterpret_cast<const float*>(mid_in_i4 + q_bytes);

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) acc[im][i] = 0.0f;
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 4;
  const int32_t sub_idx = tid & 15;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);

  const int32_t w_r = tid >> 2;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float2 pf_sx2 = make_float2(0.0f, 0.0f);

  auto stage_iq3s_16grp = [&](int32_t sb, int32_t hb) __attribute__((always_inline)) {
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) +
                         static_cast<size_t>(sb);
      const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
      if (sub_idx < 8) {
        s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] =
            reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb) * 128u)[sub_idx];
      } else if (sub_idx < 12) {
        s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] =
            reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb) * 64u)[sub_idx - 8];
      } else {
        const int32_t s_i = sub_idx - 12;
        s_qh[sub_rg][s_i] =
            reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb) * 16u)[s_i];
        if (hb == 0) {
          s_sc[sub_rg][s_i] = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
          if (s_i == 0) s_d[sub_rg] = d_slab_u2[rgb];
        }
      }
    } else {
      if (sub_idx < 8) {
        s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] = z4;
      } else if (sub_idx < 12) {
        s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] = z4;
      } else {
        const int32_t s_i = sub_idx - 12;
        s_qh[sub_rg][s_i] = 0u;
        if (hb == 0) {
          s_sc[sub_rg][s_i] = 0u;
          if (s_i == 0) s_d[sub_rg] = make_uint2(0u, 0u);
        }
      }
    }
  };

  if (0 < nblk) {
    if (xr0 < cnt) {
      pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    }
    if (xr0 + 64 < cnt) {
      pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + static_cast<size_t>(xc4)];
    }
    if (tid < 128 && tid < cnt) {
      const size_t s_idx = static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk);
      if constexpr (kBlk64) pf_sx2 = Sx2[s_idx];
      else pf_sx2.x = Sx1[s_idx];
    }
    stage_iq3s_16grp(0, 0);
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    lds_u.tile.sX[xr0][x_swz] = pf_x0;
    lds_u.tile.sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx2[tid] = pf_sx2;

    if (w_valid) {
      const int32_t ip0 = half_blk << 1;
      const uint32_t sb0 = (s_sc[w_rg_loc][ip0] >> (w_sr * 8)) & 0xffu;
      const uint32_t sb1 = (s_sc[w_rg_loc][ip0 + 1] >> (w_sr * 8)) & 0xffu;
      const uint32_t n0 = sb0 & 0x0fu;
      const uint32_t n1 = sb0 >> 4u;
      const uint32_t n2 = sb1 & 0x0fu;
      const uint32_t n3 = sb1 >> 4u;
      uint32_t max_nib = (n0 > n1) ? n0 : n1;
      if (n2 > max_nib) max_nib = n2;
      if (n3 > max_nib) max_nib = n3;
      if (w_sub == 0) {
        sSw[w_r] = d_reg * static_cast<float>(1u + 2u * max_nib) * tq_kv::kD4Iq3sBlk128Int4SubScale;
      }
      const uint32_t lut_row = max_nib << 4u;
      const uint32_t nib_s = (w_sub < 2) ? ((w_sub == 0) ? n0 : n1) : ((w_sub == 2) ? n2 : n3);
      const uint2 ql = s_qlut3[lut_row | nib_s];
      const uint32_t qh = (s_qh[w_rg_loc][w_sub] >> (w_sr * 8)) & 0xffu;
      const uint32_t* sg_p = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][w_sub ^ (w_rg_loc & 3)]);
      const uint16_t* q16_0 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][(w_sub << 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint16_t* q16_1 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][((w_sub << 1) | 1) ^ ((w_rg_loc & 3) << 1)]);
      auto dec8 = [&](uint32_t q12, uint32_t sg_byte, uint32_t sh1, uint32_t sh2)
          __attribute__((always_inline)) -> uint32_t {
        const uint32_t idx1 = (q12 & 0xffu) | ((qh << sh1) & 0x100u);
        const uint32_t idx2 = (q12 >> 8u) | ((qh << sh2) & 0x100u);
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg_byte & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg_byte >> 4u]) << 16u);
        return tq_kv::dev_d4_iq3s_scale_sign_i4(s_cb3_sel[idx1], s_cb3_sel[idx2], ql, sm1);
      };
      const uint32_t w0 = dec8(static_cast<uint32_t>(q16_0[w_sr]), (sg_p[0] >> (w_sr * 8)) & 0xffu, 8u, 7u);
      const uint32_t w1 = dec8(static_cast<uint32_t>(q16_0[4 + w_sr]), (sg_p[1] >> (w_sr * 8)) & 0xffu, 6u, 5u);
      const uint32_t w2 = dec8(static_cast<uint32_t>(q16_1[w_sr]), (sg_p[2] >> (w_sr * 8)) & 0xffu, 4u, 3u);
      const uint32_t w3 = dec8(static_cast<uint32_t>(q16_1[4 + w_sr]), (sg_p[3] >> (w_sr * 8)) & 0xffu, 2u, 1u);
      lds_u.tile.sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(w0, w1, w2, w3);
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      lds_u.tile.sW[w_r][w_sub ^ (w_r & 3)] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_u4 = z4;
    uint32_t pf_qh = 0u, pf_sc = 0u;
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + b_off];
      if (tid < 128 && tid < cnt) {
        const size_t s_idx =
            static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) +
            static_cast<size_t>(nb_b);
        if constexpr (kBlk64) pf_sx2 = Sx2[s_idx];
        else pf_sx2.x = Sx1[s_idx];
      }
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t hb_next = nb_b & 1;
        const size_t rgb =
            static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) +
            static_cast<size_t>(sb_next);
        const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
        if (sub_idx < 8) {
          pf_u4 = reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb_next) * 128u)[sub_idx];
        } else if (sub_idx < 12) {
          pf_u4 = reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb_next) * 64u)[sub_idx - 8];
        } else {
          const int32_t s_i = sub_idx - 12;
          pf_qh = reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb_next) * 16u)[s_i];
          if (hb_next == 0) {
            pf_sc = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
            if (s_i == 0) pf_d = d_slab_u2[rgb];
          }
        }
      }
    }

    dev_w2_128x64_wmma_step<kBlk64>(
        lds_u.tile.sX, lds_u.tile.sW, sSx2, sSw, cnt, wm, wn, lane, acc);

    if (nb_b < nblk) {
      if (rg_valid) {
        if (sub_idx < 8) {
          s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] = pf_u4;
        } else if (sub_idx < 12) {
          s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] = pf_u4;
        } else {
          const int32_t s_i = sub_idx - 12;
          s_qh[sub_rg][s_i] = pf_qh;
          if ((nb_b & 1) == 0) {
            s_sc[sub_rg][s_i] = pf_sc;
            if (s_i == 0) s_d[sub_rg] = pf_d;
          }
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if constexpr (kBucketOrder) {
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
  dev_w2_128x64_emit_epilogue<kBucketOrder>(
      acc, lds_u.s_out, bucket_slot, slot_out_bf16, tk.bucket_start, cnt, D, tile_n, tid);
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq3s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

// ---------------------------------------------------------------------------
// 2E. Coalesced bucket_order Variants of MoE Reduce + ShortConv4 Prefill/Commit
// ---------------------------------------------------------------------------
// Matches k_engine_moe_reduce_sconv_prefill_u4_bf16 & k_engine_moe_reduce_sconv_commit
// when w2 wrote moe_slot_out linearly in bucket_order (indexed by slot_to_bucket[slot]).

__global__ void __launch_bounds__(96) k_vellum_moe_reduce_sconv_prefill_u4_bf16_bucket(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k,
    int32_t rows_per_wg,
    const int32_t* __restrict__ slot_to_bucket) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_wg;
  const int32_t c8 = static_cast<int32_t>(blockIdx.x) * 96 + static_cast<int32_t>(threadIdx.x);
  const int32_t ch8 = D >> 3;
  if (sp_idx >= n_spans || c8 >= ch8) return;
  const auto sp = spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const int32_t c0 = c8 << 3;
  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  auto eval_row = [&](int32_t rel, float4& o0, float4& o1) __attribute__((always_inline)) {
    if (rel < 0) {
      const uint4 u = *reinterpret_cast<const uint4*>(
          hist_live + h_base + static_cast<size_t>(rel + 3) * ch + static_cast<size_t>(c0));
      o0 = make_float4(
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
      o1 = make_float4(
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu)),
          hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u)));
      return;
    }
    const int32_t row = sp.row_offset + rel;
    o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (top_k == 8) {
      const size_t w_base = static_cast<size_t>(row) * 8u;
      const float4 w0 = *reinterpret_cast<const float4*>(topk_weights + w_base);
      const float4 w1 = *reinterpret_cast<const float4*>(topk_weights + w_base + 4u);
      const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      int32_t bkts[8];
      if (slot_to_bucket) {
        const int4 b0 = *reinterpret_cast<const int4*>(slot_to_bucket + w_base);
        const int4 b1 = *reinterpret_cast<const int4*>(slot_to_bucket + w_base + 4u);
        bkts[0] = b0.x; bkts[1] = b0.y; bkts[2] = b0.z; bkts[3] = b0.w;
        bkts[4] = b1.x; bkts[5] = b1.y; bkts[6] = b1.z; bkts[7] = b1.w;
      } else {
        const int32_t base_s = row * 8;
        bkts[0] = base_s + 0; bkts[1] = base_s + 1; bkts[2] = base_s + 2; bkts[3] = base_s + 3;
        bkts[4] = base_s + 4; bkts[5] = base_s + 5; bkts[6] = base_s + 6; bkts[7] = base_s + 7;
      }
      uint4 sv[8];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        sv[k] = *reinterpret_cast<const uint4*>(
            slot_bf16 + static_cast<size_t>(bkts[k]) * ch + static_cast<size_t>(c0));
      }
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float w = ws[k];
        const uint4 v = sv[k];
        o0.x = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffu)), o0.x);
        o0.y = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)), o0.y);
        o0.z = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffu)), o0.z);
        o0.w = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)), o0.w);
        o1.x = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffu)), o1.x);
        o1.y = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)), o1.y);
        o1.z = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffu)), o1.z);
        o1.w = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)), o1.w);
      }
    } else {
      for (int32_t k = 0; k < top_k; ++k) {
        const int32_t slot = row * top_k + k;
        const int32_t bkt = slot_to_bucket ? slot_to_bucket[slot] : slot;
        const float w = topk_weights[slot];
        const uint4 sv = *reinterpret_cast<const uint4*>(
            slot_bf16 + static_cast<size_t>(bkt) * ch + static_cast<size_t>(c0));
        o0.x = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.x & 0xffffu)), o0.x);
        o0.y = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.x >> 16u)), o0.y);
        o0.z = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.y & 0xffffu)), o0.z);
        o0.w = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.y >> 16u)), o0.w);
        o1.x = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.z & 0xffffu)), o1.x);
        o1.y = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.z >> 16u)), o1.y);
        o1.z = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.w & 0xffffu)), o1.z);
        o1.w = fmaf(w, hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(sv.w >> 16u)), o1.w);
      }
    }
  };

  float4 x0a, x0b, x1a, x1b, x2a, x2b;
  eval_row(r0 - 3, x0a, x0b);
  eval_row(r0 - 2, x1a, x1b);
  eval_row(r0 - 1, x2a, x2b);
  const float4 bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 0) * 4u);
  const float4 bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float4 bw4 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 4) * 4u);
  const float4 bw5 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 5) * 4u);
  const float4 bw6 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 6) * 4u);
  const float4 bw7 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 7) * 4u);
  const float inv_norm = 0.4472135955f;
  const int32_t r_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;

  for (int32_t r = r0; r < r_end; ++r) {
    const size_t dst_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c0);
    const float4 c0v = *reinterpret_cast<const float4*>(y_out + dst_off);
    const float4 c1v = *reinterpret_cast<const float4*>(y_out + dst_off + 4);
    float4 x3a, x3b;
    eval_row(r, x3a, x3b);
    *reinterpret_cast<float4*>(y_out + dst_off) = make_float4(
        c0v.x + (bw0.x * x0a.x + bw0.y * x1a.x + bw0.z * x2a.x + bw0.w * x3a.x + x3a.x) * inv_norm,
        c0v.y + (bw1.x * x0a.y + bw1.y * x1a.y + bw1.z * x2a.y + bw1.w * x3a.y + x3a.y) * inv_norm,
        c0v.z + (bw2.x * x0a.z + bw2.y * x1a.z + bw2.z * x2a.z + bw2.w * x3a.z + x3a.z) * inv_norm,
        c0v.w + (bw3.x * x0a.w + bw3.y * x1a.w + bw3.z * x2a.w + bw3.w * x3a.w + x3a.w) * inv_norm);
    *reinterpret_cast<float4*>(y_out + dst_off + 4) = make_float4(
        c1v.x + (bw4.x * x0b.x + bw4.y * x1b.x + bw4.z * x2b.x + bw4.w * x3b.x + x3b.x) * inv_norm,
        c1v.y + (bw5.x * x0b.y + bw5.y * x1b.y + bw5.z * x2b.y + bw5.w * x3b.y + x3b.y) * inv_norm,
        c1v.z + (bw6.x * x0b.z + bw6.y * x1b.z + bw6.z * x2b.z + bw6.w * x3b.z + x3b.z) * inv_norm,
        c1v.w + (bw7.x * x0b.w + bw7.y * x1b.w + bw7.z * x2b.w + bw7.w * x3b.w + x3b.w) * inv_norm);
    x0a = x1a; x0b = x1b; x1a = x2a; x1b = x2b; x2a = x3a; x2b = x3b;
  }
}

template <bool kBf16Slot>
__global__ void __launch_bounds__(256) k_vellum_moe_reduce_sconv_commit_bucket(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k,
    const int32_t* __restrict__ slot_to_bucket) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= D) return;
  const auto sp = spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  const float* slot_f32 = static_cast<const float*>(slot_out_ptr);
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  auto out_tap = [&](int32_t rel) -> uint16_t {
    if (rel < 0) return hist_live[h_base + static_cast<size_t>(rel + 3) * ch + c];
    const int32_t row = sp.row_offset + rel;
    float xc = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = row * top_k + k;
      const int32_t bkt = slot_to_bucket ? slot_to_bucket[slot] : slot;
      const size_t off = static_cast<size_t>(bkt) * ch + static_cast<size_t>(c);
      const float sv = kBf16Slot
                           ? hip_gemm_moe::hip_kernels::dev_bf16_to_f32(slot_bf16[off])
                           : slot_f32[off];
      xc = fmaf(topk_weights[slot], sv, xc);
    }
    return hip_gemm_moe::hip_kernels::dev_f32_to_bf16(xc);
  };
  const uint16_t t0 = out_tap(sp.n_rows - 3);
  const uint16_t t1 = out_tap(sp.n_rows - 2);
  const uint16_t t2 = out_tap(sp.n_rows - 1);
  hist_live[h_base + 0u * ch + c] = t0;
  hist_live[h_base + 1u * ch + c] = t1;
  hist_live[h_base + 2u * ch + c] = t2;
}

// ---------------------------------------------------------------------------
// 3. 128x64 & 128x128 (256t, <= 29 KiB LDS -> 2 WGs/CU, LDS staging) MoE Prefill Kernels
// ---------------------------------------------------------------------------

// 3A. 128x64 (256t, 28,448 B LDS -> 2 WGs/CU, LDS staging = 0 __shfls) W13 IQ2_S Prefill.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma128x64_lds(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 8,192 + 4,096 + 4,096 + 1,024 + 4,096 + 2,048 + 256 + 4,096 + 32 + 512 = 28,448 B.
  alignas(16) __shared__ uint4 sX[128][4];
  alignas(16) __shared__ uint4 sWg[64][4];
  alignas(16) __shared__ uint4 sWu[64][4];
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
  alignas(16) __shared__ uint4 s_qsg[32][8];
  alignas(16) __shared__ uint2 s_meta[32][8];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq2SW13SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = ((rg_glob << 1) < logical_inter);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid >> 1) & 63;
  const int32_t w_sub = tid & 1;
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb);
      const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
      s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_u4];
      s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
      if (sub_u4 == 0) s_d[sub_rg] = d_slab_u2[rgb];
    } else {
      s_qsg[sub_rg][qsg_st_swiz] = z4;
      s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
      if (sub_u4 == 0) s_d[sub_rg] = make_uint2(0u, 0u);
    }
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    if (w_valid) {
      uint32_t qw_a = 0u, qw_b = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 =
            reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if (s == (w_sub << 1)) qw_a = qws;
        if (s == ((w_sub << 1) | 1)) qw_b = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        const float sw128 = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_ls << 4u;
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      auto emit_sub = [&](int32_t s, uint32_t qws) __attribute__((always_inline)) {
        const uint32_t qh = qws & 0xffu;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
        const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
        const int32_t u4_0 = (s << 1);
        const uint16_t* q16_0 =
            reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
        const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
        const uint16_t* q16_1 =
            reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
        const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
        const uint4 w4 = make_uint4(
            dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla),
            dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla),
            dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb),
            dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb));
        const int32_t w_swz = s ^ (w_r & 3);
        if (is_up) sWu[w_r][w_swz] = w4;
        else sWg[w_r][w_swz] = w4;
      };
      emit_sub(w_sub << 1, qw_a);
      emit_sub((w_sub << 1) | 1, qw_b);
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
      const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
      if (is_up) { sWu[w_r][s0] = z4; sWu[w_r][s1] = z4; }
      else { sWg[w_r][s0] = z4; sWg[w_r][s1] = z4; }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) pf_d = d_slab_u2[rgb];
        }
      }
    }

    dev_w13_128x64_wmma_step(sX, sWg, sWu, sSx, sSwg, sSwu, cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) {
      s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
      if ((nb_b & 1) == 0) {
        s_meta[sub_rg][meta_st_swiz] = pf_meta;
        if (sub_u4 == 0) s_d[sub_rg] = pf_d;
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
#else
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t gn = tile_n + wn + col16;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
          }
        }
      }
    }
#endif
  }
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq2s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// 3B. 128x64 (256t, 28,960 B LDS -> 2 WGs/CU, LDS staging = 0 __shfls) W13 IQ3_S Prefill.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma128x64_lds(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 8,192 + 4,096 + 4,096 + 1,024 + 4,096 + 2,048 + 512 + 512 + 256 + 4,128 = 28,960 B.
  alignas(16) __shared__ uint4 sX[128][4];
  alignas(16) __shared__ uint4 sWg[64][4];
  alignas(16) __shared__ uint4 sWu[64][4];
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
  alignas(16) __shared__ uint4 s_qs[32][8];
  alignas(16) __shared__ uint4 s_sg[32][4];
  alignas(16) __shared__ uint32_t s_qh[32][4];
  alignas(16) __shared__ uint32_t s_sc[32][4];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = ((rg_glob << 1) < logical_inter);

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid >> 1) & 63;
  const int32_t w_sub = tid & 1;
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    vellum_moe_soa::hip_kernels::dev_stage_iq3s_half128_lds(
        exp_ptr, d_slab_u2, rg_glob, nb, 0, 0, sub_rg, sub_u4, rg_valid,
        s_qs, s_sg, s_qh, s_sc, s_d);
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    if (w_valid) {
      float sw128 = 0.0f;
      uint4 w0, w1;
      vellum_moe_soa::hip_kernels::dev_decode_iq3s_half64_i4(
          s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
          w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128, w0, w1);
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
      const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
      if (is_up) { sWu[w_r][s0] = w0; sWu[w_r][s1] = w1; }
      else { sWg[w_r][s0] = w0; sWg[w_r][s1] = w1; }
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
      const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
      if (is_up) { sWu[w_r][s0] = z4; sWu[w_r][s1] = z4; }
      else { sWg[w_r][s0] = z4; sWg[w_r][s1] = z4; }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
    }

    dev_w13_128x64_wmma_step(sX, sWg, sWu, sSx, sSwg, sSwu, cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) {
      vellum_moe_soa::hip_kernels::dev_stage_iq3s_half128_lds(
          exp_ptr, d_slab_u2, rg_glob, nb, nb_b >> 1, nb_b & 1,
          sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
#else
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t gn = tile_n + wn + col16;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
          }
        }
      }
    }
#endif
  }
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq3s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}



// 3E. 128x128 (256t, 28,448 B LDS -> 2 WGs/CU, LDS staging = 0 __shfls) W2 IQ2_S Prefill.
__global__ void ANNUL_LAUNCH_BOUNDS(256, 2, 1) k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma128x128_2w(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 8,192 + 8,192 + 512 + 512 + 4,096 + 2,048 + 256 + 4,096 + 32 + 512 = 28,448 B.
  alignas(16) __shared__ uint4 sX[128][4];
  alignas(16) __shared__ uint4 sW[128][4];
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSw[128];
  alignas(16) __shared__ uint4 s_qsg[32][8];
  alignas(16) __shared__ uint2 s_meta[32][8];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    inkwell_moe_soa::kIq2SW2SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const float* Sx = reinterpret_cast<const float*>(
      mid_in_i4 + tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t w_r = tid >> 1;
  const int32_t w_sub = tid & 1;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + static_cast<size_t>(xc4)];
    if (tid < 128 && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk)];
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored);
      const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
      s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_u4];
      s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
      if (sub_u4 == 0) s_d[sub_rg] = d_slab_u2[rgb];
    } else {
      s_qsg[sub_rg][qsg_st_swiz] = z4;
      s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
      if (sub_u4 == 0) s_d[sub_rg] = make_uint2(0u, 0u);
    }
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    if (w_valid) {
      uint32_t qw_a = 0u, qw_b = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 =
            reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if (s == (w_sub << 1)) qw_a = qws;
        if (s == ((w_sub << 1) | 1)) qw_b = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        sSw[w_r] = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
      }
      const uint32_t lut_row = max_ls << 4u;
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      auto emit_sub = [&](int32_t s, uint32_t qws) __attribute__((always_inline)) {
        const uint32_t qh = qws & 0xffu;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
        const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
        const int32_t u4_0 = (s << 1);
        const uint16_t* q16_0 =
            reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
        const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
        const uint16_t* q16_1 =
            reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
        const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
        sW[w_r][s ^ (w_r & 3)] = make_uint4(
            dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla),
            dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla),
            dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb),
            dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb));
      };
      emit_sub(w_sub << 1, qw_a);
      emit_sub((w_sub << 1) | 1, qw_b);
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      sW[w_r][((w_sub << 1) + 0) ^ (w_r & 3)] = z4;
      sW[w_r][((w_sub << 1) + 1) ^ (w_r & 3)] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + b_off];
      if (tid < 128 && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
        pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) pf_d = d_slab_u2[rgb];
        }
      }
    }

    if (wm < cnt) {
      using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
      using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
      const int32_t row16 = lane & 15;
      const int32_t col16 = lane & 15;
      const int32_t half = lane >> 4;
      const int32_t sw_r = row16 & 3;
      const float sw0 = sSw[wn + col16];
      const float sw1 = sSw[wn + 16 + col16];
      const int32_t rb0 = wn + row16;
      auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
        if (wm + im * 16 >= cnt) return;
        i32_vec8_t t0 = {}, t1 = {};
        const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
          const int32_t sq = q ^ sw_r;
          const uint4 aq = sX[ra][sq];
          const uint4 b0q = sW[rb0][sq];
          const uint4 b1q = sW[rb0 + 16][sq];
          const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
          const i32_vec2_t fb0 = {static_cast<int32_t>(b0q.x), static_cast<int32_t>(b0q.y)};
          const i32_vec2_t fb1 = {static_cast<int32_t>(b1q.x), static_cast<int32_t>(b1q.y)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb0, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb1, t1, false);
          const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
          const i32_vec2_t fb0h = {static_cast<int32_t>(b0q.z), static_cast<int32_t>(b0q.w)};
          const i32_vec2_t fb1h = {static_cast<int32_t>(b1q.z), static_cast<int32_t>(b1q.w)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb0h, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb1h, t1, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx = sSx[wm + im * 16 + i * 2 + half];
          c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
          c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
        }
      };
      do_im(0, acc[0][0], acc[0][1]);
      do_im(1, acc[1][0], acc[1][1]);
      do_im(2, acc[2][0], acc[2][1]);
      do_im(3, acc[3][0], acc[3][1]);
    }

    if (nb_b < nblk) {
      s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
      if ((nb_b & 1) == 0) {
        s_meta[sub_rg][meta_st_swiz] = pf_meta;
        if (sub_u4 == 0) s_d[sub_rg] = pf_d;
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col16;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half;
            if (gm < cnt) {
              const int32_t slot = bucket_slot[tk.bucket_start + gm];
              slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) + static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
  }
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq2s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

// 3F. 128x128 (256t, 28,960 B LDS -> 2 WGs/CU, LDS staging = 0 __shfls) W2 IQ3_S Prefill.
__global__ void __launch_bounds__(256, 2) k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x128_2w(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 8,192 + 8,192 + 512 + 512 + 4,096 + 2,048 + 512 + 512 + 256 + 4,128 = 28,960 B.
  alignas(16) __shared__ uint4 sX[128][4];
  alignas(16) __shared__ uint4 sW[128][4];
  alignas(16) __shared__ float sSx[128];
  alignas(16) __shared__ float sSw[128];
  alignas(16) __shared__ uint4 s_qs[32][8];
  alignas(16) __shared__ uint4 s_sg[32][4];
  alignas(16) __shared__ uint32_t s_qh[32][4];
  alignas(16) __shared__ uint32_t s_sc[32][4];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const float* Sx = reinterpret_cast<const float*>(
      mid_in_i4 + tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);

  const int32_t w_r = tid >> 1;
  const int32_t w_sub = tid & 1;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + static_cast<size_t>(xc4)];
    if (tid < 128 && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk)];
    vellum_moe_soa::hip_kernels::dev_stage_iq3s_half128_lds(
        exp_ptr, d_slab_u2, rg_glob, nb_stored, 0, 0, sub_rg, sub_u4, rg_valid,
        s_qs, s_sg, s_qh, s_sc, s_d);
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    if (w_valid) {
      float sw128 = 0.0f;
      uint4 w0, w1;
      vellum_moe_soa::hip_kernels::dev_decode_iq3s_half64_i4(
          s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
          w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128, w0, w1);
      if (w_sub == 0) sSw[w_r] = sw128;
      sW[w_r][((w_sub << 1) + 0) ^ (w_r & 3)] = w0;
      sW[w_r][((w_sub << 1) + 1) ^ (w_r & 3)] = w1;
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      sW[w_r][((w_sub << 1) + 0) ^ (w_r & 3)] = z4;
      sW[w_r][((w_sub << 1) + 1) ^ (w_r & 3)] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + 64 < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + b_off];
      if (tid < 128 && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
    }

    if (wm < cnt) {
      using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
      using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
      const int32_t row16 = lane & 15;
      const int32_t col16 = lane & 15;
      const int32_t half = lane >> 4;
      const int32_t sw_r = row16 & 3;
      const float sw0 = sSw[wn + col16];
      const float sw1 = sSw[wn + 16 + col16];
      const int32_t rb0 = wn + row16;
      auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
        if (wm + im * 16 >= cnt) return;
        i32_vec8_t t0 = {}, t1 = {};
        const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
          const int32_t sq = q ^ sw_r;
          const uint4 aq = sX[ra][sq];
          const uint4 b0q = sW[rb0][sq];
          const uint4 b1q = sW[rb0 + 16][sq];
          const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
          const i32_vec2_t fb0 = {static_cast<int32_t>(b0q.x), static_cast<int32_t>(b0q.y)};
          const i32_vec2_t fb1 = {static_cast<int32_t>(b1q.x), static_cast<int32_t>(b1q.y)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb0, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb1, t1, false);
          const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
          const i32_vec2_t fb0h = {static_cast<int32_t>(b0q.z), static_cast<int32_t>(b0q.w)};
          const i32_vec2_t fb1h = {static_cast<int32_t>(b1q.z), static_cast<int32_t>(b1q.w)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb0h, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb1h, t1, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx = sSx[wm + im * 16 + i * 2 + half];
          c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
          c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
        }
      };
      do_im(0, acc[0][0], acc[0][1]);
      do_im(1, acc[1][0], acc[1][1]);
      do_im(2, acc[2][0], acc[2][1]);
      do_im(3, acc[3][0], acc[3][1]);
    }

    if (nb_b < nblk) {
      vellum_moe_soa::hip_kernels::dev_stage_iq3s_half128_lds(
          exp_ptr, d_slab_u2, rg_glob, nb_stored, nb_b >> 1, nb_b & 1,
          sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col16;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half;
            if (gm < cnt) {
              const int32_t slot = bucket_slot[tk.bucket_start + gm];
              slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) + static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
  }
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq3s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

// ---------------------------------------------------------------------------
// 4. 256x32 W13 & 256x64 W2 (256t, <= 30.2 KiB LDS, <= 192 VGPRs -> 2 WGs/CU, 1x W)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void dev_w13_256x32_wmma_step(
    const uint4 sX[256][4],
    const uint4 sWg[32][4],
    const uint4 sWu[32][4],
    const float sSx[256],
    const float sSwg[32],
    const float sSwu[32],
    int32_t cnt,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    f32_vec8_t acc_g[4],
    f32_vec8_t acc_u[4]) noexcept {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
  if (wm >= cnt) return;
#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t t4 = (lane & 3) << 1;
  const float swg0 = sSwg[wn + t4];
  const float swg1 = sSwg[wn + t4 + 1];
  const float swg2 = sSwg[wn + t4 + 8];
  const float swg3 = sSwg[wn + t4 + 9];
  const float swu0 = sSwu[wn + t4];
  const float swu1 = sSwu[wn + t4 + 1];
  const float swu2 = sSwu[wn + t4 + 8];
  const float swu3 = sSwu[wn + t4 + 9];
#else
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;
  const float swg = sSwg[wn + col16];
  const float swu = sSwu[wn + col16];
  const int32_t rb = wn + row16;
#endif

  auto do_im = [&](int32_t im, f32_vec8_t& cg, f32_vec8_t& cu) __attribute__((always_inline)) {
    if (wm + im * 16 >= cnt) return;
    i32_vec8_t tg = {}, tu = {};
#if !defined(__CUDACC__)
    const int32_t ra = wm + im * 16 + row16;
#endif
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
#if defined(__CUDACC__)
      uint32_t a0, a1, bgl, bgh, bul, buh;
      ld_ampere_i4_a_swiz4(sX, wm + im * 16, q, lane, a0, a1);
      ld_ampere_i4_b_swiz4(sWg, wn, q, lane, bgl, bgh);
      ld_ampere_i4_b_swiz4(sWu, wn, q, lane, bul, buh);
      ampere_mma_s4_16x16x32_acc(a0, a1, bgl, bgh, tg);
      ampere_mma_s4_16x16x32_acc(a0, a1, bul, buh, tu);
#else
      const int32_t sq = q ^ sw_r;
      const uint4 aq = sX[ra][sq];
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sWg[rb][sq], tg);
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sWu[rb][sq], tu);
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
#if defined(__CUDACC__)
    const float sx_lo = sSx[wm + im * 16 + gid];
    const float sx_hi = sSx[wm + im * 16 + gid + 8];
    ampere_i4_scale_acc(tg, sx_lo, sx_hi, swg0, swg1, swg2, swg3, cg);
    ampere_i4_scale_acc(tu, sx_lo, sx_hi, swu0, swu1, swu2, swu3, cu);
#else
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float sx = sSx[wm + im * 16 + i * 2 + half];
      cg[i] = fmaf(sx * swg, static_cast<float>(tg[i]), cg[i]);
      cu[i] = fmaf(sx * swu, static_cast<float>(tu[i]), cu[i]);
    }
#endif
  };
  do_im(0, acc_g[0], acc_u[0]);
  do_im(1, acc_g[1], acc_u[1]);
  do_im(2, acc_g[2], acc_u[2]);
  do_im(3, acc_g[3], acc_u[3]);
#else
  (void)sX; (void)sWg; (void)sWu; (void)sSx; (void)sSwg; (void)sSwu;
  (void)cnt; (void)wm; (void)wn; (void)lane; (void)acc_g; (void)acc_u;
#endif
}

__device__ __forceinline__ void dev_w2_256x64_wmma_step(
    const uint4 sX[256][4],
    const uint4 sW[64][4],
    const float sSx[256],
    const float sSw[64],
    int32_t cnt,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    f32_vec8_t acc[4][2]) noexcept {
#if ANNUL_HAS_WMMA_IU4_W32
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;
  if (wm >= cnt) return;
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;
  const float sw0 = sSw[wn + col16];
  const float sw1 = sSw[wn + 16 + col16];
  const int32_t rb0 = wn + row16;

  auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
    if (wm + im * 16 >= cnt) return;
    i32_vec8_t t0 = {}, t1 = {};
    const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
      const int32_t sq = q ^ sw_r;
      const uint4 aq = sX[ra][sq];
      const uint4 b0q = sW[rb0][sq];
      const uint4 b1q = sW[rb0 + 16][sq];
      const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
      const i32_vec2_t fb0 = {static_cast<int32_t>(b0q.x), static_cast<int32_t>(b0q.y)};
      const i32_vec2_t fb1 = {static_cast<int32_t>(b1q.x), static_cast<int32_t>(b1q.y)};
      t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb0, t0, false);
      t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb1, t1, false);
      const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
      const i32_vec2_t fb0h = {static_cast<int32_t>(b0q.z), static_cast<int32_t>(b0q.w)};
      const i32_vec2_t fb1h = {static_cast<int32_t>(b1q.z), static_cast<int32_t>(b1q.w)};
      t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb0h, t0, false);
      t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb1h, t1, false);
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float sx = sSx[wm + im * 16 + i * 2 + half];
      c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
      c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
    }
  };
  do_im(0, acc[0][0], acc[0][1]);
  do_im(1, acc[1][0], acc[1][1]);
  do_im(2, acc[2][0], acc[2][1]);
  do_im(3, acc[3][0], acc[3][1]);
#else
  (void)sX; (void)sW; (void)sSx; (void)sSw; (void)cnt;
  (void)wm; (void)wn; (void)lane; (void)acc;
#endif
}

// 4A. 256x32 (256t, 29,600 B LDS -> 2 WGs/CU, 1x W reads, 1 sub32/thread) W13 IQ2_S.
__global__ void __launch_bounds__(256, 2) k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma256x32(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 256) ? tk.count : 256;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 16,384 + 2,048 + 2,048 + 1,024 + 256 + 2,048 + 1,024 + 128 + 4,096 + 544 = 29,600 B.
  alignas(16) __shared__ uint4 sX[256][4];
  alignas(16) __shared__ uint4 sWg[32][4];
  alignas(16) __shared__ uint4 sWu[32][4];
  alignas(16) __shared__ float sSx[256];
  alignas(16) __shared__ float sSwg[32];
  alignas(16) __shared__ float sSwu[32];
  alignas(16) __shared__ uint4 s_qsg[16][8];
  alignas(16) __shared__ uint2 s_meta[16][8];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq2SW13SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t wm = (wave >> 1) * 64;
  const int32_t wn = (wave & 1) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok2 = (xr0 + 128 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 128] : -1;
  const int32_t tok3 = (xr0 + 192 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 192] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const bool stage_thread = (tid < 128);
  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = stage_thread && ((rg_glob << 1) < logical_inter);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid >> 2) & 31;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4, pf_x2 = z4, pf_x3 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok2 >= 0) pf_x2 = X_i4[static_cast<size_t>(tok2) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok3 >= 0) pf_x3 = X_i4[static_cast<size_t>(tok3) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    if (stage_thread) {
      if (rg_valid) {
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb);
        const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_u4];
        s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
        if (sub_u4 == 0) s_d[sub_rg] = d_slab_u2[rgb];
      } else {
        s_qsg[sub_rg][qsg_st_swiz] = z4;
        s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
        if (sub_u4 == 0) s_d[sub_rg] = make_uint2(0u, 0u);
      }
    }
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    sX[xr0 + 128][x_swz] = pf_x2;
    sX[xr0 + 192][x_swz] = pf_x3;
    sSx[tid] = pf_sx;

    if (w_valid) {
      uint32_t qw_a = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 =
            reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if (s == w_sub) qw_a = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        const float sw128 = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_ls << 4u;
      const uint32_t qh = qw_a & 0xffu;
      const uint32_t sc = (qw_a >> 8u) & 0xffu;
      const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
      const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      const int32_t u4_0 = w_sub << 1;
      const uint16_t* q16_0 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
      const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
      const uint16_t* q16_1 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
      const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
      const uint4 w4 = make_uint4(
          dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla),
          dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla),
          dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb),
          dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb));
      const int32_t w_swz = w_sub ^ (w_r & 3);
      if (is_up) sWu[w_r][w_swz] = w4;
      else sWg[w_r][w_swz] = w4;
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      const int32_t w_swz = w_sub ^ (w_r & 3);
      if (is_up) sWu[w_r][w_swz] = z4;
      else sWg[w_r][w_swz] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok2 >= 0) pf_x2 = X_i4[static_cast<size_t>(tok2) * stride_u4 + b_off];
      if (tok3 >= 0) pf_x3 = X_i4[static_cast<size_t>(tok3) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) pf_d = d_slab_u2[rgb];
        }
      }
    }

    dev_w13_256x32_wmma_step(sX, sWg, sWu, sSx, sSwg, sSwu, cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) {
      if (stage_thread) {
        s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
        if ((nb_b & 1) == 0) {
          s_meta[sub_rg][meta_st_swiz] = pf_meta;
          if (sub_u4 == 0) s_d[sub_rg] = pf_d;
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
#else
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t gn = tile_n + wn + col16;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
          }
        }
      }
    }
#endif
  }
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq2s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// 4B. 256x32 (256t, 30,112 B LDS -> 2 WGs/CU, 1x W reads, 1 sub32/thread) W13 IQ3_S.
__global__ void __launch_bounds__(256, 2) k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma256x32(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 256) ? tk.count : 256;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Total LDS = 16,384 + 2,048 + 2,048 + 1,024 + 256 + 2,048 + 1,024 + 256 + 256 + 128 + 4,128 = 29,600 B.
  alignas(16) __shared__ uint4 sX[256][4];
  alignas(16) __shared__ uint4 sWg[32][4];
  alignas(16) __shared__ uint4 sWu[32][4];
  alignas(16) __shared__ float sSx[256];
  alignas(16) __shared__ float sSwg[32];
  alignas(16) __shared__ float sSwu[32];
  alignas(16) __shared__ uint4 s_qs[16][8];
  alignas(16) __shared__ uint4 s_sg[16][4];
  alignas(16) __shared__ uint32_t s_qh[16][4];
  alignas(16) __shared__ uint32_t s_sc[16][4];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t wm = (wave >> 1) * 64;
  const int32_t wn = (wave & 1) * 16;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok2 = (xr0 + 128 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 128] : -1;
  const int32_t tok3 = (xr0 + 192 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 192] : -1;
  const int32_t tok_s0 = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const bool stage_thread = (tid < 128);
  const int32_t sub_rg = tid >> 3;
  const int32_t sub_u4 = tid & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = stage_thread && ((rg_glob << 1) < logical_inter);

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid >> 2) & 31;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const bool w_valid = ((tile_n + w_r) < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4, pf_x2 = z4, pf_x3 = z4;
  float pf_sx = 0.0f;

  auto stage_iq3s_16rg = [&](int32_t sb, int32_t hb) __attribute__((always_inline)) {
    if (!stage_thread) return;
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb);
      const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
      s_qs[sub_rg][sub_u4 ^ ((sub_rg & 3) << 1)] =
          reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb) * 128u)[sub_u4];
      if (sub_u4 < 4) {
        s_sg[sub_rg][sub_u4 ^ (sub_rg & 3)] =
            reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb) * 64u)[sub_u4];
      } else {
        const int32_t s_i = sub_u4 - 4;
        s_qh[sub_rg][s_i] =
            reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb) * 16u)[s_i];
        if (hb == 0) {
          s_sc[sub_rg][s_i] = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
          if (s_i == 0) s_d[sub_rg] = d_slab_u2[rgb];
        }
      }
    } else {
      s_qs[sub_rg][sub_u4 ^ ((sub_rg & 3) << 1)] = z4;
      if (sub_u4 < 4) {
        s_sg[sub_rg][sub_u4 ^ (sub_rg & 3)] = z4;
      } else {
        const int32_t s_i = sub_u4 - 4;
        s_qh[sub_rg][s_i] = 0u;
        if (hb == 0) {
          s_sc[sub_rg][s_i] = 0u;
          if (s_i == 0) s_d[sub_rg] = make_uint2(0u, 0u);
        }
      }
    }
  };

  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok2 >= 0) pf_x2 = X_i4[static_cast<size_t>(tok2) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok3 >= 0) pf_x3 = X_i4[static_cast<size_t>(tok3) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    stage_iq3s_16rg(0, 0);
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    sX[xr0 + 128][x_swz] = pf_x2;
    sX[xr0 + 192][x_swz] = pf_x3;
    sSx[tid] = pf_sx;

    if (w_valid) {
      const int32_t ip0 = half_blk << 1;
      const uint32_t sb0 = (s_sc[w_rg_loc][ip0] >> (w_sr * 8)) & 0xffu;
      const uint32_t sb1 = (s_sc[w_rg_loc][ip0 + 1] >> (w_sr * 8)) & 0xffu;
      const uint32_t n0 = sb0 & 0x0fu;
      const uint32_t n1 = sb0 >> 4u;
      const uint32_t n2 = sb1 & 0x0fu;
      const uint32_t n3 = sb1 >> 4u;
      uint32_t max_nib = (n0 > n1) ? n0 : n1;
      if (n2 > max_nib) max_nib = n2;
      if (n3 > max_nib) max_nib = n3;
      if (w_sub == 0) {
        const float sw128 = d_reg * static_cast<float>(1u + 2u * max_nib) * tq_kv::kD4Iq3sBlk128Int4SubScale;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_nib << 4u;
      const uint32_t nib_s = (w_sub < 2) ? ((w_sub == 0) ? n0 : n1) : ((w_sub == 2) ? n2 : n3);
      const uint2 ql = s_qlut3[lut_row | nib_s];
      const uint32_t qh = (s_qh[w_rg_loc][w_sub] >> (w_sr * 8)) & 0xffu;
      const uint32_t* sg_p = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][w_sub ^ (w_rg_loc & 3)]);
      const uint16_t* q16_0 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][(w_sub << 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint16_t* q16_1 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][((w_sub << 1) | 1) ^ ((w_rg_loc & 3) << 1)]);
      auto dec8 = [&](uint32_t q12, uint32_t sg_byte, uint32_t sh1, uint32_t sh2)
          __attribute__((always_inline)) -> uint32_t {
        const uint32_t idx1 = (q12 & 0xffu) | ((qh << sh1) & 0x100u);
        const uint32_t idx2 = (q12 >> 8u) | ((qh << sh2) & 0x100u);
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg_byte & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg_byte >> 4u]) << 16u);
        return tq_kv::dev_d4_iq3s_scale_sign_i4(s_cb3_sel[idx1], s_cb3_sel[idx2], ql, sm1);
      };
      const uint4 w4 = make_uint4(
          dec8(static_cast<uint32_t>(q16_0[w_sr]), (sg_p[0] >> (w_sr * 8)) & 0xffu, 8u, 7u),
          dec8(static_cast<uint32_t>(q16_0[4 + w_sr]), (sg_p[1] >> (w_sr * 8)) & 0xffu, 6u, 5u),
          dec8(static_cast<uint32_t>(q16_1[w_sr]), (sg_p[2] >> (w_sr * 8)) & 0xffu, 4u, 3u),
          dec8(static_cast<uint32_t>(q16_1[4 + w_sr]), (sg_p[3] >> (w_sr * 8)) & 0xffu, 2u, 1u));
      const int32_t w_swz = w_sub ^ (w_r & 3);
      if (is_up) sWu[w_r][w_swz] = w4;
      else sWg[w_r][w_swz] = w4;
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      const int32_t w_swz = w_sub ^ (w_r & 3);
      if (is_up) sWu[w_r][w_swz] = z4;
      else sWg[w_r][w_swz] = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok2 >= 0) pf_x2 = X_i4[static_cast<size_t>(tok2) * stride_u4 + b_off];
      if (tok3 >= 0) pf_x3 = X_i4[static_cast<size_t>(tok3) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
    }

    dev_w13_256x32_wmma_step(sX, sWg, sWu, sSx, sSwg, sSwu, cnt, wm, wn, lane, acc_g, acc_u);

    if (nb_b < nblk) {
      stage_iq3s_16rg(nb_b >> 1, nb_b & 1);
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
#else
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t gn = tile_n + wn + col16;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
          }
        }
      }
    }
#endif
  }
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)iq3s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D;
  (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// Shared epilogue for 256x64 W2 (256t): direct row write (coalesced 32B sectors in bucket_order when kBucketOrder).
template <bool kBucketOrder>
__device__ __forceinline__ void dev_w2_256x64_epilogue(
    const f32_vec8_t (&acc)[4][2],
    const int32_t* __restrict__ bucket_slot,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t bucket_start,
    int32_t cnt,
    int32_t tile_n,
    int32_t D,
    int32_t lane,
    int32_t wm,
    int32_t wn) {
  if constexpr (kBucketOrder) {
    (void)bucket_slot;
  }
  if (wm < cnt) {
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col16;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half;
            if (gm < cnt) {
              const int32_t dst_row =
                  kBucketOrder ? (bucket_start + gm) : bucket_slot[bucket_start + gm];
              slot_out_bf16[static_cast<size_t>(dst_row) * static_cast<size_t>(D) +
                            static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
  }
}

// 4C. 256x64 (256t, 29,600 B LDS, <= 171 VGPRs -> 2 WGs/CU, 1x W reads) W2 IQ2_S.
template <bool kBucketOrder>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_w2_iq2s_soa_tq4_i4_wmma256x64(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 256) ? tk.count : 256;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  alignas(16) __shared__ uint4 sX[256][4];
  alignas(16) __shared__ uint4 sW[64][4];
  alignas(16) __shared__ float sSx[256];
  alignas(16) __shared__ float sSw[64];
  alignas(16) __shared__ uint4 s_qsg[16][8];
  alignas(16) __shared__ uint2 s_meta[16][8];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls)
                        ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls)))
                        : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    inkwell_moe_soa::kIq2SW2SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const float* Sx = reinterpret_cast<const float*>(
      mid_in_i4 + tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 1) * 64;
  const int32_t wn = (wave & 1) * 32;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 4;
  const int32_t sub_idx = tid & 15;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_idx ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = (sub_idx - 8) ^ (sub_rg & 7);

  const int32_t w_r = tid >> 2;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk)];
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored);
      const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
      if (sub_idx < 8) {
        s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_idx];
      } else {
        s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_idx - 8];
        if (sub_idx == 8) s_d[sub_rg] = d_slab_u2[rgb];
      }
    } else {
      if (sub_idx < 8) {
        s_qsg[sub_rg][qsg_st_swiz] = make_uint4(0u, 0u, 0u, 0u);
      } else {
        s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
        if (sub_idx == 8) s_d[sub_rg] = make_uint2(0u, 0u);
      }
    }
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    const size_t cur_b_off = static_cast<size_t>(b) * 4u + static_cast<size_t>(xc4);
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = (xr0 + 64 < cnt)
                               ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + cur_b_off]
                               : make_uint4(0u, 0u, 0u, 0u);
    sX[xr0 + 128][x_swz] = (xr0 + 128 < cnt)
                                ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 128) * stride_u4 + cur_b_off]
                                : make_uint4(0u, 0u, 0u, 0u);
    sX[xr0 + 192][x_swz] = (xr0 + 192 < cnt)
                                ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 192) * stride_u4 + cur_b_off]
                                : make_uint4(0u, 0u, 0u, 0u);
    sSx[tid] = pf_sx;

    if (w_valid) {
      uint32_t qw_a = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 =
            reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if (s == w_sub) qw_a = qws;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) {
        sSw[w_r] = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
      }
      const uint32_t lut_row = max_ls << 4u;
      const uint32_t qh = qw_a & 0xffu;
      const uint32_t sc = (qw_a >> 8u) & 0xffu;
      const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
      const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      const int32_t u4_0 = w_sub << 1;
      const uint16_t* q16_0 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
      const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
      const uint16_t* q16_1 =
          reinterpret_cast<const uint16_t*>(&s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
      const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
      sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(
          dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla),
          dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla),
          dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb),
          dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb));
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(0u, 0u, 0u, 0u);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = make_uint4(0u, 0u, 0u, 0u);
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * inkwell_moe_soa::kIq2SW2SoaGrp320Bytes;
        if (sub_idx < 8) {
          pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_idx];
        } else if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_idx - 8];
          if (sub_idx == 8) pf_d = d_slab_u2[rgb];
        }
      }
    }

    dev_w2_256x64_wmma_step(sX, sW, sSx, sSw, cnt, wm, wn, lane, acc);

    if (nb_b < nblk) {
      if (rg_valid) {
        if (sub_idx < 8) {
          s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
        } else if ((nb_b & 1) == 0) {
          s_meta[sub_rg][meta_st_swiz] = pf_meta;
          if (sub_idx == 8) s_d[sub_rg] = pf_d;
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  dev_w2_256x64_epilogue<kBucketOrder>(
      acc, bucket_slot, slot_out_bf16, tk.bucket_start, cnt, tile_n, D, lane, wm, wn);
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq2s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

// 4D. 256x64 (256t, 29,600 B LDS, <= 171 VGPRs -> 2 WGs/CU, 1x W reads) W2 IQ3_S.
template <bool kBucketOrder>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma256x64(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if ANNUL_HAS_WMMA_IU4_W32
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 256) ? tk.count : 256;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  alignas(16) __shared__ uint4 sX[256][4];
  alignas(16) __shared__ uint4 sW[64][4];
  alignas(16) __shared__ float sSx[256];
  alignas(16) __shared__ float sSw[64];
  alignas(16) __shared__ uint4 s_qs[16][8];
  alignas(16) __shared__ uint4 s_sg[16][4];
  alignas(16) __shared__ uint32_t s_qh[16][4];
  alignas(16) __shared__ uint32_t s_sc[16][4];
  alignas(16) __shared__ uint2 s_d[16];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4);
  const float* Sx = reinterpret_cast<const float*>(
      mid_in_i4 + tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 1) * 64;
  const int32_t wn = (wave & 1) * 32;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t sub_rg = tid >> 4;
  const int32_t sub_idx = tid & 15;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);

  const int32_t w_r = tid >> 2;
  const int32_t w_sub = tid & 3;
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const bool w_valid = ((tile_n + w_r) < D);

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  float pf_sx = 0.0f;

  auto stage_iq3s_16grp = [&](int32_t sb, int32_t hb) __attribute__((always_inline)) {
    if (rg_valid) {
      const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) +
                         static_cast<size_t>(sb);
      const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
      if (sub_idx < 8) {
        s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] =
            reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb) * 128u)[sub_idx];
      } else if (sub_idx < 12) {
        s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] =
            reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb) * 64u)[sub_idx - 8];
      } else {
        const int32_t s_i = sub_idx - 12;
        s_qh[sub_rg][s_i] =
            reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb) * 16u)[s_i];
        if (hb == 0) {
          s_sc[sub_rg][s_i] = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
          if (s_i == 0) s_d[sub_rg] = d_slab_u2[rgb];
        }
      }
    } else {
      if (sub_idx < 8) {
        s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] = make_uint4(0u, 0u, 0u, 0u);
      } else if (sub_idx < 12) {
        s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] = make_uint4(0u, 0u, 0u, 0u);
      } else {
        const int32_t s_i = sub_idx - 12;
        s_qh[sub_rg][s_i] = 0u;
        if (hb == 0) {
          s_sc[sub_rg][s_i] = 0u;
          if (s_i == 0) s_d[sub_rg] = make_uint2(0u, 0u);
        }
      }
    }
  };

  if (0 < nblk) {
    if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk)];
    stage_iq3s_16grp(0, 0);
  }
  float d_reg = 0.0f;
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    const size_t cur_b_off = static_cast<size_t>(b) * 4u + static_cast<size_t>(xc4);
    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = (xr0 + 64 < cnt)
                               ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 64) * stride_u4 + cur_b_off]
                               : make_uint4(0u, 0u, 0u, 0u);
    sX[xr0 + 128][x_swz] = (xr0 + 128 < cnt)
                                ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 128) * stride_u4 + cur_b_off]
                                : make_uint4(0u, 0u, 0u, 0u);
    sX[xr0 + 192][x_swz] = (xr0 + 192 < cnt)
                                ? X_i4[static_cast<size_t>(tk.bucket_start + xr0 + 192) * stride_u4 + cur_b_off]
                                : make_uint4(0u, 0u, 0u, 0u);
    sSx[tid] = pf_sx;

    if (w_valid) {
      const int32_t ip0 = half_blk << 1;
      const uint32_t sb0 = (s_sc[w_rg_loc][ip0] >> (w_sr * 8)) & 0xffu;
      const uint32_t sb1 = (s_sc[w_rg_loc][ip0 + 1] >> (w_sr * 8)) & 0xffu;
      const uint32_t n0 = sb0 & 0x0fu;
      const uint32_t n1 = sb0 >> 4u;
      const uint32_t n2 = sb1 & 0x0fu;
      const uint32_t n3 = sb1 >> 4u;
      uint32_t max_nib = (n0 > n1) ? n0 : n1;
      if (n2 > max_nib) max_nib = n2;
      if (n3 > max_nib) max_nib = n3;
      if (w_sub == 0) {
        sSw[w_r] = d_reg * static_cast<float>(1u + 2u * max_nib) * tq_kv::kD4Iq3sBlk128Int4SubScale;
      }
      const uint32_t lut_row = max_nib << 4u;
      const uint32_t nib_s = (w_sub < 2) ? ((w_sub == 0) ? n0 : n1) : ((w_sub == 2) ? n2 : n3);
      const uint2 ql = s_qlut3[lut_row | nib_s];
      const uint32_t qh = (s_qh[w_rg_loc][w_sub] >> (w_sr * 8)) & 0xffu;
      const uint32_t* sg_p = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][w_sub ^ (w_rg_loc & 3)]);
      const uint16_t* q16_0 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][(w_sub << 1) ^ ((w_rg_loc & 3) << 1)]);
      const uint16_t* q16_1 = reinterpret_cast<const uint16_t*>(
          &s_qs[w_rg_loc][((w_sub << 1) | 1) ^ ((w_rg_loc & 3) << 1)]);
      auto dec8 = [&](uint32_t q12, uint32_t sg_byte, uint32_t sh1, uint32_t sh2)
          __attribute__((always_inline)) -> uint32_t {
        const uint32_t idx1 = (q12 & 0xffu) | ((qh << sh1) & 0x100u);
        const uint32_t idx2 = (q12 >> 8u) | ((qh << sh2) & 0x100u);
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg_byte & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg_byte >> 4u]) << 16u);
        return tq_kv::dev_d4_iq3s_scale_sign_i4(s_cb3_sel[idx1], s_cb3_sel[idx2], ql, sm1);
      };
      sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(
          dec8(static_cast<uint32_t>(q16_0[w_sr]), (sg_p[0] >> (w_sr * 8)) & 0xffu, 8u, 7u),
          dec8(static_cast<uint32_t>(q16_0[4 + w_sr]), (sg_p[1] >> (w_sr * 8)) & 0xffu, 6u, 5u),
          dec8(static_cast<uint32_t>(q16_1[w_sr]), (sg_p[2] >> (w_sr * 8)) & 0xffu, 4u, 3u),
          dec8(static_cast<uint32_t>(q16_1[4 + w_sr]), (sg_p[3] >> (w_sr * 8)) & 0xffu, 2u, 1u));
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      sW[w_r][w_sub ^ (w_r & 3)] = make_uint4(0u, 0u, 0u, 0u);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid && sub_idx < 12) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t hb_next = nb_b & 1;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb_next);
        const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
        if (sub_idx < 8) {
          pf_u4 = reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(hb_next) * 128u)[sub_idx];
        } else {
          pf_u4 = reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(hb_next) * 64u)[sub_idx - 8];
        }
      }
    }

    dev_w2_256x64_wmma_step(sX, sW, sSx, sSw, cnt, wm, wn, lane, acc);

    if (nb_b < nblk) {
      if (rg_valid) {
        if (sub_idx < 8) {
          s_qs[sub_rg][sub_idx ^ ((sub_rg & 3) << 1)] = pf_u4;
        } else if (sub_idx < 12) {
          s_sg[sub_rg][(sub_idx - 8) ^ (sub_rg & 3)] = pf_u4;
        } else {
          const int32_t sb_next = nb_b >> 1;
          const int32_t hb_next = nb_b & 1;
          const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb_next);
          const uint8_t* blk432 = exp_ptr + rgb * vellum_moe_soa::kIq3SSoaGrp432Bytes;
          const int32_t s_i = sub_idx - 12;
          s_qh[sub_rg][s_i] = reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(hb_next) * 16u)[s_i];
          if (hb_next == 0) {
            s_sc[sub_rg][s_i] = reinterpret_cast<const uint32_t*>(blk432 + 416u)[s_i];
            if (s_i == 0) s_d[sub_rg] = d_slab_u2[rgb];
          }
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  dev_w2_256x64_epilogue<kBucketOrder>(
      acc, bucket_slot, slot_out_bf16, tk.bucket_start, cnt, tile_n, D, lane, wm, wn);
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4; (void)tickets; (void)bucket_slot;
  (void)iq3s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::vellum_moe_prefill_opt
