// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 NVIDIA CUDA (.cu) Device Kernels for Dory 2.0 (Dory2ForCausalLM).
// Compiled offline (`nvcc -O3 -std=c++20 --expt-relaxed-constexpr -arch=sm_80 --cubin`)
// and loaded directly via Catalyst-CUDA (`libcuda.so.1` cuModuleLoadData + cuLaunchKernel).
// Zero libcudart, zero libcublas, zero third-party SDK dependencies.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kDoryHidden = 3072;
constexpr int kDoryGdpKeyHeads = 8;
constexpr int kDoryGdpKeyDim = 64;
constexpr int kDoryGdpValueHeads = 96;
constexpr int kDoryGdpValueDim = 32;
constexpr int kDoryGdpUpdates = 3;
constexpr int kDoryGdpGroupSize = 12;
constexpr int kDoryAttnQHeads = 24;
constexpr int kDoryAttnKvHeads = 8;
constexpr int kDoryAttnHeadDim = 128;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) noexcept {
  return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) noexcept {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) noexcept {
  return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) noexcept {
  return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float dory_silu(float x) noexcept {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dory_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dory_softplus(float x) noexcept {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) noexcept {
  __shared__ float s_warp[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) s_warp[wid] = val;
  __syncthreads();
  const int n_warps = static_cast<int>((blockDim.x + 31u) >> 5u);
  val = (static_cast<int>(threadIdx.x) < n_warps) ? s_warp[lane] : 0.0f;
  if (wid == 0) val = warp_reduce_sum(val);
  if (threadIdx.x == 0) s_warp[0] = val;
  __syncthreads();
  return s_warp[0];
}

// SUH sign-flip + FWHT-128 matching kps::keel::muse_exl3 / muse_fitq2 wire contract.
__device__ __forceinline__ float suh_sign_at(const uint8_t* __restrict__ bits, int32_t idx) noexcept {
  const uint8_t b = bits[idx >> 3];
  return ((b >> (idx & 7)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht128_warp(float4& v, int32_t lane) noexcept {
  {
    const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    v.x = a0 + a1;
    v.y = a0 - a1;
    v.z = a2 + a3;
    v.w = a2 - a3;
  }
  {
    const float b0 = v.x, b1 = v.y, b2 = v.z, b3 = v.w;
    v.x = b0 + b2;
    v.y = b1 + b3;
    v.z = b0 - b2;
    v.w = b1 - b3;
  }
#pragma unroll
  for (int32_t mask = 1; mask <= 16; mask <<= 1) {
    const float px = __shfl_xor_sync(0xffffffffu, v.x, mask, 32);
    const float py = __shfl_xor_sync(0xffffffffu, v.y, mask, 32);
    const float pz = __shfl_xor_sync(0xffffffffu, v.z, mask, 32);
    const float pw = __shfl_xor_sync(0xffffffffu, v.w, mask, 32);
    if ((lane & mask) != 0) {
      v.x = px - v.x;
      v.y = py - v.y;
      v.z = pz - v.z;
      v.w = pw - v.w;
    } else {
      v.x = v.x + px;
      v.y = v.y + py;
      v.z = v.z + pz;
      v.w = v.w + pw;
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  v.x *= kInvSqrt128;
  v.y *= kInvSqrt128;
  v.z *= kInvSqrt128;
  v.w *= kInvSqrt128;
}

__device__ __forceinline__ uint32_t fitq2_ring_u32(
    const uint32_t* __restrict__ words,
    uint32_t W,
    uint32_t start_bit) noexcept {
  const uint32_t w0 = start_bit >> 5;
  const uint32_t bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  const uint32_t w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  return __funnelshift_l(words[w1], words[w0], bo);
}

// Bit-exact mirror of kps::keel::muse_kernels::muse_fitq2_decode_step_i8x4.
template <int CODE_ID>
__device__ __forceinline__ uint32_t fitq2_decode_step_i8x4(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t p) noexcept {
  const uint32_t t = (r << 2) | p;
  if constexpr (CODE_ID == 3 || CODE_ID == 4 || CODE_ID == 5) {
    const uint32_t end_bit = (t + 1u) * 6u;
    const uint32_t start_bit = (end_bit >= 24u) ? (end_bit - 24u) : (end_bit + 360u);
    const uint32_t x_c = fitq2_ring_u32(tile_w, 12u, start_bit) >> 8u;
    const uint32_t k0 = (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
    const uint32_t A = x_c * k0;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE_ID == 3) {
      const uint32_t f = (tile_w[12u + r] >> (p << 1u)) & 0x03030303u;
      const uint32_t u = c + (f << 2u);
      return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
    } else if constexpr (CODE_ID == 5) {
      const uint32_t fw = tile_w[12u + (r << 1u) + (p >> 1u)];
      const uint32_t f = (fw >> ((p & 1u) << 2u)) & 0x0F0F0F0Fu;
      const uint32_t u = c + (f << 2u);
      return (u + 0x53535353u) ^ 0x80808080u;
    } else {
      return (c + 0x71717171u) ^ 0x80808080u;
    }
  } else {
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u;
    constexpr uint32_t W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    constexpr uint32_t kTotalBits = 64u * kS;
    const uint32_t end_bit = (t + 1u) * kS;
    const uint32_t start_bit = (end_bit >= 32u) ? (end_bit - 32u) : (end_bit + (kTotalBits - 32u));
    const uint32_t st = fitq2_ring_u32(tile_w, W, start_bit);
    const uint32_t kt = (p == 0u) ? 0x229C08B7u : (p == 1u) ? 0x1721C301u : (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint32_t r1 = st * kt;
    const uint32_t u = (r1 & 0x87878787u) * 0x11u + r1;
    return u ^ 0x80808080u;
  }
}

// Decode a pair of adjacent 4-weight steps (p0 = 2*half, p1 = p0 + 1) sharing fine-refinement word loads.
template <int CODE_ID>
__device__ __forceinline__ void fitq2_decode_pair_i8x4(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t p0,
    uint32_t& out_w0,
    uint32_t& out_w1) noexcept {
  if constexpr (CODE_ID == 3 || CODE_ID == 5) {
    const uint32_t t0 = (r << 2u) | p0;
    const uint32_t t1 = t0 + 1u;
    const uint32_t eb0 = (t0 + 1u) * 6u;
    const uint32_t eb1 = (t1 + 1u) * 6u;
    const uint32_t sb0 = (eb0 >= 24u) ? (eb0 - 24u) : (eb0 + 360u);
    const uint32_t sb1 = (eb1 >= 24u) ? (eb1 - 24u) : (eb1 + 360u);
    const uint32_t xc0 = fitq2_ring_u32(tile_w, 12u, sb0) >> 8u;
    const uint32_t xc1 = fitq2_ring_u32(tile_w, 12u, sb1) >> 8u;
    const uint32_t k0 = (p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du;
    const uint32_t k1 = (p0 == 0u) ? 0x56A38BFBu : 0xED744423u;
    const uint32_t A0 = xc0 * k0;
    const uint32_t A1 = xc1 * k1;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE_ID == 5) {
      // T5p5: load fine-refinement word ONCE for both p0 and p1!
      const uint32_t fw = tile_w[12u + (r << 1u) + (p0 >> 1u)];
      const uint32_t f0 = fw & 0x0F0F0F0Fu;
      const uint32_t f1 = (fw >> 4u) & 0x0F0F0F0Fu;
      out_w0 = ((c0 + (f0 << 2u)) + 0x53535353u) ^ 0x80808080u;
      out_w1 = ((c1 + (f1 << 2u)) + 0x53535353u) ^ 0x80808080u;
    } else {
      // T3p5: load fine-refinement word ONCE for both p0 and p1!
      const uint32_t fw = tile_w[12u + r];
      const uint32_t f0 = (fw >> (p0 << 1u)) & 0x03030303u;
      const uint32_t f1 = (fw >> ((p0 + 1u) << 1u)) & 0x03030303u;
      out_w0 = ((c0 + (f0 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
      out_w1 = ((c1 + (f1 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
    }
  } else {
    out_w0 = fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, p0);
    out_w1 = fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, p0 + 1u);
  }
}

template <int CODE_ID>
__device__ __forceinline__ float fitq2_eval_row_superblocks(
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8_row,
    const float2* __restrict__ x_ds_row,
    uint32_t n_ksup,
    uint32_t wave,
    uint32_t l16,
    uint32_t lhi,
    float k_bias) noexcept {
  constexpr uint32_t kTW =
      (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u
      : (CODE_ID == 3) ? 28u : (CODE_ID == 4) ? 12u : 44u;
  const uint32_t p0 = lhi << 1u;
  float acc = 0.0f;
  for (uint32_t ks = wave; ks < n_ksup; ks += 8u) {
    int32_t isum = 0;
    const uint32_t* ks_tiles = row_tiles + static_cast<size_t>(ks) * 8u * kTW;
    const int8_t* xk = x_q8_row + static_cast<size_t>(ks << 7u);
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
      const uint32_t* tw = ks_tiles + static_cast<size_t>(ti) * kTW;
      uint32_t w0, w1;
      fitq2_decode_pair_i8x4<CODE_ID>(tw, l16, p0, w0, w1);
      const int2 xv = *reinterpret_cast<const int2*>(xk + (ti << 4u) + (lhi << 3u));
      isum = __dp4a(static_cast<int32_t>(w0), xv.x, isum);
      isum = __dp4a(static_cast<int32_t>(w1), xv.y, isum);
    }
    const float2 ds = x_ds_row[ks];
    acc = fmaf(ds.x, static_cast<float>(isum), acc);
    if (lhi == 0u && k_bias != 0.0f) {
      acc = fmaf(k_bias, ds.y, acc);
    }
  }
  return acc;
}

// Shared Q8_0 (34B/block: fp16 scale + 32 int8s) aligned 32-bit unpack helper.
__device__ __forceinline__ void dory_q8_0_unpack_block(
    const uint8_t* __restrict__ w_q8,
    size_t blk_idx,
    bool odd_half,
    uint4& q_lo,
    uint4& q_hi,
    float& out_dw) noexcept {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(w_q8 + blk_idx * 34ull);
  const uint32_t* w32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t{3u});
  const uint32_t w0 = w32[0];
  const uint16_t d_bits = odd_half ? static_cast<uint16_t>(w0 >> 16u)
                                   : static_cast<uint16_t>(w0 & 0xFFFFu);
  out_dw = __half2float(__ushort_as_half(d_bits));
  const uint32_t u1 = w32[1], u2 = w32[2], u3 = w32[3], u4 = w32[4];
  const uint32_t u5 = w32[5], u6 = w32[6], u7 = w32[7], u8 = w32[8];
  if (odd_half) {
    q_lo = make_uint4(u1, u2, u3, u4);
    q_hi = make_uint4(u5, u6, u7, u8);
  } else {
    q_lo = make_uint4(__funnelshift_r(w0, u1, 16u),
                      __funnelshift_r(u1, u2, 16u),
                      __funnelshift_r(u2, u3, 16u),
                      __funnelshift_r(u3, u4, 16u));
    q_hi = make_uint4(__funnelshift_r(u4, u5, 16u),
                      __funnelshift_r(u5, u6, 16u),
                      __funnelshift_r(u6, u7, 16u),
                      __funnelshift_r(u7, u8, 16u));
  }
}

__device__ __forceinline__ int32_t dory_q8_0_dot_block(
    const uint8_t* __restrict__ w_q8,
    size_t blk_idx,
    bool odd_half,
    const int4& x_lo,
    const int4& x_hi,
    float& out_dw) noexcept {
  uint4 q_lo, q_hi;
  dory_q8_0_unpack_block(w_q8, blk_idx, odd_half, q_lo, q_hi, out_dw);
  int32_t isum = 0;
  isum = __dp4a(static_cast<int32_t>(q_lo.x), x_lo.x, isum);
  isum = __dp4a(static_cast<int32_t>(q_lo.y), x_lo.y, isum);
  isum = __dp4a(static_cast<int32_t>(q_lo.z), x_lo.z, isum);
  isum = __dp4a(static_cast<int32_t>(q_lo.w), x_lo.w, isum);
  isum = __dp4a(static_cast<int32_t>(q_hi.x), x_hi.x, isum);
  isum = __dp4a(static_cast<int32_t>(q_hi.y), x_hi.y, isum);
  isum = __dp4a(static_cast<int32_t>(q_hi.z), x_hi.z, isum);
  isum = __dp4a(static_cast<int32_t>(q_hi.w), x_hi.w, isum);
  return isum;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
#endif

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float a, float b) noexcept {
  const __half2 h2 = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Shared zero-barrier-in-KV-loop Warp32 split-KV causal NoPE GQA decode core.
// 8 warps (256 threads): each warp owns full head_dim=128 (4 FP16 = 1 uint2 8-byte load/lane),
// strides seq_len by 8 with 0 __syncthreads() in the KV loop + 1 final online-softmax merge.
__device__ __forceinline__ void dory_gqa_decode_warp32_core(
    const float* __restrict__ q_vec,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_vec,
    uint32_t kvh,
    uint32_t seq_len,
    uint32_t tid,
    float* s_m,
    float* s_l,
    float s_o[8][128]) noexcept {
  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;

  const float4 qv_raw = reinterpret_cast<const float4*>(q_vec)[lane];
  const float4 qv = make_float4(
      qv_raw.x * kScale, qv_raw.y * kScale, qv_raw.z * kScale, qv_raw.w * kScale);

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const uint32_t kv_stride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);
  const size_t kv_head_off = static_cast<size_t>(kvh) * kDoryAttnHeadDim;

  for (uint32_t tt = wid; tt < seq_len; tt += 8u) {
    const size_t off = static_cast<size_t>(tt) * kv_stride + kv_head_off;
    const uint2 kp = reinterpret_cast<const uint2*>(k_cache + off)[lane];
    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kp.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kp.y));
    const float dot = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
    const float score = warp_reduce_sum(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = expf(m_max - m_new);
    const float p = expf(score - m_new);

    const uint2 vp = reinterpret_cast<const uint2*>(v_cache + off)[lane];
    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vp.x));
    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vp.y));
    acc.x = fmaf(p, v0.x, acc.x * alpha);
    acc.y = fmaf(p, v0.y, acc.y * alpha);
    acc.z = fmaf(p, v1.x, acc.z * alpha);
    acc.w = fmaf(p, v1.y, acc.w * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0u) {
    s_m[wid] = m_max;
    s_l[wid] = l_sum;
  }
  reinterpret_cast<float4*>(s_o[wid])[lane] = acc;
  __syncthreads();

  if (tid < 128u) {
    float m_global = s_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m_global = fmaxf(m_global, s_m[w]);
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float wt = expf(s_m[w] - m_global);
        l_tot = fmaf(lw, wt, l_tot);
        o_tot = fmaf(s_o[w][tid], wt, o_tot);
      }
    }
    out_vec[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// 3b. Dory 2.0 BlendQ KV Helpers (K=TQ8 1040 B/tok, V=TQ4 528 B/tok, FWHT-128)
//     Bit-exact match to turboquant_kv.hpp, metal_common.metal, dory2_bmg_g31.cl.
// ---------------------------------------------------------------------------

constexpr uint32_t kDoryTq8KRowBytes = 1040u;
constexpr uint32_t kDoryTq8KScaleOff = 1024u;
constexpr uint32_t kDoryTq4VRowBytes = 528u;
constexpr uint32_t kDoryTq4VScaleOff = 512u;
constexpr uint32_t kDoryFwhtSign0 = 0x9e3779b9u;
constexpr uint32_t kDoryFwhtSign1 = 0x7f4a7c15u;
constexpr uint32_t kDoryFwhtSign2 = 0xf39cc060u;
constexpr uint32_t kDoryFwhtSign3 = 0x4b9ace1du;
constexpr float kDoryTqInvSqrt128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t dory_tq_splitmix32(uint32_t x) noexcept {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

__device__ __forceinline__ uint32_t dory_tq_kv_salt(uint32_t vattn, uint32_t kvh) noexcept {
  return dory_tq_splitmix32(vattn * 131u + kvh);
}

__device__ __forceinline__ float dory_tq_fwht_sign(int32_t d, uint32_t salt) noexcept {
  const uint32_t w = ((d < 32) ? kDoryFwhtSign0
                    : (d < 64) ? kDoryFwhtSign1
                    : (d < 96) ? kDoryFwhtSign2
                               : kDoryFwhtSign3) ^ salt;
  return ((w >> static_cast<uint32_t>(d & 31)) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ uint32_t dory_tq4_quantize(float xn) noexcept {
  if (xn >= 0.0f) {
    if (xn >= 1.0992858f) {
      return (xn >= 1.8435318f) ? ((xn >= 2.4008034f) ? 15u : 14u)
                                : ((xn >= 1.4371388f) ? 13u : 12u);
    } else {
      return (xn >= 0.5224037f) ? ((xn >= 0.7995498f) ? 11u : 10u)
                                : ((xn >= 0.2582216f) ? 9u : 8u);
    }
  } else {
    if (xn >= -1.0992858f) {
      return (xn >= -0.5224037f) ? ((xn >= -0.2582216f) ? 7u : 6u)
                                 : ((xn >= -0.7995498f) ? 5u : 4u);
    } else {
      return (xn >= -1.8435318f) ? ((xn >= -1.4371388f) ? 3u : 2u)
                                 : ((xn >= -2.4008034f) ? 1u : 0u);
    }
  }
}

__device__ __forceinline__ float dory_tq4_centroid(uint32_t idx) noexcept {
  static constexpr float kCent[16] = {
      -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
      -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
       0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
       1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
  };
  return kCent[idx & 15u];
}

__device__ __forceinline__ float dory_tq4_lut_init(uint32_t lane) noexcept {
  const uint32_t i = lane & 15u;
  const uint32_t m = (i < 8u) ? (7u - i) : (i - 8u);
  float v = 0.1283950f;
  if (m == 1u) v = 0.3880483f;
  else if (m == 2u) v = 0.6567591f;
  else if (m == 3u) v = 0.9423405f;
  else if (m == 4u) v = 1.2562312f;
  else if (m == 5u) v = 1.6180464f;
  else if (m == 6u) v = 2.0690172f;
  else if (m == 7u) v = 2.7325896f;
  return (i < 8u) ? -v : v;
}

__device__ __forceinline__ void dory_tq_fwht128_warp32(
    float4& v, int32_t lane, bool inverse, uint32_t salt) noexcept {
  const int32_t d4 = lane << 2;
  if (!inverse) {
    v.x *= dory_tq_fwht_sign(d4 + 0, salt);
    v.y *= dory_tq_fwht_sign(d4 + 1, salt);
    v.z *= dory_tq_fwht_sign(d4 + 2, salt);
    v.w *= dory_tq_fwht_sign(d4 + 3, salt);
  }
  {
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
  }
#pragma unroll
  for (int32_t mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float px = __shfl_xor_sync(0xffffffffu, v.x, mask, 32);
    const float py = __shfl_xor_sync(0xffffffffu, v.y, mask, 32);
    const float pz = __shfl_xor_sync(0xffffffffu, v.z, mask, 32);
    const float pw = __shfl_xor_sync(0xffffffffu, v.w, mask, 32);
    v.x = px + sgn * v.x;
    v.y = py + sgn * v.y;
    v.z = pz + sgn * v.z;
    v.w = pw + sgn * v.w;
  }
  v.x *= kDoryTqInvSqrt128;
  v.y *= kDoryTqInvSqrt128;
  v.z *= kDoryTqInvSqrt128;
  v.w *= kDoryTqInvSqrt128;
  if (inverse) {
    v.x *= dory_tq_fwht_sign(d4 + 0, salt);
    v.y *= dory_tq_fwht_sign(d4 + 1, salt);
    v.z *= dory_tq_fwht_sign(d4 + 2, salt);
    v.w *= dory_tq_fwht_sign(d4 + 3, salt);
  }
}

__device__ __forceinline__ uint32_t dory_tq8_round_u8(float x, float sc_f) noexcept {
  const float r = (sc_f > 0.0f) ? (x / sc_f) : 0.0f;
  const int32_t qi = max(-127, min(127, __float2int_rn(r)));
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
}

__device__ __forceinline__ void dory_tq8_quant_store_warp32(
    float4 kv, uint8_t* __restrict__ k_row, uint32_t kvh, int32_t lane, uint32_t salt) noexcept {
  dory_tq_fwht128_warp32(kv, lane, false, salt);
  float amax = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const uint16_t sc_h = f32_to_fp16_bits(fmaxf(amax * (1.0f / 127.0f), 1e-8f));
  const float sc_f = fp16_bits_to_f32(sc_h);
  const uint32_t pk4 = dory_tq8_round_u8(kv.x, sc_f)
                     | (dory_tq8_round_u8(kv.y, sc_f) << 8u)
                     | (dory_tq8_round_u8(kv.z, sc_f) << 16u)
                     | (dory_tq8_round_u8(kv.w, sc_f) << 24u);
  reinterpret_cast<uint32_t*>(k_row + static_cast<size_t>(kvh) * 128ull)[lane] = pk4;
  if (lane == 0) {
    *reinterpret_cast<uint16_t*>(
        k_row + kDoryTq8KScaleOff + static_cast<size_t>(kvh) * 2ull) = sc_h;
  }
}

__device__ __forceinline__ void dory_tq4_quant_store_warp32(
    float4 vv, uint8_t* __restrict__ v_row, uint32_t kvh, int32_t lane, uint32_t salt) noexcept {
  dory_tq_fwht128_warp32(vv, lane, false, salt);
  const float uu = warp_reduce_sum(
      fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w))));
  const float rms = sqrtf(uu * (1.0f / 128.0f));
  uint16_t pk = 0u;
  uint16_t sc_h = 0u;
  if (rms > 1e-12f) {
    const float ir = 1.0f / rms;
    const uint32_t q0 = dory_tq4_quantize(vv.x * ir);
    const uint32_t q1 = dory_tq4_quantize(vv.y * ir);
    const uint32_t q2 = dory_tq4_quantize(vv.z * ir);
    const uint32_t q3 = dory_tq4_quantize(vv.w * ir);
    const float c0 = dory_tq4_centroid(q0);
    const float c1 = dory_tq4_centroid(q1);
    const float c2 = dory_tq4_centroid(q2);
    const float c3 = dory_tq4_centroid(q3);
    const float uz = warp_reduce_sum(
        fmaf(vv.x, c0, fmaf(vv.y, c1, fmaf(vv.z, c2, vv.w * c3))));
    const float zz = warp_reduce_sum(
        fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3))));
    const float alpha = (zz > 1e-12f) ? (uz / zz) : rms;
    pk = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
    sc_h = f32_to_fp16_bits(alpha);
  }
  reinterpret_cast<uint16_t*>(v_row + static_cast<size_t>(kvh) * 64ull)[lane] = pk;
  if (lane == 0) {
    *reinterpret_cast<uint16_t*>(
        v_row + kDoryTq4VScaleOff + static_cast<size_t>(kvh) * 2ull) = sc_h;
  }
}

__device__ __forceinline__ uint32_t dory2_phys_tok(
    uint32_t tok_pos, const int32_t* __restrict__ pt) noexcept {
  return (pt == nullptr) ? tok_pos
                         : ((static_cast<uint32_t>(pt[tok_pos >> 4u]) << 4u) | (tok_pos & 15u));
}

// Shared zero-barrier-in-KV-loop Warp32 split-KV causal NoPE GQA BlendQ decode core.
__device__ __forceinline__ void dory_gqa_decode_blendq_warp32_core(
    const float* __restrict__ q_vec,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_vec,
    const int32_t* __restrict__ page_table,
    uint32_t kvh,
    uint32_t seq_len,
    uint32_t vattn,
    uint32_t tid,
    float* s_m,
    float* s_l,
    float s_o[8][128],
    bool v_is_tq8 = false) noexcept {
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);

  const float4 qv_raw = reinterpret_cast<const float4*>(q_vec)[lane];
  float4 qv = make_float4(
      qv_raw.x * kDoryTqInvSqrt128, qv_raw.y * kDoryTqInvSqrt128,
      qv_raw.z * kDoryTqInvSqrt128, qv_raw.w * kDoryTqInvSqrt128);
  dory_tq_fwht128_warp32(qv, static_cast<int32_t>(lane), false, salt);

  const float lut_c = dory_tq4_lut_init(lane);
  float m_max = -1e38f;
  float l_sum = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t k_head_off = static_cast<size_t>(kvh) * 128ull;
  const size_t k_sc_off = static_cast<size_t>(kDoryTq8KScaleOff) + static_cast<size_t>(kvh) * 2ull;
  const size_t v_row_bytes = v_is_tq8 ? kDoryTq8KRowBytes : kDoryTq4VRowBytes;
  const size_t v_head_off = v_is_tq8 ? k_head_off : (static_cast<size_t>(kvh) * 64ull);
  const size_t v_sc_off =
      static_cast<size_t>(v_is_tq8 ? kDoryTq8KScaleOff : kDoryTq4VScaleOff) + static_cast<size_t>(kvh) * 2ull;

  for (uint32_t tt = wid; tt < seq_len; tt += 8u) {
    const uint32_t phys_tok = dory2_phys_tok(tt, page_table);
    const uint8_t* k_row = k_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
    const uint32_t kpk = reinterpret_cast<const uint32_t*>(k_row + k_head_off)[lane];
    const float k_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(k_row + k_sc_off));
    const float k0 = static_cast<float>(static_cast<int8_t>(kpk & 0xffu));
    const float k1 = static_cast<float>(static_cast<int8_t>((kpk >> 8u) & 0xffu));
    const float k2 = static_cast<float>(static_cast<int8_t>((kpk >> 16u) & 0xffu));
    const float k3 = static_cast<float>(static_cast<int8_t>((kpk >> 24u) & 0xffu));
    const float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))) * k_sc;
    const float score = warp_reduce_sum(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = expf(m_max - m_new);
    const float p = expf(score - m_new);

    const uint8_t* v_row = v_cache + static_cast<size_t>(phys_tok) * v_row_bytes;
    const float v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + v_sc_off));
    const float pv = p * v_sc;
    float c0, c1, c2, c3;
    if (v_is_tq8) {
      const uint32_t vpk4 = reinterpret_cast<const uint32_t*>(v_row + v_head_off)[lane];
      c0 = static_cast<float>(static_cast<int8_t>(vpk4 & 0xffu));
      c1 = static_cast<float>(static_cast<int8_t>((vpk4 >> 8u) & 0xffu));
      c2 = static_cast<float>(static_cast<int8_t>((vpk4 >> 16u) & 0xffu));
      c3 = static_cast<float>(static_cast<int8_t>((vpk4 >> 24u) & 0xffu));
    } else {
      const uint16_t vpk = reinterpret_cast<const uint16_t*>(v_row + v_head_off)[lane];
      c0 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>(vpk & 0xfu), 16);
      c1 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 4u) & 0xfu), 16);
      c2 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 8u) & 0xfu), 16);
      c3 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 12u) & 0xfu), 16);
    }
    acc.x = fmaf(pv, c0, acc.x * alpha);
    acc.y = fmaf(pv, c1, acc.y * alpha);
    acc.z = fmaf(pv, c2, acc.z * alpha);
    acc.w = fmaf(pv, c3, acc.w * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0u) {
    s_m[wid] = m_max;
    s_l[wid] = l_sum;
  }
  reinterpret_cast<float4*>(s_o[wid])[lane] = acc;
  __syncthreads();

  if (wid == 0u) {
    float m_global = s_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m_global = fmaxf(m_global, s_m[w]);
    float l_tot = 0.0f;
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float wt = expf(s_m[w] - m_global);
        l_tot = fmaf(lw, wt, l_tot);
        const float4 sw = reinterpret_cast<const float4*>(s_o[w])[lane];
        ov.x = fmaf(sw.x, wt, ov.x);
        ov.y = fmaf(sw.y, wt, ov.y);
        ov.z = fmaf(sw.z, wt, ov.z);
        ov.w = fmaf(sw.w, wt, ov.w);
      }
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ov.x *= inv;
    ov.y *= inv;
    ov.z *= inv;
    ov.w *= inv;
    dory_tq_fwht128_warp32(ov, static_cast<int32_t>(lane), true, salt);
    reinterpret_cast<float4*>(out_vec)[lane] = ov;
  }
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 1. Conversion & Linear Projection Kernels (BF16 GEMV/MMA, Q8_0, FTQ2)
// ---------------------------------------------------------------------------

__global__ void k_dory2_f32_to_bf16(
    const float* __restrict__ x,
    uint16_t* __restrict__ y_hi,
    uint16_t* __restrict__ y_lo,
    uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    const uint16_t hi = f32_to_bf16_bits(v);
    y_hi[i] = hi;
    y_lo[i] = f32_to_bf16_bits(v - bf16_bits_to_f32(hi));
  }
}

// Vectorized uint4 (8x BF16 = 16B) 2-row-per-warp GEMV (reuses X registers 2x!).
// 4 warps/block = 8 output rows/block. Grid: (ceil(rows/8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint16_t* w_row0 = w_bf16 + static_cast<size_t>(row0) * cols;
  const uint16_t* w_row1 = has1 ? (w_row0 + cols) : w_row0;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if ((cols & 7u) == 0u) {
    const uint32_t n_vec = cols >> 3u;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_row0);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_row1);
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    for (uint32_t v = lane; v < n_vec; v += 32u) {
      const float4 x0 = x_vec[v * 2u];
      const float4 x1 = x_vec[v * 2u + 1u];
      const uint4 p0 = wv0[v];
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu)), x0.x, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x >> 16u)), x0.y, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu)), x0.z, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y >> 16u)), x0.w, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu)), x1.x, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z >> 16u)), x1.y, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu)), x1.z, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w >> 16u)), x1.w, acc0);
      if (has1) {
        const uint4 p1 = wv1[v];
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu)), x0.x, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x >> 16u)), x0.y, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu)), x0.z, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y >> 16u)), x0.w, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu)), x1.x, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z >> 16u)), x1.y, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu)), x1.z, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w >> 16u)), x1.w, acc1);
      }
    }
  } else {
    for (uint32_t k = lane; k < cols; k += 32u) {
      const float xv = x_row[k];
      acc0 = fmaf(bf16_bits_to_f32(w_row0[k]), xv, acc0);
      if (has1) acc1 = fmaf(bf16_bits_to_f32(w_row1[k]), xv, acc1);
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// Tensor Core BF16 GEMM (sm_80 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) for M >= 2.
// Uses exact 2-term BF16 activation split (x = x_hi + x_lo, ~15-bit mantissa precision)
// while loading W_bf16 once per tile, achieving < 5e-3 parity vs FP32 host oracle across 124 layers.
// Computes Y[M, N] = (X_hi[M, K] + X_lo[M, K]) @ W_bf16[N, K]^T (+ bias).
// Tile: BM=64, BN=64, BK=32; Block: 256 (8 warps: 2x4, each warp computes 32x16).
// Grid: (ceil(N/64), ceil(M/64), 1).
__global__ void __launch_bounds__(256) k_dory2_gemm_bf16_mma(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_hi_bf16,
    const uint16_t* __restrict__ x_lo_bf16,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kPadStride = 40u;  // 32 + 8 padding for bank-conflict-free smem

  __shared__ uint16_t sA_hi[kBM][kPadStride];
  __shared__ uint16_t sA_lo[kBM][kPadStride];
  __shared__ uint16_t sB[kBN][kPadStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 2u;   // 0..1 (32 rows per warp)
  const uint32_t wn = wid & 3u;    // 0..3 (16 cols per warp)

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;

  float acc[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  // Each of 256 threads loads 8 uint16s per tile: 64 rows * 4 chunks of 8 = 256.
  const uint32_t load_row = tid >> 2u;         // 0..63
  const uint32_t load_col = (tid & 3u) << 3u;  // 0, 8, 16, 24

  const uint32_t group_id = lane >> 2u;     // 0..7
  const uint32_t tid_in_grp = lane & 3u;    // 0..3

  for (uint32_t k0 = 0u; k0 < K; k0 += kBK) {
    // Load sA_hi[64][32] and sA_lo[64][32]
    {
      const uint32_t gm = block_m + load_row;
      const uint32_t gk = k0 + load_col;
      if (gm < M && gk + 8u <= K) {
        const size_t off = static_cast<size_t>(gm) * K + gk;
        *reinterpret_cast<uint4*>(&sA_hi[load_row][load_col]) =
            *reinterpret_cast<const uint4*>(x_hi_bf16 + off);
        *reinterpret_cast<uint4*>(&sA_lo[load_row][load_col]) =
            *reinterpret_cast<const uint4*>(x_lo_bf16 + off);
      } else {
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const bool ok = (gm < M && gk + c < K);
          const size_t off = static_cast<size_t>(gm) * K + gk + c;
          sA_hi[load_row][load_col + c] = ok ? x_hi_bf16[off] : 0u;
          sA_lo[load_row][load_col + c] = ok ? x_lo_bf16[off] : 0u;
        }
      }
    }
    // Load sB[64][32] from W_bf16[block_n..block_n+63, k0..k0+31]
    {
      const uint32_t gn = block_n + load_row;
      const uint32_t gk = k0 + load_col;
      if (gn < N && gk + 8u <= K) {
        *reinterpret_cast<uint4*>(&sB[load_row][load_col]) =
            *reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(gn) * K + gk);
      } else {
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          sB[load_row][load_col + c] =
              (gn < N && gk + c < K) ? w_bf16[static_cast<size_t>(gn) * K + gk + c] : 0u;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t kk = 0u; kk < kBK; kk += 16u) {
      uint32_t a_hi[2][4];
      uint32_t a_lo[2][4];
      uint32_t b_reg[2][2];

#pragma unroll
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t r0 = wm * 32u + mi * 16u + group_id;
        const uint32_t r1 = r0 + 8u;
        const uint32_t c0 = kk + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        a_hi[mi][0] = *reinterpret_cast<const uint32_t*>(&sA_hi[r0][c0]);
        a_hi[mi][1] = *reinterpret_cast<const uint32_t*>(&sA_hi[r1][c0]);
        a_hi[mi][2] = *reinterpret_cast<const uint32_t*>(&sA_hi[r0][c1]);
        a_hi[mi][3] = *reinterpret_cast<const uint32_t*>(&sA_hi[r1][c1]);
        a_lo[mi][0] = *reinterpret_cast<const uint32_t*>(&sA_lo[r0][c0]);
        a_lo[mi][1] = *reinterpret_cast<const uint32_t*>(&sA_lo[r1][c0]);
        a_lo[mi][2] = *reinterpret_cast<const uint32_t*>(&sA_lo[r0][c1]);
        a_lo[mi][3] = *reinterpret_cast<const uint32_t*>(&sA_lo[r1][c1]);
      }

#pragma unroll
      for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t nr = wn * 16u + ni * 8u + group_id;
        const uint32_t c0 = kk + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[nr][c0]);
        b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[nr][c1]);
      }

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          mma_m16n8k16_bf16_f32(
              acc[mi][ni],
              a_hi[mi][0], a_hi[mi][1], a_hi[mi][2], a_hi[mi][3],
              b_reg[ni][0], b_reg[ni][1],
              acc[mi][ni]);
          mma_m16n8k16_bf16_f32(
              acc[mi][ni],
              a_lo[mi][0], a_lo[mi][1], a_lo[mi][2], a_lo[mi][3],
              b_reg[ni][0], b_reg[ni][1],
              acc[mi][ni]);
        }
      }
    }
    __syncthreads();
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : N;
#pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi) {
    const uint32_t gm0 = block_m + wm * 32u + mi * 16u + group_id;
    const uint32_t gm1 = gm0 + 8u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
      const uint32_t gn0 = block_n + wn * 16u + ni * 8u + tid_in_grp * 2u;
      const uint32_t gn1 = gn0 + 1u;
      const float b0 = (bias != nullptr && gn0 < N) ? bias[gn0] : 0.0f;
      const float b1 = (bias != nullptr && gn1 < N) ? bias[gn1] : 0.0f;
      if (gm0 < M) {
        if (gn0 < N) {
          float* dst = y + static_cast<size_t>(gm0) * stride + col_offset + gn0;
          if (add_mode) *dst += acc[mi][ni][0] + b0;
          else *dst = acc[mi][ni][0] + b0;
        }
        if (gn1 < N) {
          float* dst = y + static_cast<size_t>(gm0) * stride + col_offset + gn1;
          if (add_mode) *dst += acc[mi][ni][1] + b1;
          else *dst = acc[mi][ni][1] + b1;
        }
      }
      if (gm1 < M) {
        if (gn0 < N) {
          float* dst = y + static_cast<size_t>(gm1) * stride + col_offset + gn0;
          if (add_mode) *dst += acc[mi][ni][2] + b0;
          else *dst = acc[mi][ni][2] + b0;
        }
        if (gn1 < N) {
          float* dst = y + static_cast<size_t>(gm1) * stride + col_offset + gn1;
          if (add_mode) *dst += acc[mi][ni][3] + b1;
          else *dst = acc[mi][ni][3] + b1;
        }
      }
    }
  }
#else
  (void)w_bf16; (void)x_hi_bf16; (void)x_lo_bf16; (void)bias; (void)y;
  (void)M; (void)N; (void)K; (void)out_stride; (void)col_offset; (void)add_mode;
#endif
}

// Native Q8_0 (34 bytes per 32-element block: 2-byte fp16 scale + 32 int8s) GEMV/GEMM.
// 4 warps/block = 4 rows/block. Grid: (ceil(rows/4), batch, 1), Block: (128, 1, 1).
__global__ void k_dory2_gemv_q8_0(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + wid;
  const uint32_t m = blockIdx.y;
  if (row >= rows || m >= batch) return;

  const uint32_t blocks_per_row = cols >> 5u;
  const size_t row_byte_base = static_cast<size_t>(row) * blocks_per_row * 34ull;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc = 0.0f;
  for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
    const uint8_t* blk = w_q8 + row_byte_base + static_cast<size_t>(b) * 34ull;
    const uint16_t d_bits =
        static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
    const float d = fp16_bits_to_f32(d_bits);
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
    const float* xb = x_row + (b << 5u);

    float bdot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      bdot = fmaf(static_cast<float>(q[i]), xb[i], bdot);
    }
    acc = fmaf(d, bdot, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    if (bias != nullptr) acc += bias[row];
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst = y + static_cast<size_t>(m) * stride + col_offset + row;
    if (add_mode) *dst += acc;
    else *dst = acc;
  }
}

// FITQ2 1-sided SUH Hadamard-128 input quantizer -> x_q8[M, K_pad] + x_ds[M, K_pad/128].
// Grid: (ceil(K_pad / 1024), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_fitq2_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    uint32_t M,
    uint32_t logical_K,
    uint32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= static_cast<int32_t>(M) || (blk << 7) >= static_cast<int32_t>(K_pad)) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * logical_K;
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 0] * suh_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 1] * suh_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 2] * suh_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 3] * suh_sign_at(suh_bits, c0 + 3)) : 0.0f;
    fwht128_warp(v, lane);
  } else {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? xm[c0 + 0] : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? xm[c0 + 1] : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? xm[c0 + 2] : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? xm[c0 + 3] : 0.0f;
  }

  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, off, 32);
  }
  const uint32_t n_ksup = K_pad >> 7u;
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * n_ksup + blk] = make_float2(d, d * static_cast<float>(qsum));
  }
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * K_pad + (blk << 7) + (lane << 2)) = pk;
}

// Native FITQ2 ("FTQ2": T2=0, T2P5=1, T3=2, T3P5=3, T1P5=4, T5P5=5) GEMV/GEMM.
// Grid: (rows >> 4, batch, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t code_id,
    float centre_f32,
    uint32_t add_mode) {
  const uint32_t tr = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if ((tr << 4u) >= rows || m >= batch) return;

  __shared__ float s_part[8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t n_ksup = K_pad >> 7u;
  const uint32_t tw =
      (code_id == 0u) ? 16u : (code_id == 1u) ? 20u : (code_id == 2u) ? 24u
      : (code_id == 3u) ? 28u : (code_id == 4u) ? 12u : 44u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * tw;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;
  const int8_t* xm_q8 = x_q8 + static_cast<size_t>(m) * K_pad;
  const float2* xm_ds = x_ds + static_cast<size_t>(m) * n_ksup;
  const float k_bias =
      (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);

  float acc = 0.0f;
  switch (code_id) {
    case 0u: acc = fitq2_eval_row_superblocks<0>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 1u: acc = fitq2_eval_row_superblocks<1>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 2u: acc = fitq2_eval_row_superblocks<2>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 3u: acc = fitq2_eval_row_superblocks<3>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 4u: acc = fitq2_eval_row_superblocks<4>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    default: acc = fitq2_eval_row_superblocks<5>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 16, 32);
  if (lane < 16u) {
    s_part[wave][lane] = acc;
  }
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      float val = s_eff[out_n] *
                  (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
                   s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
      if (bias != nullptr) val += bias[out_n];
      const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
      float* dst = y + static_cast<size_t>(m) * stride + col_offset + out_n;
      if (add_mode) *dst += val;
      else *dst = val;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Exact Dory 2.0 Structural / Conditioning / Activation Kernels
// ---------------------------------------------------------------------------

// RMSNorm: y[m, j] = x[m, j] * rsqrt(mean(x^2) + eps) * w[j].
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const float* xm = x + static_cast<size_t>(m) * D;
  float* ym = y + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float v = xm[j];
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    ym[j] = xm[j] * inv * w[j];
  }
}

// Affine loop modulation: out[m, j] = (1 + gamma[j]) * normed[m, j] + beta[j].
// Grid: (ceil(M*D/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_affine_mod(
    const float* __restrict__ normed,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  out[idx] = fmaf(1.0f + gamma[j], normed[idx], beta[j]);
}

// Adapter gate scale: x[m, r] *= adapter_gate[r].
// Grid: (ceil(M*rank/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_adapter_scale(
    float* __restrict__ x,
    const float* __restrict__ adapter_gate,
    uint32_t M,
    uint32_t rank) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * rank;
  if (idx >= total) return;
  x[idx] *= adapter_gate[idx % rank];
}

// Gated residual add: out[m, j] = x[m, j] + (1 + gate[j]) * y[m, j].
// Grid: (ceil(M*D/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_gated_residual(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  out[idx] = fmaf(1.0f + gate[j], y[idx], x[idx]);
}

// Elementwise add: out[i] = a[i] + b[i].
// Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// ReLU-squared in-place: x[i] = max(0, x[i])^2.
// Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_relu2(float* __restrict__ x, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float r = fmaxf(0.0f, x[i]);
    x[i] = r * r;
  }
}

// ---------------------------------------------------------------------------
// 3. Exact Dory 2.0 GDP (Gated DeltaProduct) Kernels
// ---------------------------------------------------------------------------

// Causal depthwise conv1d (k=4) + SiLU + 3-token conv state update.
// Channel layout: [v_dim=9216 | k_dim=1536 | q_dim=512] = 11264.
// conv_w: [channels, 4] FP32 (tap 0 = oldest, tap 3 = current).
// conv_state: [3, channels] FP32 (tap 0 = oldest).
// Handles both prefill (T >= 1) and decode (T = 1) race-free in registers.
// Grid: (ceil(channels/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_gdp_conv1d_silu(
    const float* __restrict__ raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out,
    uint32_t T,
    uint32_t channels) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= channels) return;

  const float* w = conv_w + static_cast<size_t>(ch) * 4u;
  const float w0 = w[0];
  const float w1 = w[1];
  const float w2 = w[2];
  const float w3 = w[3];

  float s0 = conv_state[static_cast<size_t>(0u) * channels + ch];
  float s1 = conv_state[static_cast<size_t>(1u) * channels + ch];
  float s2 = conv_state[static_cast<size_t>(2u) * channels + ch];

  for (uint32_t t = 0u; t < T; ++t) {
    const float cur = raw[static_cast<size_t>(t) * channels + ch];
    float acc = s0 * w0;
    acc = fmaf(s1, w1, acc);
    acc = fmaf(s2, w2, acc);
    acc = fmaf(cur, w3, acc);
    conv_out[static_cast<size_t>(t) * channels + ch] = dory_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }

  conv_state[static_cast<size_t>(0u) * channels + ch] = s0;
  conv_state[static_cast<size_t>(1u) * channels + ch] = s1;
  conv_state[static_cast<size_t>(2u) * channels + ch] = s2;
}

// L2-normalize q (8 heads x 64, scale 1/(sqrt(sq+1e-6)*sqrt(64))) and
// k (3*8 heads x 64, scale 1/sqrt(sq+1e-6)) from conv_out[T, channels].
// Grid: (32, T, 1), Block: (64, 1, 1).
__global__ void k_dory2_gdp_qk_norm(
    const float* __restrict__ conv_out,
    float* __restrict__ q_norm,
    float* __restrict__ k_norm,
    uint32_t T,
    uint32_t channels,
    uint32_t k_offset,
    uint32_t q_offset) {
  const uint32_t head = blockIdx.x;  // 0..7 => q, 8..31 => k (24 heads)
  const uint32_t t = blockIdx.y;
  const uint32_t d = threadIdx.x;    // 0..63
  if (t >= T || d >= 64u) return;

  __shared__ float s_warp[2];
  const float* src_row = conv_out + static_cast<size_t>(t) * channels;
  const bool is_q = (head < 8u);
  const float x = is_q ? src_row[q_offset + head * 64u + d]
                       : src_row[k_offset + (head - 8u) * 64u + d];

  float sq = warp_reduce_sum(x * x);
  if ((d & 31u) == 0u) s_warp[d >> 5u] = sq;
  __syncthreads();
  const float total_sq = s_warp[0] + s_warp[1];
  const float scale = is_q ? (rsqrtf(total_sq + 1e-6f) * 0.125f) : rsqrtf(total_sq + 1e-6f);
  const float y = x * scale;

  if (is_q) {
    q_norm[(static_cast<size_t>(t) * 8u + head) * 64u + d] = y;
  } else {
    k_norm[(static_cast<size_t>(t) * 24u + (head - 8u)) * 64u + d] = y;
  }
}

// Compute GDP decay and beta scalars for T tokens:
//   decay[t, vh] = exp(-exp(A_log[vh]) * softplus(a[t, vh] + dt_bias[vh]))
//   beta[t, u, vh] = sigmoid(b[t, u, vh])
// Grid: (ceil(T * 288 / 256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_gdp_scalars(
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    uint32_t T) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_beta = T * static_cast<uint32_t>(kDoryGdpUpdates * kDoryGdpValueHeads);
  if (idx < total_beta) {
    beta_out[idx] = dory_sigmoid(b_raw[idx]);
  }
  const uint32_t total_decay = T * static_cast<uint32_t>(kDoryGdpValueHeads);
  if (idx < total_decay) {
    const uint32_t vh = idx % static_cast<uint32_t>(kDoryGdpValueHeads);
    decay_out[idx] = expf(-expf(a_log[vh]) * dory_softplus(a_raw[idx] + dt_bias[vh]));
  }
}

// Exact 3-Householder recurrent GDP scan over S[96, 64, 32] in FP32 registers.
// Zero-barrier 1-Warp32 design: col=threadIdx.x (0..31), float lane[64] in registers, 0 SMEM, 0 __syncthreads().
// Grid: (96, 1, 1), Block: (32, 1, 1).
__global__ void __launch_bounds__(32) k_dory2_gdp_scan(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_conv,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ state_s,
    float* __restrict__ readout_out,
    uint32_t T,
    uint32_t v_stride) {
  const int vh = static_cast<int>(blockIdx.x);
  if (vh >= kDoryGdpValueHeads) return;
  const int kh = vh / kDoryGdpGroupSize;
  const int col = static_cast<int>(threadIdx.x);  // 0..31

  float* sh = state_s + static_cast<size_t>(vh) * kDoryGdpKeyDim * kDoryGdpValueDim;
  float lane[kDoryGdpKeyDim];
#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
    lane[kd] = sh[kd * kDoryGdpValueDim + col];
  }

  for (uint32_t t = 0u; t < T; ++t) {
    const float dec = decay[static_cast<size_t>(t) * kDoryGdpValueHeads + vh];
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
      lane[kd] *= dec;
    }

    const float* v_row = v_conv + static_cast<size_t>(t) * v_stride;
#pragma unroll
    for (int u = 0; u < kDoryGdpUpdates; ++u) {
      const size_t sub = static_cast<size_t>(t) * kDoryGdpUpdates + u;
      const float4* k4 = reinterpret_cast<const float4*>(
          k_norm + (sub * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim);
      float sk = 0.0f;
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const float4 kv = k4[m];
        const int kd0 = m << 2;
        sk = fmaf(lane[kd0 + 0], kv.x, sk);
        sk = fmaf(lane[kd0 + 1], kv.y, sk);
        sk = fmaf(lane[kd0 + 2], kv.z, sk);
        sk = fmaf(lane[kd0 + 3], kv.w, sk);
      }
      const float target = v_row[(u * kDoryGdpValueHeads + vh) * kDoryGdpValueDim + col];
      const float b = beta[sub * kDoryGdpValueHeads + vh];
      const float delta = b * (target - sk);
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const float4 kv = k4[m];
        const int kd0 = m << 2;
        lane[kd0 + 0] = fmaf(delta, kv.x, lane[kd0 + 0]);
        lane[kd0 + 1] = fmaf(delta, kv.y, lane[kd0 + 1]);
        lane[kd0 + 2] = fmaf(delta, kv.z, lane[kd0 + 2]);
        lane[kd0 + 3] = fmaf(delta, kv.w, lane[kd0 + 3]);
      }
    }

    const float4* q4 = reinterpret_cast<const float4*>(
        q_norm + (static_cast<size_t>(t) * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim);
    float ro = 0.0f;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const float4 qv = q4[m];
      const int kd0 = m << 2;
      ro = fmaf(lane[kd0 + 0], qv.x, ro);
      ro = fmaf(lane[kd0 + 1], qv.y, ro);
      ro = fmaf(lane[kd0 + 2], qv.z, ro);
      ro = fmaf(lane[kd0 + 3], qv.w, ro);
    }
    readout_out[(static_cast<size_t>(t) * kDoryGdpValueHeads + vh) * kDoryGdpValueDim + col] = ro;
  }

#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
    sh[kd * kDoryGdpValueDim + col] = lane[kd];
  }
}

// Per key-head group (12*32 = 384 dims) gated RMSNorm:
//   y = readout * silu(z), RMSNorm(y, eps), scale by norm_w.
// Grid: (8, T, 1), Block: (256, 1, 1).
__global__ void k_dory2_gdp_gated_rmsnorm(
    const float* __restrict__ readout,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t T,
    float eps) {
  constexpr uint32_t kGroupWidth = 384u;
  const uint32_t kh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (kh >= static_cast<uint32_t>(kDoryGdpKeyHeads) || t >= T) return;

  const size_t base = static_cast<size_t>(t) * kDoryHidden + kh * kGroupWidth;
  const float* nw = norm_w + kh * kGroupWidth;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < kGroupWidth; j += blockDim.x) {
    const float g = readout[base + j] * dory_silu(z[base + j]);
    out[base + j] = g;
    sq = fmaf(g, g, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(kGroupWidth) + eps);
  for (uint32_t j = threadIdx.x; j < kGroupWidth; j += blockDim.x) {
    out[base + j] *= inv * nw[j];
  }
}

// ---------------------------------------------------------------------------
// 4. Full NoPE Causal GQA Attention (24Q:8KV, head_dim=128, FP16 KV Cache)
// ---------------------------------------------------------------------------

// Append T tokens of K, V (FP32) into FP16 KV cache starting at `pos`.
// Grid: (ceil(T * kv_dim / 256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_kv_append_fp16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t kv_dim) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = T * kv_dim;
  if (idx >= total) return;
  const uint32_t t = idx / kv_dim;
  const uint32_t d = idx % kv_dim;
  const size_t dst = static_cast<size_t>(pos + t) * kv_dim + d;
  k_cache[dst] = f32_to_fp16_bits(k_in[idx]);
  v_cache[dst] = f32_to_fp16_bits(v_in[idx]);
}

// Fast zero-barrier-in-KV-loop Warp32 split-KV causal NoPE GQA decode attention.
// Grid: (24, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, pos + t + 1u, threadIdx.x, s_m, s_l, s_o);
}

// Legacy entrypoint upgraded to the same zero-barrier Warp32 split-KV core.
// Grid: (24, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, pos + t + 1u, threadIdx.x, s_m, s_l, s_o);
}

// Tiled Ampere Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) FlashAttention-2
// Prefill for causal NoPE GQA (24Q:8KV, head_dim=128, scale 1/sqrt(128), T >= 16).
// 1 Block = 1 KV head x 3 GQA heads (3 warps = 96 threads) x BM=16 queries = 48 query rows
// sharing ONE BN=32 FP16 K/V SMEM tile (uint4 coalesced loads, 0 SMEM for S/P, causal early-exit).
// Grid: (8, ceil(T / 16), 1), Block: (96, 1, 1).
__global__ void __launch_bounds__(96) k_dory2_gqa_prefill_fa2(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
  const uint32_t kvh = blockIdx.x;
  const uint32_t t0 = blockIdx.y * 16u;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || t0 >= T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;   // 0..2 (one warp per GQA head in the 3:1 group)
  const uint32_t lane = tid & 31u;
  const uint32_t group_id = lane >> 2u;    // 0..7
  const uint32_t tid_in_grp = lane & 3u;   // 0..3
  const uint32_t qh = kvh * 3u + wid;

  // 136 uint16s/row = 272 bytes = 17*16 bytes (uint4 aligned + 0-way bank conflict on sK).
  __shared__ uint16_t sK[32][136];
  __shared__ uint16_t sV[32][136];

  // Load this warp's [16, 128] scaled Q tile directly into MMA A-fragment registers (32 uint32s).
  uint32_t q_reg[8][4];
  const uint32_t r0 = group_id;
  const uint32_t r1 = group_id + 8u;
  const bool has_r0 = (t0 + r0 < T);
  const bool has_r1 = (t0 + r1 < T);
  const float* qp0 = has_r0
      ? (q + (static_cast<size_t>(t0 + r0) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim)
      : nullptr;
  const float* qp1 = has_r1
      ? (q + (static_cast<size_t>(t0 + r1) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim)
      : nullptr;

#pragma unroll
  for (uint32_t kb = 0u; kb < 8u; ++kb) {
    const uint32_t c0 = kb * 16u + tid_in_grp * 2u;
    const uint32_t c1 = c0 + 8u;
    if (has_r0) {
      const float2 f00 = *reinterpret_cast<const float2*>(qp0 + c0);
      const float2 f01 = *reinterpret_cast<const float2*>(qp0 + c1);
      q_reg[kb][0] = pack_f32x2_to_f16x2(f00.x * kScale, f00.y * kScale);
      q_reg[kb][2] = pack_f32x2_to_f16x2(f01.x * kScale, f01.y * kScale);
    } else {
      q_reg[kb][0] = 0u;
      q_reg[kb][2] = 0u;
    }
    if (has_r1) {
      const float2 f10 = *reinterpret_cast<const float2*>(qp1 + c0);
      const float2 f11 = *reinterpret_cast<const float2*>(qp1 + c1);
      q_reg[kb][1] = pack_f32x2_to_f16x2(f10.x * kScale, f10.y * kScale);
      q_reg[kb][3] = pack_f32x2_to_f16x2(f11.x * kScale, f11.y * kScale);
    } else {
      q_reg[kb][1] = 0u;
      q_reg[kb][3] = 0u;
    }
  }

  float o_acc[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o_acc[db][0] = 0.0f;
    o_acc[db][1] = 0.0f;
    o_acc[db][2] = 0.0f;
    o_acc[db][3] = 0.0f;
  }
  float m_max0 = -1e38f, l_sum0 = 0.0f;
  float m_max1 = -1e38f, l_sum1 = 0.0f;

  const uint32_t q_pos0 = pos + t0 + r0;
  const uint32_t q_pos1 = pos + t0 + r1;
  const uint32_t max_q_pos = pos + min(t0 + 15u, T - 1u);
  const uint32_t kv_stride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);
  const size_t kv_head_off = static_cast<size_t>(kvh) * kDoryAttnHeadDim;

  for (uint32_t kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Coalesced uint4 load of BN=32 FP16 K and V rows into SMEM (512 uint4s across 96 threads).
    for (uint32_t idx = tid; idx < 512u; idx += 96u) {
      const uint32_t row = idx >> 4u;
      const uint32_t col = (idx & 15u) << 3u;
      const uint32_t kv_pos = kv0 + row;
      uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv_v = make_uint4(0u, 0u, 0u, 0u);
      if (kv_pos <= max_q_pos) {
        const size_t base = static_cast<size_t>(kv_pos) * kv_stride + kv_head_off + col;
        kv_v = *reinterpret_cast<const uint4*>(k_cache + base);
        vv_v = *reinterpret_cast<const uint4*>(v_cache + base);
      }
      *reinterpret_cast<uint4*>(&sK[row][col]) = kv_v;
      *reinterpret_cast<uint4*>(&sV[row][col]) = vv_v;
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 128] @ K_tile[32, 128]^T via mma.m16n8k16.f16
    float s_tile[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s_tile[nb][0] = 0.0f;
      s_tile[nb][1] = 0.0f;
      s_tile[nb][2] = 0.0f;
      s_tile[nb][3] = 0.0f;
    }
#pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
      const uint32_t c0 = kb * 16u + tid_in_grp * 2u;
      const uint32_t c1 = c0 + 8u;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t kr = nb * 8u + group_id;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kr][c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kr][c1]);
        mma_m16n8k16_f16_f32(
            s_tile[nb],
            q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3],
            b0, b1, s_tile[nb]);
      }
    }

    // 2. Branchless warp-convergent online softmax in registers (4-lane quad reductions, 0 SMEM).
    // All 32 warp lanes participate unconditionally in __shfl_xor_sync(0xffffffffu, ...).
    uint32_t p0_a[4];
    uint32_t p1_a[4];

    // Row r0 = group_id
    {
      float rmax0 = -1e38f;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        if (k0 > q_pos0 || k0 > max_q_pos) s_tile[nb][0] = -1e38f;
        if (k1 > q_pos0 || k1 > max_q_pos) s_tile[nb][1] = -1e38f;
        rmax0 = fmaxf(rmax0, fmaxf(s_tile[nb][0], s_tile[nb][1]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      const bool row0_active = (kv0 <= q_pos0);
      const float m_new0 = row0_active ? fmaxf(m_max0, rmax0) : m_max0;
      const float alpha0 = row0_active ? expf(m_max0 - m_new0) : 1.0f;
      float rsum0 = 0.0f;
      float pv0[4][2];
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        pv0[nb][0] = (k0 <= q_pos0 && k0 <= max_q_pos) ? expf(s_tile[nb][0] - m_new0) : 0.0f;
        pv0[nb][1] = (k1 <= q_pos0 && k1 <= max_q_pos) ? expf(s_tile[nb][1] - m_new0) : 0.0f;
        rsum0 += pv0[nb][0] + pv0[nb][1];
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      l_sum0 = l_sum0 * alpha0 + rsum0;
      m_max0 = m_new0;
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        o_acc[db][0] *= alpha0;
        o_acc[db][1] *= alpha0;
      }
      p0_a[0] = pack_f32x2_to_f16x2(pv0[0][0], pv0[0][1]);
      p0_a[2] = pack_f32x2_to_f16x2(pv0[1][0], pv0[1][1]);
      p1_a[0] = pack_f32x2_to_f16x2(pv0[2][0], pv0[2][1]);
      p1_a[2] = pack_f32x2_to_f16x2(pv0[3][0], pv0[3][1]);
    }

    // Row r1 = group_id + 8
    {
      float rmax1 = -1e38f;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        if (k0 > q_pos1 || k0 > max_q_pos) s_tile[nb][2] = -1e38f;
        if (k1 > q_pos1 || k1 > max_q_pos) s_tile[nb][3] = -1e38f;
        rmax1 = fmaxf(rmax1, fmaxf(s_tile[nb][2], s_tile[nb][3]));
      }
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
      const bool row1_active = (kv0 <= q_pos1);
      const float m_new1 = row1_active ? fmaxf(m_max1, rmax1) : m_max1;
      const float alpha1 = row1_active ? expf(m_max1 - m_new1) : 1.0f;
      float rsum1 = 0.0f;
      float pv1[4][2];
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        pv1[nb][0] = (k0 <= q_pos1 && k0 <= max_q_pos) ? expf(s_tile[nb][2] - m_new1) : 0.0f;
        pv1[nb][1] = (k1 <= q_pos1 && k1 <= max_q_pos) ? expf(s_tile[nb][3] - m_new1) : 0.0f;
        rsum1 += pv1[nb][0] + pv1[nb][1];
      }
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
      l_sum1 = l_sum1 * alpha1 + rsum1;
      m_max1 = m_new1;
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        o_acc[db][2] *= alpha1;
        o_acc[db][3] *= alpha1;
      }
      p0_a[1] = pack_f32x2_to_f16x2(pv1[0][0], pv1[0][1]);
      p0_a[3] = pack_f32x2_to_f16x2(pv1[1][0], pv1[1][1]);
      p1_a[1] = pack_f32x2_to_f16x2(pv1[2][0], pv1[2][1]);
      p1_a[3] = pack_f32x2_to_f16x2(pv1[3][0], pv1[3][1]);
    }

    // 3. O[16, 128] += P[16, 32] @ V_tile[32, 128] via mma.m16n8k16.f16
    const uint32_t k_sub0 = tid_in_grp * 2u;
    const uint32_t k_sub1 = k_sub0 + 8u;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t d = db * 8u + group_id;
      const uint32_t vb00 =
          static_cast<uint32_t>(sV[k_sub0][d]) | (static_cast<uint32_t>(sV[k_sub0 + 1u][d]) << 16u);
      const uint32_t vb01 =
          static_cast<uint32_t>(sV[k_sub1][d]) | (static_cast<uint32_t>(sV[k_sub1 + 1u][d]) << 16u);
      mma_m16n8k16_f16_f32(
          o_acc[db], p0_a[0], p0_a[1], p0_a[2], p0_a[3], vb00, vb01, o_acc[db]);
      if (kv0 + 16u <= max_q_pos) {
        const uint32_t vb10 =
            static_cast<uint32_t>(sV[16u + k_sub0][d]) |
            (static_cast<uint32_t>(sV[16u + k_sub0 + 1u][d]) << 16u);
        const uint32_t vb11 =
            static_cast<uint32_t>(sV[16u + k_sub1][d]) |
            (static_cast<uint32_t>(sV[16u + k_sub1 + 1u][d]) << 16u);
        mma_m16n8k16_f16_f32(
            o_acc[db], p1_a[0], p1_a[1], p1_a[2], p1_a[3], vb10, vb11, o_acc[db]);
      }
    }
    __syncthreads();
  }

  // Write normalized FP32 output rows.
  if (has_r0) {
    const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
    float* dst0 = out + (static_cast<size_t>(t0 + r0) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t c = db * 8u + tid_in_grp * 2u;
      *reinterpret_cast<float2*>(dst0 + c) = make_float2(o_acc[db][0] * inv0, o_acc[db][1] * inv0);
    }
  }
  if (has_r1) {
    const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
    float* dst1 = out + (static_cast<size_t>(t0 + r1) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t c = db * 8u + tid_in_grp * 2u;
      *reinterpret_cast<float2*>(dst1 + c) = make_float2(o_acc[db][2] * inv1, o_acc[db][3] * inv1);
    }
  }
#else
  (void)q; (void)k_cache; (void)v_cache; (void)out; (void)T; (void)pos;
#endif
}

// ---------------------------------------------------------------------------
// 4b. Full NoPE Causal GQA Attention — BlendQ KV (K=TQ8 1040B/tok, V=TQ4 528B/tok)
// ---------------------------------------------------------------------------

// Append T tokens of K (FP32 -> TQ8) and V (FP32 -> TQ4) at `pos`.
// Grid: (8, T, 1), Block: (64, 1, 1) — warp 0 encodes K, warp 1 encodes V in parallel.
__global__ void __launch_bounds__(64) k_dory2_kv_append_blendq(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t kvh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || t >= T) return;
  const uint32_t wid = threadIdx.x >> 5u;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);
  const uint32_t phys_tok = dory2_phys_tok(pos + t, page_table);
  const size_t in_off = (static_cast<size_t>(t) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  if (wid == 0u) {
    const float4 kv = reinterpret_cast<const float4*>(k_in + in_off)[lane];
    uint8_t* k_row = k_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
    dory_tq8_quant_store_warp32(kv, k_row, kvh, lane, salt);
  } else {
    const float4 vv = reinterpret_cast<const float4*>(v_in + in_off)[lane];
    uint8_t* v_row = v_cache + static_cast<size_t>(phys_tok) * kDoryTq4VRowBytes;
    dory_tq4_quant_store_warp32(vv, v_row, kvh, lane, salt);
  }
}

// Fast zero-barrier-in-KV-loop Warp32 split-KV causal NoPE GQA BlendQ decode attention.
// Grid: (24, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, threadIdx.x, s_m, s_l, s_o);
}

// Legacy entrypoint mirroring k_dory2_gqa_decode_fast_blendq.
// Grid: (24, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, threadIdx.x, s_m, s_l, s_o);
}

// Tiled Ampere Tensor Core (mma.m16n8k16.f16) FlashAttention-2 Prefill for BlendQ KV (T >= 16).
// Rotates Q ONCE via FWHT-128 on entry, unpacks BN=32 TQ8 K / TQ4 V into SMEM for Tensor Core
// QK^T and PV, and inverse-rotates O ONCE via FWHT-128 on exit reusing aliased SMEM.
// Grid: (8, ceil(T / 16), 1), Block: (96, 1, 1).
__device__ __forceinline__ void dory_gqa_prefill_fa2_tq_impl(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table,
    bool v_is_tq8) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t kvh = blockIdx.x;
  const uint32_t t0 = blockIdx.y * 16u;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || t0 >= T) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;         // 0..2 (one warp per GQA head in the 3:1 group)
  const uint32_t lane = tid & 31u;
  const uint32_t group_id = lane >> 2u;   // 0..7
  const uint32_t tid_in_grp = lane & 3u;  // 0..3
  const uint32_t qh = kvh * 3u + wid;
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);

  __shared__ union {
    struct {
      uint16_t sK[32][136];
      uint16_t sV[32][136];
    } kv;
    uint16_t sQ[3][16][136];
    float sO[3][16][128];
  } sm;

  // Rotate all 16 query rows of this warp ONCE at entry and stage into sm.sQ[wid].
  for (uint32_t m = 0u; m < 16u; ++m) {
    uint2 qh2 = make_uint2(0u, 0u);
    if (t0 + m < T) {
      const float* qp = q + (static_cast<size_t>(t0 + m) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
      const float4 raw = reinterpret_cast<const float4*>(qp)[lane];
      float4 qv = make_float4(
          raw.x * kDoryTqInvSqrt128, raw.y * kDoryTqInvSqrt128,
          raw.z * kDoryTqInvSqrt128, raw.w * kDoryTqInvSqrt128);
      dory_tq_fwht128_warp32(qv, static_cast<int32_t>(lane), false, salt);
      qh2.x = pack_f32x2_to_f16x2(qv.x, qv.y);
      qh2.y = pack_f32x2_to_f16x2(qv.z, qv.w);
    }
    reinterpret_cast<uint2*>(sm.sQ[wid][m])[lane] = qh2;
  }
  __syncwarp();

  // Load this warp's [16, 128] rotated Q tile into MMA A-fragment registers (32 uint32s).
  uint32_t q_reg[8][4];
  const uint32_t r0 = group_id;
  const uint32_t r1 = group_id + 8u;
  const bool has_r0 = (t0 + r0 < T);
  const bool has_r1 = (t0 + r1 < T);
#pragma unroll
  for (uint32_t kb = 0u; kb < 8u; ++kb) {
    const uint32_t c0 = kb * 16u + tid_in_grp * 2u;
    const uint32_t c1 = c0 + 8u;
    q_reg[kb][0] = *reinterpret_cast<const uint32_t*>(&sm.sQ[wid][r0][c0]);
    q_reg[kb][2] = *reinterpret_cast<const uint32_t*>(&sm.sQ[wid][r0][c1]);
    q_reg[kb][1] = *reinterpret_cast<const uint32_t*>(&sm.sQ[wid][r1][c0]);
    q_reg[kb][3] = *reinterpret_cast<const uint32_t*>(&sm.sQ[wid][r1][c1]);
  }
  __syncthreads();

  float o_acc[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o_acc[db][0] = 0.0f;
    o_acc[db][1] = 0.0f;
    o_acc[db][2] = 0.0f;
    o_acc[db][3] = 0.0f;
  }
  float m_max0 = -1e38f, l_sum0 = 0.0f;
  float m_max1 = -1e38f, l_sum1 = 0.0f;

  const float lut_c = dory_tq4_lut_init(lane);
  const uint32_t q_pos0 = pos + t0 + r0;
  const uint32_t q_pos1 = pos + t0 + r1;
  const uint32_t max_q_pos = pos + min(t0 + 15u, T - 1u);
  const size_t k_head_off = static_cast<size_t>(kvh) * 128ull;
  const size_t k_sc_off = static_cast<size_t>(kDoryTq8KScaleOff) + static_cast<size_t>(kvh) * 2ull;
  const size_t v_head_off = static_cast<size_t>(kvh) * 64ull;
  const size_t v_sc_off = static_cast<size_t>(kDoryTq4VScaleOff) + static_cast<size_t>(kvh) * 2ull;

  for (uint32_t kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Warp-strided unpack of BN=32 TQ8 K and TQ4 V rows into FP16 SMEM tiles (100% active warp).
    for (uint32_t row = wid; row < 32u; row += 3u) {
      const uint32_t kv_pos = kv0 + row;
      uint2 kv_h = make_uint2(0u, 0u);
      uint2 vv_h = make_uint2(0u, 0u);
      if (kv_pos <= max_q_pos) {
        const uint32_t phys_tok = dory2_phys_tok(kv_pos, page_table);
        const uint8_t* k_row = k_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
        const uint32_t kpk = reinterpret_cast<const uint32_t*>(k_row + k_head_off)[lane];
        const float k_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(k_row + k_sc_off));
        const float k0 = static_cast<float>(static_cast<int8_t>(kpk & 0xffu)) * k_sc;
        const float k1 = static_cast<float>(static_cast<int8_t>((kpk >> 8u) & 0xffu)) * k_sc;
        const float k2 = static_cast<float>(static_cast<int8_t>((kpk >> 16u) & 0xffu)) * k_sc;
        const float k3 = static_cast<float>(static_cast<int8_t>((kpk >> 24u) & 0xffu)) * k_sc;
        kv_h.x = pack_f32x2_to_f16x2(k0, k1);
        kv_h.y = pack_f32x2_to_f16x2(k2, k3);

        float v0, v1, v2, v3;
        if (v_is_tq8) {
          const uint8_t* v_row = v_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
          const uint32_t vpk4 = reinterpret_cast<const uint32_t*>(v_row + k_head_off)[lane];
          const float v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + k_sc_off));
          v0 = static_cast<float>(static_cast<int8_t>(vpk4 & 0xffu)) * v_sc;
          v1 = static_cast<float>(static_cast<int8_t>((vpk4 >> 8u) & 0xffu)) * v_sc;
          v2 = static_cast<float>(static_cast<int8_t>((vpk4 >> 16u) & 0xffu)) * v_sc;
          v3 = static_cast<float>(static_cast<int8_t>((vpk4 >> 24u) & 0xffu)) * v_sc;
        } else {
          const uint8_t* v_row = v_cache + static_cast<size_t>(phys_tok) * kDoryTq4VRowBytes;
          const uint16_t vpk = reinterpret_cast<const uint16_t*>(v_row + v_head_off)[lane];
          const float v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + v_sc_off));
          v0 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>(vpk & 0xfu), 16) * v_sc;
          v1 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 4u) & 0xfu), 16) * v_sc;
          v2 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 8u) & 0xfu), 16) * v_sc;
          v3 = __shfl_sync(0xffffffffu, lut_c, static_cast<int>((vpk >> 12u) & 0xfu), 16) * v_sc;
        }
        vv_h.x = pack_f32x2_to_f16x2(v0, v1);
        vv_h.y = pack_f32x2_to_f16x2(v2, v3);
      }
      reinterpret_cast<uint2*>(sm.kv.sK[row])[lane] = kv_h;
      reinterpret_cast<uint2*>(sm.kv.sV[row])[lane] = vv_h;
    }
    __syncthreads();

    // 1. S[16, 32] = Q[16, 128] @ K_tile[32, 128]^T via mma.m16n8k16.f16
    float s_tile[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s_tile[nb][0] = 0.0f;
      s_tile[nb][1] = 0.0f;
      s_tile[nb][2] = 0.0f;
      s_tile[nb][3] = 0.0f;
    }
#pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
      const uint32_t c0 = kb * 16u + tid_in_grp * 2u;
      const uint32_t c1 = c0 + 8u;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t kr = nb * 8u + group_id;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.sK[kr][c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.sK[kr][c1]);
        mma_m16n8k16_f16_f32(
            s_tile[nb],
            q_reg[kb][0], q_reg[kb][1], q_reg[kb][2], q_reg[kb][3],
            b0, b1, s_tile[nb]);
      }
    }

    // 2. Branchless warp-convergent online softmax in registers
    uint32_t p0_a[4];
    uint32_t p1_a[4];

    {
      float rmax0 = -1e38f;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        if (k0 > q_pos0 || k0 > max_q_pos) s_tile[nb][0] = -1e38f;
        if (k1 > q_pos0 || k1 > max_q_pos) s_tile[nb][1] = -1e38f;
        rmax0 = fmaxf(rmax0, fmaxf(s_tile[nb][0], s_tile[nb][1]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      const bool row0_active = (kv0 <= q_pos0);
      const float m_new0 = row0_active ? fmaxf(m_max0, rmax0) : m_max0;
      const float alpha0 = row0_active ? expf(m_max0 - m_new0) : 1.0f;
      float rsum0 = 0.0f;
      float pv0[4][2];
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        pv0[nb][0] = (k0 <= q_pos0 && k0 <= max_q_pos) ? expf(s_tile[nb][0] - m_new0) : 0.0f;
        pv0[nb][1] = (k1 <= q_pos0 && k1 <= max_q_pos) ? expf(s_tile[nb][1] - m_new0) : 0.0f;
        rsum0 += pv0[nb][0] + pv0[nb][1];
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      l_sum0 = l_sum0 * alpha0 + rsum0;
      m_max0 = m_new0;
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        o_acc[db][0] *= alpha0;
        o_acc[db][1] *= alpha0;
      }
      p0_a[0] = pack_f32x2_to_f16x2(pv0[0][0], pv0[0][1]);
      p0_a[2] = pack_f32x2_to_f16x2(pv0[1][0], pv0[1][1]);
      p1_a[0] = pack_f32x2_to_f16x2(pv0[2][0], pv0[2][1]);
      p1_a[2] = pack_f32x2_to_f16x2(pv0[3][0], pv0[3][1]);
    }

    {
      float rmax1 = -1e38f;
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        if (k0 > q_pos1 || k0 > max_q_pos) s_tile[nb][2] = -1e38f;
        if (k1 > q_pos1 || k1 > max_q_pos) s_tile[nb][3] = -1e38f;
        rmax1 = fmaxf(rmax1, fmaxf(s_tile[nb][2], s_tile[nb][3]));
      }
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
      const bool row1_active = (kv0 <= q_pos1);
      const float m_new1 = row1_active ? fmaxf(m_max1, rmax1) : m_max1;
      const float alpha1 = row1_active ? expf(m_max1 - m_new1) : 1.0f;
      float rsum1 = 0.0f;
      float pv1[4][2];
#pragma unroll
      for (uint32_t nb = 0u; nb < 4u; ++nb) {
        const uint32_t k0 = kv0 + nb * 8u + tid_in_grp * 2u;
        const uint32_t k1 = k0 + 1u;
        pv1[nb][0] = (k0 <= q_pos1 && k0 <= max_q_pos) ? expf(s_tile[nb][2] - m_new1) : 0.0f;
        pv1[nb][1] = (k1 <= q_pos1 && k1 <= max_q_pos) ? expf(s_tile[nb][3] - m_new1) : 0.0f;
        rsum1 += pv1[nb][0] + pv1[nb][1];
      }
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
      l_sum1 = l_sum1 * alpha1 + rsum1;
      m_max1 = m_new1;
#pragma unroll
      for (int db = 0; db < 16; ++db) {
        o_acc[db][2] *= alpha1;
        o_acc[db][3] *= alpha1;
      }
      p0_a[1] = pack_f32x2_to_f16x2(pv1[0][0], pv1[0][1]);
      p0_a[3] = pack_f32x2_to_f16x2(pv1[1][0], pv1[1][1]);
      p1_a[1] = pack_f32x2_to_f16x2(pv1[2][0], pv1[2][1]);
      p1_a[3] = pack_f32x2_to_f16x2(pv1[3][0], pv1[3][1]);
    }

    // 3. O[16, 128] += P[16, 32] @ V_tile[32, 128] via mma.m16n8k16.f16
    const uint32_t k_sub0 = tid_in_grp * 2u;
    const uint32_t k_sub1 = k_sub0 + 8u;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t d = db * 8u + group_id;
      const uint32_t vb00 =
          static_cast<uint32_t>(sm.kv.sV[k_sub0][d]) |
          (static_cast<uint32_t>(sm.kv.sV[k_sub0 + 1u][d]) << 16u);
      const uint32_t vb01 =
          static_cast<uint32_t>(sm.kv.sV[k_sub1][d]) |
          (static_cast<uint32_t>(sm.kv.sV[k_sub1 + 1u][d]) << 16u);
      mma_m16n8k16_f16_f32(
          o_acc[db], p0_a[0], p0_a[1], p0_a[2], p0_a[3], vb00, vb01, o_acc[db]);
      if (kv0 + 16u <= max_q_pos) {
        const uint32_t vb10 =
            static_cast<uint32_t>(sm.kv.sV[16u + k_sub0][d]) |
            (static_cast<uint32_t>(sm.kv.sV[16u + k_sub0 + 1u][d]) << 16u);
        const uint32_t vb11 =
            static_cast<uint32_t>(sm.kv.sV[16u + k_sub1][d]) |
            (static_cast<uint32_t>(sm.kv.sV[16u + k_sub1 + 1u][d]) << 16u);
        mma_m16n8k16_f16_f32(
            o_acc[db], p1_a[0], p1_a[1], p1_a[2], p1_a[3], vb10, vb11, o_acc[db]);
      }
    }
    __syncthreads();
  }

  // Stage normalized rotated O rows into aliased sm.sO[wid], then inverse FWHT-128 ONCE.
  if (has_r0) {
    const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t c = db * 8u + tid_in_grp * 2u;
      *reinterpret_cast<float2*>(&sm.sO[wid][r0][c]) =
          make_float2(o_acc[db][0] * inv0, o_acc[db][1] * inv0);
    }
  }
  if (has_r1) {
    const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
#pragma unroll
    for (uint32_t db = 0u; db < 16u; ++db) {
      const uint32_t c = db * 8u + tid_in_grp * 2u;
      *reinterpret_cast<float2*>(&sm.sO[wid][r1][c]) =
          make_float2(o_acc[db][2] * inv1, o_acc[db][3] * inv1);
    }
  }
  __syncwarp();

  for (uint32_t m = 0u; m < 16u; ++m) {
    if (t0 + m < T) {
      float4 ov = reinterpret_cast<const float4*>(sm.sO[wid][m])[lane];
      dory_tq_fwht128_warp32(ov, static_cast<int32_t>(lane), true, salt);
      float* dst = out + (static_cast<size_t>(t0 + m) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
      reinterpret_cast<float4*>(dst)[lane] = ov;
    }
  }
#else
  (void)q; (void)k_cache; (void)v_cache; (void)out; (void)T; (void)pos; (void)vattn; (void)v_is_tq8; (void)page_table;
#endif
}

__global__ void __launch_bounds__(96) k_dory2_gqa_prefill_fa2_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  dory_gqa_prefill_fa2_tq_impl(q, k_cache, v_cache, out, T, pos, vattn, page_table, false);
}

__global__ void __launch_bounds__(96) k_dory2_gqa_prefill_fa2_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  dory_gqa_prefill_fa2_tq_impl(q, k_cache, v_cache, out, T, pos, vattn, page_table, true);
}

__global__ void __launch_bounds__(64) k_dory2_kv_append_tq8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t kvh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || t >= T) return;
  const uint32_t wid = threadIdx.x >> 5u;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);
  const uint32_t phys_tok = dory2_phys_tok(pos + t, page_table);
  const size_t in_off = (static_cast<size_t>(t) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  if (wid == 0u) {
    const float4 kv = reinterpret_cast<const float4*>(k_in + in_off)[lane];
    uint8_t* k_row = k_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
    dory_tq8_quant_store_warp32(kv, k_row, kvh, lane, salt);
  } else {
    const float4 vv = reinterpret_cast<const float4*>(v_in + in_off)[lane];
    uint8_t* v_row = v_cache + static_cast<size_t>(phys_tok) * kDoryTq8KRowBytes;
    dory_tq8_quant_store_warp32(vv, v_row, kvh, lane, salt);
  }
}

__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, threadIdx.x, s_m, s_l, s_o, true);
}

__global__ void __launch_bounds__(256) k_dory2_gqa_attn_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int32_t* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, threadIdx.x, s_m, s_l, s_o, true);
}

// ---------------------------------------------------------------------------
// 5. ELR Loop Seam Entry & Adaptive-Delta State Update / Exit Kernels
// ---------------------------------------------------------------------------

// Loop seam entry:
//   loop_input = state + h_in
//   depth == 0: cur = loop_input
//   depth > 0:  cur = (1 + entry_gamma) * RMSNorm(loop_input, entry_norm) + entry_beta + input_mix * h_in
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_seam_entry(
    const float* __restrict__ state,
    const float* __restrict__ h_in,
    const float* __restrict__ entry_norm,
    const float* __restrict__ entry_gamma,
    const float* __restrict__ entry_beta,
    const float* __restrict__ input_mix,
    float* __restrict__ loop_input_out,
    float* __restrict__ cur_out,
    uint32_t M,
    uint32_t D,
    uint32_t depth,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const size_t row = static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float li = state[row + j] + h_in[row + j];
    loop_input_out[row + j] = li;
    if (depth == 0u) {
      cur_out[row + j] = li;
    } else {
      sq = fmaf(li, li, sq);
    }
  }
  if (depth == 0u) return;

  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float nrm = loop_input_out[row + j] * inv * entry_norm[j];
    cur_out[row + j] = fmaf(1.0f + entry_gamma[j], nrm,
                            fmaf(input_mix[j], h_in[row + j], entry_beta[j]));
  }
}

// State update + exit gate:
//   beta = sigmoid(update_proj) * softplus(base_alpha_raw)
//   new_state = state + beta * (cur - state)
//   state += ((depth == 0 ? 1 : 0) + exit_gate) * (new_state - state)
// Grid: (ceil(M * D / 256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_state_update_exit(
    float* __restrict__ state,
    const float* __restrict__ cur,
    const float* __restrict__ update_proj,
    const float* __restrict__ base_alpha_raw,
    const float* __restrict__ exit_gate,
    uint32_t M,
    uint32_t D,
    uint32_t depth) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  const float st = state[idx];
  const float beta = dory_sigmoid(update_proj[idx]) * dory_softplus(base_alpha_raw[j]);
  const float new_state = fmaf(beta, cur[idx] - st, st);
  const float prior = (depth == 0u) ? 1.0f : 0.0f;
  state[idx] = fmaf(prior + exit_gate[j], new_state - st, st);
}

// ---------------------------------------------------------------------------
// 6. Argmax & Calibration Hessian Accumulation Kernels
// ---------------------------------------------------------------------------

// Greedy argmax over vocab logits. Grid: (M, 1, 1) (M=1..8), Block: (256, 1, 1).
__global__ void k_dory2_argmax(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    uint32_t vocab) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  const uint32_t row = blockIdx.x;
  const float* __restrict__ row_logits = logits + static_cast<size_t>(row) * vocab;

  float best_v = -1e38f;
  int32_t best_i = 0;
  for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
    const float v = row_logits[i];
    if (i == threadIdx.x || v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();

  for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
    if (threadIdx.x < stride) {
      const float ov = s_val[threadIdx.x + stride];
      const int32_t oi = s_idx[threadIdx.x + stride];
      if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0u) {
    out_idx[row] = s_idx[0];
  }
}

// Accumulate diagonal of H = X^T X: diag_out[k] = sum_{m=0..M-1} x[m, k]^2.
// Grid: (ceil(K/256), 1, 1), Block: (256, 1, 1).
__global__ void k_dory2_gram_diag(
    const float* __restrict__ x,
    float* __restrict__ diag_out,
    uint32_t M,
    uint32_t K) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) return;
  float acc = 0.0f;
  for (uint32_t m = 0u; m < M; ++m) {
    const float v = x[static_cast<size_t>(m) * K + k];
    acc = fmaf(v, v, acc);
  }
  diag_out[k] = acc;
}

// Accumulate block-128 Gram matrices H_b[128, 128] = X_b^T X_b for b = 0..(K/128)-1.
// Grid: (K / 128, 128, 1), Block: (128, 1, 1): blockIdx.x = blk, blockIdx.y = row i, threadIdx.x = col j.
__global__ void k_dory2_gram_block128(
    const float* __restrict__ x,
    float* __restrict__ blk_out,
    uint32_t M,
    uint32_t K) {
  const uint32_t blk = blockIdx.x;
  const uint32_t i = blockIdx.y;
  const uint32_t j = threadIdx.x;
  const uint32_t c0 = blk * 128u;
  if (c0 + i >= K || c0 + j >= K) return;

  float acc = 0.0f;
  for (uint32_t m = 0u; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * K + c0;
    acc = fmaf(xm[i], xm[j], acc);
  }
  blk_out[(static_cast<size_t>(blk) * 128u + i) * 128u + j] = acc;
}

// ---------------------------------------------------------------------------
// 7. Wave 2A/2B sm_80 Kernels: Vectorized Q8_0 dp4a, FITQ2 MMA, Exact BF16 Slice
// ---------------------------------------------------------------------------

// Quantize X[M, K] (K % 32 == 0) into aligned Q8_1 blocks:
//   x_q8_i32 : [M, K / 4] packed int8x4 (int32_t)
//   x_d_f32  : [M, K / 32] per-32-element FP32 scale
// Grid: (ceil(K / 1024), M, 1), Block: (256, 1, 1) -> 32 blocks of 32 floats = 1024 floats/CTA.
__global__ void __launch_bounds__(256) k_dory2_quant_x_q8_1(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ x_q8_i32,
    float* __restrict__ x_d_f32,
    uint32_t M,
    uint32_t K) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sub_blk = tid >> 3u;         // 0..31 (32 blocks of 32 floats = 1024 floats/CTA)
  const uint32_t sub_lane = tid & 7u;         // 0..7  (each lane loads float4 = 4 floats)
  const uint32_t blk = blockIdx.x * 32u + sub_blk;
  const uint32_t m = blockIdx.y;
  const uint32_t n_blks = K >> 5u;
  if (m >= M || blk >= n_blks) return;

  const unsigned active_mask = __activemask();
  const float4 v = reinterpret_cast<const float4*>(
      x_f32 + static_cast<size_t>(m) * K + (blk << 5u))[sub_lane];
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(active_mask, amax, off, 8));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);

  x_q8_i32[static_cast<size_t>(m) * (K >> 2u) + (blk << 3u) + sub_lane] = static_cast<int32_t>(pk);
  if (sub_lane == 0u) {
    x_d_f32[static_cast<size_t>(m) * n_blks + blk] = d;
  }
}

// Aligned 32-bit funnel-shift + 8x __dp4a Q8_0 GEMV (2-row-per-warp, divergence-free!).
// 4 warps/block = 8 output rows/block. Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_dp4a(
    const uint8_t* __restrict__ w_q8,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const size_t row0_blk = static_cast<size_t>(row0) * n_blks;
  const size_t row1_blk = has1 ? (row0_blk + n_blks) : row0_blk;
  const int32_t* xm_q8 = x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u);
  const float* xm_d = x_d_f32 + static_cast<size_t>(m) * n_blks;

  const bool r0_odd_evenb = (row0_blk & 1u) != 0u;
  const bool r1_odd_evenb = (row1_blk & 1u) != 0u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t b_base = 0u; b_base < n_blks; b_base += 64u) {
    const uint32_t b0 = b_base + (lane << 1u);
    if (b0 < n_blks) {
      const float d_x = xm_d[b0];
      const int4 x_lo = reinterpret_cast<const int4*>(xm_q8 + (b0 << 3u))[0];
      const int4 x_hi = reinterpret_cast<const int4*>(xm_q8 + (b0 << 3u))[1];
      float dw0;
      const int32_t s0 = dory_q8_0_dot_block(w_q8, row0_blk + b0, r0_odd_evenb, x_lo, x_hi, dw0);
      acc0 = fmaf(dw0 * d_x, static_cast<float>(s0), acc0);
      if (has1) {
        float dw1;
        const int32_t s1 = dory_q8_0_dot_block(w_q8, row1_blk + b0, r1_odd_evenb, x_lo, x_hi, dw1);
        acc1 = fmaf(dw1 * d_x, static_cast<float>(s1), acc1);
      }
    }
    const uint32_t b1 = b0 + 1u;
    if (b1 < n_blks) {
      const float d_x = xm_d[b1];
      const int4 x_lo = reinterpret_cast<const int4*>(xm_q8 + (b1 << 3u))[0];
      const int4 x_hi = reinterpret_cast<const int4*>(xm_q8 + (b1 << 3u))[1];
      float dw0;
      const int32_t s0 = dory_q8_0_dot_block(w_q8, row0_blk + b1, !r0_odd_evenb, x_lo, x_hi, dw0);
      acc0 = fmaf(dw0 * d_x, static_cast<float>(s0), acc0);
      if (has1) {
        float dw1;
        const int32_t s1 = dory_q8_0_dot_block(w_q8, row1_blk + b1, !r1_odd_evenb, x_lo, x_hi, dw1);
        acc1 = fmaf(dw1 * d_x, static_cast<float>(s1), acc1);
      }
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// Ampere Tensor Core (mma.m16n8k32.s8.s8) Q8_0 Prefill GEMM (M >= 8).
// Each single mma.m16n8k32 covers ONE exact 32-element Q8_0 block -> scale by d_w * d_x -> float acc.
// Tile: BM=64, BN=64, BK=128 (4 Q8_0 blocks); Block: 128 (4 warps: 2x2, each warp owns 32x32).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) k_dory2_gemm_q8_0_mma(
    const uint8_t* __restrict__ w_q8,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;
  if (block_n >= rows || block_m >= batch) return;

  // 18 KiB XOR-swizzled bank-conflict-free SMEM (4 Q8_0 blocks = 128 int8s per K-tile).
  alignas(16) __shared__ uint4 sA[kBM][8];
  alignas(16) __shared__ uint4 sB[kBN][8];
  alignas(16) __shared__ float sAd[kBM][4];
  alignas(16) __shared__ float sBd[kBN][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2u;  // 0..7
  const uint32_t tid4 = lane & 3u;  // 0..3
  const uint32_t wm = (wid >> 1u) * 32u;
  const uint32_t wn = (wid & 1u) * 32u;

  const uint32_t n_blks = cols >> 5u;
  const uint32_t m_rem = min(kBM, batch - block_m);
  const bool warp_has_m = (wm < m_rem);

  float acc[2][4][4] = {};

  const uint32_t a_r0 = tid >> 3u;  // 0..15
  const uint32_t a_c8 = tid & 7u;   // 0..7
  const uint32_t d_r0 = tid >> 2u;  // 0..31
  const uint32_t d_sb = tid & 3u;   // 0..3

  for (uint32_t b0 = 0u; b0 < n_blks; b0 += 4u) {
    const uint32_t blk_cnt = min(4u, n_blks - b0);
    const bool a_in_k = ((a_c8 >> 1u) < blk_cnt);

    // 1. Load sA[64][8] (XOR-swizzled) & sAd[64][4]
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = a_r0 + (mi << 4u);
      sA[mr][a_c8 ^ (mr & 7u)] = (mr < m_rem && a_in_k)
          ? *reinterpret_cast<const uint4*>(
                x_q8_i32 + static_cast<size_t>(block_m + mr) * (cols >> 2u) +
                (b0 << 3u) + (a_c8 << 2u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t mr = d_r0 + (half << 5u);
      sAd[mr][d_sb] = (mr < m_rem && d_sb < blk_cnt)
          ? x_d_f32[static_cast<size_t>(block_m + mr) * n_blks + b0 + d_sb]
          : 0.0f;
    }

    // 2. Unpack 64 rows x 4 Q8_0 blocks into sB[64][8] (XOR-swizzled) & sBd[64][4]
    const bool b_in_k = (d_sb < blk_cnt);
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t br = d_r0 + (half << 5u);
      const uint32_t gn = block_n + br;
      uint4 q_lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 q_hi = make_uint4(0u, 0u, 0u, 0u);
      float dw = 0.0f;
      if (gn < rows && b_in_k) {
        const size_t blk_idx = static_cast<size_t>(gn) * n_blks + b0 + d_sb;
        dory_q8_0_unpack_block(w_q8, blk_idx, (blk_idx & 1u) != 0u, q_lo, q_hi, dw);
      }
      sB[br][(d_sb << 1u) ^ (br & 7u)] = q_lo;
      sB[br][((d_sb << 1u) | 1u) ^ (br & 7u)] = q_hi;
      sBd[br][d_sb] = dw;
    }
    __syncthreads();

    // 3. Tensor Core mma.m16n8k32.s8.s8 (1 MMA = 1 exact 32-elem Q8_0 block!)
    if (warp_has_m) {
#pragma unroll 1
      for (uint32_t sb = 0u; sb < blk_cnt; ++sb) {
        const uint32_t c_lo = (sb << 1u) ^ gid;
        const uint32_t c_hi = ((sb << 1u) | 1u) ^ gid;

        uint32_t a_reg[2][4];
        float ad0[2], ad1[2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
          const uint32_t r0 = wm + mi * 16u + gid;
          const uint32_t r1 = r0 + 8u;
          a_reg[mi][0] = reinterpret_cast<const uint32_t*>(&sA[r0][c_lo])[tid4];
          a_reg[mi][1] = reinterpret_cast<const uint32_t*>(&sA[r1][c_lo])[tid4];
          a_reg[mi][2] = reinterpret_cast<const uint32_t*>(&sA[r0][c_hi])[tid4];
          a_reg[mi][3] = reinterpret_cast<const uint32_t*>(&sA[r1][c_hi])[tid4];
          ad0[mi] = sAd[r0][sb];
          ad1[mi] = sAd[r1][sb];
        }

#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
          const uint32_t nr = wn + ni * 8u + gid;
          const uint32_t b_lo = reinterpret_cast<const uint32_t*>(&sB[nr][c_lo])[tid4];
          const uint32_t b_hi = reinterpret_cast<const uint32_t*>(&sB[nr][c_hi])[tid4];
          const uint32_t nc0 = wn + ni * 8u + tid4 * 2u;
          const float bd0 = sBd[nc0][sb];
          const float bd1 = sBd[nc0 + 1u][sb];

#pragma unroll
          for (uint32_t mi = 0u; mi < 2u; ++mi) {
            if (mi > 0u && wm + 16u >= m_rem) break;
            int32_t d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]),
                  "r"(b_lo), "r"(b_hi),
                  "r"(0), "r"(0), "r"(0), "r"(0));
            acc[mi][ni][0] = fmaf(ad0[mi] * bd0, static_cast<float>(d0), acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf(ad0[mi] * bd1, static_cast<float>(d1), acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf(ad1[mi] * bd0, static_cast<float>(d2), acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf(ad1[mi] * bd1, static_cast<float>(d3), acc[mi][ni][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  // 4. Epilogue
  if (warp_has_m) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      const uint32_t gn0 = block_n + wn + ni * 8u + tid4 * 2u;
      const uint32_t gn1 = gn0 + 1u;
      const float bi0 = (bias != nullptr && gn0 < rows) ? bias[gn0] : 0.0f;
      const float bi1 = (bias != nullptr && gn1 < rows) ? bias[gn1] : 0.0f;
#pragma unroll
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        if (mi > 0u && wm + 16u >= m_rem) break;
        const uint32_t gm0 = block_m + wm + mi * 16u + gid;
        const uint32_t gm1 = gm0 + 8u;
        if (gm0 < batch) {
          float* dst = y + static_cast<size_t>(gm0) * stride + col_offset;
          if (gn0 < rows) {
            const float v = acc[mi][ni][0] + bi0;
            if (add_mode) dst[gn0] += v;
            else dst[gn0] = v;
          }
          if (gn1 < rows) {
            const float v = acc[mi][ni][1] + bi1;
            if (add_mode) dst[gn1] += v;
            else dst[gn1] = v;
          }
        }
        if (gm1 < batch) {
          float* dst = y + static_cast<size_t>(gm1) * stride + col_offset;
          if (gn0 < rows) {
            const float v = acc[mi][ni][2] + bi0;
            if (add_mode) dst[gn0] += v;
            else dst[gn0] = v;
          }
          if (gn1 < rows) {
            const float v = acc[mi][ni][3] + bi1;
            if (add_mode) dst[gn1] += v;
            else dst[gn1] = v;
          }
        }
      }
    }
  }
#else
  (void)w_q8; (void)x_q8_i32; (void)x_d_f32; (void)bias; (void)y;
  (void)rows; (void)cols; (void)batch; (void)out_stride; (void)col_offset; (void)add_mode;
#endif
}

// Ampere Tensor Core (mma.m16n8k32.s8.s8) FTQ2 Prefill GEMM (M >= 2).
// Tile: BM=64, BN=64 (4 N-tile-rows of 16), BK=128 (1 K_SUPER = 8 tiles of 16).
// Block: 128 threads (4 warps: 1x4 along N -> each warp owns 64 M-rows x 16 N-cols = 4x2 m16n8 tiles).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 2) k_dory2_gemm_fitq2_mma(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t code_id,
    float centre_f32,
    uint32_t add_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 64u;
  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t tiles_r = rows >> 4u;
  const uint32_t tr_base = blockIdx.x * 4u;
  if (m_base >= batch || tr_base >= tiles_r) return;

  // Bank-conflict-free activation slab (9 uint4s/row = 144 B stride) + wave-private weight slab.
  alignas(16) __shared__ uint4 sXq[kBM][9];
  alignas(16) __shared__ float2 sXds[kBM];
  alignas(16) __shared__ uint32_t sW[4][352];  // max kTW=44 * 8 = 352 u32s/warp

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;    // 0..3 (N-tile-row tr = tr_base + wave)
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2u;    // 0..7
  const uint32_t tid4 = lane & 3u;    // 0..3
  const uint32_t c8 = tid & 7u;
  const uint32_t mr0 = tid >> 3u;     // 0..15

  const uint32_t tr = tr_base + wave;
  const bool has_row = (tr < tiles_r);
  const uint32_t n_ksup = K_pad >> 7u;
  const uint32_t tw =
      (code_id == 0u) ? 16u : (code_id == 1u) ? 20u : (code_id == 2u) ? 24u
      : (code_id == 3u) ? 28u : (code_id == 4u) ? 12u : 44u;
  const uint32_t sup_u32 = tw * 8u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * tw;
  const uint32_t* row_tiles = has_row ? (tiles + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
  const float k_bias =
      (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);
  const uint32_t m_rem = min(kBM, batch - m_base);

  // 4 M-tiles (0, 16, 32, 48) x 8 FP32 outputs per thread (4 for n_lo=0..7, 4 for n_hi=8..15).
  float acc[4][8] = {};

  for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
    // 1. Cooperative load of X_q8[m_base..m_base+63, ks*128..ks*128+127] + X_ds + wave weights.
    const uint32_t gk = (ks << 7u) + (c8 << 4u);
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = mr0 + (mi << 4u);
      sXq[mr][c8] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m_base + mr) * K_pad + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBM) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * n_ksup + ks]
          : make_float2(0.0f, 0.0f);
    }
    if (has_row) {
      const uint32_t* src_w = row_tiles + static_cast<size_t>(ks) * sup_u32;
      for (uint32_t u = lane; u < sup_u32; u += 32u) {
        sW[wave][u] = src_w[u];
      }
    }
    __syncthreads();

    if (has_row) {
      // 2. Decode 2 adjacent S-tiles at a time into signed int8x4 and issue mma.m16n8k32.s8.s8
      //    across all active M-tiles.
      int32_t ilo[4][4] = {};
      int32_t ihi[4][4] = {};
#pragma unroll
      for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t* ta = sW[wave] + (2u * c) * tw;
        const uint32_t* tb = ta + tw;
        uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
        switch (code_id) {
          case 0u:
            b0_lo = fitq2_decode_step_i8x4<0>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<0>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<0>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<0>(tb, gid + 8u, tid4);
            break;
          case 1u:
            b0_lo = fitq2_decode_step_i8x4<1>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<1>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<1>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<1>(tb, gid + 8u, tid4);
            break;
          case 2u:
            b0_lo = fitq2_decode_step_i8x4<2>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<2>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<2>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<2>(tb, gid + 8u, tid4);
            break;
          case 3u:
            b0_lo = fitq2_decode_step_i8x4<3>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<3>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<3>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<3>(tb, gid + 8u, tid4);
            break;
          case 4u:
            b0_lo = fitq2_decode_step_i8x4<4>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<4>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<4>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<4>(tb, gid + 8u, tid4);
            break;
          default:
            b0_lo = fitq2_decode_step_i8x4<5>(ta, gid, tid4);
            b1_lo = fitq2_decode_step_i8x4<5>(tb, gid, tid4);
            b0_hi = fitq2_decode_step_i8x4<5>(ta, gid + 8u, tid4);
            b1_hi = fitq2_decode_step_i8x4<5>(tb, gid + 8u, tid4);
            break;
        }

#pragma unroll
        for (uint32_t mt = 0u; mt < 4u; ++mt) {
          if (mt > 0u && m_rem <= mt * 16u) break;
          const uint32_t mr_lo = mt * 16u + gid;
          const uint32_t mr_hi = mr_lo + 8u;
          const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[mr_lo][2u * c])[tid4];
          const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[mr_hi][2u * c])[tid4];
          const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[mr_lo][2u * c + 1u])[tid4];
          const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[mr_hi][2u * c + 1u])[tid4];
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(ilo[mt][0]), "+r"(ilo[mt][1]), "+r"(ilo[mt][2]), "+r"(ilo[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(ihi[mt][0]), "+r"(ihi[mt][1]), "+r"(ihi[mt][2]), "+r"(ihi[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
        }
      }

      // 3. Rescale int32 superblock sums once per 128 K-cols (+ SyAv centre bias fixup).
#pragma unroll
      for (uint32_t mt = 0u; mt < 4u; ++mt) {
        if (mt > 0u && m_rem <= mt * 16u) break;
        const float2 ds0 = sXds[mt * 16u + gid];
        const float2 ds1 = sXds[mt * 16u + gid + 8u];
        const float b0 = k_bias * ds0.y;
        const float b1 = k_bias * ds1.y;
        acc[mt][0] = fmaf(ds0.x, static_cast<float>(ilo[mt][0]), acc[mt][0] + b0);
        acc[mt][1] = fmaf(ds0.x, static_cast<float>(ilo[mt][1]), acc[mt][1] + b0);
        acc[mt][2] = fmaf(ds1.x, static_cast<float>(ilo[mt][2]), acc[mt][2] + b1);
        acc[mt][3] = fmaf(ds1.x, static_cast<float>(ilo[mt][3]), acc[mt][3] + b1);
        acc[mt][4] = fmaf(ds0.x, static_cast<float>(ihi[mt][0]), acc[mt][4] + b0);
        acc[mt][5] = fmaf(ds0.x, static_cast<float>(ihi[mt][1]), acc[mt][5] + b0);
        acc[mt][6] = fmaf(ds1.x, static_cast<float>(ihi[mt][2]), acc[mt][6] + b1);
        acc[mt][7] = fmaf(ds1.x, static_cast<float>(ihi[mt][3]), acc[mt][7] + b1);
      }
    }
    __syncthreads();
  }

  // 4. Epilogue: multiply by s_eff[col], add optional bias[col], write/accumulate to y.
  if (has_row) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t n_base = tr << 4u;
    const uint32_t c0 = n_base + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c2 + 1u;
    const float sc0 = (c0 < rows) ? s_eff[c0] : 0.0f;
    const float sc1 = (c1 < rows) ? s_eff[c1] : 0.0f;
    const float sc2 = (c2 < rows) ? s_eff[c2] : 0.0f;
    const float sc3 = (c3 < rows) ? s_eff[c3] : 0.0f;
    const float bi0 = (bias != nullptr && c0 < rows) ? bias[c0] : 0.0f;
    const float bi1 = (bias != nullptr && c1 < rows) ? bias[c1] : 0.0f;
    const float bi2 = (bias != nullptr && c2 < rows) ? bias[c2] : 0.0f;
    const float bi3 = (bias != nullptr && c3 < rows) ? bias[c3] : 0.0f;

#pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
      if (mt > 0u && m_rem <= mt * 16u) break;
      const uint32_t r0 = m_base + mt * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (r0 < batch) {
        float* dst = y + static_cast<size_t>(r0) * stride + col_offset;
        if (c0 < rows) { const float v = fmaf(sc0, acc[mt][0], bi0); if (add_mode) dst[c0] += v; else dst[c0] = v; }
        if (c1 < rows) { const float v = fmaf(sc1, acc[mt][1], bi1); if (add_mode) dst[c1] += v; else dst[c1] = v; }
        if (c2 < rows) { const float v = fmaf(sc2, acc[mt][4], bi2); if (add_mode) dst[c2] += v; else dst[c2] = v; }
        if (c3 < rows) { const float v = fmaf(sc3, acc[mt][5], bi3); if (add_mode) dst[c3] += v; else dst[c3] = v; }
      }
      if (r1 < batch) {
        float* dst = y + static_cast<size_t>(r1) * stride + col_offset;
        if (c0 < rows) { const float v = fmaf(sc0, acc[mt][2], bi0); if (add_mode) dst[c0] += v; else dst[c0] = v; }
        if (c1 < rows) { const float v = fmaf(sc1, acc[mt][3], bi1); if (add_mode) dst[c1] += v; else dst[c1] = v; }
        if (c2 < rows) { const float v = fmaf(sc2, acc[mt][6], bi2); if (add_mode) dst[c2] += v; else dst[c2] = v; }
        if (c3 < rows) { const float v = fmaf(sc3, acc[mt][7], bi3); if (add_mode) dst[c3] += v; else dst[c3] = v; }
      }
    }
  }
#else
  (void)tiles; (void)s_eff; (void)x_q8; (void)x_ds; (void)bias; (void)y;
  (void)rows; (void)K_pad; (void)batch; (void)out_stride; (void)col_offset;
  (void)code_id; (void)centre_f32; (void)add_mode;
#endif
}

// Exact BF16 Decision-Head Micro-Slice Overlay.
// Overwrites selected critical token IDs in logits[M, vocab] using their exact BF16 rows.
// Grid: (ceil(n_slice / 4), M, 1), Block: (128, 1, 1).
__global__ void k_dory2_lm_head_exact_slice_bf16(
    const uint16_t* __restrict__ slice_w_bf16,
    const int32_t* __restrict__ slice_token_ids,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t n_slice,
    uint32_t cols,
    uint32_t vocab,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t s_idx = blockIdx.x * 4u + wid;
  const uint32_t m = blockIdx.y;
  if (s_idx >= n_slice || m >= batch) return;

  const uint16_t* w_row = slice_w_bf16 + static_cast<size_t>(s_idx) * cols;
  const float* x_row = x + static_cast<size_t>(m) * cols;
  float acc = 0.0f;
  const uint32_t n_vec = cols >> 3u;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  const float4* x_vec = reinterpret_cast<const float4*>(x_row);
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 wv = w_vec[v];
    const float4 x0 = x_vec[v * 2u];
    const float4 x1 = x_vec[v * 2u + 1u];
    acc = fmaf(__uint_as_float(static_cast<uint32_t>(wv.x & 0xFFFFu) << 16u), x0.x, acc);
    acc = fmaf(__uint_as_float((wv.x >> 16u) << 16u), x0.y, acc);
    acc = fmaf(__uint_as_float(static_cast<uint32_t>(wv.y & 0xFFFFu) << 16u), x0.z, acc);
    acc = fmaf(__uint_as_float((wv.y >> 16u) << 16u), x0.w, acc);
    acc = fmaf(__uint_as_float(static_cast<uint32_t>(wv.z & 0xFFFFu) << 16u), x1.x, acc);
    acc = fmaf(__uint_as_float((wv.z >> 16u) << 16u), x1.y, acc);
    acc = fmaf(__uint_as_float(static_cast<uint32_t>(wv.w & 0xFFFFu) << 16u), x1.z, acc);
    acc = fmaf(__uint_as_float((wv.w >> 16u) << 16u), x1.w, acc);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, offset);
  }
  if (lane == 0u) {
    const int32_t tok = slice_token_ids[s_idx];
    if (tok >= 0 && static_cast<uint32_t>(tok) < vocab) {
      logits[static_cast<size_t>(m) * vocab + static_cast<uint32_t>(tok)] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Wave A High-Throughput sm_80 Kernels: Utility, Q8_0 SOA, Specialized T5p5,
//    Hot Fusions, Packed Option Gather & Batched C=32 CUDA-Graph-Ready Ops
// ---------------------------------------------------------------------------

// Copy n floats from src to dst inside stream/CUDA Graph.
// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t n) {
  const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t base = i4 << 2u;
  if (base + 4u <= n) {
    reinterpret_cast<float4*>(dst)[i4] = reinterpret_cast<const float4*>(src)[i4];
  } else {
    for (uint32_t i = base; i < n; ++i) dst[i] = src[i];
  }
}

// Zero n floats inside stream/CUDA Graph.
// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_zero_f32(
    float* __restrict__ dst,
    uint32_t n) {
  const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t base = i4 << 2u;
  if (base + 4u <= n) {
    reinterpret_cast<float4*>(dst)[i4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  } else {
    for (uint32_t i = base; i < n; ++i) dst[i] = 0.0f;
  }
}

// Gather selected rows from src[total_tok, D] into compact dst[n_rows, D].
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    float* __restrict__ dst,
    uint32_t n_rows,
    uint32_t D) {
  const uint32_t r = blockIdx.x;
  if (r >= n_rows) return;
  const int32_t src_row = row_indices[r];
  if (src_row < 0) return;
  const float4* sp4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(src_row) * D);
  float4* dp4 = reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * D);
  const uint32_t n4 = D >> 2u;
  for (uint32_t i = threadIdx.x; i < n4; i += 256u) {
    dp4[i] = sp4[i];
  }
}

// Q8_0 SOA (32B-aligned W_qs + FP16 W_d) x Q8_1 GEMV (2-row-per-warp, ZERO funnelshift!).
// 4 warps/block = 8 output rows/block. Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_soa_dp4a(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const int4* w0 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row0) * cols);
  const int4* w1 = has1 ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row0 + 1u) * cols) : w0;
  const uint16_t* d0 = w_d + static_cast<size_t>(row0) * n_blks;
  const uint16_t* d1 = has1 ? (w_d + static_cast<size_t>(row0 + 1u) * n_blks) : d0;
  const int4* xm_q8 = reinterpret_cast<const int4*>(x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u));
  const float* xm_d = x_d_f32 + static_cast<size_t>(m) * n_blks;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const float d_x = xm_d[b];
    const int4 x_lo = xm_q8[b * 2u];
    const int4 x_hi = xm_q8[b * 2u + 1u];
    {
      const int4 q_lo = w0[b * 2u];
      const int4 q_hi = w0[b * 2u + 1u];
      int32_t isum = 0;
      isum = __dp4a(q_lo.x, x_lo.x, isum);
      isum = __dp4a(q_lo.y, x_lo.y, isum);
      isum = __dp4a(q_lo.z, x_lo.z, isum);
      isum = __dp4a(q_lo.w, x_lo.w, isum);
      isum = __dp4a(q_hi.x, x_hi.x, isum);
      isum = __dp4a(q_hi.y, x_hi.y, isum);
      isum = __dp4a(q_hi.z, x_hi.z, isum);
      isum = __dp4a(q_hi.w, x_hi.w, isum);
      acc0 = fmaf(fp16_bits_to_f32(d0[b]) * d_x, static_cast<float>(isum), acc0);
    }
    if (has1) {
      const int4 q_lo = w1[b * 2u];
      const int4 q_hi = w1[b * 2u + 1u];
      int32_t isum = 0;
      isum = __dp4a(q_lo.x, x_lo.x, isum);
      isum = __dp4a(q_lo.y, x_lo.y, isum);
      isum = __dp4a(q_lo.z, x_lo.z, isum);
      isum = __dp4a(q_lo.w, x_lo.w, isum);
      isum = __dp4a(q_hi.x, x_hi.x, isum);
      isum = __dp4a(q_hi.y, x_hi.y, isum);
      isum = __dp4a(q_hi.z, x_hi.z, isum);
      isum = __dp4a(q_hi.w, x_hi.w, isum);
      acc1 = fmaf(fp16_bits_to_f32(d1[b]) * d_x, static_cast<float>(isum), acc1);
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// Ampere Tensor Core (mma.m16n8k32.s8.s8) Q8_0 SOA GEMM (M >= 8, 100% coalesced uint4, ZERO funnelshift!).
// Tile: BM=64, BN=64, BK=128 (4 Q8_0 blocks); Block: 128 (4 warps: 2x2).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) k_dory2_gemm_q8_0_soa_mma(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;
  if (block_n >= rows || block_m >= batch) return;

  alignas(16) __shared__ uint4 sA[kBM][8];
  alignas(16) __shared__ uint4 sB[kBN][8];
  alignas(16) __shared__ float sAd[kBM][4];
  alignas(16) __shared__ float sBd[kBN][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2u;
  const uint32_t tid4 = lane & 3u;
  const uint32_t wm = (wid >> 1u) * 32u;
  const uint32_t wn = (wid & 1u) * 32u;

  const uint32_t n_blks = cols >> 5u;
  const uint32_t m_rem = min(kBM, batch - block_m);
  const bool warp_has_m = (wm < m_rem);

  float acc[2][4][4] = {};

  const uint32_t a_r0 = tid >> 3u;
  const uint32_t a_c8 = tid & 7u;
  const uint32_t d_r0 = tid >> 2u;
  const uint32_t d_sb = tid & 3u;

  for (uint32_t b0 = 0u; b0 < n_blks; b0 += 4u) {
    const uint32_t blk_cnt = min(4u, n_blks - b0);
    const bool c_in_k = ((a_c8 >> 1u) < blk_cnt);

#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = a_r0 + (mi << 4u);
      sA[mr][a_c8 ^ (mr & 7u)] = (mr < m_rem && c_in_k)
          ? *reinterpret_cast<const uint4*>(
                x_q8_i32 + static_cast<size_t>(block_m + mr) * (cols >> 2u) +
                (b0 << 3u) + (a_c8 << 2u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t mr = d_r0 + (half << 5u);
      sAd[mr][d_sb] = (mr < m_rem && d_sb < blk_cnt)
          ? x_d_f32[static_cast<size_t>(block_m + mr) * n_blks + b0 + d_sb]
          : 0.0f;
    }

#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      const uint32_t br = a_r0 + (ni << 4u);
      const uint32_t gn = block_n + br;
      sB[br][a_c8 ^ (br & 7u)] = (gn < rows && c_in_k)
          ? *reinterpret_cast<const uint4*>(
                w_qs + static_cast<size_t>(gn) * cols + (b0 << 5u) + (a_c8 << 4u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t br = d_r0 + (half << 5u);
      const uint32_t gn = block_n + br;
      sBd[br][d_sb] = (gn < rows && d_sb < blk_cnt)
          ? fp16_bits_to_f32(w_d[static_cast<size_t>(gn) * n_blks + b0 + d_sb])
          : 0.0f;
    }
    __syncthreads();

    if (warp_has_m) {
#pragma unroll 1
      for (uint32_t sb = 0u; sb < blk_cnt; ++sb) {
        const uint32_t c_lo = (sb << 1u) ^ gid;
        const uint32_t c_hi = ((sb << 1u) | 1u) ^ gid;

        uint32_t a_reg[2][4];
        float ad0[2], ad1[2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
          const uint32_t r0 = wm + mi * 16u + gid;
          const uint32_t r1 = r0 + 8u;
          a_reg[mi][0] = reinterpret_cast<const uint32_t*>(&sA[r0][c_lo])[tid4];
          a_reg[mi][1] = reinterpret_cast<const uint32_t*>(&sA[r1][c_lo])[tid4];
          a_reg[mi][2] = reinterpret_cast<const uint32_t*>(&sA[r0][c_hi])[tid4];
          a_reg[mi][3] = reinterpret_cast<const uint32_t*>(&sA[r1][c_hi])[tid4];
          ad0[mi] = sAd[r0][sb];
          ad1[mi] = sAd[r1][sb];
        }

#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
          const uint32_t nr = wn + ni * 8u + gid;
          const uint32_t b_lo = reinterpret_cast<const uint32_t*>(&sB[nr][c_lo])[tid4];
          const uint32_t b_hi = reinterpret_cast<const uint32_t*>(&sB[nr][c_hi])[tid4];
          const uint32_t nc0 = wn + ni * 8u + tid4 * 2u;
          const float bd0 = sBd[nc0][sb];
          const float bd1 = sBd[nc0 + 1u][sb];

#pragma unroll
          for (uint32_t mi = 0u; mi < 2u; ++mi) {
            if (mi > 0u && wm + 16u >= m_rem) break;
            int32_t d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]),
                  "r"(b_lo), "r"(b_hi),
                  "r"(0), "r"(0), "r"(0), "r"(0));
            acc[mi][ni][0] = fmaf(ad0[mi] * bd0, static_cast<float>(d0), acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf(ad0[mi] * bd1, static_cast<float>(d1), acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf(ad1[mi] * bd0, static_cast<float>(d2), acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf(ad1[mi] * bd1, static_cast<float>(d3), acc[mi][ni][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (warp_has_m) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      const uint32_t gn0 = block_n + wn + ni * 8u + tid4 * 2u;
      const uint32_t gn1 = gn0 + 1u;
      const float bi0 = (bias != nullptr && gn0 < rows) ? bias[gn0] : 0.0f;
      const float bi1 = (bias != nullptr && gn1 < rows) ? bias[gn1] : 0.0f;
#pragma unroll
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        if (mi > 0u && wm + 16u >= m_rem) break;
        const uint32_t gm0 = block_m + wm + mi * 16u + gid;
        const uint32_t gm1 = gm0 + 8u;
        if (gm0 < batch) {
          float* dst = y + static_cast<size_t>(gm0) * stride + col_offset;
          if (gn0 < rows) { const float v = acc[mi][ni][0] + bi0; if (add_mode) dst[gn0] += v; else dst[gn0] = v; }
          if (gn1 < rows) { const float v = acc[mi][ni][1] + bi1; if (add_mode) dst[gn1] += v; else dst[gn1] = v; }
        }
        if (gm1 < batch) {
          float* dst = y + static_cast<size_t>(gm1) * stride + col_offset;
          if (gn0 < rows) { const float v = acc[mi][ni][2] + bi0; if (add_mode) dst[gn0] += v; else dst[gn0] = v; }
          if (gn1 < rows) { const float v = acc[mi][ni][3] + bi1; if (add_mode) dst[gn1] += v; else dst[gn1] = v; }
        }
      }
    }
  }
#else
  (void)w_qs; (void)w_d; (void)x_q8_i32; (void)x_d_f32; (void)bias; (void)y;
  (void)rows; (void)cols; (void)batch; (void)out_stride; (void)col_offset; (void)add_mode;
#endif
}

// Fast packed BF16 multi-row option-slice gather (< 0.02 ms!).
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_bf16_packed(
    const uint16_t* __restrict__ lm_head_bf16,
    const int32_t* __restrict__ opt_tok_ids,
    const int32_t* __restrict__ opt_row_ids,
    const float* __restrict__ x,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = opt_tok_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }
  const uint32_t row = (opt_row_ids != nullptr) ? static_cast<uint32_t>(opt_row_ids[o_idx]) : 0u;
  const uint4* w_vec = reinterpret_cast<const uint4*>(lm_head_bf16 + static_cast<size_t>(tok) * cols);
  const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * cols);
  const uint32_t n_vec = cols >> 3u;
  float acc = 0.0f;
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 wv = w_vec[v];
    const float4 x0 = x_vec[v * 2u];
    const float4 x1 = x_vec[v * 2u + 1u];
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16u)), x0.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16u)), x0.w, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16u)), x1.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16u)), x1.w, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// Fast packed Q8_0 SOA multi-row option-slice gather (< 0.02 ms!).
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_q8_0_soa_packed(
    const uint8_t* __restrict__ lm_head_qs,
    const uint16_t* __restrict__ lm_head_d,
    const int32_t* __restrict__ opt_tok_ids,
    const int32_t* __restrict__ opt_row_ids,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = opt_tok_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }
  const uint32_t row = (opt_row_ids != nullptr) ? static_cast<uint32_t>(opt_row_ids[o_idx]) : 0u;
  const uint32_t n_blks = cols >> 5u;
  const int4* wv = reinterpret_cast<const int4*>(lm_head_qs + static_cast<size_t>(tok) * cols);
  const uint16_t* wd = lm_head_d + static_cast<size_t>(tok) * n_blks;
  const int4* xv = reinterpret_cast<const int4*>(x_q8_i32 + static_cast<size_t>(row) * (cols >> 2u));
  const float* xd = x_d_f32 + static_cast<size_t>(row) * n_blks;

  float acc = 0.0f;
  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const int4 q_lo = wv[b * 2u];
    const int4 q_hi = wv[b * 2u + 1u];
    const int4 x_lo = xv[b * 2u];
    const int4 x_hi = xv[b * 2u + 1u];
    int32_t isum = 0;
    isum = __dp4a(q_lo.x, x_lo.x, isum);
    isum = __dp4a(q_lo.y, x_lo.y, isum);
    isum = __dp4a(q_lo.z, x_lo.z, isum);
    isum = __dp4a(q_lo.w, x_lo.w, isum);
    isum = __dp4a(q_hi.x, x_hi.x, isum);
    isum = __dp4a(q_hi.y, x_hi.y, isum);
    isum = __dp4a(q_hi.z, x_hi.z, isum);
    isum = __dp4a(q_hi.w, x_hi.w, isum);
    acc = fmaf(fp16_bits_to_f32(wd[b]) * xd[b], static_cast<float>(isum), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// Specialized T5p5 (code_id == 5) M=1 GEMV (no runtime switch, no k_bias, compile-time kTW=44).
// Grid: (rows >> 4, batch, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2_t5p5(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t tr = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if ((tr << 4u) >= rows || m >= batch) return;

  __shared__ float s_part[8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * 44u;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;
  const int8_t* xm_q8 = x_q8 + static_cast<size_t>(m) * K_pad;
  const float2* xm_ds = x_ds + static_cast<size_t>(m) * n_ksup;

  float acc = fitq2_eval_row_superblocks<5>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, 0.0f);
  acc += __shfl_xor_sync(0xffffffffu, acc, 16, 32);
  if (lane < 16u) s_part[wave][lane] = acc;
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      float val = s_eff[out_n] *
                  (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
                   s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
      if (bias != nullptr) val += bias[out_n];
      const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
      float* dst = y + static_cast<size_t>(m) * stride + col_offset + out_n;
      if (add_mode) *dst += val;
      else *dst = val;
    }
  }
}

// Specialized T5p5 (code_id == 5) Ampere Tensor Core MMA GEMM (BM=32, BN=64, BK=128).
// Halves register pressure vs generic 64x64 switch kernel (<= 128 regs -> 4 CTAs/SM, 0 spills!).
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) k_dory2_gemm_fitq2_t5p5_mma(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 32u;
  constexpr uint32_t kTW = 44u;
  constexpr uint32_t kSupU32 = 352u;

  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t tiles_r = rows >> 4u;
  const uint32_t tr_base = blockIdx.x * 4u;
  if (m_base >= batch || tr_base >= tiles_r) return;

  alignas(16) __shared__ uint4 sXq[kBM][9];
  alignas(16) __shared__ float2 sXds[kBM];
  alignas(16) __shared__ uint32_t sW[4][kSupU32];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2u;
  const uint32_t tid4 = lane & 3u;
  const uint32_t c8 = tid & 7u;
  const uint32_t mr0 = tid >> 3u;

  const uint32_t tr = tr_base + wave;
  const bool has_row = (tr < tiles_r);
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * kTW;
  const uint32_t* row_tiles = has_row ? (tiles + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
  const uint32_t m_rem = min(kBM, batch - m_base);

  float acc[2][8] = {};

  for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
    const uint32_t gk = (ks << 7u) + (c8 << 4u);
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t mr = mr0 + (mi << 4u);
      sXq[mr][c8] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m_base + mr) * K_pad + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBM) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * n_ksup + ks]
          : make_float2(0.0f, 0.0f);
    }
    if (has_row) {
      const uint32_t* src_w = row_tiles + static_cast<size_t>(ks) * kSupU32;
#pragma unroll 1
      for (uint32_t u = lane; u < kSupU32; u += 32u) {
        sW[wave][u] = src_w[u];
      }
    }
    __syncthreads();

    if (has_row) {
      int32_t ilo[2][4] = {};
      int32_t ihi[2][4] = {};
#pragma unroll 1
      for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t* ta = sW[wave] + (2u * c) * kTW;
        const uint32_t* tb = ta + kTW;
        const uint32_t b0_lo = fitq2_decode_step_i8x4<5>(ta, gid, tid4);
        const uint32_t b1_lo = fitq2_decode_step_i8x4<5>(tb, gid, tid4);
        const uint32_t b0_hi = fitq2_decode_step_i8x4<5>(ta, gid + 8u, tid4);
        const uint32_t b1_hi = fitq2_decode_step_i8x4<5>(tb, gid + 8u, tid4);

#pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
          if (mt > 0u && m_rem <= 16u) break;
          const uint32_t mr_lo = mt * 16u + gid;
          const uint32_t mr_hi = mr_lo + 8u;
          const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[mr_lo][2u * c])[tid4];
          const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[mr_hi][2u * c])[tid4];
          const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[mr_lo][2u * c + 1u])[tid4];
          const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[mr_hi][2u * c + 1u])[tid4];
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(ilo[mt][0]), "+r"(ilo[mt][1]), "+r"(ilo[mt][2]), "+r"(ilo[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(ihi[mt][0]), "+r"(ihi[mt][1]), "+r"(ihi[mt][2]), "+r"(ihi[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
        }
      }

#pragma unroll
      for (uint32_t mt = 0u; mt < 2u; ++mt) {
        if (mt > 0u && m_rem <= 16u) break;
        const float d0 = sXds[mt * 16u + gid].x;
        const float d1 = sXds[mt * 16u + gid + 8u].x;
        acc[mt][0] = fmaf(d0, static_cast<float>(ilo[mt][0]), acc[mt][0]);
        acc[mt][1] = fmaf(d0, static_cast<float>(ilo[mt][1]), acc[mt][1]);
        acc[mt][2] = fmaf(d1, static_cast<float>(ilo[mt][2]), acc[mt][2]);
        acc[mt][3] = fmaf(d1, static_cast<float>(ilo[mt][3]), acc[mt][3]);
        acc[mt][4] = fmaf(d0, static_cast<float>(ihi[mt][0]), acc[mt][4]);
        acc[mt][5] = fmaf(d0, static_cast<float>(ihi[mt][1]), acc[mt][5]);
        acc[mt][6] = fmaf(d1, static_cast<float>(ihi[mt][2]), acc[mt][6]);
        acc[mt][7] = fmaf(d1, static_cast<float>(ihi[mt][3]), acc[mt][7]);
      }
    }
    __syncthreads();
  }

  if (has_row) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t n_base = tr << 4u;
    const uint32_t c0 = n_base + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c2 + 1u;
    const float sc0 = (c0 < rows) ? s_eff[c0] : 0.0f;
    const float sc1 = (c1 < rows) ? s_eff[c1] : 0.0f;
    const float sc2 = (c2 < rows) ? s_eff[c2] : 0.0f;
    const float sc3 = (c3 < rows) ? s_eff[c3] : 0.0f;
    const float bi0 = (bias != nullptr && c0 < rows) ? bias[c0] : 0.0f;
    const float bi1 = (bias != nullptr && c1 < rows) ? bias[c1] : 0.0f;
    const float bi2 = (bias != nullptr && c2 < rows) ? bias[c2] : 0.0f;
    const float bi3 = (bias != nullptr && c3 < rows) ? bias[c3] : 0.0f;

#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
      if (mt > 0u && m_rem <= 16u) break;
      const uint32_t r0 = m_base + mt * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (r0 < batch) {
        float* dst = y + static_cast<size_t>(r0) * stride + col_offset;
        if (c0 < rows) { const float v = fmaf(sc0, acc[mt][0], bi0); if (add_mode) dst[c0] += v; else dst[c0] = v; }
        if (c1 < rows) { const float v = fmaf(sc1, acc[mt][1], bi1); if (add_mode) dst[c1] += v; else dst[c1] = v; }
        if (c2 < rows) { const float v = fmaf(sc2, acc[mt][4], bi2); if (add_mode) dst[c2] += v; else dst[c2] = v; }
        if (c3 < rows) { const float v = fmaf(sc3, acc[mt][5], bi3); if (add_mode) dst[c3] += v; else dst[c3] = v; }
      }
      if (r1 < batch) {
        float* dst = y + static_cast<size_t>(r1) * stride + col_offset;
        if (c0 < rows) { const float v = fmaf(sc0, acc[mt][2], bi0); if (add_mode) dst[c0] += v; else dst[c0] = v; }
        if (c1 < rows) { const float v = fmaf(sc1, acc[mt][3], bi1); if (add_mode) dst[c1] += v; else dst[c1] = v; }
        if (c2 < rows) { const float v = fmaf(sc2, acc[mt][6], bi2); if (add_mode) dst[c2] += v; else dst[c2] = v; }
        if (c3 < rows) { const float v = fmaf(sc3, acc[mt][7], bi3); if (add_mode) dst[c3] += v; else dst[c3] = v; }
      }
    }
  }
#else
  (void)tiles; (void)s_eff; (void)x_q8; (void)x_ds; (void)bias; (void)y;
  (void)rows; (void)K_pad; (void)batch; (void)out_stride; (void)col_offset; (void)add_mode;
#endif
}

// Fused RMSNorm + affine loop modulation.
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_rmsnorm_affine_mod(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const float* xm = x + static_cast<size_t>(m) * D;
  float* om = out + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = xm[j];
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float nrm = xm[j] * inv * w[j];
    om[j] = fmaf(1.0f + gamma[j], nrm, beta[j]);
  }
}

// Fused unconditioned residual add + next layer's RMSNorm.
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_add_rmsnorm(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ next_w,
    float* __restrict__ out_normed,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  float* xm = x + static_cast<size_t>(m) * D;
  const float* ym = y + static_cast<size_t>(m) * D;
  float* om = out_normed + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = xm[j] + ym[j];
    xm[j] = v;
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    om[j] = xm[j] * inv * next_w[j];
  }
}

// Fused gated residual add + next conditioned layer's RMSNorm + affine loop modulation.
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gated_residual_rmsnorm_affine(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    const float* __restrict__ next_w,
    const float* __restrict__ next_gamma,
    const float* __restrict__ next_beta,
    float* __restrict__ out_x_hat,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  float* xm = x + static_cast<size_t>(m) * D;
  const float* ym = y + static_cast<size_t>(m) * D;
  float* om = out_x_hat + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = fmaf(1.0f + gate[j], ym[j], xm[j]);
    xm[j] = v;
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float nrm = xm[j] * inv * next_w[j];
    om[j] = fmaf(1.0f + next_gamma[j], nrm, next_beta[j]);
  }
}

// Fused adapter gate scale + BF16 cond_up_proj accumulate (x_hat += W_up @ (adapter * gate)).
// Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_adapter_scale_up_bf16(
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ adapter_in,
    const float* __restrict__ adapter_gate,
    float* __restrict__ x_hat_io,
    uint32_t rows,
    uint32_t rank,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint4* wv0 = reinterpret_cast<const uint4*>(w_up_bf16 + static_cast<size_t>(row0) * rank);
  const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(w_up_bf16 + static_cast<size_t>(row0 + 1u) * rank) : wv0;
  const float4* av = reinterpret_cast<const float4*>(adapter_in + static_cast<size_t>(m) * rank);
  const float4* gv = reinterpret_cast<const float4*>(adapter_gate);
  const uint32_t n_vec = rank >> 3u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const float4 a0 = av[v * 2u];
    const float4 a1 = av[v * 2u + 1u];
    const float4 g0 = gv[v * 2u];
    const float4 g1 = gv[v * 2u + 1u];
    const float4 x0 = make_float4(a0.x * g0.x, a0.y * g0.y, a0.z * g0.z, a0.w * g0.w);
    const float4 x1 = make_float4(a1.x * g1.x, a1.y * g1.y, a1.z * g1.z, a1.w * g1.w);
    const uint4 p0 = wv0[v];
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu)), x0.x, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x >> 16u)), x0.y, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu)), x0.z, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y >> 16u)), x0.w, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu)), x1.x, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z >> 16u)), x1.y, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu)), x1.z, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w >> 16u)), x1.w, acc0);
    if (has1) {
      const uint4 p1 = wv1[v];
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu)), x0.x, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x >> 16u)), x0.y, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu)), x0.z, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y >> 16u)), x0.w, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu)), x1.x, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z >> 16u)), x1.y, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu)), x1.z, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w >> 16u)), x1.w, acc1);
    }
  }
  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    float* dst0 = x_hat_io + static_cast<size_t>(m) * rows + row0;
    dst0[0] += acc0;
    if (has1) dst0[1] += acc1;
  }
}

// Single-launch fused M=1 / B-slot GDP step:
//   conv1d_silu + qk_norm + scalars + 3-Householder gdp_scan + gdp_gated_rmsnorm!
// Grid: (8, B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gdp_step_m1_fused(
    const float* __restrict__ conv_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ gdp_norm_w,
    const uint64_t* __restrict__ slot_gdp_s_ptrs,
    const uint64_t* __restrict__ slot_gdp_conv_ptrs,
    const int32_t* __restrict__ batch_slots,
    float* __restrict__ out,
    uint32_t vgdp,
    uint32_t B,
    float eps) {
  const uint32_t kh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (kh >= 8u || b >= B) return;

  const uint32_t tid = threadIdx.x;
  const int32_t sl = batch_slots[b];
  float* state_s = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_gdp_s_ptrs[sl])) +
                   static_cast<size_t>(vgdp) * (96ull * 64ull * 32ull);
  float* conv_state = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_gdp_conv_ptrs[sl])) +
                      static_cast<size_t>(vgdp) * (3ull * 11264ull);
  const float* raw_b = conv_raw + static_cast<size_t>(b) * 11264ull;

  __shared__ float s_q[64];
  __shared__ float s_k[3][64];
  __shared__ float s_dec[12];
  __shared__ float s_beta[3][12];
  __shared__ float s_red[8][32];
  __shared__ float s_delta[32];
  __shared__ float s_g[384];
  __shared__ float s_w[8];

  if (tid < 12u) {
    const uint32_t vh = kh * 12u + tid;
    s_dec[tid] = expf(-expf(a_log[vh]) * dory_softplus(a_raw[static_cast<size_t>(b) * 96u + vh] + dt_bias[vh]));
  }
  if (tid < 36u) {
    const uint32_t u = tid / 12u;
    const uint32_t g = tid % 12u;
    const uint32_t vh = kh * 12u + g;
    s_beta[u][g] = dory_sigmoid(b_raw[(static_cast<size_t>(b) * 3u + u) * 96u + vh]);
  }

  {
    const uint32_t h = tid >> 6u;
    const uint32_t d = tid & 63u;
    const uint32_t ch = (h == 0u) ? (10752u + kh * 64u + d)
                                  : (9216u + ((h - 1u) * 8u + kh) * 64u + d);
    const float* w = conv_w + static_cast<size_t>(ch) * 4u;
    const float s0 = conv_state[0ull * 11264ull + ch];
    const float s1 = conv_state[1ull * 11264ull + ch];
    const float s2 = conv_state[2ull * 11264ull + ch];
    const float cur = raw_b[ch];
    const float cv = dory_silu(fmaf(cur, w[3], fmaf(s2, w[2], fmaf(s1, w[1], s0 * w[0]))));
    conv_state[0ull * 11264ull + ch] = s1;
    conv_state[1ull * 11264ull + ch] = s2;
    conv_state[2ull * 11264ull + ch] = cur;

    float sq = warp_reduce_sum(cv * cv);
    if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
    __syncthreads();
    const float tot = s_w[h * 2u] + s_w[h * 2u + 1u];
    const float sc = (h == 0u) ? (rsqrtf(tot + 1e-6f) * 0.125f) : rsqrtf(tot + 1e-6f);
    const float nv = cv * sc;
    if (h == 0u) s_q[d] = nv;
    else s_k[h - 1u][d] = nv;
  }
  __syncthreads();

  const uint32_t col = tid & 31u;
  const uint32_t grp = tid >> 5u;
  const float* z_base = z + static_cast<size_t>(b) * 3072ull + static_cast<size_t>(kh) * 384ull;

#pragma unroll 1
  for (uint32_t g = 0u; g < 12u; ++g) {
    const uint32_t vh = kh * 12u + g;
    float* sh = state_s + static_cast<size_t>(vh) * (64ull * 32ull);
    const float dec = s_dec[g];

    float lane_s[8];
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
      lane_s[n] = sh[(grp + 8u * n) * 32u + col] * dec;
    }

#pragma unroll 1
    for (uint32_t u = 0u; u < 3u; ++u) {
      float inner = 0.0f;
#pragma unroll
      for (uint32_t n = 0u; n < 8u; ++n) {
        inner = fmaf(lane_s[n], s_k[u][grp + 8u * n], inner);
      }
      s_red[grp][col] = inner;
      __syncthreads();
      if (grp == 0u) {
        const float sk = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col] +
                         s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
        const uint32_t vch = (u * 96u + vh) * 32u + col;
        const float* vw = conv_w + static_cast<size_t>(vch) * 4u;
        const float vs0 = conv_state[0ull * 11264ull + vch];
        const float vs1 = conv_state[1ull * 11264ull + vch];
        const float vs2 = conv_state[2ull * 11264ull + vch];
        const float vcur = raw_b[vch];
        const float vconv = dory_silu(fmaf(vcur, vw[3], fmaf(vs2, vw[2], fmaf(vs1, vw[1], vs0 * vw[0]))));
        conv_state[0ull * 11264ull + vch] = vs1;
        conv_state[1ull * 11264ull + vch] = vs2;
        conv_state[2ull * 11264ull + vch] = vcur;
        s_delta[col] = s_beta[u][g] * (vconv - sk);
      }
      __syncthreads();
      const float delta = s_delta[col];
#pragma unroll
      for (uint32_t n = 0u; n < 8u; ++n) {
        lane_s[n] = fmaf(delta, s_k[u][grp + 8u * n], lane_s[n]);
      }
      __syncthreads();
    }

    float ro = 0.0f;
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
      sh[(grp + 8u * n) * 32u + col] = lane_s[n];
      ro = fmaf(lane_s[n], s_q[grp + 8u * n], ro);
    }
    s_red[grp][col] = ro;
    __syncthreads();
    if (grp == 0u) {
      const float ro_tot = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col] +
                           s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
      const uint32_t j = g * 32u + col;
      s_g[j] = ro_tot * dory_silu(z_base[j]);
    }
    __syncthreads();
  }

  float sq = 0.0f;
  for (uint32_t j = tid; j < 384u; j += 256u) {
    const float gv = s_g[j];
    sq = fmaf(gv, gv, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / 384.0f + eps);
  const float* nw = gdp_norm_w + static_cast<size_t>(kh) * 384ull;
  float* out_b = out + static_cast<size_t>(b) * 3072ull + static_cast<size_t>(kh) * 384ull;
  for (uint32_t j = tid; j < 384u; j += 256u) {
    out_b[j] = s_g[j] * inv * nw[j];
  }
}

// Batched B-slot single-token FP16 KV cache append (CUDA-Graph-invariant to slot & pos!).
// Grid: (ceil(kv_dim / 256), B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_kv_append_fp16_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    uint32_t kv_dim) {
  const uint32_t d = blockIdx.x * 256u + threadIdx.x;
  const uint32_t b = blockIdx.y;
  if (b >= B || d >= kv_dim) return;
  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const size_t layer_elems = static_cast<size_t>(max_ctx) * kv_dim;
  uint16_t* kc = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
                 static_cast<size_t>(vattn) * layer_elems;
  uint16_t* vc = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
                 static_cast<size_t>(vattn) * layer_elems;
  const size_t src = static_cast<size_t>(b) * kv_dim + d;
  const size_t dst = static_cast<size_t>(pos) * kv_dim + d;
  kc[dst] = f32_to_fp16_bits(k_in[src]);
  vc[dst] = f32_to_fp16_bits(v_in[src]);
}

// Batched B-slot single-token causal NoPE GQA attention (CUDA-Graph-invariant to slot & pos!).
// Upgraded to zero-barrier-in-KV-loop Warp32 split-KV core.
// Grid: (24, B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;

  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const uint32_t kv_stride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);
  const size_t layer_elems = static_cast<size_t>(max_ctx) * kv_stride;
  const uint16_t* k_cache =
      reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_elems;
  const uint16_t* v_cache =
      reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_elems;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, seq_len, threadIdx.x, s_m, s_l, s_o);
}

// Batched B-slot single-token BlendQ KV cache append (CUDA-Graph-invariant to slot & pos!).
// Grid: (8, B, 1), Block: (64, 1, 1) — warp 0 encodes K (TQ8), warp 1 encodes V (TQ4).
__global__ void __launch_bounds__(64) k_dory2_kv_append_blendq_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t kv_layer_stride,
    uint32_t B,
    const int32_t* __restrict__ page_table,
    uint32_t page_table_stride) {
  const uint32_t kvh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || b >= B) return;
  const uint32_t wid = threadIdx.x >> 5u;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const int32_t* pt =
      (page_table != nullptr) ? (page_table + static_cast<size_t>(sl) * page_table_stride) : nullptr;
  const uint32_t phys_tok = dory2_phys_tok(pos, pt);
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);
  const size_t in_off = (static_cast<size_t>(b) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  if (wid == 0u) {
    const float4 kv = reinterpret_cast<const float4*>(k_in + in_off)[lane];
    const size_t k_off =
        (static_cast<size_t>(vattn) * kv_layer_stride + phys_tok) * kDoryTq8KRowBytes;
    uint8_t* k_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) + k_off;
    dory_tq8_quant_store_warp32(kv, k_row, kvh, lane, salt);
  } else {
    const float4 vv = reinterpret_cast<const float4*>(v_in + in_off)[lane];
    const size_t v_off =
        (static_cast<size_t>(vattn) * kv_layer_stride + phys_tok) * kDoryTq4VRowBytes;
    uint8_t* v_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) + v_off;
    dory_tq4_quant_store_warp32(vv, v_row, kvh, lane, salt);
  }
}

// Batched B-slot single-token causal NoPE GQA BlendQ attention (CUDA-Graph-invariant!).
// Grid: (24, B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched_blendq(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t kv_layer_stride,
    uint32_t B,
    const int32_t* __restrict__ page_table,
    uint32_t page_table_stride) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;

  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const size_t layer_k_bytes = static_cast<size_t>(kv_layer_stride) * kDoryTq8KRowBytes;
  const size_t layer_v_bytes = static_cast<size_t>(kv_layer_stride) * kDoryTq4VRowBytes;
  const uint8_t* k_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_k_bytes;
  const uint8_t* v_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_v_bytes;
  const int32_t* pt =
      (page_table != nullptr) ? (page_table + static_cast<size_t>(sl) * page_table_stride) : nullptr;

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, pt,
      qh / 3u, seq_len, vattn, threadIdx.x, s_m, s_l, s_o, false);
}

__global__ void __launch_bounds__(64) k_dory2_kv_append_tq8_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t kv_layer_stride,
    uint32_t B,
    const int32_t* __restrict__ page_table,
    uint32_t page_table_stride) {
  const uint32_t kvh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || b >= B) return;
  const uint32_t wid = threadIdx.x >> 5u;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const int32_t* pt =
      (page_table != nullptr) ? (page_table + static_cast<size_t>(sl) * page_table_stride) : nullptr;
  const uint32_t phys_tok = dory2_phys_tok(pos, pt);
  const uint32_t salt = dory_tq_kv_salt(vattn, kvh);
  const size_t in_off = (static_cast<size_t>(b) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  const size_t kv_off =
      (static_cast<size_t>(vattn) * kv_layer_stride + phys_tok) * kDoryTq8KRowBytes;
  if (wid == 0u) {
    const float4 kv = reinterpret_cast<const float4*>(k_in + in_off)[lane];
    uint8_t* k_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) + kv_off;
    dory_tq8_quant_store_warp32(kv, k_row, kvh, lane, salt);
  } else {
    const float4 vv = reinterpret_cast<const float4*>(v_in + in_off)[lane];
    uint8_t* v_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) + kv_off;
    dory_tq8_quant_store_warp32(vv, v_row, kvh, lane, salt);
  }
}

__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched_tq8(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t kv_layer_stride,
    uint32_t B,
    const int32_t* __restrict__ page_table,
    uint32_t page_table_stride) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;
  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const size_t layer_bytes = static_cast<size_t>(kv_layer_stride) * kDoryTq8KRowBytes;
  const uint8_t* k_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_bytes;
  const uint8_t* v_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_bytes;
  const int32_t* pt =
      (page_table != nullptr) ? (page_table + static_cast<size_t>(sl) * page_table_stride) : nullptr;
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][128];
  const size_t q_base = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory_gqa_decode_blendq_warp32_core(
      q + q_base, k_cache, v_cache, out + q_base, pt,
      qh / 3u, seq_len, vattn, threadIdx.x, s_m, s_l, s_o, true);
}


// ---------------------------------------------------------------------------
// Wave-2 Roofline Kernels (M=1..8 Native 6.00-bpw T5P5 4-Way Quad MR8,
// Q8_0 SOA MR8 lm_head, BF16 Pair MR8, Fused ReLU^2 + FITQ2 Prep-X)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t dory_dot4_i8(int32_t a, int32_t b, int32_t c) {
  return __dp4a(a, b, c);
}

// Fused ReLU^2 + FITQ2 1-sided SUH Hadamard-128 input quantizer -> x_q8[M, K_pad] + x_ds[M, K_pad/128].
// Grid: (ceil(K_pad / 1024), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_relu2_fitq2_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    uint32_t M,
    uint32_t logical_K,
    uint32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= static_cast<int32_t>(M) || (blk << 7) >= static_cast<int32_t>(K_pad)) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * logical_K;
  auto r2 = [](float z) -> float {
    const float r = fmaxf(0.0f, z);
    return r * r;
  };
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 0]) * suh_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 1]) * suh_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 2]) * suh_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 3]) * suh_sign_at(suh_bits, c0 + 3)) : 0.0f;
    fwht128_warp(v, lane);
  } else {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 0]) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 1]) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 2]) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 3]) : 0.0f;
  }

  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, off, 32);
  }
  const uint32_t n_ksup = K_pad >> 7u;
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * n_ksup + blk] = make_float2(d, d * static_cast<float>(qsum));
  }
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * K_pad + (blk << 7) + (lane << 2)) = pk;
}

// Multi-row M=1..8 Q8_0 SOA GEMV: reads each 402 MiB lm_head / Q8_0 block ONCE across up to 8 tokens!
// Grid: (ceil(rows / 8), ceil(batch / 8), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_soa_mr8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m_base = blockIdx.y * 8u;
  if (row0 >= rows || m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const uint4* w0 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0) * cols);
  const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0 + 1u) * cols) : w0;
  const uint16_t* d0 = w_d + static_cast<size_t>(row0) * n_blks;
  const uint16_t* d1 = has1 ? (w_d + static_cast<size_t>(row0 + 1u) * n_blks) : d0;

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const uint4 q0_lo = w0[b * 2u];
    const uint4 q0_hi = w0[b * 2u + 1u];
    const float wd0 = fp16_bits_to_f32(d0[b]);
    uint4 q1_lo = q0_lo, q1_hi = q0_hi;
    float wd1 = 0.0f;
    if (has1) {
      q1_lo = w1[b * 2u];
      q1_hi = w1[b * 2u + 1u];
      wd1 = fp16_bits_to_f32(d1[b]);
    }
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const uint32_t m = m_base + mi;
      const uint4* xm_q8 = reinterpret_cast<const uint4*>(x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u));
      const float d_x = x_d_f32[static_cast<size_t>(m) * n_blks + b];
      const uint4 x_lo = xm_q8[b * 2u];
      const uint4 x_hi = xm_q8[b * 2u + 1u];
      int32_t s0 = 0;
      s0 = dory_dot4_i8(q0_lo.x, x_lo.x, s0);
      s0 = dory_dot4_i8(q0_lo.y, x_lo.y, s0);
      s0 = dory_dot4_i8(q0_lo.z, x_lo.z, s0);
      s0 = dory_dot4_i8(q0_lo.w, x_lo.w, s0);
      s0 = dory_dot4_i8(q0_hi.x, x_hi.x, s0);
      s0 = dory_dot4_i8(q0_hi.y, x_hi.y, s0);
      s0 = dory_dot4_i8(q0_hi.z, x_hi.z, s0);
      s0 = dory_dot4_i8(q0_hi.w, x_hi.w, s0);
      acc0[mi] = fmaf(wd0 * d_x, static_cast<float>(s0), acc0[mi]);
      if (has1) {
        int32_t s1 = 0;
        s1 = dory_dot4_i8(q1_lo.x, x_lo.x, s1);
        s1 = dory_dot4_i8(q1_lo.y, x_lo.y, s1);
        s1 = dory_dot4_i8(q1_lo.z, x_lo.z, s1);
        s1 = dory_dot4_i8(q1_lo.w, x_lo.w, s1);
        s1 = dory_dot4_i8(q1_hi.x, x_hi.x, s1);
        s1 = dory_dot4_i8(q1_hi.y, x_hi.y, s1);
        s1 = dory_dot4_i8(q1_hi.z, x_hi.z, s1);
        s1 = dory_dot4_i8(q1_hi.w, x_hi.w, s1);
        acc1[mi] = fmaf(wd1 * d_x, static_cast<float>(s1), acc1[mi]);
      }
    }
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
  const float b0 = (bias != nullptr) ? bias[row0] : 0.0f;
  const float b1 = (has1 && bias != nullptr) ? bias[row0 + 1u] : 0.0f;
  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    const float v0 = warp_reduce_sum(acc0[mi]) + b0;
    const float v1 = has1 ? (warp_reduce_sum(acc1[mi]) + b1) : 0.0f;
    if (lane == 0u) {
      float* dst0 = y + static_cast<size_t>(m_base + mi) * stride + col_offset + row0;
      if (add_mode) *dst0 += v0;
      else *dst0 = v0;
      if (has1) {
        float* dst1 = dst0 + 1u;
        if (add_mode) *dst1 += v1;
        else *dst1 = v1;
      }
    }
  }
}

// Fused 2-way BF16 MR8 GEMV (GDP a_proj[96] + b_proj[288], zero f32_to_bf16 launch, M=1..256).
// Grid: (ceil((rows0 + rows1) / 4), ceil(batch / 8), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_bf16_mr8_pair(
    const uint16_t* __restrict__ w0,
    const uint16_t* __restrict__ w1,
    float* __restrict__ y0,
    float* __restrict__ y1,
    const float* __restrict__ x,
    uint32_t rows0,
    uint32_t rows1,
    uint32_t cols,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_row = blockIdx.x * 4u + wid;
  const uint32_t m_base = blockIdx.y * 8u;
  const uint32_t tot_rows = rows0 + rows1;
  if (g_row >= tot_rows || m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);
  const bool is1 = (g_row >= rows0);
  const uint32_t r = is1 ? (g_row - rows0) : g_row;
  const uint32_t rows_m = is1 ? rows1 : rows0;
  const uint4* wv = reinterpret_cast<const uint4*>((is1 ? w1 : w0) + static_cast<size_t>(r) * cols);
  float* y_dst = is1 ? y1 : y0;
  const uint32_t n_vec = cols >> 3u;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float fw0 = bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
    const float fw1 = bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16u));
    const float fw2 = bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
    const float fw3 = bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16u));
    const float fw4 = bf16_bits_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu));
    const float fw5 = bf16_bits_to_f32(static_cast<uint16_t>(p.z >> 16u));
    const float fw6 = bf16_bits_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu));
    const float fw7 = bf16_bits_to_f32(static_cast<uint16_t>(p.w >> 16u));
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m_base + mi) * cols);
      const float4 x0 = xv[v * 2u];
      const float4 x1 = xv[v * 2u + 1u];
      float a = acc[mi];
      a = fmaf(fw0, x0.x, a);
      a = fmaf(fw1, x0.y, a);
      a = fmaf(fw2, x0.z, a);
      a = fmaf(fw3, x0.w, a);
      a = fmaf(fw4, x1.x, a);
      a = fmaf(fw5, x1.y, a);
      a = fmaf(fw6, x1.z, a);
      a = fmaf(fw7, x1.w, a);
      acc[mi] = a;
    }
  }
  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    const float sum = warp_reduce_sum(acc[mi]);
    if (lane == 0u) {
      y_dst[static_cast<size_t>(m_base + mi) * rows_m + r] = sum;
    }
  }
}

// Native 6.00-bpw T5P5 M=1..8 4-Way Multi-Output MR8 GEMV (tile_r = 16, 0 ULP diff vs M=1!).
// Decodes each 16x16 T5P5 (44 u32) trellis tile ONCE in registers and dots against all M<=8 rows!
// Grid: (tg_total, ceil(batch / 8), 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2_t5p5_mr8_quad(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s0, float* __restrict__ y0,
    uint32_t rows0, uint32_t stride0, uint32_t col_off0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s1, float* __restrict__ y1,
    uint32_t rows1, uint32_t stride1, uint32_t col_off1,
    const uint32_t* __restrict__ tiles2, const float* __restrict__ s2, float* __restrict__ y2,
    uint32_t rows2, uint32_t stride2, uint32_t col_off2,
    const uint32_t* __restrict__ tiles3, const float* __restrict__ s3, float* __restrict__ y3,
    uint32_t rows3, uint32_t stride3, uint32_t col_off3,
    uint32_t tg_p1, uint32_t tg_p2, uint32_t tg_p3,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint32_t n_mats,
    uint32_t K_pad,
    uint32_t batch) {
  const uint32_t gx = blockIdx.x;
  const uint32_t m_base = blockIdx.y * 8u;
  if (m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);

  uint32_t mi_mat = 0u;
  uint32_t tg_base = 0u;
  if (n_mats > 1u && gx >= tg_p1) { mi_mat = 1u; tg_base = tg_p1; }
  if (n_mats > 2u && gx >= tg_p2) { mi_mat = 2u; tg_base = tg_p2; }
  if (n_mats > 3u && gx >= tg_p3) { mi_mat = 3u; tg_base = tg_p3; }
  const uint32_t tr = gx - tg_base;

  const uint32_t* tiles = (mi_mat == 0u) ? tiles0 : (mi_mat == 1u) ? tiles1 : (mi_mat == 2u) ? tiles2 : tiles3;
  const float* s_eff    = (mi_mat == 0u) ? s0     : (mi_mat == 1u) ? s1     : (mi_mat == 2u) ? s2     : s3;
  float* y              = (mi_mat == 0u) ? y0     : (mi_mat == 1u) ? y1     : (mi_mat == 2u) ? y2     : y3;
  const uint32_t rows   = (mi_mat == 0u) ? rows0  : (mi_mat == 1u) ? rows1  : (mi_mat == 2u) ? rows2  : rows3;
  const uint32_t out_st = (mi_mat == 0u) ? stride0: (mi_mat == 1u) ? stride1: (mi_mat == 2u) ? stride2: stride3;
  const uint32_t col_off= (mi_mat == 0u) ? col_off0:(mi_mat == 1u) ? col_off1:(mi_mat == 2u) ? col_off2:col_off3;
  if ((tr << 4u) >= rows) return;

  __shared__ float s_part[8][8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t p0 = lhi << 1u;
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * 44u;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (uint32_t ks = wave; ks < n_ksup; ks += 8u) {
    int32_t isum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* ks_tiles = row_tiles + static_cast<size_t>(ks) * 352u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
      const uint32_t* tw = ks_tiles + static_cast<size_t>(ti) * 44u;
      uint32_t w0, w1;
      fitq2_decode_pair_i8x4<5>(tw, l16, p0, w0, w1);
      const size_t x_col_off = (static_cast<size_t>(ks) << 7u) + (ti << 4u) + (lhi << 3u);
      for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        const uint2 xv = *reinterpret_cast<const uint2*>(
            x_q8 + static_cast<size_t>(m_base + mi) * K_pad + x_col_off);
        int32_t s = isum[mi];
        s = dory_dot4_i8(w0, xv.x, s);
        s = dory_dot4_i8(w1, xv.y, s);
        isum[mi] = s;
      }
    }
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const float2 ds = x_ds[static_cast<size_t>(m_base + mi) * n_ksup + ks];
      acc[mi] = fmaf(ds.x, static_cast<float>(isum[mi]), acc[mi]);
    }
  }

  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    float v = acc[mi] + __shfl_xor_sync(0xffffffffu, acc[mi], 16, 32);
    if (lane < 16u) s_part[mi][wave][lane] = v;
  }
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      const float se = s_eff[out_n];
      const uint32_t stride = (out_st > 0u) ? out_st : rows;
      for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        const float val = se * (s_part[mi][0][tid] + s_part[mi][1][tid] + s_part[mi][2][tid] +
                                s_part[mi][3][tid] + s_part[mi][4][tid] + s_part[mi][5][tid] +
                                s_part[mi][6][tid] + s_part[mi][7][tid]);
        y[static_cast<size_t>(m_base + mi) * stride + col_off + out_n] = val;
      }
    }
  }
}

}  // extern "C"
