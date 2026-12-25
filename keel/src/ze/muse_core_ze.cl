// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) Core Muse Kernels.
//
// Shared FP16/BF16/Q8_1/FWHT-128/TQ4 device primitives + embed_norm, RMSNorms,
// SwiGLU, logit_softcap, topk, argmax, copy/fill, and soft_embed.

#ifndef ANNUL_MUSE_CORE_ZE_CL
#define ANNUL_MUSE_CORE_ZE_CL

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ---------------------------------------------------------------------------
// Common Scalar / Conversion / Math Helpers
// ---------------------------------------------------------------------------

inline float ze_f16_to_f32(ushort h) {
  return convert_float(as_half(h));
}

inline ushort ze_f32_to_f16(float f) {
  return as_ushort(convert_half_rte(f));
}

inline float ze_bf16_to_f32(ushort b) {
  return as_float(((uint)b) << 16u);
}

inline ushort ze_f32_to_bf16_rn(float f) {
  uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16u) | 0x0040u);
  uint rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
  return (ushort)((u + rounding_bias) >> 16u);
}

inline float ze_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float ze_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

// Signed int8 x int8 4-way dot product (packed in uint32).
inline int ze_dot4_i8(uint a, uint b) {
  char4 va = as_char4(a);
  char4 vb = as_char4(b);
  return (int)va.s0 * (int)vb.s0 + (int)va.s1 * (int)vb.s1 +
         (int)va.s2 * (int)vb.s2 + (int)va.s3 * (int)vb.s3;
}

inline int ze_sdot16(uint4 a, uint4 b) {
  return ze_dot4_i8(a.x, b.x) + ze_dot4_i8(a.y, b.y) +
         ze_dot4_i8(a.z, b.z) + ze_dot4_i8(a.w, b.w);
}

// 256-thread (16 x simd16) workgroup sum reduction using 16-float SLM scratch.
inline float ze_wg256_sum(float v, __local float* s16, int tid) {
  int sg = tid >> 4;
  int lane = tid & 15;
  float s = sub_group_reduce_add(v);
  if (lane == 0) s16[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = (tid < 16) ? s16[tid] : 0.0f;
  tot = sub_group_reduce_add(tot);
  if (tid == 0) s16[0] = tot;
  barrier(CLK_LOCAL_MEM_FENCE);
  float res = s16[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
}

// Uniform-barrier Q8_1 block-32 quantizer for 256-thread workgroups (8 blocks/iter).
// Every 2 consecutive simd16 subgroups (sg & ~1, sg | 1) form one 32-element block.
inline void ze_quant_q8_block32_wg256(
    float y, int active, int tid, __local float* s16,
    __global char* out_qs_blk, __global float* out_qd_blk) {
  int sg = tid >> 4;
  int lane = tid & 15;
  int lane32 = tid & 31;
  float a16 = sub_group_reduce_max(active ? fabs(y) : 0.0f);
  if (lane == 0) s16[sg] = a16;
  barrier(CLK_LOCAL_MEM_FENCE);
  float amax = fmax(s16[sg & ~1], s16[sg | 1]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (active) {
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_qs_blk[lane32] = (char)clamp((int)rint(y * inv_d), -127, 127);
    if (lane32 == 0) *out_qd_blk = d;
  }
}

// Zero-WG-barrier Q8_1 block-32 quantizer: each simd16 subgroup owns one full 32-element block.
inline void ze_quant_q8_block32_sg16(
    float y0, int act0, float y1, int act1, int lane,
    __global char* out_qs_blk, __global float* out_qd_blk) {
  float a = fmax(act0 ? fabs(y0) : 0.0f, act1 ? fabs(y1) : 0.0f);
  float amax = sub_group_reduce_max(a);
  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (act0) out_qs_blk[lane] = (char)clamp((int)rint(y0 * inv_d), -127, 127);
  if (act1) out_qs_blk[16 + lane] = (char)clamp((int)rint(y1 * inv_d), -127, 127);
  if (lane == 0) *out_qd_blk = d;
}

// ---------------------------------------------------------------------------
// House TurboQuant FWHT-128 + TQ4 Lloyd-Max Helpers (Exact Match to turboquant_kv.hpp)
// ---------------------------------------------------------------------------

#define ZE_FWHT_SIGN0 0x9e3779b9u
#define ZE_FWHT_SIGN1 0x7f4a7c15u
#define ZE_FWHT_SIGN2 0xf39cc060u
#define ZE_FWHT_SIGN3 0x4b9ace1du
#define ZE_INV_SQRT_128 0.08838834764831844f

inline uint ze_splitmix32(uint x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

inline uint ze_fwht_kv_salt(int layer_idx, int kv_head) {
  return (layer_idx < 0) ? 0u : ze_splitmix32((uint)layer_idx * 131u + (uint)kv_head);
}

inline float ze_tq4_fwht_sign_salted(int d, uint salt) {
  uint w = ((d < 32) ? ZE_FWHT_SIGN0
          : (d < 64) ? ZE_FWHT_SIGN1
          : (d < 96) ? ZE_FWHT_SIGN2
                     : ZE_FWHT_SIGN3) ^ salt;
  return ((w >> (uint)(d & 31)) & 1u) ? 1.0f : -1.0f;
}

inline float ze_tq4_fwht_sign(int d) {
  return ze_tq4_fwht_sign_salted(d, 0u);
}

inline uint ze_tq4_quantize(float xn) {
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

inline float ze_tq4_centroid(uint q) {
  __constant static const float kCent[16] = {
      -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
      -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
       0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
       1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
  };
  return kCent[q & 15u];
}

// In-place 128-element TurboQuant FWHT on a 128-float SLM buffer using 16 lanes (1 subgroup)
// OR 32 threads (2 subgroups): simple, exact, race-free SLM butterfly.
inline void ze_tq4_fwht128_slm_salted(__local float* x, int tid, int n_thr, int inverse, uint salt) {
  if (!inverse) {
    for (int d = tid; d < 128; d += n_thr) x[d] *= ze_tq4_fwht_sign_salted(d, salt);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (int h = 1; h < 128; h <<= 1) {
    for (int p = tid; p < 64; p += n_thr) {
      int blk = p / h;
      int j = p - blk * h;
      int i0 = blk * (h << 1) + j;
      int i1 = i0 + h;
      float a = x[i0];
      float b = x[i1];
      x[i0] = a + b;
      x[i1] = a - b;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (int d = tid; d < 128; d += n_thr) {
    float v = x[d] * ZE_INV_SQRT_128;
    if (inverse) v *= ze_tq4_fwht_sign_salted(d, salt);
    x[d] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

inline void ze_tq4_fwht128_slm(__local float* x, int tid, int n_thr, int inverse) {
  ze_tq4_fwht128_slm_salted(x, tid, n_thr, inverse, 0u);
}

// ---------------------------------------------------------------------------
// 1. k_muse_embed_norm (Grid: (M,1,1), Local: 256)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_embed_norm(
    __global const uchar* emb_w,
    __global const ushort* emb_sc,
    int emb_sc_stride,
    __global const int* token_ids,
    __global float* out_h,
    __global float* out_raw,
    int M,
    int D,
    int fmt,
    float eps) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  int tok = token_ids[m];
  __local float s16[16];

  float ss = 0.0f;
  __global float* dst_h = out_h + (size_t)m * (size_t)D;
  __global float* dst_r = out_raw ? (out_raw + (size_t)m * (size_t)D) : 0;

  for (int c = tid; c < D; c += 256) {
    float val = 0.0f;
    if (fmt == 0) {
      int b = c >> 5;
      char q = ((__global const char*)emb_w)[(size_t)tok * (size_t)D + (size_t)c];
      float d = ze_f16_to_f32(emb_sc[(size_t)tok * (size_t)emb_sc_stride + (size_t)b]);
      val = d * (float)q;
    } else if (fmt == 1) {
      val = ze_bf16_to_f32(((__global const ushort*)emb_w)[(size_t)tok * (size_t)D + (size_t)c]);
    } else {
      val = ((__global const float*)emb_w)[(size_t)tok * (size_t)D + (size_t)c];
    }
    dst_h[c] = val;
    if (dst_r) dst_r[c] = val;
    ss = fma(val, val, ss);
  }
  float tot = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(tot / (float)D + eps);
  for (int c = tid; c < D; c += 256) {
    dst_h[c] *= inv;
  }
}

// ---------------------------------------------------------------------------
// 2. k_muse_centered_rmsnorm & k_muse_centered_rmsnorm_q8 & k_muse_rmsnorm
// ---------------------------------------------------------------------------
inline void ze_rmsnorm_impl(
    __global const float* x,
    __global const float* w,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global char* out_qs,
    __global float* out_qd,
    __local float* s16,
    int M,
    int D,
    float eps,
    int centered) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __global const float* xm = x + (size_t)m * (size_t)D;

  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float v = xm[c];
    ss = fma(v, v, ss);
  }
  float tot = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(tot / (float)D + eps);

  __global float* ym = out_f32 ? (out_f32 + (size_t)m * (size_t)D) : 0;
  __global ushort* yf = out_f16 ? (out_f16 + (size_t)m * (size_t)D) : 0;
  __global ushort* yb = out_bf16 ? (out_bf16 + (size_t)m * (size_t)D) : 0;
  int nblk = D >> 5;
  __global char* qsm = out_qs ? (out_qs + (size_t)m * (size_t)D) : 0;
  __global float* qdm = out_qd ? (out_qd + (size_t)m * (size_t)nblk) : 0;
  int lim = (D + 255) & ~255;

  for (int c = tid; c < lim; c += 256) {
    int active = (c < D);
    float y = 0.0f;
    if (active) {
      float wv = centered ? (1.0f + w[c]) : w[c];
      y = xm[c] * inv * wv;
      if (ym) ym[c] = y;
      if (yf) yf[c] = ze_f32_to_f16(y);
      if (yb) yb[c] = ze_f32_to_bf16_rn(y);
    }
    if (qsm && qdm) {
      int b = c >> 5;
      ze_quant_q8_block32_wg256(y, active, tid, s16, qsm + (size_t)b * 32u, qdm + b);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_centered_rmsnorm(
    __global const float* x,
    __global const float* w,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M,
    int D,
    float eps) {
  __local float s16[16];
  ze_rmsnorm_impl(x, w, out_f32, out_f16, out_bf16, 0, 0, s16, M, D, eps, 1);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_centered_rmsnorm_q8(
    __global const float* x,
    __global const float* w,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global char* out_qs,
    __global float* out_qd,
    int M,
    int D,
    float eps) {
  __local float s16[16];
  ze_rmsnorm_impl(x, w, out_f32, out_f16, out_bf16, out_qs, out_qd, s16, M, D, eps, 1);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_rmsnorm(
    __global const float* x,
    __global const float* w,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global char* out_qs,
    __global float* out_qd,
    int M,
    int D,
    float eps) {
  __local float s16[16];
  ze_rmsnorm_impl(x, w, out_f32, out_f16, out_bf16, out_qs, out_qd, s16, M, D, eps, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_quant_x_q8_1(
    __global const float* x,
    __global char* out_qs,
    __global float* out_qd,
    int M,
    int K) {
  int tid = (int)get_local_id(0);
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int nblk = K >> 5;
  int b = (int)get_group_id(0) * 8 + wave;
  int m = (int)get_group_id(1);
  if (m >= M) return;
  __local float s16[16];
  int active = (b < nblk);
  size_t base = (size_t)m * (size_t)K + (size_t)b * 32u;
  float val = active ? x[base + (size_t)lane32] : 0.0f;
  ze_quant_q8_block32_wg256(val, active, tid, s16, out_qs + base,
                            out_qd + (size_t)m * (size_t)nblk + (size_t)b);
}

// ---------------------------------------------------------------------------
// 3. k_muse_post_res_pre_norm (Grid: (M,1,1), Local: 256)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_post_res_pre_norm(
    __global float* res,
    __global const float* delta,
    __global const float* post_w,
    __global const float* pre_w,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global char* out_qs,
    __global float* out_qd,
    __global float* tap_dst,
    __global ushort* tap_f16_dst,
    int tap_stride,
    int M,
    int D,
    float post_eps,
    float pre_eps,
    int pre_centered) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  __local float s16[16];
  __local float s_buf[8192];

  __global float* rm = res + (size_t)m * (size_t)D;
  __global const float* dm = delta + (size_t)m * (size_t)D;
  __global float* tapm = tap_dst ? (tap_dst + (size_t)m * (size_t)tap_stride) : 0;
  __global ushort* tap16m = tap_f16_dst ? (tap_f16_dst + (size_t)m * (size_t)tap_stride) : 0;
  __global float* ym = out_f32 ? (out_f32 + (size_t)m * (size_t)D) : 0;
  __global ushort* yf = out_f16 ? (out_f16 + (size_t)m * (size_t)D) : 0;
  __global ushort* yb = out_bf16 ? (out_bf16 + (size_t)m * (size_t)D) : 0;
  int nblk = D >> 5;
  __global char* qsm = out_qs ? (out_qs + (size_t)m * (size_t)D) : 0;
  __global float* qdm = out_qd ? (out_qd + (size_t)m * (size_t)nblk) : 0;

  // Fast SLM-cached float4 path (1x global read of delta/res, 0 WG barriers in q8 loop!).
  if (D <= 8192 && (D & 3) == 0) {
    int d4 = D >> 2;
    __global const float4* dm4 = (__global const float4*)dm;
    __global float4* rm4 = (__global float4*)rm;
    __global const float4* pw4 = (__global const float4*)post_w;
    __local float4* sb4 = (__local float4*)s_buf;
    float ss1 = 0.0f;
    for (int i = tid; i < d4; i += 256) {
      float4 d = dm4[i];
      sb4[i] = d;
      ss1 = fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, fma(d.w, d.w, ss1))));
    }
    float t1 = ze_wg256_sum(ss1, s16, tid);
    float inv1 = rsqrt(t1 / (float)D + post_eps);

    float ss2 = 0.0f;
    for (int i = tid; i < d4; i += 256) {
      float4 d = sb4[i];
      float4 r = rm4[i];
      float4 pw = pw4[i];
      float4 h = r + d * inv1 * ((float4)(1.0f) + pw);
      rm4[i] = h;
      sb4[i] = h;
      if (tapm) {
        int c = i << 2;
        vstore4(h, 0, tapm + c);
      }
      if (tap16m) {
        int c = i << 2;
        tap16m[c + 0] = ze_f32_to_f16(h.x);
        tap16m[c + 1] = ze_f32_to_f16(h.y);
        tap16m[c + 2] = ze_f32_to_f16(h.z);
        tap16m[c + 3] = ze_f32_to_f16(h.w);
      }
      ss2 = fma(h.x, h.x, fma(h.y, h.y, fma(h.z, h.z, fma(h.w, h.w, ss2))));
    }
    if (!pre_w) return;
    float t2 = ze_wg256_sum(ss2, s16, tid);
    float inv2 = rsqrt(t2 / (float)D + pre_eps);

    if (qsm && qdm) {
      for (int c_base = 0; c_base < D; c_base += 512) {
        int b0 = c_base + (sg << 5);
        if (b0 >= D) break;
        int c0 = b0 + lane;
        int c1 = b0 + 16 + lane;
        int a0 = (c0 < D);
        int a1 = (c1 < D);
        float y0 = 0.0f, y1 = 0.0f;
        if (a0) {
          float wv = pre_centered ? (1.0f + pre_w[c0]) : pre_w[c0];
          y0 = s_buf[c0] * inv2 * wv;
          if (ym) ym[c0] = y0;
          if (yf) yf[c0] = ze_f32_to_f16(y0);
          if (yb) yb[c0] = ze_f32_to_bf16_rn(y0);
        }
        if (a1) {
          float wv = pre_centered ? (1.0f + pre_w[c1]) : pre_w[c1];
          y1 = s_buf[c1] * inv2 * wv;
          if (ym) ym[c1] = y1;
          if (yf) yf[c1] = ze_f32_to_f16(y1);
          if (yb) yb[c1] = ze_f32_to_bf16_rn(y1);
        }
        int blk = b0 >> 5;
        ze_quant_q8_block32_sg16(y0, a0, y1, a1, lane, qsm + (size_t)blk * 32u, qdm + blk);
      }
    } else {
      for (int i = tid; i < d4; i += 256) {
        int c = i << 2;
        float4 pw = vload4(0, pre_w + c);
        float4 wv = pre_centered ? ((float4)(1.0f) + pw) : pw;
        float4 y = sb4[i] * inv2 * wv;
        if (ym) vstore4(y, 0, ym + c);
        if (yf) {
          yf[c + 0] = ze_f32_to_f16(y.x); yf[c + 1] = ze_f32_to_f16(y.y);
          yf[c + 2] = ze_f32_to_f16(y.z); yf[c + 3] = ze_f32_to_f16(y.w);
        }
        if (yb) {
          yb[c + 0] = ze_f32_to_bf16_rn(y.x); yb[c + 1] = ze_f32_to_bf16_rn(y.y);
          yb[c + 2] = ze_f32_to_bf16_rn(y.z); yb[c + 3] = ze_f32_to_bf16_rn(y.w);
        }
      }
    }
    return;
  }

  float ss1 = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float d = dm[c];
    ss1 = fma(d, d, ss1);
  }
  float t1 = ze_wg256_sum(ss1, s16, tid);
  float inv1 = rsqrt(t1 / (float)D + post_eps);

  float ss2 = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float h = rm[c] + dm[c] * inv1 * (1.0f + post_w[c]);
    rm[c] = h;
    if (tapm) tapm[c] = h;
    if (tap16m) tap16m[c] = ze_f32_to_f16(h);
    ss2 = fma(h, h, ss2);
  }
  if (!pre_w) return;

  float t2 = ze_wg256_sum(ss2, s16, tid);
  float inv2 = rsqrt(t2 / (float)D + pre_eps);

  int lim = (D + 255) & ~255;
  for (int c = tid; c < lim; c += 256) {
    int active = (c < D);
    float y = 0.0f;
    if (active) {
      float wv = pre_centered ? (1.0f + pre_w[c]) : pre_w[c];
      y = rm[c] * inv2 * wv;
      if (ym) ym[c] = y;
      if (yf) yf[c] = ze_f32_to_f16(y);
      if (yb) yb[c] = ze_f32_to_bf16_rn(y);
    }
    if (qsm && qdm) {
      int b = c >> 5;
      ze_quant_q8_block32_wg256(y, active, tid, s16, qsm + (size_t)b * 32u, qdm + b);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. SwiGLU, Logit Softcap, Copy, Fill, Argmax, TopK, Soft-Embed
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_swiglu(
    __global const float* gu,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M,
    int H) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int m = (int)get_group_id(1);
  if (c >= H || m >= M) return;
  __global const float* row = gu + (size_t)m * (size_t)(2 * H);
  float v = ze_silu(row[c]) * row[H + c];
  size_t idx = (size_t)m * (size_t)H + (size_t)c;
  if (out_f32) out_f32[idx] = v;
  if (out_f16) out_f16[idx] = ze_f32_to_f16(v);
  if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(v);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_swiglu_q8(
    __global const float* gu,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global char* out_qs,
    __global float* out_qd,
    int M,
    int H) {
  int tid = (int)get_local_id(0);
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int nblk = H >> 5;
  int b = (int)get_group_id(0) * 8 + wave;
  int m = (int)get_group_id(1);
  if (m >= M) return;
  __local float s16[16];
  int active = (b < nblk);
  float v = 0.0f;
  if (active) {
    int c = b * 32 + lane32;
    __global const float* row = gu + (size_t)m * (size_t)(2 * H);
    v = ze_silu(row[c]) * row[H + c];
    size_t idx = (size_t)m * (size_t)H + (size_t)c;
    if (out_f32) out_f32[idx] = v;
    if (out_f16) out_f16[idx] = ze_f32_to_f16(v);
    if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(v);
  }
  if (out_qs && out_qd) {
    ze_quant_q8_block32_wg256(
        v, active, tid, s16,
        out_qs + (size_t)m * (size_t)H + (size_t)b * 32u,
        out_qd + (size_t)m * (size_t)nblk + (size_t)b);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_logit_softcap(
    __global float* logits,
    int M,
    int V,
    float output_multiplier,
    float softcap) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int m = (int)get_group_id(1);
  if (c >= V || m >= M) return;
  size_t idx = (size_t)m * (size_t)V + (size_t)c;
  float x = logits[idx] * output_multiplier;
  if (softcap > 0.0f) x = softcap * tanh(x / softcap);
  logits[idx] = x;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_copy_cols_f32(
    __global const float* src,
    __global float* dst,
    int M,
    int cols,
    int dst_col_off,
    int dst_stride) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int m = (int)get_group_id(1);
  if (c >= cols || m >= M) return;
  dst[(size_t)m * (size_t)dst_stride + (size_t)(dst_col_off + c)] =
      src[(size_t)m * (size_t)cols + (size_t)c];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fill_f32(__global float* dst, int count, float value) {
  int idx4 = ((int)get_group_id(0) * 256 + (int)get_local_id(0)) * 4;
  if (idx4 >= count) return;
  if (idx4 + 3 < count) {
    dst[idx4 + 0] = value;
    dst[idx4 + 1] = value;
    dst[idx4 + 2] = value;
    dst[idx4 + 3] = value;
  } else {
    for (int i = idx4; i < count; ++i) dst[i] = value;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_argmax_f32(
    __global const float* logits,
    __global int* out_ids,
    int M_logit,
    int V) {
  int m = (int)get_group_id(0);
  if (m >= M_logit) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  __global const float* row = logits + (size_t)m * (size_t)V;
  float bv = -1e30f;
  int bi = 0;
  for (int v = tid; v < V; v += 256) {
    float x = row[v];
    if (x > bv || (x == bv && v < bi)) {
      bv = x;
      bi = v;
    }
  }
  for (uint off = 8u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(bv, off);
    int oi = intel_sub_group_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __local float sv[16];
  __local int si[16];
  if (lane == 0) {
    sv[sg] = bv;
    si[sg] = bi;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float gv = sv[0];
    int gi = si[0];
    for (int s = 1; s < 16; ++s) {
      if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) {
        gv = sv[s];
        gi = si[s];
      }
    }
    out_ids[m] = gi;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_topk_f32(
    __global const float* logits,
    __global float* out_vals,
    __global int* out_ids,
    int M,
    int V,
    int K) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  __global const float* row = logits + (size_t)m * (size_t)V;

  float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int li[4] = {-1, -1, -1, -1};
  for (int v = tid; v < V; v += 256) {
    float x = row[v];
    if (x > lv[3]) {
      lv[3] = x; li[3] = v;
      if (lv[3] > lv[2]) { float tv = lv[2]; int ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti; }
      if (lv[2] > lv[1]) { float tv = lv[1]; int ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti; }
      if (lv[1] > lv[0]) { float tv = lv[0]; int ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti; }
    }
  }
  __local float s_v[1024];
  __local int s_i[1024];
  __local float s_wv[16];
  __local int s_wi[16];
  __local int s_wp[16];
  for (int j = 0; j < 4; ++j) {
    s_v[tid * 4 + j] = lv[j];
    s_i[tid * 4 + j] = li[j];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (int k = 0; k < K; ++k) {
    float bv = -1e30f;
    int bi = -1;
    int bp = -1;
    for (int j = 0; j < 4; ++j) {
      int pos = tid * 4 + j;
      float cv = s_v[pos];
      if (cv > bv) { bv = cv; bi = s_i[pos]; bp = pos; }
    }
    for (uint off = 8u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(bv, off);
      int oi = intel_sub_group_shuffle_xor(bi, off);
      int op = intel_sub_group_shuffle_xor(bp, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
    }
    if (lane == 0) { s_wv[sg] = bv; s_wi[sg] = bi; s_wp[sg] = bp; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      float gv = s_wv[0];
      int gi = s_wi[0];
      int gp = s_wp[0];
      for (int s = 1; s < 16; ++s) {
        if (s_wv[s] > gv || (s_wv[s] == gv && s_wi[s] < gi)) {
          gv = s_wv[s]; gi = s_wi[s]; gp = s_wp[s];
        }
      }
      out_vals[(size_t)m * (size_t)K + (size_t)k] = gv;
      out_ids[(size_t)m * (size_t)K + (size_t)k] = gi;
      if (gp >= 0) s_v[gp] = -1e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_solospec_soft_embed(
    __global const uchar* emb_w,
    __global const ushort* emb_sc,
    int emb_sc_stride,
    __global const int* slot_tok_ids,
    __global const float* slot_probs,
    __global const int* slot_counts,
    __global float* out_h,
    __global float* out_raw,
    int B,
    int max_k,
    int D,
    int fmt,
    float eps) {
  int m = (int)get_group_id(0);
  if (m >= B) return;
  int tid = (int)get_local_id(0);
  int k_cnt = clamp(slot_counts[m], 1, max_k);
  __global const int* toks = slot_tok_ids + (size_t)m * (size_t)max_k;
  __global const float* probs = slot_probs + (size_t)m * (size_t)max_k;
  __local float s16[16];
  __global float* dst_h = out_h + (size_t)m * (size_t)D;
  __global float* dst_r = out_raw ? (out_raw + (size_t)m * (size_t)D) : 0;

  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float val = 0.0f;
    for (int k = 0; k < k_cnt; ++k) {
      int tok = toks[k];
      float p = probs[k];
      if (p == 0.0f || tok < 0) continue;
      float e = 0.0f;
      if (fmt == 0) {
        int b = c >> 5;
        char q = ((__global const char*)emb_w)[(size_t)tok * (size_t)D + (size_t)c];
        float d = ze_f16_to_f32(emb_sc[(size_t)tok * (size_t)emb_sc_stride + (size_t)b]);
        e = d * (float)q;
      } else if (fmt == 1) {
        e = ze_bf16_to_f32(((__global const ushort*)emb_w)[(size_t)tok * (size_t)D + (size_t)c]);
      } else {
        e = ((__global const float*)emb_w)[(size_t)tok * (size_t)D + (size_t)c];
      }
      val = fma(p, e, val);
    }
    dst_h[c] = val;
    if (dst_r) dst_r[c] = val;
    ss = fma(val, val, ss);
  }
  float tot = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(tot / (float)D + eps);
  for (int c = tid; c < D; c += 256) dst_h[c] *= inv;
}

#endif  // ANNUL_MUSE_CORE_ZE_CL
