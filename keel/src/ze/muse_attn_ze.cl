// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) KV Write, GQA-16 Attention,
// FlashDecoding Split-K, Prefill FA2, Tree Verify, and KV Compaction (FP16 & TQ4).

#ifndef ANNUL_MUSE_ATTN_ZE_CL
#define ANNUL_MUSE_ATTN_ZE_CL

#include "muse_core_ze.cl"

// ---------------------------------------------------------------------------
// 1. QK Weightless RMSNorm + NeoX RoPE/NoPE + KV Write (FP16 & TQ4, Linear & Tree)
// ---------------------------------------------------------------------------

inline void ze_qk_norm_rope_kv_fp16_impl(
    __global float* qkvg,
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __local float* s_sum,
    int rope_pos,
    int kv_pos,
    int h_idx,
    int m,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_ring_cap,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int half_hd = head_dim >> 1;
  int qdim = n_heads * head_dim;
  int kvdim = n_kv * head_dim;
  int stride = 2 * qdim + 2 * kvdim;
  __global float* row = qkvg + (size_t)m * (size_t)stride;

  int is_q = (h_idx < n_heads);
  int kh = is_q ? h_idx : (h_idx - n_heads);
  __global float* vec = is_q ? (row + (size_t)kh * (size_t)head_dim)
                             : (row + (size_t)(2 * qdim) + (size_t)kh * (size_t)head_dim);

  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fma(x0, x0, x1 * x1);
  }
  float s16 = sub_group_reduce_add(ss);
  if (lane == 0) s_sum[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  float inv = rsqrt(tot / (float)head_dim + qk_eps);
  float mult = is_q ? (inv * qk_scale_factor) : inv;

  if (tid < half_hd) {
    float y0 = x0 * mult;
    float y1 = x1 * mult;
    if (rope_theta > 0.0f) {
      float freq = (float)rope_pos * exp2(-log2(rope_theta) * (float)(2 * tid) / (float)head_dim);
      float c_val;
      float s_val = sincos(freq, &c_val);
      float r0 = y0 * c_val - y1 * s_val;
      float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0;
      vec[tid + half_hd] = y1;
    } else {
      int wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
      __global ushort* kc = slot_k_ptrs ? (__global ushort*)slot_k_ptrs[m] : k_cache_single;
      __global ushort* vc = slot_v_ptrs ? (__global ushort*)slot_v_ptrs[m] : v_cache_single;
      __global ushort* kdst = kc + (size_t)wpos * (size_t)kvdim + (size_t)kh * (size_t)head_dim;
      __global ushort* vdst = vc + (size_t)wpos * (size_t)kvdim + (size_t)kh * (size_t)head_dim;
      __global const float* vsrc = row + (size_t)(2 * qdim + kvdim) + (size_t)kh * (size_t)head_dim;
      kdst[tid] = ze_f32_to_f16(y0);
      kdst[tid + half_hd] = ze_f32_to_f16(y1);
      vdst[tid] = ze_f32_to_f16(vsrc[tid]);
      vdst[tid + half_hd] = ze_f32_to_f16(vsrc[tid + half_hd]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write(
    __global float* qkvg,
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    int pos0,
    int M,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_window,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv) return;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  __local float s_sum[4];
  ze_qk_norm_rope_kv_fp16_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_sum,
      pos, pos, h_idx, m, n_heads, n_kv, head_dim, swa_window, rope_theta, qk_eps, qk_scale_factor);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write_tree(
    __global float* qkvg,
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_kv_pos,
    __global const int* dev_base_pos,
    int pos0,
    int M,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_ring_cap,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv) return;
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int rope_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);
  __local float s_sum[4];
  ze_qk_norm_rope_kv_fp16_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_sum,
      rope_pos, kv_pos, h_idx, m, n_heads, n_kv, head_dim, swa_ring_cap, rope_theta, qk_eps,
      qk_scale_factor);
}

// TQ4 KV Write (Local: 32 = 2 simd16 subgroups, head_dim == 128)
inline void ze_qk_norm_rope_kv_tq4_impl(
    __global float* qkvg,
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __local float* s_vec,
    __local float* s_red,
    int rope_pos,
    int kv_pos,
    int h_idx,
    int m,
    int n_heads,
    int n_kv,
    int swa_ring_cap,
    int tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int tid = (int)get_local_id(0);  // 0..31
  int sg = tid >> 4;
  int lane = tid & 15;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global float* row = qkvg + (size_t)m * (size_t)stride;

  int is_q = (h_idx < n_heads);
  int kh = is_q ? h_idx : (h_idx - n_heads);
  __global float* vec = is_q ? (row + (size_t)kh * 128u)
                             : (row + (size_t)(2 * qdim) + (size_t)kh * 128u);

  float ss = 0.0f;
  for (int i = 0; i < 4; ++i) {
    int d = tid * 4 + i;
    float v = vec[d];
    s_vec[d] = v;
    ss = fma(v, v, ss);
  }
  float s16 = sub_group_reduce_add(ss);
  if (lane == 0) s_red[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  float inv = rsqrt((s_red[0] + s_red[1]) * (1.0f / 128.0f) + qk_eps) * (is_q ? qk_scale_factor : 1.0f);

  // Scale + optional NeoX RoPE (d, d+64)
  for (int i = 0; i < 2; ++i) {
    int d = tid * 2 + i;  // 0..63 across 32 threads!
    float y0 = s_vec[d] * inv;
    float y1 = s_vec[d + 64] * inv;
    if (rope_theta > 0.0f) {
      float freq = (float)rope_pos * exp2(-log2(rope_theta) * (float)(2 * d) / 128.0f);
      float c_val;
      float s_val = sincos(freq, &c_val);
      float r0 = y0 * c_val - y1 * s_val;
      float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    s_vec[d] = y0;
    s_vec[d + 64] = y1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Forward FWHT-128
  ze_tq4_fwht128_slm(s_vec, tid, 32, 0);
  if (is_q) {
    for (int i = 0; i < 4; ++i) vec[tid * 4 + i] = s_vec[tid * 4 + i];
    return;
  }

  // Quantize K (unbiased scale) and V (MSE scale)
  int wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
  __global uchar* kc = slot_k_ptrs ? (__global uchar*)slot_k_ptrs[m] : k_cache_single;
  __global uchar* vc = slot_v_ptrs ? (__global uchar*)slot_v_ptrs[m] : v_cache_single;
  __global uchar* krow = kc + (size_t)wpos * (size_t)tq4_row_bytes;
  __global uchar* vrow = vc + (size_t)wpos * (size_t)tq4_row_bytes;

  // Pass 0 = K (already in s_vec), Pass 1 = V (load + FWHT-128)
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      __global const float* vsrc = row + (size_t)(2 * qdim + kvdim) + (size_t)kh * 128u;
      for (int i = 0; i < 4; ++i) s_vec[tid * 4 + i] = vsrc[tid * 4 + i];
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_tq4_fwht128_slm(s_vec, tid, 32, 0);
    }
    float u0 = s_vec[tid * 4 + 0], u1 = s_vec[tid * 4 + 1],
          u2 = s_vec[tid * 4 + 2], u3 = s_vec[tid * 4 + 3];
    float uu16 = sub_group_reduce_add(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3);
    if (lane == 0) s_red[sg] = uu16;
    barrier(CLK_LOCAL_MEM_FENCE);
    float uu = s_red[0] + s_red[1];
    barrier(CLK_LOCAL_MEM_FENCE);
    float rms = sqrt(uu * (1.0f / 128.0f));
    ushort pk = 0u;
    ushort sc = 0u;
    if (rms > 1e-12f) {
      float ir = 1.0f / rms;
      uint q0 = ze_tq4_quantize(u0 * ir), q1 = ze_tq4_quantize(u1 * ir),
           q2 = ze_tq4_quantize(u2 * ir), q3 = ze_tq4_quantize(u3 * ir);
      float c0 = ze_tq4_centroid(q0), c1 = ze_tq4_centroid(q1),
            c2 = ze_tq4_centroid(q2), c3 = ze_tq4_centroid(q3);
      float uz16 = sub_group_reduce_add(u0 * c0 + u1 * c1 + u2 * c2 + u3 * c3);
      if (lane == 0) s_red[sg] = uz16;
      barrier(CLK_LOCAL_MEM_FENCE);
      float uz = s_red[0] + s_red[1];
      barrier(CLK_LOCAL_MEM_FENCE);
      float zz16 = sub_group_reduce_add(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
      if (lane == 0) s_red[sg] = zz16;
      barrier(CLK_LOCAL_MEM_FENCE);
      float zz = s_red[0] + s_red[1];
      barrier(CLK_LOCAL_MEM_FENCE);
      float alpha = (pass == 0) ? ((uz > 1e-12f) ? (uu / uz) : rms)
                                : ((zz > 1e-12f) ? (uz / zz) : rms);
      pk = (ushort)(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
      sc = ze_f32_to_f16(alpha);
    }
    __global uchar* dst_row = (pass == 0) ? krow : vrow;
    ((__global ushort*)(dst_row + (size_t)kh * 64u))[tid] = pk;
    if (tid == 0) {
      size_t sc_off = (size_t)n_kv * 64u + (size_t)kh * 2u;
      *((__global ushort*)(dst_row + sc_off)) = sc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write_tq4(
    __global float* qkvg,
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    int pos0,
    int M,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_ring_cap,
    int tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  __local float s_vec[128];
  __local float s_red[2];
  ze_qk_norm_rope_kv_tq4_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_vec, s_red,
      pos, pos, h_idx, m, n_heads, n_kv, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write_tree_tq4(
    __global float* qkvg,
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_kv_pos,
    __global const int* dev_base_pos,
    int pos0,
    int M,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_ring_cap,
    int tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int rope_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);
  __local float s_vec[128];
  __local float s_red[2];
  ze_qk_norm_rope_kv_tq4_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_vec, s_red,
      rope_pos, kv_pos, h_idx, m, n_heads, n_kv, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor);
}

// ---------------------------------------------------------------------------
// 2. Shared GQA-16 Online-Softmax Core (128 threads = 8 simd16 subgroups,
//    each subgroup owns 2 Q heads x 8 dims/lane; K/V loaded ONCE per step into
//    2 KiB SLM -> 16x KV DRAM reuse, 0 spills, exact FP16 & TQ4 parity!).
// ---------------------------------------------------------------------------

inline void ze_gqa16_step_accum(
    __local const float* sK,
    __local const float* sV,
    int lane,
    int has0,
    int has1,
    const float q0[8],
    const float q1[8],
    float* m0, float* l0, float o0[8],
    float* m1, float* l1, float o1[8]) {
  int d0 = lane << 3;
  float k0 = sK[d0 + 0], k1 = sK[d0 + 1], k2 = sK[d0 + 2], k3 = sK[d0 + 3],
        k4 = sK[d0 + 4], k5 = sK[d0 + 5], k6 = sK[d0 + 6], k7 = sK[d0 + 7];
  float v0 = sV[d0 + 0], v1 = sV[d0 + 1], v2 = sV[d0 + 2], v3 = sV[d0 + 3],
        v4 = sV[d0 + 4], v5 = sV[d0 + 5], v6 = sV[d0 + 6], v7 = sV[d0 + 7];
  if (has0) {
    float d = q0[0] * k0 + q0[1] * k1 + q0[2] * k2 + q0[3] * k3 +
              q0[4] * k4 + q0[5] * k5 + q0[6] * k6 + q0[7] * k7;
    float sc = sub_group_reduce_add(d);
    float nm = fmax(*m0, sc);
    float al = exp2(*m0 - nm);
    float p = exp2(sc - nm);
    *l0 = (*l0) * al + p;
    *m0 = nm;
    o0[0] = fma(p, v0, o0[0] * al); o0[1] = fma(p, v1, o0[1] * al);
    o0[2] = fma(p, v2, o0[2] * al); o0[3] = fma(p, v3, o0[3] * al);
    o0[4] = fma(p, v4, o0[4] * al); o0[5] = fma(p, v5, o0[5] * al);
    o0[6] = fma(p, v6, o0[6] * al); o0[7] = fma(p, v7, o0[7] * al);
  }
  if (has1) {
    float d = q1[0] * k0 + q1[1] * k1 + q1[2] * k2 + q1[3] * k3 +
              q1[4] * k4 + q1[5] * k5 + q1[6] * k6 + q1[7] * k7;
    float sc = sub_group_reduce_add(d);
    float nm = fmax(*m1, sc);
    float al = exp2(*m1 - nm);
    float p = exp2(sc - nm);
    *l1 = (*l1) * al + p;
    *m1 = nm;
    o1[0] = fma(p, v0, o1[0] * al); o1[1] = fma(p, v1, o1[1] * al);
    o1[2] = fma(p, v2, o1[2] * al); o1[3] = fma(p, v3, o1[3] * al);
    o1[4] = fma(p, v4, o1[4] * al); o1[5] = fma(p, v5, o1[5] * al);
    o1[6] = fma(p, v6, o1[6] * al); o1[7] = fma(p, v7, o1[7] * al);
  }
}

inline void ze_load_kv_fp16_slm(
    __global const ushort* kc,
    __global const ushort* vc,
    int slot_t, int kvdim, int kvh, int tid,
    __local float* sK, __local float* sV) {
  size_t off = (size_t)slot_t * (size_t)kvdim + (size_t)kvh * 128u + (size_t)tid;
  sK[tid] = ze_f16_to_f32(kc[off]);
  sV[tid] = ze_f16_to_f32(vc[off]);
}

inline void ze_load_kv_tq4_slm(
    __global const uchar* kc,
    __global const uchar* vc,
    int slot_t, int tq4_row_bytes, int n_kv, int kvh, int tid,
    __local float* sK, __local float* sV) {
  __global const uchar* krow = kc + (size_t)slot_t * (size_t)tq4_row_bytes;
  __global const uchar* vrow = vc + (size_t)slot_t * (size_t)tq4_row_bytes;
  size_t sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + sc_off)));
  float vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + sc_off)));
  uchar kb = krow[(size_t)kvh * 64u + (size_t)(tid >> 1)];
  uchar vb = vrow[(size_t)kvh * 64u + (size_t)(tid >> 1)];
  uint kq = (tid & 1) ? ((uint)(kb >> 4) & 15u) : ((uint)kb & 15u);
  uint vq = (tid & 1) ? ((uint)(vb >> 4) & 15u) : ((uint)vb & 15u);
  sK[tid] = ze_tq4_centroid(kq) * ksc;
  sV[tid] = ze_tq4_centroid(vq) * vsc;
}

// Register-only 128-element TurboQuant FWHT across 16 lanes x 8 floats/lane (ZERO SLM/barriers!).
inline void ze_tq4_fwht128_sg16(float v[8], int lane, int inverse) {
  int d0 = lane << 3;
  if (!inverse) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= ze_tq4_fwht_sign(d0 + i);
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a = v[i], b = v[i + 1];
    v[i] = a + b; v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
    v[i] = a0 + b0; v[i + 1] = a1 + b1;
    v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = v[i], b = v[i + 4];
    v[i] = a + b; v[i + 4] = a - b;
  }
  #pragma unroll
  for (uint mask = 1u; mask <= 8u; mask <<= 1) {
    int hi = (lane & (int)mask) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float other = intel_sub_group_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = v[i] * ZE_INV_SQRT_128;
    v[i] = inverse ? (val * ze_tq4_fwht_sign(d0 + i)) : val;
  }
}

// Inverse FWHT-128 in registers across 16 lanes x 8 floats/lane (ZERO SLM!).
inline void ze_tq4_inv_fwht128_sg16(float v[8], int lane) {
  ze_tq4_fwht128_sg16(v, lane, 1);
}

#define ZE_LOG2E 1.4426950408889634f

// Batched 4-token GQA-16 online-softmax step (uses pre-multiplied LOG2E scale + exp2!).
inline void ze_gqa16_tile4_accum(
    __local const float sK[4][128],
    __local const float sV[4][128],
    int count,
    int lane,
    int has0,
    int has1,
    const float q0[8],
    const float q1[8],
    float* m0, float* l0, float o0[8],
    float* m1, float* l1, float o1[8]) {
  int d0 = lane << 3;
  for (int j = 0; j < count; ++j) {
    float k0 = sK[j][d0+0], k1 = sK[j][d0+1], k2 = sK[j][d0+2], k3 = sK[j][d0+3],
          k4 = sK[j][d0+4], k5 = sK[j][d0+5], k6 = sK[j][d0+6], k7 = sK[j][d0+7];
    float v0 = sV[j][d0+0], v1 = sV[j][d0+1], v2 = sV[j][d0+2], v3 = sV[j][d0+3],
          v4 = sV[j][d0+4], v5 = sV[j][d0+5], v6 = sV[j][d0+6], v7 = sV[j][d0+7];
    if (has0) {
      float d = q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3 + q0[4]*k4 + q0[5]*k5 + q0[6]*k6 + q0[7]*k7;
      float sc = sub_group_reduce_add(d);
      float nm = fmax(*m0, sc);
      float al = exp2(*m0 - nm);
      float p = exp2(sc - nm);
      *l0 = (*l0) * al + p;
      *m0 = nm;
      o0[0] = fma(p, v0, o0[0]*al); o0[1] = fma(p, v1, o0[1]*al);
      o0[2] = fma(p, v2, o0[2]*al); o0[3] = fma(p, v3, o0[3]*al);
      o0[4] = fma(p, v4, o0[4]*al); o0[5] = fma(p, v5, o0[5]*al);
      o0[6] = fma(p, v6, o0[6]*al); o0[7] = fma(p, v7, o0[7]*al);
    }
    if (has1) {
      float d = q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3 + q1[4]*k4 + q1[5]*k5 + q1[6]*k6 + q1[7]*k7;
      float sc = sub_group_reduce_add(d);
      float nm = fmax(*m1, sc);
      float al = exp2(*m1 - nm);
      float p = exp2(sc - nm);
      *l1 = (*l1) * al + p;
      *m1 = nm;
      o1[0] = fma(p, v0, o1[0]*al); o1[1] = fma(p, v1, o1[1]*al);
      o1[2] = fma(p, v2, o1[2]*al); o1[3] = fma(p, v3, o1[3]*al);
      o1[4] = fma(p, v4, o1[4]*al); o1[5] = fma(p, v5, o1[5]*al);
      o1[6] = fma(p, v6, o1[6]*al); o1[7] = fma(p, v7, o1[7]*al);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_wmma_attn_gate(
    __global const float* qkvg,
    __global const ushort* k_cache_single,
    __global const ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* row = qkvg + (size_t)m * (size_t)stride;
  __global const float* q_ptr = row + (size_t)q_base * 128u;
  __global const float* g_ptr = row + (size_t)qdim + (size_t)q_base * 128u;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  int t_end = pos + 1;
  int t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  __global const ushort* kc = slot_k_ptrs ? (__global const ushort*)slot_k_ptrs[m] : k_cache_single;
  __global const ushort* vc = slot_v_ptrs ? (__global const ushort*)slot_v_ptrs[m] : v_cache_single;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start; t < t_end; t += 4) {
    int cnt = min(4, t_end - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  if (has0) {
    float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh0 * 128u + (size_t)(lane * 8 + i);
      float v = (o0[i] * inv) * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
  if (has1) {
    float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh1 * 128u + (size_t)(lane * 8 + i);
      float v = (o1[i] * inv) * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_wmma_attn_gate_tq4(
    __global const float* qkvg,
    __global const uchar* k_cache_single,
    __global const uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* row = qkvg + (size_t)m * (size_t)stride;
  __global const float* q_ptr = row + (size_t)q_base * 128u;
  __global const float* g_ptr = row + (size_t)qdim + (size_t)q_base * 128u;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  int t_end = pos + 1;
  int t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  __global const uchar* kc = slot_k_ptrs ? (__global const uchar*)slot_k_ptrs[m] : k_cache_single;
  __global const uchar* vc = slot_v_ptrs ? (__global const uchar*)slot_v_ptrs[m] : v_cache_single;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start; t < t_end; t += 4) {
    int cnt = min(4, t_end - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  if (has0) {
    float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    for (int i = 0; i < 8; ++i) o0[i] *= inv;
    ze_tq4_inv_fwht128_sg16(o0, lane);
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh0 * 128u + (size_t)(lane * 8 + i);
      float v = o0[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
  if (has1) {
    float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (int i = 0; i < 8; ++i) o1[i] *= inv;
    ze_tq4_inv_fwht128_sg16(o1, lane);
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh1 * 128u + (size_t)(lane * 8 + i);
      float v = o1[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. FlashDecoding Split-K Phase 1 (FP16 & TQ4) + Phase 2 Reduce (Regular & Meta)
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split(
    __global const float* qkvg,
    __global const ushort* k_cache_single,
    __global const ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    __global float* o_part,
    __global float* m_part,
    __global float* l_part,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int n_splits) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int split_id = (int)get_group_id(2);
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int tid = (int)get_local_id(0);
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  int t_end = pos + 1;
  int t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  int seq_len = t_end - t_start;
  int chunk = (seq_len + n_splits - 1) / n_splits;
  int s_lo = split_id * chunk;
  int s_hi = min(seq_len, s_lo + chunk);
  if (s_hi <= s_lo) {
    if (tid < G) {
      size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + tid)) * (size_t)n_splits + (size_t)split_id;
      m_part[ml] = -1e30f;
      l_part[ml] = 0.0f;
    }
    return;
  }
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* q_ptr = qkvg + (size_t)m * (size_t)stride + (size_t)q_base * 128u;
  __global const ushort* kc = slot_k_ptrs ? (__global const ushort*)slot_k_ptrs[m] : k_cache_single;
  __global const ushort* vc = slot_v_ptrs ? (__global const ushort*)slot_v_ptrs[m] : v_cache_single;

  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 4) {
    int cnt = min(4, (t_start + s_hi) - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (has0) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh0)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o0[i];
    if (lane == 0) { m_part[ml] = m0; l_part[ml] = l0; }
  }
  if (has1) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh1)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o1[i];
    if (lane == 0) { m_part[ml] = m1; l_part[ml] = l1; }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split_tq4(
    __global const float* qkvg,
    __global const uchar* k_cache_single,
    __global const uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    __global float* o_part,
    __global float* m_part,
    __global float* l_part,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int n_splits) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int split_id = (int)get_group_id(2);
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int tid = (int)get_local_id(0);
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  int t_end = pos + 1;
  int t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  int seq_len = t_end - t_start;
  int chunk = (seq_len + n_splits - 1) / n_splits;
  int s_lo = split_id * chunk;
  int s_hi = min(seq_len, s_lo + chunk);
  if (s_hi <= s_lo) {
    if (tid < G) {
      size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + tid)) * (size_t)n_splits + (size_t)split_id;
      m_part[ml] = -1e30f;
      l_part[ml] = 0.0f;
    }
    return;
  }
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* q_ptr = qkvg + (size_t)m * (size_t)stride + (size_t)q_base * 128u;
  __global const uchar* kc = slot_k_ptrs ? (__global const uchar*)slot_k_ptrs[m] : k_cache_single;
  __global const uchar* vc = slot_v_ptrs ? (__global const uchar*)slot_v_ptrs[m] : v_cache_single;

  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 4) {
    int cnt = min(4, (t_start + s_hi) - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (has0) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh0)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o0[i];
    if (lane == 0) { m_part[ml] = m0; l_part[ml] = l0; }
  }
  if (has1) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh1)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o1[i];
    if (lane == 0) { m_part[ml] = m1; l_part[ml] = l1; }
  }
}

inline void ze_flash_reduce_gate_impl(
    __global const float* qkvg,
    __global const float* o_part,
    __global const float* m_part,
    __global const float* l_part,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __local float* s_m,
    __local float* s_l,
    __local float* s_w,
    __local float* s_o,
    __local float* s_inv_l,
    int M, int n_heads, int n_kv, int head_dim,
    int n_splits_eff, int n_splits_stride, int is_tq4) {
  int qh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int d = (int)get_local_id(0);
  if (qh >= n_heads || m >= M || d >= head_dim) return;

  size_t ml_base = ((size_t)m * (size_t)n_heads + (size_t)qh) * (size_t)n_splits_stride;
  if (d < n_splits_eff) {
    s_m[d] = m_part[ml_base + (size_t)d];
    s_l[d] = l_part[ml_base + (size_t)d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d == 0) {
    float m_tot = -1e30f;
    for (int s = 0; s < n_splits_eff; ++s) {
      if (s_l[s] > 0.0f) m_tot = fmax(m_tot, s_m[s]);
    }
    float l_tot = 0.0f;
    for (int s = 0; s < n_splits_eff; ++s) {
      if (s_l[s] > 0.0f) {
        float w = exp2(s_m[s] - m_tot);
        s_w[s] = w;
        l_tot = fma(w, s_l[s], l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l[0] = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float o_acc = 0.0f;
  size_t o_base = ml_base * (size_t)head_dim + (size_t)d;
  for (int s = 0; s < n_splits_eff; ++s) {
    float w = s_w[s];
    if (w > 0.0f) o_acc = fma(w, o_part[o_base + (size_t)s * (size_t)head_dim], o_acc);
  }
  float o_val = o_acc * s_inv_l[0];
  if (is_tq4 != 0 && head_dim == 128) {
    s_o[d] = o_val;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 16) {
      float v[8];
      int c0 = d << 3;
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = s_o[c0 + i];
      ze_tq4_inv_fwht128_sg16(v, d);
      #pragma unroll
      for (int i = 0; i < 8; ++i) s_o[c0 + i] = v[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    o_val = s_o[d];
  }
  int qdim = n_heads * head_dim;
  int kvdim = n_kv * head_dim;
  int stride = 2 * qdim + 2 * kvdim;
  float g = qkvg[(size_t)m * (size_t)stride + (size_t)qdim + (size_t)qh * (size_t)head_dim + (size_t)d];
  float v = o_val * ze_sigmoid(g);
  size_t out_idx = (size_t)m * (size_t)qdim + (size_t)qh * (size_t)head_dim + (size_t)d;
  out_f32[out_idx] = v;
  if (out_f16) out_f16[out_idx] = ze_f32_to_f16(v);
  if (out_bf16) out_bf16[out_idx] = ze_f32_to_bf16_rn(v);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_reduce_gate(
    __global const float* qkvg,
    __global const float* o_part,
    __global const float* m_part,
    __global const float* l_part,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M, int n_heads, int n_kv, int head_dim, int n_splits, int is_tq4) {
  __local float s_m[64], s_l[64], s_w[64], s_o[128], s_inv_l[1];
  ze_flash_reduce_gate_impl(
      qkvg, o_part, m_part, l_part, out_f32, out_f16, out_bf16,
      s_m, s_l, s_w, s_o, s_inv_l,
      M, n_heads, n_kv, head_dim, n_splits, n_splits, is_tq4);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_reduce_gate_meta(
    __global const float* qkvg,
    __global const float* o_part,
    __global const float* m_part,
    __global const float* l_part,
    __global const int* dev_n_splits_ptr,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M, int n_heads, int n_kv, int head_dim, int n_splits_stride, int is_tq4) {
  int ns = dev_n_splits_ptr ? min(n_splits_stride, max(1, *dev_n_splits_ptr)) : n_splits_stride;
  __local float s_m[64], s_l[64], s_w[64], s_o[128], s_inv_l[1];
  ze_flash_reduce_gate_impl(
      qkvg, o_part, m_part, l_part, out_f32, out_f16, out_bf16,
      s_m, s_l, s_w, s_o, s_inv_l,
      M, n_heads, n_kv, head_dim, ns, n_splits_stride, is_tq4);
}

// ---------------------------------------------------------------------------
// 4. Prefill FA2 (FP16 & TQ4): Grid (n_kv * ((G+3)/4), (M+15)/16, 1), Local 128
//    Each WG handles 4 Q-heads x 16 tokens; loads each KV token ONCE into SLM
//    and shares it across all 4 Q-heads x 16 tokens (64x KV reuse!).
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_prefill_fa2(
    __global const float* qkvg,
    __global const ushort* k_cache,
    __global const ushort* v_cache,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap) {
  if (head_dim != 128 || M <= 0) return;
  int G = n_heads / n_kv;
  int g_grp_cnt = (G + 3) / 4;
  int bx = (int)get_group_id(0);
  int kvh = bx / g_grp_cnt;
  int g_grp = bx - kvh * g_grp_cnt;
  int q_base_m = (int)get_group_id(1) * 16;
  int q_cnt = min(16, M - q_base_m);
  if (kvh >= n_kv || q_cnt <= 0) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;   // 0..7
  int lane = tid & 15; // 0..15 (8 dims/lane)
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  float scale = rsqrt(128.0f) * ZE_LOG2E;

  int t_end_max = pos0 + q_base_m + q_cnt;
  int t_start_min = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window)
                        ? (pos0 + q_base_m + 1 - swa_window)
                        : 0;

  __local float sK[4][128], sV[4][128];
  // 8 subgroups handle 4 Q-heads x 2 token-halves (each sg processes 8 tokens of 1 Q-head?
  // Even simpler & zero spills: loop over the 4 Q-heads (2 passes of 2 Q-heads? No, 8 sg ->
  // assign 1 subgroup = (h_local in 0..3, m_half in 0..1), loop 8 tokens per m_half!)
  int h_loc = sg >> 1;      // 0..3
  int m_half = sg & 1;      // 0..1 (tokens 0..7 or 8..15)
  int gh = g_grp * 4 + h_loc;
  int qh = kvh * G + gh;
  int active_h = (gh < G);

  // Process 8 tokens per subgroup in 4 passes of 2 tokens (0 spills, identical to wmma_attn_gate!)
  for (int m_sub = 0; m_sub < 8; m_sub += 2) {
    int m_off = m_half * 8 + m_sub;
    float q0[8], q1[8], o0[8], o1[8];
    int p0 = pos0 + q_base_m + m_off + 0;
    int p1 = pos0 + q_base_m + m_off + 1;
    int v0 = active_h && (m_off + 0 < q_cnt);
    int v1 = active_h && (m_off + 1 < q_cnt);
    for (int i = 0; i < 8; ++i) {
      int d = lane * 8 + i;
      q0[i] = v0 ? (qkvg[(size_t)(q_base_m + m_off + 0) * (size_t)stride + (size_t)qh * 128u + d] * scale) : 0.0f;
      q1[i] = v1 ? (qkvg[(size_t)(q_base_m + m_off + 1) * (size_t)stride + (size_t)qh * 128u + d] * scale) : 0.0f;
      o0[i] = 0.0f; o1[i] = 0.0f;
    }
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;
    for (int t = t_start_min; t < t_end_max; t += 4) {
      int cnt = min(4, t_end_max - t);
      for (int j = 0; j < cnt; ++j) {
        int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
        ze_load_kv_fp16_slm(k_cache, v_cache, st, kvdim, kvh, tid, sK[j], sV[j]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int j = 0; j < cnt; ++j) {
        int tj = t + j;
        int ok0 = v0 && (tj <= p0) && (swa_window <= 0 || tj > p0 - swa_window);
        int ok1 = v1 && (tj <= p1) && (swa_window <= 0 || tj > p1 - swa_window);
        ze_gqa16_step_accum(sK[j], sV[j], lane, ok0, ok1, q0, q1, &rm0, &rl0, o0, &rm1, &rl1, o1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (v0) {
      float inv0 = (rl0 > 0.0f) ? (1.0f / rl0) : 0.0f;
      int m_idx = q_base_m + m_off;
      __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u;
      size_t out_base = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u;
      for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float val = (o0[i] * inv0) * ze_sigmoid(gp[d]);
        out_f32[out_base + d] = val;
        if (out_f16) out_f16[out_base + d] = ze_f32_to_f16(val);
        if (out_bf16) out_bf16[out_base + d] = ze_f32_to_bf16_rn(val);
      }
    }
    if (v1) {
      float inv1 = (rl1 > 0.0f) ? (1.0f / rl1) : 0.0f;
      int m_idx = q_base_m + m_off + 1;
      __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u;
      size_t out_base = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u;
      for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float val = (o1[i] * inv1) * ze_sigmoid(gp[d]);
        out_f32[out_base + d] = val;
        if (out_f16) out_f16[out_base + d] = ze_f32_to_f16(val);
        if (out_bf16) out_bf16[out_base + d] = ze_f32_to_bf16_rn(val);
      }
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_prefill_fa2_tq4(
    __global const float* qkvg,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes) {
  if (head_dim != 128 || M <= 0) return;
  int G = n_heads / n_kv;
  int g_grp_cnt = (G + 3) / 4;
  int bx = (int)get_group_id(0);
  int kvh = bx / g_grp_cnt;
  int g_grp = bx - kvh * g_grp_cnt;
  int q_base_m = (int)get_group_id(1) * 16;
  int q_cnt = min(16, M - q_base_m);
  if (kvh >= n_kv || q_cnt <= 0) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  float scale = rsqrt(128.0f) * ZE_LOG2E;

  int t_end_max = pos0 + q_base_m + q_cnt;
  int t_start_min = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window)
                        ? (pos0 + q_base_m + 1 - swa_window)
                        : 0;

  __local float sK[4][128], sV[4][128];
  int h_loc = sg >> 1;
  int m_half = sg & 1;
  int gh = g_grp * 4 + h_loc;
  int qh = kvh * G + gh;
  int active_h = (gh < G);

  for (int m_sub = 0; m_sub < 8; m_sub += 2) {
    int m_off = m_half * 8 + m_sub;
    float q0[8], q1[8], o0[8], o1[8];
    int p0 = pos0 + q_base_m + m_off + 0;
    int p1 = pos0 + q_base_m + m_off + 1;
    int v0 = active_h && (m_off + 0 < q_cnt);
    int v1 = active_h && (m_off + 1 < q_cnt);
    for (int i = 0; i < 8; ++i) {
      int d = lane * 8 + i;
      q0[i] = v0 ? (qkvg[(size_t)(q_base_m + m_off + 0) * (size_t)stride + (size_t)qh * 128u + d] * scale) : 0.0f;
      q1[i] = v1 ? (qkvg[(size_t)(q_base_m + m_off + 1) * (size_t)stride + (size_t)qh * 128u + d] * scale) : 0.0f;
      o0[i] = 0.0f; o1[i] = 0.0f;
    }
    float rm0 = -1e30f, rl0 = 0.0f, rm1 = -1e30f, rl1 = 0.0f;
    for (int t = t_start_min; t < t_end_max; t += 4) {
      int cnt = min(4, t_end_max - t);
      for (int j = 0; j < cnt; ++j) {
        int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
        ze_load_kv_tq4_slm(k_cache, v_cache, st, tq4_row_bytes, n_kv, kvh, tid, sK[j], sV[j]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int j = 0; j < cnt; ++j) {
        int tj = t + j;
        int ok0 = v0 && (tj <= p0) && (swa_window <= 0 || tj > p0 - swa_window);
        int ok1 = v1 && (tj <= p1) && (swa_window <= 0 || tj > p1 - swa_window);
        ze_gqa16_step_accum(sK[j], sV[j], lane, ok0, ok1, q0, q1, &rm0, &rl0, o0, &rm1, &rl1, o1);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (v0) {
      float inv0 = (rl0 > 0.0f) ? (1.0f / rl0) : 0.0f;
      for (int i = 0; i < 8; ++i) o0[i] *= inv0;
      ze_tq4_inv_fwht128_sg16(o0, lane);
      int m_idx = q_base_m + m_off;
      __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u;
      size_t out_base = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u;
      for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float val = o0[i] * ze_sigmoid(gp[d]);
        out_f32[out_base + d] = val;
        if (out_f16) out_f16[out_base + d] = ze_f32_to_f16(val);
        if (out_bf16) out_bf16[out_base + d] = ze_f32_to_bf16_rn(val);
      }
    }
    if (v1) {
      float inv1 = (rl1 > 0.0f) ? (1.0f / rl1) : 0.0f;
      for (int i = 0; i < 8; ++i) o1[i] *= inv1;
      ze_tq4_inv_fwht128_sg16(o1, lane);
      int m_idx = q_base_m + m_off + 1;
      __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u;
      size_t out_base = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u;
      for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float val = o1[i] * ze_sigmoid(gp[d]);
        out_f32[out_base + d] = val;
        if (out_f16) out_f16[out_base + d] = ze_f32_to_f16(val);
        if (out_bf16) out_bf16[out_base + d] = ze_f32_to_bf16_rn(val);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Tree / Bidir-Draft / Graph-Meta GQA-16 Attention (FP16 & TQ4, Single & Split-K)
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_tree_attn_gate(
    __global const float* qkvg,
    __global const ushort* k_cache_single,
    __global const ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_base_pos,
    __global const uint* dev_ancestry_mask,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int is_bidir) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* row = qkvg + (size_t)m * (size_t)stride;
  __global const float* q_ptr = row + (size_t)q_base * 128u;
  __global const float* g_ptr = row + (size_t)qdim + (size_t)q_base * 128u;

  int is_batched = (slot_k_ptrs != 0);
  int batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != 0);
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int tree_or_bidir = (!is_batched && (dev_ancestry_mask != 0 || is_bidir != 0));
  int prefix_end = batched_bidir ? (int)dev_ancestry_mask[m] : (tree_or_bidir ? base_p : (q_pos + 1));
  int t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
                    ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  uint mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;
  __global const ushort* kc = slot_k_ptrs ? (__global const ushort*)slot_k_ptrs[m] : k_cache_single;
  __global const ushort* vc = slot_v_ptrs ? (__global const ushort*)slot_v_ptrs[m] : v_cache_single;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start; t < prefix_end; t += 4) {
    int cnt = min(4, prefix_end - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tree_or_bidir) {
    for (int j = 0; j < M; ++j) {
      int k_pos = dev_rope_pos ? dev_rope_pos[j] : (base_p + j);
      int ok = ((is_bidir != 0) || (((mask_m >> (uint)j) & 1u) != 0u)) &&
               (swa_window <= 0 || k_pos > q_pos - swa_window);
      if (!ok) continue;
      int t = base_p + j;
      int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[0], sV[0]);
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_gqa16_step_accum(sK[0], sV[0], lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  if (has0) {
    float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh0 * 128u + (size_t)(lane * 8 + i);
      float v = (o0[i] * inv) * ze_sigmoid(g_ptr[idx]);
      om[idx] = v; if (of) of[idx] = ze_f32_to_f16(v); if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
  if (has1) {
    float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh1 * 128u + (size_t)(lane * 8 + i);
      float v = (o1[i] * inv) * ze_sigmoid(g_ptr[idx]);
      om[idx] = v; if (of) of[idx] = ze_f32_to_f16(v); if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_tree_attn_gate_tq4(
    __global const float* qkvg,
    __global const uchar* k_cache_single,
    __global const uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_base_pos,
    __global const uint* dev_ancestry_mask,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int is_bidir) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* row = qkvg + (size_t)m * (size_t)stride;
  __global const float* q_ptr = row + (size_t)q_base * 128u;
  __global const float* g_ptr = row + (size_t)qdim + (size_t)q_base * 128u;

  int is_batched = (slot_k_ptrs != 0);
  int batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != 0);
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int tree_or_bidir = (!is_batched && (dev_ancestry_mask != 0 || is_bidir != 0));
  int prefix_end = batched_bidir ? (int)dev_ancestry_mask[m] : (tree_or_bidir ? base_p : (q_pos + 1));
  int t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
                    ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  uint mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;
  __global const uchar* kc = slot_k_ptrs ? (__global const uchar*)slot_k_ptrs[m] : k_cache_single;
  __global const uchar* vc = slot_v_ptrs ? (__global const uchar*)slot_v_ptrs[m] : v_cache_single;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start; t < prefix_end; t += 4) {
    int cnt = min(4, prefix_end - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tree_or_bidir) {
    for (int j = 0; j < M; ++j) {
      int k_pos = dev_rope_pos ? dev_rope_pos[j] : (base_p + j);
      int ok = ((is_bidir != 0) || (((mask_m >> (uint)j) & 1u) != 0u)) &&
               (swa_window <= 0 || k_pos > q_pos - swa_window);
      if (!ok) continue;
      int t = base_p + j;
      int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[0], sV[0]);
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_gqa16_step_accum(sK[0], sV[0], lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  if (has0) {
    float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    for (int i = 0; i < 8; ++i) o0[i] *= inv;
    ze_tq4_inv_fwht128_sg16(o0, lane);
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh0 * 128u + (size_t)(lane * 8 + i);
      float v = o0[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v; if (of) of[idx] = ze_f32_to_f16(v); if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
  if (has1) {
    float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (int i = 0; i < 8; ++i) o1[i] *= inv;
    ze_tq4_inv_fwht128_sg16(o1, lane);
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh1 * 128u + (size_t)(lane * 8 + i);
      float v = o1[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v; if (of) of[idx] = ze_f32_to_f16(v); if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split_tree(
    __global const float* qkvg,
    __global const ushort* k_cache_single,
    __global const ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_base_pos,
    __global const uint* dev_ancestry_mask,
    __global const int* dev_n_splits_ptr,
    __global float* o_part,
    __global float* m_part,
    __global float* l_part,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int n_splits, int is_bidir) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int split_id = (int)get_group_id(2);
  int ns_eff = dev_n_splits_ptr ? min(n_splits, max(1, *dev_n_splits_ptr)) : n_splits;
  if (kvh >= n_kv || m >= M || split_id >= ns_eff || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int tid = (int)get_local_id(0);

  int is_batched = (slot_k_ptrs != 0);
  int batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != 0);
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int tree_or_bidir = (!is_batched && (dev_ancestry_mask != 0 || is_bidir != 0));
  int prefix_end = batched_bidir ? (int)dev_ancestry_mask[m] : (tree_or_bidir ? base_p : (q_pos + 1));
  int t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
                    ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  int prefix_len = max(0, prefix_end - t_start);
  int chunk = (prefix_len + ns_eff - 1) / ns_eff;
  int s_lo = split_id * chunk;
  int s_hi = min(prefix_len, s_lo + chunk);
  int do_tree = (tree_or_bidir && split_id == ns_eff - 1);
  if (s_hi <= s_lo && !do_tree) {
    if (tid < G) {
      size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + tid)) * (size_t)n_splits + (size_t)split_id;
      m_part[ml] = -1e30f;
      l_part[ml] = 0.0f;
    }
    return;
  }
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* q_ptr = qkvg + (size_t)m * (size_t)stride + (size_t)q_base * 128u;
  __global const ushort* kc = slot_k_ptrs ? (__global const ushort*)slot_k_ptrs[m] : k_cache_single;
  __global const ushort* vc = slot_v_ptrs ? (__global const ushort*)slot_v_ptrs[m] : v_cache_single;
  uint mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;

  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 4) {
    int cnt = min(4, (t_start + s_hi) - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (do_tree) {
    for (int j = 0; j < M; ++j) {
      int k_pos = dev_rope_pos ? dev_rope_pos[j] : (base_p + j);
      int ok = ((is_bidir != 0) || (((mask_m >> (uint)j) & 1u) != 0u)) &&
               (swa_window <= 0 || k_pos > q_pos - swa_window);
      if (!ok) continue;
      int t = base_p + j;
      int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      ze_load_kv_fp16_slm(kc, vc, st, kvdim, kvh, tid, sK[0], sV[0]);
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_gqa16_step_accum(sK[0], sV[0], lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  if (has0) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh0)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o0[i];
    if (lane == 0) { m_part[ml] = m0; l_part[ml] = l0; }
  }
  if (has1) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh1)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o1[i];
    if (lane == 0) { m_part[ml] = m1; l_part[ml] = l1; }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split_tree_tq4(
    __global const float* qkvg,
    __global const uchar* k_cache_single,
    __global const uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_base_pos,
    __global const uint* dev_ancestry_mask,
    __global const int* dev_n_splits_ptr,
    __global float* o_part,
    __global float* m_part,
    __global float* l_part,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int n_splits, int is_bidir) {
  int kvh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int split_id = (int)get_group_id(2);
  int ns_eff = dev_n_splits_ptr ? min(n_splits, max(1, *dev_n_splits_ptr)) : n_splits;
  if (kvh >= n_kv || m >= M || split_id >= ns_eff || head_dim != 128) return;
  int G = n_heads / n_kv;
  int q_base = kvh * G;
  int tid = (int)get_local_id(0);

  int is_batched = (slot_k_ptrs != 0);
  int batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != 0);
  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  int tree_or_bidir = (!is_batched && (dev_ancestry_mask != 0 || is_bidir != 0));
  int prefix_end = batched_bidir ? (int)dev_ancestry_mask[m] : (tree_or_bidir ? base_p : (q_pos + 1));
  int t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
                    ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  int prefix_len = max(0, prefix_end - t_start);
  int chunk = (prefix_len + ns_eff - 1) / ns_eff;
  int s_lo = split_id * chunk;
  int s_hi = min(prefix_len, s_lo + chunk);
  int do_tree = (tree_or_bidir && split_id == ns_eff - 1);
  if (s_hi <= s_lo && !do_tree) {
    if (tid < G) {
      size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + tid)) * (size_t)n_splits + (size_t)split_id;
      m_part[ml] = -1e30f;
      l_part[ml] = 0.0f;
    }
    return;
  }
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* q_ptr = qkvg + (size_t)m * (size_t)stride + (size_t)q_base * 128u;
  __global const uchar* kc = slot_k_ptrs ? (__global const uchar*)slot_k_ptrs[m] : k_cache_single;
  __global const uchar* vc = slot_v_ptrs ? (__global const uchar*)slot_v_ptrs[m] : v_cache_single;
  uint mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;

  int sg = tid >> 4;
  int lane = tid & 15;
  int gh0 = sg * 2, gh1 = sg * 2 + 1;
  int has0 = (gh0 < G), has1 = (gh1 < G);
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  float q0[8], q1[8], o0[8], o1[8];
  for (int i = 0; i < 8; ++i) {
    q0[i] = has0 ? (q_ptr[(size_t)gh0 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    q1[i] = has1 ? (q_ptr[(size_t)gh1 * 128u + (size_t)(lane * 8 + i)] * scale) : 0.0f;
    o0[i] = 0.0f; o1[i] = 0.0f;
  }
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  __local float sK[4][128], sV[4][128];
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 4) {
    int cnt = min(4, (t_start + s_hi) - t);
    for (int j = 0; j < cnt; ++j) {
      int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[j], sV[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_tile4_accum(sK, sV, cnt, lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (do_tree) {
    for (int j = 0; j < M; ++j) {
      int k_pos = dev_rope_pos ? dev_rope_pos[j] : (base_p + j);
      int ok = ((is_bidir != 0) || (((mask_m >> (uint)j) & 1u) != 0u)) &&
               (swa_window <= 0 || k_pos > q_pos - swa_window);
      if (!ok) continue;
      int t = base_p + j;
      int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      ze_load_kv_tq4_slm(kc, vc, st, tq4_row_bytes, n_kv, kvh, tid, sK[0], sV[0]);
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_gqa16_step_accum(sK[0], sV[0], lane, has0, has1, q0, q1, &m0, &l0, o0, &m1, &l1, o1);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  if (has0) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh0)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o0[i];
    if (lane == 0) { m_part[ml] = m0; l_part[ml] = l0; }
  }
  if (has1) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh1)) * (size_t)n_splits + (size_t)split_id;
    for (int i = 0; i < 8; ++i) o_part[ml * 128u + (size_t)(lane * 8 + i)] = o1[i];
    if (lane == 0) { m_part[ml] = m1; l_part[ml] = l1; }
  }
}

// ---------------------------------------------------------------------------
// 6. Generic Fallback GQA + KV Tree Compaction (FP16 & TQ4)
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa_generic_attn_gate(
    __global const float* qkvg,
    __global const ushort* k_cache_single,
    __global const ushort* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* slot_pos,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap) {
  int qh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (qh >= n_heads || m >= M) return;
  int kvh = qh / (n_heads / n_kv);
  int qdim = n_heads * head_dim;
  int kvdim = n_kv * head_dim;
  int stride = 2 * qdim + 2 * kvdim;
  __global const float* row = qkvg + (size_t)m * (size_t)stride;
  __global const float* q_ptr = row + (size_t)qh * (size_t)head_dim;
  __global const float* g_ptr = row + (size_t)qdim + (size_t)qh * (size_t)head_dim;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  int t_end = pos + 1;
  int t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  __global const ushort* kc = slot_k_ptrs ? (__global const ushort*)slot_k_ptrs[m] : k_cache_single;
  __global const ushort* vc = slot_v_ptrs ? (__global const ushort*)slot_v_ptrs[m] : v_cache_single;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  __local float s_w[8];
  float scale = rsqrt((float)head_dim);
  float qv = (tid < head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f, run_sum = 0.0f, acc = 0.0f;
  for (int t = t_start; t < t_end; ++t) {
    int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    size_t koff = (size_t)st * (size_t)kvdim + (size_t)kvh * (size_t)head_dim;
    float dot = (tid < head_dim) ? (qv * ze_f16_to_f32(kc[koff + tid])) : 0.0f;
    float s16 = sub_group_reduce_add(dot);
    if (lane == 0) s_w[sg] = s16;
    barrier(CLK_LOCAL_MEM_FENCE);
    float score = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    float nm = fmax(run_max, score);
    float al = exp(run_max - nm);
    float p = exp(score - nm);
    run_sum = run_sum * al + p;
    run_max = nm;
    float vv = (tid < head_dim) ? ze_f16_to_f32(vc[koff + tid]) : 0.0f;
    acc = fma(p, vv, acc * al);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tid < head_dim) {
    float v = (acc / run_sum) * ze_sigmoid(g_ptr[tid]);
    size_t idx = (size_t)m * (size_t)qdim + (size_t)qh * (size_t)head_dim + (size_t)tid;
    out_f32[idx] = v;
    if (out_f16) out_f16[idx] = ze_f32_to_f16(v);
    if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(v);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact(
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap) {
  int kvh = (int)get_group_id(0);
  int lyr = (int)get_group_id(1);
  int d = (int)get_local_id(0);
  if (kvh >= n_kv || lyr >= n_layers || d >= head_dim || head_dim > 128) return;
  int bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  int kp = min(32, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  int rc = layer_ring_caps ? layer_ring_caps[lyr] : swa_ring_cap;
  __global ushort* kc = layer_k_ptrs ? (__global ushort*)layer_k_ptrs[lyr] : k_cache_single;
  __global ushort* vc = layer_v_ptrs ? (__global ushort*)layer_v_ptrs[lyr] : v_cache_single;
  int kvdim = n_kv * head_dim;
  size_t kh_off = (size_t)kvh * (size_t)head_dim + (size_t)d;
  __local ushort sK[32][128];
  __local ushort sV[32][128];
  for (int i = 0; i < kp; ++i) {
    int src_pos = bp + accepted_path[i];
    int src_slot = (rc > 0) ? (src_pos % rc) : src_pos;
    sK[i][d] = kc[(size_t)src_slot * (size_t)kvdim + kh_off];
    sV[i][d] = vc[(size_t)src_slot * (size_t)kvdim + kh_off];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = 0; i < kp; ++i) {
    int dst_pos = bp + i;
    int dst_slot = (rc > 0) ? (dst_pos % rc) : dst_pos;
    kc[(size_t)dst_slot * (size_t)kvdim + kh_off] = sK[i][d];
    vc[(size_t)dst_slot * (size_t)kvdim + kh_off] = sV[i][d];
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact_tq4(
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap,
    int tq4_row_bytes) {
  int kvh = (int)get_group_id(0);
  int lyr = (int)get_group_id(1);
  int tid = (int)get_local_id(0);
  if (kvh >= n_kv || lyr >= n_layers || head_dim != 128) return;
  int bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  int kp = min(32, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  int rc = layer_ring_caps ? layer_ring_caps[lyr] : swa_ring_cap;
  __global uchar* kc = layer_k_ptrs ? (__global uchar*)layer_k_ptrs[lyr] : k_cache_single;
  __global uchar* vc = layer_v_ptrs ? (__global uchar*)layer_v_ptrs[lyr] : v_cache_single;
  size_t pay_off = (size_t)kvh * 64u;
  size_t sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  __local ushort sK_pay[32][32];
  __local ushort sV_pay[32][32];
  __local ushort sK_sc[32];
  __local ushort sV_sc[32];
  for (int i = 0; i < kp; ++i) {
    int src_pos = bp + accepted_path[i];
    int src_slot = (rc > 0) ? (src_pos % rc) : src_pos;
    size_t row_off = (size_t)src_slot * (size_t)tq4_row_bytes;
    if (tid < 32) {
      sK_pay[i][tid] = ((__global const ushort*)(kc + row_off + pay_off))[tid];
      sV_pay[i][tid] = ((__global const ushort*)(vc + row_off + pay_off))[tid];
    } else if (tid == 32) {
      sK_sc[i] = *((__global const ushort*)(kc + row_off + sc_off));
      sV_sc[i] = *((__global const ushort*)(vc + row_off + sc_off));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = 0; i < kp; ++i) {
    int dst_pos = bp + i;
    int dst_slot = (rc > 0) ? (dst_pos % rc) : dst_pos;
    size_t row_off = (size_t)dst_slot * (size_t)tq4_row_bytes;
    if (tid < 32) {
      ((__global ushort*)(kc + row_off + pay_off))[tid] = sK_pay[i][tid];
      ((__global ushort*)(vc + row_off + pay_off))[tid] = sV_pay[i][tid];
    } else if (tid == 32) {
      *((__global ushort*)(kc + row_off + sc_off)) = sK_sc[i];
      *((__global ushort*)(vc + row_off + sc_off)) = sV_sc[i];
    }
  }
}

#endif  // ANNUL_MUSE_ATTN_ZE_CL
