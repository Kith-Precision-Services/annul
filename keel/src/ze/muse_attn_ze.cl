// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) KV Write, GQA-16 Attention,
// FlashDecoding Split-K, Prefill FA2, Tree Verify, and KV Compaction (FP16 & TQ4).

#ifndef ANNUL_MUSE_ATTN_ZE_CL
#define ANNUL_MUSE_ATTN_ZE_CL

#include "muse_core_ze.cl"
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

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

inline int ze_tq8_row_bytes(int n_kv) {
  return (n_kv * 130 + 15) & ~15;
}

// TQ4 / TQ8K KV Write (Local: 32 = 2 simd16 subgroups, head_dim == 128)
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
    float qk_scale_factor,
    int is_k_tq8,
    int salt_layer) {
  int tid = (int)get_local_id(0);  // 0..31
  int sg = tid >> 4;
  int lane = tid & 15;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  int G = n_heads / n_kv;
  __global float* row = qkvg + (size_t)m * (size_t)stride;

  int is_q = (h_idx < n_heads);
  int kh = is_q ? h_idx : (h_idx - n_heads);
  int kvh = is_q ? (kh / G) : kh;
  uint salt = ze_fwht_kv_salt(salt_layer, kvh);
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

  // Forward FWHT-128 (salted per layer/kv_head)
  ze_tq4_fwht128_slm_salted(s_vec, tid, 32, 0, salt);
  if (is_q) {
    for (int i = 0; i < 4; ++i) vec[tid * 4 + i] = s_vec[tid * 4 + i];
    return;
  }

  // Quantize K (TQ8 if is_k_tq8 else unbiased TQ4) and V (MSE TQ4)
  int wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
  int k_row_bytes = is_k_tq8 ? ze_tq8_row_bytes(n_kv) : tq4_row_bytes;
  __global uchar* kc = slot_k_ptrs ? (__global uchar*)slot_k_ptrs[m] : k_cache_single;
  __global uchar* vc = slot_v_ptrs ? (__global uchar*)slot_v_ptrs[m] : v_cache_single;
  __global uchar* krow = kc + (size_t)wpos * (size_t)k_row_bytes;
  __global uchar* vrow = vc + (size_t)wpos * (size_t)tq4_row_bytes;

  // Pass 0 = K (already in s_vec), Pass 1 = V (load + FWHT-128)
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      __global const float* vsrc = row + (size_t)(2 * qdim + kvdim) + (size_t)kh * 128u;
      for (int i = 0; i < 4; ++i) s_vec[tid * 4 + i] = vsrc[tid * 4 + i];
      barrier(CLK_LOCAL_MEM_FENCE);
      ze_tq4_fwht128_slm_salted(s_vec, tid, 32, 0, salt);
    }
    float u0 = s_vec[tid * 4 + 0], u1 = s_vec[tid * 4 + 1],
          u2 = s_vec[tid * 4 + 2], u3 = s_vec[tid * 4 + 3];
    if (pass == 0 && is_k_tq8) {
      float lm = fmax(fmax(fabs(u0), fabs(u1)), fmax(fabs(u2), fabs(u3)));
      float lm16 = sub_group_reduce_max(lm);
      if (lane == 0) s_red[sg] = lm16;
      barrier(CLK_LOCAL_MEM_FENCE);
      float mx = fmax(s_red[0], s_red[1]);
      barrier(CLK_LOCAL_MEM_FENCE);
      ushort sc = ze_f32_to_f16((mx > 1e-12f) ? (mx * (1.0f / 127.0f)) : 0.0f);
      float eff_sc = ze_f16_to_f32(sc);
      uint pk = 0u;
      if (eff_sc > 0.0f) {
        float inv_sc = 1.0f / eff_sc;
        int q0 = clamp((int)rint(u0 * inv_sc), -127, 127);
        int q1 = clamp((int)rint(u1 * inv_sc), -127, 127);
        int q2 = clamp((int)rint(u2 * inv_sc), -127, 127);
        int q3 = clamp((int)rint(u3 * inv_sc), -127, 127);
        pk = (uint)((uchar)((char)q0)) |
             ((uint)((uchar)((char)q1)) << 8u) |
             ((uint)((uchar)((char)q2)) << 16u) |
             ((uint)((uchar)((char)q3)) << 24u);
      }
      ((__global uint*)(krow + (size_t)kh * 128u))[tid] = pk;
      if (tid == 0) {
        size_t sc_off = (size_t)n_kv * 128u + (size_t)kh * 2u;
        *((__global ushort*)(krow + sc_off)) = sc;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      continue;
    }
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
    float qk_scale_factor,
    int salt_layer) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  __local float s_vec[128];
  __local float s_red[2];
  ze_qk_norm_rope_kv_tq4_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_vec, s_red,
      pos, pos, h_idx, m, n_heads, n_kv, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor, 0, salt_layer);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write_tq8k(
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
    float qk_scale_factor,
    int salt_layer) {
  int h_idx = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;
  int pos = slot_pos ? slot_pos[m] : (pos0 + m);
  __local float s_vec[128];
  __local float s_red[2];
  ze_qk_norm_rope_kv_tq4_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, s_vec, s_red,
      pos, pos, h_idx, m, n_heads, n_kv, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor, 1, salt_layer);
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
    float qk_scale_factor,
    int salt_layer) {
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
      rope_theta, qk_eps, qk_scale_factor, 0, salt_layer);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_qk_norm_rope_kv_write_tree_tq8k(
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
    float qk_scale_factor,
    int salt_layer) {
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
      rope_theta, qk_eps, qk_scale_factor, 1, salt_layer);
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

inline void ze_load_kv_tq_slm(
    __global const uchar* kc,
    __global const uchar* vc,
    int slot_t, int tq4_row_bytes, int n_kv, int kvh, int tid,
    int is_k_tq8,
    __local float* sK, __local float* sV) {
  __global const uchar* vrow = vc + (size_t)slot_t * (size_t)tq4_row_bytes;
  size_t v_sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  float vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + v_sc_off)));
  uchar vb = vrow[(size_t)kvh * 64u + (size_t)(tid >> 1)];
  uint vq = (tid & 1) ? ((uint)(vb >> 4) & 15u) : ((uint)vb & 15u);
  sV[tid] = ze_tq4_centroid(vq) * vsc;
  if (is_k_tq8) {
    int k_row_bytes = ze_tq8_row_bytes(n_kv);
    __global const uchar* krow = kc + (size_t)slot_t * (size_t)k_row_bytes;
    size_t k_sc_off = (size_t)n_kv * 128u + (size_t)kvh * 2u;
    float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + k_sc_off)));
    char kb = (char)krow[(size_t)kvh * 128u + (size_t)tid];
    sK[tid] = (float)kb * ksc;
  } else {
    __global const uchar* krow = kc + (size_t)slot_t * (size_t)tq4_row_bytes;
    float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + v_sc_off)));
    uchar kb = krow[(size_t)kvh * 64u + (size_t)(tid >> 1)];
    uint kq = (tid & 1) ? ((uint)(kb >> 4) & 15u) : ((uint)kb & 15u);
    sK[tid] = ze_tq4_centroid(kq) * ksc;
  }
}

inline void ze_load_kv_tq4_slm(
    __global const uchar* kc,
    __global const uchar* vc,
    int slot_t, int tq4_row_bytes, int n_kv, int kvh, int tid,
    __local float* sK, __local float* sV) {
  ze_load_kv_tq_slm(kc, vc, slot_t, tq4_row_bytes, n_kv, kvh, tid, 0, sK, sV);
}

// Register-only 128-element TurboQuant FWHT across 16 lanes x 8 floats/lane (ZERO SLM/barriers!).
inline void ze_tq4_fwht128_sg16_salted(float v[8], int lane, int inverse, uint salt) {
  int d0 = lane << 3;
  if (!inverse) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= ze_tq4_fwht_sign_salted(d0 + i, salt);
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
    v[i] = inverse ? (val * ze_tq4_fwht_sign_salted(d0 + i, salt)) : val;
  }
}

inline void ze_tq4_inv_fwht128_sg16_salted(float v[8], int lane, uint salt) {
  ze_tq4_fwht128_sg16_salted(v, lane, 1, salt);
}

inline void ze_tq4_fwht128_sg16(float v[8], int lane, int inverse) {
  ze_tq4_fwht128_sg16_salted(v, lane, inverse, 0u);
}

// Inverse FWHT-128 in registers across 16 lanes x 8 floats/lane (ZERO SLM!).
inline void ze_tq4_inv_fwht128_sg16(float v[8], int lane) {
  ze_tq4_inv_fwht128_sg16_salted(v, lane, 0u);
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

// Shared TQ4 -> packed FP16 tile loader & GQA online-softmax step helpers
// (defined once above all attention callers: decode, flash-split, prefill FA2, shared-KV tree).
inline void ze_tq4_unpack_pair_f16(uint kp, uint vp, float ksc, float vsc,
                                  int tok, int u,
                                  __local uint sK[16][65], __local ushort sV[16][132]) {
  int d0 = u << 3;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint sh = (uint)(i << 3);
    ushort k0 = ze_f32_to_f16(ze_tq4_centroid((kp >> sh) & 15u) * ksc);
    ushort k1 = ze_f32_to_f16(ze_tq4_centroid((kp >> (sh + 4u)) & 15u) * ksc);
    ushort v0 = ze_f32_to_f16(ze_tq4_centroid((vp >> sh) & 15u) * vsc);
    ushort v1 = ze_f32_to_f16(ze_tq4_centroid((vp >> (sh + 4u)) & 15u) * vsc);
    sK[tok][(u << 2) + i] = (uint)k0 | ((uint)k1 << 16u);
    sV[tok][d0 + (i << 1) + 0] = v0;
    sV[tok][d0 + (i << 1) + 1] = v1;
  }
}

inline void ze_tq8k_unpack_pair_f16(uint2 kp, uint vp, float ksc, float vsc,
                                    int tok, int u,
                                    __local uint sK[16][65], __local ushort sV[16][132]) {
  int d0 = u << 3;
  uint kw[2] = {kp.x, kp.y};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint w = kw[i >> 1];
    uint sh_k = (uint)((i & 1) << 4);
    ushort k0 = ze_f32_to_f16((float)((char)((w >> sh_k) & 0xFFu)) * ksc);
    ushort k1 = ze_f32_to_f16((float)((char)((w >> (sh_k + 8u)) & 0xFFu)) * ksc);
    uint sh_v = (uint)(i << 3);
    ushort v0 = ze_f32_to_f16(ze_tq4_centroid((vp >> sh_v) & 15u) * vsc);
    ushort v1 = ze_f32_to_f16(ze_tq4_centroid((vp >> (sh_v + 4u)) & 15u) * vsc);
    sK[tok][(u << 2) + i] = (uint)k0 | ((uint)k1 << 16u);
    sV[tok][d0 + (i << 1) + 0] = v0;
    sV[tok][d0 + (i << 1) + 1] = v1;
  }
}

inline void ze_fa2_load_kv_tq_bx(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap,
    int tid, int n_thr, int is_k_tq8,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  int k_row_bytes = is_k_tq8 ? ze_tq8_row_bytes(n_kv) : tq4_row_bytes;
  // 16 tokens x 16 groups = 256 coalesced loads (1/thr @ 256, 2/thr @ 128).
  for (int idx = tid; idx < 256; idx += n_thr) {
    int tok = idx >> 4;
    int u = idx & 15;
    int d0 = u << 3;
    if (tok < cnt) {
      int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
      __global const uchar* krow = kc + (size_t)st * (size_t)k_row_bytes;
      __global const uchar* vrow = vc + (size_t)st * (size_t)tq4_row_bytes;
      size_t v_sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
      float vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + v_sc_off)));
      uint vp = ((__global const uint*)(vrow + (size_t)kvh * 64u))[u];
      if (is_k_tq8) {
        size_t k_sc_off = (size_t)n_kv * 128u + (size_t)kvh * 2u;
        float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + k_sc_off)));
        // ze_tq8_row_bytes(2) = 260 B (4-byte aligned on odd rows): use two aligned uint loads.
        __global const uint* k_u32 = (__global const uint*)(krow + (size_t)kvh * 128u);
        uint2 kp = (uint2)(k_u32[(u << 1) + 0], k_u32[(u << 1) + 1]);
        ze_tq8k_unpack_pair_f16(kp, vp, ksc, vsc, tok, u, sK, sV);
      } else {
        float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + v_sc_off)));
        uint kp = ((__global const uint*)(krow + (size_t)kvh * 64u))[u];
        ze_tq4_unpack_pair_f16(kp, vp, ksc, vsc, tok, u, sK, sV);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sK[tok][(u << 2) + i] = 0u;
        sV[tok][d0 + (i << 1) + 0] = 0u;
        sV[tok][d0 + (i << 1) + 1] = 0u;
      }
    }
  }
}

inline void ze_fa2_load_kv_tq4_bx(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap,
    int tid, int n_thr,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  ze_fa2_load_kv_tq_bx(kc, vc, t_base, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, n_thr, 0, sK, sV);
}

inline void ze_fa2_load_kv_tq_bx256(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap,
    int tid, int is_k_tq8,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  ze_fa2_load_kv_tq_bx(kc, vc, t_base, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 256, is_k_tq8, sK, sV);
}

inline void ze_fa2_load_kv_tq4_bx256(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap, int tid,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  ze_fa2_load_kv_tq_bx(kc, vc, t_base, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 256, 0, sK, sV);
}

inline void ze_gqa16_load_q2_dpas(
    __global const float* q_ptr, int gh0, int gh1, int has0, int has1,
    int lane, float scale, short q0h[8], short q1h[8]) {
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    size_t c = (size_t)((ks << 4) + lane);
    q0h[ks] = has0 ? as_short(ze_f32_to_f16(q_ptr[(size_t)gh0 * 128u + c] * scale)) : (short)0;
    q1h[ks] = has1 ? as_short(ze_f32_to_f16(q_ptr[(size_t)gh1 * 128u + c] * scale)) : (short)0;
  }
}

inline void ze_gqa16_dpas2_tile_accum(
    __local const uint sK[16][65],
    __local const ushort sV[16][132],
    int cnt, int t_ok_mask, int lane, int has0, int has1,
    const short q0h[8], const short q1h[8],
    float* m0, float* l0, float* m1, float* l1,
    float2 o[8]) {
  if (t_ok_mask == 0 || (!has0 && !has1)) return;
  // 1) S[2x16] = Q[2x128] @ K^T[128x16] via 8 native Xe2 XMX DPAS.f16 (2x8)
  float2 s = (float2)(0.0f);
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    short2 a = (short2)(q0h[ks], q1h[ks]);
    int u0 = ks << 3;
    int8 b = as_int8((uint8)(
        sK[lane][u0 + 0], sK[lane][u0 + 1], sK[lane][u0 + 2], sK[lane][u0 + 3],
        sK[lane][u0 + 4], sK[lane][u0 + 5], sK[lane][u0 + 6], sK[lane][u0 + 7]));
    s = intel_sub_group_f16_f16_matrix_mad_k16(a, b, s);
  }
  // 2) Parallel 16-token online softmax (1 rescale per 16 tokens vs 16 scalar)
  int tok_ok = (lane < cnt) && (((t_ok_mask >> lane) & 1) != 0);
  ushort p0_16 = 0u, p1_16 = 0u;
  if (has0) {
    float sc = tok_ok ? s.s0 : -1e30f;
    float rm = sub_group_reduce_max(sc);
    if (rm > -1e29f) {
      float cur_m = *m0;
      float nm = fmax(cur_m, rm);
      float al = (cur_m <= -1e29f) ? 0.0f : exp2(cur_m - nm);
      float p = tok_ok ? exp2(sc - nm) : 0.0f;
      *l0 = (*l0) * al + sub_group_reduce_add(p);
      *m0 = nm;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) o[nt].s0 *= al;
      p0_16 = ze_f32_to_f16(p);
    }
  }
  if (has1) {
    float sc = tok_ok ? s.s1 : -1e30f;
    float rm = sub_group_reduce_max(sc);
    if (rm > -1e29f) {
      float cur_m = *m1;
      float nm = fmax(cur_m, rm);
      float al = (cur_m <= -1e29f) ? 0.0f : exp2(cur_m - nm);
      float p = tok_ok ? exp2(sc - nm) : 0.0f;
      *l1 = (*l1) * al + sub_group_reduce_add(p);
      *m1 = nm;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) o[nt].s1 *= al;
      p1_16 = ze_f32_to_f16(p);
    }
  }
  // 3) O[2x128] += P[2x16] @ V[16x128] via 8 native Xe2 XMX DPAS.f16 (2x8)
  short2 pa = as_short2((ushort2)(p0_16, p1_16));
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int c = (nt << 4) + lane;
    int8 bv = as_int8((uint8)(
        (uint)sV[0][c]  | ((uint)sV[1][c]  << 16u),
        (uint)sV[2][c]  | ((uint)sV[3][c]  << 16u),
        (uint)sV[4][c]  | ((uint)sV[5][c]  << 16u),
        (uint)sV[6][c]  | ((uint)sV[7][c]  << 16u),
        (uint)sV[8][c]  | ((uint)sV[9][c]  << 16u),
        (uint)sV[10][c] | ((uint)sV[11][c] << 16u),
        (uint)sV[12][c] | ((uint)sV[13][c] << 16u),
        (uint)sV[14][c] | ((uint)sV[15][c] << 16u)));
    o[nt] = intel_sub_group_f16_f16_matrix_mad_k16(pa, bv, o[nt]);
  }
}

inline void ze_gqa16_dpas2_store_gate_tq(
    const float2 o[8], int has0, int has1, int gh0, int gh1,
    float l0, float l1, int sg, int lane, uint salt,
    __local float* sO_base,
    __global const float* g_ptr,
    __global float* om, __global ushort* of, __global ushort* ob) {
  __local float* sO_sg = sO_base + (sg << 7);
  int d0 = lane << 3;
  if (has0) {
    float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) sO_sg[(nt << 4) + lane] = o[nt].s0 * inv;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = sO_sg[d0 + i];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    ze_tq4_inv_fwht128_sg16_salted(ov, lane, salt);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh0 * 128u + (size_t)(d0 + i);
      float v = ov[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
  if (has1) {
    float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) sO_sg[(nt << 4) + lane] = o[nt].s1 * inv;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = sO_sg[d0 + i];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    ze_tq4_inv_fwht128_sg16_salted(ov, lane, salt);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      size_t idx = (size_t)gh1 * 128u + (size_t)(d0 + i);
      float v = ov[i] * ze_sigmoid(g_ptr[idx]);
      om[idx] = v;
      if (of) of[idx] = ze_f32_to_f16(v);
      if (ob) ob[idx] = ze_f32_to_bf16_rn(v);
    }
  }
}

inline void ze_gqa16_dpas2_store_split(
    const float2 o[8], int has0, int has1, int gh0, int gh1,
    float m0, float l0, float m1, float l1,
    int m, int n_heads, int q_base, int n_splits, int split_id, int lane,
    __global float* o_part, __global float* m_part, __global float* l_part) {
  if (has0) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh0)) * (size_t)n_splits + (size_t)split_id;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) o_part[ml * 128u + (size_t)((nt << 4) + lane)] = o[nt].s0;
    if (lane == 0) { m_part[ml] = m0; l_part[ml] = l0; }
  }
  if (has1) {
    size_t ml = ((size_t)m * (size_t)n_heads + (size_t)(q_base + gh1)) * (size_t)n_splits + (size_t)split_id;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) o_part[ml * 128u + (size_t)((nt << 4) + lane)] = o[nt].s1;
    if (lane == 0) { m_part[ml] = m1; l_part[ml] = l1; }
  }
}

inline void ze_gqa16_wmma_attn_gate_tq_impl(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes,
    int is_k_tq8, int salt_layer,
    __local uint sK[16][65], __local ushort sV[16][132]) {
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
  short q0h[8], q1h[8];
  ze_gqa16_load_q2_dpas(q_ptr, gh0, gh1, has0, has1, lane, scale, q0h, q1h);
  float2 o[8];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt] = (float2)(0.0f);
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  for (int t = t_start; t < t_end; t += 16) {
    int cnt = min(16, t_end - t);
    ze_fa2_load_kv_tq_bx(kc, vc, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 128, is_k_tq8, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_dpas2_tile_accum(sK, sV, cnt, (1 << cnt) - 1, lane, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  uint salt = ze_fwht_kv_salt(salt_layer, kvh);
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  ze_gqa16_dpas2_store_gate_tq(o, has0, has1, gh0, gh1, l0, l1, sg, lane, salt, (__local float*)sK, g_ptr, om, of, ob);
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_wmma_attn_gate_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      0, salt_layer, sK, sV);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_wmma_attn_gate_tq8k(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_wmma_attn_gate_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      1, salt_layer, sK, sV);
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

inline void ze_gqa16_flash_split_tq_impl(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int n_splits,
    int is_k_tq8, __local uint sK[16][65], __local ushort sV[16][132]) {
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
  short q0h[8], q1h[8];
  ze_gqa16_load_q2_dpas(q_ptr, gh0, gh1, has0, has1, lane, scale, q0h, q1h);
  float2 o[8];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt] = (float2)(0.0f);
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 16) {
    int cnt = min(16, (t_start + s_hi) - t);
    ze_fa2_load_kv_tq_bx(kc, vc, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 128, is_k_tq8, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_dpas2_tile_accum(sK, sV, cnt, (1 << cnt) - 1, lane, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  ze_gqa16_dpas2_store_split(o, has0, has1, gh0, gh1, m0, l0, m1, l1, m, n_heads, q_base, n_splits, split_id, lane, o_part, m_part, l_part);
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
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_flash_split_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, n_splits,
      0, sK, sV);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split_tq8k(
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
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_flash_split_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, n_splits,
      1, sK, sV);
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
    int n_splits_eff, int n_splits_stride, int is_tq4, int salt_layer) {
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
      int kvh = qh / (n_heads / n_kv);
      ze_tq4_inv_fwht128_sg16_salted(v, d, ze_fwht_kv_salt(salt_layer, kvh));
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
    int M, int n_heads, int n_kv, int head_dim, int n_splits, int is_tq4, int salt_layer) {
  __local float s_m[64], s_l[64], s_w[64], s_o[128], s_inv_l[1];
  ze_flash_reduce_gate_impl(
      qkvg, o_part, m_part, l_part, out_f32, out_f16, out_bf16,
      s_m, s_l, s_w, s_o, s_inv_l,
      M, n_heads, n_kv, head_dim, n_splits, n_splits, is_tq4, salt_layer);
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
    int M, int n_heads, int n_kv, int head_dim, int n_splits_stride, int is_tq4, int salt_layer) {
  int ns = dev_n_splits_ptr ? min(n_splits_stride, max(1, *dev_n_splits_ptr)) : n_splits_stride;
  __local float s_m[64], s_l[64], s_w[64], s_o[128], s_inv_l[1];
  ze_flash_reduce_gate_impl(
      qkvg, o_part, m_part, l_part, out_f32, out_f16, out_bf16,
      s_m, s_l, s_w, s_o, s_inv_l,
      M, n_heads, n_kv, head_dim, ns, n_splits_stride, is_tq4, salt_layer);
}

// ---------------------------------------------------------------------------
// 4. Prefill FA2 DPAS.f16 (FP16 & TQ4): Grid (n_kv * ((G+3)/4), (M+15)/16, 1), Local 256
//    16 subgroups = 4 Q-heads x 2 M-halves x 2 D-halves (64 output dims/sg).
//    Zero 4x KV re-read, coalesced uint TQ4 loads, native Xe2 DPAS.f16 Q@K^T & P@V.
// ---------------------------------------------------------------------------

inline void ze_fa2_load_kv_fp16_bx(
    __global const ushort* kc,
    __global const ushort* vc,
    int t_base, int cnt, int kvdim, int kvh, int swa_ring_cap, int tid, int n_thr,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  // 16 tokens x 128 half = 1024 uint32 -> 4 uint32/thr @ 256, 8 uint32/thr @ 128.
  for (int idx = tid; idx < 1024; idx += n_thr) {
    int tok = idx >> 6;
    int u = idx & 63;
    uint kv = 0u, vv = 0u;
    if (tok < cnt) {
      int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
      size_t off = (size_t)st * (size_t)kvdim + (size_t)kvh * 128u + (size_t)(u << 1);
      kv = *((__global const uint*)(kc + off));
      vv = *((__global const uint*)(vc + off));
    }
    sK[tok][u] = kv;
    *((__local uint*)(&sV[tok][u << 1])) = vv;
  }
}

inline void ze_fa2_load_kv_fp16_bx256(
    __global const ushort* kc,
    __global const ushort* vc,
    int t_base, int cnt, int kvdim, int kvh, int swa_ring_cap, int tid,
    __local uint sK[16][65], __local ushort sV[16][132]) {
  ze_fa2_load_kv_fp16_bx(kc, vc, t_base, cnt, kvdim, kvh, swa_ring_cap, tid, 256, sK, sV);
}

inline void ze_fa2_dpas_step(
    __local const ushort sQ[4][16][128],
    __local const uint sK[16][65],
    __local const ushort sV[16][132],
    int h_loc, int mb, int d_half, int lane,
    int t_base, int cnt, int q_cnt, int pos0_row, int swa_window,
    __local float* rm_s, __local float* rl_s,
    float8* o0, float8* o1, float8* o2, float8* o3) {
  float8 s = (float8)(0.0f);
  // 1) S[8x16] = Q[8x128] @ K^T[128x16] via 8 native Xe2 DPAS.f16
  __attribute__((opencl_unroll_hint(1)))
  for (int ks = 0; ks < 8; ++ks) {
    int k0 = ks << 4;
    int kc = k0 + lane;
    short8 a = as_short8((ushort8)(
        sQ[h_loc][mb+0][kc], sQ[h_loc][mb+1][kc], sQ[h_loc][mb+2][kc], sQ[h_loc][mb+3][kc],
        sQ[h_loc][mb+4][kc], sQ[h_loc][mb+5][kc], sQ[h_loc][mb+6][kc], sQ[h_loc][mb+7][kc]));
    int u0 = ks << 3;
    int8 b = as_int8((uint8)(
        sK[lane][u0+0], sK[lane][u0+1], sK[lane][u0+2], sK[lane][u0+3],
        sK[lane][u0+4], sK[lane][u0+5], sK[lane][u0+6], sK[lane][u0+7]));
    s = intel_sub_group_f16_f16_matrix_mad_k16(a, b, s);
  }
  // 2) Online softmax with subgroup-private SLM rm/rl & immediate per-row O scaling
  //    (drops rm[8], rl[8], alv[8], and al8 -> -24 GRFs with 0 WG barriers!).
  ushort p16[8];
  int tj = t_base + lane;
  int t_ok = (lane < cnt);
  #define _FA2_SOFTMAX_ROW(M)                                                                 \
    do {                                                                                      \
      int _pm = pos0_row + (M);                                                               \
      int _ok = t_ok && (mb + (M) < q_cnt) && (tj <= _pm) && (swa_window <= 0 || tj > _pm - swa_window); \
      float _sc = _ok ? s.s##M : -1e30f;                                                      \
      float _row_m = sub_group_reduce_max(_sc);                                               \
      if (_row_m <= -1e29f) {                                                                 \
        p16[M] = 0u;                                                                          \
      } else {                                                                                \
        float _cur_rm = rm_s[M];                                                              \
        float _cur_rl = rl_s[M];                                                              \
        float _nm = fmax(_cur_rm, _row_m);                                                    \
        float _al = (_cur_rm <= -1e29f) ? 0.0f : exp2(_cur_rm - _nm);                         \
        float _p = _ok ? exp2(_sc - _nm) : 0.0f;                                              \
        float _rl_new = _cur_rl * _al + sub_group_reduce_add(_p);                             \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        if (lane == 0) { rm_s[M] = _nm; rl_s[M] = _rl_new; }                                  \
        o0->s##M *= _al; o1->s##M *= _al; o2->s##M *= _al; o3->s##M *= _al;                   \
        p16[M] = ze_f32_to_f16(_p);                                                           \
      }                                                                                       \
    } while (0)
  _FA2_SOFTMAX_ROW(0);
  _FA2_SOFTMAX_ROW(1);
  _FA2_SOFTMAX_ROW(2);
  _FA2_SOFTMAX_ROW(3);
  _FA2_SOFTMAX_ROW(4);
  _FA2_SOFTMAX_ROW(5);
  _FA2_SOFTMAX_ROW(6);
  _FA2_SOFTMAX_ROW(7);
  #undef _FA2_SOFTMAX_ROW
  // 3) O[8x64] += P[8x16] @ V[16x64] via 4 native Xe2 DPAS.f16 (d_half selects 0..63 or 64..127)
  short8 pa = as_short8((ushort8)(p16[0], p16[1], p16[2], p16[3], p16[4], p16[5], p16[6], p16[7]));
  int d_base = (d_half << 6) + lane;
  #define _FA2_PV(OACC, DC)                                                                   \
    do {                                                                                      \
      int _c = (DC);                                                                          \
      int8 _bv = as_int8((uint8)(                                                             \
          (uint)sV[0][_c]  | ((uint)sV[1][_c]  << 16u),                                       \
          (uint)sV[2][_c]  | ((uint)sV[3][_c]  << 16u),                                       \
          (uint)sV[4][_c]  | ((uint)sV[5][_c]  << 16u),                                       \
          (uint)sV[6][_c]  | ((uint)sV[7][_c]  << 16u),                                       \
          (uint)sV[8][_c]  | ((uint)sV[9][_c]  << 16u),                                       \
          (uint)sV[10][_c] | ((uint)sV[11][_c] << 16u),                                       \
          (uint)sV[12][_c] | ((uint)sV[13][_c] << 16u),                                       \
          (uint)sV[14][_c] | ((uint)sV[15][_c] << 16u)));                                     \
      *(OACC) = intel_sub_group_f16_f16_matrix_mad_k16(pa, _bv, *(OACC));                     \
    } while (0)
  _FA2_PV(o0, d_base + 0);
  _FA2_PV(o1, d_base + 16);
  _FA2_PV(o2, d_base + 32);
  _FA2_PV(o3, d_base + 48);
  #undef _FA2_PV
}

#define DEFINE_ZE_PREFILL_FA2(KNAME, IS_TQ4)                                                  \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* qkvg,                                                               \
    __global const IS_TQ4_KV_TYPE* k_cache,                                                   \
    __global const IS_TQ4_KV_TYPE* v_cache,                                                   \
    __global float* out_f32,                                                                  \
    __global ushort* out_f16,                                                                 \
    __global ushort* out_bf16,                                                                \
    int pos0, int M, int n_heads, int n_kv, int head_dim,                                     \
    int swa_window, int swa_ring_cap IS_TQ4_ARG) {                                            \
  if (head_dim != 128 || M <= 0) return;                                                      \
  int G = n_heads / n_kv;                                                                     \
  int g_grp_cnt = (G + 3) / 4;                                                                \
  int bx_id = (int)get_group_id(0);                                                           \
  int kvh = bx_id / g_grp_cnt;                                                                \
  int g_grp = bx_id - kvh * g_grp_cnt;                                                        \
  int q_base_m = (int)get_group_id(1) * 16;                                                   \
  int q_cnt = min(16, M - q_base_m);                                                          \
  if (kvh >= n_kv || q_cnt <= 0) return;                                                      \
                                                                                              \
  int tid = (int)get_local_id(0);                                                             \
  int sg = tid >> 4;                                                                          \
  int lane = tid & 15;                                                                        \
  int d_half = sg & 1;                                                                        \
  int m_half = (sg >> 1) & 1;                                                                 \
  int h_loc = sg >> 2;                                                                        \
  int gh = g_grp * 4 + h_loc;                                                                 \
  int qh = kvh * G + gh;                                                                      \
  int active_h = (gh < G);                                                                    \
  int mb = m_half * 8;                                                                        \
  int qdim = n_heads * 128;                                                                   \
  int kvdim = n_kv * 128;                                                                     \
  int stride = 2 * qdim + 2 * kvdim;                                                          \
  float scale = rsqrt(128.0f) * ZE_LOG2E;                                                     \
                                                                                              \
  __local ushort __attribute__((aligned(16))) sQ[4][16][128];                                 \
  __local uint __attribute__((aligned(16))) sK[16][65];                                       \
  __local ushort __attribute__((aligned(16))) sV[16][132];                                    \
  __local float s_rm[16][8];                                                                  \
  __local float s_rl[16][8];                                                                  \
  __local float* rm_s = s_rm[sg];                                                             \
  __local float* rl_s = s_rl[sg];                                                             \
  if (lane < 8) { rm_s[lane] = -1e30f; rl_s[lane] = 0.0f; }                                   \
                                                                                              \
  /* Cooperative Q load into half SLM once (4 heads x 16 tok x 128 = 8192 elems / 256 = 32) */\
  for (int idx = tid; idx < 4 * 16 * 128; idx += 256) {                                       \
    int hl = idx >> 11;                                                                       \
    int rm = (idx >> 7) & 15;                                                                 \
    int d = idx & 127;                                                                        \
    int ghh = g_grp * 4 + hl;                                                                 \
    ushort qv = 0u;                                                                           \
    if (ghh < G && rm < q_cnt) {                                                              \
      int qhh = kvh * G + ghh;                                                                \
      qv = ze_f32_to_f16(qkvg[(size_t)(q_base_m + rm) * (size_t)stride + (size_t)qhh * 128u + d] * scale); \
    }                                                                                         \
    sQ[hl][rm][d] = qv;                                                                       \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
                                                                                              \
  int t_end_max = pos0 + q_base_m + q_cnt;                                                    \
  int t_start_min = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window)                    \
                        ? (pos0 + q_base_m + 1 - swa_window) : 0;                             \
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);  \
                                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int t = t_start_min; t < t_end_max; t += 16) {                                         \
    int cnt = min(16, t_end_max - t);                                                         \
    IS_TQ4_LOAD_KV;                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    if (active_h && mb < q_cnt) {                                                             \
      ze_fa2_dpas_step(sQ, sK, sV, h_loc, mb, d_half, lane, t, cnt, q_cnt,                    \
                       pos0 + q_base_m + mb, swa_window, rm_s, rl_s, &o0, &o1, &o2, &o3);     \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
                                                                                              \
  /* Epilogue: for TQ4 reuse sQ (16 KiB = 32x128 f32) in 2 passes for inv FWHT-128! */        \
  if (IS_TQ4) {                                                                               \
    __local float* sO = (__local float*)sQ;                                                   \
    for (int hp = 0; hp < 4; ++hp) {                                                          \
      if (active_h && h_loc == hp && mb < q_cnt) {                                            \
        float8 oa[4] = {o0, o1, o2, o3};                                                      \
        _Pragma("unroll")                                                                     \
        for (int nt = 0; nt < 4; ++nt) {                                                      \
          float a[8] = {oa[nt].s0,oa[nt].s1,oa[nt].s2,oa[nt].s3,                              \
                        oa[nt].s4,oa[nt].s5,oa[nt].s6,oa[nt].s7};                             \
          int col = (d_half << 6) + (nt << 4) + lane;                                         \
          for (int m = 0; m < 8 && (mb + m) < q_cnt; ++m) {                                   \
            float l_m = rl_s[m];                                                              \
            float inv = (l_m > 0.0f) ? (1.0f / l_m) : 0.0f;                                   \
            sO[(mb + m) * 128 + col] = a[m] * inv;                                            \
          }                                                                                   \
        }                                                                                     \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      int ghh = g_grp * 4 + hp;                                                               \
      if (ghh < G && sg < q_cnt) {                                                            \
        int qhh = kvh * G + ghh;                                                              \
        int m_idx = q_base_m + sg;                                                            \
        float v[8];                                                                           \
        int d0 = lane << 3;                                                                   \
        _Pragma("unroll")                                                                     \
        for (int i = 0; i < 8; ++i) v[i] = sO[sg * 128 + d0 + i];                             \
        ze_tq4_inv_fwht128_sg16_salted(v, lane, ze_fwht_kv_salt(IS_TQ4_SALT_LAYER, kvh)); \
        __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qhh * 128u; \
        size_t ob = (size_t)m_idx * (size_t)qdim + (size_t)qhh * 128u;                        \
        _Pragma("unroll")                                                                     \
        for (int i = 0; i < 8; ++i) {                                                         \
          int d = d0 + i;                                                                     \
          float val = v[i] * ze_sigmoid(gp[d]);                                               \
          out_f32[ob + d] = val;                                                              \
          if (out_f16) out_f16[ob + d] = ze_f32_to_f16(val);                                  \
          if (out_bf16) out_bf16[ob + d] = ze_f32_to_bf16_rn(val);                            \
        }                                                                                     \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    }                                                                                         \
  } else if (active_h && mb < q_cnt) {                                                        \
    float8 oa[4] = {o0, o1, o2, o3};                                                          \
    _Pragma("unroll")                                                                         \
    for (int nt = 0; nt < 4; ++nt) {                                                          \
      float a[8] = {oa[nt].s0,oa[nt].s1,oa[nt].s2,oa[nt].s3,                                  \
                    oa[nt].s4,oa[nt].s5,oa[nt].s6,oa[nt].s7};                                 \
      int col = (d_half << 6) + (nt << 4) + lane;                                             \
      for (int m = 0; m < 8 && (mb + m) < q_cnt; ++m) {                                       \
        int m_idx = q_base_m + mb + m;                                                        \
        float l_m = rl_s[m];                                                                  \
        float inv = (l_m > 0.0f) ? (1.0f / l_m) : 0.0f;                                       \
        size_t ob = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u + (size_t)col;           \
        float g = qkvg[(size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u + (size_t)col]; \
        float val = (a[m] * inv) * ze_sigmoid(g);                                             \
        out_f32[ob] = val;                                                                    \
        if (out_f16) out_f16[ob] = ze_f32_to_f16(val);                                        \
        if (out_bf16) out_bf16[ob] = ze_f32_to_bf16_rn(val);                                  \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
}

#define IS_TQ4_KV_TYPE ushort
#define IS_TQ4_ARG
#define IS_TQ4_SALT_LAYER -1
#define IS_TQ4_LOAD_KV ze_fa2_load_kv_fp16_bx256(k_cache, v_cache, t, cnt, kvdim, kvh, swa_ring_cap, tid, sK, sV)
DEFINE_ZE_PREFILL_FA2(k_muse_gqa16_prefill_fa2, 0)
#undef IS_TQ4_KV_TYPE
#undef IS_TQ4_ARG
#undef IS_TQ4_SALT_LAYER
#undef IS_TQ4_LOAD_KV

#define IS_TQ4_KV_TYPE uchar
#define IS_TQ4_ARG , int tq4_row_bytes, int salt_layer
#define IS_TQ4_SALT_LAYER salt_layer
#define IS_TQ4_LOAD_KV ze_fa2_load_kv_tq_bx256(k_cache, v_cache, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 0, sK, sV)
DEFINE_ZE_PREFILL_FA2(k_muse_gqa16_prefill_fa2_tq4, 1)
#undef IS_TQ4_LOAD_KV
#define IS_TQ4_LOAD_KV ze_fa2_load_kv_tq_bx256(k_cache, v_cache, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 1, sK, sV)
DEFINE_ZE_PREFILL_FA2(k_muse_gqa16_prefill_fa2_tq8k, 1)
#undef IS_TQ4_KV_TYPE
#undef IS_TQ4_ARG
#undef IS_TQ4_SALT_LAYER
#undef IS_TQ4_LOAD_KV

// 4b. Wide-Share Prefill FA2 W8 (32 Q-rows x 8 Q-heads = 256 Q-vecs sharing every 32-tok KV load!)
//     Grid: (n_kv * ((G + 7) / 8), (M + 31) / 32, 1), Local: 512 (32 simd16 subgroups = 8 heads x 4 M-chunks).
//     4x fewer KV cache reads & unpacks vs 16x4 FA2, 2x fewer WG barriers (32 KV toks/iter),
//     Q*scale hoisted once in subgroup registers (0 sQ SLM!), 1-pass subgroup-private FWHT epilogue.
inline void ze_fa2_load_kv_tq32_bx512(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap,
    int tid, int is_k_tq8, float c_lut,
    __local uint sK[32][65], __local ushort sV[32][132]) {
  int k_row_bytes = is_k_tq8 ? ze_tq8_row_bytes(n_kv) : tq4_row_bytes;
  // 32 tokens x 16 groups = 512 threads -> exactly 1 coalesced 8-elem group per thread!
  // All 16 lanes of a subgroup share the same `tok`, so `tok < cnt` is subgroup-uniform
  // and `intel_sub_group_shuffle(c_lut, q)` replaces constant-cache gathers with 1 register op.
  int tok = tid >> 4;
  int u = tid & 15;
  int d0 = u << 3;
  if (tok < cnt) {
    int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
    __global const uchar* krow = kc + (size_t)st * (size_t)k_row_bytes;
    __global const uchar* vrow = vc + (size_t)st * (size_t)tq4_row_bytes;
    size_t v_sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
    float vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + v_sc_off)));
    uint vp = ((__global const uint*)(vrow + (size_t)kvh * 64u))[u];
    if (is_k_tq8) {
      size_t k_sc_off = (size_t)n_kv * 128u + (size_t)kvh * 2u;
      float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + k_sc_off)));
      __global const uint* k_u32 = (__global const uint*)(krow + (size_t)kvh * 128u);
      uint2 kp = (uint2)(k_u32[(u << 1) + 0], k_u32[(u << 1) + 1]);
      uint kw[2] = {kp.x, kp.y};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint w = kw[i >> 1];
        uint sh_k = (uint)((i & 1) << 4);
        ushort k0 = ze_f32_to_f16((float)((char)((w >> sh_k) & 0xFFu)) * ksc);
        ushort k1 = ze_f32_to_f16((float)((char)((w >> (sh_k + 8u)) & 0xFFu)) * ksc);
        uint sh_v = (uint)(i << 3);
        ushort v0 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (vp >> sh_v) & 15u) * vsc);
        ushort v1 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (vp >> (sh_v + 4u)) & 15u) * vsc);
        sK[tok][(u << 2) + i] = (uint)k0 | ((uint)k1 << 16u);
        sV[tok][d0 + (i << 1) + 0] = v0;
        sV[tok][d0 + (i << 1) + 1] = v1;
      }
    } else {
      float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + v_sc_off)));
      uint kp = ((__global const uint*)(krow + (size_t)kvh * 64u))[u];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint sh = (uint)(i << 3);
        ushort k0 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (kp >> sh) & 15u) * ksc);
        ushort k1 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (kp >> (sh + 4u)) & 15u) * ksc);
        ushort v0 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (vp >> sh) & 15u) * vsc);
        ushort v1 = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (vp >> (sh + 4u)) & 15u) * vsc);
        sK[tok][(u << 2) + i] = (uint)k0 | ((uint)k1 << 16u);
        sV[tok][d0 + (i << 1) + 0] = v0;
        sV[tok][d0 + (i << 1) + 1] = v1;
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      sK[tok][(u << 2) + i] = 0u;
      sV[tok][d0 + (i << 1) + 0] = 0u;
      sV[tok][d0 + (i << 1) + 1] = 0u;
    }
  }
}

inline void ze_fa2_w8_dpas_step16(
    const short8 q_reg[8],
    __local const uint (*sK)[65],
    __local const ushort (*sV)[132],
    int mb, int lane, int t_base, int cnt, int q_cnt, int pos0_row, int swa_window,
    __local float* rm_s, __local float* rl_s,
    float8* o0, float8* o1, float8* o2, float8* o3,
    float8* o4, float8* o5, float8* o6, float8* o7) {
  float8 s = (float8)(0.0f);
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int u0 = ks << 3;
    int8 b = as_int8((uint8)(
        sK[lane][u0 + 0], sK[lane][u0 + 1], sK[lane][u0 + 2], sK[lane][u0 + 3],
        sK[lane][u0 + 4], sK[lane][u0 + 5], sK[lane][u0 + 6], sK[lane][u0 + 7]));
    s = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[ks], b, s);
  }
  ushort p16[8];
  int tj = t_base + lane;
  int t_ok = (lane < cnt);
  #define _FA2W8_SM_ROW(M)                                                                    \
    do {                                                                                      \
      int _pm = pos0_row + (M);                                                               \
      int _ok = t_ok && (mb + (M) < q_cnt) && (tj <= _pm) && (swa_window <= 0 || tj > _pm - swa_window); \
      float _sc = _ok ? s.s##M : -1e30f;                                                      \
      float _row_m = sub_group_reduce_max(_sc);                                               \
      if (_row_m <= -1e29f) {                                                                 \
        p16[M] = 0u;                                                                          \
      } else {                                                                                \
        float _cur_rm = rm_s[M];                                                              \
        float _cur_rl = rl_s[M];                                                              \
        float _nm = fmax(_cur_rm, _row_m);                                                    \
        float _al = (_cur_rm <= -1e29f) ? 0.0f : exp2(_cur_rm - _nm);                         \
        float _p = _ok ? exp2(_sc - _nm) : 0.0f;                                              \
        float _rl_new = _cur_rl * _al + sub_group_reduce_add(_p);                             \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        if (lane == 0) { rm_s[M] = _nm; rl_s[M] = _rl_new; }                                  \
        o0->s##M *= _al; o1->s##M *= _al; o2->s##M *= _al; o3->s##M *= _al;                   \
        o4->s##M *= _al; o5->s##M *= _al; o6->s##M *= _al; o7->s##M *= _al;                   \
        p16[M] = ze_f32_to_f16(_p);                                                           \
      }                                                                                       \
    } while (0)
  _FA2W8_SM_ROW(0); _FA2W8_SM_ROW(1); _FA2W8_SM_ROW(2); _FA2W8_SM_ROW(3);
  _FA2W8_SM_ROW(4); _FA2W8_SM_ROW(5); _FA2W8_SM_ROW(6); _FA2W8_SM_ROW(7);
  #undef _FA2W8_SM_ROW
  short8 pa = as_short8((ushort8)(p16[0], p16[1], p16[2], p16[3], p16[4], p16[5], p16[6], p16[7]));
  #define _FA2W8_PV(OACC, DC)                                                                 \
    do {                                                                                      \
      int _c = (DC);                                                                          \
      int8 _bv = as_int8((uint8)(                                                             \
          (uint)sV[0][_c]  | ((uint)sV[1][_c]  << 16u),                                       \
          (uint)sV[2][_c]  | ((uint)sV[3][_c]  << 16u),                                       \
          (uint)sV[4][_c]  | ((uint)sV[5][_c]  << 16u),                                       \
          (uint)sV[6][_c]  | ((uint)sV[7][_c]  << 16u),                                       \
          (uint)sV[8][_c]  | ((uint)sV[9][_c]  << 16u),                                       \
          (uint)sV[10][_c] | ((uint)sV[11][_c] << 16u),                                       \
          (uint)sV[12][_c] | ((uint)sV[13][_c] << 16u),                                       \
          (uint)sV[14][_c] | ((uint)sV[15][_c] << 16u)));                                     \
      *(OACC) = intel_sub_group_f16_f16_matrix_mad_k16(pa, _bv, *(OACC));                     \
    } while (0)
  _FA2W8_PV(o0, lane + 0);   _FA2W8_PV(o1, lane + 16);
  _FA2W8_PV(o2, lane + 32);  _FA2W8_PV(o3, lane + 48);
  _FA2W8_PV(o4, lane + 64);  _FA2W8_PV(o5, lane + 80);
  _FA2W8_PV(o6, lane + 96);  _FA2W8_PV(o7, lane + 112);
  #undef _FA2W8_PV
}

inline void ze_fa2_w8_store_row_tq(
    int m_idx, int qh, int qdim, int stride, int kvh, int salt_layer, int lane,
    __local float* sO_sg, float rl_m,
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    __global const float* qkvg,
    __global float* out_f32, __global ushort* out_f16, __global ushort* out_bf16) {
  float inv = (rl_m > 0.0f) ? (1.0f / rl_m) : 0.0f;
  sO_sg[  0 + lane] = v0 * inv; sO_sg[ 16 + lane] = v1 * inv;
  sO_sg[ 32 + lane] = v2 * inv; sO_sg[ 48 + lane] = v3 * inv;
  sO_sg[ 64 + lane] = v4 * inv; sO_sg[ 80 + lane] = v5 * inv;
  sO_sg[ 96 + lane] = v6 * inv; sO_sg[112 + lane] = v7 * inv;
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  int d0 = lane << 3;
  float ov[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) ov[i] = sO_sg[d0 + i];
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  ze_tq4_inv_fwht128_sg16_salted(ov, lane, ze_fwht_kv_salt(salt_layer, kvh));
  __global const float* gp = qkvg + (size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u;
  size_t ob = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = ov[i] * ze_sigmoid(gp[d0 + i]);
    if (out_f32) out_f32[ob + (size_t)i] = val;
    if (out_f16) out_f16[ob + (size_t)i] = ze_f32_to_f16(val);
    if (out_bf16) out_bf16[ob + (size_t)i] = ze_f32_to_bf16_rn(val);
  }
}

inline void ze_prefill_fa2_tq_w8_impl(
    __global const float* qkvg,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int salt_layer, int is_k_tq8,
    __local uint sK[32][65], __local ushort sV[32][132],
    __local float s_rm[32][8], __local float s_rl[32][8]) {
  if (head_dim != 128 || M <= 0) return;
  int G = n_heads / n_kv;
  int g_grp_cnt = (G + 7) / 8;
  int bx_id = (int)get_group_id(0);
  int kvh = bx_id / g_grp_cnt;
  int g_grp = bx_id - kvh * g_grp_cnt;
  int q_base_m = (int)get_group_id(1) * 32;
  int q_cnt = min(32, M - q_base_m);
  if (kvh >= n_kv || q_cnt <= 0) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int m_grp = sg & 3;
  int h_loc = sg >> 2;
  int gh = g_grp * 8 + h_loc;
  int qh = kvh * G + gh;
  int active_sg = (gh < G) && ((m_grp * 8) < q_cnt);
  int mb = m_grp * 8;
  int qdim = n_heads * 128;
  int stride = 2 * qdim + 2 * (n_kv * 128);
  float scale = rsqrt(128.0f) * ZE_LOG2E;

  __local float* rm_s = s_rm[sg];
  __local float* rl_s = s_rl[sg];
  if (lane < 8) { rm_s[lane] = -1e30f; rl_s[lane] = 0.0f; }

  // Hoist Q*scale[8x128] once into subgroup registers (zero sQ SLM, 100% coalesced).
  short8 q_reg[8];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int kc = (ks << 4) + lane;
    ushort qv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int rm = mb + r;
      qv[r] = (active_sg && rm < q_cnt)
          ? ze_f32_to_f16(qkvg[(size_t)(q_base_m + rm) * (size_t)stride + (size_t)qh * 128u + (size_t)kc] * scale)
          : (ushort)0u;
    }
    q_reg[ks] = as_short8((ushort8)(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7]));
  }

  int t_end_max = pos0 + q_base_m + q_cnt;
  int t_start_min = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window)
                        ? (pos0 + q_base_m + 1 - swa_window) : 0;
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
  float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);

  float c_lut = ze_tq4_centroid((uint)lane);
  __attribute__((opencl_unroll_hint(1)))
  for (int t = t_start_min; t < t_end_max; t += 32) {
    int cnt = min(32, t_end_max - t);
    ze_fa2_load_kv_tq32_bx512(k_cache, v_cache, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, is_k_tq8, c_lut, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active_sg) {
      int c0 = min(16, cnt);
      ze_fa2_w8_dpas_step16(q_reg, &sK[0], &sV[0], mb, lane, t, c0, q_cnt,
                            pos0 + q_base_m + mb, swa_window, rm_s, rl_s,
                            &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
      if (cnt > 16) {
        ze_fa2_w8_dpas_step16(q_reg, &sK[16], &sV[16], mb, lane, t + 16, cnt - 16, q_cnt,
                              pos0 + q_base_m + mb, swa_window, rm_s, rl_s,
                              &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (!active_sg) return;
  // Reuse dead sK[32][65] (8.3 KiB) + sV[32][132] (8.4 KiB): split 16 subgroups into sK, 16 into sV!
  __local float* sO_sg = (sg < 16)
      ? (((__local float*)sK) + (sg << 7))
      : (((__local float*)sV) + ((sg - 16) << 7));
  #define _FA2W8_STORE_M(R)                                                                   \
    if (mb + (R) < q_cnt) {                                                                   \
      ze_fa2_w8_store_row_tq(q_base_m + mb + (R), qh, qdim, stride, kvh, salt_layer, lane,    \
                             sO_sg, rl_s[R],                                                  \
                             o0.s##R, o1.s##R, o2.s##R, o3.s##R,                              \
                             o4.s##R, o5.s##R, o6.s##R, o7.s##R,                              \
                             qkvg, out_f32, out_f16, out_bf16);                               \
    }
  _FA2W8_STORE_M(0); _FA2W8_STORE_M(1); _FA2W8_STORE_M(2); _FA2W8_STORE_M(3);
  _FA2W8_STORE_M(4); _FA2W8_STORE_M(5); _FA2W8_STORE_M(6); _FA2W8_STORE_M(7);
  #undef _FA2W8_STORE_M
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_prefill_fa2_tq4_w8(
    __global const float* qkvg,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[32][65];
  __local ushort __attribute__((aligned(16))) sV[32][132];
  __local float s_rm[32][8];
  __local float s_rl[32][8];
  ze_prefill_fa2_tq_w8_impl(
      qkvg, k_cache, v_cache, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, salt_layer, 0,
      sK, sV, s_rm, s_rl);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_prefill_fa2_tq8k_w8(
    __global const float* qkvg,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[32][65];
  __local ushort __attribute__((aligned(16))) sV[32][132];
  __local float s_rm[32][8];
  __local float s_rl[32][8];
  ze_prefill_fa2_tq_w8_impl(
      qkvg, k_cache, v_cache, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, salt_layer, 1,
      sK, sV, s_rm, s_rl);
}

// Wide-Share 32x8 FP16 SWA prefill FA2 (512 thr = 32 sg = 4 M-quarters x 8 Q-heads sharing 1 KV head):
// Halves FP16 KV DRAM reads (8 Q-heads/WG vs 4) and doubles DPAS work per barrier (32 KV toks/iter).
inline void ze_fa2_load_kv_fp16_32_bx512(
    __global const ushort* kc,
    __global const ushort* vc,
    int t_base, int cnt, int kvdim, int kvh, int swa_ring_cap,
    int tid,
    __local uint sK[32][65], __local ushort sV[32][132]) {
  int tok = tid >> 4;
  int u = tid & 15;
  int d0 = u << 3;
  if (tok < cnt) {
    int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
    size_t base = (size_t)st * (size_t)kvdim + (size_t)kvh * 128u + (size_t)d0;
    uint4 kv = vload4(0, (__global const uint*)(kc + base));
    sK[tok][(u << 2) + 0] = kv.x;
    sK[tok][(u << 2) + 1] = kv.y;
    sK[tok][(u << 2) + 2] = kv.z;
    sK[tok][(u << 2) + 3] = kv.w;
    ushort8 vv = vload8(0, vc + base);
    sV[tok][d0 + 0] = vv.s0; sV[tok][d0 + 1] = vv.s1;
    sV[tok][d0 + 2] = vv.s2; sV[tok][d0 + 3] = vv.s3;
    sV[tok][d0 + 4] = vv.s4; sV[tok][d0 + 5] = vv.s5;
    sV[tok][d0 + 6] = vv.s6; sV[tok][d0 + 7] = vv.s7;
  } else {
    sK[tok][(u << 2) + 0] = 0u;
    sK[tok][(u << 2) + 1] = 0u;
    sK[tok][(u << 2) + 2] = 0u;
    sK[tok][(u << 2) + 3] = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sV[tok][d0 + i] = 0u;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_prefill_fa2_w8(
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
  int g_grp_cnt = (G + 7) / 8;
  int bx_id = (int)get_group_id(0);
  int kvh = bx_id / g_grp_cnt;
  int g_grp = bx_id - kvh * g_grp_cnt;
  int q_base_m = (int)get_group_id(1) * 32;
  int q_cnt = min(32, M - q_base_m);
  if (kvh >= n_kv || q_cnt <= 0) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int m_grp = sg & 3;
  int h_loc = sg >> 2;
  int gh = g_grp * 8 + h_loc;
  int qh = kvh * G + gh;
  int active_sg = (gh < G) && ((m_grp * 8) < q_cnt);
  int mb = m_grp * 8;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  float scale = rsqrt(128.0f) * ZE_LOG2E;

  __local uint __attribute__((aligned(16))) sK[32][65];
  __local ushort __attribute__((aligned(16))) sV[32][132];
  __local float s_rm[32][8];
  __local float s_rl[32][8];
  __local float* rm_s = s_rm[sg];
  __local float* rl_s = s_rl[sg];
  if (lane < 8) { rm_s[lane] = -1e30f; rl_s[lane] = 0.0f; }

  short8 q_reg[8];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int kc = (ks << 4) + lane;
    ushort qv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int rm = mb + r;
      qv[r] = (active_sg && rm < q_cnt)
          ? ze_f32_to_f16(qkvg[(size_t)(q_base_m + rm) * (size_t)stride + (size_t)qh * 128u + (size_t)kc] * scale)
          : (ushort)0u;
    }
    q_reg[ks] = as_short8((ushort8)(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7]));
  }

  int t_end_max = pos0 + q_base_m + q_cnt;
  int t_start_min = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window)
                        ? (pos0 + q_base_m + 1 - swa_window) : 0;
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
  float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int t = t_start_min; t < t_end_max; t += 32) {
    int cnt = min(32, t_end_max - t);
    ze_fa2_load_kv_fp16_32_bx512(k_cache, v_cache, t, cnt, kvdim, kvh, swa_ring_cap, tid, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active_sg) {
      int c0 = min(16, cnt);
      ze_fa2_w8_dpas_step16(q_reg, &sK[0], &sV[0], mb, lane, t, c0, q_cnt,
                            pos0 + q_base_m + mb, swa_window, rm_s, rl_s,
                            &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
      if (cnt > 16) {
        ze_fa2_w8_dpas_step16(q_reg, &sK[16], &sV[16], mb, lane, t + 16, cnt - 16, q_cnt,
                              pos0 + q_base_m + mb, swa_window, rm_s, rl_s,
                              &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (!active_sg) return;
  float8 oa[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float a[8] = {oa[nt].s0, oa[nt].s1, oa[nt].s2, oa[nt].s3,
                  oa[nt].s4, oa[nt].s5, oa[nt].s6, oa[nt].s7};
    int col = (nt << 4) + lane;
    for (int r = 0; r < 8 && (mb + r) < q_cnt; ++r) {
      int m_idx = q_base_m + mb + r;
      float l_m = rl_s[r];
      float inv = (l_m > 0.0f) ? (1.0f / l_m) : 0.0f;
      size_t ob = (size_t)m_idx * (size_t)qdim + (size_t)qh * 128u + (size_t)col;
      float g = qkvg[(size_t)m_idx * (size_t)stride + (size_t)qdim + (size_t)qh * 128u + (size_t)col];
      float val = (a[r] * inv) * ze_sigmoid(g);
      if (out_f32) out_f32[ob] = val;
      if (out_f16) out_f16[ob] = ze_f32_to_f16(val);
      if (out_bf16) out_bf16[ob] = ze_f32_to_bf16_rn(val);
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

inline void ze_gqa16_tree_tail_tq_accum(
    __global const uchar* kc,
    __global const uchar* vc,
    __global const int* dev_rope_pos,
    int base_p, int q_pos, int M, uint mask_m,
    int swa_window, int swa_ring_cap, int tq4_row_bytes,
    int n_kv, int kvh, int tid, int lane,
    int is_bidir, int is_k_tq8,
    int has0, int has1,
    const short q0h[8], const short q1h[8],
    float* m0, float* l0, float* m1, float* l1, float2 o[8],
    __local uint sK[16][65], __local ushort sV[16][132]) {
  for (int j0 = 0; j0 < M; j0 += 16) {
    int cnt = min(16, M - j0);
    ze_fa2_load_kv_tq_bx(kc, vc, base_p + j0, cnt, tq4_row_bytes, n_kv, kvh,
                         swa_ring_cap, tid, 128, is_k_tq8, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    int t_ok = 0;
    for (int jj = 0; jj < cnt; ++jj) {
      int j = j0 + jj;
      int k_pos = dev_rope_pos ? dev_rope_pos[j] : (base_p + j);
      int ok = ((is_bidir != 0) || (j < 32 && (((mask_m >> (uint)j) & 1u) != 0u))) &&
               (swa_window <= 0 || k_pos > q_pos - swa_window);
      if (ok) t_ok |= (1 << jj);
    }
    ze_gqa16_dpas2_tile_accum(sK, sV, cnt, t_ok, lane, has0, has1, q0h, q1h, m0, l0, m1, l1, o);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

inline void ze_gqa16_tree_attn_gate_tq_impl(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int is_bidir,
    int is_k_tq8, int salt_layer,
    __local uint sK[16][65], __local ushort sV[16][132]) {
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
  short q0h[8], q1h[8];
  ze_gqa16_load_q2_dpas(q_ptr, gh0, gh1, has0, has1, lane, scale, q0h, q1h);
  float2 o[8];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt] = (float2)(0.0f);
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  for (int t = t_start; t < prefix_end; t += 16) {
    int cnt = min(16, prefix_end - t);
    ze_fa2_load_kv_tq_bx(kc, vc, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 128, is_k_tq8, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_dpas2_tile_accum(sK, sV, cnt, (1 << cnt) - 1, lane, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tree_or_bidir) {
    ze_gqa16_tree_tail_tq_accum(
        kc, vc, dev_rope_pos, base_p, q_pos, M, mask_m,
        swa_window, swa_ring_cap, tq4_row_bytes, n_kv, kvh, tid, lane,
        is_bidir, is_k_tq8, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o, sK, sV);
  }
  uint salt = ze_fwht_kv_salt(salt_layer, kvh);
  __global float* om = out_f32 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u;
  __global ushort* of = out_f16 ? (out_f16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  __global ushort* ob = out_bf16 ? (out_bf16 + (size_t)m * (size_t)qdim + (size_t)q_base * 128u) : 0;
  ze_gqa16_dpas2_store_gate_tq(o, has0, has1, gh0, gh1, l0, l1, sg, lane, salt, (__local float*)sK, g_ptr, om, of, ob);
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int is_bidir, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_tree_attn_gate_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask,
      out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, is_bidir,
      0, salt_layer, sK, sV);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_tree_attn_gate_tq8k(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int is_bidir, int salt_layer) {
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_tree_attn_gate_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask,
      out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, is_bidir,
      1, salt_layer, sK, sV);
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

inline void ze_gqa16_flash_split_tree_tq_impl(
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
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int n_splits, int is_bidir,
    int is_k_tq8, __local uint sK[16][65], __local ushort sV[16][132]) {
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
  short q0h[8], q1h[8];
  ze_gqa16_load_q2_dpas(q_ptr, gh0, gh1, has0, has1, lane, scale, q0h, q1h);
  float2 o[8];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt] = (float2)(0.0f);
  float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
  for (int t = t_start + s_lo; t < t_start + s_hi; t += 16) {
    int cnt = min(16, (t_start + s_hi) - t);
    ze_fa2_load_kv_tq_bx(kc, vc, t, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, 128, is_k_tq8, sK, sV);
    barrier(CLK_LOCAL_MEM_FENCE);
    ze_gqa16_dpas2_tile_accum(sK, sV, cnt, (1 << cnt) - 1, lane, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (do_tree) {
    ze_gqa16_tree_tail_tq_accum(
        kc, vc, dev_rope_pos, base_p, q_pos, M, mask_m,
        swa_window, swa_ring_cap, tq4_row_bytes, n_kv, kvh, tid, lane,
        is_bidir, is_k_tq8, has0, has1, q0h, q1h, &m0, &l0, &m1, &l1, o, sK, sV);
  }
  ze_gqa16_dpas2_store_split(o, has0, has1, gh0, gh1, m0, l0, m1, l1, m, n_heads, q_base, n_splits, split_id, lane, o_part, m_part, l_part);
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
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_flash_split_tree_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_n_splits_ptr,
      o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, n_splits, is_bidir,
      0, sK, sV);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_gqa16_flash_split_tree_tq8k(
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
  __local uint __attribute__((aligned(16))) sK[16][65];
  __local ushort __attribute__((aligned(16))) sV[16][132];
  ze_gqa16_flash_split_tree_tq_impl(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_n_splits_ptr,
      o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, n_splits, is_bidir,
      1, sK, sV);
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

inline void ze_kv_tree_compact_f16_impl(
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap,
    int max_keep, __local ushort* sK, __local ushort* sV) {
  int kvh = (int)get_group_id(0);
  int lyr = (int)get_group_id(1);
  int d = (int)get_local_id(0);
  if (kvh >= n_kv || lyr >= n_layers || d >= head_dim || head_dim > 128) return;
  int bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  int kp = min(max_keep, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  int rc = layer_ring_caps ? layer_ring_caps[lyr] : swa_ring_cap;
  __global ushort* kc = layer_k_ptrs ? (__global ushort*)layer_k_ptrs[lyr] : k_cache_single;
  __global ushort* vc = layer_v_ptrs ? (__global ushort*)layer_v_ptrs[lyr] : v_cache_single;
  int kvdim = n_kv * head_dim;
  size_t kh_off = (size_t)kvh * (size_t)head_dim + (size_t)d;
  for (int i = 0; i < kp; ++i) {
    int src_pos = bp + accepted_path[i];
    int src_slot = (rc > 0) ? (src_pos % rc) : src_pos;
    sK[(i << 7) + d] = kc[(size_t)src_slot * (size_t)kvdim + kh_off];
    sV[(i << 7) + d] = vc[(size_t)src_slot * (size_t)kvdim + kh_off];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = 0; i < kp; ++i) {
    int dst_pos = bp + i;
    int dst_slot = (rc > 0) ? (dst_pos % rc) : dst_pos;
    kc[(size_t)dst_slot * (size_t)kvdim + kh_off] = sK[(i << 7) + d];
    vc[(size_t)dst_slot * (size_t)kvdim + kh_off] = sV[(i << 7) + d];
  }
}

inline void ze_kv_tree_compact_tq4_impl(
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap,
    int tq4_row_bytes, int max_keep,
    __local ushort* sK_pay, __local ushort* sV_pay,
    __local ushort* sK_sc, __local ushort* sV_sc) {
  int kvh = (int)get_group_id(0);
  int lyr = (int)get_group_id(1);
  int tid = (int)get_local_id(0);
  if (kvh >= n_kv || lyr >= n_layers || head_dim != 128) return;
  int bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  int kp = min(max_keep, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  int rc = layer_ring_caps ? layer_ring_caps[lyr] : swa_ring_cap;
  __global uchar* kc = layer_k_ptrs ? (__global uchar*)layer_k_ptrs[lyr] : k_cache_single;
  __global uchar* vc = layer_v_ptrs ? (__global uchar*)layer_v_ptrs[lyr] : v_cache_single;
  size_t pay_off = (size_t)kvh * 64u;
  size_t sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  for (int i = 0; i < kp; ++i) {
    int src_pos = bp + accepted_path[i];
    int src_slot = (rc > 0) ? (src_pos % rc) : src_pos;
    size_t row_off = (size_t)src_slot * (size_t)tq4_row_bytes;
    if (tid < 32) {
      sK_pay[(i << 5) + tid] = ((__global const ushort*)(kc + row_off + pay_off))[tid];
      sV_pay[(i << 5) + tid] = ((__global const ushort*)(vc + row_off + pay_off))[tid];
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
      ((__global ushort*)(kc + row_off + pay_off))[tid] = sK_pay[(i << 5) + tid];
      ((__global ushort*)(vc + row_off + pay_off))[tid] = sV_pay[(i << 5) + tid];
    } else if (tid == 32) {
      *((__global ushort*)(kc + row_off + sc_off)) = sK_sc[i];
      *((__global ushort*)(vc + row_off + sc_off)) = sV_sc[i];
    }
  }
}

inline void ze_copy_row_vec(
    __global uchar* d, __global const uchar* s, int row_bytes, int lane16) {
  if ((((ulong)d | (ulong)s | (ulong)row_bytes) & 15ul) == 0ul) {
    int n_u4 = row_bytes >> 4;
    __global uint4* d4 = (__global uint4*)d;
    __global const uint4* s4 = (__global const uint4*)s;
    for (int i = lane16; i < n_u4; i += 16) d4[i] = s4[i];
  } else if ((((ulong)d | (ulong)s | (ulong)row_bytes) & 3ul) == 0ul) {
    int n_u1 = row_bytes >> 2;
    __global uint* d1 = (__global uint*)d;
    __global const uint* s1 = (__global const uint*)s;
    for (int i = lane16; i < n_u1; i += 16) d1[i] = s1[i];
  } else {
    for (int b = lane16; b < row_bytes; b += 16) d[b] = s[b];
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_clone_2d(
    __global uchar* dst,
    __global const uchar* src,
    ulong dst_layer_stride,
    ulong src_layer_stride,
    int row_bytes,
    int n_layers,
    int n_rows) {
  int tid = (int)get_local_id(0);
  int local_r = tid >> 4;
  int lane16 = tid & 15;
  int r = (int)get_group_id(0) * 16 + local_r;
  int l = (int)get_group_id(1);
  if (r >= n_rows || l >= n_layers || row_bytes <= 0) return;
  __global uchar* d = dst + (ulong)l * dst_layer_stride + (ulong)r * (ulong)row_bytes;
  __global const uchar* s = src + (ulong)l * src_layer_stride + (ulong)r * (ulong)row_bytes;
  ze_copy_row_vec(d, s, row_bytes, lane16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_clone_ring(
    __global uchar* dst,
    __global const uchar* src,
    ulong dst_layer_stride,
    ulong src_layer_stride,
    int row_bytes,
    int n_layers,
    int pos_start,
    int n_rows,
    int dst_ring_cap,
    int src_ring_cap) {
  int tid = (int)get_local_id(0);
  int local_r = tid >> 4;
  int lane16 = tid & 15;
  int i_row = (int)get_group_id(0) * 16 + local_r;
  int l = (int)get_group_id(1);
  if (i_row >= n_rows || l >= n_layers || row_bytes <= 0) return;
  int pos = pos_start + i_row;
  int dst_r = (dst_ring_cap > 0) ? (pos % dst_ring_cap) : i_row;
  int src_r = (src_ring_cap > 0) ? (pos % src_ring_cap) : i_row;
  __global uchar* d = dst + (ulong)l * dst_layer_stride + (ulong)dst_r * (ulong)row_bytes;
  __global const uchar* s = src + (ulong)l * src_layer_stride + (ulong)src_r * (ulong)row_bytes;
  ze_copy_row_vec(d, s, row_bytes, lane16);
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
  __local ushort sK[32 * 128];
  __local ushort sV[32 * 128];
  ze_kv_tree_compact_f16_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, 32, sK, sV);
}

inline void ze_kv_tree_compact_tq8k_impl(
    __global uchar* k_cache_single,
    __global uchar* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap,
    int tq4_row_bytes, int max_keep,
    __local ushort* sK_pay, __local ushort* sV_pay,
    __local ushort* sK_sc, __local ushort* sV_sc) {
  int kvh = (int)get_group_id(0);
  int lyr = (int)get_group_id(1);
  int tid = (int)get_local_id(0);
  if (kvh >= n_kv || lyr >= n_layers || head_dim != 128) return;
  int bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  int kp = min(max_keep, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  int rc = layer_ring_caps ? layer_ring_caps[lyr] : swa_ring_cap;
  int k_row_bytes = ze_tq8_row_bytes(n_kv);
  __global uchar* kc = layer_k_ptrs ? (__global uchar*)layer_k_ptrs[lyr] : k_cache_single;
  __global uchar* vc = layer_v_ptrs ? (__global uchar*)layer_v_ptrs[lyr] : v_cache_single;
  size_t k_pay_off = (size_t)kvh * 128u;
  size_t v_pay_off = (size_t)kvh * 64u;
  size_t k_sc_off = (size_t)n_kv * 128u + (size_t)kvh * 2u;
  size_t v_sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  for (int i = 0; i < kp; ++i) {
    int src_pos = bp + accepted_path[i];
    int src_slot = (rc > 0) ? (src_pos % rc) : src_pos;
    size_t k_row_off = (size_t)src_slot * (size_t)k_row_bytes;
    size_t v_row_off = (size_t)src_slot * (size_t)tq4_row_bytes;
    sK_pay[(i << 6) + tid] = ((__global const ushort*)(kc + k_row_off + k_pay_off))[tid];
    if (tid < 32) {
      sV_pay[(i << 5) + tid] = ((__global const ushort*)(vc + v_row_off + v_pay_off))[tid];
    } else if (tid == 32) {
      sK_sc[i] = *((__global const ushort*)(kc + k_row_off + k_sc_off));
      sV_sc[i] = *((__global const ushort*)(vc + v_row_off + v_sc_off));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = 0; i < kp; ++i) {
    int dst_pos = bp + i;
    int dst_slot = (rc > 0) ? (dst_pos % rc) : dst_pos;
    size_t k_row_off = (size_t)dst_slot * (size_t)k_row_bytes;
    size_t v_row_off = (size_t)dst_slot * (size_t)tq4_row_bytes;
    ((__global ushort*)(kc + k_row_off + k_pay_off))[tid] = sK_pay[(i << 6) + tid];
    if (tid < 32) {
      ((__global ushort*)(vc + v_row_off + v_pay_off))[tid] = sV_pay[(i << 5) + tid];
    } else if (tid == 32) {
      *((__global ushort*)(kc + k_row_off + k_sc_off)) = sK_sc[i];
      *((__global ushort*)(vc + v_row_off + v_sc_off)) = sV_sc[i];
    }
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
  __local ushort sK_pay[32 * 32];
  __local ushort sV_pay[32 * 32];
  __local ushort sK_sc[32];
  __local ushort sV_sc[32];
  ze_kv_tree_compact_tq4_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, 32, sK_pay, sV_pay, sK_sc, sV_sc);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact_tq8k(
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
  __local ushort sK_pay[32 * 64];
  __local ushort sV_pay[32 * 32];
  __local ushort sK_sc[32];
  __local ushort sV_sc[32];
  ze_kv_tree_compact_tq8k_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, 32, sK_pay, sV_pay, sK_sc, sV_sc);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact64(
    __global ushort* k_cache_single,
    __global ushort* v_cache_single,
    __global const ulong* layer_k_ptrs,
    __global const ulong* layer_v_ptrs,
    __global const int* layer_ring_caps,
    __global const int* accepted_path,
    __global const int* dev_base_pos,
    __global const int* dev_keep,
    int base_pos, int keep, int n_layers, int n_kv, int head_dim, int swa_ring_cap) {
  __local ushort sK[64 * 128];
  __local ushort sV[64 * 128];
  ze_kv_tree_compact_f16_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, 64, sK, sV);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact64_tq4(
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
  __local ushort sK_pay[64 * 32];
  __local ushort sV_pay[64 * 32];
  __local ushort sK_sc[64];
  __local ushort sV_sc[64];
  ze_kv_tree_compact_tq4_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, 64, sK_pay, sV_pay, sK_sc, sV_sc);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_kv_tree_compact64_tq8k(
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
  __local ushort sK_pay[64 * 64];
  __local ushort sV_pay[64 * 32];
  __local ushort sK_sc[64];
  __local ushort sV_sc[64];
  ze_kv_tree_compact_tq8k_impl(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, 64, sK_pay, sV_pay, sK_sc, sV_sc);
}

// ---------------------------------------------------------------------------
// 7. Shared-KV 64-Node Tree Attention (FP16 & TQ4/TQ8K, optional Split-K)
//    - w8: Grid (n_kv, ceil(M/wg_stride), n_splits), Block 256 (16 sg: 8 Q rows x 2 head-halves)
//    - w4: Grid (n_kv, ceil(M/wg_stride), n_splits), Block 128 (8 sg: 4 Q rows x 2 head-halves)
//    Q*scale and online-softmax (rm, rl) live in subgroup registers (zero sQ SLM,
//    zero per-tile softmax barriers!), cutting SLM to 8.2 KiB (sK+sV overlaid with
//    epilogue sO) for 2x-4x higher Xe2 WG occupancy and zero idle subgroups at V_b<=4.
// ---------------------------------------------------------------------------

typedef struct {
  uint4 sK4[16][17];
  uint4 sVt4[128][3];
} ZeTreeKvTile;

typedef union {
  ZeTreeKvTile kv[2];
  float sO[16][128];
} ZeTreeSharedSlm;

// Wide form: two buffers of two tiles, so a step covers 32 tokens; up to 32 subgroups (16 Q rows).
typedef union {
  ZeTreeKvTile kv[4];
  float sO[32][128];
} ZeTreeWideSlm;

typedef struct {
  uint2 kv[4];
  uint2 vv[4];
} ZeTreeFp16Raw;

typedef struct {
  uint2 kw[2];
  uint vp[2];
  ushort ksc[2];
  ushort vsc[2];
} ZeTreeTqRaw;

inline void ze_tree_prefetch_kv_fp16_bx(
    __global const ushort* kc,
    __global const ushort* vc,
    int t_base, int cnt, int kvdim, int kvh, int swa_ring_cap, int tid, int n_thr,
    ZeTreeFp16Raw* raw) {
  // 16 tokens x 128 half = 512 uint2 -> 4 uint2/thr @ bx=128, 2 uint2/thr @ bx=256.
  int n_it = (n_thr == 128) ? 4 : 2;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it < n_it) {
      int idx = tid + it * n_thr;
      int tok = idx >> 5;
      int u2 = idx & 31;
      if (tok < cnt) {
        int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
        size_t off = (size_t)st * (size_t)kvdim + (size_t)kvh * 128u + (size_t)(u2 << 2);
        raw->kv[it] = *((__global const uint2*)(kc + off));
        raw->vv[it] = *((__global const uint2*)(vc + off));
      } else {
        raw->kv[it] = (uint2)(0u);
        raw->vv[it] = (uint2)(0u);
      }
    }
  }
}

inline void ze_tree_store_kv_fp16_bx(
    int tid, int n_thr, const ZeTreeFp16Raw* raw, __local ZeTreeKvTile* dst) {
  int n_it = (n_thr == 128) ? 4 : 2;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it < n_it) {
      int idx = tid + it * n_thr;
      int tok = idx >> 5;
      int u2 = idx & 31;
      uint2 kv = raw->kv[it];
      uint2 vv = raw->vv[it];
      ((__local uint2*)&dst->sK4[tok][u2 >> 1])[u2 & 1] = kv;
      int d0 = u2 << 2;
      ((__local ushort*)&dst->sVt4[d0 + 0][0])[tok] = (ushort)(vv.x & 0xFFFFu);
      ((__local ushort*)&dst->sVt4[d0 + 1][0])[tok] = (ushort)(vv.x >> 16u);
      ((__local ushort*)&dst->sVt4[d0 + 2][0])[tok] = (ushort)(vv.y & 0xFFFFu);
      ((__local ushort*)&dst->sVt4[d0 + 3][0])[tok] = (ushort)(vv.y >> 16u);
    }
  }
}

inline void ze_tree_prefetch_kv_tq_bx(
    __global const uchar* kc,
    __global const uchar* vc,
    int t_base, int cnt, int tq4_row_bytes, int n_kv, int kvh, int swa_ring_cap,
    int tid, int n_thr, int is_k_tq8, ZeTreeTqRaw* raw) {
  // 16 tokens x 16 u-lanes = 256 -> 2 adjacent tokens/thr @ bx=128 (tok = 2*sg, 2*sg+1),
  // 1 token/thr @ bx=256 (tok = sg). tok is subgroup-uniform -> uniform sub_group_broadcast!
  int k_row_bytes = is_k_tq8 ? ze_tq8_row_bytes(n_kv) : tq4_row_bytes;
  size_t v_sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;
  size_t k_sc_off = (size_t)n_kv * 128u + (size_t)kvh * 2u;
  int sg = tid >> 4;
  int u = tid & 15;
  int n_it = (n_thr == 128) ? 2 : 1;
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it < n_it) {
      int tok = (n_thr == 128) ? ((sg << 1) + it) : sg;
      if (tok < cnt) {
        int st = (swa_ring_cap > 0) ? ((t_base + tok) % swa_ring_cap) : (t_base + tok);
        __global const uchar* krow = kc + (size_t)st * (size_t)k_row_bytes;
        __global const uchar* vrow = vc + (size_t)st * (size_t)tq4_row_bytes;
        ushort vsc_u = (u == 0) ? *((__global const ushort*)(vrow + v_sc_off)) : 0u;
        raw->vsc[it] = sub_group_broadcast(vsc_u, 0);
        raw->vp[it] = ((__global const uint*)(vrow + (size_t)kvh * 64u))[u];
        if (is_k_tq8) {
          ushort ksc_u = (u == 0) ? *((__global const ushort*)(krow + k_sc_off)) : 0u;
          raw->ksc[it] = sub_group_broadcast(ksc_u, 0);
          raw->kw[it] = ((__global const uint2*)(krow + (size_t)kvh * 128u))[u];
        } else {
          ushort ksc_u = (u == 0) ? *((__global const ushort*)(krow + v_sc_off)) : 0u;
          raw->ksc[it] = sub_group_broadcast(ksc_u, 0);
          raw->kw[it] = (uint2)(((__global const uint*)(krow + (size_t)kvh * 64u))[u], 0u);
        }
      } else {
        raw->kw[it] = (uint2)(0u);
        raw->vp[it] = 0u;
        raw->ksc[it] = 0u;
        raw->vsc[it] = 0u;
      }
    }
  }
}

inline void ze_tree_dequant_kv_tq_bx(
    int cnt, int tid, int n_thr, int is_k_tq8, ushort c_lut_h,
    const ZeTreeTqRaw* raw, __local ZeTreeKvTile* dst) {
  int sg = tid >> 4;
  int u = tid & 15;
  int d0 = u << 3;
  if (n_thr == 128) {
    // Adjacent tokens (2*sg, 2*sg+1): pack pairs into 8 aligned 32-bit sVt stores (2x fewer SLM writes!).
    int tok0 = sg << 1;
    int tok1 = tok0 + 1;
    int ok0 = (tok0 < cnt);
    int ok1 = (tok1 < cnt);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int tok = tok0 + it;
      if (tok < cnt) {
        half ksc = as_half(raw->ksc[it]);
        if (is_k_tq8) {
          uint2 kw = raw->kw[it];
          uint2 kp0 = as_uint2(convert_half4(as_char4(kw.x)) * ksc);
          uint2 kp1 = as_uint2(convert_half4(as_char4(kw.y)) * ksc);
          dst->sK4[tok][u] = (uint4)(kp0.x, kp0.y, kp1.x, kp1.y);
        } else {
          uint kp = raw->kw[it].x;
          uint kw_out[4];
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint sh = (uint)(i << 3);
            ushort k0 = as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (kp >> sh) & 15u)) * ksc);
            ushort k1 = as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (kp >> (sh + 4u)) & 15u)) * ksc);
            kw_out[i] = (uint)k0 | ((uint)k1 << 16u);
          }
          dst->sK4[tok][u] = (uint4)(kw_out[0], kw_out[1], kw_out[2], kw_out[3]);
        }
      } else {
        dst->sK4[tok][u] = (uint4)(0u);
      }
    }
    half vsc0 = ok0 ? as_half(raw->vsc[0]) : (half)0.0f;
    half vsc1 = ok1 ? as_half(raw->vsc[1]) : (half)0.0f;
    uint vp0 = ok0 ? raw->vp[0] : 0u;
    uint vp1 = ok1 ? raw->vp[1] : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint sh_v = (uint)(i << 3);
      ushort a0 = ok0 ? as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp0 >> sh_v) & 15u)) * vsc0) : 0u;
      ushort b0 = ok1 ? as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp1 >> sh_v) & 15u)) * vsc1) : 0u;
      ((__local uint*)&dst->sVt4[d0 + (i << 1) + 0][0])[sg] = (uint)a0 | ((uint)b0 << 16u);
      ushort a1 = ok0 ? as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp0 >> (sh_v + 4u)) & 15u)) * vsc0) : 0u;
      ushort b1 = ok1 ? as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp1 >> (sh_v + 4u)) & 15u)) * vsc1) : 0u;
      ((__local uint*)&dst->sVt4[d0 + (i << 1) + 1][0])[sg] = (uint)a1 | ((uint)b1 << 16u);
    }
    return;
  }
  int tok = sg;
  if (tok < cnt) {
    half vsc = as_half(raw->vsc[0]);
    half ksc = as_half(raw->ksc[0]);
    uint vp = raw->vp[0];
    if (is_k_tq8) {
      uint2 kw = raw->kw[0];
      uint2 kp0 = as_uint2(convert_half4(as_char4(kw.x)) * ksc);
      uint2 kp1 = as_uint2(convert_half4(as_char4(kw.y)) * ksc);
      dst->sK4[tok][u] = (uint4)(kp0.x, kp0.y, kp1.x, kp1.y);
    } else {
      uint kp = raw->kw[0].x;
      uint kw_out[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint sh = (uint)(i << 3);
        ushort k0 = as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (kp >> sh) & 15u)) * ksc);
        ushort k1 = as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (kp >> (sh + 4u)) & 15u)) * ksc);
        kw_out[i] = (uint)k0 | ((uint)k1 << 16u);
      }
      dst->sK4[tok][u] = (uint4)(kw_out[0], kw_out[1], kw_out[2], kw_out[3]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint sh_v = (uint)(i << 3);
      ((__local ushort*)&dst->sVt4[d0 + (i << 1) + 0][0])[tok] =
          as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp >> sh_v) & 15u)) * vsc);
      ((__local ushort*)&dst->sVt4[d0 + (i << 1) + 1][0])[tok] =
          as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (vp >> (sh_v + 4u)) & 15u)) * vsc);
    }
  } else {
    dst->sK4[tok][u] = (uint4)(0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      ((__local ushort*)&dst->sVt4[d0 + (i << 1) + 0][0])[tok] = 0u;
      ((__local ushort*)&dst->sVt4[d0 + (i << 1) + 1][0])[tok] = 0u;
    }
  }
}

#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable

// Where a key pair (two columns, one token) and a value (one column, one token) go in the operand blocks.
inline int fa3_k_at(int tok, int pair) { return ((((tok >> 4) << 3) + (pair >> 3)) * 8 + (pair & 7)) * 16 + (tok & 15); }
inline int fa3_v_at(int tok, int col) { return (((((tok >> 4) << 3) + (col >> 4)) * 8 + ((tok & 15) >> 1)) * 16 + (col & 15)) * 2 + (tok & 1); }
#define FA3_B(P, I) as_int8(intel_sub_group_block_read8((__local const uint*)(P) + (I) * 128))

// Writing's tiles as the multiplier's own operands: 1024 words of keys, then 1024 of values, for every 16 tokens. One token a
// subgroup, read whole with block loads: a word of the row, and the columns it holds, belong to the lane it lands in. The
// numbers are the half floats ze_tree_dequant_kv_tq_bx makes (a byte times a half float is exact in 24 bits, so one rounding).
#define ZE_TREE_BLK_WORDS 2048
typedef struct { uint4 k, v; float ksc; half vsc; } ZeTreeRow;
inline ZeTreeRow ze_tree_fetch_row(__global const uchar* kc, __global const uchar* vc, int is_tq4, int st, int have, int k_row_b, int v_row_b, int n_kv, int kvh) {
  ZeTreeRow r;
  r.k = (uint4)(0u); r.v = (uint4)(0u); r.ksc = 0.0f; r.vsc = 0.0h;
  if (have) {
    __global const uchar* krow = kc + (uint)(st * k_row_b);
    __global const uchar* vrow = vc + (uint)(st * v_row_b);
    if (is_tq4) {
      r.k.lo = intel_sub_group_block_read2((__global const uint*)(krow + (uint)(kvh * 128)));
      r.v.x = intel_sub_group_block_read((__global const uint*)(vrow + (uint)(kvh * 64)));
      r.ksc = ze_f16_to_f32(*((__global const ushort*)(krow + (uint)(n_kv * 128 + kvh * 2))));
      r.vsc = as_half(*((__global const ushort*)(vrow + (uint)(n_kv * 64 + kvh * 2))));
    } else {
      r.k = intel_sub_group_block_read4((__global const uint*)(krow + (uint)(kvh * 256)));
      r.v = intel_sub_group_block_read4((__global const uint*)(vrow + (uint)(kvh * 256)));
    }
  }
  return r;
}
inline uint ze_tree_key_pair(uint w, float ksc) {
  char4 c = as_char4(w);
  return (uint)ze_f32_to_f16((float)c.x * ksc) | ((uint)ze_f32_to_f16((float)c.y * ksc) << 16u);
}
inline void ze_tree_place_row(int is_tq4, int tok, int u, ushort c_lut_h, const ZeTreeRow* r, __local uint* bk) {
  __local ushort* bv = (__local ushort*)(bk + 1024);
  if (is_tq4) {
    bk[fa3_k_at(tok, (u << 1) + 0)] = ze_tree_key_pair(r->k.x, r->ksc);
    bk[fa3_k_at(tok, (u << 1) + 1)] = ze_tree_key_pair(r->k.x >> 16, r->ksc);
    bk[fa3_k_at(tok, (u << 1) + 32)] = ze_tree_key_pair(r->k.y, r->ksc);
    bk[fa3_k_at(tok, (u << 1) + 33)] = ze_tree_key_pair(r->k.y >> 16, r->ksc);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      bv[fa3_v_at(tok, (u << 3) + i)] = as_ushort(as_half(intel_sub_group_shuffle(c_lut_h, (r->v.x >> (i << 2)) & 15u)) * r->vsc);
    return;
  }
  uint kw[4] = {r->k.x, r->k.y, r->k.z, r->k.w}, vw[4] = {r->v.x, r->v.y, r->v.z, r->v.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int pair = u + (i << 4);
    bk[fa3_k_at(tok, pair)] = kw[i];
    bv[fa3_v_at(tok, pair << 1)] = (ushort)(vw[i] & 0xFFFFu);
    bv[fa3_v_at(tok, (pair << 1) + 1)] = (ushort)(vw[i] >> 16);
  }
}

inline void ze_tree_shared_dpas_tile(
    const short8 q_reg[8],
    __local const uint4 sK4[16][17],
    __local const uint4 sVt4[128][3],
    int G, int h_half, int lane,
    int cnt, int valid_row, int t_ok_mask,
    float rm[8], float rl[8],
    float8* o0, float8* o1, float8* o2, float8* o3,
    float8* o4, float8* o5, float8* o6, float8* o7) {
  if (!valid_row || t_ok_mask == 0) return;
  // 1) S[8x16] = Q_sg[8x128] @ K^T[128x16] via 8 native Xe2 XMX DPAS.f16 (2 uint4 SLM loads/DPAS!)
  float8 s = (float8)(0.0f);
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint4 b0 = sK4[lane][(ks << 1) + 0];
    uint4 b1 = sK4[lane][(ks << 1) + 1];
    int8 b = as_int8((uint8)(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w));
    s = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[ks], b, s);
  }
  // 2) 16-token online softmax, one stage for all eight heads before the next: head by head, each step waits on the last.
  //    A head whose maximum moves rescales its sums; one that lies 25 octaves under its maximum adds nothing in half floats.
  const int tok_ok = (lane < cnt) && (((t_ok_mask >> lane) & 1) != 0), h_base = h_half << 3;
  float sc[8] = {s.s0, s.s1, s.s2, s.s3, s.s4, s.s5, s.s6, s.s7}, nm[8], al[8], p[8];
  int live[8], any_nz = 0, moved = 0;
  ushort p16[8];
  #pragma unroll
  for (int h = 0; h < 8; ++h) sc[h] = (tok_ok && h_base + h < G) ? sc[h] : -1e30f;
  #pragma unroll
  for (int h = 0; h < 8; ++h) nm[h] = sub_group_reduce_max(sc[h]);
  #pragma unroll
  for (int h = 0; h < 8; ++h) {
    live[h] = !(nm[h] <= -1e29f || (rm[h] > -1e29f && nm[h] < rm[h] - 25.0f));
    any_nz |= live[h];
    nm[h] = fmax(rm[h], nm[h]);
    moved |= live[h] && (nm[h] != rm[h]);
    al[h] = 1.0f;
  }
  if (!any_nz) return;
  if (moved) {
    #pragma unroll
    for (int h = 0; h < 8; ++h) al[h] = (nm[h] == rm[h]) ? 1.0f : ((rm[h] <= -1e29f) ? 0.0f : native_exp2(rm[h] - nm[h]));
    float8 a8 = (float8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]);
    *o0 *= a8; *o1 *= a8; *o2 *= a8; *o3 *= a8; *o4 *= a8; *o5 *= a8; *o6 *= a8; *o7 *= a8;
  }
  #pragma unroll
  for (int h = 0; h < 8; ++h) p[h] = native_exp2(sc[h] - nm[h]);
  #pragma unroll
  for (int h = 0; h < 8; ++h) p[h] = (live[h] && tok_ok) ? p[h] : 0.0f;
  #pragma unroll
  for (int h = 0; h < 8; ++h) { rm[h] = nm[h]; rl[h] = fma(rl[h], al[h], sub_group_reduce_add(p[h])); p16[h] = ze_f32_to_f16(p[h]); }
  // 3) O[8x128] += P[8x16] @ V[16x128] via 8 native Xe2 XMX DPAS.f16 (2 uint4 SLM loads/DPAS!)
  short8 pa = as_short8((ushort8)(p16[0], p16[1], p16[2], p16[3], p16[4], p16[5], p16[6], p16[7]));
  #define _TREE_PV(OACC, DC)                                                                  \
    do {                                                                                      \
      uint4 _v0 = sVt4[(DC)][0];                                                              \
      uint4 _v1 = sVt4[(DC)][1];                                                              \
      int8 _bv = as_int8((uint8)(_v0.x, _v0.y, _v0.z, _v0.w, _v1.x, _v1.y, _v1.z, _v1.w));    \
      *(OACC) = intel_sub_group_f16_f16_matrix_mad_k16(pa, _bv, *(OACC));                     \
    } while (0)
  _TREE_PV(o0, lane + 0);   _TREE_PV(o1, lane + 16);
  _TREE_PV(o2, lane + 32);  _TREE_PV(o3, lane + 48);
  _TREE_PV(o4, lane + 64);  _TREE_PV(o5, lane + 80);
  _TREE_PV(o6, lane + 96);  _TREE_PV(o7, lane + 112);
  #undef _TREE_PV
}

// ze_tree_shared_dpas_tile, number for number, on operand blocks (16 heads a key head). Its eight lines are eight heads of one
// row there and eight guesses of one head in the drafter; `ok` says line by line whether this lane's token counts, unless `whole`. Whether a head's maximum moved, and
// whether a head counts at all, is one answer for the whole subgroup, so it is asked once: the maxima themselves are only
// worked out on the few steps where a score passes one.
inline void ze_tree_shared_dpas_blk(const short8 q_reg[8], __local const uint* bk, int whole, int8 ok, float8* rm, float8* rl, float8 o[8]) {
  __local const uint* bv = bk + 1024;
  float8 s = (float8)(0.0f);
  int8 a = FA3_B(bk, 0), b = FA3_B(bk, 1);
  #define _TREE_QK(I, B) s = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[I], B, s)
  _TREE_QK(0, a); a = FA3_B(bk, 2); _TREE_QK(1, b); b = FA3_B(bk, 3); _TREE_QK(2, a); a = FA3_B(bk, 4); _TREE_QK(3, b); b = FA3_B(bk, 5);
  _TREE_QK(4, a); a = FA3_B(bk, 6); _TREE_QK(5, b); b = FA3_B(bk, 7); _TREE_QK(6, a); a = FA3_B(bv, 0); _TREE_QK(7, b); b = FA3_B(bv, 1);
  #undef _TREE_QK
  if (!whole) s = select((float8)(-1e30f), s, ok);
  float8 d = s - *rm, least = *rm - 25.0f, al = (float8)(1.0f), p, sum;
  float4 d4 = fmax(d.lo, d.hi);
  float2 d2 = fmax(d4.lo, d4.hi);
  if (sub_group_any(fmax(d2.x, d2.y) > 0.0f)) {
    float8 nm = (float8)(sub_group_reduce_max(s.s0), sub_group_reduce_max(s.s1), sub_group_reduce_max(s.s2), sub_group_reduce_max(s.s3),
                         sub_group_reduce_max(s.s4), sub_group_reduce_max(s.s5), sub_group_reduce_max(s.s6), sub_group_reduce_max(s.s7));
    nm = fmax(*rm, nm);
    al = select(select(native_exp2(*rm - nm), (float8)(0.0f), *rm <= -1e29f), (float8)(1.0f), nm == *rm);
    #pragma unroll
    for (int c = 0; c < 8; ++c) o[c] *= al;
    d = s - nm;
    *rm = nm;
  }
  p = native_exp2(d);
  if (!whole) p = select((float8)(0.0f), p, ok);
  #define _TREE_LIVE(H) p.s##H = sub_group_any(s.s##H >= least.s##H) ? p.s##H : 0.0f
  _TREE_LIVE(0); _TREE_LIVE(1); _TREE_LIVE(2); _TREE_LIVE(3); _TREE_LIVE(4); _TREE_LIVE(5); _TREE_LIVE(6); _TREE_LIVE(7);
  #undef _TREE_LIVE
  sum = (float8)(sub_group_reduce_add(p.s0), sub_group_reduce_add(p.s1), sub_group_reduce_add(p.s2), sub_group_reduce_add(p.s3),
                 sub_group_reduce_add(p.s4), sub_group_reduce_add(p.s5), sub_group_reduce_add(p.s6), sub_group_reduce_add(p.s7));
  *rl = fma(*rl, al, sum);
  short8 pa = as_short8((ushort8)(ze_f32_to_f16(p.s0), ze_f32_to_f16(p.s1), ze_f32_to_f16(p.s2), ze_f32_to_f16(p.s3),
                                  ze_f32_to_f16(p.s4), ze_f32_to_f16(p.s5), ze_f32_to_f16(p.s6), ze_f32_to_f16(p.s7)));
  #define _TREE_PV(I, B) o[I] = intel_sub_group_f16_f16_matrix_mad_k16(pa, B, o[I])
  _TREE_PV(0, a); a = FA3_B(bv, 2); _TREE_PV(1, b); b = FA3_B(bv, 3); _TREE_PV(2, a); a = FA3_B(bv, 4); _TREE_PV(3, b); b = FA3_B(bv, 5);
  _TREE_PV(4, a); a = FA3_B(bv, 6); _TREE_PV(5, b); b = FA3_B(bv, 7); _TREE_PV(6, a); _TREE_PV(7, b);
  #undef _TREE_PV
}

// Same math as ze_tree_shared_dpas_tile over 32 tokens (kv[0], kv[1]): each head takes one max, one branch
// and one sum per 32 tokens instead of per 16, and the two K products run as independent chains.
inline void ze_tree_shared_dpas_wide(
    const short8 q_reg[8],
    __local const ZeTreeKvTile* kv,
    int G, int h_half, int lane, int valid_row, uint t_ok_mask,
    float rm[8], float rl[8],
    float8* o0, float8* o1, float8* o2, float8* o3,
    float8* o4, float8* o5, float8* o6, float8* o7) {
  if (!valid_row || t_ok_mask == 0u) return;
  float8 sa = (float8)(0.0f), sb = (float8)(0.0f);
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint4 a0 = kv[0].sK4[lane][(ks << 1) + 0], a1 = kv[0].sK4[lane][(ks << 1) + 1];
    uint4 b0 = kv[1].sK4[lane][(ks << 1) + 0], b1 = kv[1].sK4[lane][(ks << 1) + 1];
    sa = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[ks], as_int8((uint8)(a0, a1)), sa);
    sb = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[ks], as_int8((uint8)(b0, b1)), sb);
  }
  ushort pa16[8], pb16[8];
  const int ok_a = (int)((t_ok_mask >> lane) & 1u), ok_b = (int)((t_ok_mask >> (16 + lane)) & 1u), h_base = h_half << 3;
  float va[8] = {sa.s0, sa.s1, sa.s2, sa.s3, sa.s4, sa.s5, sa.s6, sa.s7}, vb[8] = {sb.s0, sb.s1, sb.s2, sb.s3, sb.s4, sb.s5, sb.s6, sb.s7};
  float nm[8], al[8];
  int live[8], any_nz = 0, moved = 0;
  #pragma unroll
  for (int h = 0; h < 8; ++h) { va[h] = (ok_a && h_base + h < G) ? va[h] : -1e30f; vb[h] = (ok_b && h_base + h < G) ? vb[h] : -1e30f; }
  #pragma unroll
  for (int h = 0; h < 8; ++h) nm[h] = sub_group_reduce_max(fmax(va[h], vb[h]));
  #pragma unroll
  for (int h = 0; h < 8; ++h) {
    live[h] = nm[h] > -1e29f && (rm[h] <= -1e29f || nm[h] >= rm[h] - 25.0f);
    any_nz |= live[h]; nm[h] = fmax(rm[h], nm[h]); moved |= live[h] && (nm[h] != rm[h]); al[h] = 1.0f;
  }
  if (!any_nz) return;
  if (moved) {
    #pragma unroll
    for (int h = 0; h < 8; ++h) { al[h] = (nm[h] == rm[h]) ? 1.0f : ((rm[h] <= -1e29f) ? 0.0f : native_exp2(rm[h] - nm[h])); rl[h] *= al[h]; }
    float8 a8 = (float8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]);
    *o0 *= a8; *o1 *= a8; *o2 *= a8; *o3 *= a8; *o4 *= a8; *o5 *= a8; *o6 *= a8; *o7 *= a8;
  }
  #pragma unroll
  for (int h = 0; h < 8; ++h) { va[h] = native_exp2(va[h] - nm[h]); vb[h] = native_exp2(vb[h] - nm[h]); }
  #pragma unroll
  for (int h = 0; h < 8; ++h) { va[h] = (live[h] && ok_a) ? va[h] : 0.0f; vb[h] = (live[h] && ok_b) ? vb[h] : 0.0f; }
  #pragma unroll
  for (int h = 0; h < 8; ++h) { rm[h] = nm[h]; rl[h] += sub_group_reduce_add(va[h] + vb[h]); pa16[h] = ze_f32_to_f16(va[h]); pb16[h] = ze_f32_to_f16(vb[h]); }
  short8 pa = as_short8((ushort8)(pa16[0], pa16[1], pa16[2], pa16[3], pa16[4], pa16[5], pa16[6], pa16[7]));
  short8 pb = as_short8((ushort8)(pb16[0], pb16[1], pb16[2], pb16[3], pb16[4], pb16[5], pb16[6], pb16[7]));
  #define _TREE_PV_WIDE(OACC, DC)                                                             \
    do {                                                                                      \
      *(OACC) = intel_sub_group_f16_f16_matrix_mad_k16(                                       \
          pa, as_int8((uint8)(kv[0].sVt4[(DC)][0], kv[0].sVt4[(DC)][1])), *(OACC));           \
      *(OACC) = intel_sub_group_f16_f16_matrix_mad_k16(                                       \
          pb, as_int8((uint8)(kv[1].sVt4[(DC)][0], kv[1].sVt4[(DC)][1])), *(OACC));           \
    } while (0)
  _TREE_PV_WIDE(o0, lane + 0);   _TREE_PV_WIDE(o1, lane + 16);
  _TREE_PV_WIDE(o2, lane + 32);  _TREE_PV_WIDE(o3, lane + 48);
  _TREE_PV_WIDE(o4, lane + 64);  _TREE_PV_WIDE(o5, lane + 80);
  _TREE_PV_WIDE(o6, lane + 96);  _TREE_PV_WIDE(o7, lane + 112);
  #undef _TREE_PV_WIDE
}

inline void ze_tree_shared_store_head(
    int h, int G, int h_half, int m_row, int q_base, int n_heads, int qdim,
    int n_splits, int split_id, int use_split_out, int is_tq4, int salt_layer, int kvh,
    int lane, __local float* sO_sg,
    float rm_h, float rl_h,
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    __global const float* g_ptr,
    __global float* out_f32, __global ushort* out_f16, __global ushort* out_bf16,
    __global float* o_part, __global float* m_part, __global float* l_part) {
  int gh = (h_half << 3) + h;
  if (gh >= G) return;
  if (use_split_out) {
    size_t ml = ((size_t)m_row * (size_t)n_heads + (size_t)(q_base + gh)) * (size_t)n_splits + (size_t)split_id;
    size_t ob = ml * 128u + (size_t)lane;
    o_part[ob +   0u] = v0; o_part[ob +  16u] = v1;
    o_part[ob +  32u] = v2; o_part[ob +  48u] = v3;
    o_part[ob +  64u] = v4; o_part[ob +  80u] = v5;
    o_part[ob +  96u] = v6; o_part[ob + 112u] = v7;
    if (lane == 0) { m_part[ml] = rm_h; l_part[ml] = rl_h; }
    return;
  }
  float inv = (rl_h > 0.0f) ? (1.0f / rl_h) : 0.0f;
  if (is_tq4) {
    sO_sg[  0 + lane] = v0 * inv; sO_sg[ 16 + lane] = v1 * inv;
    sO_sg[ 32 + lane] = v2 * inv; sO_sg[ 48 + lane] = v3 * inv;
    sO_sg[ 64 + lane] = v4 * inv; sO_sg[ 80 + lane] = v5 * inv;
    sO_sg[ 96 + lane] = v6 * inv; sO_sg[112 + lane] = v7 * inv;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    int d0 = lane << 3;
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = sO_sg[d0 + i];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    ze_tq4_inv_fwht128_sg16_salted(ov, lane, ze_fwht_kv_salt(salt_layer, kvh));
    size_t out_off = (size_t)m_row * (size_t)qdim + (size_t)(q_base + gh) * 128u + (size_t)d0;
    size_t g_off = (size_t)gh * 128u + (size_t)d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = ov[i] * ze_sigmoid(g_ptr[g_off + (size_t)i]);
      if (out_f32) out_f32[out_off + (size_t)i] = v;
      if (out_f16) out_f16[out_off + (size_t)i] = ze_f32_to_f16(v);
      if (out_bf16) out_bf16[out_off + (size_t)i] = ze_f32_to_bf16_rn(v);
    }
  } else {
    float vs[8] = {v0 * inv, v1 * inv, v2 * inv, v3 * inv,
                   v4 * inv, v5 * inv, v6 * inv, v7 * inv};
    size_t out_base = (size_t)m_row * (size_t)qdim + (size_t)(q_base + gh) * 128u + (size_t)lane;
    size_t g_base = (size_t)gh * 128u + (size_t)lane;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      size_t c = (size_t)(nt << 4);
      float v = vs[nt] * ze_sigmoid(g_ptr[g_base + c]);
      if (out_f32) out_f32[out_base + c] = v;
      if (out_f16) out_f16[out_base + c] = ze_f32_to_f16(v);
      if (out_bf16) out_bf16[out_base + c] = ze_f32_to_bf16_rn(v);
    }
  }
}

inline void ze_gqa16_tree_shared_impl(
    __global const float* qkvg,
    __global const uchar* k_cache_single,
    __global const uchar* v_cache_single,
    __global const ulong* slot_k_ptrs,
    __global const ulong* slot_v_ptrs,
    __global const int* dev_rope_pos,
    __global const int* dev_base_pos,
    __global const ulong* dev_ancestry_mask,
    __global const int* dev_row_base_pos,
    __global const int* dev_row_tail_off,
    __global const int* dev_row_tail_len,
    __global const int* dev_n_splits_ptr,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    __global float* o_part,
    __global float* m_part,
    __global float* l_part,
    int pos0, int M, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap,
    int is_tq4, int is_k_tq8, int tq4_row_bytes,
    int n_splits, int is_bidir, int salt_layer,
    int n_qrows, int n_thr, int wide, int blk,
    __local ZeTreeKvTile* kv, __local float (*sO)[128]) {
  if (head_dim != 128 || M <= 0) return;
  int G = n_heads / n_kv;
  if (G > 16 || (blk && G != 16)) return;
  int kvh = (int)get_group_id(0);
  int gy_tot = (int)get_num_groups(1);
  int wg_stride = (slot_k_ptrs != 0 && gy_tot > 0 && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < n_qrows)
      ? (M / gy_tot) : n_qrows;
  int wg_m = (int)get_group_id(1) * wg_stride;
  int split_id = (int)get_group_id(2);
  int active_splits = dev_n_splits_ptr ? min(n_splits, max(1, *dev_n_splits_ptr)) : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int row_loc = sg >> 1;
  int h_half = sg & 1;
  int m_row = wg_m + row_loc;
  int q_cnt = min(wg_stride, M - wg_m);
  int valid_row = (row_loc < q_cnt);
  int q_base = kvh * G;
  int use_split_out = (o_part != 0 && m_part != 0 && l_part != 0 && n_splits > 1);
  if (split_id >= active_splits) {
    if (use_split_out && valid_row && lane == 0) {
      for (int h = 0; h < 8; ++h) {
        int gh = h_half * 8 + h;
        if (gh < G) {
          size_t ml = ((size_t)m_row * (size_t)n_heads + (size_t)(q_base + gh)) * (size_t)n_splits + (size_t)split_id;
          m_part[ml] = -1e30f; l_part[ml] = 0.0f;
        }
      }
    }
    return;
  }
  int is_batched = (slot_k_ptrs != 0);
  __global const uchar* kc = is_batched ? (__global const uchar*)slot_k_ptrs[wg_m] : k_cache_single;
  __global const uchar* vc = is_batched ? (__global const uchar*)slot_v_ptrs[wg_m] : v_cache_single;
  int base_p = dev_row_base_pos ? dev_row_base_pos[wg_m] : (dev_base_pos ? (*dev_base_pos) : pos0);
  int tail_off = dev_row_tail_off ? dev_row_tail_off[wg_m] : 0;
  int tail_len = dev_row_tail_len ? dev_row_tail_len[wg_m] : M;
  int q_pos_w = dev_rope_pos ? dev_rope_pos[min(m_row, M - 1)] : (base_p + min(m_row, M - 1));
  int t_start_w = (swa_window > 0 && (q_pos_w + 1) > swa_window)
                      ? min(base_p, max(0, q_pos_w + 1 - swa_window)) : 0;
  int wg_t_start = base_p;
  for (int r = 0; r < q_cnt; ++r) {
    int qp = dev_rope_pos ? dev_rope_pos[wg_m + r] : (base_p + wg_m + r);
    int ts = (swa_window > 0 && (qp + 1) > swa_window) ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    if (ts < wg_t_start) wg_t_start = ts;
  }
  int prefix_len = max(0, base_p - wg_t_start);
  int chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  int s_lo = split_id * chunk;
  int s_hi = min(prefix_len, s_lo + chunk);
  int range_len = max(0, s_hi - s_lo);
  int do_tail = (split_id == 0 && tail_len > 0);
  if (range_len <= 0 && !do_tail) {
    if (use_split_out && valid_row && lane == 0) {
      for (int h = 0; h < 8; ++h) {
        int gh = h_half * 8 + h;
        if (gh < G) {
          size_t ml = ((size_t)m_row * (size_t)n_heads + (size_t)(q_base + gh)) * (size_t)n_splits + (size_t)split_id;
          m_part[ml] = -1e30f; l_part[ml] = 0.0f;
        }
      }
    }
    return;
  }
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int stride = 2 * qdim + 2 * kvdim;
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  __global const float* q_ptr = qkvg + (size_t)min(m_row, M - 1) * (size_t)stride + (size_t)q_base * 128u;
  __global const float* g_ptr = q_ptr + (size_t)qdim;
  ulong mask_w = (dev_ancestry_mask && valid_row) ? dev_ancestry_mask[m_row] : 0ul;

  // Hoist Q*scale ONCE into subgroup registers q_reg[8] (coalesced 64B reads, 0 SLM).
  short8 q_reg[8];
  int h0 = h_half << 3;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    if (valid_row) {
      int kc_d = (ks << 4) + lane;
      ushort q0 = (h0 + 0 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 0) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q1 = (h0 + 1 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 1) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q2 = (h0 + 2 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 2) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q3 = (h0 + 3 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 3) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q4 = (h0 + 4 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 4) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q5 = (h0 + 5 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 5) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q6 = (h0 + 6 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 6) * 128u + (size_t)kc_d] * scale) : 0u;
      ushort q7 = (h0 + 7 < G) ? ze_f32_to_f16(q_ptr[(size_t)(h0 + 7) * 128u + (size_t)kc_d] * scale) : 0u;
      q_reg[ks] = as_short8((ushort8)(q0, q1, q2, q3, q4, q5, q6, q7));
    } else {
      q_reg[ks] = (short8)(0);
    }
  }
  float rm[8], rl[8];
  #pragma unroll
  for (int h = 0; h < 8; ++h) { rm[h] = -1e30f; rl[h] = 0.0f; }

  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
  float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);

  ushort c_lut_h = is_tq4 ? ze_f32_to_f16(ze_tq4_centroid((uint)lane)) : 0u;
  // Double-buffered software-pipelined 16-token FP16 SLM tiles + Xe2 XMX DPAS.f16:
  // ONE WG barrier per 16 tokens (2x fewer barriers!) with next-tile DRAM loads overlapping DPAS.
  if (range_len > 0) {
    int t0 = wg_t_start + s_lo;
    int t_end = wg_t_start + s_hi;
    int cnt0 = min(16, t_end - t0);
    int buf = 0;
    if (blk) {
      // One token per subgroup. The next 16 tokens are on their way before these are worked on.
      __local uint* tiles = (__local uint*)kv;
      const int tok = (int)get_sub_group_id(), k_row_b = is_tq4 ? ze_tq8_row_bytes(n_kv) : kvdim * 2, v_row_b = is_tq4 ? tq4_row_bytes : kvdim * 2;
      float8 rmb = (float8)(-1e30f), rlb = (float8)(0.0f), ob[8];
      #pragma unroll
      for (int c = 0; c < 8; ++c) ob[c] = (float8)(0.0f);
      int st = t0 + tok;
      if (swa_ring_cap > 0) st %= swa_ring_cap;
      ZeTreeRow row = ze_tree_fetch_row(kc, vc, is_tq4, st, tok < cnt0, k_row_b, v_row_b, n_kv, kvh);
      __attribute__((opencl_unroll_hint(1)))
      for (int t = t0; t < t_end; t += 16, buf ^= 1) {
        int cnt = min(16, t_end - t);
        __local uint* tile = tiles + buf * ZE_TREE_BLK_WORDS;
        ze_tree_place_row(is_tq4, tok, lane, c_lut_h, &row, tile);
        intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
        st += 16;
        if (swa_ring_cap > 0 && st >= swa_ring_cap) st -= swa_ring_cap;
        if (t + 16 < t_end) row = ze_tree_fetch_row(kc, vc, is_tq4, st, t + 16 + tok < t_end, k_row_b, v_row_b, n_kv, kvh);
        intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
        int skip = clamp(t_start_w - t, 0, cnt);
        if (valid_row && skip < cnt) ze_tree_shared_dpas_blk(q_reg, tile, cnt == 16 && skip == 0, (int8)(-(lane < cnt && lane >= skip)), &rmb, &rlb, ob);
      }
      rm[0] = rmb.s0; rm[1] = rmb.s1; rm[2] = rmb.s2; rm[3] = rmb.s3; rm[4] = rmb.s4; rm[5] = rmb.s5; rm[6] = rmb.s6; rm[7] = rmb.s7;
      rl[0] = rlb.s0; rl[1] = rlb.s1; rl[2] = rlb.s2; rl[3] = rlb.s3; rl[4] = rlb.s4; rl[5] = rlb.s5; rl[6] = rlb.s6; rl[7] = rlb.s7;
      o0 = ob[0]; o1 = ob[1]; o2 = ob[2]; o3 = ob[3]; o4 = ob[4]; o5 = ob[5]; o6 = ob[6]; o7 = ob[7];
    } else if (is_tq4 && wide) {
      // 32 tokens a step: half the threads unpack each tile, with the 16-token loaders below.
      int half_thr = n_thr >> 1;
      int my_tile = tid / half_thr, tile_tid = tid % half_thr;
      ZeTreeTqRaw raw;
      #define _TREE_WIDE_CNT(T) clamp(t_end - (T) - (my_tile << 4), 0, 16)
      #define _TREE_WIDE_FETCH(T)                                                             \
        ze_tree_prefetch_kv_tq_bx(kc, vc, (T) + (my_tile << 4), _TREE_WIDE_CNT(T), tq4_row_bytes, n_kv, kvh, \
                                  swa_ring_cap, tile_tid, half_thr, is_k_tq8, &raw)
      #define _TREE_WIDE_UNPACK(T, B)                                                         \
        ze_tree_dequant_kv_tq_bx(_TREE_WIDE_CNT(T), tile_tid, half_thr, is_k_tq8, c_lut_h, &raw, &kv[((B) << 1) + my_tile])
      _TREE_WIDE_FETCH(t0);
      _TREE_WIDE_UNPACK(t0, 0);
      for (int t = t0; t < t_end; t += 32) {
        int cnt = min(32, t_end - t);
        int has_next = (t + 32 < t_end);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (has_next) _TREE_WIDE_FETCH(t + 32);
        int skip = clamp(t_start_w - t, 0, cnt);
        uint t_ok = (skip >= 32) ? 0u : ((0xFFFFFFFFu >> (32 - cnt)) & (0xFFFFFFFFu << skip));
        ze_tree_shared_dpas_wide(q_reg, &kv[buf << 1], G, h_half, lane, valid_row, t_ok, rm, rl,
                                 &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
        if (has_next) _TREE_WIDE_UNPACK(t + 32, buf ^ 1);
        buf ^= 1;
      }
      #undef _TREE_WIDE_UNPACK
      #undef _TREE_WIDE_FETCH
      #undef _TREE_WIDE_CNT
    } else if (is_tq4) {
      ZeTreeTqRaw raw;
      ze_tree_prefetch_kv_tq_bx(kc, vc, t0, cnt0, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, n_thr, is_k_tq8, &raw);
      ze_tree_dequant_kv_tq_bx(cnt0, tid, n_thr, is_k_tq8, c_lut_h, &raw, &kv[0]);
      for (int t = t0; t < t_end; t += 16) {
        int cnt = min(16, t_end - t);
        int t_next = t + 16;
        int has_next = (t_next < t_end);
        int cnt_next = has_next ? min(16, t_end - t_next) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (has_next) {
          ze_tree_prefetch_kv_tq_bx(kc, vc, t_next, cnt_next, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, n_thr, is_k_tq8, &raw);
        }
        int skip = clamp(t_start_w - t, 0, cnt);
        int t_ok = ((1 << cnt) - 1) & ~((1 << skip) - 1);
        ze_tree_shared_dpas_tile(q_reg, kv[buf].sK4, kv[buf].sVt4, G, h_half, lane, cnt, valid_row, t_ok, rm, rl,
                                 &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
        if (has_next) {
          ze_tree_dequant_kv_tq_bx(cnt_next, tid, n_thr, is_k_tq8, c_lut_h, &raw, &kv[buf ^ 1]);
        }
        buf ^= 1;
      }
    } else {
      ZeTreeFp16Raw raw;
      ze_tree_prefetch_kv_fp16_bx((__global const ushort*)kc, (__global const ushort*)vc, t0, cnt0, kvdim, kvh, swa_ring_cap, tid, n_thr, &raw);
      ze_tree_store_kv_fp16_bx(tid, n_thr, &raw, &kv[0]);
      for (int t = t0; t < t_end; t += 16) {
        int cnt = min(16, t_end - t);
        int t_next = t + 16;
        int has_next = (t_next < t_end);
        int cnt_next = has_next ? min(16, t_end - t_next) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (has_next) {
          ze_tree_prefetch_kv_fp16_bx((__global const ushort*)kc, (__global const ushort*)vc, t_next, cnt_next, kvdim, kvh, swa_ring_cap, tid, n_thr, &raw);
        }
        int skip = clamp(t_start_w - t, 0, cnt);
        int t_ok = ((1 << cnt) - 1) & ~((1 << skip) - 1);
        ze_tree_shared_dpas_tile(q_reg, kv[buf].sK4, kv[buf].sVt4, G, h_half, lane, cnt, valid_row, t_ok, rm, rl,
                                 &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
        if (has_next) {
          ze_tree_store_kv_fp16_bx(tid, n_thr, &raw, &kv[buf ^ 1]);
        }
        buf ^= 1;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (do_tail) {
    for (int j0 = 0; j0 < tail_len; j0 += 16) {
      int cnt = min(16, tail_len - j0);
      if (is_tq4) {
        ZeTreeTqRaw raw;
        const int tail_thr = (wide && n_thr > 256) ? 256 : n_thr;  // 16 tokens need at most 256 loaders
        if (tail_thr == n_thr || tid < tail_thr) {
          ze_tree_prefetch_kv_tq_bx(kc, vc, base_p + j0, cnt, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, tail_thr, is_k_tq8, &raw);
          ze_tree_dequant_kv_tq_bx(cnt, tid, tail_thr, is_k_tq8, c_lut_h, &raw, &kv[0]);
        }
      } else {
        ZeTreeFp16Raw raw;
        ze_tree_prefetch_kv_fp16_bx((__global const ushort*)kc, (__global const ushort*)vc, base_p + j0, cnt, kvdim, kvh, swa_ring_cap, tid, n_thr, &raw);
        ze_tree_store_kv_fp16_bx(tid, n_thr, &raw, &kv[0]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      int t_ok = 0;
      if (valid_row) {
        for (int j = 0; j < cnt; ++j) {
          int jj = j0 + j;
          int k_pos = dev_rope_pos ? dev_rope_pos[tail_off + jj] : (base_p + jj);
          int anc = (is_bidir != 0) || (jj < 64 && (((mask_w >> (uint)jj) & 1ul) != 0ul));
          if (anc && (swa_window <= 0 || k_pos > q_pos_w - swa_window)) t_ok |= (1 << j);
        }
      }
      ze_tree_shared_dpas_tile(q_reg, kv[0].sK4, kv[0].sVt4, G, h_half, lane, cnt, valid_row, t_ok, rm, rl,
                               &o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  if (!valid_row) return;
  __local float* sO_sg = sO[sg];
  #define _TREE_STORE_H(H)                                                                    \
    ze_tree_shared_store_head(                                                                \
        (H), G, h_half, m_row, q_base, n_heads, qdim, n_splits, split_id, use_split_out,      \
        is_tq4, salt_layer, kvh, lane, sO_sg, rm[H], rl[H],                                   \
        o0.s##H, o1.s##H, o2.s##H, o3.s##H, o4.s##H, o5.s##H, o6.s##H, o7.s##H,               \
        g_ptr, out_f32, out_f16, out_bf16, o_part, m_part, l_part)
  _TREE_STORE_H(0); _TREE_STORE_H(1); _TREE_STORE_H(2); _TREE_STORE_H(3);
  _TREE_STORE_H(4); _TREE_STORE_H(5); _TREE_STORE_H(6); _TREE_STORE_H(7);
  #undef _TREE_STORE_H
}

#define DEFINE_ZE_TREE_SHARED_F16(KNAME, N_QROWS, N_THR, BLK)                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* qkvg,                                                               \
    __global const uchar* k_cache_single,                                                     \
    __global const uchar* v_cache_single,                                                     \
    __global const ulong* slot_k_ptrs,                                                        \
    __global const ulong* slot_v_ptrs,                                                        \
    __global const int* dev_rope_pos,                                                         \
    __global const int* dev_base_pos,                                                         \
    __global const ulong* dev_ancestry_mask,                                                  \
    __global const int* dev_row_base_pos,                                                     \
    __global const int* dev_row_tail_off,                                                     \
    __global const int* dev_row_tail_len,                                                     \
    __global const int* dev_n_splits_ptr,                                                     \
    __global float* out_f32,                                                                  \
    __global ushort* out_f16,                                                                 \
    __global ushort* out_bf16,                                                                \
    __global float* o_part,                                                                   \
    __global float* m_part,                                                                   \
    __global float* l_part,                                                                   \
    int pos0, int M, int n_heads, int n_kv, int head_dim,                                     \
    int swa_window, int swa_ring_cap, int n_splits, int is_bidir) {                           \
  __local ZeTreeSharedSlm __attribute__((aligned(64))) slm;                                   \
  ze_gqa16_tree_shared_impl(                                                                  \
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,                         \
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_row_base_pos,                        \
      dev_row_tail_off, dev_row_tail_len, dev_n_splits_ptr,                                   \
      out_f32, out_f16, out_bf16, o_part, m_part, l_part,                                     \
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,                             \
      0, 0, 0, n_splits, is_bidir, -1, (N_QROWS), (N_THR), 0, (BLK), slm.kv, slm.sO);         \
}

#define DEFINE_ZE_TREE_SHARED_TQ(KNAME, IS_K_TQ8, N_QROWS, N_THR, WIDE, BLK, SLM_T)           \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* qkvg,                                                               \
    __global const uchar* k_cache_single,                                                     \
    __global const uchar* v_cache_single,                                                     \
    __global const ulong* slot_k_ptrs,                                                        \
    __global const ulong* slot_v_ptrs,                                                        \
    __global const int* dev_rope_pos,                                                         \
    __global const int* dev_base_pos,                                                         \
    __global const ulong* dev_ancestry_mask,                                                  \
    __global const int* dev_row_base_pos,                                                     \
    __global const int* dev_row_tail_off,                                                     \
    __global const int* dev_row_tail_len,                                                     \
    __global const int* dev_n_splits_ptr,                                                     \
    __global float* out_f32,                                                                  \
    __global ushort* out_f16,                                                                 \
    __global ushort* out_bf16,                                                                \
    __global float* o_part,                                                                   \
    __global float* m_part,                                                                   \
    __global float* l_part,                                                                   \
    int pos0, int M, int n_heads, int n_kv, int head_dim,                                     \
    int swa_window, int swa_ring_cap, int tq4_row_bytes, int n_splits, int is_bidir, int salt_layer) { \
  __local SLM_T __attribute__((aligned(64))) slm;                                             \
  ze_gqa16_tree_shared_impl(                                                                  \
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,                         \
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_row_base_pos,                        \
      dev_row_tail_off, dev_row_tail_len, dev_n_splits_ptr,                                   \
      out_f32, out_f16, out_bf16, o_part, m_part, l_part,                                     \
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,                             \
      1, (IS_K_TQ8), tq4_row_bytes, n_splits, is_bidir, salt_layer, (N_QROWS), (N_THR),       \
      (WIDE), (BLK), slm.kv, slm.sO);                                                         \
}

DEFINE_ZE_TREE_SHARED_F16(k_muse_gqa16_tree_shared, 8, 256, 0)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_shared_tq4, 0, 8, 256, 0, 0, ZeTreeSharedSlm)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_shared_tq8k, 1, 8, 256, 0, 0, ZeTreeSharedSlm)
DEFINE_ZE_TREE_SHARED_F16(k_muse_gqa16_tree_shared_w4, 4, 128, 0)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_shared_w4_tq4, 0, 4, 128, 0, 0, ZeTreeSharedSlm)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_shared_w4_tq8k, 1, 4, 128, 0, 0, ZeTreeSharedSlm)
// The same numbers from operand blocks: 16 block loads for every 16 tokens in place of 128 lane-by-lane ones.
DEFINE_ZE_TREE_SHARED_F16(k_muse_gqa16_tree_blk, 8, 256, 1)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_blk_tq8k, 1, 8, 256, 0, 1, ZeTreeSharedSlm)
// Long look-back: 32 tokens a step. The 16-row form reads and unpacks K/V once for 16 rows of one stream.
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_wide8_tq4, 0, 8, 256, 1, 0, ZeTreeWideSlm)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_wide8_tq8k, 1, 8, 256, 1, 0, ZeTreeWideSlm)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_wide16_tq4, 0, 16, 512, 1, 0, ZeTreeWideSlm)
DEFINE_ZE_TREE_SHARED_TQ(k_muse_gqa16_tree_wide16_tq8k, 1, 16, 512, 1, 0, ZeTreeWideSlm)


// ---------------------------------------------------------------------------
// Reading's look-back, third form: 32 rows x 8 heads a group (local 512), as the "w8" kernels above, and the same numbers in
// the same order, bit for bit. What changed is what each thread waits for:
//   - keys and values are laid out once in local memory as the multiplier's own operands (512 bytes per 16 tokens x 16
//     columns), so 16 block loads replace about 190 small ones for every 16 tokens;
//   - the next 32 tokens are fetched while these are worked on (two buffers, one split barrier);
//   - each softmax stage runs for all eight rows before the next one, so a thread has independent work;
//   - the running sums are rescaled only when a row's maximum moved.
// ---------------------------------------------------------------------------
// One token per subgroup, eight columns per lane. 8-bit keys, 4-bit values.
typedef struct { uint2 kp; uint vp; float ksc, vsc; } Fa3Tq8k;
inline Fa3Tq8k fa3_fetch_tq8k(__global const uchar* kc, __global const uchar* vc, int t_base, int cnt, int v_row_b, int n_kv, int kvh,
                              int ring, int tok, int u) {
  Fa3Tq8k r;
  r.kp = (uint2)(0u); r.vp = 0u; r.ksc = 0.0f; r.vsc = 0.0f;
  if (tok < cnt) {
    int st = (ring > 0) ? ((t_base + tok) % ring) : (t_base + tok);
    __global const uchar* krow = kc + (size_t)st * (size_t)ze_tq8_row_bytes(n_kv);
    __global const uchar* vrow = vc + (size_t)st * (size_t)v_row_b;
    r.vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + (size_t)n_kv * 64u + (size_t)kvh * 2u)));
    r.ksc = ze_f16_to_f32(*((__global const ushort*)(krow + (size_t)n_kv * 128u + (size_t)kvh * 2u)));
    r.vp = intel_sub_group_block_read((__global const uint*)(vrow + (size_t)kvh * 64u));
    r.kp = ((__global const uint2*)(krow + (size_t)kvh * 128u))[u];
  }
  return r;
}
inline void fa3_place_tq8k(Fa3Tq8k r, int tok, int u, float c_lut, __local uint* bk, __local ushort* bv) {
  uint kw[2] = {r.kp.x, r.kp.y};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint w = kw[i >> 1], sh_k = (uint)((i & 1) << 4), sh_v = (uint)(i << 3);
    int c = (u << 3) + (i << 1);
    ushort k0 = ze_f32_to_f16((float)((char)((w >> sh_k) & 0xFFu)) * r.ksc);
    ushort k1 = ze_f32_to_f16((float)((char)((w >> (sh_k + 8u)) & 0xFFu)) * r.ksc);
    bk[fa3_k_at(tok, c >> 1)] = (uint)k0 | ((uint)k1 << 16u);
    bv[fa3_v_at(tok, c)] = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (r.vp >> sh_v) & 15u) * r.vsc);
    bv[fa3_v_at(tok, c + 1)] = ze_f32_to_f16(intel_sub_group_shuffle(c_lut, (r.vp >> (sh_v + 4u)) & 15u) * r.vsc);
  }
}

// The same for half-float keys and values.
typedef struct { uint4 k, v; } Fa3Fp16;
inline Fa3Fp16 fa3_fetch_fp16(__global const ushort* kc, __global const ushort* vc, int t_base, int cnt, int unused, int n_kv, int kvh,
                              int ring, int tok, int u) {
  Fa3Fp16 r;
  r.k = (uint4)(0u); r.v = (uint4)(0u);
  if (tok < cnt) {
    int st = (ring > 0) ? ((t_base + tok) % ring) : (t_base + tok);
    size_t o = (size_t)st * (size_t)(n_kv * 128) + (size_t)kvh * 128u;
    r.k = ((__global const uint4*)(kc + o))[u];
    r.v = ((__global const uint4*)(vc + o))[u];
  }
  return r;
}
inline void fa3_place_fp16(Fa3Fp16 r, int tok, int u, float unused, __local uint* bk, __local ushort* bv) {
  uint kw[4] = {r.k.x, r.k.y, r.k.z, r.k.w}, vw[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int c = (u << 3) + (i << 1);
    bk[fa3_k_at(tok, c >> 1)] = kw[i];
    bv[fa3_v_at(tok, c)] = (ushort)(vw[i] & 0xFFFFu);
    bv[fa3_v_at(tok, c + 1)] = (ushort)(vw[i] >> 16);
  }
}

#define FA3_QK(I, B) s = intel_sub_group_f16_f16_matrix_mad_k16(q_reg[I], B, s)
// One stage for all eight rows at a time, so a thread always has independent work; a row chained on its own waits on itself.
#define FA3_PV(I, B) o[I] = intel_sub_group_f16_f16_matrix_mad_k16(pa, B, o[I])
inline void fa3_step16(const short8 q_reg[8], __local const uint* bk, __local const uint* bv, int mb, int lane, int t_base, int cnt, int q_cnt, int pos0_row, int win,
                       float rm[8], float rl[8], float8 o[8]) {
  float8 s = (float8)(0.0f); int8 a = FA3_B(bk, 0), b = FA3_B(bk, 1);
  FA3_QK(0, a); a = FA3_B(bk, 2); FA3_QK(1, b); b = FA3_B(bk, 3); FA3_QK(2, a); a = FA3_B(bk, 4); FA3_QK(3, b); b = FA3_B(bk, 5);
  FA3_QK(4, a); a = FA3_B(bk, 6); FA3_QK(5, b); b = FA3_B(bk, 7); FA3_QK(6, a); a = FA3_B(bv, 0); FA3_QK(7, b); b = FA3_B(bv, 1);
  ushort p16[8]; float sc[8] = {s.s0, s.s1, s.s2, s.s3, s.s4, s.s5, s.s6, s.s7}, nm[8], al[8], p[8]; int ok[8];
  const int whole = (cnt >= 16) && (mb + 8 <= q_cnt) && (t_base + 15 <= pos0_row) && (win <= 0 || t_base > pos0_row + 7 - win);
  if (!whole) {
    int tj = t_base + lane;
    #pragma unroll
    for (int m = 0; m < 8; ++m) { ok[m] = (lane < cnt) && (mb + m < q_cnt) && (tj <= pos0_row + m) && (win <= 0 || tj > pos0_row + m - win); sc[m] = ok[m] ? sc[m] : -1e30f; }
  }
  int moved = 0;
  #pragma unroll
  for (int m = 0; m < 8; ++m) nm[m] = sub_group_reduce_max(sc[m]);
  #pragma unroll
  for (int m = 0; m < 8; ++m) { nm[m] = fmax(rm[m], nm[m]); moved |= (nm[m] != rm[m]); al[m] = 1.0f; }
  if (moved) {  // seldom, once a walk is long: only then is anything rescaled
    #pragma unroll
    for (int m = 0; m < 8; ++m) al[m] = (rm[m] <= -1e29f) ? 0.0f : exp2(rm[m] - nm[m]);
    float8 a8 = (float8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]);
    #pragma unroll
    for (int c = 0; c < 8; ++c) o[c] *= a8;
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) p[m] = exp2(sc[m] - nm[m]);
  if (!whole) {
    #pragma unroll
    for (int m = 0; m < 8; ++m) p[m] = ok[m] ? p[m] : 0.0f;
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) { rm[m] = nm[m]; rl[m] = fma(rl[m], al[m], sub_group_reduce_add(p[m])); p16[m] = ze_f32_to_f16(p[m]); }
  short8 pa = as_short8((ushort8)(p16[0], p16[1], p16[2], p16[3], p16[4], p16[5], p16[6], p16[7]));
  FA3_PV(0, a); a = FA3_B(bv, 2); FA3_PV(1, b); b = FA3_B(bv, 3); FA3_PV(2, a); a = FA3_B(bv, 4); FA3_PV(3, b); b = FA3_B(bv, 5);
  FA3_PV(4, a); a = FA3_B(bv, 6); FA3_PV(5, b); b = FA3_B(bv, 7); FA3_PV(6, a); FA3_PV(7, b);
}

// 4-bit values were stored rotated: turn each row back, then gate it. Half-float rows are gated as they are.
#define FA3_END_TQ(R)                                                                         \
  if (mb + (R) < q_cnt) {                                                                     \
    ze_fa2_w8_store_row_tq(q_base_m + mb + (R), qh, qdim, stride, kvh, salt_layer, lane, sO, rl[R], \
                           o[0].s##R, o[1].s##R, o[2].s##R, o[3].s##R, o[4].s##R, o[5].s##R, o[6].s##R, o[7].s##R, \
                           qkvg, out_f32, out_f16, out_bf16);                                 \
  }
#define FA3_END_FP16(R)                                                                       \
  if (mb + (R) < q_cnt) {                                                                     \
    int m_idx = q_base_m + mb + (R);                                                          \
    float inv = (rl[R] > 0.0f) ? (1.0f / rl[R]) : 0.0f;                                       \
    _Pragma("unroll")                                                                         \
    for (int nt = 0; nt < 8; ++nt) {                                                          \
      size_t col = (size_t)qh * 128u + (size_t)((nt << 4) + lane), ob = (size_t)m_idx * (size_t)qdim + col; \
      float val = (o[nt].s##R * inv) * ze_sigmoid(qkvg[(size_t)m_idx * (size_t)stride + (size_t)qdim + col]); \
      if (out_f32) out_f32[ob] = val;                                                         \
      if (out_f16) out_f16[ob] = ze_f32_to_f16(val);                                          \
      if (out_bf16) out_bf16[ob] = ze_f32_to_bf16_rn(val);                                    \
    }                                                                                         \
  }

#define DEFINE_ZE_PREFILL_FA3(KNAME, CACHE_T, EXTRA_ARGS, EXTRA_DECL, RAW_T, FETCH, PLACE, END) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* qkvg, __global const CACHE_T* k_cache, __global const CACHE_T* v_cache, \
    __global float* out_f32, __global ushort* out_f16, __global ushort* out_bf16,             \
    int pos0, int M, int n_heads, int n_kv, int head_dim, int swa_window, int swa_ring_cap EXTRA_ARGS) { \
  if (head_dim != 128 || M <= 0) return;                                                      \
  EXTRA_DECL                                                                                  \
  int G = n_heads / n_kv, g_grp_cnt = (G + 7) / 8, bx_id = (int)get_group_id(0);              \
  int kvh = bx_id / g_grp_cnt, g_grp = bx_id - kvh * g_grp_cnt;                               \
  int q_base_m = (int)get_group_id(1) * 32, q_cnt = min(32, M - q_base_m);                    \
  if (kvh >= n_kv || q_cnt <= 0) return;                                                      \
  __local uint __attribute__((aligned(64))) s_k[2][2048];                                     \
  __local uint __attribute__((aligned(64))) s_v[2][2048];                                     \
  int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id();                     \
  int mb = (sg & 3) * 8, gh = g_grp * 8 + (sg >> 2), qh = kvh * G + gh;                       \
  int active_sg = (gh < G) && (mb < q_cnt), qdim = n_heads * 128, stride = 2 * qdim + 2 * (n_kv * 128); \
  float scale = rsqrt(128.0f) * ZE_LOG2E, c_lut = ze_tq4_centroid((uint)lane);                \
  float rm[8], rl[8];                                                                         \
  float8 o[8];                                                                                \
  _Pragma("unroll")                                                                           \
  for (int i = 0; i < 8; ++i) { rm[i] = -1e30f; rl[i] = 0.0f; o[i] = (float8)(0.0f); }        \
  short8 q_reg[8];                                                                            \
  _Pragma("unroll")                                                                           \
  for (int ks = 0; ks < 8; ++ks) {                                                            \
    ushort qv[8];                                                                             \
    _Pragma("unroll")                                                                         \
    for (int r = 0; r < 8; ++r) {                                                             \
      qv[r] = (active_sg && mb + r < q_cnt)                                                   \
          ? ze_f32_to_f16(qkvg[(size_t)(q_base_m + mb + r) * (size_t)stride + (size_t)qh * 128u + (size_t)((ks << 4) + lane)] * scale) \
          : (ushort)0u;                                                                       \
    }                                                                                         \
    q_reg[ks] = as_short8((ushort8)(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7])); \
  }                                                                                           \
  int t_end = pos0 + q_base_m + q_cnt, pos0_row = pos0 + q_base_m + mb;                       \
  int t0 = (swa_window > 0 && (pos0 + q_base_m + 1) > swa_window) ? (pos0 + q_base_m + 1 - swa_window) : 0; \
  RAW_T nx = FETCH(k_cache, v_cache, t0, min(32, t_end - t0), row_bytes, n_kv, kvh, swa_ring_cap, sg, lane); \
  int w = 0;                                                                                  \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int t = t0; t < t_end; t += 32, w ^= 1) {                                              \
    int cnt = min(32, t_end - t);                                                             \
    PLACE(nx, sg, lane, c_lut, s_k[w], (__local ushort*)s_v[w]);                              \
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);                                     \
    if (t + 32 < t_end) nx = FETCH(k_cache, v_cache, t + 32, min(32, t_end - t - 32), row_bytes, n_kv, kvh, swa_ring_cap, sg, lane); \
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                       \
    if (active_sg) {                                                                          \
      fa3_step16(q_reg, s_k[w], s_v[w], mb, lane, t, min(16, cnt), q_cnt, pos0_row, swa_window, rm, rl, o); \
      if (cnt > 16) fa3_step16(q_reg, s_k[w] + 1024, s_v[w] + 1024, mb, lane, t + 16, cnt - 16, q_cnt, pos0_row, swa_window, rm, rl, o); \
    }                                                                                         \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  if (!active_sg) return;                                                                     \
  __local float* sO = (__local float*)((sg < 16) ? &s_k[0][sg << 7] : &s_v[0][(sg - 16) << 7]); \
  END(0) END(1) END(2) END(3) END(4) END(5) END(6) END(7)                                     \
}
#define FA3_COMMA ,
DEFINE_ZE_PREFILL_FA3(k_muse_gqa16_prefill_fa3_tq8k, uchar, FA3_COMMA int row_bytes FA3_COMMA int salt_layer, ,
                      Fa3Tq8k, fa3_fetch_tq8k, fa3_place_tq8k, FA3_END_TQ)
DEFINE_ZE_PREFILL_FA3(k_muse_gqa16_prefill_fa3, ushort, , const int row_bytes = 0;,
                      Fa3Fp16, fa3_fetch_fp16, fa3_place_fp16, FA3_END_FP16)

#endif  // ANNUL_MUSE_ATTN_ZE_CL
