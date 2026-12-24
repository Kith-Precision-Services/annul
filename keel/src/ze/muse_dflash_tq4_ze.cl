// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) DFlash-2 TQ4 (hd=128)
// QK-Norm + RoPE + FWHT-128 KV Write and Bidirectional Attention Kernels.
//
// Reuses ze_tq4_* / ze_tq4_fwht128_sg16 / ze_tq4_inv_fwht128_sg16 from
// muse_core_ze.cl and muse_attn_ze.cl.

#ifndef ANNUL_MUSE_DFLASH_TQ4_ZE_CL
#define ANNUL_MUSE_DFLASH_TQ4_ZE_CL

#include "muse_core_ze.cl"
#include "muse_attn_ze.cl"

// Register-only simd16 TQ4 quantizer for 128-dim head (16 lanes x 8 floats/lane).
// unbiased=1 -> K scale (uu / uz), unbiased=0 -> V MSE scale (uz / zz).
inline void ze_df_tq4_quantize_sg16(
    const float u[8], int unbiased, uint* out_pk32, ushort* out_sc) {
  float local_uu = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) local_uu = fma(u[i], u[i], local_uu);
  float uu = sub_group_reduce_add(local_uu);
  float rms = sqrt(uu * (1.0f / 128.0f));
  if (rms <= 1e-12f) {
    *out_pk32 = 0u;
    *out_sc = 0u;
    return;
  }
  float ir = 1.0f / rms;
  uint q[8];
  float local_uz = 0.0f, local_zz = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[i] = ze_tq4_quantize(u[i] * ir);
    float c = ze_tq4_centroid(q[i]);
    local_uz = fma(u[i], c, local_uz);
    local_zz = fma(c, c, local_zz);
  }
  float uz = sub_group_reduce_add(local_uz);
  float zz = sub_group_reduce_add(local_zz);
  float alpha = unbiased ? ((uz > 1e-12f) ? (uu / uz) : rms)
                         : ((zz > 1e-12f) ? (uz / zz) : rms);
  uint pk = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) pk |= (q[i] << (uint)(i * 4));
  *out_pk32 = pk;
  *out_sc = ze_f32_to_f16(alpha);
}

// DFlash-2 QK-Norm + RoPE + forward FWHT-128 (hd=128).
// mode == 0: Q in-place (FP32 rotated)
// mode == 1: draft block K,V -> linear FP16 (rotated)
// mode == 2: context ring K,V -> TQ4 ring at tq4_row_bytes
// Grid: (n_h, M, 1), Local: 32 (sg0 = Q/K, sg1 = V for modes 1/2).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_qk_norm_rope_tq4(
    __global float* qk_in,
    __global const float* v_in,
    __global const float* norm_w,
    __global uchar* k_dst,
    __global uchar* v_dst,
    __global const int* pos_bases,
    int B_blk,
    int pos0,
    int M,
    int n_h,
    int swa_ring_cap,
    int tq4_row_bytes,
    int mode,
    float rope_theta,
    float eps) {
  int h = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (h >= n_h || m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int d0 = lane << 3;
  int row_dim = n_h * 128;
  int pos = (pos_bases && B_blk > 0) ? (pos_bases[m / B_blk] + (m % B_blk)) : (pos0 + m);
  size_t base_off = (size_t)m * (size_t)row_dim + (size_t)h * 128u;

  if (sg == 0) {
    __global float* vec = qk_in + base_off;
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = vec[d0 + i];
      v[i] = x;
      ss = fma(x, x, ss);
    }
    float tot = sub_group_reduce_add(ss);
    float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv * norm_w[d0 + i];

    if (rope_theta > 0.0f) {
      // Lane ^ 8 swaps dim d with d +/- 64 because each lane owns 8 contiguous dims.
      int is_hi = (lane >= 8);
      int d_pair0 = (lane & 7) << 3;
      float log_theta = log2(rope_theta);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float partner = intel_sub_group_shuffle_xor(v[i], 8u);
        float freq = (float)pos * exp2(-log_theta * (float)(2 * (d_pair0 + i)) * (1.0f / 128.0f));
        float cv;
        float sv = sincos(freq, &cv);
        v[i] = is_hi ? (v[i] * cv + partner * sv) : (v[i] * cv - partner * sv);
      }
    }

    ze_tq4_fwht128_sg16(v, lane, 0);

    if (mode == 0) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) vec[d0 + i] = v[i];
    } else if (mode == 1) {
      __global ushort* kd = (__global ushort*)k_dst + base_off + (size_t)d0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) kd[i] = ze_f32_to_f16(v[i]);
    } else {
      uint k_pk = 0u;
      ushort k_sc = 0u;
      ze_df_tq4_quantize_sg16(v, 1, &k_pk, &k_sc);
      int wpos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
      __global uchar* krow = k_dst + (size_t)wpos * (size_t)tq4_row_bytes;
      ((__global uint*)(krow + (size_t)h * 64u))[lane] = k_pk;
      if (lane == 0) {
        size_t sc_off = (size_t)n_h * 64u + (size_t)h * 2u;
        *((__global ushort*)(krow + sc_off)) = k_sc;
      }
    }
  } else if (mode != 0) {
    __global const float* vr = v_in + base_off;
    float vv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) vv[i] = vr[d0 + i];
    ze_tq4_fwht128_sg16(vv, lane, 0);
    if (mode == 1) {
      __global ushort* vd = (__global ushort*)v_dst + base_off + (size_t)d0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) vd[i] = ze_f32_to_f16(vv[i]);
    } else {
      uint v_pk = 0u;
      ushort v_sc = 0u;
      ze_df_tq4_quantize_sg16(vv, 0, &v_pk, &v_sc);
      int wpos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
      __global uchar* vrow = v_dst + (size_t)wpos * (size_t)tq4_row_bytes;
      ((__global uint*)(vrow + (size_t)h * 64u))[lane] = v_pk;
      if (lane == 0) {
        size_t sc_off = (size_t)n_h * 64u + (size_t)h * 2u;
        *((__global ushort*)(vrow + sc_off)) = v_sc;
      }
    }
  }
}

// Single-slot DFlash-2 TQ4 bidirectional attention (hd=128, any G >= 1).
// Grid: (n_heads, B_blk, 1), Local: 32 (2 subgroups split ctx even/odd, 1 SLM merge).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_bidir_attn_tq4(
    __global const float* q,
    __global const uchar* ctx_k,
    __global const uchar* ctx_v,
    __global const ushort* blk_k,
    __global const ushort* blk_v,
    __global float* out_f32,
    __global ushort* out_f16,
    int ctx_len,
    int B_blk,
    int n_heads,
    int n_kv,
    int swa_window,
    int swa_ring_cap,
    int tq4_row_bytes) {
  int qh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (qh >= n_heads || m >= B_blk || n_kv <= 0) return;

  int kvh = qh / (n_heads / n_kv);
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int d0 = lane << 3;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  int q_pos = ctx_len + m;
  int ctx_start = (swa_window > 0 && q_pos + 1 > swa_window) ? max(0, q_pos + 1 - swa_window) : 0;

  float scale = rsqrt(128.0f) * ZE_LOG2E;
  __global const float* qp = q + (size_t)m * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    qv[i] = qp[i] * scale;
    acc[i] = 0.0f;
  }
  float run_max = -1e30f;
  float run_sum = 0.0f;
  size_t sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;

  for (int t = ctx_start + sg; t < ctx_len; t += 2) {
    int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    __global const uchar* krow = ctx_k + (size_t)st * (size_t)tq4_row_bytes;
    __global const uchar* vrow = ctx_v + (size_t)st * (size_t)tq4_row_bytes;
    uint k_pk = ((__global const uint*)(krow + (size_t)kvh * 64u))[lane];
    uint v_pk = ((__global const uint*)(vrow + (size_t)kvh * 64u))[lane];
    float k_sc = ze_f16_to_f32(*((__global const ushort*)(krow + sc_off)));
    float v_sc = ze_f16_to_f32(*((__global const ushort*)(vrow + sc_off)));
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float kv = ze_tq4_centroid((k_pk >> (uint)(i * 4)) & 15u) * k_sc;
      dot = fma(qv[i], kv, dot);
    }
    float sc = sub_group_reduce_add(dot);
    float nm = fmax(run_max, sc);
    float al = exp2(run_max - nm);
    float p = exp2(sc - nm);
    run_sum = run_sum * al + p;
    run_max = nm;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float vv = ze_tq4_centroid((v_pk >> (uint)(i * 4)) & 15u) * v_sc;
      acc[i] = fma(p, vv, acc[i] * al);
    }
  }
  for (int j = sg; j < B_blk; j += 2) {
    size_t koff = (size_t)j * (size_t)kvdim + (size_t)kvh * 128u + (size_t)d0;
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      dot = fma(qv[i], ze_f16_to_f32(blk_k[koff + i]), dot);
    }
    float sc = sub_group_reduce_add(dot);
    float nm = fmax(run_max, sc);
    float al = exp2(run_max - nm);
    float p = exp2(sc - nm);
    run_sum = run_sum * al + p;
    run_max = nm;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = fma(p, ze_f16_to_f32(blk_v[koff + i]), acc[i] * al);
    }
  }

  __local float sO[2][128];
  __local float sM[2];
  __local float sL[2];
  if (lane == 0) { sM[sg] = run_max; sL[sg] = run_sum; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) sO[sg][d0 + i] = acc[i];
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0) {
    float m0 = sM[0], m1 = sM[1];
    float l0 = sL[0], l1 = sL[1];
    float nm = fmax(m0, m1);
    float w0 = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
    float den = l0 * w0 + l1 * w1;
    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov[i] = (sO[0][d0 + i] * w0 + sO[1][d0 + i] * w1) * inv;
    }
    ze_tq4_inv_fwht128_sg16(ov, lane);
    size_t oi = (size_t)m * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f32[oi + i] = ov[i];
      if (out_f16) out_f16[oi + i] = ze_f32_to_f16(ov[i]);
    }
  }
}

// Batched tiled DFlash-2 TQ4 bidirectional attention (G == 4, head_dim == 128).
// Mirrors k_muse_dflash_bidir_attn_tiled: 4 Q heads x 2 KV-parity subgroups = 128 threads,
// unpacking TQ4 context tokens into FP16 SLM tile [16][128] (8 KiB) with zero per-token barriers.
// Grid: (n_kv, n_blocks * B_blk, 1), Local: 128.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_bidir_attn_tiled_tq4(
    __global const float* q,
    __global const ulong* ctx_k_ptrs,
    __global const ulong* ctx_v_ptrs,
    __global const int* ctx_lens,
    __global const ushort* blk_k,
    __global const ushort* blk_v,
    __global float* out_f32,
    __global ushort* out_f16,
    int B_blk,
    int n_heads,
    int n_kv,
    int head_dim,
    int swa_window,
    int swa_ring_cap,
    int tq4_row_bytes) {
  int kvh = (int)get_group_id(0);
  int bm = (int)get_group_id(1);
  if (kvh >= n_kv || head_dim != 128 || n_kv <= 0 || B_blk <= 0) return;
  if (n_heads / n_kv != 4) return;
  int b_idx = bm / B_blk;
  int m = bm - b_idx * B_blk;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh = sg & 3;
  int r_par = sg >> 2;
  int qh = kvh * 4 + gh;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  __global const uchar* ctx_k = (__global const uchar*)ctx_k_ptrs[b_idx];
  __global const uchar* ctx_v = (__global const uchar*)ctx_v_ptrs[b_idx];
  int ctx_len = ctx_lens[b_idx];
  int q_pos = ctx_len + m;
  int ctx_start = (swa_window > 0 && q_pos + 1 > swa_window) ? max(0, q_pos + 1 - swa_window) : 0;
  size_t sc_off = (size_t)n_kv * 64u + (size_t)kvh * 2u;

  __local ushort __attribute__((aligned(16))) sK[16][128];
  __local ushort __attribute__((aligned(16))) sV[16][128];
  __local float sM[4][2];
  __local float sL[4][2];
  float scale = rsqrt(128.0f) * ZE_LOG2E;
  int d0 = lane << 3;
  __global const float* q_ptr = q + (size_t)bm * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
  float q0 = q_ptr[0] * scale, q1 = q_ptr[1] * scale, q2 = q_ptr[2] * scale, q3 = q_ptr[3] * scale;
  float q4 = q_ptr[4] * scale, q5 = q_ptr[5] * scale, q6 = q_ptr[6] * scale, q7 = q_ptr[7] * scale;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float run_max = -1e30f, run_sum = 0.0f;

  __attribute__((opencl_unroll_hint(1)))
  for (int phase = 0; phase < 2; ++phase) {
    int t_beg = (phase == 0) ? ctx_start : 0;
    int t_end = (phase == 0) ? ctx_len : B_blk;
    __attribute__((opencl_unroll_hint(1)))
    for (int tb = t_beg; tb < t_end; tb += 16) {
      int cnt = min(16, t_end - tb);
      if (phase == 0) {
        // 16 tokens x 16 lanes = 256 pairs; 128 threads unpack 2 uint32 (8 elems) each.
        for (int idx = tid; idx < cnt * 16; idx += 128) {
          int r = idx >> 4;
          int u = idx & 15;
          int st = (swa_ring_cap > 0) ? ((tb + r) % swa_ring_cap) : (tb + r);
          __global const uchar* krow = ctx_k + (size_t)st * (size_t)tq4_row_bytes;
          __global const uchar* vrow = ctx_v + (size_t)st * (size_t)tq4_row_bytes;
          uint kp = ((__global const uint*)(krow + (size_t)kvh * 64u))[u];
          uint vp = ((__global const uint*)(vrow + (size_t)kvh * 64u))[u];
          float ksc = ze_f16_to_f32(*((__global const ushort*)(krow + sc_off)));
          float vsc = ze_f16_to_f32(*((__global const ushort*)(vrow + sc_off)));
          int base_d = u << 3;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint sh = (uint)(e * 4);
            sK[r][base_d + e] = ze_f32_to_f16(ze_tq4_centroid((kp >> sh) & 15u) * ksc);
            sV[r][base_d + e] = ze_f32_to_f16(ze_tq4_centroid((vp >> sh) & 15u) * vsc);
          }
        }
      } else {
        for (int idx = tid; idx < cnt * 64; idx += 128) {
          int r = idx >> 6;
          int u = idx & 63;
          size_t off = (size_t)(b_idx * B_blk + tb + r) * (size_t)kvdim + (size_t)kvh * 128u + (size_t)(u << 1);
          ((__local uint*)sK[r])[u] = *((__global const uint*)(blk_k + off));
          ((__local uint*)sV[r])[u] = *((__global const uint*)(blk_v + off));
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int r = r_par; r < cnt; r += 2) {
        float dot = q0 * ze_f16_to_f32(sK[r][d0 + 0]) + q1 * ze_f16_to_f32(sK[r][d0 + 1])
                  + q2 * ze_f16_to_f32(sK[r][d0 + 2]) + q3 * ze_f16_to_f32(sK[r][d0 + 3])
                  + q4 * ze_f16_to_f32(sK[r][d0 + 4]) + q5 * ze_f16_to_f32(sK[r][d0 + 5])
                  + q6 * ze_f16_to_f32(sK[r][d0 + 6]) + q7 * ze_f16_to_f32(sK[r][d0 + 7]);
        float sc = sub_group_reduce_add(dot);
        float nm = fmax(run_max, sc);
        float al = exp2(run_max - nm);
        float p = exp2(sc - nm);
        run_sum = run_sum * al + p;
        run_max = nm;
        a0 = fma(p, ze_f16_to_f32(sV[r][d0 + 0]), a0 * al);
        a1 = fma(p, ze_f16_to_f32(sV[r][d0 + 1]), a1 * al);
        a2 = fma(p, ze_f16_to_f32(sV[r][d0 + 2]), a2 * al);
        a3 = fma(p, ze_f16_to_f32(sV[r][d0 + 3]), a3 * al);
        a4 = fma(p, ze_f16_to_f32(sV[r][d0 + 4]), a4 * al);
        a5 = fma(p, ze_f16_to_f32(sV[r][d0 + 5]), a5 * al);
        a6 = fma(p, ze_f16_to_f32(sV[r][d0 + 6]), a6 * al);
        a7 = fma(p, ze_f16_to_f32(sV[r][d0 + 7]), a7 * al);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  __local float* sO = (__local float*)sK;
  if (lane == 0) { sM[gh][r_par] = run_max; sL[gh][r_par] = run_sum; }
  __local float* my_o = sO + (size_t)(gh * 2 + r_par) * 128u + (size_t)d0;
  my_o[0] = a0; my_o[1] = a1; my_o[2] = a2; my_o[3] = a3;
  my_o[4] = a4; my_o[5] = a5; my_o[6] = a6; my_o[7] = a7;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (r_par == 0) {
    float m0 = sM[gh][0], m1 = sM[gh][1];
    float l0 = sL[gh][0], l1 = sL[gh][1];
    float nm = fmax(m0, m1);
    float w0 = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
    float den = l0 * w0 + l1 * w1;
    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
    __local const float* o0p = sO + (size_t)(gh * 2 + 0) * 128u + (size_t)d0;
    __local const float* o1p = sO + (size_t)(gh * 2 + 1) * 128u + (size_t)d0;
    float ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = (o0p[i] * w0 + o1p[i] * w1) * inv;
    ze_tq4_inv_fwht128_sg16(ov, lane);
    size_t oi = (size_t)bm * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f32[oi + i] = ov[i];
      if (out_f16) out_f16[oi + i] = ze_f32_to_f16(ov[i]);
    }
  }
}

#endif
