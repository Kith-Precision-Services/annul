// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) LoRA, Loop Sidecar (Tail Fusion),
// and DFlash-2 Assistant Kernels.

#ifndef ANNUL_MUSE_EXTRAS_ZE_CL
#define ANNUL_MUSE_EXTRAS_ZE_CL

#include "muse_core_ze.cl"

// ---------------------------------------------------------------------------
// 1. Runtime & SoloSpec LoRA Hooks (FP16 & FP32): padkeep-before-LoRA!
// ---------------------------------------------------------------------------

#define DEFINE_ZE_LORA_DOWN(KNAME, WT, TO_F32)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* x_f32,                                                              \
    __global const ushort* x_f16,                                                             \
    __global const WT* a_w,                                                                   \
    __global float* z_f32,                                                                    \
    int M, int in_dim, int rank) {                                                            \
  int r = (int)get_group_id(0);                                                               \
  int m0 = (int)get_group_id(1) * 8;                                                          \
  int cnt = min(8, M - m0);                                                                   \
  if (r >= rank || cnt <= 0) return;                                                          \
  int tid = (int)get_local_id(0);                                                             \
  __global const WT* arow = a_w + (size_t)r * (size_t)in_dim;                                 \
  float acc[8];                                                                               \
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;                                                  \
  if (x_f32) {                                                                                \
    __global const float* xb = x_f32 + (size_t)m0 * (size_t)in_dim;                           \
    for (int c = tid; c < in_dim; c += 256) {                                                 \
      float aw = TO_F32(arow[c]);                                                             \
      for (int i = 0; i < cnt; ++i) acc[i] = fma(xb[(size_t)i * (size_t)in_dim + c], aw, acc[i]); \
    }                                                                                         \
  } else if (x_f16) {                                                                         \
    __global const ushort* xb = x_f16 + (size_t)m0 * (size_t)in_dim;                          \
    for (int c = tid; c < in_dim; c += 256) {                                                 \
      float aw = TO_F32(arow[c]);                                                             \
      for (int i = 0; i < cnt; ++i) acc[i] = fma(ze_f16_to_f32(xb[(size_t)i * (size_t)in_dim + c]), aw, acc[i]); \
    }                                                                                         \
  }                                                                                           \
  __local float s16[16];                                                                      \
  for (int i = 0; i < cnt; ++i) {                                                             \
    float tot = ze_wg256_sum(acc[i], s16, tid);                                               \
    if (tid == 0) z_f32[(size_t)(m0 + i) * (size_t)rank + (size_t)r] = tot;                   \
  }                                                                                           \
}

#define ZE_ID_F32(x) (x)
DEFINE_ZE_LORA_DOWN(k_muse_lora_down, ushort, ze_f16_to_f32)
DEFINE_ZE_LORA_DOWN(k_muse_lora_down_f32, float, ZE_ID_F32)

#define DEFINE_ZE_LORA_UP_ADD(KNAME, WT, TO_F32)                                              \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const float* z_f32,                                                              \
    __global const WT* b_w,                                                                   \
    __global float* y,                                                                        \
    int y_stride, int M, int out_dim, int rank, float lora_scale) {                           \
  int m0 = (int)get_group_id(1) * 8;                                                          \
  int cnt = min(8, M - m0);                                                                   \
  if (cnt <= 0) return;                                                                       \
  int tid = (int)get_local_id(0);                                                             \
  int o = (int)get_group_id(0) * 16 + (tid >> 3);                                             \
  int l8 = tid & 7;                                                                           \
  __local float s_z[8][256];                                                                  \
  int r_smem = min(rank, 256);                                                                \
  for (int i = 0; i < cnt; ++i) {                                                             \
    __global const float* zm = z_f32 + (size_t)(m0 + i) * (size_t)rank;                       \
    for (int r = tid; r < r_smem; r += 128) s_z[i][r] = zm[r];                                \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  if (o >= out_dim) return;                                                                   \
  __global const WT* brow = b_w + (size_t)o * (size_t)rank;                                   \
  float acc[8];                                                                               \
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;                                                  \
  for (int r = l8; r < rank; r += 8) {                                                        \
    float bw = TO_F32(brow[r]);                                                               \
    for (int i = 0; i < cnt; ++i) {                                                           \
      float zv = (r < 256) ? s_z[i][r] : z_f32[(size_t)(m0 + i) * (size_t)rank + (size_t)r];  \
      acc[i] = fma(zv, bw, acc[i]);                                                           \
    }                                                                                         \
  }                                                                                           \
  for (int i = 0; i < cnt; ++i) {                                                             \
    float v = acc[i];                                                                         \
    v += intel_sub_group_shuffle_xor(v, 4u);                                                  \
    v += intel_sub_group_shuffle_xor(v, 2u);                                                  \
    v += intel_sub_group_shuffle_xor(v, 1u);                                                  \
    if (l8 == 0) y[(size_t)(m0 + i) * (size_t)y_stride + (size_t)o] += v * lora_scale;        \
  }                                                                                           \
}

DEFINE_ZE_LORA_UP_ADD(k_muse_lora_up_add, ushort, ze_f16_to_f32)
DEFINE_ZE_LORA_UP_ADD(k_muse_lora_up_add_f32, float, ZE_ID_F32)

// ---------------------------------------------------------------------------
// 2. A-Moment Loop Sidecar (Tail Fusion) Kernels
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_tail_fusion_norm(
    __global const float* x,
    __global const float* w,
    __global float* out,
    int K, int D, float eps) {
  int k = (int)get_group_id(0);
  if (k >= K || D <= 0) return;
  int tid = (int)get_local_id(0);
  size_t off = (size_t)k * (size_t)D;
  __global const float* xk = x + off;
  __global const float* wk = w + off;
  __global float* ok = out + off;
  __local float s16[16];
  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) { float v = xk[c]; ss = fma(v, v, ss); }
  float inv = rsqrt(ze_wg256_sum(ss, s16, tid) / (float)D + eps);
  for (int c = tid; c < D; c += 256) ok[c] = xk[c] * inv * wk[c];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_tail_fusion_gemv(
    __global const float* w,
    __global const float* x,
    __global float* y,
    int N, int K, int apply_silu) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int n = (int)get_group_id(0) * 4 + wave;
  int active = (n < N && K > 0);
  float acc = 0.0f;
  if (active) {
    __global const float* wr = w + (size_t)n * (size_t)K;
    for (int i = lane32; i < K; i += 32) acc = fma(wr[i], x[i], acc);
  }
  acc = sub_group_reduce_add(acc);
  __local float sr[8];
  if (lane == 0) sr[sg] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && active) {
    float tot = sr[wave * 2] + sr[wave * 2 + 1];
    y[n] = (apply_silu != 0) ? ze_silu(tot) : tot;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_tail_fusion_norm_inject(
    __global const float* ctx_raw,
    __global const float* out_norm_w,
    __global const float* pos_emb,
    __global const float* slot_gate,
    __global float* h_inout,
    int B, int D, float eps) {
  if (B <= 0 || D <= 0) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) { float v = ctx_raw[c]; ss = fma(v, v, ss); }
  float inv = rsqrt(ze_wg256_sum(ss, s16, tid) / (float)D + eps);
  for (int c = tid; c < D; c += 256) {
    float fc = ctx_raw[c] * inv * out_norm_w[c];
    for (int j = 0; j < B; ++j) {
      size_t idx = (size_t)j * (size_t)D + (size_t)c;
      h_inout[idx] += pos_emb[idx] + slot_gate[idx] * fc;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_tail_fusion_copy(
    __global const float* src,
    __global float* dst,
    int src_off_elems,
    int n_elems) {
  int i = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  if (i < n_elems) dst[i] = src[(size_t)src_off_elems + (size_t)i];
}

// ---------------------------------------------------------------------------
// 3. DFlash-2 Assistant Kernels (Conv, Weighted QK-Norm+RoPE, Bidir Attention)
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_conv(
    __global const float* x,
    __global const float* base_kernel,
    __global const float* dyn_proj,
    __global float* res,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M, int D, int group_size, int side, int add_res) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int t = (int)get_group_id(1);
  if (c >= D || t >= M) return;
  int n_groups = D / group_size;
  int grp = c / group_size;
  __global const float* bk0 = base_kernel + (size_t)(side * 2 + 0) * (size_t)D;
  __global const float* bk1 = base_kernel + (size_t)(side * 2 + 1) * (size_t)D;
  __global const float* dt = dyn_proj + (size_t)t * (size_t)(4 * n_groups);
  float w0 = bk0[c] + dt[(side * 2 + 0) * n_groups + grp];
  float w1 = bk1[c] + dt[(side * 2 + 1) * n_groups + grp];
  float x_cur = x[(size_t)t * (size_t)D + (size_t)c];
  float x_prev = (t > 0) ? x[(size_t)(t - 1) * (size_t)D + (size_t)c] : 0.0f;
  float y = fma(w0, x_cur, w1 * x_prev);
  size_t idx = (size_t)t * (size_t)D + (size_t)c;
  if (add_res && res) res[idx] += y;
  if (out_f32) out_f32[idx] = y;
  if (out_f16) out_f16[idx] = ze_f32_to_f16(y);
  if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(y);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_qk_norm_rope(
    __global float* qk_in,
    __global const float* v_in,
    __global const float* norm_w,
    __global ushort* k_dst,
    __global ushort* v_dst,
    int pos0, int M, int n_h, int head_dim, int swa_ring_cap,
    int is_q, float rope_theta, float eps) {
  int h = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (h >= n_h || m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int half_hd = head_dim >> 1;
  int row_dim = n_h * head_dim;
  __global float* vec = qk_in + (size_t)m * (size_t)row_dim + (size_t)h * (size_t)head_dim;

  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fma(x0, x0, x1 * x1);
  }
  __local float s_sum[4];
  float s16 = sub_group_reduce_add(ss);
  if (lane == 0) s_sum[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  float inv = rsqrt((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)head_dim + eps);

  if (tid < half_hd) {
    float y0 = x0 * inv * norm_w[tid];
    float y1 = x1 * inv * norm_w[tid + half_hd];
    if (rope_theta > 0.0f) {
      float freq = (float)(pos0 + m) * exp2(-log2(rope_theta) * (float)(2 * tid) / (float)head_dim);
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
      int wpos = (swa_ring_cap > 0) ? ((pos0 + m) % swa_ring_cap) : m;
      size_t off = (size_t)wpos * (size_t)row_dim + (size_t)h * (size_t)head_dim;
      __global const float* vr = v_in + (size_t)m * (size_t)row_dim + (size_t)h * (size_t)head_dim;
      k_dst[off + tid] = ze_f32_to_f16(y0);
      k_dst[off + tid + half_hd] = ze_f32_to_f16(y1);
      v_dst[off + tid] = ze_f32_to_f16(vr[tid]);
      v_dst[off + tid + half_hd] = ze_f32_to_f16(vr[tid + half_hd]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_bidir_attn(
    __global const float* q,
    __global const ushort* ctx_k,
    __global const ushort* ctx_v,
    __global const ushort* blk_k,
    __global const ushort* blk_v,
    __global float* out_f32,
    __global ushort* out_f16,
    int ctx_len, int B_blk, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap) {
  int qh = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (qh >= n_heads || m >= B_blk) return;
  int kvh = qh / (n_heads / n_kv);
  int qdim = n_heads * head_dim;
  int kvdim = n_kv * head_dim;
  __global const float* q_ptr = q + (size_t)m * (size_t)qdim + (size_t)qh * (size_t)head_dim;
  int q_pos = ctx_len + m;
  int ctx_start = (swa_window > 0 && q_pos + 1 > swa_window) ? max(0, q_pos + 1 - swa_window) : 0;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  __local float s_w[8];
  __local float s_k[4][128];
  __local float s_v[4][128];
  float scale = rsqrt((float)head_dim) * 1.4426950408889634f;
  float qv = (tid < head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f, run_sum = 0.0f, acc = 0.0f;

  if (head_dim <= 128) {
    for (int t = ctx_start; t < ctx_len; t += 4) {
      int cnt = min(4, ctx_len - t);
      if (tid < head_dim) {
        for (int j = 0; j < cnt; ++j) {
          int st = (swa_ring_cap > 0) ? ((t + j) % swa_ring_cap) : (t + j);
          size_t koff = (size_t)st * (size_t)kvdim + (size_t)kvh * (size_t)head_dim;
          s_k[j][tid] = ze_f16_to_f32(ctx_k[koff + tid]);
          s_v[j][tid] = ze_f16_to_f32(ctx_v[koff + tid]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int j = 0; j < cnt; ++j) {
        float dot = (tid < head_dim) ? (qv * s_k[j][tid]) : 0.0f;
        float s16 = sub_group_reduce_add(dot);
        if (lane == 0) s_w[sg] = s16;
        barrier(CLK_LOCAL_MEM_FENCE);
        float score = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        float nm = fmax(run_max, score);
        float al = exp2(run_max - nm);
        float p = exp2(score - nm);
        run_sum = run_sum * al + p;
        run_max = nm;
        float vv = (tid < head_dim) ? s_v[j][tid] : 0.0f;
        acc = fma(p, vv, acc * al);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
    for (int j0 = 0; j0 < B_blk; j0 += 4) {
      int cnt = min(4, B_blk - j0);
      if (tid < head_dim) {
        for (int j = 0; j < cnt; ++j) {
          size_t koff = (size_t)(j0 + j) * (size_t)kvdim + (size_t)kvh * (size_t)head_dim;
          s_k[j][tid] = ze_f16_to_f32(blk_k[koff + tid]);
          s_v[j][tid] = ze_f16_to_f32(blk_v[koff + tid]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int j = 0; j < cnt; ++j) {
        float dot = (tid < head_dim) ? (qv * s_k[j][tid]) : 0.0f;
        float s16 = sub_group_reduce_add(dot);
        if (lane == 0) s_w[sg] = s16;
        barrier(CLK_LOCAL_MEM_FENCE);
        float score = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        float nm = fmax(run_max, score);
        float al = exp2(run_max - nm);
        float p = exp2(score - nm);
        run_sum = run_sum * al + p;
        run_max = nm;
        float vv = (tid < head_dim) ? s_v[j][tid] : 0.0f;
        acc = fma(p, vv, acc * al);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  } else {
    for (int t = ctx_start; t < ctx_len; ++t) {
      int st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      size_t koff = (size_t)st * (size_t)kvdim + (size_t)kvh * (size_t)head_dim;
      float dot = (tid < head_dim) ? (qv * ze_f16_to_f32(ctx_k[koff + tid])) : 0.0f;
      float s16 = sub_group_reduce_add(dot);
      if (lane == 0) s_w[sg] = s16;
      barrier(CLK_LOCAL_MEM_FENCE);
      float score = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
      float nm = fmax(run_max, score);
      float al = exp2(run_max - nm);
      float p = exp2(score - nm);
      run_sum = run_sum * al + p;
      run_max = nm;
      float vv = (tid < head_dim) ? ze_f16_to_f32(ctx_v[koff + tid]) : 0.0f;
      acc = fma(p, vv, acc * al);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int j = 0; j < B_blk; ++j) {
      size_t koff = (size_t)j * (size_t)kvdim + (size_t)kvh * (size_t)head_dim;
      float dot = (tid < head_dim) ? (qv * ze_f16_to_f32(blk_k[koff + tid])) : 0.0f;
      float s16 = sub_group_reduce_add(dot);
      if (lane == 0) s_w[sg] = s16;
      barrier(CLK_LOCAL_MEM_FENCE);
      float score = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
      float nm = fmax(run_max, score);
      float al = exp2(run_max - nm);
      float p = exp2(score - nm);
      run_sum = run_sum * al + p;
      run_max = nm;
      float vv = (tid < head_dim) ? ze_f16_to_f32(blk_v[koff + tid]) : 0.0f;
      acc = fma(p, vv, acc * al);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  if (tid < head_dim) {
    float v = (run_sum > 0.0f) ? (acc / run_sum) : 0.0f;
    size_t idx = (size_t)m * (size_t)qdim + (size_t)qh * (size_t)head_dim + (size_t)tid;
    out_f32[idx] = v;
    if (out_f16) out_f16[idx] = ze_f32_to_f16(v);
  }
}

// ---------------------------------------------------------------------------
// 4. A-Moment Gated Loop-Sidecar Kernels (5 kernels, zero spills)
// ---------------------------------------------------------------------------

// Grid: (M, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_copy_rms(
    __global const float* src,
    __global float* dst_copy,
    __global float* dst_state,
    int state_idx,
    int M,
    int D,
    float eps) {
  int m = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (m >= M) return;

  size_t row_off = (size_t)m * (size_t)D;
  __global const float4* x4 = (__global const float4*)(src + row_off);
  int d4 = D >> 2;
  float ss = 0.0f;
  if (dst_copy) {
    __global float4* c4 = (__global float4*)(dst_copy + row_off);
    for (int c = tid; c < d4; c += 256) {
      float4 v = x4[c];
      c4[c] = v;
      ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
    }
  } else if (dst_state) {
    for (int c = tid; c < d4; c += 256) {
      float4 v = x4[c];
      ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
    }
  }
  if (!dst_state) return;

  __local float s16[16];
  float tot = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(tot / (float)D + eps);
  __global float4* st4 = (__global float4*)(
      dst_state + ((size_t)state_idx * (size_t)M + (size_t)m) * (size_t)D);
  for (int c = tid; c < d4; c += 256) {
    float4 v = x4[c];
    st4[c] = (float4)(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
}

// Grid: (M, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_messages(
    __global const float* states,
    __global const float* query,
    __global float* out_msgs,
    int M,
    int S,
    int D) {
  int m = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (m >= M || S <= 0) return;

  int d4 = D >> 2;
  float scale = rsqrt((float)D);
  __local float s16[16];
  __local float sW[4][32];

  for (int s = 0; s < S; ++s) {
    __global const float4* st4 = (__global const float4*)(
        states + ((size_t)s * (size_t)M + (size_t)m) * (size_t)D);
    for (int c = 0; c < 4; ++c) {
      __global const float4* q4 = (__global const float4*)(query + (size_t)c * (size_t)D);
      float dot = 0.0f;
      for (int i = tid; i < d4; i += 256) {
        float4 sv = st4[i];
        float4 qv = q4[i];
        dot = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, fma(sv.w, qv.w, dot))));
      }
      float tot = ze_wg256_sum(dot, s16, tid);
      if (tid == 0) sW[c][s] = tot * scale;
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  if (tid < 4) {
    int c = tid;
    float mx = sW[c][0];
    for (int s = 1; s < S; ++s) mx = fmax(mx, sW[c][s]);
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) {
      float e = exp(sW[c][s] - mx);
      sW[c][s] = e;
      sum += e;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float)S);
    for (int s = 0; s < S; ++s) sW[c][s] *= inv;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (int i = tid; i < d4; i += 256) {
    float4 acc0 = (float4)(0.0f);
    float4 acc1 = (float4)(0.0f);
    float4 acc2 = (float4)(0.0f);
    float4 acc3 = (float4)(0.0f);
    for (int s = 0; s < S; ++s) {
      __global const float4* st4 = (__global const float4*)(
          states + ((size_t)s * (size_t)M + (size_t)m) * (size_t)D);
      float4 v = st4[i];
      acc0 = fma((float4)(sW[0][s]), v, acc0);
      acc1 = fma((float4)(sW[1][s]), v, acc1);
      acc2 = fma((float4)(sW[2][s]), v, acc2);
      acc3 = fma((float4)(sW[3][s]), v, acc3);
    }
    ((__global float4*)(out_msgs + ((size_t)0 * (size_t)M + (size_t)m) * (size_t)D))[i] = acc0;
    ((__global float4*)(out_msgs + ((size_t)1 * (size_t)M + (size_t)m) * (size_t)D))[i] = acc1;
    ((__global float4*)(out_msgs + ((size_t)2 * (size_t)M + (size_t)m) * (size_t)D))[i] = acc2;
    ((__global float4*)(out_msgs + ((size_t)3 * (size_t)M + (size_t)m) * (size_t)D))[i] = acc3;
  }
}

// Grid: (M, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_prep(
    __global const float* x,
    __global const float* msg,
    __global float* out_cat,
    int M,
    int D,
    float eps) {
  int m = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (m >= M) return;

  int d4 = D >> 2;
  __global const float4* x4 = (__global const float4*)(x + (size_t)m * (size_t)D);
  __global const float4* m4 = (__global const float4*)(msg + (size_t)m * (size_t)D);
  float ssx = 0.0f, ssm = 0.0f;
  for (int i = tid; i < d4; i += 256) {
    float4 xv = x4[i];
    float4 mv = m4[i];
    ssx = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ssx))));
    ssm = fma(mv.x, mv.x, fma(mv.y, mv.y, fma(mv.z, mv.z, fma(mv.w, mv.w, ssm))));
  }
  __local float s16x[16];
  __local float s16m[16];
  float tx = ze_wg256_sum(ssx, s16x, tid);
  float tm = ze_wg256_sum(ssm, s16m, tid);
  float ix = rsqrt(tx / (float)D + eps);
  float im = rsqrt(tm / (float)D + eps);

  __global float4* c0 = (__global float4*)(out_cat + (size_t)m * (size_t)(2 * D));
  __global float4* c1 = (__global float4*)(out_cat + (size_t)m * (size_t)(2 * D) + (size_t)D);
  for (int i = tid; i < d4; i += 256) {
    float4 xv = x4[i];
    float4 mv = m4[i];
    c0[i] = (float4)(xv.x * ix, xv.y * ix, xv.z * ix, xv.w * ix);
    c1[i] = (float4)(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
  }
}

// Grid: (R, M, 1), Local: 128.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_down(
    __global const float* cat,
    __global const float* down_w,
    __global float* out_z,
    int M,
    int R,
    int two_D) {
  int r = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  if (r >= R || m >= M) return;

  int k4 = two_D >> 2;
  __global const float4* c4 = (__global const float4*)(cat + (size_t)m * (size_t)two_D);
  __global const float4* w4 = (__global const float4*)(down_w + (size_t)r * (size_t)two_D);
  float acc = 0.0f;
  for (int i = tid; i < k4; i += 128) {
    float4 cv = c4[i];
    float4 wv = w4[i];
    acc = fma(cv.x, wv.x, fma(cv.y, wv.y, fma(cv.z, wv.z, fma(cv.w, wv.w, acc))));
  }
  acc = sub_group_reduce_add(acc);
  __local float sRed[8];
  if (lane == 0) sRed[sg] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float tot = 0.0f;
    for (int s = 0; s < 8; ++s) tot += sRed[s];
    out_z[(size_t)m * (size_t)R + (size_t)r] = tot;
  }
}

// Grid: ((D + 3) / 4, M, 1), Local: 128 (4 logical 32-lane waves = 8 simd16 subgroups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_apply(
    __global const float* x,
    __global const float* msg,
    __global const float* z,
    __global const float* gain_w,
    __global const float* forget_w,
    __global float* out,
    int M,
    int D,
    int R) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int d = (int)get_group_id(0) * 4 + wave;
  int m = (int)get_group_id(1);
  int active = (d < D && m < M);

  float g_lin = 0.0f, f_lin = 0.0f;
  if (active) {
    __global const float* zm = z + (size_t)m * (size_t)R;
    __global const float* gw = gain_w + (size_t)d * (size_t)R;
    __global const float* fw = forget_w + (size_t)d * (size_t)R;
    for (int r = lane32; r < R; r += 32) {
      float zv = zm[r];
      g_lin = fma(zv, gw[r], g_lin);
      f_lin = fma(zv, fw[r], f_lin);
    }
  }
  g_lin = sub_group_reduce_add(g_lin);
  f_lin = sub_group_reduce_add(f_lin);
  __local float sG[8];
  __local float sF[8];
  if (lane == 0) {
    sG[sg] = g_lin;
    sF[sg] = f_lin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && active) {
    float g = tanh(sG[wave * 2] + sG[wave * 2 + 1]);
    float f = tanh(sF[wave * 2] + sF[wave * 2 + 1]);
    size_t idx = (size_t)m * (size_t)D + (size_t)d;
    float xv = x[idx];
    float mv = msg[idx];
    out[idx] = xv - f * xv + g * mv;
  }
}

// Grid: (M, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_rel_delta(
    __global const float* cur_states,
    __global const float* prev_states,
    __global float* out_deltas,
    int M,
    int D) {
  int m = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (m >= M) return;

  int d4 = D >> 2;
  size_t row_off = (size_t)m * (size_t)D;
  __global const float4* c4 = (__global const float4*)(cur_states + row_off);
  __global const float4* p4 = (__global const float4*)(prev_states + row_off);
  float diff_sq = 0.0f;
  float cur_sq = 0.0f;
  for (int i = tid; i < d4; i += 256) {
    float4 cv = c4[i];
    float4 pv = p4[i];
    float dx = cv.x - pv.x;
    float dy = cv.y - pv.y;
    float dz = cv.z - pv.z;
    float dw = cv.w - pv.w;
    diff_sq = fma(dx, dx, fma(dy, dy, fma(dz, dz, fma(dw, dw, diff_sq))));
    cur_sq = fma(cv.x, cv.x, fma(cv.y, cv.y, fma(cv.z, cv.z, fma(cv.w, cv.w, cur_sq))));
  }
  __local float sDiff[16];
  __local float sCur[16];
  float td = ze_wg256_sum(diff_sq, sDiff, tid);
  float tc = ze_wg256_sum(cur_sq, sCur, tid);
  if (tid == 0) {
    out_deltas[m] = sqrt(td) / (sqrt(tc) + 1e-6f);
  }
}

// Grid: (M, 1, 1), Local: 128.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_copy_kv_rows(
    __global const uchar* src_k_single,
    __global const uchar* src_v_single,
    __global uchar* dst_k_single,
    __global uchar* dst_v_single,
    __global const ulong* src_k_ptrs,
    __global const ulong* src_v_ptrs,
    __global const ulong* dst_k_ptrs,
    __global const ulong* dst_v_ptrs,
    __global const int* dev_kv_pos,
    __global const int* dev_base_pos,
    int pos0,
    int M,
    int row_bytes,
    int swa_ring_cap) {
  int m = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (m >= M || row_bytes <= 0) return;

  int base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  int kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);
  int wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
  size_t off = (size_t)wpos * (size_t)row_bytes;

  __global const uchar* sk = (src_k_ptrs ? (__global const uchar*)src_k_ptrs[m] : src_k_single) + off;
  __global const uchar* sv = (src_v_ptrs ? (__global const uchar*)src_v_ptrs[m] : src_v_single) + off;
  __global uchar* dk = (dst_k_ptrs ? (__global uchar*)dst_k_ptrs[m] : dst_k_single) + off;
  __global uchar* dv = (dst_v_ptrs ? (__global uchar*)dst_v_ptrs[m] : dst_v_single) + off;

  if ((((ulong)sk) | ((ulong)sv) | ((ulong)dk) | ((ulong)dv) |
       (ulong)row_bytes) & 15ul) {
    for (int i = tid; i < row_bytes; i += 128) {
      dk[i] = sk[i];
      dv[i] = sv[i];
    }
  } else {
    int n16 = row_bytes >> 4;
    __global const uint4* sk4 = (__global const uint4*)sk;
    __global const uint4* sv4 = (__global const uint4*)sv;
    __global uint4* dk4 = (__global uint4*)dk;
    __global uint4* dv4 = (__global uint4*)dv;
    for (int i = tid; i < n16; i += 128) {
      dk4[i] = sk4[i];
      dv4[i] = sv4[i];
    }
  }
}

#endif  // ANNUL_MUSE_EXTRAS_ZE_CL
