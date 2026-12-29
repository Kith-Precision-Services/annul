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
  __local float s16[4][16];
  __local float sW[4][32];

  int sg = tid >> 4;
  int lane = tid & 15;
  __global const float4* q4_0 = (__global const float4*)(query + (size_t)0 * (size_t)D);
  __global const float4* q4_1 = (__global const float4*)(query + (size_t)1 * (size_t)D);
  __global const float4* q4_2 = (__global const float4*)(query + (size_t)2 * (size_t)D);
  __global const float4* q4_3 = (__global const float4*)(query + (size_t)3 * (size_t)D);

  for (int s = 0; s < S; ++s) {
    __global const float4* st4 = (__global const float4*)(
        states + ((size_t)s * (size_t)M + (size_t)m) * (size_t)D);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = tid; i < d4; i += 256) {
      float4 sv = st4[i];
      float4 q0 = q4_0[i];
      float4 q1 = q4_1[i];
      float4 q2 = q4_2[i];
      float4 q3 = q4_3[i];
      d0 = fma(sv.x, q0.x, fma(sv.y, q0.y, fma(sv.z, q0.z, fma(sv.w, q0.w, d0))));
      d1 = fma(sv.x, q1.x, fma(sv.y, q1.y, fma(sv.z, q1.z, fma(sv.w, q1.w, d1))));
      d2 = fma(sv.x, q2.x, fma(sv.y, q2.y, fma(sv.z, q2.z, fma(sv.w, q2.w, d2))));
      d3 = fma(sv.x, q3.x, fma(sv.y, q3.y, fma(sv.z, q3.z, fma(sv.w, q3.w, d3))));
    }
    d0 = sub_group_reduce_add(d0);
    d1 = sub_group_reduce_add(d1);
    d2 = sub_group_reduce_add(d2);
    d3 = sub_group_reduce_add(d3);
    if (lane == 0) {
      s16[0][sg] = d0;
      s16[1][sg] = d1;
      s16[2][sg] = d2;
      s16[3][sg] = d3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4) {
      float tot = 0.0f;
      for (int w = 0; w < 16; ++w) tot += s16[tid][w];
      sW[tid][s] = tot * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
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

// M-tiled bottleneck projection z[M, R] = cat[M, 2D] @ down_w^T[R, 2D] (M >= 4).
// Xe2 XMX DPAS.f16 M-tiled loop controller down projection: out_z[M, R] = cat[M, 2D] @ down_w[R, 2D]^T.
// Supports deterministic split-K via gz = k_splits (k_splits == 1 writes out_z directly;
// k_splits > 1 writes slice ks into out_z[ks * M * R] for k_muse_loop_ctrl_down_reduce).
// Grid: ((R + 15) / 16, (M + 31) / 32, k_splits), Local: 64 (4 sg = 4 x 8 M-rows x 16 R-cols, 6 KiB SLM).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_down_m32(
    __global const float* cat,
    __global const float* down_w,
    __global float* out_z,
    int M,
    int R,
    int two_D) {
  int r_base = (int)get_group_id(0) * 16;
  int m_base = (int)get_group_id(1) * 32;
  int ks = (int)get_group_id(2);
  int k_splits = max(1, (int)get_num_groups(2));
  if (r_base >= R || m_base >= M || ks >= k_splits) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;     // 0..3 -> 8 M-rows each
  int lane = tid & 15;   // 0..15 -> 16 R-cols

  __local short __attribute__((aligned(16))) sCat[32][64];
  __local uint __attribute__((aligned(16))) sB[4][8][16];

  // Partition two_D across k_splits in 64-element aligned chunks.
  int n_kblk = (two_D + 63) >> 6;
  int blk_per_split = (n_kblk + k_splits - 1) / k_splits;
  int k_lo = min(two_D, (ks * blk_per_split) << 6);
  int k_hi = min(two_D, ((ks + 1) * blk_per_split) << 6);

  int c_mr = tid >> 1;      // 0..31
  int c_half = (tid & 1) << 5; // 0 or 32
  int c_gm = m_base + c_mr;
  int c_valid = (c_gm < M);
  __global const float* cat_row = c_valid ? (cat + (size_t)c_gm * (size_t)two_D) : 0;

  int w_rr = tid >> 2;      // 0..15
  int w_kt = tid & 3;       // 0..3 (each loads 16 floats -> 8 packed f16 pairs)
  int w_gr = r_base + w_rr;
  int w_valid = (w_gr < R);
  __global const float* w_row = w_valid ? (down_w + (size_t)w_gr * (size_t)two_D) : 0;

  float8 acc = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (int k0 = k_lo; k0 < k_hi; k0 += 64) {
    // 1) Load cat[32, 64] -> FP16 into sCat[32][64] (coalesced float4 bursts).
    int kc0 = k0 + c_half;
    if (c_valid && (kc0 + 31 < k_hi)) {
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        float4 v = vload4(0, cat_row + kc0 + (q << 2));
        half4 h = convert_half4(v);
        short4 hs = as_short4(h);
        sCat[c_mr][c_half + (q << 2) + 0] = hs.x;
        sCat[c_mr][c_half + (q << 2) + 1] = hs.y;
        sCat[c_mr][c_half + (q << 2) + 2] = hs.z;
        sCat[c_mr][c_half + (q << 2) + 3] = hs.w;
      }
    } else {
      for (int j = 0; j < 32; ++j) {
        float fv = (c_valid && (kc0 + j < k_hi)) ? cat_row[kc0 + j] : 0.0f;
        sCat[c_mr][c_half + j] = as_short((half)fv);
      }
    }
    // 2) Load down_w[16, 64] -> packed FP16 pairs into bank-conflict-free sB[4][8][16].
    int kw0 = k0 + (w_kt << 4);
    if (w_valid && (kw0 + 15 < k_hi)) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 v = vload4(0, w_row + kw0 + (q << 2));
        ushort4 hu = as_ushort4(convert_half4(v));
        sB[w_kt][2 * q + 0][w_rr] = (uint)hu.x | ((uint)hu.y << 16u);
        sB[w_kt][2 * q + 1][w_rr] = (uint)hu.z | ((uint)hu.w << 16u);
      }
    } else {
      for (int j = 0; j < 8; ++j) {
        float f0 = (w_valid && (kw0 + 2 * j + 0 < k_hi)) ? w_row[kw0 + 2 * j + 0] : 0.0f;
        float f1 = (w_valid && (kw0 + 2 * j + 1 < k_hi)) ? w_row[kw0 + 2 * j + 1] : 0.0f;
        sB[w_kt][j][w_rr] = (uint)as_ushort((half)f0) | ((uint)as_ushort((half)f1) << 16u);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int mb = sg << 3;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      int kc = (kt << 4) + lane;
      short8 a = (short8)(
          sCat[mb + 0][kc], sCat[mb + 1][kc], sCat[mb + 2][kc], sCat[mb + 3][kc],
          sCat[mb + 4][kc], sCat[mb + 5][kc], sCat[mb + 6][kc], sCat[mb + 7][kc]);
      int8 b = as_int8((uint8)(
          sB[kt][0][lane], sB[kt][1][lane], sB[kt][2][lane], sB[kt][3][lane],
          sB[kt][4][lane], sB[kt][5][lane], sB[kt][6][lane], sB[kt][7][lane]));
      acc = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int gr = r_base + lane;
  if (gr < R) {
    size_t slice_off = (k_splits > 1) ? ((size_t)ks * (size_t)M * (size_t)R) : 0u;
    float av[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
    int gm0 = m_base + (sg << 3);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int gm = gm0 + r;
      if (gm < M) out_z[slice_off + (size_t)gm * (size_t)R + (size_t)gr] = av[r];
    }
  }
}

// Deterministic Split-K reduce for k_muse_loop_ctrl_down_m32 when k_splits > 1.
// Grid: ((M * R + 255) / 256, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_down_reduce(
    __global const float* z_part,
    __global float* out_z,
    int total_elems,
    int k_splits) {
  int idx = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  if (idx >= total_elems) return;
  float sum = 0.0f;
  size_t stride = (size_t)total_elems;
  for (int ks = 0; ks < k_splits; ++ks) {
    sum += z_part[(size_t)ks * stride + (size_t)idx];
  }
  out_z[(size_t)idx] = sum;
}

// Fused single-pass RMS-norm + bottleneck projection (M >= 4, 1 <= R <= 64, (D & 3) == 0):
//   z[m, r] = inv_x[m] * dot(x[m], W[r, 0..D)) + inv_m[m] * dot(msg[m], W[r, D..2D))
// Eliminates the [M, 2*D] FP32 loop_cat DRAM write and re-reads across R/16 down_m32 tiles.
// Tiles: M=32, R=64, K=32, 2x4 outputs/thread, 12.6 KiB SLM (16 SIMD16 subgroups, 0 spills).
inline void ze_loop_ctrl_prep_down_load_w(
    __global const float* w_row,
    int s_r,
    int kc,
    int d_end,
    int k_off,
    __local float sW[64][33]) {
  if (w_row != 0 && (kc + 3 < d_end)) {
    float4 wv = vload4(0, w_row + kc);
    sW[s_r][k_off + 0] = wv.x;
    sW[s_r][k_off + 1] = wv.y;
    sW[s_r][k_off + 2] = wv.z;
    sW[s_r][k_off + 3] = wv.w;
  } else {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      sW[s_r][k_off + j] = (w_row != 0 && (kc + j < d_end)) ? w_row[kc + j] : 0.0f;
    }
  }
}

inline void ze_loop_ctrl_prep_down_half(
    __global const float* src,
    __global const float* down_w,
    int w_d_off,
    int d_beg,
    int d_end,
    int c_mr,
    int c_k4,
    int c_gm,
    int c_valid_m,
    int out_mr0,
    int out_rc0,
    int R,
    int D,
    int two_D,
    __local float sX[32][33],
    __local float sW[64][33],
    float acc[2][4],
    float* out_row_ss) {
  float row_ss = 0.0f;
  int k_off = c_k4 << 2;
  __global const float* src_row = c_valid_m ? (src + (size_t)c_gm * (size_t)D) : 0;
  __global const float* w0_row =
      (c_mr < R) ? (down_w + (size_t)c_mr * (size_t)two_D + (size_t)w_d_off) : 0;
  __global const float* w1_row =
      (c_mr + 32 < R) ? (down_w + (size_t)(c_mr + 32) * (size_t)two_D + (size_t)w_d_off) : 0;

  __attribute__((opencl_unroll_hint(1)))
  for (int d0 = d_beg; d0 < d_end; d0 += 32) {
    int kc = d0 + k_off;
    float sx = 0.0f;
    if (c_valid_m && (kc + 3 < d_end)) {
      float4 xv = vload4(0, src_row + kc);
      sX[c_mr][k_off + 0] = xv.x;
      sX[c_mr][k_off + 1] = xv.y;
      sX[c_mr][k_off + 2] = xv.z;
      sX[c_mr][k_off + 3] = xv.w;
      sx = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float vv = (c_valid_m && (kc + j < d_end)) ? src_row[kc + j] : 0.0f;
        sX[c_mr][k_off + j] = vv;
        sx = fma(vv, vv, sx);
      }
    }
    // 8-lane butterfly within each half of SIMD16 (lanes 0..7 and 8..15 stay disjoint).
    sx += intel_sub_group_shuffle_xor(sx, 4u);
    sx += intel_sub_group_shuffle_xor(sx, 2u);
    sx += intel_sub_group_shuffle_xor(sx, 1u);
    if (c_k4 == 0 && c_valid_m) row_ss += sx;
    ze_loop_ctrl_prep_down_load_w(w0_row, c_mr, kc, d_end, k_off, sW);
    ze_loop_ctrl_prep_down_load_w(w1_row, c_mr + 32, kc, d_end, k_off, sW);
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float x0 = sX[out_mr0][k];
      float x1 = sX[out_mr0 + 16][k];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float wv = sW[out_rc0 + (c << 4)][k];
        acc[0][c] = fma(x0, wv, acc[0][c]);
        acc[1][c] = fma(x1, wv, acc[1][c]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  *out_row_ss = row_ss;
}

inline void ze_loop_ctrl_prep_down_m32_r64_impl(
    __global const float* x,
    __global const float* msg,
    __global const float* down_w,
    __global float* out_buf,
    __global float* ss_part,
    int M,
    int R,
    int D,
    float eps,
    int is_splitk,
    __local float sX[32][33],
    __local float sW[64][33],
    __local float sSSx[32],
    __local float sSSm[32]) {
  int m_base = (int)get_group_id(1) * 32;
  if (m_base >= M || R <= 0 || R > 64 || D <= 0) return;

  int tid = (int)get_local_id(0);
  int c_mr = tid >> 3;
  int c_k4 = tid & 7;
  int out_mr0 = tid >> 4;
  int out_rc0 = tid & 15;
  int c_gm = m_base + c_mr;
  int c_valid_m = (c_gm < M);
  int two_D = D << 1;

  int d_beg = 0;
  int d_end = D;
  if (is_splitk != 0) {
    int k_splits = max(1, (int)get_num_groups(2));
    int k_sid = (int)get_group_id(2);
    int n_d32 = (D + 31) >> 5;
    int chunk_d32 = (n_d32 + k_splits - 1) / k_splits;
    d_beg = min(D, (k_sid * chunk_d32) << 5);
    d_end = min(D, ((k_sid + 1) * chunk_d32) << 5);
  }

  float acc_x[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  float acc_m[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  float row_ssx = 0.0f;
  float row_ssm = 0.0f;
  ze_loop_ctrl_prep_down_half(
      x, down_w, 0, d_beg, d_end, c_mr, c_k4, c_gm, c_valid_m, out_mr0, out_rc0,
      R, D, two_D, sX, sW, acc_x, &row_ssx);
  ze_loop_ctrl_prep_down_half(
      msg, down_w, D, d_beg, d_end, c_mr, c_k4, c_gm, c_valid_m, out_mr0, out_rc0,
      R, D, two_D, sX, sW, acc_m, &row_ssm);

  if (is_splitk != 0) {
    size_t k_splits = (size_t)max(1, (int)get_num_groups(2));
    size_t k_sid = (size_t)get_group_id(2);
    size_t plane = k_splits * (size_t)M * (size_t)R;
    size_t base = k_sid * (size_t)M * (size_t)R;
    if (c_k4 == 0 && c_valid_m) {
      size_t ss_plane = k_splits * (size_t)M;
      size_t ss_idx = k_sid * (size_t)M + (size_t)c_gm;
      ss_part[ss_idx] = row_ssx;
      ss_part[ss_plane + ss_idx] = row_ssm;
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int gm = m_base + out_mr0 + (j << 4);
      if (gm < M) {
        size_t roff = base + (size_t)gm * (size_t)R;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          int gr = out_rc0 + (c << 4);
          if (gr < R) {
            out_buf[roff + (size_t)gr] = acc_x[j][c];
            out_buf[plane + roff + (size_t)gr] = acc_m[j][c];
          }
        }
      }
    }
  } else {
    if (c_k4 == 0 && c_valid_m) {
      sSSx[c_mr] = row_ssx;
      sSSm[c_mr] = row_ssm;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_d = 1.0f / (float)D;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int lr = out_mr0 + (j << 4);
      int gm = m_base + lr;
      if (gm < M) {
        float ix = rsqrt(sSSx[lr] * inv_d + eps);
        float im = rsqrt(sSSm[lr] * inv_d + eps);
        size_t roff = (size_t)gm * (size_t)R;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          int gr = out_rc0 + (c << 4);
          if (gr < R) {
            out_buf[roff + (size_t)gr] = fma(acc_x[j][c], ix, acc_m[j][c] * im);
          }
        }
      }
    }
  }
}

// Grid: (1, (M + 31) / 32, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_prep_down_m32_r64(
    __global const float* x,
    __global const float* msg,
    __global const float* down_w,
    __global float* out_z,
    int M,
    int R,
    int D,
    float eps) {
  __local float sX[32][33];
  __local float sW[64][33];
  __local float sSSx[32];
  __local float sSSm[32];
  ze_loop_ctrl_prep_down_m32_r64_impl(
      x, msg, down_w, out_z, 0, M, R, D, eps, 0, sX, sW, sSSx, sSSm);
}

// Grid: (1, (M + 31) / 32, k_splits), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_prep_down_m32_r64_splitk(
    __global const float* x,
    __global const float* msg,
    __global const float* down_w,
    __global float* partials,
    __global float* ss_part,
    int M,
    int R,
    int D,
    float eps) {
  __local float sX[32][33];
  __local float sW[64][33];
  __local float sSSx[32];
  __local float sSSm[32];
  ze_loop_ctrl_prep_down_m32_r64_impl(
      x, msg, down_w, partials, ss_part, M, R, D, eps, 1, sX, sW, sSSx, sSSm);
}

// Deterministic Split-K reducer for k_muse_loop_ctrl_prep_down_m32_r64_splitk.
// Grid: (M, 1, 1), Local: 64.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_prep_down_r64_reduce(
    __global const float* partials,
    __global const float* ss_part,
    __global float* out_z,
    int M,
    int R,
    int D,
    int k_splits,
    float eps) {
  int m = (int)get_group_id(0);
  int r = (int)get_local_id(0);
  if (m >= M || R <= 0 || R > 64 || D <= 0) return;

  __local float sInvX;
  __local float sInvM;
  if (r == 0) {
    size_t ss_plane = (size_t)k_splits * (size_t)M;
    float ssx = 0.0f, ssm = 0.0f;
    for (int s = 0; s < k_splits; ++s) {
      size_t idx = (size_t)s * (size_t)M + (size_t)m;
      ssx += ss_part[idx];
      ssm += ss_part[ss_plane + idx];
    }
    float inv_d = 1.0f / (float)D;
    sInvX = rsqrt(ssx * inv_d + eps);
    sInvM = rsqrt(ssm * inv_d + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (r < R) {
    size_t stride = (size_t)M * (size_t)R;
    size_t plane = (size_t)k_splits * stride;
    size_t base = (size_t)m * (size_t)R + (size_t)r;
    float sx = 0.0f, sm = 0.0f;
    for (int s = 0; s < k_splits; ++s) {
      size_t off = (size_t)s * stride + base;
      sx += partials[off];
      sm += partials[plane + off];
    }
    out_z[base] = fma(sx, sInvX, sm * sInvM);
  }
}

// Xe2 XMX DPAS.f16 M-tiled gain & forget gate apply (M >= 4).
// Grid: ((D + 31) / 32, (M + 31) / 32, 1), Local: 128 (8 sg = 4 M-chunks x 2 D-chunks, 6 KiB SLM).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_ctrl_apply_m32(
    __global const float* x,
    __global const float* msg,
    __global const float* z,
    __global const float* gain_w,
    __global const float* forget_w,
    __global float* out,
    int M,
    int D,
    int R) {
  int d_base = (int)get_group_id(0) * 32;
  int m_base = (int)get_group_id(1) * 32;
  if (d_base >= D || m_base >= M) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int sg_d = sg & 1;     // 0..1 -> 16 D-cols each
  int sg_m = sg >> 1;    // 0..3 -> 8 M-rows each

  __local short __attribute__((aligned(16))) sZ[32][32];
  __local uint __attribute__((aligned(16))) sBG[2][2][8][16];
  __local uint __attribute__((aligned(16))) sBF[2][2][8][16];

  int z_mr = tid >> 2;         // 0..31
  int z_r8 = (tid & 3) << 3;   // 0, 8, 16, 24
  int z_gm = m_base + z_mr;
  int z_valid = (z_gm < M);
  __global const float* z_row = z_valid ? (z + (size_t)z_gm * (size_t)R) : 0;

  int w_dl = tid >> 2;         // 0..31
  int w_dh = w_dl >> 4;        // 0..1
  int w_d16 = w_dl & 15;       // 0..15
  int w_rt = (tid >> 1) & 1;   // 0..1 (16-elem half of R_TILE=32)
  int w_jh = (tid & 1) << 2;   // 0 or 4 (4 uint pairs = 8 floats)
  int w_gd = d_base + w_dl;
  int w_valid = (w_gd < D);
  __global const float* g_row = w_valid ? (gain_w + (size_t)w_gd * (size_t)R) : 0;
  __global const float* f_row = w_valid ? (forget_w + (size_t)w_gd * (size_t)R) : 0;

  float8 accG = (float8)(0.0f);
  float8 accF = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int r0 = 0; r0 < R; r0 += 32) {
    int zr0 = r0 + z_r8;
    if (z_valid && (zr0 + 7 < R)) {
      float4 v0 = vload4(0, z_row + zr0);
      float4 v1 = vload4(0, z_row + zr0 + 4);
      short4 h0 = as_short4(convert_half4(v0));
      short4 h1 = as_short4(convert_half4(v1));
      sZ[z_mr][z_r8 + 0] = h0.x; sZ[z_mr][z_r8 + 1] = h0.y;
      sZ[z_mr][z_r8 + 2] = h0.z; sZ[z_mr][z_r8 + 3] = h0.w;
      sZ[z_mr][z_r8 + 4] = h1.x; sZ[z_mr][z_r8 + 5] = h1.y;
      sZ[z_mr][z_r8 + 6] = h1.z; sZ[z_mr][z_r8 + 7] = h1.w;
    } else {
      for (int j = 0; j < 8; ++j) {
        float fv = (z_valid && (zr0 + j < R)) ? z_row[zr0 + j] : 0.0f;
        sZ[z_mr][z_r8 + j] = as_short((half)fv);
      }
    }

    int wr0 = r0 + (w_rt << 4) + (w_jh << 1);
    if (w_valid && (wr0 + 7 < R)) {
      float4 gv0 = vload4(0, g_row + wr0);
      float4 gv1 = vload4(0, g_row + wr0 + 4);
      ushort4 gh0 = as_ushort4(convert_half4(gv0));
      ushort4 gh1 = as_ushort4(convert_half4(gv1));
      sBG[w_dh][w_rt][w_jh + 0][w_d16] = (uint)gh0.x | ((uint)gh0.y << 16u);
      sBG[w_dh][w_rt][w_jh + 1][w_d16] = (uint)gh0.z | ((uint)gh0.w << 16u);
      sBG[w_dh][w_rt][w_jh + 2][w_d16] = (uint)gh1.x | ((uint)gh1.y << 16u);
      sBG[w_dh][w_rt][w_jh + 3][w_d16] = (uint)gh1.z | ((uint)gh1.w << 16u);

      float4 fv0 = vload4(0, f_row + wr0);
      float4 fv1 = vload4(0, f_row + wr0 + 4);
      ushort4 fh0 = as_ushort4(convert_half4(fv0));
      ushort4 fh1 = as_ushort4(convert_half4(fv1));
      sBF[w_dh][w_rt][w_jh + 0][w_d16] = (uint)fh0.x | ((uint)fh0.y << 16u);
      sBF[w_dh][w_rt][w_jh + 1][w_d16] = (uint)fh0.z | ((uint)fh0.w << 16u);
      sBF[w_dh][w_rt][w_jh + 2][w_d16] = (uint)fh1.x | ((uint)fh1.y << 16u);
      sBF[w_dh][w_rt][w_jh + 3][w_d16] = (uint)fh1.z | ((uint)fh1.w << 16u);
    } else {
      for (int j = 0; j < 4; ++j) {
        int r_a = wr0 + 2 * j;
        int r_b = r_a + 1;
        float ga = (w_valid && r_a < R) ? g_row[r_a] : 0.0f;
        float gb = (w_valid && r_b < R) ? g_row[r_b] : 0.0f;
        sBG[w_dh][w_rt][w_jh + j][w_d16] = (uint)as_ushort((half)ga) | ((uint)as_ushort((half)gb) << 16u);
        float fa = (w_valid && r_a < R) ? f_row[r_a] : 0.0f;
        float fb = (w_valid && r_b < R) ? f_row[r_b] : 0.0f;
        sBF[w_dh][w_rt][w_jh + j][w_d16] = (uint)as_ushort((half)fa) | ((uint)as_ushort((half)fb) << 16u);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int mb = sg_m << 3;
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
      int rc = (rt << 4) + lane;
      short8 a = (short8)(
          sZ[mb + 0][rc], sZ[mb + 1][rc], sZ[mb + 2][rc], sZ[mb + 3][rc],
          sZ[mb + 4][rc], sZ[mb + 5][rc], sZ[mb + 6][rc], sZ[mb + 7][rc]);
      int8 bg = as_int8((uint8)(
          sBG[sg_d][rt][0][lane], sBG[sg_d][rt][1][lane], sBG[sg_d][rt][2][lane], sBG[sg_d][rt][3][lane],
          sBG[sg_d][rt][4][lane], sBG[sg_d][rt][5][lane], sBG[sg_d][rt][6][lane], sBG[sg_d][rt][7][lane]));
      int8 bf = as_int8((uint8)(
          sBF[sg_d][rt][0][lane], sBF[sg_d][rt][1][lane], sBF[sg_d][rt][2][lane], sBF[sg_d][rt][3][lane],
          sBF[sg_d][rt][4][lane], sBF[sg_d][rt][5][lane], sBF[sg_d][rt][6][lane], sBF[sg_d][rt][7][lane]));
      accG = intel_sub_group_f16_f16_matrix_mad_k16(a, bg, accG);
      accF = intel_sub_group_f16_f16_matrix_mad_k16(a, bf, accF);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int gd = d_base + (sg_d << 4) + lane;
  if (gd < D) {
    float gv[8] = {accG.s0, accG.s1, accG.s2, accG.s3, accG.s4, accG.s5, accG.s6, accG.s7};
    float fv[8] = {accF.s0, accF.s1, accF.s2, accF.s3, accF.s4, accF.s5, accF.s6, accF.s7};
    int gm0 = m_base + (sg_m << 3);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int gm = gm0 + r;
      if (gm < M) {
        size_t idx = (size_t)gm * (size_t)D + (size_t)gd;
        float xv = x[idx];
        float mv = msg[idx];
        float g = tanh(gv[r]);
        float f = tanh(fv[r]);
        out[idx] = xv - f * xv + g * mv;
      }
    }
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

// Per-token selective loop compaction: gather M_act rows [idx[i]] from src -> contiguous dst [M_act, D].
// Grid: (M_act, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_gather_rows_f32(
    __global const float* src,
    __global float* dst,
    __global const int* idx,
    int M_act,
    int D) {
  int i = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (i >= M_act || D <= 0) return;
  int src_row = idx[i];
  __global const float* s = src + (size_t)src_row * (size_t)D;
  __global float* d = dst + (size_t)i * (size_t)D;
  if ((D & 3) == 0) {
    int d4 = D >> 2;
    __global const float4* s4 = (__global const float4*)s;
    __global float4* d4p = (__global float4*)d;
    for (int c = tid; c < d4; c += 256) d4p[c] = s4[c];
  } else {
    for (int c = tid; c < D; c += 256) d[c] = s[c];
  }
}

// Per-token selective loop compaction: scatter M_act rows from contiguous src [M_act, D] -> dst[idx[i] * dst_stride].
// Grid: (M_act, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_loop_scatter_rows(
    __global const float* src,
    __global float* dst_f32,
    __global ushort* dst_f16,
    __global const int* idx,
    int M_act,
    int D,
    int dst_stride) {
  int i = (int)get_group_id(0);
  int tid = (int)get_local_id(0);
  if (i >= M_act || D <= 0) return;
  int dst_row = idx[i];
  __global const float* s = src + (size_t)i * (size_t)D;
  size_t dst_off = (size_t)dst_row * (size_t)dst_stride;
  if (dst_f32 && !dst_f16 && ((D & 3) == 0) && ((dst_stride & 3) == 0)) {
    int d4 = D >> 2;
    __global const float4* s4 = (__global const float4*)s;
    __global float4* d4p = (__global float4*)(dst_f32 + dst_off);
    for (int c = tid; c < d4; c += 256) d4p[c] = s4[c];
    return;
  }
  __global float* df = dst_f32 ? (dst_f32 + dst_off) : 0;
  __global ushort* dh = dst_f16 ? (dst_f16 + dst_off) : 0;
  for (int c = tid; c < D; c += 256) {
    float v = s[c];
    if (df) df[c] = v;
    if (dh) dh[c] = ze_f32_to_f16(v);
  }
}

// ---------------------------------------------------------------------------
// 5. GPU-Resident 64-Node Speculative Tree & DFlash-2 Batch Kernels
//    Exact ABI match to muse_tree_spec.hpp (MuseTreeVerifyPlanDev = 1136 B,
//    MuseDFlash2TreeBuildArgs = 304 B) and muse_aql_kernels.hpp.
// ---------------------------------------------------------------------------

#define ZE_MAX_TREE_NODES 64
#define ZE_TREE_CARRY_TOPK 16
#define ZE_MAX_SEL_TOPK 32

#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double ze_f64_t;
#define ZE_LOG_F64(x) log(x)
#define ZE_EXP_F64(x) exp(x)
#define ZE_F64_C(x) (x)
#define ZE_F64_MIN (-1e300)
#else
typedef float ze_f64_t;
#define ZE_LOG_F64(x) log(x)
#define ZE_EXP_F64(x) exp(x)
#define ZE_F64_C(x) (x##f)
#define ZE_F64_MIN (-1e30f)
#endif

inline ulong ze_splitmix64(ulong x) {
  x += 0x9e3779b97f4a7c15ul;
  x = (x ^ (x >> 30ul)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27ul)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31ul);
}

inline ze_f64_t ze_keyed_gumbel_noise(ulong seed, int pos, int token_id) {
  ulong h = seed ^ 0x517cc1b727220a95ul;
  h = ze_splitmix64(h ^ ((ulong)(uint)pos * 0x9e3779b97f4a7c15ul));
  h = ze_splitmix64(h ^ (ulong)(uint)token_id);
#ifdef cl_khr_fp64
  double u = ((double)(h >> 11ul) + 0.5) / (double)(1ul << 53ul);
  return -log(-log(u));
#else
  float u = ((float)(uint)(h >> 40ul) + 0.5f) / (float)(1u << 24u);
  return -log(-log(u));
#endif
}

inline int ze_sv_better(float av, int aid, float bv, int bid) {
  return (av != bv) ? (av > bv) : (aid < bid);
}

inline int ze_sv_better_f64(ze_f64_t av, int aid, ze_f64_t bv, int bid) {
  return (av != bv) ? (av > bv) : (aid < bid);
}

// 256-thread (16 x simd16) argmax reduction with smallest-id tie-break.
inline void ze_sv_pick_best(
    float bv, int bi, int bidx, int bhave,
    __local float* s_rv, __local int* s_ri, __local int* s_rx, __local int* s_rh,
    int tid, int lane, int sg) {
  #pragma unroll
  for (uint off = 8u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_down(bv, bv, off);
    int oi = intel_sub_group_shuffle_down(bi, bi, off);
    int ox = intel_sub_group_shuffle_down(bidx, bidx, off);
    int oh = intel_sub_group_shuffle_down(bhave, bhave, off);
    if (oh != 0 && (bhave == 0 || ze_sv_better(ov, oi, bv, bi))) {
      bv = ov; bi = oi; bidx = ox; bhave = 1;
    }
  }
  if (lane == 0) {
    s_rv[sg] = bv; s_ri[sg] = bi; s_rx[sg] = bidx; s_rh[sg] = bhave;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float gv = -INFINITY; int gi = 0; int gx = 0; int gh = 0;
    for (int w = 0; w < 16; ++w) {
      if (s_rh[w] != 0 && (gh == 0 || ze_sv_better(s_rv[w], s_ri[w], gv, gi))) {
        gv = s_rv[w]; gi = s_ri[w]; gx = s_rx[w]; gh = 1;
      }
    }
    s_rv[0] = gv; s_ri[0] = gi; s_rx[0] = gx; s_rh[0] = gh;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

typedef struct __attribute__((packed)) {
  ulong ids;
  ulong logits;
  ulong counts;
  ulong out_keep;
  ulong out_path;
  ulong out_summary;
  ulong gumbel_seed;
  int id_stride;
  int n_nodes;
  int eos_id;
  int eot_id;
  int max_accept;
  int carry_top_k;
  float temperature;
  float top_p;
  float min_p;
  int top_k;
  int greedy;
  int coupled_gumbel;
  int row_offset;
  int _pad0;
  int parent[ZE_MAX_TREE_NODES];
  int token_ids[ZE_MAX_TREE_NODES];
  int logical_pos[ZE_MAX_TREE_NODES];
  float pre_u[ZE_MAX_TREE_NODES];
} ZeMuseTreeVerifyPlanDev;

typedef struct __attribute__((packed)) {
  ulong topk_vals;
  ulong topk_ids;
  ulong hproj;
  ulong pred_cb_bf16;
  ulong succ_cb_bf16;
  ulong out_tok_ids;
  ulong out_rope_pos;
  ulong out_kv_write_pos;
  ulong out_ancestry;
  ulong out_row_base_pos;
  ulong out_row_tail_off;
  ulong out_row_tail_len;
  ulong out_gm_base_pos;
  ulong out_gm_seq_len;
  ulong out_verify_plan;
  ulong out_force_ids;
  ulong out_n_force;
  ulong out_gm_n_splits;
  ulong gumbel_seed;
  int anchor_tok;
  int base_pos;
  int n_draft;
  int draft_row_offset;
  int k_top;
  int sel_rank;
  int vocab_size;
  int max_nodes;
  int slot_rows;
  int row_offset;
  int greedy;
  int coupled_gumbel;
  float temperature;
  float edge_sigma;
  int max_depth;
  int write_scalars;
  float top_p;
  float min_p;
  int verify_n_splits;
  float lt_tau;
  int spine_max_depth;
  float spine_min_cum_logp;
  int seed_spine_len;
  int seed_spine_toks[15];
} ZeMuseDFlash2TreeBuildArgs;
typedef char ze_muse_df_build_args_size_check[(sizeof(ZeMuseDFlash2TreeBuildArgs) == 304) ? 1 : -1];

inline int ze_tree_should_filter_nucleus(float top_p, float min_p) {
  return (top_p > 0.0f && top_p < 0.9999f) || (min_p > 0.0f);
}

inline uint ze_tree_nucleus_keep_mask(
    __local const float* scores,
    __local const int* toks,
    __local const ze_f64_t* exp_vals,
    ze_f64_t sum_e,
    int count,
    float top_p,
    float min_p,
    __local int* ord_buf) {
  if (count <= 0) return 0u;
  for (int i = 0; i < count; ++i) {
    int pos = i;
    while (pos > 0) {
      int prev = ord_buf[pos - 1];
      int better = (scores[i] > scores[prev]) ||
                   (scores[i] == scores[prev] && toks[i] < toks[prev]);
      if (!better) break;
      ord_buf[pos] = prev;
      --pos;
    }
    ord_buf[pos] = i;
  }
  int keep_k = count;
  if (count > 1 && sum_e > ZE_F64_C(0.0) && ze_tree_should_filter_nucleus(top_p, min_p)) {
    ze_f64_t inv_sum_e = ZE_F64_C(1.0) / sum_e;
    ze_f64_t p_max = exp_vals[ord_buf[0]] * inv_sum_e;
    if (min_p > 0.0f && keep_k > 1) {
      ze_f64_t thresh = (ze_f64_t)min_p * p_max;
      int mp = 1;
      while (mp < keep_k && (exp_vals[ord_buf[mp]] * inv_sum_e) >= thresh) ++mp;
      keep_k = mp;
    }
    if (top_p > 0.0f && top_p < 0.9999f && keep_k > 1) {
      ze_f64_t ktot = ZE_F64_C(0.0);
      for (int i = 0; i < keep_k; ++i) ktot += exp_vals[ord_buf[i]];
      ze_f64_t inv_ktot = ZE_F64_C(1.0) / ((ktot > ZE_F64_C(1e-30)) ? ktot : ZE_F64_C(1e-30));
      ze_f64_t cum = ZE_F64_C(0.0);
      for (int i = 0; i < keep_k; ++i) {
        cum += exp_vals[ord_buf[i]] * inv_ktot;
        if (cum >= (ze_f64_t)top_p) { keep_k = i + 1; break; }
      }
    }
  }
  uint mask = 0u;
  for (int i = 0; i < keep_k; ++i) mask |= (1u << (uint)ord_buf[i]);
  return mask;
}

// The k best of a row's cnt scores, best first, equal ones by the smaller id, without those 20 or more below the best (cut) when scaled
// by inv_t. Every lane counts how many stand before each of its own, in place of k rounds that each look for the next best.
// Returns how many there are. All 256 lanes must call it; cnt <= 2048.
inline int ze_sv_top_by_count(
    __global const float* lg, __global const int* ids, int cnt, int k, float inv_t, float cut,
    __local float* top_v, __local int* top_id, __local float* s_rv, __local int* s_n,
    __local float* c_v, __local int* c_id, __local int* c_at, int tid, int lane, int sg) {
  float pv[8]; int pid[8];
  float mx = -INFINITY;
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    int i = tid + (q << 8);
    pv[q] = (i < cnt) ? lg[i] : NAN;
    pid[q] = (i < cnt) ? ids[i] : 0;
    if (isfinite(pv[q])) mx = fmax(mx, pv[q]);
    c_v[i] = -INFINITY;
  }
  mx = sub_group_reduce_max(mx);
  if (lane == 0) s_rv[sg] = mx;
  if (tid == 0) *s_n = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  mx = sub_group_reduce_max(s_rv[lane]);
  if (!isfinite(mx)) return 0;
  int mine = 0;
  uint has = 0u;
  #pragma unroll
  for (int q = 0; q < 8; ++q) if (isfinite(pv[q]) && !((pv[q] - mx) * inv_t <= cut)) { has |= 1u << q; ++mine; }
  int at = sub_group_scan_exclusive_add(mine), all = sub_group_reduce_add(mine);
  int base = (lane == 0) ? atomic_add(s_n, all) : 0;
  at += sub_group_broadcast(base, 0);
  #pragma unroll
  for (int q = 0; q < 8; ++q) if ((has >> q) & 1u) { c_v[at] = pv[q]; c_id[at] = pid[q]; c_at[at] = tid + (q << 8); ++at; }
  barrier(CLK_LOCAL_MEM_FENCE);
  int n = *s_n;
  for (int i0 = 0; i0 < n; i0 += 256) {
    int i = i0 + tid, here = i < n;
    float v = here ? c_v[i] : NAN;
    int id = here ? c_id[i] : 0, ix = here ? c_at[i] : 0, before = 0;
    for (int j = 0; j < n; j += 16) {
      float16 ov = vload16(0, c_v + j);
      int16 oi = vload16(0, c_id + j), ox = vload16(0, c_at + j);
      int16 m = (ov > (float16)(v)) | ((ov == (float16)(v)) & ((oi < (int16)(id)) | ((oi == (int16)(id)) & (ox < (int16)(ix)))));
      int8 m8 = m.lo + m.hi; int4 m4 = m8.lo + m8.hi; before -= m4.x + m4.y + m4.z + m4.w;
    }
    if (here && before < k) { top_v[before] = v; top_id[before] = id; }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  return min(n, k);
}

// Grid: (writers, 1, 1), Block: 256. args: one plan a writer, side by side; each group checks its own.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_tree_coupled_verify_wave(
    __global const ZeMuseTreeVerifyPlanDev* args) {
  __local float    s_v[2048 + 16];
  __local int      s_id[2048 + 16];
  __local int      s_at[2048 + 16];
  __local int      s_cand;
  __local float    s_top_v[256];
  __local ze_f64_t s_gumbel_z[256];
  __local int      s_top_id[256];
  __local float    s_rv[16];
  __local int      s_ri[16];
  __local int      s_rx[16];
  __local int      s_rh[16];
  __local int      s_cur_node, s_keep, s_n_acc, s_last_node, s_n_samp, s_fin_eos;
  __local int      s_done, s_n_top;
  __local float    s_max_l;
  __local int      s_path[ZE_MAX_TREE_NODES];
  __local int      s_emit[ZE_MAX_TREE_NODES];

  int tid = (int)get_local_id(0);
  int lane = tid & 15;
  int sg = tid >> 4;
  __global const ZeMuseTreeVerifyPlanDev* a = args + get_group_id(0);
  __global const int* ids = (__global const int*)a->ids;
  __global const float* logits = (__global const float*)a->logits;
  __global const int* counts = (__global const int*)a->counts;
  __global int* out_keep = (__global int*)a->out_keep;
  __global int* out_path = (__global int*)a->out_path;
  __global int* out_summary = (__global int*)a->out_summary;

  int n_nodes = clamp(a->n_nodes, 0, ZE_MAX_TREE_NODES);
  int max_acc = clamp(a->max_accept, 0, ZE_MAX_TREE_NODES);
  int id_stride = a->id_stride;
  if (tid == 0) {
    s_cur_node = 0; s_keep = 1; s_n_acc = 0; s_last_node = 0;
    s_n_samp = 0; s_fin_eos = 0;
    s_done = (n_nodes <= 0 || max_acc <= 0 || id_stride <= 0 || id_stride > 2048 ||
              ids == 0 || counts == 0) ? 1 : 0;
    s_path[0] = 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  int is_greedy = (a->greedy != 0 || a->temperature <= 1e-6f);
  float inv_t = is_greedy ? 0.0f : (1.0f / a->temperature);

  while (s_done == 0) {
    int cur = s_cur_node;
    int abs_row = a->row_offset + cur;
    int cnt = clamp(counts[abs_row], 0, id_stride);
    size_t row_off = (size_t)abs_row * (size_t)id_stride;
    __global const int* r_ids = ids + row_off;
    __global const float* r_lg = logits + row_off;

    int sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = -INFINITY; int bi = 0; int bidx = 0; int bhave = 0;
      for (int i = tid; i < cnt; i += 256) {
        float v = r_lg[i]; int id = r_ids[i];
        if (isfinite(v) && (bhave == 0 || ze_sv_better(v, id, bv, bi))) {
          bv = v; bi = id; bidx = i; bhave = 1;
        }
      }
      ze_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0) sampled_tok = (s_rh[0] != 0) ? s_ri[0] : 0;
    } else {
      int tk_raw = (a->top_k > 0) ? a->top_k : 256;
      int n_best = ze_sv_top_by_count(r_lg, r_ids, cnt, clamp(tk_raw, 1, min(cnt, 256)), inv_t, -20.0f, s_top_v, s_top_id,
                                      s_rv, &s_cand, s_v, s_id, s_at, tid, lane, sg);
      if (tid == 0) { s_n_top = n_best; s_max_l = (n_best > 0) ? s_top_v[0] : -INFINITY; }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (a->coupled_gumbel != 0 && tid < s_n_top) {
        int next_pos = a->logical_pos[cur] + 1;
        float diff_t = (s_top_v[tid] - s_max_l) * inv_t;
        s_gumbel_z[tid] = (ze_f64_t)diff_t + ze_keyed_gumbel_noise(a->gumbel_seed, next_pos, s_top_id[tid]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (tid == 0) {
        int n_top = s_n_top;
        if (n_top <= 0) {
          sampled_tok = 0;
        } else {
          int best_id = s_top_id[0];
          float max_l = s_max_l;
          float sum = 0.0f;
          for (int i = 0; i < n_top; ++i) {
            float p = exp((s_top_v[i] - max_l) * inv_t);
            s_top_v[i] = p; sum += p;
          }
          if (!(sum > 0.0f) || !isfinite(sum)) {
            sampled_tok = best_id;
          } else {
            int keep_k = n_top;
            if (a->min_p > 0.0f && keep_k > 1) {
              float thresh = a->min_p * s_top_v[0];
              int mp = 1;
              while (mp < keep_k && s_top_v[mp] >= thresh) ++mp;
              keep_k = mp;
            }
            if (a->top_p > 0.0f && a->top_p < 1.0f && keep_k > 1) {
              float ktot = 0.0f;
              for (int i = 0; i < keep_k; ++i) ktot += s_top_v[i];
              float inv_ktot = 1.0f / ((ktot > 1e-30f) ? ktot : 1e-30f);
              float cum = 0.0f;
              for (int i = 0; i < keep_k; ++i) {
                cum += s_top_v[i] * inv_ktot;
                if (cum >= a->top_p) { keep_k = i + 1; break; }
              }
            }
            if (a->coupled_gumbel != 0) {
              ze_f64_t best_z = ZE_F64_MIN;
              int win_id = s_top_id[0];
              for (int i = 0; i < keep_k; ++i) {
                if (i == 0 || ze_sv_better_f64(s_gumbel_z[i], s_top_id[i], best_z, win_id)) {
                  best_z = s_gumbel_z[i]; win_id = s_top_id[i];
                }
              }
              sampled_tok = win_id;
            } else {
              float ksum = 0.0f;
              for (int i = 0; i < keep_k; ++i) ksum += s_top_v[i];
              float r = a->pre_u[s_n_samp] * ksum;
              sampled_tok = s_top_id[keep_k - 1];
              for (int i = 0; i < keep_k; ++i) {
                r -= s_top_v[i];
                if (r <= 0.0f) { sampled_tok = s_top_id[i]; break; }
              }
            }
          }
        }
      }
    }

    if (tid == 0) {
      int ns = s_n_samp;
      s_emit[ns] = sampled_tok;
      s_n_samp = ns + 1;
      if (sampled_tok == a->eos_id || sampled_tok == a->eot_id) {
        s_fin_eos = 1; s_done = 1;
      } else if (ns + 1 >= max_acc) {
        s_done = 1;
      } else {
        int child = -1;
        for (int c = 1; c < n_nodes; ++c) {
          if (a->parent[c] == cur && a->token_ids[c] == sampled_tok) { child = c; break; }
        }
        if (child >= 0 && s_keep < ZE_MAX_TREE_NODES) {
          s_path[s_keep] = child;
          s_keep = s_keep + 1;
          s_n_acc = s_n_acc + 1;
          s_cur_node = child;
          s_last_node = child;
        } else {
          s_done = 1;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int carry_cnt = 0;
  if (a->carry_top_k > 0 && s_fin_eos == 0 && n_nodes > 0 && id_stride <= 2048) {
    int abs_ln = a->row_offset + s_last_node;
    int cnt = clamp(counts[abs_ln], 0, id_stride);
    size_t row_off = (size_t)abs_ln * (size_t)id_stride;
    int ck = min(min(a->carry_top_k, ZE_TREE_CARRY_TOPK), cnt);
    if (ck > 0) carry_cnt = ze_sv_top_by_count(logits + row_off, ids + row_off, cnt, ck, 1.0f, -INFINITY, s_top_v, s_top_id,
                                               s_rv, &s_cand, s_v, s_id, s_at, tid, lane, sg);
  }

  if (tid == 0) {
    int keep = s_keep; int ns = s_n_samp;
    if (out_keep) out_keep[0] = keep;
    if (out_path) { for (int i = 0; i < keep; ++i) out_path[i] = s_path[i]; }
    if (out_summary) {
      out_summary[0] = keep; out_summary[1] = s_n_acc; out_summary[2] = s_last_node;
      out_summary[3] = ns; out_summary[4] = s_fin_eos; out_summary[5] = carry_cnt;
      for (int i = 0; i < ZE_MAX_TREE_NODES; ++i) {
        out_summary[6 + i] = (i < keep) ? s_path[i] : 0;
        out_summary[70 + i] = (i < ns) ? s_emit[i] : 0;
      }
      for (int i = 0; i < ZE_TREE_CARRY_TOPK; ++i) {
        out_summary[134 + i] = (i < carry_cnt) ? s_top_id[i] : 0;
        out_summary[150 + i] = (i < carry_cnt) ? as_int(s_top_v[i]) : 0;
      }
    }
  }
}

// Grid: (C, 1, 1), Block: 256 (16 simd16 subgroups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash2_build_tree(
    __global const ZeMuseDFlash2TreeBuildArgs* args) {
  const int kPoolCap = 1024;
  __local float    s_cand_sc[1024];
  __local int      s_cand_tok[1024];
  __local short    s_cand_parent[1024];
  __local short    s_cand_depth[1024];
  __local int      s_node_tok[ZE_MAX_TREE_NODES];
  __local int      s_node_parent[ZE_MAX_TREE_NODES];
  __local int      s_node_depth[ZE_MAX_TREE_NODES];
  __local float    s_node_cum[ZE_MAX_TREE_NODES];
  __local ulong    s_node_mask[ZE_MAX_TREE_NODES];
  __local float    s_gated[256];
  __local float    s_edge_sc[ZE_MAX_SEL_TOPK];
  __local float    s_edge_lp[ZE_MAX_SEL_TOPK];
  __local ze_f64_t s_z[ZE_MAX_SEL_TOPK];
  __local ze_f64_t s_exp[ZE_MAX_SEL_TOPK];
  __local ze_f64_t s_gumbel[ZE_MAX_SEL_TOPK];
  __local int      s_edge_tok[ZE_MAX_SEL_TOPK];
  __local int      s_ord[ZE_MAX_SEL_TOPK];
  __local uint     s_keep_mask;
  __local int      s_u_cnt;
  __local float    s_max_s;
  __local ze_f64_t s_max_z;
  __local float    s_rv[16];
  __local int      s_ri[16];
  __local int      s_rd[16];
  __local int      s_rp[16];
  __local int      s_rx[16];
  __local int      s_n_nodes, s_pool_cnt, s_exp_u, s_done, s_spine_rem, s_spine_idx, s_seed_len;

  int tid = (int)get_local_id(0);
  int lane = tid & 15;
  int sg = tid >> 4;
  __global const ZeMuseDFlash2TreeBuildArgs* a = args + (int)get_group_id(0);
  __global const float* topk_vals = (__global const float*)a->topk_vals;
  __global const int* topk_ids = (__global const int*)a->topk_ids;
  __global const float* hproj = (__global const float*)a->hproj;
  __global const ushort* pred_cb = (__global const ushort*)a->pred_cb_bf16;
  __global const ushort* succ_cb = (__global const ushort*)a->succ_cb_bf16;

  int max_nodes = clamp(a->max_nodes, 1, ZE_MAX_TREE_NODES);
  int k_top = clamp(a->k_top, 1, ZE_MAX_SEL_TOPK);
  int n_draft = clamp(a->n_draft, 0, 15);
  int max_depth = (a->max_depth > 0 && a->max_depth < n_draft) ? a->max_depth : n_draft;
  int sel_rank = clamp(a->sel_rank, 0, 256);
  int lt_additive = ((a->write_scalars & 4) != 0);
  int lt_skip_d0 = ((a->write_scalars & 8) != 0);
  int has_sel = (sel_rank > 0 && pred_cb != 0 && succ_cb != 0 && (hproj != 0 || lt_additive));
  int use_coupled = (a->greedy == 0 && a->coupled_gumbel != 0 && a->temperature > 1e-6f);
  int do_nuc = use_coupled && ze_tree_should_filter_nucleus(a->top_p, a->min_p);
  float inv_t = use_coupled ? (1.0f / a->temperature) : 1.0f;
  float inv_sig = (a->edge_sigma > 1e-4f) ? (1.0f / a->edge_sigma) : 1.0f;
  float lt_tau = (a->lt_tau > 0.0f && isfinite(a->lt_tau)) ? a->lt_tau : 1.0f;

  if (tid == 0) {
    s_node_tok[0] = a->anchor_tok; s_node_parent[0] = -1; s_node_depth[0] = 0;
    s_node_cum[0] = 0.0f; s_node_mask[0] = 1ul;
    int half_cap = (max_nodes >= 16) ? 10 : (max_nodes / 2);
    int max_seed_cap = min(max_depth, max(0, min(max_nodes - 1, half_cap)));
    max_seed_cap = min(max_seed_cap, 15);
    int req_seed = clamp(a->seed_spine_len, 0, max_seed_cap);
    int seed_len = 0;
    for (int u = 1; u <= req_seed; ++u) {
      int tok = a->seed_spine_toks[u - 1];
      if (tok < 0 || tok >= a->vocab_size) break;
      s_node_tok[u] = tok;
      s_node_parent[u] = u - 1;
      s_node_depth[u] = u;
      s_node_cum[u] = -0.05f * (float)u;
      s_node_mask[u] = s_node_mask[u - 1] | (1ul << (uint)u);
      seed_len = u;
    }
    s_seed_len = seed_len;
    s_n_nodes = 1 + seed_len; s_pool_cnt = 0; s_exp_u = 0;
    int use_spine = (seed_len == 0) && ((a->write_scalars & 2) != 0) && (a->spine_max_depth >= 0);
    int sp_want = (max_nodes >= 32) ? max_depth : (max_nodes / 2);
    if (a->spine_max_depth > 0 && a->spine_max_depth < sp_want) sp_want = a->spine_max_depth;
    s_spine_rem = use_spine ? min(sp_want, max_nodes - 1) : 0;
    s_spine_idx = -1;
    s_done = (s_n_nodes >= max_nodes || max_depth <= 0) ? 1 : 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  while (s_done == 0) {
    int parent_u = s_exp_u;
    int d = s_node_depth[parent_u];
    int parent_tok = s_node_tok[parent_u];

    if (d < max_depth) {
      int d_row = a->draft_row_offset + d;
      __global const float* tv = topk_vals + (size_t)d_row * (size_t)k_top;
      __global const int* ti = topk_ids + (size_t)d_row * (size_t)k_top;

      if (has_sel && ((!lt_additive && !lt_skip_d0) || d >= 1)) {
        if (tid < sel_rank && parent_tok >= 0 && parent_tok < a->vocab_size) {
          float hp = hproj ? hproj[(size_t)d_row * (size_t)sel_rank + (size_t)tid] : 0.0f;
          float prf = ze_bf16_to_f32(pred_cb[(size_t)parent_tok * (size_t)sel_rank + (size_t)tid]);
          s_gated[tid] = lt_additive ? (hp + prf) : (hp * prf);
        } else {
          s_gated[tid] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = sg; k < k_top; k += 16) {
          int cand = ti[k];
          float part = 0.0f;
          if (cand >= 0 && cand < a->vocab_size) {
            __global const ushort* sc_row = succ_cb + (size_t)cand * (size_t)sel_rank;
            for (int c = lane; c < sel_rank; c += 16) {
              part = fma(s_gated[c], ze_bf16_to_f32(sc_row[c]), part);
            }
          }
          part = sub_group_reduce_add(part);
          if (lane == 0) { s_edge_tok[k] = cand; s_edge_sc[k] = lt_tau * tv[k] + part; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      } else {
        if (tid < k_top) { s_edge_tok[tid] = ti[tid]; s_edge_sc[tid] = tv[tid]; }
        barrier(CLK_LOCAL_MEM_FENCE);
      }

      if (tid == 0) {
        int u_cnt = 0;
        for (int k = 0; k < k_top; ++k) {
          int tok = s_edge_tok[k]; float sc = s_edge_sc[k];
          if (tok < 0 || tok >= a->vocab_size || !isfinite(sc)) continue;
          int dup = 0;
          for (int j = 0; j < u_cnt; ++j) {
            if (s_edge_tok[j] == tok) { if (sc > s_edge_sc[j]) s_edge_sc[j] = sc; dup = 1; break; }
          }
          if (!dup) { s_edge_tok[u_cnt] = tok; s_edge_sc[u_cnt] = sc; ++u_cnt; }
        }
        s_u_cnt = u_cnt;
        if (u_cnt > 0) {
          float mx = s_edge_sc[0];
          for (int i = 1; i < u_cnt; ++i) mx = fmax(mx, s_edge_sc[i]);
          s_max_s = mx;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      int u_cnt_par = s_u_cnt;
      if (u_cnt_par > 0) {
        if (tid < u_cnt_par) {
          s_exp[tid] = ZE_EXP_F64((ze_f64_t)(s_edge_sc[tid] - s_max_s) * (ze_f64_t)inv_t);
          if (use_coupled) {
            s_gumbel[tid] = ze_keyed_gumbel_noise(a->gumbel_seed, a->base_pos + d + 1, s_edge_tok[tid]);
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tid == 0) {
          ze_f64_t sum_e = ZE_F64_C(0.0);
          for (int i = 0; i < u_cnt_par; ++i) sum_e += s_exp[i];
          uint keep_mask = do_nuc
              ? ze_tree_nucleus_keep_mask(s_edge_sc, s_edge_tok, s_exp, sum_e, u_cnt_par, a->top_p, a->min_p, s_ord)
              : ((u_cnt_par >= 32) ? 0xFFFFFFFFu : ((1u << (uint)u_cnt_par) - 1u));
          s_keep_mask = keep_mask;
          if (do_nuc) {
            sum_e = ZE_F64_C(0.0);
            for (int i = 0; i < u_cnt_par; ++i) if ((keep_mask & (1u << (uint)i)) != 0u) sum_e += s_exp[i];
          }
          ze_f64_t lse = (ze_f64_t)s_max_s * (ze_f64_t)inv_t +
                         ZE_LOG_F64((sum_e > ZE_F64_C(1e-30)) ? sum_e : ZE_F64_C(1e-30));
          if (use_coupled) {
            ze_f64_t max_z = ZE_F64_MIN; int have_z = 0;
            for (int i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << (uint)i)) == 0u) continue;
              ze_f64_t z = ((ze_f64_t)s_edge_sc[i] * (ze_f64_t)inv_t - lse) + s_gumbel[i];
              s_z[i] = z;
              if (!have_z || z > max_z) { max_z = z; have_z = 1; }
            }
            s_max_z = max_z;
          } else {
            for (int i = 0; i < u_cnt_par; ++i) {
              s_edge_lp[i] = (float)((ze_f64_t)s_edge_sc[i] * (ze_f64_t)inv_t - lse);
            }
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (use_coupled) {
          uint keep_mask = s_keep_mask;
          if (tid < u_cnt_par && ((keep_mask & (1u << (uint)tid)) != 0u)) {
            s_exp[tid] = ZE_EXP_F64((s_z[tid] - s_max_z) * (ze_f64_t)inv_sig);
          }
          barrier(CLK_LOCAL_MEM_FENCE);
          if (tid == 0) {
            ze_f64_t sum_z = ZE_F64_C(0.0);
            for (int i = 0; i < u_cnt_par; ++i) if ((keep_mask & (1u << (uint)i)) != 0u) sum_z += s_exp[i];
            ze_f64_t lse_z = s_max_z * (ze_f64_t)inv_sig +
                             ZE_LOG_F64((sum_z > ZE_F64_C(1e-30)) ? sum_z : ZE_F64_C(1e-30));
            for (int i = 0; i < u_cnt_par; ++i) {
              if ((keep_mask & (1u << (uint)i)) != 0u) {
                s_edge_lp[i] = (float)(s_z[i] * (ze_f64_t)inv_sig - lse_z);
              }
            }
          }
        }
      }

      if (tid == 0) {
        int u_cnt = s_u_cnt;
        if (u_cnt > 0) {
          uint keep_mask = s_keep_mask;
          float base_cum = s_node_cum[parent_u];
          int best_ep = -1; float best_elp = -INFINITY; int best_et = 0;
          int skip_tok = (parent_u < s_seed_len) ? s_node_tok[parent_u + 1] : -1;
          for (int i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << (uint)i)) == 0u) continue;
            float lp = s_edge_lp[i]; int tok = s_edge_tok[i];
            if (parent_u < s_seed_len && tok == skip_tok) continue;
            float cum = base_cum + lp;
            int placed = -1;
            if (s_pool_cnt < kPoolCap) {
              placed = s_pool_cnt++;
              s_cand_sc[placed] = cum; s_cand_tok[placed] = tok;
              s_cand_parent[placed] = (short)parent_u; s_cand_depth[placed] = (short)(d + 1);
            } else {
              int wi = 0; float wv = s_cand_sc[0];
              for (int j = 1; j < kPoolCap; ++j) if (s_cand_sc[j] < wv) { wv = s_cand_sc[j]; wi = j; }
              if (cum > wv) {
                placed = wi;
                s_cand_sc[wi] = cum; s_cand_tok[wi] = tok;
                s_cand_parent[wi] = (short)parent_u; s_cand_depth[wi] = (short)(d + 1);
              }
            }
            if (s_spine_rem > 0 && placed >= 0 &&
                (best_ep < 0 || lp > best_elp || (lp == best_elp && tok < best_et))) {
              best_ep = placed; best_elp = lp; best_et = tok;
            }
          }
          if (s_spine_rem > 0) {
            if (a->spine_min_cum_logp > -1e20f &&
                (best_ep < 0 || (base_cum + best_elp) < a->spine_min_cum_logp)) {
              s_spine_rem = 0;
              s_spine_idx = -1;
            } else {
              s_spine_idx = best_ep;
            }
          }
        } else if (s_spine_rem > 0) {
          s_spine_idx = -1;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    } else if (tid == 0) {
      s_spine_idx = -1;
    }

    if (parent_u < s_seed_len) {
      if (tid == 0) {
        s_exp_u = parent_u + 1;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      continue;
    }

    int pc = s_pool_cnt;
    float bv = -INFINITY; int bi = 0, bd = 0, bp = 0, bidx = -1;
    for (int i = tid; i < pc; i += 256) {
      float cv = s_cand_sc[i];
      if (!isfinite(cv)) continue;
      int ci = s_cand_tok[i]; int cd = (int)s_cand_depth[i]; int cp = (int)s_cand_parent[i];
      int take = (bidx < 0) || (cv > bv) || (cv == bv && cd < bd) ||
                 (cv == bv && cd == bd && cp < bp) || (cv == bv && cd == bd && cp == bp && ci < bi);
      if (take) { bv = cv; bi = ci; bd = cd; bp = cp; bidx = i; }
    }
    #pragma unroll
    for (uint off = 8u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_down(bv, bv, off);
      int oi = intel_sub_group_shuffle_down(bi, bi, off);
      int od = intel_sub_group_shuffle_down(bd, bd, off);
      int op = intel_sub_group_shuffle_down(bp, bp, off);
      int ox = intel_sub_group_shuffle_down(bidx, bidx, off);
      int take = (ox >= 0) && ((bidx < 0) || (ov > bv) || (ov == bv && od < bd) ||
                 (ov == bv && od == bd && op < bp) || (ov == bv && od == bd && op == bp && oi < bi));
      if (take) { bv = ov; bi = oi; bd = od; bp = op; bidx = ox; }
    }
    if (lane == 0) { s_rv[sg] = bv; s_ri[sg] = bi; s_rd[sg] = bd; s_rp[sg] = bp; s_rx[sg] = bidx; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      int best_x = -1; float best_v = -INFINITY; int best_i = 0, best_d = 0, best_p = 0;
      for (int w = 0; w < 16; ++w) {
        int ox = s_rx[w]; if (ox < 0) continue;
        float ov = s_rv[w]; int oi = s_ri[w], od = s_rd[w], op = s_rp[w];
        int take = (best_x < 0) || (ov > best_v) || (ov == best_v && od < best_d) ||
                   (ov == best_v && od == best_d && op < best_p) || (ov == best_v && od == best_d && op == best_p && oi < best_i);
        if (take) { best_v = ov; best_i = oi; best_d = od; best_p = op; best_x = ox; }
      }
      if (s_spine_rem > 0 && s_spine_idx >= 0 && s_spine_idx < s_pool_cnt) {
        best_x = s_spine_idx;
        best_v = s_cand_sc[best_x]; best_i = s_cand_tok[best_x];
        best_d = (int)s_cand_depth[best_x]; best_p = (int)s_cand_parent[best_x];
        s_spine_rem = s_spine_rem - 1; s_spine_idx = -1;
      } else if (s_spine_rem > 0) {
        s_spine_rem = 0; s_spine_idx = -1;
      }
      if (best_x < 0) {
        s_done = 1;
      } else {
        int u = s_n_nodes;
        s_node_tok[u] = best_i; s_node_parent[u] = best_p; s_node_depth[u] = best_d;
        s_node_cum[u] = best_v; s_node_mask[u] = s_node_mask[best_p] | (1ul << (uint)u);
        s_n_nodes = u + 1; s_exp_u = u;
        int last = s_pool_cnt - 1;
        if (best_x < last) {
          s_cand_sc[best_x] = s_cand_sc[last]; s_cand_tok[best_x] = s_cand_tok[last];
          s_cand_parent[best_x] = s_cand_parent[last]; s_cand_depth[best_x] = s_cand_depth[last];
        }
        s_pool_cnt = last;
        if (u + 1 >= max_nodes) s_done = 1;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int n_nodes = s_n_nodes;
  int slot_rows = (a->slot_rows > n_nodes) ? a->slot_rows : n_nodes;
  __global int* out_tok = (__global int*)a->out_tok_ids;
  __global int* out_rope = (__global int*)a->out_rope_pos;
  __global int* out_kv = (__global int*)a->out_kv_write_pos;
  __global ulong* out_mask = (__global ulong*)a->out_ancestry;
  __global int* out_rbp = (__global int*)a->out_row_base_pos;
  __global int* out_rto = (__global int*)a->out_row_tail_off;
  __global int* out_rtl = (__global int*)a->out_row_tail_len;
  __global ZeMuseTreeVerifyPlanDev* vp = (__global ZeMuseTreeVerifyPlanDev*)a->out_verify_plan;

  for (int r = tid; r < slot_rows; r += 256) {
    int dst = a->row_offset + r;
    int live = (r < n_nodes);
    int tok = live ? s_node_tok[r] : a->anchor_tok;
    int lp = live ? (a->base_pos + s_node_depth[r]) : a->base_pos;
    if (out_tok) out_tok[dst] = tok;
    if (out_rope) out_rope[dst] = lp;
    if (out_kv) out_kv[dst] = a->base_pos + r;
    if (out_mask) out_mask[dst] = live ? s_node_mask[r] : 1ul;
    if (out_rbp) out_rbp[dst] = a->base_pos;
    if (out_rto) out_rto[dst] = a->row_offset;
    if (out_rtl) out_rtl[dst] = n_nodes;
    if (vp && live) { vp->parent[r] = s_node_parent[r]; vp->token_ids[r] = tok; vp->logical_pos[r] = lp; }
  }
  if (tid == 0) {
    int max_d = 0;
    for (int r = 0; r < n_nodes; ++r) if (s_node_depth[r] > max_d) max_d = s_node_depth[r];
    if (vp) vp->n_nodes = n_nodes;
    if (a->out_gm_n_splits != 0ul) *(__global int*)a->out_gm_n_splits = a->verify_n_splits;
    if ((a->write_scalars & 1) != 0) {
      if (a->out_gm_base_pos != 0ul) *(__global int*)a->out_gm_base_pos = a->base_pos;
      if (a->out_gm_seq_len != 0ul) *(__global int*)a->out_gm_seq_len = a->base_pos + max_d + 1;
    }
    if (a->out_force_ids != 0ul && a->out_n_force != 0ul) {
      __global int* fi = (__global int*)a->out_force_ids;
      int nf = 0;
      for (int r = 0; r < n_nodes; ++r) {
        int tok = s_node_tok[r];
        if (tok < 0 || tok >= a->vocab_size) continue;
        int seen = 0;
        for (int j = 0; j < nf; ++j) if (fi[j] == tok) { seen = 1; break; }
        if (!seen) fi[nf++] = tok;
      }
      *(__global int*)a->out_n_force = nf;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dedup_force_ids(
    __global const int* in_ids,
    int n_in, int vocab_size, int max_out,
    __global int* out_ids,
    __global int* out_n) {
  if ((int)get_local_id(0) != 0) return;
  int nf = 0;
  for (int i = 0; i < n_in && nf < max_out; ++i) {
    int tok = in_ids[i];
    if (tok < 0 || tok >= vocab_size) continue;
    int seen = 0;
    for (int j = 0; j < nf; ++j) if (out_ids[j] == tok) { seen = 1; break; }
    if (!seen) out_ids[nf++] = tok;
  }
  out_n[0] = nf;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_topk_sparse_f32(
    __global const int* in_ids,
    __global const float* in_logits,
    __global const int* in_counts,
    int id_stride,
    __global float* out_vals,
    __global int* out_ids,
    int M, int dst_row_off, int K) {
  int m = (int)get_group_id(0);
  if (m >= M || id_stride <= 0 || id_stride > 2048 || K <= 0) return;
  __local float s_v[2048];
  __local int s_id[2048];
  __local float s_rv[16];
  __local int s_ri[16];
  __local int s_rx[16];
  __local int s_rh[16];
  int tid = (int)get_local_id(0);
  int lane = tid & 15;
  int sg = tid >> 4;
  int cnt = clamp(in_counts[m], 0, id_stride);
  size_t src_off = (size_t)m * (size_t)id_stride;
  for (int i = tid; i < cnt; i += 256) { s_v[i] = in_logits[src_off + i]; s_id[i] = in_ids[src_off + i]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global float* ov = out_vals + (size_t)(dst_row_off + m) * (size_t)K;
  __global int* oi = out_ids + (size_t)(dst_row_off + m) * (size_t)K;
  int k_lim = min(K, cnt);
  for (int r = 0; r < k_lim; ++r) {
    float bv = -INFINITY; int bi = 0, bidx = 0, bhave = 0;
    for (int i = tid; i < cnt; i += 256) {
      float v = s_v[i]; int id = s_id[i];
      if (isfinite(v) && (bhave == 0 || ze_sv_better(v, id, bv, bi))) {
        bv = v; bi = id; bidx = i; bhave = 1;
      }
    }
    ze_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
    if (tid == 0) {
      if (s_rh[0] != 0) { ov[r] = s_rv[0]; oi[r] = s_ri[0]; s_v[s_rx[0]] = NAN; }
      else { ov[r] = -INFINITY; oi[r] = 0; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tid == 0) { for (int r = k_lim; r < K; ++r) { ov[r] = -INFINITY; oi[r] = 0; } }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash2_pack_lm_rows(
    __global const float* src_f32,
    __global const ushort* src_f16,
    __global const ushort* src_bf16,
    __global const char* src_qs,
    __global const float* src_qd,
    __global float* dst_f32,
    __global ushort* dst_f16,
    __global ushort* dst_bf16,
    __global char* dst_qs,
    __global float* dst_qd,
    int B_blk, int eff_draft, int D) {
  int row_out = (int)get_group_id(1);
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int b = row_out / eff_draft;
  int d = row_out - b * eff_draft;
  int row_in = b * B_blk + 1 + d;
  if (c < D) {
    size_t si = (size_t)row_in * (size_t)D + (size_t)c;
    size_t di = (size_t)row_out * (size_t)D + (size_t)c;
    dst_f32[di] = src_f32[si]; dst_f16[di] = src_f16[si];
    dst_bf16[di] = src_bf16[si]; dst_qs[di] = src_qs[si];
  }
  int nb = D >> 5;
  if (c < nb) dst_qd[(size_t)row_out * (size_t)nb + (size_t)c] = src_qd[(size_t)row_in * (size_t)nb + (size_t)c];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash2_compact_taps(
    __global const ushort* src_f16,
    __global const float* src_f32,
    __global ushort* dst_f16,
    __global float* dst_f32,
    __global const int* accepted_path,
    __global const int* dev_keep,
    int src_row_base, int dst_row_off, int tap_dim, int max_keep) {
  int i = (int)get_group_id(1);
  int kp = dev_keep ? min(max_keep, *dev_keep) : max_keep;
  if (i >= kp) return;
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  if (c >= tap_dim) return;
  size_t si = (size_t)(src_row_base + accepted_path[i]) * (size_t)tap_dim + (size_t)c;
  size_t di = (size_t)(dst_row_off + i) * (size_t)tap_dim + (size_t)c;
  if (src_f16 && dst_f16) dst_f16[di] = src_f16[si];
  if (src_f32 && dst_f32) dst_f32[di] = src_f32[si];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_conv_batch(
    __global const float* x,
    __global const float* base_kernel,
    __global const float* dyn_proj,
    __global float* res,
    __global float* out_f32,
    __global ushort* out_f16,
    __global ushort* out_bf16,
    int M, int B_blk, int D, int group_size, int side, int add_res) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int t = (int)get_group_id(1);
  if (c >= D || t >= M || B_blk <= 0) return;
  int t_loc = t % B_blk;
  int n_groups = D / group_size;
  int grp = c / group_size;
  __global const float* bk0 = base_kernel + (size_t)(side * 2 + 0) * (size_t)D;
  __global const float* bk1 = base_kernel + (size_t)(side * 2 + 1) * (size_t)D;
  __global const float* dt = dyn_proj + (size_t)t * (size_t)(4 * n_groups);
  float w0 = bk0[c] + dt[(side * 2 + 0) * n_groups + grp];
  float w1 = bk1[c] + dt[(side * 2 + 1) * n_groups + grp];
  float x_cur = x[(size_t)t * (size_t)D + (size_t)c];
  float x_prev = (t_loc > 0) ? x[(size_t)(t - 1) * (size_t)D + (size_t)c] : 0.0f;
  float y = fma(w0, x_cur, w1 * x_prev);
  size_t idx = (size_t)t * (size_t)D + (size_t)c;
  if (add_res && res) res[idx] += y;
  if (out_f32) out_f32[idx] = y;
  if (out_f16) out_f16[idx] = ze_f32_to_f16(y);
  if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(y);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_qk_norm_rope_batch(
    __global float* qk_in,
    __global const float* v_in,
    __global const float* norm_w,
    __global ushort* blk_k_dst,
    __global ushort* blk_v_dst,
    __global const int* pos_bases,
    int B_blk, int M, int n_h, int head_dim, int is_q,
    float rope_theta, float eps) {
  int h = (int)get_group_id(0);
  int m = (int)get_group_id(1);
  if (h >= n_h || m >= M || B_blk <= 0) return;
  int b_idx = m / B_blk;
  int m_loc = m - b_idx * B_blk;
  int pos = pos_bases[b_idx] + m_loc;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int half_hd = head_dim >> 1;
  int row_dim = n_h * head_dim;
  __global float* vec = qk_in + (size_t)m * (size_t)row_dim + (size_t)h * (size_t)head_dim;
  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) { x0 = vec[tid]; x1 = vec[tid + half_hd]; ss = fma(x0, x0, x1 * x1); }
  __local float s_sum[4];
  float s16 = sub_group_reduce_add(ss);
  if (lane == 0) s_sum[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  float inv = rsqrt((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)head_dim + eps);
  if (tid < half_hd) {
    float y0 = x0 * inv * norm_w[tid];
    float y1 = x1 * inv * norm_w[tid + half_hd];
    if (rope_theta > 0.0f) {
      float freq = (float)pos * exp2(-log2(rope_theta) * (float)(2 * tid) / (float)head_dim);
      float c_val;
      float s_val = sincos(freq, &c_val);
      float r0 = y0 * c_val - y1 * s_val;
      float r1 = y1 * c_val + y0 * s_val;
      y0 = r0; y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0; vec[tid + half_hd] = y1;
    } else {
      size_t off = (size_t)m * (size_t)row_dim + (size_t)h * (size_t)head_dim;
      __global const float* vr = v_in + off;
      blk_k_dst[off + tid] = ze_f32_to_f16(y0);
      blk_k_dst[off + tid + half_hd] = ze_f32_to_f16(y1);
      blk_v_dst[off + tid] = ze_f32_to_f16(vr[tid]);
      blk_v_dst[off + tid + half_hd] = ze_f32_to_f16(vr[tid + half_hd]);
    }
  }
}

// Grid: (n_kv, C * B_blk, 1), Block: 128 (8 simd16 subgroups = 4 Q heads x 2 token-halves).
// Each subgroup owns all 128 dims (8 floats/lane) -> zero per-token barriers (16x fewer!)
// and FP16 SLM (8 KiB vs 16 KiB, 2x occupancy), with one final exact online-softmax merge.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_dflash_bidir_attn_tiled(
    __global const float* q,
    __global const ulong* ctx_k_ptrs,
    __global const ulong* ctx_v_ptrs,
    __global const int* ctx_lens,
    __global const ushort* blk_k,
    __global const ushort* blk_v,
    __global float* out_f32,
    __global ushort* out_f16,
    int B_blk, int n_heads, int n_kv, int head_dim,
    int swa_window, int swa_ring_cap) {
  int kvh = (int)get_group_id(0);
  int bm = (int)get_group_id(1);
  if (kvh >= n_kv || head_dim != 128 || n_kv <= 0 || B_blk <= 0) return;
  int G = n_heads / n_kv;
  if (G != 4) return;
  int b_idx = bm / B_blk;
  int m = bm - b_idx * B_blk;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gh = sg & 3;       // 0..3 Q heads sharing kvh
  int r_par = sg >> 2;   // 0..1 even/odd KV tokens per tile (0 per-token barriers!)
  int qh = kvh * 4 + gh;
  int qdim = n_heads * 128;
  int kvdim = n_kv * 128;
  __global const ushort* ctx_k = (__global const ushort*)ctx_k_ptrs[b_idx];
  __global const ushort* ctx_v = (__global const ushort*)ctx_v_ptrs[b_idx];
  int ctx_len = ctx_lens[b_idx];
  int q_pos = ctx_len + m;
  int ctx_start = (swa_window > 0 && q_pos + 1 > swa_window) ? max(0, q_pos + 1 - swa_window) : 0;

  __local ushort __attribute__((aligned(16))) sK[16][128];
  __local ushort __attribute__((aligned(16))) sV[16][128];
  __local float sM[4][2];
  __local float sL[4][2];
  float scale = rsqrt(128.0f) * 1.4426950408889634f;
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
      /* 16 * 64 uint32 = 1024 uint32 -> coalesced uint32 loads (2x fewer instructions!). */
      for (int idx = tid; idx < cnt * 64; idx += 128) {
        int r = idx >> 6;
        int u = idx & 63;
        size_t off;
        if (phase == 0) {
          int st = (swa_ring_cap > 0) ? ((tb + r) % swa_ring_cap) : (tb + r);
          off = (size_t)st * (size_t)kvdim + (size_t)kvh * 128u + (size_t)(u << 1);
          ((__local uint*)sK[r])[u] = *((__global const uint*)(ctx_k + off));
          ((__local uint*)sV[r])[u] = *((__global const uint*)(ctx_v + off));
        } else {
          off = (size_t)(b_idx * B_blk + tb + r) * (size_t)kvdim + (size_t)kvh * 128u + (size_t)(u << 1);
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
  /* Reuse dead sK (4 KiB = 1024 floats == 4*2*128) for the single merge. */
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
    size_t oi = (size_t)bm * (size_t)qdim + (size_t)qh * 128u + (size_t)d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = (o0p[i] * w0 + o1p[i] * w1) * inv;
      out_f32[oi + (size_t)i] = v;
      if (out_f16) out_f16[oi + (size_t)i] = ze_f32_to_f16(v);
    }
  }
}

#endif  // ANNUL_MUSE_EXTRAS_ZE_CL
