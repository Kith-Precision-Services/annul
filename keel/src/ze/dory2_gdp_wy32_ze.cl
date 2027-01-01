// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Intel Xe2 Battlemage (G31, simd16, zero-spill) OpenCL C / Level-Zero
// Chunkwise Compact-WY 3-Householder Parallel GDP Scan Kernels:
//   1. k_dory2_gdp_wy32_gram_kh8    — Shared key-head (8 key heads -> 12x reuse) K*K^T & Q*K^T.
//   2. k_dory2_gdp_wy32_solve       — Per-(value-head, chunk) 96-column parallel Block-16 WY solve.
//   3. k_dory2_gdp_wy32_prop_packed — Multi-slot & single-sequence chunk state propagation.

#define DORY_WY_KEY_HEADS    8u
#define DORY_WY_KEY_DIM      64u
#define DORY_WY_VALUE_HEADS  96u
#define DORY_WY_VALUE_DIM    32u
#define DORY_WY_GROUP_SIZE   12u
#define DORY_WY_UPDATES      3u

typedef struct {
  int  slot;
  uint tok_off;
  uint tok_len;
  uint start_pos;
} Dory2Wy32PackedSliceMeta;

typedef struct {
  uint slice_idx;
  uint tok_off;
  uint chunk_len;
  uint pad0;
} Dory2Wy32ChunkTask;

// Grid: (8 * 128, total_chunks, 1), Local: (128, 1, 1) (8 simd16 subgroups)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void k_dory2_gdp_wy32_gram_kh8(
    __global const float* q_norm,
    __global const float* k_norm,
    __global const Dory2Wy32ChunkTask* tasks,
    __global float* out_kk,
    __global float* out_qk,
    uint total_chunks) {
  uint kh = (uint)get_group_id(0);
  uint ctask = (uint)get_group_id(1);
  if (kh >= DORY_WY_KEY_HEADS || ctask >= total_chunks) return;
  uint tid = (uint)get_local_id(0);

  Dory2Wy32ChunkTask tk = tasks[ctask];
  uint asteps = tk.chunk_len * DORY_WY_UPDATES;

  __local float s_k[96][64];
  __local float s_q[32][64];

  for (uint idx = tid; idx < 96u * 64u; idx += 128u) {
    uint i = idx >> 6u;
    uint d = idx & 63u;
    if (i < asteps) {
      size_t sub = (size_t)tk.tok_off * 3u + (size_t)i;
      s_k[i][d] = k_norm[(sub * 8u + (size_t)kh) * 64u + (size_t)d];
    } else {
      s_k[i][d] = 0.0f;
    }
  }
  for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
    uint t = idx >> 6u;
    uint d = idx & 63u;
    if (t < tk.chunk_len) {
      s_q[t][d] = q_norm[((size_t)(tk.tok_off + t) * 8u + (size_t)kh) * 64u + (size_t)d];
    } else {
      s_q[t][d] = 0.0f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global float* kk_dst = out_kk + ((size_t)ctask * 8u + (size_t)kh) * 9216u;
  for (uint idx = tid; idx < 9216u; idx += 128u) {
    uint i = idx / 96u;
    uint j = idx % 96u;
    float acc = 0.0f;
    if (j < i && i < asteps) {
      #pragma unroll 8
      for (uint d = 0u; d < 64u; ++d) acc = fma(s_k[i][d], s_k[j][d], acc);
    }
    kk_dst[idx] = acc;
  }

  __global float* qk_dst = out_qk + ((size_t)ctask * 8u + (size_t)kh) * 3072u;
  for (uint idx = tid; idx < 3072u; idx += 128u) {
    uint t = idx / 96u;
    uint j = idx % 96u;
    float acc = 0.0f;
    if (t < tk.chunk_len && j <= (t * 3u + 2u)) {
      #pragma unroll 8
      for (uint d = 0u; d < 64u; ++d) acc = fma(s_q[t][d], s_k[j][d], acc);
    }
    qk_dst[idx] = acc;
  }
}

// Grid: (96 * 128, total_chunks, 1), Local: (128, 1, 1)
// Note on Xe2: write solved column directly to USM/VRAM row-by-row inside the 6-block
// strip loop so no dynamic 96-float private array spills to Xe2 scratch memory!
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void k_dory2_gdp_wy32_solve(
    __global const float* k_norm,
    __global const float* v_conv,
    __global const float* decay,
    __global const float* beta,
    __global const float* gram_kk,
    __global const Dory2Wy32ChunkTask* tasks,
    __global float* out_u,
    __global float* out_w,
    uint total_chunks,
    uint v_stride) {
  uint vh = (uint)get_group_id(0);
  uint ctask = (uint)get_group_id(1);
  if (vh >= DORY_WY_VALUE_HEADS || ctask >= total_chunks) return;
  uint kh = vh / DORY_WY_GROUP_SIZE;
  uint tid = (uint)get_local_id(0);

  Dory2Wy32ChunkTask tk = tasks[ctask];
  uint clen = tk.chunk_len;
  uint asteps = clen * 3u;

  __local float s_d_tok[32];
  __local float s_g_init[32];
  __local float s_g_pair[32][32];
  __local float s_L_blk[16][96];
  // Store [96, 96] RHS in 36 KiB SLM (well within Xe2's 64 KiB SLM!) for guaranteed 0 B GRF spill!
  __local float s_rhs[96][96];

  if (tid < 32u) {
    s_d_tok[tid] = (tid < clen)
                       ? decay[(size_t)(tk.tok_off + tid) * 96u + (size_t)vh]
                       : 1.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (tid == 0u) {
    float p = 1.0f;
    for (uint t = 0u; t < 32u; ++t) { p *= s_d_tok[t]; s_g_init[t] = p; }
  }
  if (tid < 32u) {
    for (uint t_hi = 0u; t_hi < tid; ++t_hi) s_g_pair[t_hi][tid] = 0.0f;
    s_g_pair[tid][tid] = 1.0f;
    float p = 1.0f;
    for (uint t_hi = tid + 1u; t_hi < 32u; ++t_hi) {
      p *= s_d_tok[t_hi];
      s_g_pair[t_hi][tid] = p;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (tid < 96u) {
    for (uint i = 0u; i < 96u; ++i) {
      if (i >= asteps) { s_rhs[i][tid] = 0.0f; continue; }
      uint ti = i / 3u;
      uint ui = i % 3u;
      size_t sub_i = (size_t)tk.tok_off * 3u + (size_t)i;
      float bi = beta[sub_i * 96u + (size_t)vh];
      if (tid < 32u) {
        float v = v_conv[(size_t)(tk.tok_off + ti) * (size_t)v_stride +
                         (size_t)(ui * 96u + vh) * 32u + (size_t)tid];
        s_rhs[i][tid] = bi * v;
      } else {
        float k = k_norm[(sub_i * 8u + (size_t)kh) * 64u + (size_t)(tid - 32u)];
        s_rhs[i][tid] = (bi * s_g_init[ti]) * k;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global const float* kk_base = gram_kk + ((size_t)ctask * 8u + (size_t)kh) * 9216u;

  for (uint b = 0u; b < 6u; ++b) {
    uint r0 = b * 16u;
    if (r0 >= asteps) break;
    uint r_lim = min(r0 + 16u, asteps);

    for (uint idx = tid; idx < 1536u; idx += 128u) {
      uint lr = idx / 96u;
      uint j = idx % 96u;
      uint i = r0 + lr;
      float lv = 0.0f;
      if (i < r_lim && j < i) {
        size_t sub_i = (size_t)tk.tok_off * 3u + (size_t)i;
        float bi = beta[sub_i * 96u + (size_t)vh];
        lv = bi * s_g_pair[i / 3u][j / 3u] * kk_base[(size_t)i * 96u + (size_t)j];
      }
      s_L_blk[lr][j] = lv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 96u) {
      for (uint lr = 0u; lr < (r_lim - r0); ++lr) {
        uint i = r0 + lr;
        float acc = s_rhs[i][tid];
        for (uint j = 0u; j < i; ++j) {
          acc = fma(-s_L_blk[lr][j], s_rhs[j][tid], acc);
        }
        s_rhs[i][tid] = acc;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (tid < 32u) {
    __global float* u_dst = out_u + ((size_t)vh * (size_t)total_chunks + (size_t)ctask) * 3072u;
    for (uint i = 0u; i < 96u; ++i) u_dst[(size_t)i * 32u + (size_t)tid] = s_rhs[i][tid];
  } else if (tid < 96u) {
    uint d = tid - 32u;
    __global float* w_dst = out_w + ((size_t)vh * (size_t)total_chunks + (size_t)ctask) * 6144u;
    for (uint i = 0u; i < 96u; ++i) w_dst[(size_t)i * 64u + (size_t)d] = s_rhs[i][tid];
  }
}

// Grid: (96 * 32, n_slices, 1), Local: (32, 1, 1) (2 simd16 subgroups, 0 B GRF spill via SLM delta!)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void k_dory2_gdp_wy32_prop_packed(
    __global const float* q_norm,
    __global const float* k_norm,
    __global const float* decay,
    __global const float* gram_qk,
    __global const float* wy_u,
    __global const float* wy_w,
    __global const ulong* slot_gdp_s_ptrs,
    __global const Dory2Wy32PackedSliceMeta* slices,
    __global const uint* slice_task_base,
    __global float* readout_out,
    uint total_chunks,
    uint n_slices,
    uint vgdp) {
  uint vh = (uint)get_group_id(0);
  uint si = (uint)get_group_id(1);
  if (vh >= DORY_WY_VALUE_HEADS || si >= n_slices) return;
  uint kh = vh / DORY_WY_GROUP_SIZE;
  uint col = (uint)get_local_id(0);

  Dory2Wy32PackedSliceMeta sl = slices[si];
  if (sl.tok_len == 0u) return;

  __global float* sh =
      (__global float*)(uintptr_t)(slot_gdp_s_ptrs[sl.slot]) +
      ((size_t)vgdp * 96u + (size_t)vh) * 2048u;

  float4 st[16];
  #pragma unroll
  for (int m = 0; m < 16; ++m) {
    int kd0 = m << 2;
    st[m] = (float4)(
        sh[(kd0 + 0) * 32 + (int)col],
        sh[(kd0 + 1) * 32 + (int)col],
        sh[(kd0 + 2) * 32 + (int)col],
        sh[(kd0 + 3) * 32 + (int)col]);
  }

  __local float s_d_tok[32];
  __local float s_g_init[32];
  __local float s_g_pair[32][32];
  __local float s_delta[96][32];

  uint n_chunks = (sl.tok_len + 31u) / 32u;
  uint base_task = slice_task_base[si];

  for (uint ci = 0u; ci < n_chunks; ++ci) {
    uint t0 = sl.tok_off + ci * 32u;
    uint clen = min(32u, sl.tok_off + sl.tok_len - t0);
    uint asteps = clen * 3u;
    uint ctask = base_task + ci;

    s_d_tok[col] = (col < clen)
                       ? decay[(size_t)(t0 + col) * 96u + (size_t)vh]
                       : 1.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (col == 0u) {
      float p = 1.0f;
      for (uint t = 0u; t < 32u; ++t) { p *= s_d_tok[t]; s_g_init[t] = p; }
    }
    for (uint t_hi = 0u; t_hi < col; ++t_hi) s_g_pair[t_hi][col] = 0.0f;
    s_g_pair[col][col] = 1.0f;
    float p = 1.0f;
    for (uint t_hi = col + 1u; t_hi < 32u; ++t_hi) {
      p *= s_d_tok[t_hi];
      s_g_pair[t_hi][col] = p;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float* u_mat = wy_u + ((size_t)vh * (size_t)total_chunks + (size_t)ctask) * 3072u;
    __global const float* w_mat = wy_w + ((size_t)vh * (size_t)total_chunks + (size_t)ctask) * 6144u;
    __global const float* qk_mat = gram_qk + ((size_t)ctask * 8u + (size_t)kh) * 3072u;

    for (uint i = 0u; i < asteps; ++i) {
      __global const float4* w4 = (__global const float4*)(w_mat + (size_t)i * 64u);
      float ws = 0.0f;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        float4 wv = w4[m];
        ws = fma(wv.x, st[m].x, ws);
        ws = fma(wv.y, st[m].y, ws);
        ws = fma(wv.z, st[m].z, ws);
        ws = fma(wv.w, st[m].w, ws);
      }
      s_delta[i][col] = u_mat[(size_t)i * 32u + (size_t)col] - ws;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0u; t < clen; ++t) {
      __global const float4* q4 = (__global const float4*)(
          q_norm + ((size_t)(t0 + t) * 8u + (size_t)kh) * 64u);
      __global const float* qk_row = qk_mat + (size_t)t * 96u;
      float qs = 0.0f;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        float4 qv = q4[m];
        qs = fma(qv.x, st[m].x, qs);
        qs = fma(qv.y, st[m].y, qs);
        qs = fma(qv.z, st[m].z, qs);
        qs = fma(qv.w, st[m].w, qs);
      }
      float acc = s_g_init[t] * qs;
      uint max_j = t * 3u + 2u;
      for (uint j = 0u; j <= max_j; ++j) {
        acc = fma(s_g_pair[t][j / 3u] * qk_row[j], s_delta[j][col], acc);
      }
      readout_out[((size_t)(t0 + t) * 96u + (size_t)vh) * 32u + (size_t)col] = acc;
    }

    uint t_last = clen - 1u;
    float g_all = s_g_init[t_last];
    #pragma unroll
    for (int m = 0; m < 16; ++m) st[m] *= g_all;

    for (uint j = 0u; j < asteps; ++j) {
      float dj = s_g_pair[t_last][j / 3u] * s_delta[j][col];
      size_t sub_j = (size_t)t0 * 3u + (size_t)j;
      __global const float4* k4 = (__global const float4*)(
          k_norm + (sub_j * 8u + (size_t)kh) * 64u);
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        st[m] = fma((float4)(dj), k4[m], st[m]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  #pragma unroll
  for (int m = 0; m < 16; ++m) {
    int kd0 = m << 2;
    sh[(kd0 + 0) * 32 + (int)col] = st[m].x;
    sh[(kd0 + 1) * 32 + (int)col] = st[m].y;
    sh[(kd0 + 2) * 32 + (int)col] = st[m].z;
    sh[(kd0 + 3) * 32 + (int)col] = st[m].w;
  }
}
