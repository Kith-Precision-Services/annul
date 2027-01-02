// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Apple Silicon Metal 3.0 Chunkwise Compact-WY 3-Householder
// Parallel GDP Scan Kernels (Wave-1 drop-in module for metal_dory2.metal):
//   1. k_dory2_gdp_wy32_gram_kh8    — Shared key-head (8 key heads -> 12x reuse)
//      simdgroup_float8x8 hardware matrix-tiled K*K^T [96,96] & Q*K^T [32,96].
//   2. k_dory2_gdp_wy32_solve       — Per-(value-head, chunk) 96-column parallel
//      Block-16 unit-lower-triangular forward-substitution (I_96 + L)^{-1} [U_0 | W_0].
//   3. k_dory2_gdp_wy32_prop_packed — Multi-slot & single-sequence chunk state
//      propagation using simdgroup_float8x8 tiles.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Dory2Wy32PackedSliceMeta {
  int  slot;
  uint tok_off;
  uint tok_len;
  uint start_pos;
};

struct Dory2Wy32ChunkTask {
  uint slice_idx;
  uint tok_off;
  uint chunk_len;
  uint pad0;
};

struct Dory2GdpWy32GramArgs {
  device const float*              q_norm;
  device const float*              k_norm;
  device const Dory2Wy32ChunkTask* tasks;
  device float*                    out_kk;
  device float*                    out_qk;
  uint                             total_chunks;
};

// Grid: (8, total_chunks, 1), Block: (128, 1, 1) (4 simdgroups)
// Computes K*K^T [96, 96] and Q*K^T [32, 96] via simdgroup_float8x8 hardware matrix tiles!
kernel void k_dory2_gdp_wy32_gram_kh8(
    constant Dory2GdpWy32GramArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint kh = tgid.x;
  const uint ctask = tgid.y;
  if (kh >= 8u || ctask >= a.total_chunks) return;

  const Dory2Wy32ChunkTask tk = a.tasks[ctask];
  const uint asteps = tk.chunk_len * 3u;

  threadgroup float s_k[96][64];
  threadgroup float s_kt[64][96];
  threadgroup float s_q[32][64];
  threadgroup float s_out_kk[96][96];
  threadgroup float s_out_qk[32][96];

  for (uint idx = tid; idx < 96u * 64u; idx += 128u) {
    const uint i = idx >> 6u;
    const uint d = idx & 63u;
    float v = 0.0f;
    if (i < asteps) {
      const ulong sub = ulong(tk.tok_off) * 3ul + ulong(i);
      v = a.k_norm[(sub * 8ul + ulong(kh)) * 64ul + ulong(d)];
    }
    s_k[i][d] = v;
    s_kt[d][i] = v;
  }
  for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
    const uint t = idx >> 6u;
    const uint d = idx & 63u;
    float v = 0.0f;
    if (t < tk.chunk_len) {
      v = a.q_norm[(ulong(tk.tok_off + t) * 8ul + ulong(kh)) * 64ul + ulong(d)];
    }
    s_q[t][d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 12x12 grid of 8x8 tiles for K * K^T [96, 96] across 4 simdgroups (only lower tiles tr >= tc)
  for (uint tile_id = sg; tile_id < 144u; tile_id += 4u) {
    const uint tr = tile_id / 12u;
    const uint tc = tile_id % 12u;
    simdgroup_float8x8 acc(0.0f);
    if (tr >= tc) {
      for (uint kd = 0u; kd < 64u; kd += 8u) {
        simdgroup_float8x8 mA, mB;
        simdgroup_load(mA, &s_k[tr * 8u][kd], 64ul);
        simdgroup_load(mB, &s_kt[kd][tc * 8u], 96ul);
        simdgroup_multiply_accumulate(acc, mA, mB, acc);
      }
    }
    simdgroup_store(acc, &s_out_kk[tr * 8u][tc * 8u], 96ul);
  }

  // 4x12 grid of 8x8 tiles for Q * K^T [32, 96] across 4 simdgroups
  for (uint tile_id = sg; tile_id < 48u; tile_id += 4u) {
    const uint tr = tile_id / 12u;
    const uint tc = tile_id % 12u;
    simdgroup_float8x8 acc(0.0f);
    for (uint kd = 0u; kd < 64u; kd += 8u) {
      simdgroup_float8x8 mA, mB;
      simdgroup_load(mA, &s_q[tr * 8u][kd], 64ul);
      simdgroup_load(mB, &s_kt[kd][tc * 8u], 96ul);
      simdgroup_multiply_accumulate(acc, mA, mB, acc);
    }
    simdgroup_store(acc, &s_out_qk[tr * 8u][tc * 8u], 96ul);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* kk_dst = a.out_kk + (ulong(ctask) * 8ul + ulong(kh)) * 9216ul;
  for (uint idx = tid; idx < 9216u; idx += 128u) {
    const uint i = idx / 96u;
    const uint j = idx % 96u;
    kk_dst[idx] = (j < i && i < asteps) ? s_out_kk[i][j] : 0.0f;
  }

  device float* qk_dst = a.out_qk + (ulong(ctask) * 8ul + ulong(kh)) * 3072ul;
  for (uint idx = tid; idx < 3072u; idx += 128u) {
    const uint t = idx / 96u;
    const uint j = idx % 96u;
    qk_dst[idx] = (t < tk.chunk_len && j <= (t * 3u + 2u)) ? s_out_qk[t][j] : 0.0f;
  }
}

struct Dory2GdpWy32SolveArgs {
  device const float*              k_norm;
  device const float*              v_conv;
  device const float*              decay;
  device const float*              beta;
  device const float*              gram_kk;
  device const Dory2Wy32ChunkTask* tasks;
  device float*                    out_u;
  device float*                    out_w;
  uint                             total_chunks;
  uint                             v_stride;
};

// Grid: (96, total_chunks, 1), Block: (128, 1, 1)
// Threads 0..31 solve U_c [96, 32] and threads 32..95 solve W_c [96, 64] simultaneously!
kernel void k_dory2_gdp_wy32_solve(
    constant Dory2GdpWy32SolveArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint vh = tgid.x;
  const uint ctask = tgid.y;
  if (vh >= 96u || ctask >= a.total_chunks) return;
  const uint kh = vh / 12u;

  const Dory2Wy32ChunkTask tk = a.tasks[ctask];
  const uint clen = tk.chunk_len;
  const uint asteps = clen * 3u;

  threadgroup float s_d_tok[32];
  threadgroup float s_g_init[32];
  threadgroup float s_g_pair[32][32];
  threadgroup float s_L_blk[16][96];

  if (tid < 32u) {
    s_d_tok[tid] = (tid < clen)
                       ? a.decay[ulong(tk.tok_off + tid) * 96ul + ulong(vh)]
                       : 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float col_vals[96];
  if (tid < 96u) {
    for (uint i = 0u; i < 96u; ++i) {
      if (i >= asteps) { col_vals[i] = 0.0f; continue; }
      const uint ti = i / 3u;
      const uint ui = i % 3u;
      const ulong sub_i = ulong(tk.tok_off) * 3ul + ulong(i);
      const float bi = a.beta[sub_i * 96ul + ulong(vh)];
      if (tid < 32u) {
        const float v = a.v_conv[ulong(tk.tok_off + ti) * ulong(a.v_stride) +
                                 ulong(ui * 96u + vh) * 32ul + ulong(tid)];
        col_vals[i] = bi * v;
      } else {
        const float k = a.k_norm[(sub_i * 8ul + ulong(kh)) * 64ul + ulong(tid - 32u)];
        col_vals[i] = (bi * s_g_init[ti]) * k;
      }
    }
  }

  device const float* kk_base = a.gram_kk + (ulong(ctask) * 8ul + ulong(kh)) * 9216ul;

  for (uint b = 0u; b < 6u; ++b) {
    const uint r0 = b * 16u;
    if (r0 >= asteps) break;
    const uint r_lim = min(r0 + 16u, asteps);

    for (uint idx = tid; idx < 1536u; idx += 128u) {
      const uint lr = idx / 96u;
      const uint j = idx % 96u;
      const uint i = r0 + lr;
      float lv = 0.0f;
      if (i < r_lim && j < i) {
        const ulong sub_i = ulong(tk.tok_off) * 3ul + ulong(i);
        const float bi = a.beta[sub_i * 96ul + ulong(vh)];
        lv = bi * s_g_pair[i / 3u][j / 3u] * kk_base[ulong(i) * 96ul + ulong(j)];
      }
      s_L_blk[lr][j] = lv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 96u) {
      for (uint lr = 0u; lr < (r_lim - r0); ++lr) {
        const uint i = r0 + lr;
        float acc = col_vals[i];
        for (uint j = 0u; j < i; ++j) {
          acc = fma(-s_L_blk[lr][j], col_vals[j], acc);
        }
        col_vals[i] = acc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 32u) {
    device float* u_dst = a.out_u + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 3072ul;
    for (uint i = 0u; i < 96u; ++i) u_dst[ulong(i) * 32ul + ulong(tid)] = col_vals[i];
  } else if (tid < 96u) {
    const uint d = tid - 32u;
    device float* w_dst = a.out_w + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 6144ul;
    for (uint i = 0u; i < 96u; ++i) w_dst[ulong(i) * 64ul + ulong(d)] = col_vals[i];
  }
}

struct Dory2GdpWy32PropPackedArgs {
  device const float*                    q_norm;
  device const float*                    k_norm;
  device const float*                    decay;
  device const float*                    gram_qk;
  device const float*                    wy_u;
  device const float*                    wy_w;
  device const ulong*                    slot_gdp_s_ptrs;
  device const Dory2Wy32PackedSliceMeta* slices;
  device const uint*                     slice_task_base;
  device float*                          readout_out;
  uint                                   total_chunks;
  uint                                   n_slices;
  uint                                   vgdp;
};

// Grid: (96, n_slices, 1), Block: (32, 1, 1) (1 simdgroup, 1 value col per lane)
kernel void k_dory2_gdp_wy32_prop_packed(
    constant Dory2GdpWy32PropPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  col  [[thread_index_in_threadgroup]]) {
  const uint vh = tgid.x;
  const uint si = tgid.y;
  if (vh >= 96u || si >= a.n_slices) return;
  const uint kh = vh / 12u;

  const Dory2Wy32PackedSliceMeta sl = a.slices[si];
  if (sl.tok_len == 0u) return;

  device float* sh =
      reinterpret_cast<device float*>(a.slot_gdp_s_ptrs[sl.slot]) +
      (ulong(a.vgdp) * 96ul + ulong(vh)) * 2048ul;
  float st[64];
  for (uint d = 0u; d < 64u; ++d) st[d] = sh[d * 32u + col];

  threadgroup float s_d_tok[32];
  threadgroup float s_g_init[32];
  threadgroup float s_g_pair[32][32];

  const uint n_chunks = (sl.tok_len + 31u) / 32u;
  const uint base_task = a.slice_task_base[si];
  float delta[96];

  for (uint ci = 0u; ci < n_chunks; ++ci) {
    const uint t0 = sl.tok_off + ci * 32u;
    const uint clen = min(32u, sl.tok_off + sl.tok_len - t0);
    const uint asteps = clen * 3u;
    const uint ctask = base_task + ci;

    s_d_tok[col] = (col < clen)
                       ? a.decay[ulong(t0 + col) * 96ul + ulong(vh)]
                       : 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* u_mat = a.wy_u + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 3072ul;
    device const float* w_mat = a.wy_w + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 6144ul;
    device const float* qk_mat = a.gram_qk + (ulong(ctask) * 8ul + ulong(kh)) * 3072ul;

    for (uint i = 0u; i < asteps; ++i) {
      device const float* w_row = w_mat + ulong(i) * 64ul;
      float ws = 0.0f;
      for (uint d = 0u; d < 64u; ++d) ws = fma(w_row[d], st[d], ws);
      delta[i] = u_mat[ulong(i) * 32ul + ulong(col)] - ws;
    }

    for (uint t = 0u; t < clen; ++t) {
      device const float* q_vec = a.q_norm + (ulong(t0 + t) * 8ul + ulong(kh)) * 64ul;
      device const float* qk_row = qk_mat + ulong(t) * 96ul;
      float qs = 0.0f;
      for (uint d = 0u; d < 64u; ++d) qs = fma(q_vec[d], st[d], qs);
      float acc = s_g_init[t] * qs;
      const uint max_j = t * 3u + 2u;
      for (uint j = 0u; j <= max_j; ++j) {
        acc = fma(s_g_pair[t][j / 3u] * qk_row[j], delta[j], acc);
      }
      a.readout_out[(ulong(t0 + t) * 96ul + ulong(vh)) * 32ul + ulong(col)] = acc;
    }

    const uint t_last = clen - 1u;
    const float g_all = s_g_init[t_last];
    for (uint d = 0u; d < 64u; ++d) st[d] *= g_all;

    for (uint j = 0u; j < asteps; ++j) {
      const float dj = s_g_pair[t_last][j / 3u] * delta[j];
      const ulong sub_j = ulong(t0) * 3ul + ulong(j);
      device const float* k_vec = a.k_norm + (sub_j * 8ul + ulong(kh)) * 64ul;
      for (uint d = 0u; d < 64u; ++d) st[d] = fma(dj, k_vec[d], st[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint d = 0u; d < 64u; ++d) sh[d * 32u + col] = st[d];
}
