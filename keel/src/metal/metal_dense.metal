// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Dense Linear, Router,
// Fused W_o + ShortConv4, and Softcap Unembed Kernels (F32, Q8_0, BF16).
//
// Tuned for Apple M3 Ultra (60 GPU cores, 800 GB/s UMA, 32-lane simdgroup,
// 32 KiB threadgroup memory, hardware simdgroup_bfloat8x8 MMA).
// Note: metal_common.metal is automatically prepended by MetalModule.

// ---------------------------------------------------------------------------
// 1. Exact F32 Router GEMV (1 WG/row) & Prefill Tiled 64x64 F32 GEMM
// ---------------------------------------------------------------------------

// Grid: (N, 1, 1), Block: (128, 1, 1) — 210 WGs across 60 GPU cores!
struct MetalF32Gemv1RowWgArgs {
  device const float* W_f32;
  device const float* X;
  device const float* bias;
  device float*       Y;
  int                 M;
  int                 N;
  int                 K;
};

kernel void k_metal_f32_gemv_1row_wg(
    constant MetalF32Gemv1RowWgArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x);
  if (n >= a.N) return;

  const int k4 = a.K >> 2;
  device const float4* w4 = (device const float4*)(a.W_f32 + ulong(n) * ulong(a.K));
  const float b_val = (a.bias != nullptr) ? a.bias[n] : 0.0f;
  threadgroup float s_red[4][16];

  if (a.M == 1) {
    device const float4* x4 = (device const float4*)a.X;
    float acc = 0.0f;
    int j = int(tid);
    for (; j + 128 < k4; j += 256) {
      const float4 wa = w4[j];
      const float4 wb = w4[j + 128];
      const float4 xa = x4[j];
      const float4 xb = x4[j + 128];
      acc = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc))));
      acc = fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, fma(wb.w, xb.w, acc))));
    }
    if (j < k4) {
      const float4 wa = w4[j];
      const float4 xa = x4[j];
      acc = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc))));
    }
    const float v = simd_sum(acc);
    if (lane == 0u) s_red[sg][0] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      a.Y[n] = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0] + b_val;
    }
    return;
  }

  for (int m0 = 0; m0 < a.M; m0 += 16) {
    const int lim = min(16, a.M - m0);
    float acc[16];
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    int j = int(tid);
    for (; j + 128 < k4; j += 256) {
      const float4 wa = w4[j];
      const float4 wb = w4[j + 128];
      for (int m = 0; m < lim; ++m) {
        device const float4* xm4 = (device const float4*)(a.X + ulong(m0 + m) * ulong(a.K));
        const float4 xa = xm4[j];
        const float4 xb = xm4[j + 128];
        acc[m] = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc[m]))));
        acc[m] = fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, fma(wb.w, xb.w, acc[m]))));
      }
    }
    if (j < k4) {
      const float4 wa = w4[j];
      for (int m = 0; m < lim; ++m) {
        const float4 xa = ((device const float4*)(a.X + ulong(m0 + m) * ulong(a.K)))[j];
        acc[m] = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc[m]))));
      }
    }
    for (int m = 0; m < lim; ++m) {
      const float v = simd_sum(acc[m]);
      if (lane == 0u) s_red[sg][m] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < lim) {
      a.Y[ulong(m0 + int(tid)) * ulong(a.N) + ulong(n)] =
          s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + b_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Tiled 64x64 F32 GEMM for prefill exact router: Y[M, N] = X[M, K] @ W_f32[N, K]^T + bias.
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1)
kernel void k_metal_f32_gemm(
    constant MetalF32Gemv1RowWgArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  threadgroup float sX[64][17];
  threadgroup float sW[64][17];

  const int tn = int(tgid.x) * 64;
  const int tm = int(tgid.y) * 64;
  const int tr = int(tid) >> 4;
  const int tc = int(tid) & 15;

  float acc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

  for (int k0 = 0; k0 < a.K; k0 += 16) {
    for (int idx = int(tid); idx < 64 * 16; idx += 256) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int gm = tm + r;
      const int gn = tn + r;
      const int gk = k0 + c;
      sX[r][c] = (gm < a.M && gk < a.K) ? a.X[ulong(gm) * ulong(a.K) + ulong(gk)] : 0.0f;
      sW[r][c] = (gn < a.N && gk < a.K) ? a.W_f32[ulong(gn) * ulong(a.K) + ulong(gk)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 16; ++kk) {
      const float x0 = sX[tr * 4 + 0][kk];
      const float x1 = sX[tr * 4 + 1][kk];
      const float x2 = sX[tr * 4 + 2][kk];
      const float x3 = sX[tr * 4 + 3][kk];
      const float w0 = sW[tc * 4 + 0][kk];
      const float w1 = sW[tc * 4 + 1][kk];
      const float w2 = sW[tc * 4 + 2][kk];
      const float w3 = sW[tc * 4 + 3][kk];
      acc[0][0] = fma(x0, w0, acc[0][0]); acc[0][1] = fma(x0, w1, acc[0][1]);
      acc[0][2] = fma(x0, w2, acc[0][2]); acc[0][3] = fma(x0, w3, acc[0][3]);
      acc[1][0] = fma(x1, w0, acc[1][0]); acc[1][1] = fma(x1, w1, acc[1][1]);
      acc[1][2] = fma(x1, w2, acc[1][2]); acc[1][3] = fma(x1, w3, acc[1][3]);
      acc[2][0] = fma(x2, w0, acc[2][0]); acc[2][1] = fma(x2, w1, acc[2][1]);
      acc[2][2] = fma(x2, w2, acc[2][2]); acc[2][3] = fma(x2, w3, acc[2][3]);
      acc[3][0] = fma(x3, w0, acc[3][0]); acc[3][1] = fma(x3, w1, acc[3][1]);
      acc[3][2] = fma(x3, w2, acc[3][2]); acc[3][3] = fma(x3, w3, acc[3][3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 4; ++i) {
    const int gm = tm + tr * 4 + i;
    if (gm >= a.M) continue;
    for (int j = 0; j < 4; ++j) {
      const int gn = tn + tc * 4 + j;
      if (gn < a.N) {
        const float b = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        a.Y[ulong(gm) * ulong(a.N) + ulong(gn)] = acc[i][j] + b;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Coalesced Wave32 Q8_0 Row Dot Helper (17 uint loads / 2-block pair + simd_shuffle)
// ---------------------------------------------------------------------------

inline void metal_q8_0_accum_pair_m1(
    uint u,
    uint u_last,
    ulong col,
    bool active,
    uint g,
    ushort base_pair_lane,
    ushort next_lane,
    device const float* X,
    thread float& acc) {
  const uint u_next_shfl = simd_shuffle(u, next_lane);
  const uint u_next = (g < 15u) ? u_next_shfl : u_last;
  const uint d_word0 = simd_shuffle(u, base_pair_lane);
  const uint d_word8 = simd_shuffle(u, ushort(base_pair_lane + 8u));
  const ushort d_bits = (g < 8u) ? ushort(d_word0 & 0xffffu) : ushort(d_word8 >> 16u);
  const uint q4p = (g < 8u) ? ((u >> 16u) | (u_next << 16u)) : u_next;
  if (active) {
    const float d = f16_to_f32(d_bits);
    const float4 qv = float4(
        float(char(q4p & 0xffu)),
        float(char((q4p >> 8u) & 0xffu)),
        float(char((q4p >> 16u) & 0xffu)),
        float(char(q4p >> 24u)));
    const float4 xv = *((device const float4*)(X + col));
    acc = fma(d, dot(qv, xv), acc);
  }
}

inline void metal_q8_0_accum_pair_mr8(
    uint u,
    uint u_last,
    ulong col,
    bool active,
    uint g,
    ushort base_pair_lane,
    ushort next_lane,
    device const float* X,
    int m0,
    int lim,
    int K,
    thread float acc[8]) {
  const uint u_next_shfl = simd_shuffle(u, next_lane);
  const uint u_next = (g < 15u) ? u_next_shfl : u_last;
  const uint d_word0 = simd_shuffle(u, base_pair_lane);
  const uint d_word8 = simd_shuffle(u, ushort(base_pair_lane + 8u));
  const ushort d_bits = (g < 8u) ? ushort(d_word0 & 0xffffu) : ushort(d_word8 >> 16u);
  const uint q4p = (g < 8u) ? ((u >> 16u) | (u_next << 16u)) : u_next;
  if (active) {
    const float d = f16_to_f32(d_bits);
    const float4 wv = d * float4(
        float(char(q4p & 0xffu)),
        float(char((q4p >> 8u) & 0xffu)),
        float(char((q4p >> 16u) & 0xffu)),
        float(char(q4p >> 24u)));
    for (int m = 0; m < lim; ++m) {
      const float4 xv = *((device const float4*)(X + ulong(m0 + m) * ulong(K) + col));
      acc[m] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[m]))));
    }
  }
}

// Fast single-row (M == 1) coalesced 32-lane Q8_0 dot product (requires (K & 63) == 0).
inline float metal_q8_0_row_dot_m1(
    device const uchar* w_row,
    device const float* X,
    int nblk,
    uint lane) {
  const uint p = lane >> 4u;             // 0 or 1 (2 block-pairs = 4 blocks = 128 elems)
  const uint g = lane & 15u;             // 0..15 within the 68-byte 2-block pair
  const uint in_pair_blk = g >> 3u;      // 0 or 1
  const uint q4 = (g & 7u) << 2u;        // 0, 4, ..., 28
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));

  float acc = 0.0f;

  int b0 = 0;
  for (; b0 + 7 < nblk; b0 += 8) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_b = (device const uint*)(w_row + ulong(b0 + 4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint ub = w32_b[g];
    const uint ub_last = (g == 15u) ? w32_b[16] : 0u;
    metal_q8_0_accum_pair_m1(ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                             true, g, base_pair_lane, next_lane, X, acc);
    metal_q8_0_accum_pair_m1(ub, ub_last, ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                             true, g, base_pair_lane, next_lane, X, acc);
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_m1(ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                             true, g, base_pair_lane, next_lane, X, acc);
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ua_last = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_m1(ua, ua_last, ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4),
                             p == 0u, g, base_pair_lane, next_lane, X, acc);
  }
  return acc;
}

// Multi-row (1..8 rows per pass) coalesced 32-lane Q8_0 dot product (requires (K & 63) == 0).
inline void metal_q8_0_row_dot_mr8(
    device const uchar* w_row,
    device const float* X,
    int m0,
    int lim,
    int K,
    int nblk,
    uint lane,
    thread float acc[8]) {
  for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));

  int b0 = 0;
  for (; b0 + 7 < nblk; b0 += 8) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_b = (device const uint*)(w_row + ulong(b0 + 4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint ub = w32_b[g];
    const uint ub_last = (g == 15u) ? w32_b[16] : 0u;
    metal_q8_0_accum_pair_mr8(ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                              true, g, base_pair_lane, next_lane, X, m0, lim, K, acc);
    metal_q8_0_accum_pair_mr8(ub, ub_last, ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                              true, g, base_pair_lane, next_lane, X, m0, lim, K, acc);
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_mr8(ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
                              true, g, base_pair_lane, next_lane, X, m0, lim, K, acc);
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ua_last = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_mr8(ua, ua_last, ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4),
                              p == 0u, g, base_pair_lane, next_lane, X, m0, lim, K, acc);
  }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Fused6 GEMV (M=1..16) & Hardware simdgroup_bfloat8x8 WMMA (M>=17)
// ---------------------------------------------------------------------------

// Grid: (ceil(slabs.off[n_slabs] / 4), 1, 1), Block: (128, 1, 1)
struct MetalQ8GemvFused6Args {
  MetalFusedQ8Slabs6  slabs;
  device const float* X;
  device const float* single_bias;  // optional bias when n_slabs == 1
  int                 M;
  int                 K;
  int                 n_slabs;
};

kernel void k_metal_q8_0_gemv_fused6(
    constant MetalQ8GemvFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = int(tgid.x) * 4 + int(sg);
  if (g_row >= a.slabs.off[a.n_slabs]) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_row >= a.slabs.off[s]) si = s;
  }
  const int local_n = g_row - a.slabs.off[si];
  const int slab_n = a.slabs.n[si];
  const int nblk = a.K >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* w_row = a.slabs.w[si] + ulong(local_n) * row_bytes;
  device float* y_dst = a.slabs.y[si];
  const float bias_v = (a.n_slabs == 1 && a.single_bias != nullptr) ? a.single_bias[local_n] : 0.0f;

  if ((a.K & 63) == 0) {
    if (a.M == 1) {
      const float v = simd_sum(metal_q8_0_row_dot_m1(w_row, a.X, nblk, lane));
      if (lane == 0u) y_dst[local_n] = v + bias_v;
      return;
    }
    for (int m0 = 0; m0 < a.M; m0 += 8) {
      const int lim = min(8, a.M - m0);
      float acc[8];
      metal_q8_0_row_dot_mr8(w_row, a.X, m0, lim, a.K, nblk, lane, acc);
      for (int m = 0; m < lim; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) {
          y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
        }
      }
    }
    return;
  }

  // Fallback for odd nblk (32-element multiple K).
  for (int m = 0; m < a.M; ++m) {
    device const float* xm = a.X + ulong(m) * ulong(a.K);
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
      device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
      const ushort d_bits = *((device const ushort*)blk);
      const float d = f16_to_f32(d_bits);
      const float q = float(char(blk[2u + lane]));
      acc = fma(d * q, xm[ulong(b) * 32ul + ulong(lane)], acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) y_dst[ulong(m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
  }
}

// Hardware simdgroup_bfloat8x8 Q8_0 Fused6 Prefill GEMM (tile 32x64, BK=32).
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: (128, 1, 1)
// Note: slabs.off[s] holds the prefix sum of N-tile counts ceil(slabs.n[s] / 64)!
struct MetalQ8WmmaFused6Args {
  MetalFusedQ8Slabs6  slabs;
  device const uchar* X_ptr;        // float* when x_is_bf16 == 0, ushort* when x_is_bf16 != 0
  device const float* single_bias;  // optional bias when n_slabs == 1
  int                 M;
  int                 K;
  int                 n_slabs;
  int                 x_is_bf16;
};

kernel void k_metal_q8_0_wmma_fused6(
    constant MetalQ8WmmaFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_tile = int(tgid.x);
  const int tile_m = int(tgid.y) * 32;
  if (g_tile >= a.slabs.off[a.n_slabs] || tile_m >= a.M) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_tile >= a.slabs.off[s]) si = s;
  }
  const int tile_n = (g_tile - a.slabs.off[si]) * 64;
  const int slab_n = a.slabs.n[si];
  const int nblk = a.K >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* W_q8 = a.slabs.w[si];
  device float* Y_dst = a.slabs.y[si];

  threadgroup bfloat sX[32][32];
  threadgroup bfloat sW[64][32];
  threadgroup float  sC[32][64];

  simdgroup_float8x8 acc[2][4];
  for (int im = 0; im < 2; ++im)
    for (int in = 0; in < 4; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wm = int(sg >> 1u) * 16;  // 0 or 16
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  const int xr = int(tid >> 2u);      // 0..31
  const int xc = int((tid & 3u) << 3u); // 0, 8, 16, 24
  const int wr = int(tid >> 1u);      // 0..63
  const int wc = int((tid & 1u) << 4u); // 0 or 16
  const int gm_ld = tile_m + xr;
  const int gn_ld = tile_n + wr;

  device const float* x_f32_row =
      (a.x_is_bf16 == 0 && gm_ld < a.M) ? (((device const float*)a.X_ptr) + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const ushort* x_bf16_row =
      (a.x_is_bf16 != 0 && gm_ld < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const uchar* w_row_ptr =
      (gn_ld < slab_n) ? (W_q8 + ulong(gn_ld) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    // Load sX[32][32] (8 elements per thread).
    if (x_bf16_row != nullptr) {
      const uint4 u = *((device const uint4*)(x_bf16_row + k0 + xc));
      *((threadgroup uint4*)(&sX[xr][xc])) = u;
    } else if (x_f32_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
      sX[xr][xc + 0] = bfloat(v0.x); sX[xr][xc + 1] = bfloat(v0.y);
      sX[xr][xc + 2] = bfloat(v0.z); sX[xr][xc + 3] = bfloat(v0.w);
      sX[xr][xc + 4] = bfloat(v1.x); sX[xr][xc + 5] = bfloat(v1.y);
      sX[xr][xc + 6] = bfloat(v1.z); sX[xr][xc + 7] = bfloat(v1.w);
    } else {
      *((threadgroup uint4*)(&sX[xr][xc])) = uint4(0u);
    }

    // Dequantize sW[64][32] (16 elements per thread from Q8_0 block b).
    if (w_row_ptr != nullptr) {
      device const uchar* blk = w_row_ptr + ulong(b) * kMetalQ8_0BlockBytes;
      const float sc = f16_to_f32(*((device const ushort*)blk));
      device const char* qs = (device const char*)(blk + 2 + wc);
      for (int j = 0; j < 16; ++j) {
        sW[wr][wc + j] = bfloat(sc * float(qs[j]));
      }
    } else {
      for (int j = 0; j < 16; ++j) sW[wr][wc + j] = bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int im = 0; im < 2; ++im) {
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);
  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gn = tile_n + lc;
    if (gm < a.M && gn < slab_n) {
      const float bv = has_bias ? a.single_bias[gn] : 0.0f;
      Y_dst[ulong(gm) * ulong(slab_n) + ulong(gn)] = sC[lr][lc] + bv;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Q8_0 W_o + ShortConv4 + Residual Decode (hist_trace == nullptr fast skip!)
// ---------------------------------------------------------------------------

// Grid: (ceil(D / 4), 1, 1), Block: (128, 1, 1)
struct MetalWoQ8SconvDecodeArgs {
  device const uchar*                  W_q8;
  device const float*                  X;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       hist_trace;
  int                                  n_visits;
  int                                  visit;
  int                                  M;
  int                                  D;
  int                                  q_dim;
  int                                  add_to_out;
};

kernel void k_metal_w_o_q8_sconv_decode(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 4 + int(sg);
  if (c >= a.D) return;

  const int nblk = a.q_dim >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* w_row = a.W_q8 + ulong(c) * row_bytes;

  threadgroup float sAcc[4][16];
  if (a.M == 1 && (a.q_dim & 63) == 0) {
    const float v = simd_sum(metal_q8_0_row_dot_m1(w_row, a.X, nblk, lane));
    if (lane == 0u) sAcc[sg][0] = v;
  } else if ((a.q_dim & 63) == 0 && a.M <= 16) {
    for (int m0 = 0; m0 < a.M; m0 += 8) {
      const int lim = min(8, a.M - m0);
      float acc[8];
      metal_q8_0_row_dot_mr8(w_row, a.X, m0, lim, a.q_dim, nblk, lane, acc);
      for (int m = 0; m < lim; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) sAcc[sg][m0 + m] = v;
      }
    }
  } else {
    for (int m = 0; m < a.M && m < 16; ++m) {
      device const float* xm = a.X + ulong(m) * ulong(a.q_dim);
      float acc = 0.0f;
      for (int b = 0; b < nblk; ++b) {
        device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
        const float d = f16_to_f32(*((device const ushort*)blk));
        acc = fma(d * float(char(blk[2u + lane])), xm[ulong(b) * 32ul + ulong(lane)], acc);
      }
      const float v = simd_sum(acc);
      if (lane == 0u) sAcc[sg][m] = v;
    }
  }
  if (lane != 0u) return;

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const ulong ch = ulong(a.D);
  for (int sp_idx = 0; sp_idx < a.n_spans; ++sp_idx) {
    const MetalShortConvSpanDesc sp = a.spans[sp_idx];
    const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
    ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
    ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
    ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
    if (a.hist_trace != nullptr) {
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 5ul + 0ul) * 3ul * ch;
      a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
      a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
      a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
    }
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const float xc = sAcc[sg][row];
      const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                         bw.z * bf16_to_f32(t2) + bw.w * xc + xc;
      const float val = conv * kMetalShortConvInvSqrt5;
      const ulong row_off = ulong(row) * ch + ulong(c);
      if (a.add_to_out != 0) {
        a.y_out[row_off] += val;
      } else {
        a.y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc);
      if (a.hist_trace != nullptr) {
        const ulong tr_base =
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 5ul + ulong(r + 1)) * 3ul * ch;
        a.hist_trace[tr_base + 0ul * ch + ulong(c)] = t0;
        a.hist_trace[tr_base + 1ul * ch + ulong(c)] = t1;
        a.hist_trace[tr_base + 2ul * ch + ulong(c)] = t2;
      }
    }
    a.hist_live[h_base + 0ul * ch + ulong(c)] = t0;
    a.hist_live[h_base + 1ul * ch + ulong(c)] = t1;
    a.hist_live[h_base + 2ul * ch + ulong(c)] = t2;
  }
}

// ---------------------------------------------------------------------------
// 5. BF16 Fused6 GEMV, Hardware simdgroup_bfloat8x8 WMMA, & Fused BF16 W_o + ShortConv4
//    (Handles Inkwell v2 blk.44..47 BF16 w_o, DSpark v2 5L BF16 dense, & Vellum!)
// ---------------------------------------------------------------------------

// Grid: (ceil(slabs.off[n_slabs] / 4), 1, 1), Block: (128, 1, 1)
struct MetalBf16GemvFused6Args {
  MetalFusedBf16Slabs6 slabs;
  device const float*  X;
  device const float*  single_bias;  // optional bias when n_slabs == 1
  int                  M;
  int                  K;
  int                  n_slabs;
};

kernel void k_metal_bf16_gemv_fused6(
    constant MetalBf16GemvFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = int(tgid.x) * 4 + int(sg);
  if (g_row >= a.slabs.off[a.n_slabs]) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_row >= a.slabs.off[s]) si = s;
  }
  const int local_n = g_row - a.slabs.off[si];
  const int slab_n = a.slabs.n[si];
  device const ushort* w_row = a.slabs.w[si] + ulong(local_n) * ulong(a.K);
  device float* y_dst = a.slabs.y[si];
  const float bias_v = (a.n_slabs == 1 && a.single_bias != nullptr) ? a.single_bias[local_n] : 0.0f;

  const int k8_total = a.K >> 3;
  device const uint4* w_v4 = (device const uint4*)w_row;

  if ((a.K & 7) == 0 && a.M == 1) {
    float acc0 = 0.0f, acc1 = 0.0f;
    int k8 = int(lane);
    for (; k8 + 32 < k8_total; k8 += 64) {
      const uint4 wq0 = w_v4[k8];
      const uint4 wq1 = w_v4[k8 + 32];
      const int c0 = k8 << 3;
      const int c1 = (k8 + 32) << 3;
      const float4 x00 = *((device const float4*)(a.X + c0));
      const float4 x01 = *((device const float4*)(a.X + c0 + 4));
      const float4 x10 = *((device const float4*)(a.X + c1));
      const float4 x11 = *((device const float4*)(a.X + c1 + 4));
      acc0 = fma(bf16_to_f32(ushort(wq0.x & 0xffffu)), x00.x, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.x >> 16u)),    x00.y, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.y & 0xffffu)), x00.z, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.y >> 16u)),    x00.w, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.z & 0xffffu)), x01.x, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.z >> 16u)),    x01.y, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.w & 0xffffu)), x01.z, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq0.w >> 16u)),    x01.w, acc0);
      acc1 = fma(bf16_to_f32(ushort(wq1.x & 0xffffu)), x10.x, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.x >> 16u)),    x10.y, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.y & 0xffffu)), x10.z, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.y >> 16u)),    x10.w, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.z & 0xffffu)), x11.x, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.z >> 16u)),    x11.y, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.w & 0xffffu)), x11.z, acc1);
      acc1 = fma(bf16_to_f32(ushort(wq1.w >> 16u)),    x11.w, acc1);
    }
    if (k8 < k8_total) {
      const uint4 wq = w_v4[k8];
      const int col = k8 << 3;
      const float4 x0 = *((device const float4*)(a.X + col));
      const float4 x1 = *((device const float4*)(a.X + col + 4));
      acc0 = fma(bf16_to_f32(ushort(wq.x & 0xffffu)), x0.x, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.x >> 16u)),    x0.y, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.y & 0xffffu)), x0.z, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.y >> 16u)),    x0.w, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.z & 0xffffu)), x1.x, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.z >> 16u)),    x1.y, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.w & 0xffffu)), x1.z, acc0);
      acc0 = fma(bf16_to_f32(ushort(wq.w >> 16u)),    x1.w, acc0);
    }
    const float v = simd_sum(acc0 + acc1);
    if (lane == 0u) y_dst[local_n] = v + bias_v;
    return;
  }

  if ((a.K & 7) == 0) {
    for (int m0 = 0; m0 < a.M; m0 += 8) {
      const int lim = min(8, a.M - m0);
      float acc[8];
      for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
      for (int k8 = int(lane); k8 < k8_total; k8 += 32) {
        const uint4 wq = w_v4[k8];
        const float4 w0 = float4(
            bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
            bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
        const float4 w1 = float4(
            bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
            bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
        const int col = k8 << 3;
        for (int m = 0; m < lim; ++m) {
          device const float* xm = a.X + ulong(m0 + m) * ulong(a.K) + ulong(col);
          const float4 x0 = *((device const float4*)xm);
          const float4 x1 = *((device const float4*)(xm + 4));
          acc[m] = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x0.z, fma(w0.w, x0.w, acc[m]))));
          acc[m] = fma(w1.x, x1.x, fma(w1.y, x1.y, fma(w1.z, x1.z, fma(w1.w, x1.w, acc[m]))));
        }
      }
      for (int m = 0; m < lim; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
      }
    }
    return;
  }

  for (int m = 0; m < a.M; ++m) {
    device const float* xm = a.X + ulong(m) * ulong(a.K);
    float acc = 0.0f;
    for (int k = int(lane); k < a.K; k += 32) {
      acc = fma(bf16_to_f32(w_row[k]), xm[k], acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) y_dst[ulong(m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
  }
}

// Hardware simdgroup_bfloat8x8 BF16 Fused6 Prefill GEMM (tile 32x64, BK=32).
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: (128, 1, 1)
// Note: slabs.off[s] holds the prefix sum of N-tile counts ceil(slabs.n[s] / 64)!
struct MetalBf16WmmaFused6Args {
  MetalFusedBf16Slabs6 slabs;
  device const uchar*  X_ptr;        // float* when x_is_bf16 == 0, ushort* when x_is_bf16 != 0
  device const float*  single_bias;  // optional bias when n_slabs == 1
  int                  M;
  int                  K;
  int                  n_slabs;
  int                  x_is_bf16;
};

kernel void k_metal_bf16_wmma_fused6(
    constant MetalBf16WmmaFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_tile = int(tgid.x);
  const int tile_m = int(tgid.y) * 32;
  if (g_tile >= a.slabs.off[a.n_slabs] || tile_m >= a.M) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_tile >= a.slabs.off[s]) si = s;
  }
  const int tile_n = (g_tile - a.slabs.off[si]) * 64;
  const int slab_n = a.slabs.n[si];
  device const ushort* W_bf16 = a.slabs.w[si];
  device float* Y_dst = a.slabs.y[si];

  threadgroup bfloat sX[32][32];
  threadgroup bfloat sW[64][32];
  threadgroup float  sC[32][64];

  simdgroup_float8x8 acc[2][4];
  for (int im = 0; im < 2; ++im)
    for (int in = 0; in < 4; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;

  const int xr = int(tid >> 2u);        // 0..31
  const int xc = int((tid & 3u) << 3u); // 0, 8, 16, 24
  const int gm_ld = tile_m + xr;
  const int gn0 = tile_n + xr;
  const int gn1 = tile_n + xr + 32;

  device const float* x_f32_row =
      (a.x_is_bf16 == 0 && gm_ld < a.M) ? (((device const float*)a.X_ptr) + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const ushort* x_bf16_row =
      (a.x_is_bf16 != 0 && gm_ld < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const ushort* w_row0 = (gn0 < slab_n) ? (W_bf16 + ulong(gn0) * ulong(a.K)) : nullptr;
  device const ushort* w_row1 = (gn1 < slab_n) ? (W_bf16 + ulong(gn1) * ulong(a.K)) : nullptr;

  for (int k0 = 0; k0 < a.K; k0 += 32) {
    const bool k_ok8 = (k0 + xc + 8 <= a.K);
    if (k_ok8 && x_bf16_row != nullptr) {
      *((threadgroup uint4*)(&sX[xr][xc])) = *((device const uint4*)(x_bf16_row + k0 + xc));
    } else if (k_ok8 && x_f32_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
      sX[xr][xc + 0] = bfloat(v0.x); sX[xr][xc + 1] = bfloat(v0.y);
      sX[xr][xc + 2] = bfloat(v0.z); sX[xr][xc + 3] = bfloat(v0.w);
      sX[xr][xc + 4] = bfloat(v1.x); sX[xr][xc + 5] = bfloat(v1.y);
      sX[xr][xc + 6] = bfloat(v1.z); sX[xr][xc + 7] = bfloat(v1.w);
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        if (gk < a.K && x_bf16_row != nullptr) sX[xr][xc + j] = as_type<bfloat>(x_bf16_row[gk]);
        else if (gk < a.K && x_f32_row != nullptr) sX[xr][xc + j] = bfloat(x_f32_row[gk]);
        else sX[xr][xc + j] = bfloat(0.0f);
      }
    }

    if (k_ok8 && w_row0 != nullptr) {
      *((threadgroup uint4*)(&sW[xr][xc])) = *((device const uint4*)(w_row0 + k0 + xc));
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        sW[xr][xc + j] = (gk < a.K && w_row0 != nullptr) ? as_type<bfloat>(w_row0[gk]) : bfloat(0.0f);
      }
    }
    if (k_ok8 && w_row1 != nullptr) {
      *((threadgroup uint4*)(&sW[xr + 32][xc])) = *((device const uint4*)(w_row1 + k0 + xc));
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        sW[xr + 32][xc + j] = (gk < a.K && w_row1 != nullptr) ? as_type<bfloat>(w_row1[gk]) : bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int im = 0; im < 2; ++im) {
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);
  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gn = tile_n + lc;
    if (gm < a.M && gn < slab_n) {
      const float bv = has_bias ? a.single_bias[gn] : 0.0f;
      Y_dst[ulong(gm) * ulong(slab_n) + ulong(gn)] = sC[lr][lc] + bv;
    }
  }
}

// Fused BF16 W_o + ShortConv4 + Residual Decode (hist_trace == nullptr fast skip!).
// Grid: (ceil(D / 4), 1, 1), Block: (128, 1, 1)
struct MetalWoBf16SconvDecodeArgs {
  device const ushort*                 W_bf16;
  device const float*                  X;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       hist_trace;
  int                                  n_visits;
  int                                  visit;
  int                                  M;
  int                                  D;
  int                                  q_dim;
  int                                  add_to_out;
};

kernel void k_metal_w_o_bf16_sconv_decode(
    constant MetalWoBf16SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 4 + int(sg);
  if (c >= a.D) return;

  device const uint4* w_v4 = (device const uint4*)(a.W_bf16 + ulong(c) * ulong(a.q_dim));
  const int k8_total = a.q_dim >> 3;
  threadgroup float sAcc[4][16];

  for (int m0 = 0; m0 < a.M && m0 < 16; m0 += 8) {
    const int lim = min(8, min(a.M, 16) - m0);
    float acc[8];
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int k8 = int(lane); k8 < k8_total; k8 += 32) {
      const uint4 wq = w_v4[k8];
      const float4 w0 = float4(
          bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
          bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
      const float4 w1 = float4(
          bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
          bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
      const int col = k8 << 3;
      for (int m = 0; m < lim; ++m) {
        device const float* xm = a.X + ulong(m0 + m) * ulong(a.q_dim) + ulong(col);
        const float4 x0 = *((device const float4*)xm);
        const float4 x1 = *((device const float4*)(xm + 4));
        acc[m] = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x0.z, fma(w0.w, x0.w, acc[m]))));
        acc[m] = fma(w1.x, x1.x, fma(w1.y, x1.y, fma(w1.z, x1.z, fma(w1.w, x1.w, acc[m]))));
      }
    }
    for (int m = 0; m < lim; ++m) {
      const float v = simd_sum(acc[m]);
      if (lane == 0u) sAcc[sg][m0 + m] = v;
    }
  }
  if (lane != 0u) return;

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const ulong ch = ulong(a.D);
  for (int sp_idx = 0; sp_idx < a.n_spans; ++sp_idx) {
    const MetalShortConvSpanDesc sp = a.spans[sp_idx];
    const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
    ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
    ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
    ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
    if (a.hist_trace != nullptr) {
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 5ul + 0ul) * 3ul * ch;
      a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
      a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
      a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
    }
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const float xc = sAcc[sg][row];
      const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                         bw.z * bf16_to_f32(t2) + bw.w * xc + xc;
      const float val = conv * kMetalShortConvInvSqrt5;
      const ulong row_off = ulong(row) * ch + ulong(c);
      if (a.add_to_out != 0) {
        a.y_out[row_off] += val;
      } else {
        a.y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc);
      if (a.hist_trace != nullptr) {
        const ulong tr_base =
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 5ul + ulong(r + 1)) * 3ul * ch;
        a.hist_trace[tr_base + 0ul * ch + ulong(c)] = t0;
        a.hist_trace[tr_base + 1ul * ch + ulong(c)] = t1;
        a.hist_trace[tr_base + 2ul * ch + ulong(c)] = t2;
      }
    }
    a.hist_live[h_base + 0ul * ch + ulong(c)] = t0;
    a.hist_live[h_base + 1ul * ch + ulong(c)] = t1;
    a.hist_live[h_base + 2ul * ch + ulong(c)] = t2;
  }
}

// ---------------------------------------------------------------------------
// 6. Softcap Unembed (Q8_0 GEMV + Hardware simdgroup_bfloat8x8 WMMA + BF16)
//    Supports full 200,058 vocab AND DSpark v2 subvocab!
// ---------------------------------------------------------------------------

// Grid: (ceil(vocab_unpadded / 4), 1, 1), Block: (128, 1, 1)
struct MetalUnembedSoftcapQ8Args {
  device const float* h_norm;
  device const uchar* w_out_q8;
  device float*       logits_out;
  int                 n_logit_rows;
  int                 hidden;
  int                 vocab_unpadded;
  float               softcap;
};

kernel void k_metal_unembed_softcap_q8_0(
    constant MetalUnembedSoftcapQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int v = int(tgid.x) * 4 + int(sg);
  if (v >= a.vocab_unpadded) return;

  const int nblk = a.hidden >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* w_row = a.w_out_q8 + ulong(v) * row_bytes;
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

  if ((a.hidden & 63) == 0) {
    if (a.n_logit_rows == 1) {
      const float dot_v = simd_sum(metal_q8_0_row_dot_m1(w_row, a.h_norm, nblk, lane));
      if (lane == 0u) {
        a.logits_out[v] = (a.softcap > 0.0f) ? (a.softcap * tanh(dot_v * inv_cap)) : dot_v;
      }
      return;
    }
    for (int m0 = 0; m0 < a.n_logit_rows; m0 += 8) {
      const int lim = min(8, a.n_logit_rows - m0);
      float acc[8];
      metal_q8_0_row_dot_mr8(w_row, a.h_norm, m0, lim, a.hidden, nblk, lane, acc);
      for (int m = 0; m < lim; ++m) {
        const float dot_v = simd_sum(acc[m]);
        if (lane == 0u) {
          a.logits_out[ulong(m0 + m) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(dot_v * inv_cap)) : dot_v;
        }
      }
    }
    return;
  }

  for (int m = 0; m < a.n_logit_rows; ++m) {
    device const float* hr = a.h_norm + ulong(m) * ulong(a.hidden);
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
      device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
      const float d = f16_to_f32(*((device const ushort*)blk));
      acc = fma(d * float(char(blk[2u + lane])), hr[ulong(b) * 32ul + ulong(lane)], acc);
    }
    const float dot_v = simd_sum(acc);
    if (lane == 0u) {
      a.logits_out[ulong(m) * ulong(a.vocab_unpadded) + ulong(v)] =
          (a.softcap > 0.0f) ? (a.softcap * tanh(dot_v * inv_cap)) : dot_v;
    }
  }
}

// Hardware simdgroup_bfloat8x8 Q8_0 Unembed + Softcap for large n_logit_rows (>= 9).
// Grid: (ceil(vocab_unpadded / 64), ceil(n_logit_rows / 32), 1), Block: (128, 1, 1)
kernel void k_metal_unembed_softcap_q8_0_wmma(
    constant MetalUnembedSoftcapQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_v = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 32;
  if (tile_v >= a.vocab_unpadded || tile_m >= a.n_logit_rows) return;

  const int nblk = a.hidden >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;

  threadgroup bfloat sH[32][32];
  threadgroup bfloat sW[64][32];
  threadgroup float  sC[32][64];

  simdgroup_float8x8 acc[2][4];
  for (int im = 0; im < 2; ++im)
    for (int in = 0; in < 4; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int hr = int(tid >> 2u);
  const int hc = int((tid & 3u) << 3u);
  const int wr = int(tid >> 1u);
  const int wc = int((tid & 1u) << 4u);
  const int gm_ld = tile_m + hr;
  const int gv_ld = tile_v + wr;

  device const float* h_row =
      (gm_ld < a.n_logit_rows) ? (a.h_norm + ulong(gm_ld) * ulong(a.hidden)) : nullptr;
  device const uchar* w_row =
      (gv_ld < a.vocab_unpadded) ? (a.w_out_q8 + ulong(gv_ld) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    if (h_row != nullptr) {
      const float4 v0 = *((device const float4*)(h_row + k0 + hc));
      const float4 v1 = *((device const float4*)(h_row + k0 + hc + 4));
      sH[hr][hc + 0] = bfloat(v0.x); sH[hr][hc + 1] = bfloat(v0.y);
      sH[hr][hc + 2] = bfloat(v0.z); sH[hr][hc + 3] = bfloat(v0.w);
      sH[hr][hc + 4] = bfloat(v1.x); sH[hr][hc + 5] = bfloat(v1.y);
      sH[hr][hc + 6] = bfloat(v1.z); sH[hr][hc + 7] = bfloat(v1.w);
    } else {
      *((threadgroup uint4*)(&sH[hr][hc])) = uint4(0u);
    }
    if (w_row != nullptr) {
      device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
      const float sc = f16_to_f32(*((device const ushort*)blk));
      device const char* qs = (device const char*)(blk + 2 + wc);
      for (int j = 0; j < 16; ++j) sW[wr][wc + j] = bfloat(sc * float(qs[j]));
    } else {
      for (int j = 0; j < 16; ++j) sW[wr][wc + j] = bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sH[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sH[wm + 8][ks], 32, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int im = 0; im < 2; ++im) {
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;
  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gv = tile_v + lc;
    if (gm < a.n_logit_rows && gv < a.vocab_unpadded) {
      const float s = sC[lr][lc];
      a.logits_out[ulong(gm) * ulong(a.vocab_unpadded) + ulong(gv)] =
          (a.softcap > 0.0f) ? (a.softcap * tanh(s * inv_cap)) : s;
    }
  }
}

// BF16 Unembed + Softcap (Grid: (ceil(vocab_unpadded / 4), 1, 1), Block: (128, 1, 1)).
struct MetalUnembedSoftcapBf16Args {
  device const float*  h_norm;
  device const ushort* w_out_bf16;
  device float*        logits_out;
  int                  n_logit_rows;
  int                  hidden;
  int                  vocab_unpadded;
  float                softcap;
};

kernel void k_metal_unembed_softcap_bf16(
    constant MetalUnembedSoftcapBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int v = int(tgid.x) * 4 + int(sg);
  if (v >= a.vocab_unpadded) return;
  device const ushort* w_row = a.w_out_bf16 + ulong(v) * ulong(a.hidden);
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

  for (int m = 0; m < a.n_logit_rows; ++m) {
    device const float* hr = a.h_norm + ulong(m) * ulong(a.hidden);
    float acc = 0.0f;
    for (int j = int(lane); j < a.hidden; j += 32) {
      acc = fma(hr[j], bf16_to_f32(w_row[j]), acc);
    }
    const float dot_v = simd_sum(acc);
    if (lane == 0u) {
      a.logits_out[ulong(m) * ulong(a.vocab_unpadded) + ulong(v)] =
          (a.softcap > 0.0f) ? (a.softcap * tanh(dot_v * inv_cap)) : dot_v;
    }
  }
}
