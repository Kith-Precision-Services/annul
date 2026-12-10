// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Dense Linear, Router,
// Fused W_o + ShortConv4, and Softcap Unembed Kernels (F32, Q8_0, BF16).
//
// Tuned for Apple M3 Ultra (60 GPU cores, 800 GB/s UMA, 32-lane simdgroup,
// 32 KiB threadgroup memory, hardware simdgroup_bfloat8x8 & simdgroup_float8x8 MMA,
// zero-spill compile-time specialized M=1..4 register accumulators).
// Note: metal_common.metal is automatically prepended by MetalModule.

// ---------------------------------------------------------------------------
// 1. Exact F32 Router GEMV (1 WG/row, 0-spill kM=1..4) & Hardware FP32 GEMM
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

template <int kM>
inline void metal_f32_gemv_1row_chunk(
    device const float4* w4,
    device const float* X,
    device float* Y,
    threadgroup float s_red[4][4],
    float b_val,
    int m0,
    int N,
    int K,
    int k4,
    int n,
    uint tid,
    uint lane,
    uint sg) {
  float acc[kM];
  device const float4* x4[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
    x4[m] = (device const float4*)(X + ulong(m0 + m) * ulong(K));
  }

  int j = int(tid);
  for (; j + 128 < k4; j += 256) {
    const float4 wa = w4[j];
    const float4 wb = w4[j + 128];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float4 xa = x4[m][j];
      const float4 xb = x4[m][j + 128];
      acc[m] = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc[m]))));
      acc[m] = fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, fma(wb.w, xb.w, acc[m]))));
    }
  }
  if (j < k4) {
    const float4 wa = w4[j];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float4 xa = x4[m][j];
      acc[m] = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, acc[m]))));
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float v = simd_sum(acc[m]);
    if (lane == 0u) s_red[sg][m] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(tid) < kM) {
    Y[ulong(m0 + int(tid)) * ulong(N) + ulong(n)] =
        s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + b_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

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
  threadgroup float s_red[4][4];

  if (a.M == 1) {
    metal_f32_gemv_1row_chunk<1>(w4, a.X, a.Y, s_red, b_val, 0, a.N, a.K, k4, n, tid, lane, sg);
    return;
  }

  for (int m0 = 0; m0 < a.M; m0 += 4) {
    const int lim = min(4, a.M - m0);
    switch (lim) {
      case 1:
        metal_f32_gemv_1row_chunk<1>(w4, a.X, a.Y, s_red, b_val, m0, a.N, a.K, k4, n, tid, lane, sg);
        break;
      case 2:
        metal_f32_gemv_1row_chunk<2>(w4, a.X, a.Y, s_red, b_val, m0, a.N, a.K, k4, n, tid, lane, sg);
        break;
      case 3:
        metal_f32_gemv_1row_chunk<3>(w4, a.X, a.Y, s_red, b_val, m0, a.N, a.K, k4, n, tid, lane, sg);
        break;
      default:
        metal_f32_gemv_1row_chunk<4>(w4, a.X, a.Y, s_red, b_val, m0, a.N, a.K, k4, n, tid, lane, sg);
        break;
    }
  }
}

// Hardware simdgroup_float8x8 Exact FP32 GEMM (tile 64x64, BK=16, 16 KiB TG -> 2 WGs/core).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1)
kernel void k_metal_f32_gemm(
    constant MetalF32Gemv1RowWgArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup float sX[64][16];  // 4 KiB
  threadgroup float sW[64][16];  // 4 KiB
  threadgroup float sC[32][64];  // 8 KiB (staged 2 x 32x64 epilogue -> 16 KiB total!)

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  // 8 simdgroups -> 4 along M (16 rows each) x 2 along N (32 cols each).
  const int wm = int(sg >> 1u) * 16;  // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;   // 0, 32

  // 256 threads load 64x16 = 1024 floats -> 1 float4 per thread!
  const int lr = int(tid >> 2u);        // 0..63
  const int lc = int((tid & 3u) << 2u); // 0, 4, 8, 12
  const int gm_ld = tile_m + lr;
  const int gn_ld = tile_n + lr;
  device const float* x_row = (gm_ld < a.M) ? (a.X + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const float* w_row = (gn_ld < a.N) ? (a.W_f32 + ulong(gn_ld) * ulong(a.K)) : nullptr;

  for (int k0 = 0; k0 < a.K; k0 += 16) {
    const bool k_ok4 = (k0 + lc + 4 <= a.K);
    if (k_ok4 && x_row != nullptr) {
      *((threadgroup float4*)(&sX[lr][lc])) = *((device const float4*)(x_row + k0 + lc));
    } else {
      for (int j = 0; j < 4; ++j) {
        const int gk = k0 + lc + j;
        sX[lr][lc + j] = (x_row != nullptr && gk < a.K) ? x_row[gk] : 0.0f;
      }
    }
    if (k_ok4 && w_row != nullptr) {
      *((threadgroup float4*)(&sW[lr][lc])) = *((device const float4*)(w_row + k0 + lc));
    } else {
      for (int j = 0; j < 4; ++j) {
        const int gk = k0 + lc + j;
        sW[lr][lc + j] = (w_row != nullptr && gk < a.K) ? w_row[gk] : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 16, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 16, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 16, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Staged 2 x (32 x 64) epilogue.
  const int my_half = int(sg >> 2u);  // 0 for wm=0,16; 1 for wm=32,48
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    if (my_half == half_idx) {
      const int local_wm = wm - half_idx * 32;
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[im][in], &sC[local_wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 64; idx += 256) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int gm = tile_m + half_idx * 32 + r;
      const int gn = tile_n + c;
      if (gm < a.M && gn < a.N) {
        const float b = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        a.Y[ulong(gm) * ulong(a.N) + ulong(gn)] = sC[r][c] + b;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 2. Coalesced Wave32 Q8_0 Row Dot Helpers (Zero-Spill Compile-Time kM=1..4)
// ---------------------------------------------------------------------------

template <int kM>
inline void metal_q8_0_accum_pair_km(
    uint u,
    uint u_last,
    ulong col,
    bool active,
    uint g,
    ushort base_pair_lane,
    ushort next_lane,
    thread device const float* const x_ptr[kM],
    thread float acc[kM]) {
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
    if (kM == 1) {
      const float4 xv = *((device const float4*)(x_ptr[0] + col));
      acc[0] = fma(d, dot(qv, xv), acc[0]);
    } else {
      const float4 wv = d * qv;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const float4 xv = *((device const float4*)(x_ptr[m] + col));
        acc[m] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[m]))));
      }
    }
  }
}

// Compile-time kM (1..4) coalesced 32-lane Q8_0 dot product (requires (K & 63) == 0).
// Every acc[m] lives strictly in hardware FP32 registers (0 thread-stack spills!).
template <int kM>
inline void metal_q8_0_row_dot_km(
    device const uchar* w_row,
    device const float* X,
    int m0,
    int K,
    int nblk,
    uint lane,
    thread float acc[kM]) {
  device const float* x_ptr[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
    x_ptr[m] = X + ulong(m0 + m) * ulong(K);
  }

  const uint p = lane >> 4u;             // 0 or 1 (2 block-pairs = 4 blocks = 128 elems)
  const uint g = lane & 15u;             // 0..15 within the 68-byte 2-block pair
  const uint in_pair_blk = g >> 3u;      // 0 or 1
  const uint q4 = (g & 7u) << 2u;        // 0, 4, ..., 28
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
    metal_q8_0_accum_pair_km<kM>(
        ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
        true, g, base_pair_lane, next_lane, x_ptr, acc);
    metal_q8_0_accum_pair_km<kM>(
        ub, ub_last, ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
        true, g, base_pair_lane, next_lane, x_ptr, acc);
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_km<kM>(
        ua, ua_last, ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4),
        true, g, base_pair_lane, next_lane, x_ptr, acc);
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ua_last = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    metal_q8_0_accum_pair_km<kM>(
        ua, ua_last, ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4),
        p == 0u, g, base_pair_lane, next_lane, x_ptr, acc);
  }
}

// Compile-time kM (1..4) coalesced 32-lane BF16 dot product (requires (K & 7) == 0).
template <int kM>
inline void metal_bf16_row_dot_km(
    device const uint4* w_v4,
    device const float* X,
    int m0,
    int K,
    int k8_total,
    uint lane,
    thread float acc[kM]) {
  device const float* x_ptr[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
    x_ptr[m] = X + ulong(m0 + m) * ulong(K);
  }

  if (kM == 1) {
    float a0 = 0.0f, a1 = 0.0f;
    device const float* x0_row = x_ptr[0];
    int k8 = int(lane);
    for (; k8 + 32 < k8_total; k8 += 64) {
      const uint4 wq0 = w_v4[k8];
      const uint4 wq1 = w_v4[k8 + 32];
      const int c0 = k8 << 3;
      const int c1 = (k8 + 32) << 3;
      const float4 x00 = *((device const float4*)(x0_row + c0));
      const float4 x01 = *((device const float4*)(x0_row + c0 + 4));
      const float4 x10 = *((device const float4*)(x0_row + c1));
      const float4 x11 = *((device const float4*)(x0_row + c1 + 4));
      a0 = fma(bf16_to_f32(ushort(wq0.x & 0xffffu)), x00.x, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.x >> 16u)),    x00.y, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.y & 0xffffu)), x00.z, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.y >> 16u)),    x00.w, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.z & 0xffffu)), x01.x, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.z >> 16u)),    x01.y, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.w & 0xffffu)), x01.z, a0);
      a0 = fma(bf16_to_f32(ushort(wq0.w >> 16u)),    x01.w, a0);
      a1 = fma(bf16_to_f32(ushort(wq1.x & 0xffffu)), x10.x, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.x >> 16u)),    x10.y, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.y & 0xffffu)), x10.z, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.y >> 16u)),    x10.w, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.z & 0xffffu)), x11.x, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.z >> 16u)),    x11.y, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.w & 0xffffu)), x11.z, a1);
      a1 = fma(bf16_to_f32(ushort(wq1.w >> 16u)),    x11.w, a1);
    }
    if (k8 < k8_total) {
      const uint4 wq = w_v4[k8];
      const int col = k8 << 3;
      const float4 x0 = *((device const float4*)(x0_row + col));
      const float4 x1 = *((device const float4*)(x0_row + col + 4));
      a0 = fma(bf16_to_f32(ushort(wq.x & 0xffffu)), x0.x, a0);
      a0 = fma(bf16_to_f32(ushort(wq.x >> 16u)),    x0.y, a0);
      a0 = fma(bf16_to_f32(ushort(wq.y & 0xffffu)), x0.z, a0);
      a0 = fma(bf16_to_f32(ushort(wq.y >> 16u)),    x0.w, a0);
      a0 = fma(bf16_to_f32(ushort(wq.z & 0xffffu)), x1.x, a0);
      a0 = fma(bf16_to_f32(ushort(wq.z >> 16u)),    x1.y, a0);
      a0 = fma(bf16_to_f32(ushort(wq.w & 0xffffu)), x1.z, a0);
      a0 = fma(bf16_to_f32(ushort(wq.w >> 16u)),    x1.w, a0);
    }
    acc[0] = a0 + a1;
    return;
  }

  for (int k8 = int(lane); k8 < k8_total; k8 += 32) {
    const uint4 wq = w_v4[k8];
    const float4 w0 = float4(
        bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
        bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
    const float4 w1 = float4(
        bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
        bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
    const int col = k8 << 3;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      device const float* xm = x_ptr[m] + ulong(col);
      const float4 x0 = *((device const float4*)xm);
      const float4 x1 = *((device const float4*)(xm + 4));
      acc[m] = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x0.z, fma(w0.w, x0.w, acc[m]))));
      acc[m] = fma(w1.x, x1.x, fma(w1.y, x1.y, fma(w1.z, x1.z, fma(w1.w, x1.w, acc[m]))));
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Fused6 GEMV (Zero-Spill M=1..16) & Hardware simdgroup_bfloat8x8 WMMA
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

template <int kM>
inline void metal_q8_0_gemv_store_km(
    device const uchar* w_row,
    device const float* X,
    device float* y_dst,
    float bias_v,
    int m0,
    int K,
    int nblk,
    int slab_n,
    int local_n,
    uint lane) {
  float acc[kM];
  metal_q8_0_row_dot_km<kM>(w_row, X, m0, K, nblk, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float v = simd_sum(acc[m]);
    if (lane == 0u) {
      y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
    }
  }
}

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
      metal_q8_0_gemv_store_km<1>(w_row, a.X, y_dst, bias_v, 0, a.K, nblk, slab_n, local_n, lane);
      return;
    }
    for (int m0 = 0; m0 < a.M; m0 += 4) {
      const int lim = min(4, a.M - m0);
      switch (lim) {
        case 1:
          metal_q8_0_gemv_store_km<1>(w_row, a.X, y_dst, bias_v, m0, a.K, nblk, slab_n, local_n, lane);
          break;
        case 2:
          metal_q8_0_gemv_store_km<2>(w_row, a.X, y_dst, bias_v, m0, a.K, nblk, slab_n, local_n, lane);
          break;
        case 3:
          metal_q8_0_gemv_store_km<3>(w_row, a.X, y_dst, bias_v, m0, a.K, nblk, slab_n, local_n, lane);
          break;
        default:
          metal_q8_0_gemv_store_km<4>(w_row, a.X, y_dst, bias_v, m0, a.K, nblk, slab_n, local_n, lane);
          break;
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

// Vectorized 16-byte Q8_0 -> bfloat4[4] unpack (half-block starting at blk + 2 + wc).
inline void metal_q8_0_dequant16_to_bf16(
    device const uchar* blk,
    int wc,
    threadgroup bfloat* dst16) {
  const float sc = f16_to_f32(*((device const ushort*)blk));
  device const packed_char4* q4p = (device const packed_char4*)(blk + 2 + wc);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const char4 q = char4(q4p[g]);
    const float4 fv = sc * float4(float(q.x), float(q.y), float(q.z), float(q.w));
    *((threadgroup bfloat4*)(dst16 + g * 4)) = bfloat4(fv);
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
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wm = int(sg >> 1u) * 16;  // 0 or 16
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  const int xr = int(tid >> 2u);        // 0..31
  const int xc = int((tid & 3u) << 3u); // 0, 8, 16, 24
  const int wr = int(tid >> 1u);        // 0..63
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
      *((threadgroup uint4*)(&sX[xr][xc])) = *((device const uint4*)(x_bf16_row + k0 + xc));
    } else if (x_f32_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
      *((threadgroup bfloat4*)(&sX[xr][xc + 0])) = bfloat4(v0);
      *((threadgroup bfloat4*)(&sX[xr][xc + 4])) = bfloat4(v1);
    } else {
      *((threadgroup uint4*)(&sX[xr][xc])) = uint4(0u);
    }

    // Vectorized dequantize sW[64][32] (16 elements per thread from Q8_0 block b).
    if (w_row_ptr != nullptr) {
      metal_q8_0_dequant16_to_bf16(w_row_ptr + ulong(b) * kMetalQ8_0BlockBytes, wc, &sW[wr][wc]);
    } else {
      *((threadgroup uint4*)(&sW[wr][wc + 0])) = uint4(0u);
      *((threadgroup uint4*)(&sW[wr][wc + 8])) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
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
// 4. Fused Q8_0 W_o + ShortConv4 + Residual Decode (0-spill kM=1..4!)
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

template <int kM>
inline void metal_wo_q8_accum_km(
    device const uchar* w_row,
    device const float* X,
    threadgroup float sAcc[4][16],
    int m0,
    int q_dim,
    int nblk,
    uint lane,
    uint sg) {
  float acc[kM];
  metal_q8_0_row_dot_km<kM>(w_row, X, m0, q_dim, nblk, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float v = simd_sum(acc[m]);
    if (lane == 0u) sAcc[sg][m0 + m] = v;
  }
}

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
    metal_wo_q8_accum_km<1>(w_row, a.X, sAcc, 0, a.q_dim, nblk, lane, sg);
  } else if ((a.q_dim & 63) == 0 && a.M <= 16) {
    for (int m0 = 0; m0 < a.M; m0 += 4) {
      const int lim = min(4, a.M - m0);
      switch (lim) {
        case 1:
          metal_wo_q8_accum_km<1>(w_row, a.X, sAcc, m0, a.q_dim, nblk, lane, sg);
          break;
        case 2:
          metal_wo_q8_accum_km<2>(w_row, a.X, sAcc, m0, a.q_dim, nblk, lane, sg);
          break;
        case 3:
          metal_wo_q8_accum_km<3>(w_row, a.X, sAcc, m0, a.q_dim, nblk, lane, sg);
          break;
        default:
          metal_wo_q8_accum_km<4>(w_row, a.X, sAcc, m0, a.q_dim, nblk, lane, sg);
          break;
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
// 5. BF16 Fused6 GEMV (0-spill kM=1..4), WMMA, & Fused BF16 W_o + ShortConv4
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

template <int kM>
inline void metal_bf16_gemv_store_km(
    device const uint4* w_v4,
    device const float* X,
    device float* y_dst,
    float bias_v,
    int m0,
    int K,
    int k8_total,
    int slab_n,
    int local_n,
    uint lane) {
  float acc[kM];
  metal_bf16_row_dot_km<kM>(w_v4, X, m0, K, k8_total, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float v = simd_sum(acc[m]);
    if (lane == 0u) {
      y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
    }
  }
}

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

  if ((a.K & 7) == 0) {
    if (a.M == 1) {
      metal_bf16_gemv_store_km<1>(w_v4, a.X, y_dst, bias_v, 0, a.K, k8_total, slab_n, local_n, lane);
      return;
    }
    for (int m0 = 0; m0 < a.M; m0 += 4) {
      const int lim = min(4, a.M - m0);
      switch (lim) {
        case 1:
          metal_bf16_gemv_store_km<1>(w_v4, a.X, y_dst, bias_v, m0, a.K, k8_total, slab_n, local_n, lane);
          break;
        case 2:
          metal_bf16_gemv_store_km<2>(w_v4, a.X, y_dst, bias_v, m0, a.K, k8_total, slab_n, local_n, lane);
          break;
        case 3:
          metal_bf16_gemv_store_km<3>(w_v4, a.X, y_dst, bias_v, m0, a.K, k8_total, slab_n, local_n, lane);
          break;
        default:
          metal_bf16_gemv_store_km<4>(w_v4, a.X, y_dst, bias_v, m0, a.K, k8_total, slab_n, local_n, lane);
          break;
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
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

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
      *((threadgroup bfloat4*)(&sX[xr][xc + 0])) = bfloat4(v0);
      *((threadgroup bfloat4*)(&sX[xr][xc + 4])) = bfloat4(v1);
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

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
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

// Fused BF16 W_o + ShortConv4 + Residual Decode (0-spill kM=1..4!).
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

template <int kM>
inline void metal_wo_bf16_accum_km(
    device const uint4* w_v4,
    device const float* X,
    threadgroup float sAcc[4][16],
    int m0,
    int q_dim,
    int k8_total,
    uint lane,
    uint sg) {
  float acc[kM];
  metal_bf16_row_dot_km<kM>(w_v4, X, m0, q_dim, k8_total, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float v = simd_sum(acc[m]);
    if (lane == 0u) sAcc[sg][m0 + m] = v;
  }
}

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

  const int m_lim = min(a.M, 16);
  if (m_lim == 1) {
    metal_wo_bf16_accum_km<1>(w_v4, a.X, sAcc, 0, a.q_dim, k8_total, lane, sg);
  } else {
    for (int m0 = 0; m0 < m_lim; m0 += 4) {
      const int lim = min(4, m_lim - m0);
      switch (lim) {
        case 1:
          metal_wo_bf16_accum_km<1>(w_v4, a.X, sAcc, m0, a.q_dim, k8_total, lane, sg);
          break;
        case 2:
          metal_wo_bf16_accum_km<2>(w_v4, a.X, sAcc, m0, a.q_dim, k8_total, lane, sg);
          break;
        case 3:
          metal_wo_bf16_accum_km<3>(w_v4, a.X, sAcc, m0, a.q_dim, k8_total, lane, sg);
          break;
        default:
          metal_wo_bf16_accum_km<4>(w_v4, a.X, sAcc, m0, a.q_dim, k8_total, lane, sg);
          break;
      }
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
// 6. Softcap Unembed (Q8_0 0-spill kM=1..4 + WMMA + BF16 0-spill kM=1..4)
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

template <int kM>
inline void metal_unembed_q8_store_km(
    device const uchar* w_row,
    device const float* h_norm,
    device float* logits_out,
    int m0,
    int hidden,
    int nblk,
    int vocab_unpadded,
    int v,
    float softcap,
    float inv_cap,
    uint lane) {
  float acc[kM];
  metal_q8_0_row_dot_km<kM>(w_row, h_norm, m0, hidden, nblk, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float dot_v = simd_sum(acc[m]);
    if (lane == 0u) {
      logits_out[ulong(m0 + m) * ulong(vocab_unpadded) + ulong(v)] =
          (softcap > 0.0f) ? (softcap * tanh(dot_v * inv_cap)) : dot_v;
    }
  }
}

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
      metal_unembed_q8_store_km<1>(
          w_row, a.h_norm, a.logits_out, 0, a.hidden, nblk, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
      return;
    }
    for (int m0 = 0; m0 < a.n_logit_rows; m0 += 4) {
      const int lim = min(4, a.n_logit_rows - m0);
      switch (lim) {
        case 1:
          metal_unembed_q8_store_km<1>(
              w_row, a.h_norm, a.logits_out, m0, a.hidden, nblk, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        case 2:
          metal_unembed_q8_store_km<2>(
              w_row, a.h_norm, a.logits_out, m0, a.hidden, nblk, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        case 3:
          metal_unembed_q8_store_km<3>(
              w_row, a.h_norm, a.logits_out, m0, a.hidden, nblk, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        default:
          metal_unembed_q8_store_km<4>(
              w_row, a.h_norm, a.logits_out, m0, a.hidden, nblk, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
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

// Hardware simdgroup_bfloat8x8 Q8_0 Unembed + Softcap for large n_logit_rows (>= 5).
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
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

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
      *((threadgroup bfloat4*)(&sH[hr][hc + 0])) = bfloat4(v0);
      *((threadgroup bfloat4*)(&sH[hr][hc + 4])) = bfloat4(v1);
    } else {
      *((threadgroup uint4*)(&sH[hr][hc])) = uint4(0u);
    }
    if (w_row != nullptr) {
      metal_q8_0_dequant16_to_bf16(w_row + ulong(b) * kMetalQ8_0BlockBytes, wc, &sW[wr][wc]);
    } else {
      *((threadgroup uint4*)(&sW[wr][wc + 0])) = uint4(0u);
      *((threadgroup uint4*)(&sW[wr][wc + 8])) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, &sH[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sH[wm + 8][ks], 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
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

// BF16 Unembed + Softcap (0-spill kM=1..4 + uint4 coalesced BF16 loads!).
// Grid: (ceil(vocab_unpadded / 4), 1, 1), Block: (128, 1, 1).
struct MetalUnembedSoftcapBf16Args {
  device const float*  h_norm;
  device const ushort* w_out_bf16;
  device float*        logits_out;
  int                  n_logit_rows;
  int                  hidden;
  int                  vocab_unpadded;
  float                softcap;
};

template <int kM>
inline void metal_unembed_bf16_store_km(
    device const uint4* w_v4,
    device const float* h_norm,
    device float* logits_out,
    int m0,
    int hidden,
    int k8_total,
    int vocab_unpadded,
    int v,
    float softcap,
    float inv_cap,
    uint lane) {
  float acc[kM];
  metal_bf16_row_dot_km<kM>(w_v4, h_norm, m0, hidden, k8_total, lane, acc);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float dot_v = simd_sum(acc[m]);
    if (lane == 0u) {
      logits_out[ulong(m0 + m) * ulong(vocab_unpadded) + ulong(v)] =
          (softcap > 0.0f) ? (softcap * tanh(dot_v * inv_cap)) : dot_v;
    }
  }
}

kernel void k_metal_unembed_softcap_bf16(
    constant MetalUnembedSoftcapBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int v = int(tgid.x) * 4 + int(sg);
  if (v >= a.vocab_unpadded) return;
  device const ushort* w_row = a.w_out_bf16 + ulong(v) * ulong(a.hidden);
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

  if ((a.hidden & 7) == 0) {
    device const uint4* w_v4 = (device const uint4*)w_row;
    const int k8_total = a.hidden >> 3;
    if (a.n_logit_rows == 1) {
      metal_unembed_bf16_store_km<1>(
          w_v4, a.h_norm, a.logits_out, 0, a.hidden, k8_total, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
      return;
    }
    for (int m0 = 0; m0 < a.n_logit_rows; m0 += 4) {
      const int lim = min(4, a.n_logit_rows - m0);
      switch (lim) {
        case 1:
          metal_unembed_bf16_store_km<1>(
              w_v4, a.h_norm, a.logits_out, m0, a.hidden, k8_total, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        case 2:
          metal_unembed_bf16_store_km<2>(
              w_v4, a.h_norm, a.logits_out, m0, a.hidden, k8_total, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        case 3:
          metal_unembed_bf16_store_km<3>(
              w_v4, a.h_norm, a.logits_out, m0, a.hidden, k8_total, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
        default:
          metal_unembed_bf16_store_km<4>(
              w_v4, a.h_norm, a.logits_out, m0, a.hidden, k8_total, a.vocab_unpadded, v, a.softcap, inv_cap, lane);
          break;
      }
    }
    return;
  }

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
