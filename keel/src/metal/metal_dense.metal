// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Dense Linear, Router,
// Fused W_o + ShortConv4, and Softcap Unembed Kernels (F32, Q8_0, BF16).
//
// Tuned for Apple M3 Ultra (60 GPU cores, 800 GB/s UMA, 32-lane simdgroup,
// 32 KiB threadgroup memory, hardware simdgroup_half8x8 & simdgroup_float8x8 MMA,
// zero-spill high-occupancy kM=1,2 scalar register accumulators).
// Note: metal_common.metal is automatically prepended by MetalModule.

// ---------------------------------------------------------------------------
// 1. Exact F32 Router GEMV (1 WG/row, 0-spill kM=1,2) & Hardware FP32 GEMM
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
  threadgroup float s_red[4][2];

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

  for (int m0 = 0; m0 < a.M; m0 += 2) {
    const bool has1 = (m0 + 1 < a.M);
    device const float4* x0_4 = (device const float4*)(a.X + ulong(m0) * ulong(a.K));
    device const float4* x1_4 = has1 ? (device const float4*)(a.X + ulong(m0 + 1) * ulong(a.K)) : x0_4;
    float a0 = 0.0f, a1 = 0.0f;
    int j = int(tid);
    for (; j + 128 < k4; j += 256) {
      const float4 wa = w4[j];
      const float4 wb = w4[j + 128];
      const float4 x0a = x0_4[j], x0b = x0_4[j + 128];
      a0 = fma(wa.x, x0a.x, fma(wa.y, x0a.y, fma(wa.z, x0a.z, fma(wa.w, x0a.w, a0))));
      a0 = fma(wb.x, x0b.x, fma(wb.y, x0b.y, fma(wb.z, x0b.z, fma(wb.w, x0b.w, a0))));
      if (has1) {
        const float4 x1a = x1_4[j], x1b = x1_4[j + 128];
        a1 = fma(wa.x, x1a.x, fma(wa.y, x1a.y, fma(wa.z, x1a.z, fma(wa.w, x1a.w, a1))));
        a1 = fma(wb.x, x1b.x, fma(wb.y, x1b.y, fma(wb.z, x1b.z, fma(wb.w, x1b.w, a1))));
      }
    }
    if (j < k4) {
      const float4 wa = w4[j];
      const float4 x0a = x0_4[j];
      a0 = fma(wa.x, x0a.x, fma(wa.y, x0a.y, fma(wa.z, x0a.z, fma(wa.w, x0a.w, a0))));
      if (has1) {
        const float4 x1a = x1_4[j];
        a1 = fma(wa.x, x1a.x, fma(wa.y, x1a.y, fma(wa.z, x1a.z, fma(wa.w, x1a.w, a1))));
      }
    }
    const float v0 = simd_sum(a0);
    if (lane == 0u) s_red[sg][0] = v0;
    if (has1) {
      const float v1 = simd_sum(a1);
      if (lane == 0u) s_red[sg][1] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      a.Y[ulong(m0) * ulong(a.N) + ulong(n)] =
          s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0] + b_val;
    }
    if (has1 && tid == 1u) {
      a.Y[ulong(m0 + 1) * ulong(a.N) + ulong(n)] =
          s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1] + b_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int lr = int(tid >> 2u);
  const int lc = int((tid & 3u) << 2u);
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

  const int my_half = int(sg >> 2u);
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
// 2. Coalesced Wave32 Q8_0 & BF16 Row Dot Helpers (Pure-Scalar kM=1,2!)
//    Avoids Apple9 AGX register cliff at kM>=3 -> stays at 550-740 GB/s!
// ---------------------------------------------------------------------------

inline float metal_q8_0_row_dot_m1(
    device const uchar* w_row,
    device const float* x0,
    int nblk,
    uint lane) {
  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));
  float a0 = 0.0f;

  int b0 = 0;
  for (; b0 + 7 < nblk; b0 += 8) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_b = (device const uint*)(w_row + ulong(b0 + 4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint ub = w32_b[g];
    const uint ub_last = (g == 15u) ? w32_b[16] : 0u;
    {
      const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
      const float4 qv = float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                               float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 = fma(f16_to_f32(db), dot(qv, *((device const float4*)(x0 + col))), a0);
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(ub, next_lane) : ub_last;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ub, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ub, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ub >> 16u) | (un << 16u)) : un;
      const float4 qv = float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                               float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 = fma(f16_to_f32(db), dot(qv, *((device const float4*)(x0 + col))), a0);
    }
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    const float4 qv = float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                             float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
    const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
    a0 = fma(f16_to_f32(db), dot(qv, *((device const float4*)(x0 + col))), a0);
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ua_last = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    if (p == 0u) {
      const float4 qv = float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                               float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 = fma(f16_to_f32(db), dot(qv, *((device const float4*)(x0 + col))), a0);
    }
  }
  return a0;
}

inline void metal_q8_0_row_dot_m2(
    device const uchar* w_row,
    device const float* x0,
    device const float* x1,
    int nblk,
    uint lane,
    thread float& a0,
    thread float& a1) {
  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));
  a0 = 0.0f;
  a1 = 0.0f;

  int b0 = 0;
  for (; b0 + 7 < nblk; b0 += 8) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_b = (device const uint*)(w_row + ulong(b0 + 4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint ub = w32_b[g];
    const uint ub_last = (g == 15u) ? w32_b[16] : 0u;
    {
      const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
      const float4 wv = f16_to_f32(db) * float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                                                float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      const float4 v0 = *((device const float4*)(x0 + col));
      const float4 v1 = *((device const float4*)(x1 + col));
      a0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, a0))));
      a1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, a1))));
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(ub, next_lane) : ub_last;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ub, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ub, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ub >> 16u) | (un << 16u)) : un;
      const float4 wv = f16_to_f32(db) * float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                                                float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      const float4 v0 = *((device const float4*)(x0 + col));
      const float4 v1 = *((device const float4*)(x1 + col));
      a0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, a0))));
      a1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, a1))));
    }
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g];
    const uint ua_last = (g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    const float4 wv = f16_to_f32(db) * float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                                              float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
    const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
    const float4 v0 = *((device const float4*)(x0 + col));
    const float4 v1 = *((device const float4*)(x1 + col));
    a0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, a0))));
    a1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, a1))));
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ua_last = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ua_last;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    if (p == 0u) {
      const float4 wv = f16_to_f32(db) * float4(float(char(q4p & 0xffu)), float(char((q4p >> 8u) & 0xffu)),
                                                float(char((q4p >> 16u) & 0xffu)), float(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4);
      const float4 v0 = *((device const float4*)(x0 + col));
      const float4 v1 = *((device const float4*)(x1 + col));
      a0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, a0))));
      a1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, a1))));
    }
  }
}

inline float metal_bf16_row_dot_m1(
    device const uint4* w_v4,
    device const float* x0,
    int k8_total,
    uint lane) {
  float a0 = 0.0f, a1 = 0.0f;
  int k8 = int(lane);
  for (; k8 + 32 < k8_total; k8 += 64) {
    const uint4 wq0 = w_v4[k8];
    const uint4 wq1 = w_v4[k8 + 32];
    const int c0 = k8 << 3;
    const int c1 = (k8 + 32) << 3;
    const float4 x00 = *((device const float4*)(x0 + c0));
    const float4 x01 = *((device const float4*)(x0 + c0 + 4));
    const float4 x10 = *((device const float4*)(x0 + c1));
    const float4 x11 = *((device const float4*)(x0 + c1 + 4));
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
    const float4 v0 = *((device const float4*)(x0 + col));
    const float4 v1 = *((device const float4*)(x0 + col + 4));
    a0 = fma(bf16_to_f32(ushort(wq.x & 0xffffu)), v0.x, a0);
    a0 = fma(bf16_to_f32(ushort(wq.x >> 16u)),    v0.y, a0);
    a0 = fma(bf16_to_f32(ushort(wq.y & 0xffffu)), v0.z, a0);
    a0 = fma(bf16_to_f32(ushort(wq.y >> 16u)),    v0.w, a0);
    a0 = fma(bf16_to_f32(ushort(wq.z & 0xffffu)), v1.x, a0);
    a0 = fma(bf16_to_f32(ushort(wq.z >> 16u)),    v1.y, a0);
    a0 = fma(bf16_to_f32(ushort(wq.w & 0xffffu)), v1.z, a0);
    a0 = fma(bf16_to_f32(ushort(wq.w >> 16u)),    v1.w, a0);
  }
  return a0 + a1;
}

inline void metal_bf16_row_dot_m2(
    device const uint4* w_v4,
    device const float* x0,
    device const float* x1,
    int k8_total,
    uint lane,
    thread float& a0,
    thread float& a1) {
  a0 = 0.0f;
  a1 = 0.0f;
  for (int k8 = int(lane); k8 < k8_total; k8 += 32) {
    const uint4 wq = w_v4[k8];
    const float4 w0 = float4(
        bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
        bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
    const float4 w1 = float4(
        bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
        bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
    const int col = k8 << 3;
    const float4 v00 = *((device const float4*)(x0 + col));
    const float4 v01 = *((device const float4*)(x0 + col + 4));
    const float4 v10 = *((device const float4*)(x1 + col));
    const float4 v11 = *((device const float4*)(x1 + col + 4));
    a0 = fma(w0.x, v00.x, fma(w0.y, v00.y, fma(w0.z, v00.z, fma(w0.w, v00.w, a0))));
    a0 = fma(w1.x, v01.x, fma(w1.y, v01.y, fma(w1.z, v01.z, fma(w1.w, v01.w, a0))));
    a1 = fma(w0.x, v10.x, fma(w0.y, v10.y, fma(w0.z, v10.z, fma(w0.w, v10.w, a1))));
    a1 = fma(w1.x, v11.x, fma(w1.y, v11.y, fma(w1.z, v11.z, fma(w1.w, v11.w, a1))));
  }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Fused6 GEMV (Pure-Scalar kM=1,2) & Hardware simdgroup_half8x8 WMMA
// ---------------------------------------------------------------------------

// Grid: (ceil(slabs.off[n_slabs] / 4), 1, 1), Block: (128, 1, 1)
struct MetalQ8GemvFused6Args {
  MetalFusedQ8Slabs6  slabs;
  device const float* X;
  device const float* single_bias;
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
    for (int m0 = 0; m0 < a.M; m0 += 2) {
      device const float* x0 = a.X + ulong(m0) * ulong(a.K);
      if (m0 + 1 < a.M) {
        float a0, a1;
        metal_q8_0_row_dot_m2(w_row, x0, x0 + ulong(a.K), nblk, lane, a0, a1);
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
          y_dst[ulong(m0 + 0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
          y_dst[ulong(m0 + 1) * ulong(slab_n) + ulong(local_n)] = v1 + bias_v;
        }
      } else {
        const float v0 = simd_sum(metal_q8_0_row_dot_m1(w_row, x0, nblk, lane));
        if (lane == 0u) {
          y_dst[ulong(m0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
        }
      }
    }
    return;
  }

  for (int m = 0; m < a.M; ++m) {
    device const float* xm = a.X + ulong(m) * ulong(a.K);
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
      device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
      const float d = f16_to_f32(*((device const ushort*)blk));
      acc = fma(d * float(char(blk[2u + lane])), xm[ulong(b) * 32ul + ulong(lane)], acc);
    }
    const float v = simd_sum(acc);
    if (lane == 0u) y_dst[ulong(m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
  }
}

// Vectorized 16-byte Q8_0 -> half4[4] unpack using 2x 64-bit packed_ushort4 loads
// (2-byte aligned, +13% faster than 4x 32-bit loads; 10-bit FP16 mantissa -> lossless for int8!).
inline void metal_q8_0_dequant16_to_f16(
    device const uchar* blk,
    int wc,
    threadgroup half* dst16) {
  const half sc = as_type<half>(*((device const ushort*)blk));
  device const packed_ushort4* p = (device const packed_ushort4*)(blk + 2 + wc);
  const ushort4 u0 = ushort4(p[0]);
  const ushort4 u1 = ushort4(p[1]);
  *((threadgroup half4*)(dst16 +  0)) = sc * half4(
      half(char(u0.x & 0xffu)), half(char(u0.x >> 8u)),
      half(char(u0.y & 0xffu)), half(char(u0.y >> 8u)));
  *((threadgroup half4*)(dst16 +  4)) = sc * half4(
      half(char(u0.z & 0xffu)), half(char(u0.z >> 8u)),
      half(char(u0.w & 0xffu)), half(char(u0.w >> 8u)));
  *((threadgroup half4*)(dst16 +  8)) = sc * half4(
      half(char(u1.x & 0xffu)), half(char(u1.x >> 8u)),
      half(char(u1.y & 0xffu)), half(char(u1.y >> 8u)));
  *((threadgroup half4*)(dst16 + 12)) = sc * half4(
      half(char(u1.z & 0xffu)), half(char(u1.z >> 8u)),
      half(char(u1.w & 0xffu)), half(char(u1.w >> 8u)));
}

// Convert 8 packed BF16 values (uint4) to 2 x half4.
inline void metal_bf16x8_to_f16(uint4 u, threadgroup half* dst8) {
  *((threadgroup half4*)(dst8 + 0)) = half4(
      half(bf16_to_f32(ushort(u.x & 0xffffu))), half(bf16_to_f32(ushort(u.x >> 16u))),
      half(bf16_to_f32(ushort(u.y & 0xffffu))), half(bf16_to_f32(ushort(u.y >> 16u))));
  *((threadgroup half4*)(dst8 + 4)) = half4(
      half(bf16_to_f32(ushort(u.z & 0xffffu))), half(bf16_to_f32(ushort(u.z >> 16u))),
      half(bf16_to_f32(ushort(u.w & 0xffffu))), half(bf16_to_f32(ushort(u.w >> 16u))));
}

// Coalesced 17-uint Q8_0 half-warp unpack -> lossless half4 (10-bit FP16 mantissa covers int8).
inline half4 metal_q8_0_unpack_h4_coal(
    uint ua,
    uint ual,
    uint g,
    ushort base_pair_lane,
    ushort next_lane) {
  const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ual;
  const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                             : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
  const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
  return as_type<half>(db) * half4(
      half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
      half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
}

// 4-row-per-simdgroup 100%-coalesced Q8_0 decode GEMM for M=4..8 ((K & 127) == 0):
// Zero TG usage, zero barriers, 4x X L1 reuse across rows, native half4(bfloat4/float4) dot -> FP32.
template <int kM, bool kIsBf16>
inline void metal_q8_0_4row_km(
    device const uchar* W_q8,
    device float* Y_dst,
    device const uchar* X_ptr,
    device const float* single_bias,
    bool has_bias,
    int local_n0,
    int slab_n,
    int nblk,
    ulong row_bytes,
    ulong K,
    uint lane) {
  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));

  device const uchar* wr0 = W_q8 + ulong(local_n0) * row_bytes;
  device const uchar* wr1 = W_q8 + ulong(min(local_n0 + 1, slab_n - 1)) * row_bytes;
  device const uchar* wr2 = W_q8 + ulong(min(local_n0 + 2, slab_n - 1)) * row_bytes;
  device const uchar* wr3 = W_q8 + ulong(min(local_n0 + 3, slab_n - 1)) * row_bytes;

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    a0[m] = 0.0f;
    a1[m] = 0.0f;
    a2[m] = 0.0f;
    a3[m] = 0.0f;
  }

  for (int b0 = 0; b0 < nblk; b0 += 4) {
    const ulong boff = ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes;
    device const uint* p0 = (device const uint*)(wr0 + boff);
    device const uint* p1 = (device const uint*)(wr1 + boff);
    device const uint* p2 = (device const uint*)(wr2 + boff);
    device const uint* p3 = (device const uint*)(wr3 + boff);
    const uint u0 = p0[g], u0l = (g == 15u) ? p0[16] : 0u;
    const uint u1 = p1[g], u1l = (g == 15u) ? p1[16] : 0u;
    const uint u2 = p2[g], u2l = (g == 15u) ? p2[16] : 0u;
    const uint u3 = p3[g], u3l = (g == 15u) ? p3[16] : 0u;
    const half4 wv0 = metal_q8_0_unpack_h4_coal(u0, u0l, g, base_pair_lane, next_lane);
    const half4 wv1 = metal_q8_0_unpack_h4_coal(u1, u1l, g, base_pair_lane, next_lane);
    const half4 wv2 = metal_q8_0_unpack_h4_coal(u2, u2l, g, base_pair_lane, next_lane);
    const half4 wv3 = metal_q8_0_unpack_h4_coal(u3, u3l, g, base_pair_lane, next_lane);
    const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      half4 xm;
      if (kIsBf16) {
        xm = half4(*((device const bfloat4*)(((device const bfloat*)X_ptr) + ulong(m) * K + col)));
      } else {
        xm = half4(*((device const float4*)(((device const float*)X_ptr) + ulong(m) * K + col)));
      }
      a0[m] += float(dot(wv0, xm));
      a1[m] += float(dot(wv1, xm));
      a2[m] += float(dot(wv2, xm));
      a3[m] += float(dot(wv3, xm));
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float r0 = simd_sum(a0[m]);
    const float r1 = simd_sum(a1[m]);
    const float r2 = simd_sum(a2[m]);
    const float r3 = simd_sum(a3[m]);
    if (lane == 0u) {
      const ulong base = ulong(m) * ulong(slab_n) + ulong(local_n0);
      Y_dst[base + 0] = r0 + (has_bias ? single_bias[local_n0 + 0] : 0.0f);
      if (local_n0 + 1 < slab_n) Y_dst[base + 1] = r1 + (has_bias ? single_bias[local_n0 + 1] : 0.0f);
      if (local_n0 + 2 < slab_n) Y_dst[base + 2] = r2 + (has_bias ? single_bias[local_n0 + 2] : 0.0f);
      if (local_n0 + 3 < slab_n) Y_dst[base + 3] = r3 + (has_bias ? single_bias[local_n0 + 3] : 0.0f);
    }
  }
}

// Hardware simdgroup_half8x8 Q8_0 Fused6 GEMM (exact 14 KiB TG -> 2 WGs/core!).
//   - M in 4..8 & (K&127)==0: 100%-coalesced 17-uint 4-row/SG half4 path (0 barriers, -13%..-29%!)
//   - M <= 16 & (K&63)==0   : compact M16 BK=64 4-thread-coalesced WMMA path (all 4 simdgroups active!)
//   - M >  16               : tile 32x64 BK=32 prefill path
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: (128, 1, 1)
struct MetalQ8WmmaFused6Args {
  MetalFusedQ8Slabs6  slabs;
  device const uchar* X_ptr;
  device const float* single_bias;
  int                 M;
  int                 K;
  int                 n_slabs;
  int                 x_is_bf16;
};

kernel void k_metal_q8_0_wmma_fused6(
    constant MetalQ8WmmaFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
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
  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);

  if (a.M >= 4 && a.M <= 8 && (a.K & 127) == 0) {
    for (int ch = 0; ch < 4; ++ch) {
      const int local_n0 = tile_n + int(sg) * 16 + ch * 4;
      if (local_n0 >= slab_n) break;
      if (a.x_is_bf16 != 0) {
        if      (a.M == 8) metal_q8_0_4row_km<8, true>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 7) metal_q8_0_4row_km<7, true>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 6) metal_q8_0_4row_km<6, true>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 5) metal_q8_0_4row_km<5, true>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else               metal_q8_0_4row_km<4, true>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
      } else {
        if      (a.M == 8) metal_q8_0_4row_km<8, false>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 7) metal_q8_0_4row_km<7, false>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 6) metal_q8_0_4row_km<6, false>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else if (a.M == 5) metal_q8_0_4row_km<5, false>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
        else               metal_q8_0_4row_km<4, false>(W_q8, Y_dst, a.X_ptr, a.single_bias, has_bias, local_n0, slab_n, nblk, row_bytes, ulong(a.K), lane);
      }
    }
    return;
  }

  // Shared 14,336 B (14 KiB) TG pool across M<=16 and M>16 paths -> 2 WGs/core!
  threadgroup uint s_tg[3584];

  if (a.M <= 16 && (a.K & 63) == 0) {
    threadgroup half*  sX = (threadgroup half*)(s_tg + 0);     // 16 x 64 half  (2 KiB)
    threadgroup half*  sW = (threadgroup half*)(s_tg + 512);   // 64 x 64 half  (8 KiB)
    threadgroup float* sC = (threadgroup float*)(s_tg + 2560); // 16 x 64 float (4 KiB)

    simdgroup_float8x8 acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int wn = int(sg) * 16;  // All 4 simdgroups active across N!
    const bool has_m1 = (a.M > 8);
    const int xr = int(tid >> 3u);        // 0..15
    const int xc = int((tid & 7u) << 3u); // 0,8,...,56
    const int wr_base = int(tid >> 2u);   // 0..31
    const int w_sub = int(tid & 3u);      // 0..3 (4 consecutive threads read 68B/row!)
    const int w_bo = w_sub >> 1;
    const int w_c  = (w_sub & 1) << 4;
    const int w_col = w_sub << 4;

    device const float* x_f32_row =
        (a.x_is_bf16 == 0 && xr < a.M) ? (((device const float*)a.X_ptr) + ulong(xr) * ulong(a.K)) : nullptr;
    device const ushort* x_bf16_row =
        (a.x_is_bf16 != 0 && xr < a.M) ? (((device const ushort*)a.X_ptr) + ulong(xr) * ulong(a.K)) : nullptr;
    device const uchar* w_row0 =
        (tile_n + wr_base < slab_n) ? (W_q8 + ulong(tile_n + wr_base) * row_bytes) : nullptr;
    device const uchar* w_row1 =
        (tile_n + wr_base + 32 < slab_n) ? (W_q8 + ulong(tile_n + wr_base + 32) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; b += 2) {
      const int k0 = b << 5;
      if (x_bf16_row != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(x_bf16_row + k0 + xc)), sX + xr * 64 + xc);
      } else if (x_f32_row != nullptr) {
        const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
        const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
        *((threadgroup half4*)(sX + xr * 64 + xc + 0)) = half4(v0);
        *((threadgroup half4*)(sX + xr * 64 + xc + 4)) = half4(v1);
      } else {
        *((threadgroup uint4*)(sX + xr * 64 + xc)) = uint4(0u);
      }

      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 64 + w_col);
      } else {
        *((threadgroup uint4*)(sW + wr_base * 64 + w_col + 0)) = uint4(0u);
        *((threadgroup uint4*)(sW + wr_base * 64 + w_col + 8)) = uint4(0u);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 64 + w_col);
      } else {
        *((threadgroup uint4*)(sW + (wr_base + 32) * 64 + w_col + 0)) = uint4(0u);
        *((threadgroup uint4*)(sW + (wr_base + 32) * 64 + w_col + 8)) = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sX + 0 * 64 + ks, 64, ulong2(0, 0), false);
        if (has_m1) simdgroup_load(fa1, sX + 8 * 64 + ks, 64, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
        if (has_m1) {
          simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], sC + 0 * 64 + wn + 0, 64, ulong2(0, 0), false);
    simdgroup_store(acc[0][1], sC + 0 * 64 + wn + 8, 64, ulong2(0, 0), false);
    if (has_m1) {
      simdgroup_store(acc[1][0], sC + 8 * 64 + wn + 0, 64, ulong2(0, 0), false);
      simdgroup_store(acc[1][1], sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
      const int lr = idx >> 6;
      const int lc = idx & 63;
      const int gn = tile_n + lc;
      if (lr < a.M && gn < slab_n) {
        const float bv = has_bias ? a.single_bias[gn] : 0.0f;
        Y_dst[ulong(lr) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
      }
    }
    return;
  }

  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);     // 32 x 32 half  (2 KiB)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 512);   // 64 x 32 half  (4 KiB)
  threadgroup float* sC = (threadgroup float*)(s_tg + 1536); // 32 x 64 float (8 KiB)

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
  const int xr = int(tid >> 2u);
  const int xc = int((tid & 3u) << 3u);
  const int wr = int(tid >> 1u);
  const int wc = int((tid & 1u) << 4u);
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
    if (x_bf16_row != nullptr) {
      metal_bf16x8_to_f16(*((device const uint4*)(x_bf16_row + k0 + xc)), sX + xr * 32 + xc);
    } else if (x_f32_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
      *((threadgroup half4*)(sX + xr * 32 + xc + 0)) = half4(v0);
      *((threadgroup half4*)(sX + xr * 32 + xc + 4)) = half4(v1);
    } else {
      *((threadgroup uint4*)(sX + xr * 32 + xc)) = uint4(0u);
    }

    if (w_row_ptr != nullptr) {
      metal_q8_0_dequant16_to_f16(w_row_ptr + ulong(b) * kMetalQ8_0BlockBytes, wc, sW + wr * 32 + wc);
    } else {
      *((threadgroup uint4*)(sW + wr * 32 + wc + 0)) = uint4(0u);
      *((threadgroup uint4*)(sW + wr * 32 + wc + 8)) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 32 + ks, 32, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 32 + ks, 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 32 + ks, 32, ulong2(0, 0), true);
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
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gn = tile_n + lc;
    if (gm < a.M && gn < slab_n) {
      const float bv = has_bias ? a.single_bias[gn] : 0.0f;
      Y_dst[ulong(gm) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Q8_0 W_o + ShortConv4 + Residual Decode (Pure-Scalar kM=1,2!)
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
    for (int m0 = 0; m0 < a.M; m0 += 2) {
      device const float* x0 = a.X + ulong(m0) * ulong(a.q_dim);
      if (m0 + 1 < a.M) {
        float a0, a1;
        metal_q8_0_row_dot_m2(w_row, x0, x0 + ulong(a.q_dim), nblk, lane, a0, a1);
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
          sAcc[sg][m0 + 0] = v0;
          sAcc[sg][m0 + 1] = v1;
        }
      } else {
        const float v0 = simd_sum(metal_q8_0_row_dot_m1(w_row, x0, nblk, lane));
        if (lane == 0u) sAcc[sg][m0] = v0;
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
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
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
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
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

// 4-row-per-simdgroup 100%-coalesced Q8_0 W_o + ShortConv4 decode helper for M=4..8 ((q_dim & 127) == 0).
template <int kM>
inline void metal_wo_q8_4row_sconv_km(
    constant MetalWoQ8SconvDecodeArgs& a,
    int c0,
    int nblk,
    ulong row_bytes,
    uint lane) {
  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));
  const ulong K = ulong(a.q_dim);

  device const uchar* wr0 = a.W_q8 + ulong(c0) * row_bytes;
  device const uchar* wr1 = a.W_q8 + ulong(min(c0 + 1, a.D - 1)) * row_bytes;
  device const uchar* wr2 = a.W_q8 + ulong(min(c0 + 2, a.D - 1)) * row_bytes;
  device const uchar* wr3 = a.W_q8 + ulong(min(c0 + 3, a.D - 1)) * row_bytes;

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    a0[m] = 0.0f;
    a1[m] = 0.0f;
    a2[m] = 0.0f;
    a3[m] = 0.0f;
  }

  for (int b0 = 0; b0 < nblk; b0 += 4) {
    const ulong boff = ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes;
    device const uint* p0 = (device const uint*)(wr0 + boff);
    device const uint* p1 = (device const uint*)(wr1 + boff);
    device const uint* p2 = (device const uint*)(wr2 + boff);
    device const uint* p3 = (device const uint*)(wr3 + boff);
    const uint u0 = p0[g], u0l = (g == 15u) ? p0[16] : 0u;
    const uint u1 = p1[g], u1l = (g == 15u) ? p1[16] : 0u;
    const uint u2 = p2[g], u2l = (g == 15u) ? p2[16] : 0u;
    const uint u3 = p3[g], u3l = (g == 15u) ? p3[16] : 0u;
    const half4 wv0 = metal_q8_0_unpack_h4_coal(u0, u0l, g, base_pair_lane, next_lane);
    const half4 wv1 = metal_q8_0_unpack_h4_coal(u1, u1l, g, base_pair_lane, next_lane);
    const half4 wv2 = metal_q8_0_unpack_h4_coal(u2, u2l, g, base_pair_lane, next_lane);
    const half4 wv3 = metal_q8_0_unpack_h4_coal(u3, u3l, g, base_pair_lane, next_lane);
    const ulong col = ulong(b0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const half4 xm = half4(*((device const float4*)(a.X + ulong(m) * K + col)));
      a0[m] += float(dot(wv0, xm));
      a1[m] += float(dot(wv1, xm));
      a2[m] += float(dot(wv2, xm));
      a3[m] += float(dot(wv3, xm));
    }
  }

  float vals[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float r0 = simd_sum(a0[m]);
    const float r1 = simd_sum(a1[m]);
    const float r2 = simd_sum(a2[m]);
    const float r3 = simd_sum(a3[m]);
    vals[m] = (lane == 0u) ? r0 : ((lane == 1u) ? r1 : ((lane == 2u) ? r2 : r3));
  }
  if (lane >= 4u) return;
  const int c = c0 + int(lane);
  if (c >= a.D) return;

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const ulong ch = ulong(a.D);
  for (int sp_idx = 0; sp_idx < a.n_spans; ++sp_idx) {
    const MetalShortConvSpanDesc sp = a.spans[sp_idx];
    const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
    ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
    ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
    ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
    if (a.hist_trace != nullptr) {
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
      a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
      a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
      a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
    }
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const float xc_val = vals[row];
      const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                         bw.z * bf16_to_f32(t2) + bw.w * xc_val + xc_val;
      const float val = conv * kMetalShortConvInvSqrt5;
      const ulong row_off = ulong(row) * ch + ulong(c);
      if (a.add_to_out != 0) {
        a.y_out[row_off] += val;
      } else {
        a.y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc_val);
      if (a.hist_trace != nullptr) {
        const ulong tr_base =
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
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

// Fused Q8_0 W_o + ShortConv4 + Residual Decode!
//   - M in 4..8 & (q_dim&127)==0: 100%-coalesced 17-uint 4-row/SG half4 path (0 barriers, -20%..-35%!)
//   - M in 1..16 & (q_dim&63)==0: compact N_TILE=32 BK=64 simdgroup_half8x8 WMMA (8 KiB TG -> 4 WGs/core!)
// Uses exact MetalWoQ8SconvDecodeArgs ABI!
// Grid: (ceil(D / 32), 1, 1), Block: (128, 1, 1) — exact 8,192 B TG -> 4 WGs/core!
kernel void k_metal_w_o_q8_wmma_sconv_decode(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 32;
  if (tile_n >= a.D || a.M <= 0) return;

  const int nblk = a.q_dim >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;

  if (a.M >= 4 && a.M <= 8 && (a.q_dim & 127) == 0) {
    for (int ch = 0; ch < 2; ++ch) {
      const int c0 = tile_n + int(sg) * 8 + ch * 4;
      if (c0 >= a.D) break;
      if      (a.M == 8) metal_wo_q8_4row_sconv_km<8>(a, c0, nblk, row_bytes, lane);
      else if (a.M == 7) metal_wo_q8_4row_sconv_km<7>(a, c0, nblk, row_bytes, lane);
      else if (a.M == 6) metal_wo_q8_4row_sconv_km<6>(a, c0, nblk, row_bytes, lane);
      else if (a.M == 5) metal_wo_q8_4row_sconv_km<5>(a, c0, nblk, row_bytes, lane);
      else               metal_wo_q8_4row_sconv_km<4>(a, c0, nblk, row_bytes, lane);
    }
    return;
  }

  threadgroup half  sX[16][64];  // 2 KiB
  threadgroup half  sW[32][64];  // 4 KiB
  threadgroup float sC[16][32];  // 2 KiB (8 KiB total -> 4 WGs/core!)

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wn = int(sg) * 8;
  const bool has_m1 = (a.M > 8);
  const int xr = int(tid >> 3u);        // 0..15
  const int xc = int((tid & 7u) << 3u); // 0,8,...,56
  const int wr = int(tid >> 2u);        // 0..31 (1 single pass!)
  const int w_sub = int(tid & 3u);      // 0..3
  const int w_bo = w_sub >> 1;
  const int w_c  = (w_sub & 1) << 4;
  const int w_col = w_sub << 4;

  device const float* x_row = (xr < a.M) ? (a.X + ulong(xr) * ulong(a.q_dim)) : nullptr;
  device const uchar* w_row =
      (tile_n + wr < a.D) ? (a.W_q8 + ulong(tile_n + wr) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; b += 2) {
    const int k0 = b << 5;
    if (x_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_row + k0 + xc + 4));
      *((threadgroup half4*)(&sX[xr][xc + 0])) = half4(v0);
      *((threadgroup half4*)(&sX[xr][xc + 4])) = half4(v1);
    } else {
      *((threadgroup uint4*)(&sX[xr][xc])) = uint4(0u);
    }
    if (w_row != nullptr) {
      metal_q8_0_dequant16_to_f16(w_row + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, &sW[wr][w_col]);
    } else {
      *((threadgroup uint4*)(&sW[wr][w_col + 0])) = uint4(0u);
      *((threadgroup uint4*)(&sW[wr][w_col + 8])) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb;
      simdgroup_load(fa0, &sX[0][ks], 64, ulong2(0, 0), false);
      if (has_m1) simdgroup_load(fa1, &sX[8][ks], 64, ulong2(0, 0), false);
      simdgroup_load(fb, &sW[wn][ks], 64, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa0, fb, acc0);
      if (has_m1) simdgroup_multiply_accumulate(acc1, fa1, fb, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sC[0][wn], 32, ulong2(0, 0), false);
  if (has_m1) simdgroup_store(acc1, &sC[8][wn], 32, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Fused ShortConv4 + residual add directly from sC (1 thread per output channel, tid < 32)!
  if (tid >= 32u) return;
  const int c = tile_n + int(tid);
  if (c >= a.D) return;

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const ulong ch = ulong(a.D);
  for (int sp_idx = 0; sp_idx < a.n_spans; ++sp_idx) {
    const MetalShortConvSpanDesc sp = a.spans[sp_idx];
    const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
    ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
    ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
    ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
    if (a.hist_trace != nullptr) {
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
      a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
      a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
      a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
    }
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const float xc_val = sC[row][tid];
      const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                         bw.z * bf16_to_f32(t2) + bw.w * xc_val + xc_val;
      const float val = conv * kMetalShortConvInvSqrt5;
      const ulong row_off = ulong(row) * ch + ulong(c);
      if (a.add_to_out != 0) {
        a.y_out[row_off] += val;
      } else {
        a.y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc_val);
      if (a.hist_trace != nullptr) {
        const ulong tr_base =
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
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
// 5. BF16 Fused6 GEMV (Pure-Scalar kM=1,2), simdgroup_bfloat8x8 WMMA, & W_o+SConv
// ---------------------------------------------------------------------------

// Grid: (ceil(slabs.off[n_slabs] / 4), 1, 1), Block: (128, 1, 1)
struct MetalBf16GemvFused6Args {
  MetalFusedBf16Slabs6 slabs;
  device const float*  X;
  device const float*  single_bias;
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

  if ((a.K & 7) == 0) {
    if (a.M == 1) {
      const float v = simd_sum(metal_bf16_row_dot_m1(w_v4, a.X, k8_total, lane));
      if (lane == 0u) y_dst[local_n] = v + bias_v;
      return;
    }
    for (int m0 = 0; m0 < a.M; m0 += 2) {
      device const float* x0 = a.X + ulong(m0) * ulong(a.K);
      if (m0 + 1 < a.M) {
        float a0, a1;
        metal_bf16_row_dot_m2(w_v4, x0, x0 + ulong(a.K), k8_total, lane, a0, a1);
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
          y_dst[ulong(m0 + 0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
          y_dst[ulong(m0 + 1) * ulong(slab_n) + ulong(local_n)] = v1 + bias_v;
        }
      } else {
        const float v0 = simd_sum(metal_bf16_row_dot_m1(w_v4, x0, k8_total, lane));
        if (lane == 0u) y_dst[ulong(m0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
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

// Hardware simdgroup_bfloat8x8 BF16 Fused6 GEMM (exact 14 KiB TG -> 2 WGs/core!).
//   - M <= 16 & (K&63)==0: compact M16 BK=64 128B-coalesced path (all 4 simdgroups active, 100% peak BW!)
//   - M >  16            : tile 32x64 BK=32 prefill path
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: (128, 1, 1)
struct MetalBf16WmmaFused6Args {
  MetalFusedBf16Slabs6 slabs;
  device const uchar*  X_ptr;
  device const float*  single_bias;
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
  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);

  // Shared 14,336 B (14 KiB) TG pool across M<=16 and M>16 paths -> 2 WGs/core!
  threadgroup uint s_tg[3584];

  if (a.M <= 16 && (a.K & 63) == 0) {
    threadgroup bfloat* sX = (threadgroup bfloat*)(s_tg + 0);   // 16 x 64 bfloat (2 KiB)
    threadgroup bfloat* sW = (threadgroup bfloat*)(s_tg + 512); // 64 x 64 bfloat (8 KiB)
    threadgroup float*  sC = (threadgroup float*)(s_tg + 2560); // 16 x 64 float  (4 KiB)

    simdgroup_float8x8 acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int wn = int(sg) * 16;
    const bool has_m1 = (a.M > 8);
    // 8 consecutive threads read 8 x 16B = 128B (1 full cache line!) per row!
    const int r0 = int(tid >> 3u);        // 0..15
    const int c0 = int((tid & 7u) << 3u); // 0,8,...,56
    device const float* x_f32_row =
        (a.x_is_bf16 == 0 && r0 < a.M) ? (((device const float*)a.X_ptr) + ulong(r0) * ulong(a.K)) : nullptr;
    device const ushort* x_bf16_row =
        (a.x_is_bf16 != 0 && r0 < a.M) ? (((device const ushort*)a.X_ptr) + ulong(r0) * ulong(a.K)) : nullptr;

    for (int k0 = 0; k0 < a.K; k0 += 64) {
      if (x_bf16_row != nullptr) {
        *((threadgroup uint4*)(sX + r0 * 64 + c0)) = *((device const uint4*)(x_bf16_row + k0 + c0));
      } else if (x_f32_row != nullptr) {
        const float4 v0 = *((device const float4*)(x_f32_row + k0 + c0));
        const float4 v1 = *((device const float4*)(x_f32_row + k0 + c0 + 4));
        *((threadgroup bfloat4*)(sX + r0 * 64 + c0 + 0)) = bfloat4(v0);
        *((threadgroup bfloat4*)(sX + r0 * 64 + c0 + 4)) = bfloat4(v1);
      } else {
        *((threadgroup uint4*)(sX + r0 * 64 + c0)) = uint4(0u);
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int gn = tile_n + p * 16 + r0;
        if (gn < slab_n) {
          *((threadgroup uint4*)(sW + (p * 16 + r0) * 64 + c0)) =
              *((device const uint4*)(W_bf16 + ulong(gn) * ulong(a.K) + ulong(k0 + c0)));
        } else {
          *((threadgroup uint4*)(sW + (p * 16 + r0) * 64 + c0)) = uint4(0u);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_bfloat8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sX + 0 * 64 + ks, 64, ulong2(0, 0), false);
        if (has_m1) simdgroup_load(fa1, sX + 8 * 64 + ks, 64, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
        if (has_m1) {
          simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], sC + 0 * 64 + wn + 0, 64, ulong2(0, 0), false);
    simdgroup_store(acc[0][1], sC + 0 * 64 + wn + 8, 64, ulong2(0, 0), false);
    if (has_m1) {
      simdgroup_store(acc[1][0], sC + 8 * 64 + wn + 0, 64, ulong2(0, 0), false);
      simdgroup_store(acc[1][1], sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
      const int lr = idx >> 6;
      const int lc = idx & 63;
      const int gn = tile_n + lc;
      if (lr < a.M && gn < slab_n) {
        const float bv = has_bias ? a.single_bias[gn] : 0.0f;
        Y_dst[ulong(lr) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
      }
    }
    return;
  }

  threadgroup bfloat* sX = (threadgroup bfloat*)(s_tg + 0);   // 32 x 32 bfloat (2 KiB)
  threadgroup bfloat* sW = (threadgroup bfloat*)(s_tg + 512); // 64 x 32 bfloat (4 KiB)
  threadgroup float*  sC = (threadgroup float*)(s_tg + 1536); // 32 x 64 float  (8 KiB)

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
  const int xr = int(tid >> 2u);
  const int xc = int((tid & 3u) << 3u);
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
      *((threadgroup uint4*)(sX + xr * 32 + xc)) = *((device const uint4*)(x_bf16_row + k0 + xc));
    } else if (k_ok8 && x_f32_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
      *((threadgroup bfloat4*)(sX + xr * 32 + xc + 0)) = bfloat4(v0);
      *((threadgroup bfloat4*)(sX + xr * 32 + xc + 4)) = bfloat4(v1);
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        if (gk < a.K && x_bf16_row != nullptr) sX[xr * 32 + xc + j] = as_type<bfloat>(x_bf16_row[gk]);
        else if (gk < a.K && x_f32_row != nullptr) sX[xr * 32 + xc + j] = bfloat(x_f32_row[gk]);
        else sX[xr * 32 + xc + j] = bfloat(0.0f);
      }
    }

    if (k_ok8 && w_row0 != nullptr) {
      *((threadgroup uint4*)(sW + xr * 32 + xc)) = *((device const uint4*)(w_row0 + k0 + xc));
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        sW[xr * 32 + xc + j] = (gk < a.K && w_row0 != nullptr) ? as_type<bfloat>(w_row0[gk]) : bfloat(0.0f);
      }
    }
    if (k_ok8 && w_row1 != nullptr) {
      *((threadgroup uint4*)(sW + (xr + 32) * 32 + xc)) = *((device const uint4*)(w_row1 + k0 + xc));
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + xc + j;
        sW[(xr + 32) * 32 + xc + j] = (gk < a.K && w_row1 != nullptr) ? as_type<bfloat>(w_row1[gk]) : bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 32 + ks, 32, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 32 + ks, 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 32 + ks, 32, ulong2(0, 0), true);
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
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gn = tile_n + lc;
    if (gm < a.M && gn < slab_n) {
      const float bv = has_bias ? a.single_bias[gn] : 0.0f;
      Y_dst[ulong(gm) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
    }
  }
}

// Fused BF16 W_o + ShortConv4 + Residual Decode (Pure-Scalar kM=1,2!).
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

  const int m_lim = min(a.M, 16);
  if (m_lim == 1) {
    const float v = simd_sum(metal_bf16_row_dot_m1(w_v4, a.X, k8_total, lane));
    if (lane == 0u) sAcc[sg][0] = v;
  } else {
    for (int m0 = 0; m0 < m_lim; m0 += 2) {
      device const float* x0 = a.X + ulong(m0) * ulong(a.q_dim);
      if (m0 + 1 < m_lim) {
        float a0, a1;
        metal_bf16_row_dot_m2(w_v4, x0, x0 + ulong(a.q_dim), k8_total, lane, a0, a1);
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
          sAcc[sg][m0 + 0] = v0;
          sAcc[sg][m0 + 1] = v1;
        }
      } else {
        const float v0 = simd_sum(metal_bf16_row_dot_m1(w_v4, x0, k8_total, lane));
        if (lane == 0u) sAcc[sg][m0] = v0;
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
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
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
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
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

// Fused BF16 W_o (compact M<=16 N_TILE=32 BK=64 128B-coalesced simdgroup_bfloat8x8 WMMA) + ShortConv4!
// Handles Inkwell v2 blk.44..47 BF16 w_o for M = 5..16 (zero d_o_proj round-trip, zero 64-on-60 tail!).
// Uses exact MetalWoBf16SconvDecodeArgs ABI! Requires M <= 16 and (q_dim & 63) == 0.
// Grid: (ceil(D / 32), 1, 1), Block: (128, 1, 1) — exact 8,192 B TG -> 4 WGs/core!
kernel void k_metal_w_o_bf16_wmma_sconv_decode(
    constant MetalWoBf16SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 32;
  if (tile_n >= a.D || a.M <= 0) return;

  threadgroup bfloat sX[16][64];  // 2 KiB
  threadgroup bfloat sW[32][64];  // 4 KiB
  threadgroup float  sC[16][32];  // 2 KiB (8 KiB total -> 4 WGs/core!)

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wn = int(sg) * 8;
  const bool has_m1 = (a.M > 8);
  const int r0 = int(tid >> 3u);        // 0..15
  const int c0 = int((tid & 7u) << 3u); // 0,8,...,56
  device const float* x_row = (r0 < a.M) ? (a.X + ulong(r0) * ulong(a.q_dim)) : nullptr;

  for (int k0 = 0; k0 < a.q_dim; k0 += 64) {
    if (x_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_row + k0 + c0));
      const float4 v1 = *((device const float4*)(x_row + k0 + c0 + 4));
      *((threadgroup bfloat4*)(&sX[r0][c0 + 0])) = bfloat4(v0);
      *((threadgroup bfloat4*)(&sX[r0][c0 + 4])) = bfloat4(v1);
    } else {
      *((threadgroup uint4*)(&sX[r0][c0])) = uint4(0u);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int gn = tile_n + p * 16 + r0;
      if (gn < a.D) {
        *((threadgroup uint4*)(&sW[p * 16 + r0][c0])) =
            *((device const uint4*)(a.W_bf16 + ulong(gn) * ulong(a.q_dim) + ulong(k0 + c0)));
      } else {
        *((threadgroup uint4*)(&sW[p * 16 + r0][c0])) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1, fb;
      simdgroup_load(fa0, &sX[0][ks], 64, ulong2(0, 0), false);
      if (has_m1) simdgroup_load(fa1, &sX[8][ks], 64, ulong2(0, 0), false);
      simdgroup_load(fb, &sW[wn][ks], 64, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa0, fb, acc0);
      if (has_m1) simdgroup_multiply_accumulate(acc1, fa1, fb, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &sC[0][wn], 32, ulong2(0, 0), false);
  if (has_m1) simdgroup_store(acc1, &sC[8][wn], 32, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid >= 32u) return;
  const int c = tile_n + int(tid);
  if (c >= a.D) return;

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const ulong ch = ulong(a.D);
  for (int sp_idx = 0; sp_idx < a.n_spans; ++sp_idx) {
    const MetalShortConvSpanDesc sp = a.spans[sp_idx];
    const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
    ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
    ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
    ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
    if (a.hist_trace != nullptr) {
      const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
      a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
      a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
      a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
    }
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const float xc_val = sC[row][tid];
      const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                         bw.z * bf16_to_f32(t2) + bw.w * xc_val + xc_val;
      const float val = conv * kMetalShortConvInvSqrt5;
      const ulong row_off = ulong(row) * ch + ulong(c);
      if (a.add_to_out != 0) {
        a.y_out[row_off] += val;
      } else {
        a.y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc_val);
      if (a.hist_trace != nullptr) {
        const ulong tr_base =
            ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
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
// 6. Softcap Unembed (Q8_0 Pure-Scalar kM=1,2 + simdgroup_half8x8 WMMA + BF16)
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
    for (int m0 = 0; m0 < a.n_logit_rows; m0 += 2) {
      device const float* h0 = a.h_norm + ulong(m0) * ulong(a.hidden);
      if (m0 + 1 < a.n_logit_rows) {
        float a0, a1;
        metal_q8_0_row_dot_m2(w_row, h0, h0 + ulong(a.hidden), nblk, lane, a0, a1);
        const float d0 = simd_sum(a0);
        const float d1 = simd_sum(a1);
        if (lane == 0u) {
          a.logits_out[ulong(m0 + 0) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d0 * inv_cap)) : d0;
          a.logits_out[ulong(m0 + 1) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d1 * inv_cap)) : d1;
        }
      } else {
        const float d0 = simd_sum(metal_q8_0_row_dot_m1(w_row, h0, nblk, lane));
        if (lane == 0u) {
          a.logits_out[ulong(m0) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d0 * inv_cap)) : d0;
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

// Hardware simdgroup_half8x8 Q8_0 Unembed + Softcap (exact 14 KiB TG, M<=16 BK=64 fast path!).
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
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

  threadgroup uint s_tg[3584];

  if (a.n_logit_rows <= 16 && (a.hidden & 63) == 0) {
    threadgroup half*  sH = (threadgroup half*)(s_tg + 0);
    threadgroup half*  sW = (threadgroup half*)(s_tg + 512);
    threadgroup float* sC = (threadgroup float*)(s_tg + 2560);

    simdgroup_float8x8 acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int wn = int(sg) * 16;
    const bool has_m1 = (a.n_logit_rows > 8);
    const int hr = int(tid >> 3u);
    const int hc = int((tid & 7u) << 3u);
    const int wr_base = int(tid >> 2u);
    const int w_sub = int(tid & 3u);
    const int w_bo = w_sub >> 1;
    const int w_c  = (w_sub & 1) << 4;
    const int w_col = w_sub << 4;

    device const float* h_row =
        (hr < a.n_logit_rows) ? (a.h_norm + ulong(hr) * ulong(a.hidden)) : nullptr;
    device const uchar* w_row0 =
        (tile_v + wr_base < a.vocab_unpadded) ? (a.w_out_q8 + ulong(tile_v + wr_base) * row_bytes) : nullptr;
    device const uchar* w_row1 =
        (tile_v + wr_base + 32 < a.vocab_unpadded) ? (a.w_out_q8 + ulong(tile_v + wr_base + 32) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; b += 2) {
      const int k0 = b << 5;
      if (h_row != nullptr) {
        const float4 v0 = *((device const float4*)(h_row + k0 + hc));
        const float4 v1 = *((device const float4*)(h_row + k0 + hc + 4));
        *((threadgroup half4*)(sH + hr * 64 + hc + 0)) = half4(v0);
        *((threadgroup half4*)(sH + hr * 64 + hc + 4)) = half4(v1);
      } else {
        *((threadgroup uint4*)(sH + hr * 64 + hc)) = uint4(0u);
      }
      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 64 + w_col);
      } else {
        *((threadgroup uint4*)(sW + wr_base * 64 + w_col + 0)) = uint4(0u);
        *((threadgroup uint4*)(sW + wr_base * 64 + w_col + 8)) = uint4(0u);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 64 + w_col);
      } else {
        *((threadgroup uint4*)(sW + (wr_base + 32) * 64 + w_col + 0)) = uint4(0u);
        *((threadgroup uint4*)(sW + (wr_base + 32) * 64 + w_col + 8)) = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sH + 0 * 64 + ks, 64, ulong2(0, 0), false);
        if (has_m1) simdgroup_load(fa1, sH + 8 * 64 + ks, 64, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 64 + ks, 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
        if (has_m1) {
          simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], sC + 0 * 64 + wn + 0, 64, ulong2(0, 0), false);
    simdgroup_store(acc[0][1], sC + 0 * 64 + wn + 8, 64, ulong2(0, 0), false);
    if (has_m1) {
      simdgroup_store(acc[1][0], sC + 8 * 64 + wn + 0, 64, ulong2(0, 0), false);
      simdgroup_store(acc[1][1], sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
      const int lr = idx >> 6;
      const int lc = idx & 63;
      const int gv = tile_v + lc;
      if (lr < a.n_logit_rows && gv < a.vocab_unpadded) {
        const float s = sC[idx];
        a.logits_out[ulong(lr) * ulong(a.vocab_unpadded) + ulong(gv)] =
            (a.softcap > 0.0f) ? (a.softcap * tanh(s * inv_cap)) : s;
      }
    }
    return;
  }

  threadgroup half*  sH = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 512);
  threadgroup float* sC = (threadgroup float*)(s_tg + 1536);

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
      *((threadgroup half4*)(sH + hr * 32 + hc + 0)) = half4(v0);
      *((threadgroup half4*)(sH + hr * 32 + hc + 4)) = half4(v1);
    } else {
      *((threadgroup uint4*)(sH + hr * 32 + hc)) = uint4(0u);
    }
    if (w_row != nullptr) {
      metal_q8_0_dequant16_to_f16(w_row + ulong(b) * kMetalQ8_0BlockBytes, wc, sW + wr * 32 + wc);
    } else {
      *((threadgroup uint4*)(sW + wr * 32 + wc + 0)) = uint4(0u);
      *((threadgroup uint4*)(sW + wr * 32 + wc + 8)) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sH + (wm + 0) * 32 + ks, 32, ulong2(0, 0), false);
      simdgroup_load(fa1, sH + (wm + 8) * 32 + ks, 32, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 32 + ks, 32, ulong2(0, 0), true);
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
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gv = tile_v + lc;
    if (gm < a.n_logit_rows && gv < a.vocab_unpadded) {
      const float s = sC[idx];
      a.logits_out[ulong(gm) * ulong(a.vocab_unpadded) + ulong(gv)] =
          (a.softcap > 0.0f) ? (a.softcap * tanh(s * inv_cap)) : s;
    }
  }
}

// BF16 Unembed + Softcap (Pure-Scalar kM=1,2 + uint4 coalesced BF16 loads!).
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
      const float dot_v = simd_sum(metal_bf16_row_dot_m1(w_v4, a.h_norm, k8_total, lane));
      if (lane == 0u) {
        a.logits_out[v] = (a.softcap > 0.0f) ? (a.softcap * tanh(dot_v * inv_cap)) : dot_v;
      }
      return;
    }
    for (int m0 = 0; m0 < a.n_logit_rows; m0 += 2) {
      device const float* h0 = a.h_norm + ulong(m0) * ulong(a.hidden);
      if (m0 + 1 < a.n_logit_rows) {
        float a0, a1;
        metal_bf16_row_dot_m2(w_v4, h0, h0 + ulong(a.hidden), k8_total, lane, a0, a1);
        const float d0 = simd_sum(a0);
        const float d1 = simd_sum(a1);
        if (lane == 0u) {
          a.logits_out[ulong(m0 + 0) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d0 * inv_cap)) : d0;
          a.logits_out[ulong(m0 + 1) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d1 * inv_cap)) : d1;
        }
      } else {
        const float d0 = simd_sum(metal_bf16_row_dot_m1(w_v4, h0, k8_total, lane));
        if (lane == 0u) {
          a.logits_out[ulong(m0) * ulong(a.vocab_unpadded) + ulong(v)] =
              (a.softcap > 0.0f) ? (a.softcap * tanh(d0 * inv_cap)) : d0;
        }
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
