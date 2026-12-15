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

// Fast BF16-WMMA F32-Weight GEMM (tile 64x32, BK=64, 12.75 KiB aliased TG -> 2 WGs/core!, 8 accs/SG).
// Supports both FP32 and pre-converted BF16 X (x_is_bf16 != 0) so MoE routers reuse act_bf16 at 2x less DRAM BW!
// Grid: (ceil(N / 32), ceil(M / 64), 1), Block: (128, 1, 1)
struct MetalF32WmmaGemmArgs {
  device const float* W_f32;
  device const uchar* X_ptr;
  device const float* bias;
  device float*       Y;
  int                 M;
  int                 N;
  int                 K;
  int                 x_is_bf16;
};

kernel void k_metal_f32_wmma_gemm(
    constant MetalF32WmmaGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 32;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  // 13,056 B (12.75 KiB <= 16 KiB -> 2 WGs/core!) aliased TG pool with +4 bfloat bank-conflict padding:
  //   - K-loop  : sX[64][68] (8,704 B) + sW[32][68] (4,352 B)
  //   - Epilogue: sC[32][32] (4,096 B, 2-half aliased!)
  threadgroup uint s_tg[3264];
  threadgroup bfloat* sX = (threadgroup bfloat*)(s_tg + 0);
  threadgroup bfloat* sW = (threadgroup bfloat*)(s_tg + 2176);
  threadgroup float*  sC = (threadgroup float*)(s_tg + 0);

  // 4 SGs arranged 4 (M) x 1 (N): each SG owns 16x32 = EXACTLY 8 simdgroup_float8x8 accs (zero spill!).
  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wm = int(sg) * 16;          // 0, 16, 32, 48
  const int lr = int(tid >> 3u);        // 0..15
  const int lc = int((tid & 7u) << 3u); // 0, 8, ..., 56
  const bool k_mult8 = ((a.K & 7) == 0);

  device const float*  X_f32  = (device const float*)a.X_ptr;
  device const ushort* X_bf16 = (device const ushort*)a.X_ptr;

  for (int k0 = 0; k0 < a.K; k0 += 64) {
    const int gk = k0 + lc;
    const bool k_ok8 = k_mult8 && (gk + 8 <= a.K);

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int row_l = p * 16 + lr;
      const int gm = tile_m + row_l;
      threadgroup bfloat* dst = sX + row_l * 68 + lc;
      if (gm < a.M) {
        if (k_ok8) {
          if (a.x_is_bf16 != 0) {
            *((threadgroup uint4*)dst) = *((device const uint4*)(X_bf16 + ulong(gm) * ulong(a.K) + ulong(gk)));
          } else {
            device const float* xp = X_f32 + ulong(gm) * ulong(a.K) + ulong(gk);
            *((threadgroup bfloat4*)(dst + 0)) = bfloat4(*((device const float4*)xp));
            *((threadgroup bfloat4*)(dst + 4)) = bfloat4(*((device const float4*)(xp + 4)));
          }
        } else {
          for (int j = 0; j < 8; ++j) {
            if (gk + j < a.K) {
              dst[j] = (a.x_is_bf16 != 0)
                  ? as_type<bfloat>(X_bf16[ulong(gm) * ulong(a.K) + ulong(gk + j)])
                  : bfloat(X_f32[ulong(gm) * ulong(a.K) + ulong(gk + j)]);
            } else {
              dst[j] = bfloat(0.0f);
            }
          }
        }
      } else {
        *((threadgroup uint4*)dst) = uint4(0u);
      }
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int row_l = p * 16 + lr;
      const int gn = tile_n + row_l;
      threadgroup bfloat* dst = sW + row_l * 68 + lc;
      if (gn < a.N) {
        if (k_ok8) {
          device const float* wp = a.W_f32 + ulong(gn) * ulong(a.K) + ulong(gk);
          *((threadgroup bfloat4*)(dst + 0)) = bfloat4(*((device const float4*)wp));
          *((threadgroup bfloat4*)(dst + 4)) = bfloat4(*((device const float4*)(wp + 4)));
        } else {
          for (int j = 0; j < 8; ++j) {
            dst[j] = (gk + j < a.K) ? bfloat(a.W_f32[ulong(gn) * ulong(a.K) + ulong(gk + j)]) : bfloat(0.0f);
          }
        }
      } else {
        *((threadgroup uint4*)dst) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_bfloat8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, sW + (in * 8) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int my_half = int(sg >> 1u);       // 0 (rows 0..31) or 1 (rows 32..63)
  const int local_wm = int(sg & 1u) * 16;  // 0 or 16 within half
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    if (tile_m + half_idx * 32 >= a.M) break;
    if (my_half == half_idx) {
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[im][in], sC + (local_wm + im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 32; idx += 128) {
      const int r = idx >> 5;
      const int c = idx & 31;
      const int gm = tile_m + half_idx * 32 + r;
      const int gn = tile_n + c;
      if (gm < a.M && gn < a.N) {
        const float b = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        a.Y[ulong(gm) * ulong(a.N) + ulong(gn)] = sC[idx] + b;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 2. Coalesced Wave32 Q8_0 & BF16 Row Dot Helpers (Pure-Scalar kM=1,2!)
//    Avoids Apple9 AGX register cliff at kM>=3 -> stays at 550-740 GB/s!
// ---------------------------------------------------------------------------

inline float metal_q8_0_pair_dot_h4(
    device const uchar* w_row,
    device const float* x0,
    int blk_base,
    uint p,
    uint g,
    uint in_pair_blk,
    uint q4,
    ushort base_pair_lane,
    ushort next_lane) {
  device const uint* w32 = (device const uint*)(w_row + ulong(blk_base + int(p) * 2) * kMetalQ8_0BlockBytes);
  const uint u = w32[g];
  const uint u_last = (g == 15u) ? w32[16] : 0u;
  const uint un = (g < 15u) ? simd_shuffle(u, next_lane) : u_last;
  const ushort db = (g < 8u) ? ushort(simd_shuffle(u, base_pair_lane) & 0xffffu)
                             : ushort(simd_shuffle(u, ushort(base_pair_lane + 8u)) >> 16u);
  const uint q4p = (g < 8u) ? ((u >> 16u) | (un << 16u)) : un;
  const half4 wv = as_type<half>(db) * half4(
      half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
      half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
  const ulong col = ulong(blk_base + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
  const half4 xv = half4(*((device const float4*)(x0 + col)));
  return float(dot(wv, xv));
}

// 2x K-unrolled (16 Q8_0 blocks = 512 elems/iter) wave-coalesced 17-uint M=1 dot product
// with dual independent FP32 accumulators + native half4 dequant & dot (2x Apple9 FP16 ALU rate!).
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
  float a1 = 0.0f;

  int b0 = 0;
  for (; b0 + 15 < nblk; b0 += 16) {
    device const uint* w32_0 = (device const uint*)(w_row + ulong(b0 +  0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_1 = (device const uint*)(w_row + ulong(b0 +  4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_2 = (device const uint*)(w_row + ulong(b0 +  8 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_3 = (device const uint*)(w_row + ulong(b0 + 12 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint u0 = w32_0[g], u0l = (g == 15u) ? w32_0[16] : 0u;
    const uint u1 = w32_1[g], u1l = (g == 15u) ? w32_1[16] : 0u;
    const uint u2 = w32_2[g], u2l = (g == 15u) ? w32_2[16] : 0u;
    const uint u3 = w32_3[g], u3l = (g == 15u) ? w32_3[16] : 0u;

    {
      const uint un = (g < 15u) ? simd_shuffle(u0, next_lane) : u0l;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(u0, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(u0, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((u0 >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 0 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 += float(dot(wv, half4(*((device const float4*)(x0 + col)))));
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(u1, next_lane) : u1l;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(u1, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(u1, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((u1 >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 4 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a1 += float(dot(wv, half4(*((device const float4*)(x0 + col)))));
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(u2, next_lane) : u2l;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(u2, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(u2, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((u2 >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 8 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 += float(dot(wv, half4(*((device const float4*)(x0 + col)))));
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(u3, next_lane) : u3l;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(u3, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(u3, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((u3 >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 12 + int(p) * 2 + int(in_pair_blk)) * 32ul + ulong(q4);
      a1 += float(dot(wv, half4(*((device const float4*)(x0 + col)))));
    }
  }
  for (; b0 + 7 < nblk; b0 += 8) {
    a0 += metal_q8_0_pair_dot_h4(w_row, x0, b0,     p, g, in_pair_blk, q4, base_pair_lane, next_lane);
    a1 += metal_q8_0_pair_dot_h4(w_row, x0, b0 + 4, p, g, in_pair_blk, q4, base_pair_lane, next_lane);
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    a0 += metal_q8_0_pair_dot_h4(w_row, x0, b0,     p, g, in_pair_blk, q4, base_pair_lane, next_lane);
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
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(in_pair_blk)) * 32ul + ulong(q4);
      a0 += float(dot(wv, half4(*((device const float4*)(x0 + col)))));
    }
  }
  return a0 + a1;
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

// Single-pass coalesced 4-byte-aligned Q8_0 multi-row dot for M in 2..8:
//   - Reads EVERY Q8_0 weight block ONCE from DRAM (4-byte coalesced uint32 + simd_shuffle)
//   - Dots the register-resident half4 weight against kM half4 activation rows
//   - 0 B TG, 0 barriers, low register footprint -> high occupancy for M=2..8 decode/SoloSpec!
template <int kM>
inline void metal_q8_0_row_dot_km(
    device const uchar* w_row,
    device const float* x_base,
    int K,
    int nblk,
    int lim,
    uint lane,
    thread float (&acc)[kM]) {
  const uint p = lane >> 4u;
  const uint g = lane & 15u;
  const uint in_pair_blk = g >> 3u;
  const uint q4 = (g & 7u) << 2u;
  const ushort base_pair_lane = ushort(p << 4u);
  const ushort next_lane = ushort(base_pair_lane + ((g < 15u) ? (g + 1u) : 15u));
  const ulong K_u = ulong(K);
  const ulong col_lane_off = ulong(in_pair_blk) * 32ul + ulong(q4);
  const int max_m = lim - 1;

#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  int b0 = 0;
  for (; b0 + 7 < nblk; b0 += 8) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    device const uint* w32_b = (device const uint*)(w_row + ulong(b0 + 4 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g], ual = (g == 15u) ? w32_a[16] : 0u;
    const uint ub = w32_b[g], ubl = (g == 15u) ? w32_b[16] : 0u;
    {
      const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ual;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + int(p) * 2) * 32ul + col_lane_off;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const int rm = (m < lim) ? m : max_m;
        acc[m] += float(dot(wv, half4(*((device const float4*)(x_base + ulong(rm) * K_u + col)))));
      }
    }
    {
      const uint un = (g < 15u) ? simd_shuffle(ub, next_lane) : ubl;
      const ushort db = (g < 8u) ? ushort(simd_shuffle(ub, base_pair_lane) & 0xffffu)
                                 : ushort(simd_shuffle(ub, ushort(base_pair_lane + 8u)) >> 16u);
      const uint q4p = (g < 8u) ? ((ub >> 16u) | (un << 16u)) : un;
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0 + 4 + int(p) * 2) * 32ul + col_lane_off;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const int rm = (m < lim) ? m : max_m;
        acc[m] += float(dot(wv, half4(*((device const float4*)(x_base + ulong(rm) * K_u + col)))));
      }
    }
  }
  for (; b0 + 3 < nblk; b0 += 4) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0 + int(p) * 2) * kMetalQ8_0BlockBytes);
    const uint ua = w32_a[g], ual = (g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ual;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    const half4 wv = as_type<half>(db) * half4(
        half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
        half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
    const ulong col = ulong(b0 + int(p) * 2) * 32ul + col_lane_off;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const int rm = (m < lim) ? m : max_m;
      acc[m] += float(dot(wv, half4(*((device const float4*)(x_base + ulong(rm) * K_u + col)))));
    }
  }
  if (b0 + 1 < nblk) {
    device const uint* w32_a = (device const uint*)(w_row + ulong(b0) * kMetalQ8_0BlockBytes);
    const uint ua = (p == 0u) ? w32_a[g] : 0u;
    const uint ual = (p == 0u && g == 15u) ? w32_a[16] : 0u;
    const uint un = (g < 15u) ? simd_shuffle(ua, next_lane) : ual;
    const ushort db = (g < 8u) ? ushort(simd_shuffle(ua, base_pair_lane) & 0xffffu)
                               : ushort(simd_shuffle(ua, ushort(base_pair_lane + 8u)) >> 16u);
    const uint q4p = (g < 8u) ? ((ua >> 16u) | (un << 16u)) : un;
    if (p == 0u) {
      const half4 wv = as_type<half>(db) * half4(
          half(char(q4p & 0xffu)), half(char((q4p >> 8u) & 0xffu)),
          half(char((q4p >> 16u) & 0xffu)), half(char(q4p >> 24u)));
      const ulong col = ulong(b0) * 32ul + col_lane_off;
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const int rm = (m < lim) ? m : max_m;
        acc[m] += float(dot(wv, half4(*((device const float4*)(x_base + ulong(rm) * K_u + col)))));
      }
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

template <int kM>
inline void metal_bf16_row_dot_km(
    device const uint4* w_v4,
    device const float* x_base,
    int K,
    int k8_total,
    int lim,
    uint lane,
    thread float (&acc)[kM]) {
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;
  for (int k8 = int(lane); k8 < k8_total; k8 += 32) {
    const uint4 wq = w_v4[k8];
    const float4 w0 = float4(
        bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
        bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
    const float4 w1 = float4(
        bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
        bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
    const ulong col = ulong(k8 << 3);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const int rm = (m < lim) ? m : 0;
      device const float* xm = x_base + ulong(rm) * ulong(K) + col;
      const float4 v0 = *((device const float4*)(xm + 0));
      const float4 v1 = *((device const float4*)(xm + 4));
      acc[m] = fma(w0.x, v0.x, fma(w0.y, v0.y, fma(w0.z, v0.z, fma(w0.w, v0.w, acc[m]))));
      acc[m] = fma(w1.x, v1.x, fma(w1.y, v1.y, fma(w1.z, v1.z, fma(w1.w, v1.w, acc[m]))));
    }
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

template <int kM>
inline void metal_q8_0_gemv_fused6_mr_impl(
    constant MetalQ8GemvFused6Args& a,
    uint3 tgid,
    uint  lane,
    uint  sg) {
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

  for (int m0 = 0; m0 < a.M; m0 += kM) {
    const int lim = min(kM, a.M - m0);
    float acc[kM];
    metal_q8_0_row_dot_km<kM>(w_row, a.X + ulong(m0) * ulong(a.K), a.K, nblk, lim, lane, acc);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m < lim) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) {
          y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = v + bias_v;
        }
      }
    }
  }
}

kernel void k_metal_q8_0_gemv_fused6_mr4(
    constant MetalQ8GemvFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  metal_q8_0_gemv_fused6_mr_impl<4>(a, tgid, lane, sg);
}

kernel void k_metal_q8_0_gemv_fused6_mr6(
    constant MetalQ8GemvFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  metal_q8_0_gemv_fused6_mr_impl<6>(a, tgid, lane, sg);
}

kernel void k_metal_q8_0_gemv_fused6_mr8(
    constant MetalQ8GemvFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  metal_q8_0_gemv_fused6_mr_impl<8>(a, tgid, lane, sg);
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

// Vectorized 8-byte Q8_0 -> half4[2] unpack using 1x 64-bit packed_ushort4 load
// (4 consecutive threads read 1 contiguous 34-byte Q8_0 block -> 0 shuffles, 100% active!).
inline void metal_q8_0_dequant8_to_f16(
    device const uchar* blk,
    int wc,
    threadgroup half* dst8) {
  const half sc = as_type<half>(*((device const ushort*)blk));
  device const packed_ushort4* p = (device const packed_ushort4*)(blk + 2 + wc);
  const ushort4 u0 = ushort4(p[0]);
  *((threadgroup half4*)(dst8 + 0)) = sc * half4(
      half(char(u0.x & 0xffu)), half(char(u0.x >> 8u)),
      half(char(u0.y & 0xffu)), half(char(u0.y >> 8u)));
  *((threadgroup half4*)(dst8 + 4)) = sc * half4(
      half(char(u0.z & 0xffu)), half(char(u0.z >> 8u)),
      half(char(u0.w & 0xffu)), half(char(u0.w >> 8u)));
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

// Hardware simdgroup_half8x8 Q8_0 Fused6 GEMM (12.75 KiB aliased TG -> 2 WGs/core!).
//   - M <= 16 & (K&63)==0   : compact M16 BK=64 4-thread/row-coalesced +4-padded WMMA (<=4 accs/SG, zero spill!)
//   - M >  16 & (K&63)==0   : tile 32x64 BK=64 4-thread/row-coalesced +4-padded WMMA (8 accs/SG, zero spill!)
//   - Fallback (K&63)!=0    : tile 32x64 BK=32 +4-padded WMMA (8 accs/SG)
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

// Ultra-lean M <= 8 hardware simdgroup_half8x8 Q8_0 Fused6 GEMM (N_TILE=32, BK=64):
//   - 5.31 KiB TG (sX[8][68]=1088 B + sW[32][68]=4352 B -> up to 6 WGs/core!)
//   - Only 1 simdgroup_float8x8 accumulator per SG (~24 regs/thread, zero spill!)
//   - 2x grid parallelism vs 64-col WMMA (Grid.x = slabs.off[n_slabs] with div=32)
//   - All 128 threads coalesced on both sX (4 elems/thr) and sW (16 weights/thr, 1 pass!)
// Grid: (slabs.off[n_slabs], 1, 1), Block: (128, 1, 1). Requires M <= 8 && (K & 63) == 0.
kernel void k_metal_q8_0_wmma8_fused6(
    constant MetalQ8WmmaFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_tile = int(tgid.x);
  if (g_tile >= a.slabs.off[a.n_slabs] || a.M <= 0) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_tile >= a.slabs.off[s]) si = s;
  }
  const int tile_n = (g_tile - a.slabs.off[si]) * 32;
  const int slab_n = a.slabs.n[si];
  const int nblk = a.K >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* W_q8 = a.slabs.w[si];
  device float* Y_dst = a.slabs.y[si];
  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);

  // 5,440 B aliased TG: sX[8][68] (1,088 B) + sW[32][68] (4,352 B), aliased with sC[8][32] (1,024 B)
  threadgroup uint s_tg[1360];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 272);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wn = int(sg) * 8;
  const int xr = int(tid >> 4u);          // 0..7
  const int xc = int((tid & 15u) << 2u);  // 0, 4, ..., 60 (100% coalesced across all 128 threads!)
  const int wr = int(tid >> 2u);          // 0..31 (all 32 weight rows in 1 parallel pass!)
  const int w_sub = int(tid & 3u);
  const int w_bo = w_sub >> 1;
  const int w_c  = (w_sub & 1) << 4;
  const int w_col = w_sub << 4;

  device const float* x_f32_row =
      (a.x_is_bf16 == 0 && xr < a.M) ? (((device const float*)a.X_ptr) + ulong(xr) * ulong(a.K)) : nullptr;
  device const ushort* x_bf16_row =
      (a.x_is_bf16 != 0 && xr < a.M) ? (((device const ushort*)a.X_ptr) + ulong(xr) * ulong(a.K)) : nullptr;
  device const uchar* w_row =
      (tile_n + wr < slab_n) ? (W_q8 + ulong(tile_n + wr) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; b += 2) {
    const int k0 = b << 5;
    if (x_bf16_row != nullptr) {
      const uint2 u = *((device const uint2*)(x_bf16_row + k0 + xc));
      *((threadgroup half4*)(sX + xr * 68 + xc)) = half4(
          half(bf16_to_f32(ushort(u.x & 0xffffu))), half(bf16_to_f32(ushort(u.x >> 16u))),
          half(bf16_to_f32(ushort(u.y & 0xffffu))), half(bf16_to_f32(ushort(u.y >> 16u))));
    } else if (x_f32_row != nullptr) {
      *((threadgroup half4*)(sX + xr * 68 + xc)) = half4(*((device const float4*)(x_f32_row + k0 + xc)));
    } else {
      *((threadgroup half4*)(sX + xr * 68 + xc)) = half4(0.0h);
    }

    if (w_row != nullptr) {
      metal_q8_0_dequant16_to_f16(w_row + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr * 68 + w_col);
    } else {
      *((threadgroup half4*)(sW + wr * 68 + w_col +  0)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col +  4)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col +  8)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col + 12)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb;
      simdgroup_load(fa, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb, sW + wn * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, fa, fb, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc, sC + wn, 32, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 8 * 32; idx += 128) {
    const int lr = idx >> 5;
    const int lc = idx & 31;
    const int gn = tile_n + lc;
    if (lr < a.M && gn < slab_n) {
      const float bv = has_bias ? a.single_bias[gn] : 0.0f;
      Y_dst[ulong(lr) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
    }
  }
}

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
  const bool has_bias = (a.n_slabs == 1 && a.single_bias != nullptr);

  // Shared 13,056 B (12.75 KiB <= 16 KiB -> 2 WGs/core!) aliased TG pool:
  //   - M <= 16 & (K&63)==0 : sX[16][68] (2,176 B) + sW[64][68] (8,704 B), aliased sC[16][64] (4,096 B)
  //   - M >  16 & (K&63)==0 : sX[32][68] (4,352 B) + sW[64][68] (8,704 B), aliased sC[32][64] (8,192 B)
  //   - Fallback (K&63)!=0  : sX[32][36] (2,304 B) + sW[64][36] (4,608 B), aliased sC[32][64] (8,192 B)
  threadgroup uint s_tg[3264];

  if (a.M <= 16 && (a.K & 63) == 0) {
    threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
    threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
    threadgroup float* sC = (threadgroup float*)(s_tg + 0);

    simdgroup_float8x8 acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int wn = int(sg) * 16;
    const bool has_m1 = (a.M > 8);
    const int xr = int(tid >> 3u);        // 0..15
    const int xc = int((tid & 7u) << 3u); // 0,8,...,56
    const int wr_base = int(tid >> 2u);   // 0..31 (4 consecutive threads read 1 contiguous 68B row -> 0 shuffles!)
    const int w_sub = int(tid & 3u);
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
        metal_bf16x8_to_f16(*((device const uint4*)(x_bf16_row + k0 + xc)), sX + xr * 68 + xc);
      } else if (x_f32_row != nullptr) {
        const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
        const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
        *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = half4(v0);
        *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = half4(v1);
      } else if (has_m1 || xr < 8) {
        *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = half4(0.0h);
      }

      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col + 12)) = half4(0.0h);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sX + 0 * 68 + ks, 68, ulong2(0, 0), false);
        if (has_m1) simdgroup_load(fa1, sX + 8 * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 68 + ks, 68, ulong2(0, 0), true);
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

  if ((a.K & 63) == 0) {
    // Fast BK=64 4-thread-per-row (2 passes, 0 shuffles!) + +4 bank-conflict pad (13.1 KiB TG -> 2 WGs/core!).
    threadgroup half*  sX = (threadgroup half*)(s_tg + 0);     // 32 x 68 half (4,352 B)
    threadgroup half*  sW = (threadgroup half*)(s_tg + 1088);  // 64 x 68 half (8,704 B)
    const int xr0 = int(tid >> 3u);        // 0..15 (2 passes -> 32 rows)
    const int xc  = int((tid & 7u) << 3u); // 0,8,...,56
    const int wr_base = int(tid >> 2u);    // 0..31 (4 consecutive threads read 1 contiguous 68B row!)
    const int w_sub = int(tid & 3u);
    const int w_bo = w_sub >> 1;
    const int w_c  = (w_sub & 1) << 4;
    const int w_col = w_sub << 4;
    const int gm0 = tile_m + xr0;
    const int gm1 = tile_m + xr0 + 16;
    device const float*  xf0 = (a.x_is_bf16 == 0 && gm0 < a.M) ? (((device const float*)a.X_ptr)  + ulong(gm0) * ulong(a.K)) : nullptr;
    device const float*  xf1 = (a.x_is_bf16 == 0 && gm1 < a.M) ? (((device const float*)a.X_ptr)  + ulong(gm1) * ulong(a.K)) : nullptr;
    device const ushort* xb0 = (a.x_is_bf16 != 0 && gm0 < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm0) * ulong(a.K)) : nullptr;
    device const ushort* xb1 = (a.x_is_bf16 != 0 && gm1 < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm1) * ulong(a.K)) : nullptr;
    device const uchar* w_row0 = (tile_n + wr_base < slab_n) ? (W_q8 + ulong(tile_n + wr_base) * row_bytes) : nullptr;
    device const uchar* w_row1 = (tile_n + wr_base + 32 < slab_n) ? (W_q8 + ulong(tile_n + wr_base + 32) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; b += 2) {
      const int k0 = b << 5;
      if (xb0 != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(xb0 + k0 + xc)), sX + xr0 * 68 + xc);
      } else if (xf0 != nullptr) {
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 0)) = half4(*((device const float4*)(xf0 + k0 + xc)));
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 4)) = half4(*((device const float4*)(xf0 + k0 + xc + 4)));
      } else {
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 4)) = half4(0.0h);
      }
      if (xb1 != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(xb1 + k0 + xc)), sX + (xr0 + 16) * 68 + xc);
      } else if (xf1 != nullptr) {
        *((threadgroup half4*)(sX + (xr0 + 16) * 68 + xc + 0)) = half4(*((device const float4*)(xf1 + k0 + xc)));
        *((threadgroup half4*)(sX + (xr0 + 16) * 68 + xc + 4)) = half4(*((device const float4*)(xf1 + k0 + xc + 4)));
      } else {
        *((threadgroup half4*)(sX + (xr0 + 16) * 68 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + (xr0 + 16) * 68 + xc + 4)) = half4(0.0h);
      }
      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col + 12)) = half4(0.0h);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 68 + ks, 68, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    threadgroup half* sX = (threadgroup half*)(s_tg + 0);    // 32 x 36 half (2,304 B)
    threadgroup half* sW = (threadgroup half*)(s_tg + 576);  // 64 x 36 half (4,608 B)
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
        metal_bf16x8_to_f16(*((device const uint4*)(x_bf16_row + k0 + xc)), sX + xr * 36 + xc);
      } else if (x_f32_row != nullptr) {
        const float4 v0 = *((device const float4*)(x_f32_row + k0 + xc));
        const float4 v1 = *((device const float4*)(x_f32_row + k0 + xc + 4));
        *((threadgroup half4*)(sX + xr * 36 + xc + 0)) = half4(v0);
        *((threadgroup half4*)(sX + xr * 36 + xc + 4)) = half4(v1);
      } else {
        *((threadgroup half4*)(sX + xr * 36 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + xr * 36 + xc + 4)) = half4(0.0h);
      }

      if (w_row_ptr != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row_ptr + ulong(b) * kMetalQ8_0BlockBytes, wc, sW + wr * 36 + wc);
      } else {
        *((threadgroup half4*)(sW + wr * 36 + wc +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float* sC = (threadgroup float*)(s_tg + 0); // 32 x 64 float (8,192 B, aliased!)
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

// Zero-spill 64x64 8-SG (256-thread) Single-Pass 4-Thread/Row Q8_0 Fused6 Prefill GEMM!
//   - 8 SGs arranged 4 (M) x 2 (N) -> each SG owns 16x32 = EXACTLY 8 simdgroup_float8x8 accs (ZERO SPILL!)
//   - BK=32: ALL 256 threads load BOTH sX[64][36] (4.5 KiB) AND sW[64][36] (4.5 KiB) in ONE single parallel pass!
//   - Total 9,216 B (9.0 KiB <= 10.6 KiB -> 3 WGs/core!), bank-conflict-free +4 stride, 2-half aliased epilogue!
//   - Grid: (slabs.off[n_slabs], ceil(M / 64), 1), Block: (256, 1, 1), exact MetalQ8WmmaFused6Args ABI!
kernel void k_metal_q8_0_wmma64_fused6(
    constant MetalQ8WmmaFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_tile = int(tgid.x);
  const int tile_m = int(tgid.y) * 64;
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

  // Bank-conflict-free 17,408 B (+4 half padded!) aliased TG pool:
  //   - (K&63)==0 : sX[64][68] (8,704 B) + sW[64][68] (8,704 B), 1-pass 256-thr W load (half barriers!)
  //   - Fallback  : sX[64][36] (4,608 B) + sW[64][36] (4,608 B), 1-pass 256-thr X & W load
  //   - Epilogue  : reused as sC[32][64] (8,192 B) in 2-half epilogue!
  threadgroup uint s_tg[4352];

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const int wm = int(sg >> 1u) * 16;  // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;   // 0, 32

  if ((a.K & 63) == 0) {
    threadgroup half* sX = (threadgroup half*)(s_tg + 0);     // 64 x 68 half (8,704 B)
    threadgroup half* sW = (threadgroup half*)(s_tg + 2176);  // 64 x 68 half (8,704 B)
    const int xr0 = int(tid >> 3u);        // 0..31 (2 passes -> 64 rows!)
    const int xc  = int((tid & 7u) << 3u); // 0,8,...,56
    const int wr  = int(tid >> 2u);        // 0..63 (ALL 64 rows in 1 single parallel pass!)
    const int w_sub = int(tid & 3u);       // 0..3 (4 consecutive threads read 1 contiguous 68B row!)
    const int w_bo  = w_sub >> 1;
    const int w_c   = (w_sub & 1) << 4;
    const int w_col = w_sub << 4;
    const int gm0 = tile_m + xr0;
    const int gm1 = tile_m + xr0 + 32;
    device const float*  xf0 = (a.x_is_bf16 == 0 && gm0 < a.M) ? (((device const float*)a.X_ptr)  + ulong(gm0) * ulong(a.K)) : nullptr;
    device const float*  xf1 = (a.x_is_bf16 == 0 && gm1 < a.M) ? (((device const float*)a.X_ptr)  + ulong(gm1) * ulong(a.K)) : nullptr;
    device const ushort* xb0 = (a.x_is_bf16 != 0 && gm0 < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm0) * ulong(a.K)) : nullptr;
    device const ushort* xb1 = (a.x_is_bf16 != 0 && gm1 < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm1) * ulong(a.K)) : nullptr;
    device const uchar* w_row = (tile_n + wr < slab_n) ? (W_q8 + ulong(tile_n + wr) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; b += 2) {
      const int k0 = b << 5;
      if (xb0 != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(xb0 + k0 + xc)), sX + xr0 * 68 + xc);
      } else if (xf0 != nullptr) {
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 0)) = half4(*((device const float4*)(xf0 + k0 + xc)));
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 4)) = half4(*((device const float4*)(xf0 + k0 + xc + 4)));
      } else {
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + xr0 * 68 + xc + 4)) = half4(0.0h);
      }
      if (xb1 != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(xb1 + k0 + xc)), sX + (xr0 + 32) * 68 + xc);
      } else if (xf1 != nullptr) {
        *((threadgroup half4*)(sX + (xr0 + 32) * 68 + xc + 0)) = half4(*((device const float4*)(xf1 + k0 + xc)));
        *((threadgroup half4*)(sX + (xr0 + 32) * 68 + xc + 4)) = half4(*((device const float4*)(xf1 + k0 + xc + 4)));
      } else {
        *((threadgroup half4*)(sX + (xr0 + 32) * 68 + xc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + (xr0 + 32) * 68 + xc + 4)) = half4(0.0h);
      }

      if (w_row != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + wr * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 68 + w_col + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 68 + ks, 68, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    threadgroup half* sX = (threadgroup half*)(s_tg + 0);     // 64 x 36 half (4,608 B)
    threadgroup half* sW = (threadgroup half*)(s_tg + 1152);  // 64 x 36 half (4,608 B)
    const int row_ld = int(tid >> 2u);
    const int col_ld = int((tid & 3u) << 3u);
    const int gm_ld = tile_m + row_ld;
    const int gn_ld = tile_n + row_ld;
    device const float*  xf = (a.x_is_bf16 == 0 && gm_ld < a.M) ? (((device const float*)a.X_ptr)  + ulong(gm_ld) * ulong(a.K)) : nullptr;
    device const ushort* xb = (a.x_is_bf16 != 0 && gm_ld < a.M) ? (((device const ushort*)a.X_ptr) + ulong(gm_ld) * ulong(a.K)) : nullptr;
    device const uchar* w_row_ptr = (gn_ld < slab_n) ? (W_q8 + ulong(gn_ld) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; ++b) {
      const int k0 = b << 5;
      if (xb != nullptr) {
        metal_bf16x8_to_f16(*((device const uint4*)(xb + k0 + col_ld)), sX + row_ld * 36 + col_ld);
      } else if (xf != nullptr) {
        *((threadgroup half4*)(sX + row_ld * 36 + col_ld + 0)) = half4(*((device const float4*)(xf + k0 + col_ld)));
        *((threadgroup half4*)(sX + row_ld * 36 + col_ld + 4)) = half4(*((device const float4*)(xf + k0 + col_ld + 4)));
      } else {
        *((threadgroup half4*)(sX + row_ld * 36 + col_ld + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + row_ld * 36 + col_ld + 4)) = half4(0.0h);
      }
      if (w_row_ptr != nullptr) {
        metal_q8_0_dequant8_to_f16(w_row_ptr + ulong(b) * kMetalQ8_0BlockBytes, col_ld, sW + row_ld * 36 + col_ld);
      } else {
        *((threadgroup half4*)(sW + row_ld * 36 + col_ld + 0)) = half4(0.0h);
        *((threadgroup half4*)(sW + row_ld * 36 + col_ld + 4)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float* sC = (threadgroup float*)(s_tg + 0);
  const int my_half = int(sg >> 2u);
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    if (tile_m + half_idx * 32 >= a.M) break;
    if (my_half == half_idx) {
      const int local_wm = wm - half_idx * 32;
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[im][in], sC + (local_wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 32 * 64; idx += 256) {
      const int lr = idx >> 6;
      const int lc = idx & 63;
      const int gm = tile_m + half_idx * 32 + lr;
      const int gn = tile_n + lc;
      if (gm < a.M && gn < slab_n) {
        const float bv = has_bias ? a.single_bias[gn] : 0.0f;
        Y_dst[ulong(gm) * ulong(slab_n) + ulong(gn)] = sC[idx] + bv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

template <int kM>
inline void metal_w_o_q8_sconv_decode_mr_impl(
    constant MetalWoQ8SconvDecodeArgs& a,
    threadgroup float* sAcc_sg,
    uint3 tgid,
    uint  lane,
    uint  sg) {
  const int c = int(tgid.x) * 4 + int(sg);
  if (c >= a.D || a.M <= 0) return;

  const int nblk = a.q_dim >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  device const uchar* w_row = a.W_q8 + ulong(c) * row_bytes;

  for (int m0 = 0; m0 < a.M && m0 < 16; m0 += kM) {
    const int lim = min(kM, min(16, a.M) - m0);
    float acc[kM];
    metal_q8_0_row_dot_km<kM>(w_row, a.X + ulong(m0) * ulong(a.q_dim), a.q_dim, nblk, lim, lane, acc);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m < lim) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) sAcc_sg[m0 + m] = v;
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
      const float xc = sAcc_sg[row];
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

kernel void k_metal_w_o_q8_sconv_decode_mr4(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sAcc[4][16];
  metal_w_o_q8_sconv_decode_mr_impl<4>(a, sAcc[sg], tgid, lane, sg);
}

kernel void k_metal_w_o_q8_sconv_decode_mr6(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sAcc[4][16];
  metal_w_o_q8_sconv_decode_mr_impl<6>(a, sAcc[sg], tgid, lane, sg);
}

kernel void k_metal_w_o_q8_sconv_decode_mr8(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sAcc[4][16];
  metal_w_o_q8_sconv_decode_mr_impl<8>(a, sAcc[sg], tgid, lane, sg);
}

// Fused Q8_0 W_o + ShortConv4 + Residual Decode (Zero-spill 6.5 KiB TG -> 4 WGs/core!, 2 accs/SG).
// Uses exact MetalWoQ8SconvDecodeArgs ABI!
// Grid: (ceil(D / 32), 1, 1), Block: (128, 1, 1)
kernel void k_metal_w_o_q8_wmma_sconv_decode(
    constant MetalWoQ8SconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 32;
  if (tile_n >= a.D || a.M <= 0) return;

  const int nblk = a.q_dim >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;

  // Single-pass 4-thread/row BK=64 + bank-conflict-free +4 stride (6,528 B TG -> 4 WGs/core!, only 2 accs/SG!)
  threadgroup uint s_tg[1632]; // 6,528 B: sX[16][68] (2,176 B) + sW[32][68] (4,352 B), aliased sC[16][32] (2,048 B)
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int wn = int(sg) * 8;
  const bool has_m1 = (a.M > 8);
  const int xr = int(tid >> 3u);        // 0..15
  const int xc = int((tid & 7u) << 3u); // 0,8,...,56
  const int wr = int(tid >> 2u);        // 0..31 (ALL 32 rows in 1 single parallel pass, 0 shuffles!)
  const int w_sub = int(tid & 3u);
  const int w_bo = w_sub >> 1;
  const int w_c  = (w_sub & 1) << 4;
  const int w_col = w_sub << 4;

  device const float* x_row = (xr < a.M) ? (a.X + ulong(xr) * ulong(a.q_dim)) : nullptr;
  device const uchar* w_row = (tile_n + wr < a.D) ? (a.W_q8 + ulong(tile_n + wr) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; b += 2) {
    const int k0 = b << 5;
    if (x_row != nullptr) {
      const float4 v0 = *((device const float4*)(x_row + k0 + xc));
      const float4 v1 = *((device const float4*)(x_row + k0 + xc + 4));
      *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = half4(v0);
      *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = half4(v1);
    } else if (has_m1 || xr < 8) {
      *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = half4(0.0h);
      *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = half4(0.0h);
    }
    if (w_row != nullptr) {
      metal_q8_0_dequant16_to_f16(w_row + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr * 68 + w_col);
    } else {
      *((threadgroup half4*)(sW + wr * 68 + w_col +  0)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col +  4)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col +  8)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 68 + w_col + 12)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb;
      simdgroup_load(fa0, sX + 0 * 68 + ks, 68, ulong2(0, 0), false);
      if (has_m1) simdgroup_load(fa1, sX + 8 * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb, sW + wn * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa0, fb, acc0);
      if (has_m1) simdgroup_multiply_accumulate(acc1, fa1, fb, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC + 0 * 32 + wn, 32, ulong2(0, 0), false);
  if (has_m1) simdgroup_store(acc1, sC + 8 * 32 + wn, 32, ulong2(0, 0), false);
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
      const float xc_val = sC[row * 32 + int(tid)];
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
    if (a.M == 2) {
      float a0, a1;
      metal_bf16_row_dot_m2(w_v4, a.X, a.X + ulong(a.K), k8_total, lane, a0, a1);
      const float v0 = simd_sum(a0);
      const float v1 = simd_sum(a1);
      if (lane == 0u) {
        y_dst[local_n] = v0 + bias_v;
        y_dst[ulong(slab_n) + ulong(local_n)] = v1 + bias_v;
      }
      return;
    }
    for (int m0 = 0; m0 < a.M; m0 += 8) {
      const int lim = min(8, a.M - m0);
      device const float* x0 = a.X + ulong(m0) * ulong(a.K);
      if (lim == 1) {
        const float v0 = simd_sum(metal_bf16_row_dot_m1(w_v4, x0, k8_total, lane));
        if (lane == 0u) y_dst[ulong(m0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
      } else if (lim == 2) {
        float a0, a1;
        metal_bf16_row_dot_m2(w_v4, x0, x0 + ulong(a.K), k8_total, lane, a0, a1);
        const float v0 = simd_sum(a0);
        const float v1 = simd_sum(a1);
        if (lane == 0u) {
          y_dst[ulong(m0 + 0) * ulong(slab_n) + ulong(local_n)] = v0 + bias_v;
          y_dst[ulong(m0 + 1) * ulong(slab_n) + ulong(local_n)] = v1 + bias_v;
        }
      } else if (lim <= 4) {
        float acc[4];
        metal_bf16_row_dot_km<4>(w_v4, x0, a.K, k8_total, lim, lane, acc);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const float vm = simd_sum(acc[m]);
          if (lane == 0u && m < lim) y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = vm + bias_v;
        }
      } else if (lim <= 6) {
        float acc[6];
        metal_bf16_row_dot_km<6>(w_v4, x0, a.K, k8_total, lim, lane, acc);
#pragma unroll
        for (int m = 0; m < 6; ++m) {
          const float vm = simd_sum(acc[m]);
          if (lane == 0u && m < lim) y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = vm + bias_v;
        }
      } else {
        float acc[8];
        metal_bf16_row_dot_km<8>(w_v4, x0, a.K, k8_total, lim, lane, acc);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const float vm = simd_sum(acc[m]);
          if (lane == 0u && m < lim) y_dst[ulong(m0 + m) * ulong(slab_n) + ulong(local_n)] = vm + bias_v;
        }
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

// Fused BF16 LoRA Up-Projection + In-Place Residual Add across up to 6 slabs (Y[si] += B[si] @ Z[si])!
// Eliminates d_tmp round-trip and vec_add_f32 across all SoloSpec draft projections in ONE dispatch.
// Requires 1 <= M <= 16, 8 <= rank <= 64, (rank & 7) == 0.
// Grid: (slabs.off[n_slabs], 1, 1) where slabs.off counts 128-row tiles per slab, Block: (128, 1, 1)
struct MetalBf16LoraUpAddFused6Args {
  MetalFusedBf16Slabs6 slabs;
  device const float*  Z_all;
  int                  M;
  int                  rank;
  int                  n_slabs;
};

template <int kM>
inline void metal_bf16_lora_up_add_km(
    device const uint4* b_v4,
    threadgroup const float* sZ,
    device float* y_dst,
    int slab_n,
    int local_n,
    int rank,
    int M_actual) {
  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;
  const int r8 = rank >> 3;
  for (int k8 = 0; k8 < r8; ++k8) {
    const uint4 wq = b_v4[k8];
    const float4 w0 = float4(
        bf16_to_f32(ushort(wq.x & 0xffffu)), bf16_to_f32(ushort(wq.x >> 16u)),
        bf16_to_f32(ushort(wq.y & 0xffffu)), bf16_to_f32(ushort(wq.y >> 16u)));
    const float4 w1 = float4(
        bf16_to_f32(ushort(wq.z & 0xffffu)), bf16_to_f32(ushort(wq.z >> 16u)),
        bf16_to_f32(ushort(wq.w & 0xffffu)), bf16_to_f32(ushort(wq.w >> 16u)));
    const int c = k8 << 3;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m < M_actual) {
        threadgroup const float* zm = sZ + m * rank + c;
        acc[m] = fma(w0.x, zm[0], fma(w0.y, zm[1], fma(w0.z, zm[2], fma(w0.w, zm[3], acc[m]))));
        acc[m] = fma(w1.x, zm[4], fma(w1.y, zm[5], fma(w1.z, zm[6], fma(w1.w, zm[7], acc[m]))));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    if (m < M_actual) {
      y_dst[ulong(m) * ulong(slab_n) + ulong(local_n)] += acc[m];
    }
  }
}

kernel void k_metal_bf16_lora_up_add_fused6(
    constant MetalBf16LoraUpAddFused6Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int g_tile = int(tgid.x);
  if (g_tile >= a.slabs.off[a.n_slabs] || a.M <= 0 || a.rank <= 0) return;

  int si = 0;
  for (int s = 0; s < 6; ++s) {
    if (s < a.n_slabs && g_tile >= a.slabs.off[s]) si = s;
  }
  const int local_n = (g_tile - a.slabs.off[si]) * 128 + int(tid);
  const int slab_n = a.slabs.n[si];

  // Stage 8-row Z[si] tiles (8 x 64 float = 2 KiB -> 4 WGs/core!) to support arbitrary M with zero spill.
  threadgroup float sZ[8 * 64];
  const ulong z_slab_off = ulong(si) * ulong(a.M) * ulong(a.rank);
  device const uint4* b_v4 = (local_n < slab_n)
      ? (device const uint4*)(a.slabs.w[si] + ulong(local_n) * ulong(a.rank))
      : nullptr;
  device float* y_base = a.slabs.y[si];

  for (int m0 = 0; m0 < a.M; m0 += 8) {
    const int lim = min(8, a.M - m0);
    const int z_elems = lim * a.rank;
    device const float* z_src = a.Z_all + z_slab_off + ulong(m0) * ulong(a.rank);
    for (int i = int(tid); i < z_elems; i += 128) {
      sZ[i] = z_src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b_v4 != nullptr) {
      device float* y_dst = y_base + ulong(m0) * ulong(slab_n);
      if (lim <= 4) {
        metal_bf16_lora_up_add_km<4>(b_v4, sZ, y_dst, slab_n, local_n, a.rank, lim);
      } else if (lim <= 6) {
        metal_bf16_lora_up_add_km<6>(b_v4, sZ, y_dst, slab_n, local_n, a.rank, lim);
      } else {
        metal_bf16_lora_up_add_km<8>(b_v4, sZ, y_dst, slab_n, local_n, a.rank, lim);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Hardware simdgroup_half8x8 Q8_0 Unembed + Softcap (13 KiB aliased TG, coalesced 17-uint BK=64!).
// Grid: (ceil(vocab_unpadded / 64), ceil(n_logit_rows / 32), 1), Block: (128, 1, 1)
kernel void k_metal_unembed_softcap_q8_0_wmma(
    constant MetalUnembedSoftcapQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_v = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 32;
  if (tile_v >= a.vocab_unpadded || tile_m >= a.n_logit_rows) return;

  const int nblk = a.hidden >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

  threadgroup uint s_tg[3264];

  if (a.n_logit_rows <= 16 && (a.hidden & 63) == 0) {
    threadgroup half*  sH = (threadgroup half*)(s_tg + 0);
    threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
    threadgroup float* sC = (threadgroup float*)(s_tg + 0);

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
        *((threadgroup half4*)(sH + hr * 68 + hc + 0)) = half4(v0);
        *((threadgroup half4*)(sH + hr * 68 + hc + 4)) = half4(v1);
      } else {
        *((threadgroup half4*)(sH + hr * 68 + hc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sH + hr * 68 + hc + 4)) = half4(0.0h);
      }
      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col + 12)) = half4(0.0h);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sH + 0 * 68 + ks, 68, ulong2(0, 0), false);
        if (has_m1) simdgroup_load(fa1, sH + 8 * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 68 + ks, 68, ulong2(0, 0), true);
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

  if ((a.hidden & 63) == 0) {
    threadgroup half* sH = (threadgroup half*)(s_tg + 0);     // 32 x 68 half (4,352 B)
    threadgroup half* sW = (threadgroup half*)(s_tg + 1088);  // 64 x 68 half (8,704 B)
    const int hr0 = int(tid >> 3u);        // 0..15
    const int hc  = int((tid & 7u) << 3u); // 0,8,...,56
    const int wr_base = int(tid >> 2u);
    const int w_sub = int(tid & 3u);
    const int w_bo = w_sub >> 1;
    const int w_c  = (w_sub & 1) << 4;
    const int w_col = w_sub << 4;
    device const float* h0 = (tile_m + hr0 < a.n_logit_rows) ? (a.h_norm + ulong(tile_m + hr0) * ulong(a.hidden)) : nullptr;
    device const float* h1 = (tile_m + hr0 + 16 < a.n_logit_rows) ? (a.h_norm + ulong(tile_m + hr0 + 16) * ulong(a.hidden)) : nullptr;
    device const uchar* w_row0 = (tile_v + wr_base < a.vocab_unpadded) ? (a.w_out_q8 + ulong(tile_v + wr_base) * row_bytes) : nullptr;
    device const uchar* w_row1 = (tile_v + wr_base + 32 < a.vocab_unpadded) ? (a.w_out_q8 + ulong(tile_v + wr_base + 32) * row_bytes) : nullptr;

    for (int b = 0; b < nblk; b += 2) {
      const int k0 = b << 5;
      if (h0 != nullptr) {
        *((threadgroup half4*)(sH + hr0 * 68 + hc + 0)) = half4(*((device const float4*)(h0 + k0 + hc)));
        *((threadgroup half4*)(sH + hr0 * 68 + hc + 4)) = half4(*((device const float4*)(h0 + k0 + hc + 4)));
      } else {
        *((threadgroup half4*)(sH + hr0 * 68 + hc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sH + hr0 * 68 + hc + 4)) = half4(0.0h);
      }
      if (h1 != nullptr) {
        *((threadgroup half4*)(sH + (hr0 + 16) * 68 + hc + 0)) = half4(*((device const float4*)(h1 + k0 + hc)));
        *((threadgroup half4*)(sH + (hr0 + 16) * 68 + hc + 4)) = half4(*((device const float4*)(h1 + k0 + hc + 4)));
      } else {
        *((threadgroup half4*)(sH + (hr0 + 16) * 68 + hc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sH + (hr0 + 16) * 68 + hc + 4)) = half4(0.0h);
      }
      if (w_row0 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row0 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + wr_base * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr_base * 68 + w_col + 12)) = half4(0.0h);
      }
      if (w_row1 != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row1 + ulong(b + w_bo) * kMetalQ8_0BlockBytes, w_c, sW + (wr_base + 32) * 68 + w_col);
      } else {
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + (wr_base + 32) * 68 + w_col + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sH + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fa1, sH + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 68 + ks, 68, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    threadgroup half* sH = (threadgroup half*)(s_tg + 0);
    threadgroup half* sW = (threadgroup half*)(s_tg + 576);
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
        *((threadgroup half4*)(sH + hr * 36 + hc + 0)) = half4(v0);
        *((threadgroup half4*)(sH + hr * 36 + hc + 4)) = half4(v1);
      } else {
        *((threadgroup half4*)(sH + hr * 36 + hc + 0)) = half4(0.0h);
        *((threadgroup half4*)(sH + hr * 36 + hc + 4)) = half4(0.0h);
      }
      if (w_row != nullptr) {
        metal_q8_0_dequant16_to_f16(w_row + ulong(b) * kMetalQ8_0BlockBytes, wc, sW + wr * 36 + wc);
      } else {
        *((threadgroup half4*)(sW + wr * 36 + wc +  0)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc +  4)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc +  8)) = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wc + 12)) = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sH + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sH + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float* sC = (threadgroup float*)(s_tg + 0);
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
