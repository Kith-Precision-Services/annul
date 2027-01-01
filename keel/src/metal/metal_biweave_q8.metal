// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1/4.1 Compute Kernels for Biweave Lean Q8_0.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// Provides zero-warning tiled hardware simdgroup_matrix Q8_0 & F32 GEMM kernels with
// fused bias / GELU / residual epilogues, exact two-pass FP32 LayerNorm, 2D axial RoPE,
// online-softmax segmented FlashAttention SDPA, and Vision/Audio/AST helper stages.

// ============================================================================
// 1. Exact GELU Activations & Q8_0 Dequant Helpers
// ============================================================================

inline float bw_gelu_pytorch_tanh(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  const float t = (fabs(inner) > 12.0f) ? copysign(1.0f, inner) : tanh(inner);
  return 0.5f * x * (1.0f + t);
}

// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7).
inline float bw_erf_f32(float x) {
  const float ax = fabs(x);
  if (ax >= 6.0f) return copysign(1.0f, x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      t * (0.254829592f +
           t * (-0.284496736f +
                t * (1.421413741f +
                     t * (-1.453152027f + t * 1.061405429f))));
  return copysign(1.0f - poly * exp(-ax * ax), x);
}

inline float bw_gelu_exact_erf(float x) {
  return 0.5f * x * (1.0f + bw_erf_f32(x * 0.7071067811865475f));
}

// epilogue_flags: bit 0 = bias, bit 1 = gelu_pytorch_tanh, bit 2 = gelu_exact_erf, bit 3 = residual_add
inline float bw_apply_act(float v, uint flags) {
  if ((flags & 2u) != 0u) return bw_gelu_pytorch_tanh(v);
  if ((flags & 4u) != 0u) return bw_gelu_exact_erf(v);
  return v;
}

// Shared 32x64 epilogue store with optional bias, GELU, residual add, and active_n zero-tail clamp.
inline void bw_store_tile_32x64(
    threadgroup const float* sC,
    device const float* bias,
    device float* Y,
    int tile_m,
    int tile_n,
    int M,
    int N,
    uint epilogue_flags,
    int active_n,
    uint tid) {
  const bool add_bias = ((epilogue_flags & 1u) != 0u) && (bias != nullptr);
  const bool res_add = ((epilogue_flags & 8u) != 0u);
  const int n_clamp = (active_n > 0) ? active_n : N;
  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int lr = idx >> 6;
    const int lc = idx & 63;
    const int gm = tile_m + lr;
    const int gn = tile_n + lc;
    if (gm < M && gn < N) {
      const ulong y_off = ulong(gm) * ulong(N) + ulong(gn);
      if (gn >= n_clamp) {
        if (!res_add) Y[y_off] = 0.0f;
      } else {
        float v = sC[idx];
        if (add_bias) v += bias[gn];
        v = bw_apply_act(v, epilogue_flags);
        Y[y_off] = res_add ? (Y[y_off] + v) : v;
      }
    }
  }
}

// Dequantizes 16 elements (half of one 34-byte Q8_0 block) into threadgroup float[16].
// Safe under 2-byte alignment of Q8_0 blocks (34 B stride) with zero FP16 mantissa loss.
inline void bw_q8_0_dequant16_to_f32(
    device const uchar* blk,
    int half_off,
    threadgroup float* dst) {
  const ushort dbits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
  const float sc = f16_to_f32(dbits);
  device const ushort* q2 = (device const ushort*)(blk + 2 + half_off);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const ushort u0 = q2[i * 2 + 0];
    const ushort u1 = q2[i * 2 + 1];
    const float4 fv = float4(float(char(u0 & 0xffu)),
                             float(char(u0 >> 8u)),
                             float(char(u1 & 0xffu)),
                             float(char(u1 >> 8u))) * sc;
    *((threadgroup float4*)(dst + i * 4)) = fv;
  }
}

// ============================================================================
// 2. Tiled Hardware simdgroup_float8x8 Q8_0 GEMM (Exact FP32 Precision)
//    Y[M, N] = act(X[M, K] @ W_q8[N, K]^T + bias[N])  (+ optional residual Y)
//    Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1)
// ============================================================================

struct MetalBwQ8GemmArgs {
  device const float* X;      // [M, K]
  device const uchar* W_q8;   // [N, K] Q8_0 (34 B / 32 elems)
  device const float* bias;   // [N] or nullptr
  device float*       Y;      // [M, N]
  int                 M;
  int                 N;
  int                 K;
  uint                epilogue_flags;
  int                 active_n;  // 0 => full N; >0 => explicitly zero lanes gn >= active_n (Block-134 zero-tail guard)
};

kernel void k_metal_bw_q8_gemm_wmma(
    constant MetalBwQ8GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 32;
  if (tile_n >= a.N || tile_m >= a.M) return;

  const int nblk = a.K >> 5;
  const ulong row_bytes = ulong(nblk) * kMetalQ8_0BlockBytes;

  // 13,824 B (13.5 KiB <= 16 KiB -> high occupancy!) aliased TG pool:
  //   - K-loop  : sX[32][36] (4,608 B) + sW[64][36] (9,216 B)
  //   - Epilogue: sC[32][64] (8,192 B)
  threadgroup float s_tg[3456];
  threadgroup float* sX = s_tg + 0;
  threadgroup float* sW = s_tg + 1152;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wm = int(sg >> 1u) * 16;  // 0, 16
  const int wn = int(sg & 1u) * 32;   // 0, 32

  const int xr = int(tid >> 2u);          // 0..31
  const int xc = int((tid & 3u) << 3u);   // 0, 8, 16, 24
  const int wr = int(tid >> 1u);          // 0..63
  const int w_c = int((tid & 1u) << 4u);  // 0, 16

  device const float* x_row =
      (tile_m + xr < a.M) ? (a.X + ulong(tile_m + xr) * ulong(a.K)) : nullptr;
  device const uchar* w_row =
      (tile_n + wr < a.N) ? (a.W_q8 + ulong(tile_n + wr) * row_bytes) : nullptr;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    if (x_row != nullptr) {
      *((threadgroup float4*)(sX + xr * 36 + xc + 0)) = *((device const float4*)(x_row + k0 + xc + 0));
      *((threadgroup float4*)(sX + xr * 36 + xc + 4)) = *((device const float4*)(x_row + k0 + xc + 4));
    } else {
      *((threadgroup float4*)(sX + xr * 36 + xc + 0)) = float4(0.0f);
      *((threadgroup float4*)(sX + xr * 36 + xc + 4)) = float4(0.0f);
    }
    if (w_row != nullptr) {
      bw_q8_0_dequant16_to_f32(w_row + ulong(b) * kMetalQ8_0BlockBytes,
                               w_c, sW + wr * 36 + w_c);
    } else {
      *((threadgroup float4*)(sW + wr * 36 + w_c + 0)) = float4(0.0f);
      *((threadgroup float4*)(sW + wr * 36 + w_c + 4)) = float4(0.0f);
      *((threadgroup float4*)(sW + wr * 36 + w_c + 8)) = float4(0.0f);
      *((threadgroup float4*)(sW + wr * 36 + w_c + 12)) = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_float8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* sC = s_tg;
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + (wn + in * 8), 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bw_store_tile_32x64(sC, a.bias, a.Y, tile_m, tile_n, a.M, a.N, a.epilogue_flags, a.active_n, tid);
}

// ============================================================================
// 3. Tiled Hardware simdgroup_float8x8 F32 GEMM (Patch Embed, Conv2d, Classifier)
//    Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1)
// ============================================================================

struct MetalBwF32GemmArgs {
  device const float* X;      // [M, K]
  device const float* W;      // [N, K]
  device const float* bias;   // [N] or nullptr
  device float*       Y;      // [M, N]
  int                 M;
  int                 N;
  int                 K;
  uint                epilogue_flags;
};

kernel void k_metal_bw_f32_gemm_wmma(
    constant MetalBwF32GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 32;
  if (tile_n >= a.N || tile_m >= a.M) return;

  // sX[32][20] (2,560 B) + sW[64][20] (5,120 B) = 7,680 B; aliased sC[32][64] (8,192 B)
  threadgroup float s_tg[2048];
  threadgroup float* sX = s_tg + 0;
  threadgroup float* sW = s_tg + 640;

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
  const int xc = int((tid & 3u) << 2u); // 0, 4, 8, 12
  const int wr0 = int(tid >> 1u);       // 0..63
  const int wc = int((tid & 1u) << 3u); // 0, 8

  device const float* x_row =
      (tile_m + xr < a.M) ? (a.X + ulong(tile_m + xr) * ulong(a.K)) : nullptr;
  device const float* w_row =
      (tile_n + wr0 < a.N) ? (a.W + ulong(tile_n + wr0) * ulong(a.K)) : nullptr;

  for (int k0 = 0; k0 < a.K; k0 += 16) {
    if (x_row != nullptr && k0 + xc + 4 <= a.K) {
      *((threadgroup float4*)(sX + xr * 20 + xc)) = *((device const float4*)(x_row + k0 + xc));
    } else {
      for (int j = 0; j < 4; ++j) {
        const int gk = k0 + xc + j;
        sX[xr * 20 + xc + j] = (x_row != nullptr && gk < a.K) ? x_row[gk] : 0.0f;
      }
    }
    if (w_row != nullptr && k0 + wc + 8 <= a.K) {
      *((threadgroup float4*)(sW + wr0 * 20 + wc + 0)) = *((device const float4*)(w_row + k0 + wc + 0));
      *((threadgroup float4*)(sW + wr0 * 20 + wc + 4)) = *((device const float4*)(w_row + k0 + wc + 4));
    } else {
      for (int j = 0; j < 8; ++j) {
        const int gk = k0 + wc + j;
        sW[wr0 * 20 + wc + j] = (w_row != nullptr && gk < a.K) ? w_row[gk] : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 20 + ks, 20, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 20 + ks, 20, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 20 + ks, 20, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* sC = s_tg;
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + (wn + in * 8), 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bw_store_tile_32x64(sC, a.bias, a.Y, tile_m, tile_n, a.M, a.N, a.epilogue_flags, 0, tid);
}

// ============================================================================
// 4. Exact Two-Pass FP32 LayerNorm
//    Grid: (rows, 1, 1), Block: (256, 1, 1)
// ============================================================================

struct MetalBwLayerNormArgs {
  device const float* X;
  device const float* W;
  device const float* B;
  device float*       Y;
  int                 rows;
  int                 dim;
  float               eps;
};

kernel void k_metal_bw_layernorm_f32(
    constant MetalBwLayerNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.rows) return;

  device const float* xr = a.X + ulong(r) * ulong(a.dim);
  device float* yr = a.Y + ulong(r) * ulong(a.dim);
  threadgroup float smem[8];

  float sum = 0.0f;
  for (int c = int(tid); c < a.dim; c += 256) {
    sum += xr[c];
  }
  const float mean = metal_tg_sum256(sum, smem, lane, sg) / float(a.dim);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float var_sum = 0.0f;
  for (int c = int(tid); c < a.dim; c += 256) {
    const float d = xr[c] - mean;
    var_sum = fma(d, d, var_sum);
  }
  const float var = metal_tg_sum256(var_sum, smem, lane, sg) / float(a.dim);
  const float inv_std = rsqrt(var + a.eps);

  for (int c = int(tid); c < a.dim; c += 256) {
    yr[c] = (xr[c] - mean) * inv_std * a.W[c] + a.B[c];
  }
}

// ============================================================================
// 5. Qwen4 ViT Helpers: 3D BF16 Patch Embed, Bilinear PosEmbed Add, 2D RoPE
// ============================================================================

struct MetalBwBf16LinearArgs {
  device const float*  X;
  device const ushort* W_bf16;
  device const float*  bias;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
};

// Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1)
kernel void k_metal_bw_bf16_linear_f32(
    constant MetalBwBf16LinearArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (n >= a.N || m >= a.M) return;

  device const float* xr = a.X + ulong(m) * ulong(a.K);
  device const ushort* wr = a.W_bf16 + ulong(n) * ulong(a.K);
  float acc = 0.0f;
  for (int k = int(lane); k < a.K; k += 32) {
    acc = fma(xr[k], bf16_to_f32(wr[k]), acc);
  }
  const float tot = simd_sum(acc);
  if (lane == 0u) {
    const float bv = (a.bias != nullptr) ? a.bias[n] : 0.0f;
    a.Y[ulong(m) * ulong(a.N) + ulong(n)] = tot + bv;
  }
}

struct MetalBwAddPosEmbedBilinearArgs {
  device float*        hidden;      // [S, D]
  device const ushort* pos_embed;   // [num_pos, D] BF16
  device const int*    pos_idx;     // [S, 4]
  device const float*  pos_w;       // [S, 4]
  int                  S;
  int                  D;
};

// Grid: (ceil(D / 256), S, 1), Block: (256, 1, 1)
kernel void k_metal_bw_add_pos_embed_bilinear_bf16(
    constant MetalBwAddPosEmbedBilinearArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int s = int(tgid.y);
  if (c >= a.D || s >= a.S) return;

  float acc = a.hidden[ulong(s) * ulong(a.D) + ulong(c)];
#pragma unroll
  for (int corner = 0; corner < 4; ++corner) {
    const int idx = a.pos_idx[s * 4 + corner];
    const float w = a.pos_w[s * 4 + corner];
    acc = fma(w, bf16_to_f32(a.pos_embed[ulong(idx) * ulong(a.D) + ulong(c)]), acc);
  }
  a.hidden[ulong(s) * ulong(a.D) + ulong(c)] = acc;
}

struct MetalBwRope2dArgs {
  device float*       Q;      // [S, H * HD]
  device float*       K;      // [S, H * HD]
  device const float* cos_t;  // [S, HD]
  device const float* sin_t;  // [S, HD]
  int                 S;
  int                 H;
  int                 HD;
};

// Grid: (S, H, 2), Block: (64, 1, 1) — handles rotate_half for HD <= 128 in one dispatch.
kernel void k_metal_bw_rope_2d_f32(
    constant MetalBwRope2dArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int s = int(tgid.x);
  const int h = int(tgid.y);
  const int half_hd = a.HD >> 1;
  const int d = int(tid);
  if (s >= a.S || h >= a.H || d >= half_hd) return;

  const ulong D = ulong(a.H) * ulong(a.HD);
  device float* base = ((tgid.z == 0u) ? a.Q : a.K) + ulong(s) * D + ulong(h) * ulong(a.HD);
  device const float* cs = a.cos_t + ulong(s) * ulong(a.HD);
  device const float* sn = a.sin_t + ulong(s) * ulong(a.HD);

  const float x1 = base[d];
  const float x2 = base[d + half_hd];
  base[d] = x1 * cs[d] - x2 * sn[d];
  base[d + half_hd] = x2 * cs[d + half_hd] + x1 * sn[d + half_hd];
}

// ============================================================================
// 6. Hardware simdgroup_float8x8 FlashAttention-2 Segmented Bidirectional SDPA
//    Tile BQ=32 (4 SGs x 8 rows) x BKV=32, supports arbitrary HD <= 80
//    (Qwen4 ViT HD=72, AuT HD=64, AST HD=64) and arbitrary cu_seqlens segments.
//    Grid: (ceil(S / 32), H, 1), Block: (128, 1, 1)
// ============================================================================

struct MetalBwSdpaArgs {
  device const float* Q;          // [S, H * HD]
  device const float* K;          // [S, H * HD]
  device const float* V;          // [S, H * HD]
  device const int*   cu_seqlens; // [num_segs + 1]
  device float*       O;          // [S, H * HD]
  int                 S;
  int                 H;
  int                 HD;
  int                 num_segs;
  float               scale;
};

kernel void k_metal_bw_sdpa_segmented_f32(
    constant MetalBwSdpaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int q_tile = int(tgid.x) * 32;
  const int h = int(tgid.y);
  if (q_tile >= a.S || h >= a.H) return;

  const int D = a.H * a.HD;
  const int h_off = h * a.HD;
  const int hd_tiles = (a.HD + 7) >> 3;  // <= 10 for HD <= 80
  const int wm = int(sg) * 8;            // 0, 8, 16, 24

  // 25.25 KiB threadgroup memory (<= 32 KiB)
  threadgroup float sQ[32][80];     // 10,240 B (loaded once; reused for O epilogue)
  threadgroup float sKV[32][80];    // 10,240 B (K tile, then V tile)
  threadgroup float sP[32][32];     //  4,096 B (S = Q@K^T -> softmax P)
  threadgroup float sDiag[4][64];   //  1,024 B (per-SG 8x8 diagonal rescale)
  threadgroup int   sSeg0[32];
  threadgroup int   sSeg1[32];
  threadgroup int   tg_range[2];

  // Zero diagonal scratch once (only diagonal entries are mutated per tile).
  sDiag[tid >> 5u][tid & 31u] = 0.0f;
  sDiag[tid >> 5u][(tid & 31u) + 32u] = 0.0f;

  // Resolve exact segment bounds for each of the 32 query rows in this TG.
  if (tid < 32u) {
    const int q_idx = q_tile + int(tid);
    int r0 = a.S;
    int r1 = 0;
    if (q_idx < a.S) {
      for (int seg = 0; seg < a.num_segs; ++seg) {
        const int s0 = a.cu_seqlens[seg];
        const int s1 = a.cu_seqlens[seg + 1];
        if (q_idx >= s0 && q_idx < s1) {
          r0 = s0;
          r1 = s1;
          break;
        }
      }
    }
    sSeg0[tid] = r0;
    sSeg1[tid] = r1;
    const int mn0 = simd_min(r0);
    const int mx1 = simd_max(r1);
    if (tid == 0u) {
      tg_range[0] = mn0;
      tg_range[1] = mx1;
    }
  }

  // Cooperative load Q[q_tile .. q_tile+32) into sQ[32][80] (vectorized float4 when HD%4==0).
  const bool hd_mult4 = ((a.HD & 3) == 0);
  const int hd4 = a.HD >> 2;
  if (hd_mult4) {
    for (int idx = int(tid); idx < 32 * 20; idx += 128) {
      const int r = idx / 20;
      const int c4 = idx - r * 20;
      const int gq = q_tile + r;
      *((threadgroup float4*)(&sQ[r][c4 << 2])) =
          (gq < a.S && c4 < hd4)
              ? *((device const float4*)(a.Q + ulong(gq) * ulong(D) + ulong(h_off + (c4 << 2))))
              : float4(0.0f);
    }
  } else {
    for (int idx = int(tid); idx < 32 * 80; idx += 128) {
      const int r = idx / 80;
      const int d = idx - r * 80;
      const int gq = q_tile + r;
      sQ[r][d] = (gq < a.S && d < a.HD)
                     ? a.Q[ulong(gq) * ulong(D) + ulong(h_off + d)]
                     : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tg_s0 = tg_range[0];
  const int tg_s1 = tg_range[1];

  // 4 lanes per query row within each simdgroup (r_local = 0..7, sub = 0..3).
  const int r_local = int(lane >> 2u);
  const int sub = int(lane & 3u);
  const int my_row = wm + r_local;
  const int my_s0 = sSeg0[my_row];
  const int my_s1 = sSeg1[my_row];
  const bool my_q_valid = (q_tile + my_row < a.S) && (my_s0 < my_s1);

  float m_val = -1e30f;
  float l_val = 0.0f;

  simdgroup_float8x8 O_acc[10];
#pragma unroll
  for (int id = 0; id < 10; ++id) {
    O_acc[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (int k_base = tg_s0; k_base < tg_s1; k_base += 32) {
    const int tile_len = min(32, tg_s1 - k_base);

    // 1. Load K tile into sKV[32][80]
    if (hd_mult4) {
      for (int idx = int(tid); idx < 32 * 20; idx += 128) {
        const int j = idx / 20;
        const int c4 = idx - j * 20;
        *((threadgroup float4*)(&sKV[j][c4 << 2])) =
            (j < tile_len && c4 < hd4)
                ? *((device const float4*)(a.K + ulong(k_base + j) * ulong(D) + ulong(h_off + (c4 << 2))))
                : float4(0.0f);
      }
    } else {
      for (int idx = int(tid); idx < 32 * 80; idx += 128) {
        const int j = idx / 80;
        const int d = idx - j * 80;
        sKV[j][d] = (j < tile_len && d < a.HD)
                        ? a.K[ulong(k_base + j) * ulong(D) + ulong(h_off + d)]
                        : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S_acc[4] (8x32 per SG) = sQ[wm..wm+8] @ sKV[0..32]^T
    simdgroup_float8x8 S_acc[4];
#pragma unroll
    for (int ik = 0; ik < 4; ++ik) {
      S_acc[ik] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int id = 0; id < hd_tiles; ++id) {
      const int ds = id * 8;
      simdgroup_float8x8 fq;
      simdgroup_load(fq, &sQ[wm][ds], 80, ulong2(0, 0), false);
#pragma unroll
      for (int ik = 0; ik < 4; ++ik) {
        simdgroup_float8x8 fk;
        simdgroup_load(fk, &sKV[ik * 8][ds], 80, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S_acc[ik], fq, fk, S_acc[ik]);
      }
    }
#pragma unroll
    for (int ik = 0; ik < 4; ++ik) {
      simdgroup_store(S_acc[ik], &sP[wm][ik * 8], 32, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Online softmax on sP[wm..wm+8][0..32] (4 lanes/row, zero barriers!)
    {
      const int col0 = sub * 8;
      float sv[8];
      float local_mx = -1e30f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gk = k_base + col0 + j;
        const bool ok = my_q_valid && (col0 + j < tile_len) && (gk >= my_s0) && (gk < my_s1);
        const float sc = ok ? (sP[my_row][col0 + j] * a.scale) : -1e30f;
        sv[j] = sc;
        if (sc > local_mx) local_mx = sc;
      }
      local_mx = max(local_mx, simd_shuffle_xor(local_mx, 1u));
      local_mx = max(local_mx, simd_shuffle_xor(local_mx, 2u));

      const float m_new = max(m_val, local_mx);
      const float alpha = (m_val > -1e29f && m_new > -1e29f) ? exp(m_val - m_new) : 0.0f;
      float local_sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gk = k_base + col0 + j;
        const bool ok = my_q_valid && (col0 + j < tile_len) && (gk >= my_s0) && (gk < my_s1);
        const float p = ok ? exp(sv[j] - m_new) : 0.0f;
        sP[my_row][col0 + j] = p;
        local_sum += p;
      }
      local_sum += simd_shuffle_xor(local_sum, 1u);
      local_sum += simd_shuffle_xor(local_sum, 2u);
      l_val = fma(l_val, alpha, local_sum);
      m_val = m_new;
      if (sub == 0) {
        sDiag[sg][r_local * 8 + r_local] = alpha;
      }
    }

    // 4. Load V tile into sKV[32][80] (safe now: all SGs finished reading K before barrier 2)
    if (hd_mult4) {
      for (int idx = int(tid); idx < 32 * 20; idx += 128) {
        const int j = idx / 20;
        const int c4 = idx - j * 20;
        *((threadgroup float4*)(&sKV[j][c4 << 2])) =
            (j < tile_len && c4 < hd4)
                ? *((device const float4*)(a.V + ulong(k_base + j) * ulong(D) + ulong(h_off + (c4 << 2))))
                : float4(0.0f);
      }
    } else {
      for (int idx = int(tid); idx < 32 * 80; idx += 128) {
        const int j = idx / 80;
        const int d = idx - j * 80;
        sKV[j][d] = (j < tile_len && d < a.HD)
                        ? a.V[ulong(k_base + j) * ulong(D) + ulong(h_off + d)]
                        : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Rescale O_acc = diag(alpha) @ O_acc + P @ V using hardware simdgroup_float8x8
    simdgroup_float8x8 d_mat;
    simdgroup_load(d_mat, &sDiag[sg][0], 8, ulong2(0, 0), false);
    for (int id = 0; id < hd_tiles; ++id) {
      simdgroup_multiply(O_acc[id], d_mat, O_acc[id]);
    }
#pragma unroll
    for (int ik = 0; ik < 4; ++ik) {
      const int ks = ik * 8;
      if (ks >= tile_len) break;
      simdgroup_float8x8 fp;
      simdgroup_load(fp, &sP[wm][ks], 32, ulong2(0, 0), false);
      for (int id = 0; id < hd_tiles; ++id) {
        simdgroup_float8x8 fv;
        simdgroup_load(fv, &sKV[ks][id * 8], 80, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(O_acc[id], fp, fv, O_acc[id]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Final normalization O = diag(1 / l_val) @ O_acc -> sQ[32][80] -> global O
  if (sub == 0) {
    sDiag[sg][r_local * 8 + r_local] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 inv_mat;
  simdgroup_load(inv_mat, &sDiag[sg][0], 8, ulong2(0, 0), false);
  for (int id = 0; id < hd_tiles; ++id) {
    simdgroup_multiply(O_acc[id], inv_mat, O_acc[id]);
    simdgroup_store(O_acc[id], &sQ[wm][id * 8], 80, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 80; idx += 128) {
    const int r = idx / 80;
    const int d = idx - r * 80;
    const int gq = q_tile + r;
    if (gq < a.S && d < a.HD) {
      a.O[ulong(gq) * ulong(D) + ulong(h_off + d)] = sQ[r][d];
    }
  }
}

// ============================================================================
// 7. Qwen3-ASR AuT GPU Helpers: im2col, NHWC->NCHW, Unpad+Permute, PosEmbed
// ============================================================================

struct MetalBwIm2ColArgs {
  device const float* src;   // [B, C_in, H_in, W_in]
  device float*       col;   // [B * H_out * W_out, C_in * 9]
  int                 B;
  int                 C_in;
  int                 H_in;
  int                 W_in;
  int                 H_out;
  int                 W_out;
};

// Grid: (ceil(C_in * 9 / 128), B * H_out * W_out, 1), Block: (128, 1, 1)
kernel void k_metal_bw_im2col_k3_s2_p1_f32(
    constant MetalBwIm2ColArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int K = a.C_in * 9;
  const int k = int(tgid.x) * 128 + int(tid);
  const int row = int(tgid.y);
  const int out_hw = a.H_out * a.W_out;
  if (k >= K || row >= a.B * out_hw) return;

  const int b = row / out_hw;
  const int rem = row - b * out_hw;
  const int oh = rem / a.W_out;
  const int ow = rem - oh * a.W_out;

  const int ic = k / 9;
  const int k9 = k - ic * 9;
  const int kh = k9 / 3;
  const int kw = k9 - kh * 3;

  const int ih = oh * 2 - 1 + kh;
  const int iw = ow * 2 - 1 + kw;
  float val = 0.0f;
  if (ih >= 0 && ih < a.H_in && iw >= 0 && iw < a.W_in) {
    const ulong src_off = ((ulong(b) * ulong(a.C_in) + ulong(ic)) * ulong(a.H_in) + ulong(ih)) *
                              ulong(a.W_in) + ulong(iw);
    val = a.src[src_off];
  }
  a.col[ulong(row) * ulong(K) + ulong(k)] = val;
}

struct MetalBwNhwcToNchwArgs {
  device const float* src;  // [B, HW, C]
  device float*       dst;  // [B, C, HW]
  int                 B;
  int                 HW;
  int                 C;
};

// Grid: (ceil(C / 256), B * HW, 1), Block: (256, 1, 1)
kernel void k_metal_bw_nhwc_to_nchw_f32(
    constant MetalBwNhwcToNchwArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int row = int(tgid.y);
  if (c >= a.C || row >= a.B * a.HW) return;

  const int b = row / a.HW;
  const int hw = row - b * a.HW;
  const float v = a.src[ulong(row) * ulong(a.C) + ulong(c)];
  a.dst[(ulong(b) * ulong(a.C) + ulong(c)) * ulong(a.HW) + ulong(hw)] = v;
}

struct MetalBwAutUnpadArgs {
  device const float* src_nhwc;  // [B, F3, T3, C] (output of conv3 GEMM!)
  device const int*   tok_chunk; // [N] chunk index b for valid token i
  device const int*   tok_t;     // [N] time index t in [0..T3) for valid token i
  device float*       dst;       // [N, C * F3]
  int                 N;
  int                 F3;
  int                 T3;
  int                 C;
};

// Grid: (ceil(C * F3 / 256), N, 1), Block: (256, 1, 1)
kernel void k_metal_bw_aut_unpad_f32(
    constant MetalBwAutUnpadArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int CF = a.C * a.F3;
  const int idx = int(tgid.x) * 256 + int(tid);
  const int tok = int(tgid.y);
  if (idx >= CF || tok >= a.N) return;

  const int c = idx / a.F3;
  const int f = idx - c * a.F3;
  const int b = a.tok_chunk[tok];
  const int t = a.tok_t[tok];
  const ulong src_off = ((ulong(b) * ulong(a.F3) + ulong(f)) * ulong(a.T3) + ulong(t)) *
                            ulong(a.C) + ulong(c);
  a.dst[ulong(tok) * ulong(CF) + ulong(idx)] = a.src_nhwc[src_off];
}

struct MetalBwAutAddPosArgs {
  device float*       hidden;    // [N, D]
  device const float* pos_table; // [max_pos, D]
  device const int*   tok_t;     // [N]
  int                 N;
  int                 D;
};

// Grid: (ceil(D / 256), N, 1), Block: (256, 1, 1)
kernel void k_metal_bw_aut_add_pos_f32(
    constant MetalBwAutAddPosArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 256 + int(tid);
  const int tok = int(tgid.y);
  if (d >= a.D || tok >= a.N) return;

  const int pt = a.tok_t[tok];
  a.hidden[ulong(tok) * ulong(a.D) + ulong(d)] +=
      a.pos_table[ulong(pt) * ulong(a.D) + ulong(d)];
}

// ============================================================================
// 8. AST GPU Helpers: Prepend cls/dist + PosEmbed Add, Average Pool
// ============================================================================

struct MetalBwAstEmbedArgs {
  device float*       hidden;      // [S, H] (rows 2..S-1 hold patch proj output)
  device const float* cls_token;   // [H]
  device const float* dist_token;  // [H]
  device const float* pos_embed;   // [S, H]
  int                 S;
  int                 H;
};

// Grid: (ceil(H / 256), S, 1), Block: (256, 1, 1)
kernel void k_metal_bw_ast_embed_f32(
    constant MetalBwAstEmbedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 256 + int(tid);
  const int s = int(tgid.y);
  if (d >= a.H || s >= a.S) return;

  const ulong off = ulong(s) * ulong(a.H) + ulong(d);
  float base_val = 0.0f;
  if (s == 0) {
    base_val = a.cls_token[d];
  } else if (s == 1) {
    base_val = a.dist_token[d];
  } else {
    base_val = a.hidden[off];
  }
  a.hidden[off] = base_val + a.pos_embed[off];
}

struct MetalBwAstPoolArgs {
  device const float* top2_norm;  // [2, H]
  device float*       pooled;     // [H]
  int                 H;
};

// Grid: (ceil(H / 256), 1, 1), Block: (256, 1, 1)
kernel void k_metal_bw_ast_pool_f32(
    constant MetalBwAstPoolArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 256 + int(tid);
  if (d >= a.H) return;
  a.pooled[d] = 0.5f * (a.top2_norm[d] + a.top2_norm[ulong(a.H) + ulong(d)]);
}
