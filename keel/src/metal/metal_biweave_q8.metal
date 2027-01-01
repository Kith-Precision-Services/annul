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

// ============================================================================
// 9. Tiled Hardware simdgroup_float8x8 BF16-Weight GEMM (3D PatchEmbed & Projectors)
//    Y[M, N] = act(X[M, K] @ W_bf16[N, K]^T + bias_f32[N]) (+ optional residual Y)
//    Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1)
// ============================================================================

struct MetalBwBf16GemmArgs {
  device const float*  X;         // [M, K] F32
  device const ushort* W_bf16;    // [N, K] BF16
  device const float*  bias;      // [N] F32 or nullptr
  device float*        Y;         // [M, N] F32
  int                  M;
  int                  N;
  int                  K;
  uint                 epilogue_flags;
};

kernel void k_metal_bw_bf16_gemm_wmma(
    constant MetalBwBf16GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 32;
  if (tile_n >= a.N || tile_m >= a.M) return;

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
  device const ushort* w_row =
      (tile_n + wr0 < a.N) ? (a.W_bf16 + ulong(tile_n + wr0) * ulong(a.K)) : nullptr;

  for (int k0 = 0; k0 < a.K; k0 += 16) {
    if (x_row != nullptr && k0 + xc + 4 <= a.K) {
      *((threadgroup float4*)(sX + xr * 20 + xc)) = *((device const float4*)(x_row + k0 + xc));
    } else {
      for (int j = 0; j < 4; ++j) {
        const int gk = k0 + xc + j;
        sX[xr * 20 + xc + j] = (x_row != nullptr && gk < a.K) ? x_row[gk] : 0.0f;
      }
    }
    for (int j = 0; j < 8; ++j) {
      const int gk = k0 + wc + j;
      sW[wr0 * 20 + wc + j] = (w_row != nullptr && gk < a.K) ? bf16_to_f32(w_row[gk]) : 0.0f;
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
// 10. In-Place Projector RMSNorm (Weightless or Learned FP32 Vector Gamma)
//     Grid: (rows, 1, 1), Block: (256, 1, 1)
// ============================================================================

struct MetalBwRmsNormGammaArgs {
  device float*       X;      // [rows, dim] in-place
  device const float* gamma;  // [dim] F32 or nullptr (weightless when nullptr)
  int                 rows;
  int                 dim;
  float               eps;
};

kernel void k_metal_bw_rmsnorm_gamma_f32(
    constant MetalBwRmsNormGammaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.rows) return;

  device float* xr = a.X + ulong(r) * ulong(a.dim);
  threadgroup float smem[8];

  float ss = 0.0f;
  for (int c = int(tid); c < a.dim; c += 256) {
    const float v = xr[c];
    ss = fma(v, v, ss);
  }
  const float mean_sq = metal_tg_sum256(ss, smem, lane, sg) / float(a.dim);
  const float inv_rms = rsqrt(mean_sq + a.eps);

  if (a.gamma != nullptr) {
    for (int c = int(tid); c < a.dim; c += 256) {
      xr[c] = (xr[c] * inv_rms) * a.gamma[c];
    }
  } else {
    for (int c = int(tid); c < a.dim; c += 256) {
      xr[c] *= inv_rms;
    }
  }
}

// ============================================================================
// 11. GPU Vision Preprocess: Separable Antialiased Bicubic RGB Resize +
//     Normalize + Locked (t, bh, bw, mh, mw) Block-Ordered 2D/3D Patchify
// ============================================================================

inline float bw_bicubic_weight(float x) {
  const float ax = fabs(x);
  constexpr float a = -0.5f;  // Catmull-Rom / Keys cubic matching PIL BICUBIC
  if (ax < 1.0f) {
    return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  }
  if (ax < 2.0f) {
    return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
  }
  return 0.0f;
}

struct MetalBwResizeHArgs {
  device const float* src_rgb;  // [src_h, src_w, 3]
  device float*       tmp_rgb;  // [src_h, dst_w, 3]
  int                 src_w;
  int                 src_h;
  int                 dst_w;
  int                 antialias;
};

// Grid: (ceil(dst_w / 16), ceil(src_h / 16), 1), Block: (16, 16, 1)
kernel void k_metal_bw_resize_bicubic_h_f32(
    constant MetalBwResizeHArgs& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int dx = int(gid.x);
  const int sy = int(gid.y);
  if (dx >= a.dst_w || sy >= a.src_h) return;

  const ulong dst_off = (ulong(sy) * ulong(a.dst_w) + ulong(dx)) * 3ul;
  if (a.src_w == a.dst_w) {
    const ulong src_off = (ulong(sy) * ulong(a.src_w) + ulong(dx)) * 3ul;
    a.tmp_rgb[dst_off + 0ul] = a.src_rgb[src_off + 0ul];
    a.tmp_rgb[dst_off + 1ul] = a.src_rgb[src_off + 1ul];
    a.tmp_rgb[dst_off + 2ul] = a.src_rgb[src_off + 2ul];
    return;
  }

  const float scale_x = float(a.src_w) / float(a.dst_w);
  const float fscale_x = (a.antialias != 0 && scale_x > 1.0f) ? scale_x : 1.0f;
  const float support_x = 2.0f * fscale_x;
  const float center = (float(dx) + 0.5f) * scale_x - 0.5f;
  const int x_min = max(0, int(floor(center - support_x)));
  const int x_max = min(a.src_w - 1, int(ceil(center + support_x)));

  float wsum = 0.0f;
  for (int sx = x_min; sx <= x_max; ++sx) {
    wsum += bw_bicubic_weight((float(sx) - center) / fscale_x);
  }
  const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  const ulong srow = ulong(sy) * ulong(a.src_w) * 3ul;
  for (int sx = x_min; sx <= x_max; ++sx) {
    const float w = bw_bicubic_weight((float(sx) - center) / fscale_x) * inv_w;
    const ulong idx = srow + ulong(sx) * 3ul;
    r = fma(a.src_rgb[idx + 0ul], w, r);
    g = fma(a.src_rgb[idx + 1ul], w, g);
    b = fma(a.src_rgb[idx + 2ul], w, b);
  }
  a.tmp_rgb[dst_off + 0ul] = r;
  a.tmp_rgb[dst_off + 1ul] = g;
  a.tmp_rgb[dst_off + 2ul] = b;
}

struct MetalBwResizeVPatchifyArgs {
  device const float* tmp0_rgb;     // [src_h, dst_w, 3] frame 0
  device const float* tmp1_rgb;     // [src_h, dst_w, 3] frame 1 or nullptr (duplicates frame 0)
  device float*       out_2d_f32;   // [grid_t * (dst_h/P) * (dst_w/P), 3*P*P] or nullptr
  device float*       out_3d_f32;   // [grid_t * (dst_h/P) * (dst_w/P), 6*P*P] or nullptr
  device ushort*      out_3d_bf16;  // [grid_t * (dst_h/P) * (dst_w/P), 6*P*P] or nullptr
  int                 src_h;
  int                 dst_w;
  int                 dst_h;
  int                 t_idx;
  int                 patch_size;
  int                 merge_size;
  int                 antialias;
  float               mean0, mean1, mean2;
  float               inv_std0, inv_std1, inv_std2;
};

// Grid: (ceil(dst_w / 16), ceil(dst_h / 16), 1), Block: (16, 16, 1)
kernel void k_metal_bw_resize_v_patchify(
    constant MetalBwResizeVPatchifyArgs& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int dx = int(gid.x);
  const int dy = int(gid.y);
  if (dx >= a.dst_w || dy >= a.dst_h) return;

  float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
  float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
  const bool has_f1 = (a.tmp1_rgb != nullptr);

  if (a.src_h == a.dst_h) {
    const ulong off = (ulong(dy) * ulong(a.dst_w) + ulong(dx)) * 3ul;
    r0 = a.tmp0_rgb[off + 0ul];
    g0 = a.tmp0_rgb[off + 1ul];
    b0 = a.tmp0_rgb[off + 2ul];
    if (has_f1) {
      r1 = a.tmp1_rgb[off + 0ul];
      g1 = a.tmp1_rgb[off + 1ul];
      b1 = a.tmp1_rgb[off + 2ul];
    }
  } else {
    const float scale_y = float(a.src_h) / float(a.dst_h);
    const float fscale_y = (a.antialias != 0 && scale_y > 1.0f) ? scale_y : 1.0f;
    const float support_y = 2.0f * fscale_y;
    const float center = (float(dy) + 0.5f) * scale_y - 0.5f;
    const int y_min = max(0, int(floor(center - support_y)));
    const int y_max = min(a.src_h - 1, int(ceil(center + support_y)));

    float wsum = 0.0f;
    for (int sy = y_min; sy <= y_max; ++sy) {
      wsum += bw_bicubic_weight((float(sy) - center) / fscale_y);
    }
    const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

    for (int sy = y_min; sy <= y_max; ++sy) {
      const float w = bw_bicubic_weight((float(sy) - center) / fscale_y) * inv_w;
      const ulong off = (ulong(sy) * ulong(a.dst_w) + ulong(dx)) * 3ul;
      r0 = fma(a.tmp0_rgb[off + 0ul], w, r0);
      g0 = fma(a.tmp0_rgb[off + 1ul], w, g0);
      b0 = fma(a.tmp0_rgb[off + 2ul], w, b0);
      if (has_f1) {
        r1 = fma(a.tmp1_rgb[off + 0ul], w, r1);
        g1 = fma(a.tmp1_rgb[off + 1ul], w, g1);
        b1 = fma(a.tmp1_rgb[off + 2ul], w, b1);
      }
    }
  }

  const float v0_0 = (clamp(r0, 0.0f, 1.0f) - a.mean0) * a.inv_std0;
  const float v0_1 = (clamp(g0, 0.0f, 1.0f) - a.mean1) * a.inv_std1;
  const float v0_2 = (clamp(b0, 0.0f, 1.0f) - a.mean2) * a.inv_std2;

  const float v1_0 = has_f1 ? ((clamp(r1, 0.0f, 1.0f) - a.mean0) * a.inv_std0) : v0_0;
  const float v1_1 = has_f1 ? ((clamp(g1, 0.0f, 1.0f) - a.mean1) * a.inv_std1) : v0_1;
  const float v1_2 = has_f1 ? ((clamp(b1, 0.0f, 1.0f) - a.mean2) * a.inv_std2) : v0_2;

  const int P = a.patch_size;
  const int M = a.merge_size;
  const int gy = dy / P;
  const int py = dy % P;
  const int gx = dx / P;
  const int px = dx % P;
  const int bh = gy / M;
  const int mh = gy % M;
  const int bw = gx / M;
  const int mw = gx % M;
  const int merged_h = a.dst_h / (P * M);
  const int merged_w = a.dst_w / (P * M);

  const ulong patch_idx = ulong((((a.t_idx * merged_h + bh) * merged_w + bw) * M + mh) * M + mw);
  const ulong pp = ulong(py * P + px);
  const ulong pp_area = ulong(P * P);

  if (a.out_2d_f32 != nullptr) {
    device float* dst2 = a.out_2d_f32 + patch_idx * (3ul * pp_area);
    dst2[0ul * pp_area + pp] = v0_0;
    dst2[1ul * pp_area + pp] = v0_1;
    dst2[2ul * pp_area + pp] = v0_2;
  }
  if (a.out_3d_f32 != nullptr) {
    device float* dst3 = a.out_3d_f32 + patch_idx * (6ul * pp_area);
    dst3[0ul * pp_area + pp] = v0_0;
    dst3[1ul * pp_area + pp] = v1_0;
    dst3[2ul * pp_area + pp] = v0_1;
    dst3[3ul * pp_area + pp] = v1_1;
    dst3[4ul * pp_area + pp] = v0_2;
    dst3[5ul * pp_area + pp] = v1_2;
  }
  if (a.out_3d_bf16 != nullptr) {
    device ushort* dstb = a.out_3d_bf16 + patch_idx * (6ul * pp_area);
    dstb[0ul * pp_area + pp] = f32_to_bf16(v0_0);
    dstb[1ul * pp_area + pp] = f32_to_bf16(v1_0);
    dstb[2ul * pp_area + pp] = f32_to_bf16(v0_1);
    dstb[3ul * pp_area + pp] = f32_to_bf16(v1_1);
    dstb[4ul * pp_area + pp] = f32_to_bf16(v0_2);
    dstb[5ul * pp_area + pp] = f32_to_bf16(v1_2);
  }
}

// ============================================================================
// 12. GPU Audio Preprocess: 16 kHz Reflect-Pad + Periodic Hann STFT (400/160)
//     + Slaney Whisper-128 Mel Filterbank + Log10 + Global Max-8 Clamp + Chunk Pack
// ============================================================================

inline int bw_reflect_index(int raw_i, int n_samples) {
  if (n_samples <= 1) return 0;
  int idx = raw_i;
  while (idx < 0 || idx >= n_samples) {
    if (idx < 0) idx = -idx;
    if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
  }
  return idx;
}

struct MetalBwWhisperStftMelArgs {
  device const float* pcm;          // [n_samples] 16 kHz mono F32
  device const float* w_cos;        // [201, 400] hann[n] * cos(2*pi*k*n/400)
  device const float* w_sin;        // [201, 400] -hann[n] * sin(2*pi*k*n/400)
  device const float* mel_filters;  // [num_mel_bins, 201] Slaney mel weights
  device float*       out_mel;      // [num_mel_bins, total_frames] raw log10 mel
  device float*       frame_max;    // [total_frames] per-frame max log10 mel
  int                 n_samples;
  int                 total_frames;
  int                 num_mel_bins;
};

// Grid: (total_frames, 1, 1), Block: (256, 1, 1)
kernel void k_metal_bw_whisper_stft_mel_f32(
    constant MetalBwWhisperStftMelArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int t = int(tgid.x);
  if (t >= a.total_frames) return;

  threadgroup float s_pcm[400];
  threadgroup float s_mag2[201];
  threadgroup float s_red[8];

  const int base_i = t * 160 - 200;
  for (int n = int(tid); n < 400; n += 256) {
    s_pcm[n] = (a.n_samples > 0) ? a.pcm[bw_reflect_index(base_i + n, a.n_samples)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 201u) {
    device const float* wc = a.w_cos + ulong(tid) * 400ul;
    device const float* ws = a.w_sin + ulong(tid) * 400ul;
    float re = 0.0f;
    float im = 0.0f;
    for (int n = 0; n < 400; ++n) {
      const float x = s_pcm[n];
      re = fma(x, wc[n], re);
      im = fma(x, ws[n], im);
    }
    s_mag2[tid] = fma(re, re, im * im);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float my_lm = -1e30f;
  if (int(tid) < a.num_mel_bins) {
    device const float* mf = a.mel_filters + ulong(tid) * 201ul;
    float e = 0.0f;
    for (int k = 0; k < 201; ++k) {
      e = fma(mf[k], s_mag2[k], e);
    }
    my_lm = log10(max(1e-10f, e));
    a.out_mel[ulong(tid) * ulong(a.total_frames) + ulong(t)] = my_lm;
  }

  float sg_mx = simd_max(my_lm);
  if (lane == 0u) s_red[sg] = sg_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float v = (lane < 8u) ? s_red[lane] : -1e30f;
    const float tot_mx = simd_max(v);
    if (lane == 0u) a.frame_max[t] = tot_mx;
  }
}

struct MetalBwWhisperLogMelNormArgs {
  device float*       mel;          // [num_mel_bins, total_frames] in-place
  device const float* frame_max;    // [total_frames]
  int                 total_frames;
  int                 num_mel_bins;
};

// Grid: (ceil((num_mel_bins * total_frames) / 256), 1, 1), Block: (256, 1, 1)
kernel void k_metal_bw_whisper_logmel_norm_f32(
    constant MetalBwWhisperLogMelNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_red[8];
  float local_mx = -1e30f;
  for (int t = int(tid); t < a.total_frames; t += 256) {
    local_mx = max(local_mx, a.frame_max[t]);
  }
  const float sg_mx = simd_max(local_mx);
  if (lane == 0u) s_red[sg] = sg_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float v = (lane < 8u) ? s_red[lane] : -1e30f;
    const float gmx = simd_max(v);
    if (lane == 0u) s_red[0] = gmx - 8.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float floor_val = s_red[0];
  const ulong total = ulong(a.num_mel_bins) * ulong(a.total_frames);
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx < total) {
    a.mel[idx] = (max(a.mel[idx], floor_val) + 4.0f) * 0.25f;
  }
}

struct MetalBwPackMelChunksArgs {
  device const float* mel;           // [F0, mel_frames]
  device const int*   chunk_starts;  // [B]
  device const int*   chunk_lens;    // [B]
  device float*       x0_padded;     // [B, F0, T0]
  int                 B;
  int                 F0;
  int                 T0;
  int                 mel_frames;
};

// Grid: (ceil(T0 / 64), F0, B), Block: (64, 1, 1)
kernel void k_metal_bw_pack_mel_chunks_f32(
    constant MetalBwPackMelChunksArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int t = int(tgid.x) * 64 + int(tid);
  const int f = int(tgid.y);
  const int b = int(tgid.z);
  if (t >= a.T0 || f >= a.F0 || b >= a.B) return;

  const int cstart = a.chunk_starts[b];
  const int clen = a.chunk_lens[b];
  const float val = (t < clen) ? a.mel[ulong(f) * ulong(a.mel_frames) + ulong(cstart + t)] : 0.0f;
  a.x0_padded[(ulong(b) * ulong(a.F0) + ulong(f)) * ulong(a.T0) + ulong(t)] = val;
}
