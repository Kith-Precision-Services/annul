// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 Battlemage (bmg-g31 / bmg-g21) Device Kernels
// for Dory 2.0 (Dory2ForCausalLM).
//
// Compiled strictly offline via `ocloc` (`tools/ze_compile_audit.py --compile
// --file keel/src/ze/dory2_bmg_g31.cl --device bmg-g31 --output dory2_bmg_g31.zebin`)
// and loaded directly via Catalyst-ZE (`libze_loader.so.1` via dlopen).
// Zero OpenCL/SYCL host runtime dependencies. Zero register spills.
//
// Supports:
//   - Native FTQ2 (T2=0, T2P5=1, T3=2, T3P5=3, T1P5=4, T5P5=5) + SUH Hadamard-128
//     using hardware Xe2 simd16 XMX DPAS.s8 (`intel_sub_group_i8_i8_matrix_mad_k32`)
//   - Q8_0 SOA using K-coalesced int8 dot4 (M=1) and XMX DPAS.s8 (M>=2)
//   - BF16 using K-coalesced GEMV (M=1) and 2-term XMX DPAS.bf16 (M>=2) + Helix-r32
//   - Fast lm_head exact-slice overlay and option gather for BOTH BF16 and Q8_0 SOA
//   - Full Dory 2.0 structural, ELR loop conditioning, FP32 GDP, NoPE GQA, seam,
//     argmax, and diagonal/block-128 Hessian accumulation kernels.

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define DORY_HIDDEN 3072
#define DORY_GDP_KEY_HEADS 8
#define DORY_GDP_KEY_DIM 64
#define DORY_GDP_VALUE_HEADS 96
#define DORY_GDP_VALUE_DIM 32
#define DORY_GDP_UPDATES 3
#define DORY_GDP_GROUP_SIZE 12
#define DORY_ATTN_Q_HEADS 24
#define DORY_ATTN_KV_HEADS 8
#define DORY_ATTN_HEAD_DIM 128
#define DORY_INV_SQRT_128 0.08838834764831845f

// ---------------------------------------------------------------------------
// Shared Conversion, Math & Reduction Helpers
// ---------------------------------------------------------------------------

inline float dory_f16_to_f32(ushort h) {
  return convert_float(as_half(h));
}

inline ushort dory_f32_to_f16(float f) {
  return as_ushort(convert_half_rte(f));
}

inline float dory_bf16_to_f32(ushort b) {
  return as_float(((uint)b) << 16u);
}

inline ushort dory_f32_to_bf16_rn(float f) {
  uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16u) | 0x0040u);
  uint rb = 0x7FFFu + ((u >> 16u) & 1u);
  return (ushort)((u + rb) >> 16u);
}

inline float dory_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float dory_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float dory_softplus(float x) {
  return (x > 20.0f) ? x : log1p(exp(x));
}

inline int dory_dot4_i8(uint a, uint b) {
  char4 va = as_char4(a);
  char4 vb = as_char4(b);
  return (int)va.s0 * (int)vb.s0 + (int)va.s1 * (int)vb.s1 +
         (int)va.s2 * (int)vb.s2 + (int)va.s3 * (int)vb.s3;
}

inline int dory_sdot16(uint4 a, uint4 b) {
  return dory_dot4_i8(a.x, b.x) + dory_dot4_i8(a.y, b.y) +
         dory_dot4_i8(a.z, b.z) + dory_dot4_i8(a.w, b.w);
}

inline float dory_wg256_sum(float v, __local float* s16, int tid) {
  int sg = tid >> 4;
  int lane = tid & 15;
  float s = sub_group_reduce_add(v);
  if (lane == 0) s16[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = (tid < 16) ? s16[tid] : 0.0f;
  tot = sub_group_reduce_add(tot);
  if (tid == 0) s16[0] = tot;
  barrier(CLK_LOCAL_MEM_FENCE);
  float res = s16[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
}

// ---------------------------------------------------------------------------
// Shared FTQ2 Bit-Window, FWHT-128 & Trellis Decoders (code_id 0..5)
// ---------------------------------------------------------------------------

inline float dory_suh_sign_at(__global const uchar* suh_bits, int c) {
  uchar b = suh_bits[c >> 3];
  return ((b >> (c & 7)) & 1u) ? -1.0f : 1.0f;
}

inline uint dory_fitq2_tile_words(uint code_id) {
  return (code_id == 0u) ? 16u
       : (code_id == 1u) ? 20u
       : (code_id == 2u) ? 24u
       : (code_id == 3u) ? 28u
       : (code_id == 4u) ? 12u
                         : 44u;
}

inline uint dory_fitq2_ring_slm_u32(
    __local const uint* tw, uint w0, uint w1, uint bo, uint mask_hi) {
  uint a = tw[w0];
  uint b = tw[w1];
  return (a << bo) | ((b >> ((32u - bo) & 31u)) & mask_hi);
}

typedef struct {
  uint w0_0, w1_0, bo_0, m0;
  uint w0_1, w1_1, bo_1, m1;
  uint w0_2, w1_2, bo_2, m2;
  uint w0_3, w1_3, bo_3, m3;
} DoryFitq2WinParams;

inline DoryFitq2WinParams dory_fitq2_make_win_params(uint k_s, uint W, uint win_bits, uint r) {
  DoryFitq2WinParams wp;
  uint total_bits = 64u * k_s;
  uint t0 = r << 2;

  uint eb = (t0 + 1u) * k_s;
  uint sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_0 = sb >> 5;
  wp.bo_0 = sb & 31u;
  wp.w1_0 = (wp.bo_0 == 0u) ? wp.w0_0 : ((wp.w0_0 + 1u == W) ? 0u : (wp.w0_0 + 1u));
  wp.m0 = (wp.bo_0 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 2u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_1 = sb >> 5;
  wp.bo_1 = sb & 31u;
  wp.w1_1 = (wp.bo_1 == 0u) ? wp.w0_1 : ((wp.w0_1 + 1u == W) ? 0u : (wp.w0_1 + 1u));
  wp.m1 = (wp.bo_1 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 3u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_2 = sb >> 5;
  wp.bo_2 = sb & 31u;
  wp.w1_2 = (wp.bo_2 == 0u) ? wp.w0_2 : ((wp.w0_2 + 1u == W) ? 0u : (wp.w0_2 + 1u));
  wp.m2 = (wp.bo_2 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 4u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_3 = sb >> 5;
  wp.bo_3 = sb & 31u;
  wp.w1_3 = (wp.bo_3 == 0u) ? wp.w0_3 : ((wp.w0_3 + 1u == W) ? 0u : (wp.w0_3 + 1u));
  wp.m3 = (wp.bo_3 == 0u) ? 0u : 0xFFFFFFFFu;

  return wp;
}

inline DoryFitq2WinParams dory_fitq2_make_win_params_cid(uint cid, uint r) {
  if (cid == 3u || cid == 4u || cid == 5u) return dory_fitq2_make_win_params(6u, 12u, 24u, r);
  uint k_s = (cid == 0u) ? 8u : (cid == 1u) ? 10u : 12u;
  uint W = (cid == 0u) ? 16u : (cid == 1u) ? 20u : 24u;
  return dory_fitq2_make_win_params(k_s, W, 32u, r);
}

inline uint4 dory_fitq2_syav_from_win4(uint4 st) {
  uint r0 = st.x * 0x229C08B7u;
  uint r1 = st.y * 0x1721C301u;
  uint r2 = st.z * 0x1CBE79B1u;
  uint r3 = st.w * 0xEF93FDEDu;
  return (uint4)(
      ((r0 & 0x87878787u) * 0x11u + r0) ^ 0x80808080u,
      ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u,
      ((r2 & 0x87878787u) * 0x11u + r2) ^ 0x80808080u,
      ((r3 & 0x87878787u) * 0x11u + r3) ^ 0x80808080u);
}

inline uint4 dory_fitq2_dec16_syav_slm(__local const uint* tw, DoryFitq2WinParams wp) {
  return dory_fitq2_syav_from_win4((uint4)(
      dory_fitq2_ring_slm_u32(tw, wp.w0_0, wp.w1_0, wp.bo_0, wp.m0),
      dory_fitq2_ring_slm_u32(tw, wp.w0_1, wp.w1_1, wp.bo_1, wp.m1),
      dory_fitq2_ring_slm_u32(tw, wp.w0_2, wp.w1_2, wp.bo_2, wp.m2),
      dory_fitq2_ring_slm_u32(tw, wp.w0_3, wp.w1_3, wp.bo_3, wp.m3)));
}

inline uint4 dory_fitq2_dec16_t3_slm(__local const uint* tw, uint r) {
  uint odd = r & 1u;
  uint w0 = (r == 0u) ? 23u : ((3u * (r >> 1)) - (1u - odd));
  uint w1 = (r == 0u) ? 0u : (w0 + 1u);
  uint w2 = (r == 0u) ? 1u : (w0 + 2u);
  uint a = tw[w0], b = tw[w1], c = tw[w2];
  uint4 st = (odd == 0u)
      ? (uint4)((a << 12u) | (b >> 20u), (a << 24u) | (b >> 8u),
                (b << 4u) | (c >> 28u), (b << 16u) | (c >> 16u))
      : (uint4)((a << 28u) | (b >> 4u), (b << 8u) | (c >> 24u),
                (b << 20u) | (c >> 12u), c);
  return dory_fitq2_syav_from_win4(st);
}

// Fast 2-word pre-aligned coarse extractor shared by t1p5 (4), t3p5 (3), and t5p5 (5).
inline uint4 dory_fitq2_coarse_xc4_slm(__local const uint* tw, uint r) {
  uint bit0 = (r == 0u) ? 366u : (24u * r - 18u);
  uint i0 = bit0 >> 5;
  uint s0 = bit0 & 31u;
  uint i1 = (i0 == 11u) ? 0u : (i0 + 1u);
  uint i2 = (i1 == 11u) ? 0u : (i1 + 1u);
  uint w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
  uint sh = 32u - s0;
  uint a = (w0 << s0) | (w1 >> sh);
  uint b = (w1 << s0) | (w2 >> sh);
  return (uint4)(
      a >> 8u,
      (a >> 2u) & 0x00FFFFFFu,
      ((a & 0x000FFFFFu) << 4u) | (b >> 28u),
      ((a & 0x00003FFFu) << 10u) | (b >> 22u));
}

inline uint4 dory_fitq2_coarse_c4_slm(__local const uint* tw, uint r) {
  uint4 xc = dory_fitq2_coarse_xc4_slm(tw, r);
  uint a0 = xc.x * 0xA4B0A0D3u;
  uint a1 = xc.y * 0x56A38BFBu;
  uint a2 = xc.z * 0x67BC822Du;
  uint a3 = xc.w * 0xED744423u;
  return (uint4)(
      (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu),
      (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu),
      (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu),
      (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu));
}

inline uint4 dory_fitq2_dec16_t1p5_slm(__local const uint* tw, uint r) {
  uint4 c = dory_fitq2_coarse_c4_slm(tw, r);
  return (uint4)(
      (c.x + 0x71717171u) ^ 0x80808080u,
      (c.y + 0x71717171u) ^ 0x80808080u,
      (c.z + 0x71717171u) ^ 0x80808080u,
      (c.w + 0x71717171u) ^ 0x80808080u);
}

inline uint4 dory_fitq2_dec16_t3p5_slm(__local const uint* tw, uint r) {
  uint fw = tw[12u + r];
  uint4 c = dory_fitq2_coarse_c4_slm(tw, r);
  uint f0 = (fw & 0x03030303u) << 2u;
  uint f1 = ((fw >> 2u) & 0x03030303u) << 2u;
  uint f2 = ((fw >> 4u) & 0x03030303u) << 2u;
  uint f3 = ((fw >> 6u) & 0x03030303u) << 2u;
  return (uint4)(
      ((c.x + f0) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.y + f1) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.z + f2) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.w + f3) + 0x6B6B6B6Bu) ^ 0x80808080u);
}

inline uint4 dory_fitq2_dec16_t5p5_slm(__local const uint* tw, uint r) {
  uint fw0 = tw[12u + (r << 1u) + 0u];
  uint fw1 = tw[12u + (r << 1u) + 1u];
  uint4 c = dory_fitq2_coarse_c4_slm(tw, r);
  uint f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
  uint f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
  uint f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
  uint f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;
  return (uint4)(
      ((c.x + f0) + 0x53535353u) ^ 0x80808080u,
      ((c.y + f1) + 0x53535353u) ^ 0x80808080u,
      ((c.z + f2) + 0x53535353u) ^ 0x80808080u,
      ((c.w + f3) + 0x53535353u) ^ 0x80808080u);
}

inline uint4 dory_fitq2_dec16_gen_slm(
    __local const uint* tw, uint cid, DoryFitq2WinParams wp, uint r) {
  if (cid == 5u) return dory_fitq2_dec16_t5p5_slm(tw, r);
  if (cid == 3u) return dory_fitq2_dec16_t3p5_slm(tw, r);
  if (cid == 4u) return dory_fitq2_dec16_t1p5_slm(tw, r);
  if (cid == 2u) return dory_fitq2_dec16_t3_slm(tw, r);
  return dory_fitq2_dec16_syav_slm(tw, wp);
}

inline void dory_fitq2_copy_ksup_to_slm(
    __local uint* sw, __global const uint* p, uint sup_u32, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  __local uint4* s4 = (__local uint4*)sw;
  uint n_vec4 = sup_u32 >> 6;  // each 16-lane uint4 burst = 64 uint32s
  for (uint v = 0u; v < n_vec4; ++v) {
    s4[(v << 4) + (uint)lane] = p4[(v << 4) + (uint)lane];
  }
  uint done = n_vec4 << 6;
  if (done < sup_u32) {
    ((__local uint2*)(sw + done))[lane] = ((__global const uint2*)(p + done))[lane];
  }
}

inline void dory_fitq2_copy_ksup_t5p5_to_slm(__local uint* sw, __global const uint* p, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  __local uint4* s4 = (__local uint4*)sw;
  s4[0 * 16 + lane] = p4[0 * 16 + lane];
  s4[1 * 16 + lane] = p4[1 * 16 + lane];
  s4[2 * 16 + lane] = p4[2 * 16 + lane];
  s4[3 * 16 + lane] = p4[3 * 16 + lane];
  s4[4 * 16 + lane] = p4[4 * 16 + lane];
  ((__local uint2*)(sw + 320))[lane] = ((__global const uint2*)(p + 320))[lane];
}

// Register-only 128-pt FWHT across 16 subgroup lanes (8 contiguous floats/lane).
inline void dory_fwht128_simd16(float v[8], int lane) {
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
    v[i] = a0 + b0;
    v[i + 1] = a1 + b1;
    v[i + 2] = a0 - b0;
    v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = v[i], b = v[i + 4];
    v[i] = a + b;
    v[i + 4] = a - b;
  }
  #pragma unroll
  for (uint mask = 1u; mask <= 8u; mask <<= 1) {
    int hi = (lane & (int)mask) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float other = intel_sub_group_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= DORY_INV_SQRT_128;
}

// Coalesced BF16 W loader: 64 rows x 32 bf16 = 4096 B into bank-conflict-free sW[64][17].
inline void dory_load_w_bf16_coalesced(
    __global const ushort* W, int wg_n, int N, int K, int k0,
    int tid, int n_thr, __local uint sW[64][17]) {
  for (int idx = tid; idx < 256; idx += n_thr) {
    int r = idx >> 2;
    int u4 = idx & 3;
    int gn = wg_n + r;
    uint4 v = (gn < N)
        ? *((__global const uint4*)(W + (size_t)gn * (size_t)K + (size_t)(k0 + (u4 << 3))))
        : (uint4)(0u);
    int c = u4 << 2;
    sW[r][c + 0] = v.x; sW[r][c + 1] = v.y; sW[r][c + 2] = v.z; sW[r][c + 3] = v.w;
  }
}

// ===========================================================================
// 0. Buffer Utility & Conversion Kernels
// ===========================================================================

// Grid: (ceil(n / 1024), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_copy_f32(
    __global const float* src,
    __global float* dst,
    uint n) {
  uint i4 = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint base = i4 << 2;
  if (base + 4u <= n) {
    ((__global float4*)dst)[i4] = ((__global const float4*)src)[i4];
  } else {
    for (uint i = base; i < n; ++i) dst[i] = src[i];
  }
}

// Grid: (ceil(n / 1024), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_zero_f32(
    __global float* dst,
    uint n) {
  uint i4 = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint base = i4 << 2;
  if (base + 4u <= n) {
    ((__global float4*)dst)[i4] = (float4)(0.0f);
  } else {
    for (uint i = base; i < n; ++i) dst[i] = 0.0f;
  }
}

// 2-term BF16 split for exact FP32-parity XMX DPAS.bf16 GEMM.
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_f32_to_bf16(
    __global const float* x,
    __global ushort* y_hi,
    __global ushort* y_lo,
    uint n) {
  uint i = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  if (i < n) {
    float v = x[i];
    ushort hi = dory_f32_to_bf16_rn(v);
    y_hi[i] = hi;
    y_lo[i] = dory_f32_to_bf16_rn(v - dory_bf16_to_f32(hi));
  }
}

// ===========================================================================
// 1. BF16 Linear Kernels (M=1 GEMV + M>=2 2-Term XMX DPAS.bf16 GEMM)
// ===========================================================================

// 2-row-per-simd16-subgroup K-coalesced uint4 BF16 GEMV (0 SLM, 0 barriers, 0 spills).
// Grid: (ceil(rows / 16), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_bf16(
    __global const ushort* w_bf16,
    __global const float* x,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint cols,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint row0 = (uint)get_group_id(0) * 16u + (uint)(sg << 1);
  uint m = (uint)get_group_id(1);
  if (row0 >= rows || m >= batch) return;
  int has1 = (row0 + 1u < rows);

  __global const ushort* wr0 = w_bf16 + (size_t)row0 * (size_t)cols;
  __global const ushort* wr1 = has1 ? (wr0 + (size_t)cols) : wr0;
  __global const float* xr = x + (size_t)m * (size_t)cols;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if ((cols & 7u) == 0u) {
    uint n_vec = cols >> 3;
    __global const uint4* wv0 = (__global const uint4*)wr0;
    __global const uint4* wv1 = (__global const uint4*)wr1;
    __global const float4* xv = (__global const float4*)xr;
    __attribute__((opencl_unroll_hint(1)))
    for (uint v = (uint)lane; v < n_vec; v += 16u) {
      float4 x0 = xv[v * 2u];
      float4 x1 = xv[v * 2u + 1u];
      uint4 p0 = wv0[v];
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.x & 0xFFFFu)), x0.x, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.x >> 16u)), x0.y, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.y & 0xFFFFu)), x0.z, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.y >> 16u)), x0.w, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.z & 0xFFFFu)), x1.x, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.z >> 16u)), x1.y, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.w & 0xFFFFu)), x1.z, acc0);
      acc0 = fma(dory_bf16_to_f32((ushort)(p0.w >> 16u)), x1.w, acc0);
      if (has1) {
        uint4 p1 = wv1[v];
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.x & 0xFFFFu)), x0.x, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.x >> 16u)), x0.y, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.y & 0xFFFFu)), x0.z, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.y >> 16u)), x0.w, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.z & 0xFFFFu)), x1.x, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.z >> 16u)), x1.y, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.w & 0xFFFFu)), x1.z, acc1);
        acc1 = fma(dory_bf16_to_f32((ushort)(p1.w >> 16u)), x1.w, acc1);
      }
    }
  } else {
    for (uint k = (uint)lane; k < cols; k += 16u) {
      float xv = xr[k];
      acc0 = fma(dory_bf16_to_f32(wr0[k]), xv, acc0);
      if (has1) acc1 = fma(dory_bf16_to_f32(wr1[k]), xv, acc1);
    }
  }

  acc0 = sub_group_reduce_add(acc0);
  if (has1) acc1 = sub_group_reduce_add(acc1);
  if (lane == 0) {
    uint stride = (out_stride > 0u) ? out_stride : rows;
    __global float* dst0 = y + (size_t)m * (size_t)stride + (size_t)(col_offset + row0);
    if (bias != 0) acc0 += bias[row0];
    dst0[0] = add_mode ? (dst0[0] + acc0) : acc0;
    if (has1) {
      if (bias != 0) acc1 += bias[row0 + 1u];
      dst0[1] = add_mode ? (dst0[1] + acc1) : acc1;
    }
  }
}

// Xe2 XMX DPAS.bf16 2-term GEMM (x = x_hi + x_lo, ~15-bit precision -> <5e-3 FP32 parity).
// Tile: BM=64, BN=64, BK=32; Local: 256 (4 N-tiles x 4 M-quarters, 16 M-rows/sg -> 0 spills).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemm_bf16_dpas(
    __global const ushort* w_bf16,
    __global const ushort* x_hi_bf16,
    __global const ushort* x_lo_bf16,
    __global const float* bias,
    __global float* y,
    uint M,
    uint N,
    uint K,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= (int)N || m_tile >= (int)M) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int rn = n_grp * 16 + lane;
  int gn = wg_n + rn;
  int active = (gn < (int)N);
  int m_base = m_tile + m_grp * 16;
  int m_rem = max(0, min(16, (int)M - m_base));
  int m_tile_rem = min(64, (int)M - m_tile);

  __global const ushort* wr = active ? (w_bf16 + (size_t)gn * (size_t)K) : 0;
  float b_val = (active && bias != 0) ? bias[gn] : 0.0f;

  __local ushort sX_hi[64][32];
  __local ushort sX_lo[64][32];
  __local uint sW[64][17];

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int k0 = 0; k0 < (int)K; k0 += 32) {
    int k_cnt = min(32, (int)K - k0);
    for (int idx = tid; idx < 64 * 32; idx += 256) {
      int mr = idx >> 5;
      int kc = idx & 31;
      int ok = (mr < m_tile_rem && kc < k_cnt);
      size_t off = (size_t)(m_tile + mr) * (size_t)K + (size_t)(k0 + kc);
      sX_hi[mr][kc] = ok ? x_hi_bf16[off] : (ushort)0;
      sX_lo[mr][kc] = ok ? x_lo_bf16[off] : (ushort)0;
    }
    if (k_cnt == 32) {
      dory_load_w_bf16_coalesced(w_bf16, wg_n, (int)N, (int)K, k0, tid, 256, sW);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active && m_rem > 0) {
      int mb = m_grp * 16;
      for (int h = 0; h < 2; ++h) {
        int ko = h * 16;
        if (ko >= k_cnt) break;
        int8 bv;
        if (k_cnt == 32) {
          int b0 = h << 3;
          bv = as_int8((uint8)(
              sW[rn][b0 + 0], sW[rn][b0 + 1], sW[rn][b0 + 2], sW[rn][b0 + 3],
              sW[rn][b0 + 4], sW[rn][b0 + 5], sW[rn][b0 + 6], sW[rn][b0 + 7]));
        } else {
          uint ba[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            int c0 = k0 + ko + 2 * j;
            ushort e0 = (ko + 2 * j < k_cnt) ? wr[c0] : (ushort)0;
            ushort e1 = (ko + 2 * j + 1 < k_cnt) ? wr[c0 + 1] : (ushort)0;
            ba[j] = (uint)e0 | ((uint)e1 << 16u);
          }
          bv = as_int8((uint8)(ba[0], ba[1], ba[2], ba[3], ba[4], ba[5], ba[6], ba[7]));
        }
        int kc = ko + lane;
        short8 ah0 = as_short8((ushort8)(
            sX_hi[mb+0][kc], sX_hi[mb+1][kc], sX_hi[mb+2][kc], sX_hi[mb+3][kc],
            sX_hi[mb+4][kc], sX_hi[mb+5][kc], sX_hi[mb+6][kc], sX_hi[mb+7][kc]));
        short8 al0 = as_short8((ushort8)(
            sX_lo[mb+0][kc], sX_lo[mb+1][kc], sX_lo[mb+2][kc], sX_lo[mb+3][kc],
            sX_lo[mb+4][kc], sX_lo[mb+5][kc], sX_lo[mb+6][kc], sX_lo[mb+7][kc]));
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ah0, bv, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(al0, bv, acc0);
        if (m_rem > 8) {
          short8 ah1 = as_short8((ushort8)(
              sX_hi[mb+8][kc],  sX_hi[mb+9][kc],  sX_hi[mb+10][kc], sX_hi[mb+11][kc],
              sX_hi[mb+12][kc], sX_hi[mb+13][kc], sX_hi[mb+14][kc], sX_hi[mb+15][kc]));
          short8 al1 = as_short8((ushort8)(
              sX_lo[mb+8][kc],  sX_lo[mb+9][kc],  sX_lo[mb+10][kc], sX_lo[mb+11][kc],
              sX_lo[mb+12][kc], sX_lo[mb+13][kc], sX_lo[mb+14][kc], sX_lo[mb+15][kc]));
          acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ah1, bv, acc1);
          acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(al1, bv, acc1);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (active && m_rem > 0) {
    uint stride = (out_stride > 0u) ? out_stride : N;
    float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      size_t oi = (size_t)(m_base + i) * (size_t)stride + (size_t)(col_offset + (uint)gn);
      float v = a0[i] + b_val;
      y[oi] = add_mode ? (y[oi] + v) : v;
    }
    if (m_rem > 8) {
      float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
      for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {
        size_t oi = (size_t)(m_base + 8 + i) * (size_t)stride + (size_t)(col_offset + (uint)gn);
        float v = a1[i] + b_val;
        y[oi] = add_mode ? (y[oi] + v) : v;
      }
    }
  }
}

// ===========================================================================
// 2. Q8_0 SOA Linear Kernels (Quantize X + M=1 GEMV + M>=2 XMX DPAS.s8 GEMM)
// ===========================================================================

// Zero-WG-barrier Q8_1 block-32 quantizer: each simd16 subgroup owns one 32-elem block.
// Grid: (ceil((K / 32) / 8), M, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_quant_x_q8_1(
    __global const float* x_f32,
    __global char* x_q8,
    __global float* x_d,
    uint M,
    uint K) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint nblk = K >> 5;
  uint b = (uint)get_group_id(0) * 8u + (uint)sg;
  uint m = (uint)get_group_id(1);
  if (m >= M || b >= nblk) return;

  size_t base = (size_t)m * (size_t)K + ((size_t)b << 5);
  float y0 = x_f32[base + (size_t)lane];
  float y1 = x_f32[base + (size_t)(16 + lane)];
  float amax = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  x_q8[base + (size_t)lane] = (char)clamp((int)rint(y0 * inv_d), -127, 127);
  x_q8[base + (size_t)(16 + lane)] = (char)clamp((int)rint(y1 * inv_d), -127, 127);
  if (lane == 0) {
    x_d[(size_t)m * (size_t)nblk + (size_t)b] = d;
  }
}

// Q8_0 SOA x Q8_1 K-coalesced uint4 GEMV (0 SLM, 0 barriers, 0 spills).
// Grid: (ceil(rows / 16), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_q8_0_soa(
    __global const uchar* w_qs,
    __global const ushort* w_d,
    __global const char* x_qs,
    __global const float* x_d,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint cols,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint r0 = (uint)get_group_id(0) * 16u + (uint)(sg << 1);
  uint m = (uint)get_group_id(1);
  if (r0 >= rows || m >= batch) return;
  int has1 = (r0 + 1u < rows);

  uint n16 = cols >> 4;
  uint nblk = cols >> 5;
  __global const uint4* w0 = (__global const uint4*)(w_qs + (size_t)r0 * (size_t)cols);
  __global const uint4* w1 = has1 ? (__global const uint4*)(w_qs + (size_t)(r0 + 1u) * (size_t)cols) : w0;
  __global const ushort* d0 = w_d + (size_t)r0 * (size_t)nblk;
  __global const ushort* d1 = has1 ? (w_d + (size_t)(r0 + 1u) * (size_t)nblk) : d0;
  __global const uint4* x4 = (__global const uint4*)(x_qs + (size_t)m * (size_t)cols);
  __global const float* xd = x_d + (size_t)m * (size_t)nblk;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (uint i = (uint)lane; i < n16; i += 16u) {
    uint b = i >> 1;
    uint4 xv = x4[i];
    float xdv = xd[b];
    int dp0 = dory_sdot16(w0[i], xv);
    acc0 = fma(dory_f16_to_f32(d0[b]) * xdv, (float)dp0, acc0);
    if (has1) {
      int dp1 = dory_sdot16(w1[i], xv);
      acc1 = fma(dory_f16_to_f32(d1[b]) * xdv, (float)dp1, acc1);
    }
  }
  acc0 = sub_group_reduce_add(acc0);
  if (has1) acc1 = sub_group_reduce_add(acc1);
  if (lane == 0) {
    uint stride = (out_stride > 0u) ? out_stride : rows;
    __global float* dst0 = y + (size_t)m * (size_t)stride + (size_t)(col_offset + r0);
    if (bias != 0) acc0 += bias[r0];
    dst0[0] = add_mode ? (dst0[0] + acc0) : acc0;
    if (has1) {
      if (bias != 0) acc1 += bias[r0 + 1u];
      dst0[1] = add_mode ? (dst0[1] + acc1) : acc1;
    }
  }
}

// Q8_0 SOA x Q8_1 Coalesced SLM-Staged Xe2 XMX DPAS.s8 GEMM (64M x 64N, Local 256).
// 16 subgroups = 4 N-tiles x 4 M-quarters (16 M-rows/sg -> 2 float8 accs, 0 spills @ GRF=128).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemm_q8_0_dpas(
    __global const uchar* w_qs,
    __global const ushort* w_d,
    __global const char* x_qs,
    __global const float* x_d,
    __global const float* bias,
    __global float* y,
    uint M,
    uint N,
    uint K,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= (int)N || m_tile >= (int)M) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int n_loc = (n_grp << 4) + lane;
  int gn = wg_n + n_loc;
  int active = (gn < (int)N);
  int m_base = m_tile + m_grp * 16;
  int m_rem = max(0, min(16, (int)M - m_base));
  int m_tile_rem = min(64, (int)M - m_tile);
  int nblk = (int)(K >> 5);
  int row_u32 = (int)(K >> 2);
  __global const uint* x_u32 = (__global const uint*)x_qs;

  __local short __attribute__((aligned(16))) sX[2][64][16];
  __local float sXd[2][64];
  __local uint __attribute__((aligned(16))) sW[2][8][64];
  __local float sWd[2][64];

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b0 = 0; b0 < nblk; b0 += 2) {
    int has_b1 = (b0 + 1 < nblk);
    // 64 N-rows x 4 uint4s = 256 uint4s -> 1 coalesced uint4/thr (64B cacheline per row).
    {
      int rw = tid >> 2;
      int u4 = tid & 3;
      int kb = u4 >> 1;
      int u0 = (u4 & 1) << 2;
      int rn = wg_n + rw;
      uint4 v = (rn < (int)N && (kb == 0 || has_b1))
          ? ((__global const uint4*)(w_qs + (size_t)rn * (size_t)K + (size_t)((b0 + kb) << 5)))[u4 & 1]
          : (uint4)(0u);
      sW[kb][u0 + 0][rw] = v.x;
      sW[kb][u0 + 1][rw] = v.y;
      sW[kb][u0 + 2][rw] = v.z;
      sW[kb][u0 + 3][rw] = v.w;
    }
    if (tid < 128) {
      int rw = tid >> 1;
      int kb = tid & 1;
      int rn = wg_n + rw;
      sWd[kb][rw] = (rn < (int)N && (kb == 0 || has_b1))
          ? dory_f16_to_f32(w_d[(size_t)rn * (size_t)nblk + (size_t)(b0 + kb)])
          : 0.0f;
    }
    // 64 M-rows x 4 uint4s = 256 uint4s -> 1 coalesced uint4/thr.
    {
      int mr = tid >> 2;
      int u4 = tid & 3;
      int kb = u4 >> 1;
      int half_u = u4 & 1;
      uint4 xv = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? *((__global const uint4*)(x_u32 + (size_t)(m_tile + mr) * (size_t)row_u32 +
                                      (size_t)((b0 + kb) << 3) + (size_t)(half_u << 2)))
          : (uint4)(0u);
      ((__local uint4*)sX[kb][mr])[half_u] = xv;
    }
    if (tid < 128) {
      int mr = tid >> 1;
      int kb = tid & 1;
      sXd[kb][mr] = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? x_d[(size_t)(m_tile + mr) * (size_t)nblk + (size_t)(b0 + kb)]
          : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (active && m_rem > 0) {
      int mb = m_grp * 16;
      int kb_lim = has_b1 ? 2 : 1;
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        if (kb >= kb_lim) break;
        int8 wv = as_int8((uint8)(
            sW[kb][0][n_loc], sW[kb][1][n_loc], sW[kb][2][n_loc], sW[kb][3][n_loc],
            sW[kb][4][n_loc], sW[kb][5][n_loc], sW[kb][6][n_loc], sW[kb][7][n_loc]));
        float dw = sWd[kb][n_loc];
        short8 a0 = (short8)(
            sX[kb][mb+0][lane], sX[kb][mb+1][lane], sX[kb][mb+2][lane], sX[kb][mb+3][lane],
            sX[kb][mb+4][lane], sX[kb][mb+5][lane], sX[kb][mb+6][lane], sX[kb][mb+7][lane]);
        int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, wv, (int8)(0));
        float8 d0 = (float8)(
            sXd[kb][mb+0], sXd[kb][mb+1], sXd[kb][mb+2], sXd[kb][mb+3],
            sXd[kb][mb+4], sXd[kb][mb+5], sXd[kb][mb+6], sXd[kb][mb+7]);
        acc0 = fma(d0 * dw, convert_float8(i0), acc0);
        if (m_rem > 8) {
          short8 a1 = (short8)(
              sX[kb][mb+8][lane],  sX[kb][mb+9][lane],  sX[kb][mb+10][lane], sX[kb][mb+11][lane],
              sX[kb][mb+12][lane], sX[kb][mb+13][lane], sX[kb][mb+14][lane], sX[kb][mb+15][lane]);
          int8 i1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, wv, (int8)(0));
          float8 d1 = (float8)(
              sXd[kb][mb+8],  sXd[kb][mb+9],  sXd[kb][mb+10], sXd[kb][mb+11],
              sXd[kb][mb+12], sXd[kb][mb+13], sXd[kb][mb+14], sXd[kb][mb+15]);
          acc1 = fma(d1 * dw, convert_float8(i1), acc1);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (active && m_rem > 0) {
    uint stride = (out_stride > 0u) ? out_stride : N;
    float bv = (bias != 0) ? bias[gn] : 0.0f;
    float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      size_t oi = (size_t)(m_base + i) * (size_t)stride + (size_t)(col_offset + (uint)gn);
      float v = a0[i] + bv;
      y[oi] = add_mode ? (y[oi] + v) : v;
    }
    if (m_rem > 8) {
      float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
      for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {
        size_t oi = (size_t)(m_base + 8 + i) * (size_t)stride + (size_t)(col_offset + (uint)gn);
        float v = a1[i] + bv;
        y[oi] = add_mode ? (y[oi] + v) : v;
      }
    }
  }
}

// ===========================================================================
// 3. Native FTQ2 Linear Kernels (code_id 0..5 including T5P5=5)
// ===========================================================================

// Register-only 128-pt FWHT + SUH sign-flip + symmetric int8 quantizer.
// Grid: (ceil((K_pad / 128) / 8), M, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_fitq2_prep_x(
    __global const float* x_f32,
    __global const uchar* suh_bits,
    __global char* x_q8,
    __global float2* x_ds,
    uint M,
    uint logical_K,
    uint K_pad) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int blk = (int)get_group_id(0) * 8 + sg;
  uint m = (uint)get_group_id(1);
  if (m >= M || (uint)(blk << 7) >= K_pad) return;

  int c0 = (blk << 7) + (lane << 3);
  __global const float* xm = x_f32 + (size_t)m * (size_t)logical_K;
  float v[8];
  if ((uint)(c0 + 7) < logical_K) {
    float4 a = vload4(0, xm + c0);
    float4 b = vload4(1, xm + c0);
    if (suh_bits != 0) {
      uchar sb = suh_bits[c0 >> 3];
      v[0] = (sb & 1u) ? -a.x : a.x;
      v[1] = (sb & 2u) ? -a.y : a.y;
      v[2] = (sb & 4u) ? -a.z : a.z;
      v[3] = (sb & 8u) ? -a.w : a.w;
      v[4] = (sb & 16u) ? -b.x : b.x;
      v[5] = (sb & 32u) ? -b.y : b.y;
      v[6] = (sb & 64u) ? -b.z : b.z;
      v[7] = (sb & 128u) ? -b.w : b.w;
    } else {
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      float val = ((uint)c < logical_K) ? xm[c] : 0.0f;
      v[i] = (suh_bits != 0 && (uint)c < logical_K) ? (val * dory_suh_sign_at(suh_bits, c)) : val;
    }
  }

  if (suh_bits != 0) {
    dory_fwht128_simd16(v, lane);
  }

  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmax(amax, fabs(v[i]));
  amax = sub_group_reduce_max(amax);

  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = clamp((int)rint(v[i] * inv_d), -127, 127);
    q[i] = qi;
    qsum += qi;
  }
  qsum = sub_group_reduce_add(qsum);

  uint n_ksup = K_pad >> 7;
  if (lane == 0) {
    x_ds[(size_t)m * (size_t)n_ksup + (size_t)blk] = (float2)(d, d * (float)qsum);
  }
  uint pk0 = ((uint)q[0] & 0xFFu) | (((uint)q[1] & 0xFFu) << 8u) |
             (((uint)q[2] & 0xFFu) << 16u) | (((uint)q[3] & 0xFFu) << 24u);
  uint pk1 = ((uint)q[4] & 0xFFu) | (((uint)q[5] & 0xFFu) << 8u) |
             (((uint)q[6] & 0xFFu) << 16u) | (((uint)q[7] & 0xFFu) << 24u);
  __global uint2* dst = (__global uint2*)(x_q8 + (size_t)m * (size_t)K_pad + (size_t)c0);
  *dst = (uint2)(pk0, pk1);
}

#define DORY_FITQ2_M1_EVAL_SLM(SW_PTR, TW_U32, AX_VEC, DEC_CALL, ISUM)                        \
  do {                                                                                        \
    uint4 _lo, _hi;                                                                           \
    __local const uint* _t;                                                                   \
    _t = (SW_PTR) + 0u * (TW_U32); _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));         \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s0, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 2u * (TW_U32); _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));         \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s1, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 4u * (TW_U32); _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));         \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s2, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 6u * (TW_U32); _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));         \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s3, as_int8((uint8)(_lo, _hi)), (ISUM)); \
  } while (0)

// Specialized T5P5 (code_id=5) M=1 XMX DPAS.8x1 GEMV (2 tile-rows = 32 outputs/WG, 8 K-splits).
// Grid: (ceil((rows >> 4) / 2), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_fitq2_t5p5(
    __global const uint* tiles,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  uint tiles_r = rows >> 4;
  uint tr0 = (uint)get_group_id(0) << 1;
  uint m = (uint)get_group_id(1);
  if (tr0 >= tiles_r || m >= batch) return;
  uint tr1 = tr0 + 1u;
  int has_t1 = (tr1 < tiles_r);

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint n_ksup = K_pad >> 7;
  size_t row_stride = (size_t)(K_pad >> 4) * 44u;
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : rt0;
  __global const ushort* x_u16 = (__global const ushort*)(x_q8 + (size_t)m * (size_t)K_pad);
  __global const float2* xm_ds = x_ds + (size_t)m * (size_t)n_ksup;

  __local uint __attribute__((aligned(16))) s_w[2][8][352];
  __local uint* sw0 = s_w[0][sg];
  __local uint* sw1 = s_w[1][sg];

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  #define _DEC_T5P5(P) dory_fitq2_dec16_t5p5_slm((P), (uint)lane)
  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = (uint)sg; ks < n_ksup; ks += 8u) {
    dory_fitq2_copy_ksup_t5p5_to_slm(sw0, rt0 + (size_t)ks * 352u, lane);
    if (has_t1) dory_fitq2_copy_ksup_t5p5_to_slm(sw1, rt1 + (size_t)ks * 352u, lane);
    float2 ds = xm_ds[ks];
    short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + ((size_t)ks << 6)));
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    int isum0 = 0;
    DORY_FITQ2_M1_EVAL_SLM(sw0, 44u, ax, _DEC_T5P5, isum0);
    acc0 = fma(ds.x, (float)isum0, acc0);
    if (has_t1) {
      int isum1 = 0;
      DORY_FITQ2_M1_EVAL_SLM(sw1, 44u, ax, _DEC_T5P5, isum1);
      acc1 = fma(ds.x, (float)isum1, acc1);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _DEC_T5P5

  __local float s_red[2][8][16];
  s_red[0][sg][lane] = acc0;
  s_red[1][sg][lane] = acc1;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint stride = (out_stride > 0u) ? out_stride : rows;
  if (sg == 0) {
    float sum0 = s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane]
               + s_red[0][4][lane] + s_red[0][5][lane] + s_red[0][6][lane] + s_red[0][7][lane];
    uint n0 = (tr0 << 4) + (uint)lane;
    if (n0 < rows) {
      float v0 = sum0 * s_eff[n0] + ((bias != 0) ? bias[n0] : 0.0f);
      size_t oi = (size_t)m * (size_t)stride + (size_t)(col_offset + n0);
      y[oi] = add_mode ? (y[oi] + v0) : v0;
    }
  } else if (sg == 1 && has_t1) {
    float sum1 = s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane]
               + s_red[1][4][lane] + s_red[1][5][lane] + s_red[1][6][lane] + s_red[1][7][lane];
    uint n1 = (tr1 << 4) + (uint)lane;
    if (n1 < rows) {
      float v1 = sum1 * s_eff[n1] + ((bias != 0) ? bias[n1] : 0.0f);
      size_t oi = (size_t)m * (size_t)stride + (size_t)(col_offset + n1);
      y[oi] = add_mode ? (y[oi] + v1) : v1;
    }
  }
}

// Generic FTQ2 (code_id 0..5: T2/T2P5/T3/T3P5/T1P5/T5P5) M=1 XMX DPAS.8x1 GEMV.
// Uses 1 tile-row (16 outputs) per WG so GRF pressure stays low (0 spills @ GRF=128).
// Grid: (rows >> 4, batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_fitq2_gen(
    __global const uint* tiles,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint code_id,
    float centre_f32,
    uint add_mode) {
  uint tiles_r = rows >> 4;
  uint tr = (uint)get_group_id(0);
  uint m = (uint)get_group_id(1);
  if (tr >= tiles_r || m >= batch) return;

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint n_ksup = K_pad >> 7;
  uint tw_u32 = dory_fitq2_tile_words(code_id);
  uint sup_u32 = tw_u32 << 3;
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  __global const uint* rt = tiles + (size_t)tr * row_stride;
  __global const ushort* x_u16 = (__global const ushort*)(x_q8 + (size_t)m * (size_t)K_pad);
  __global const float2* xm_ds = x_ds + (size_t)m * (size_t)n_ksup;
  float k_bias = (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);

  __local uint __attribute__((aligned(16))) s_w[8][352];
  __local uint* sw = s_w[sg];
  DoryFitq2WinParams wp = dory_fitq2_make_win_params_cid(code_id, (uint)lane);

  float acc = 0.0f;
  float bias_sum = 0.0f;
  #define _DEC_GEN(P) dory_fitq2_dec16_gen_slm((P), code_id, wp, (uint)lane)
  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = (uint)sg; ks < n_ksup; ks += 8u) {
    dory_fitq2_copy_ksup_to_slm(sw, rt + (size_t)ks * (size_t)sup_u32, sup_u32, lane);
    float2 ds = xm_ds[ks];
    short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + ((size_t)ks << 6)));
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    int isum = 0;
    DORY_FITQ2_M1_EVAL_SLM(sw, tw_u32, ax, _DEC_GEN, isum);
    acc = fma(ds.x, (float)isum, acc);
    if (k_bias != 0.0f) bias_sum += ds.y;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _DEC_GEN
  if (k_bias != 0.0f) acc = fma(k_bias, bias_sum, acc);

  __local float s_red[8][16];
  s_red[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float sum = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
              + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
    uint out_n = (tr << 4) + (uint)lane;
    if (out_n < rows) {
      float v = sum * s_eff[out_n] + ((bias != 0) ? bias[out_n] : 0.0f);
      uint stride = (out_stride > 0u) ? out_stride : rows;
      size_t oi = (size_t)m * (size_t)stride + (size_t)(col_offset + out_n);
      y[oi] = add_mode ? (y[oi] + v) : v;
    }
  }
}

// Unpack T5P5 (code_id=5) trellis tiles ONCE into DPAS-ready int8 tile layout:
//   w_i8_u4[ (tr * (K_pad >> 4) + ks * 8 + S) * 16 + lane ] = 16 int8 weights (row lane, K-tile S).
// Total footprint = rows * K_pad bytes (<= 36 MiB for Dory2 12288x3072), 100% coalesced writes.
// 8 subgroups/WG, 1 subgroup per (tr, ks) superblock -> 0 WG barriers, 0 spills @ GRF=128.
// Grid: (ceil((K_pad >> 7) / 8), rows >> 4, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_unpack_t5p5_i8(
    __global const uint* tiles,
    __global uint4* w_i8_u4,
    uint tiles_r,
    uint K_pad) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint n_ksup = K_pad >> 7;
  uint ks = (uint)get_group_id(0) * 8u + (uint)sg;
  uint tr = (uint)get_group_id(1);
  if (tr >= tiles_r || ks >= n_ksup) return;

  size_t src_row_stride = (size_t)(K_pad >> 4) * 44u;
  __global const uint* src = tiles + (size_t)tr * src_row_stride + (size_t)ks * 352u;

  __local uint __attribute__((aligned(16))) s_w[8][352];
  __local uint* sw = s_w[sg];
  dory_fitq2_copy_ksup_t5p5_to_slm(sw, src, lane);
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);

  // Each tr has (K_pad >> 4) tiles of 16 uint4s = K_pad uint4s; each ks has 8 * 16 = 128 uint4s.
  __global uint4* dst = w_i8_u4 + (size_t)tr * (size_t)K_pad + ((size_t)ks << 7);
  #pragma unroll
  for (uint S = 0u; S < 8u; ++S) {
    dst[(size_t)(S << 4) + (size_t)lane] = dory_fitq2_dec16_t5p5_slm(sw + S * 44u, (uint)lane);
  }
}

// Pure INT8 XMX DPAS.s8 GEMM consuming unpacked T5P5 tiles from k_dory2_unpack_t5p5_i8.
// 0.0-ULP bit-identical to k_dory2_gemm_fitq2_t5p5_dpas with ZERO trellis bit-unpack ALU!
// Tile: BM=64, BN=64 (4 N-tiles x 4 M-quarters, 16 M-rows/sg = 2x 8x16 DPAS reusing bv), BK=128.
// 8.25 KiB SLM (X only; W streams directly coalesced from L2) -> 0 spills!
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemm_i8_dpas(
    __global const uint4* w_i8_u4,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  uint m_tile = (uint)get_group_id(1) * 64u;
  uint tiles_r = rows >> 4;
  uint tr_base = (uint)get_group_id(0) * 4u;
  if (m_tile >= batch || tr_base >= tiles_r) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  uint tr = tr_base + (uint)n_grp;
  int has_row = (tr < tiles_r);
  uint m_base = m_tile + (uint)(m_grp * 16);
  int m_rem = max(0, min(16, (int)batch - (int)m_base));
  uint m_tile_rem = min(64u, batch - m_tile);
  uint n_ksup = K_pad >> 7;
  __global const uint4* w_row = has_row ? (w_i8_u4 + (size_t)tr * (size_t)K_pad) : 0;

  __local ushort __attribute__((aligned(16))) sXq[64][64];
  __local float sXds[64];

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  int mr0 = tid >> 3;  // 0..31
  int c8 = tid & 7;    // 0..7

  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = 0u; ks < n_ksup; ++ks) {
    // 64 rows x 8 uint4s (128 B/row) = 512 uint4s -> 2 coalesced uint4/thr!
    {
      uint4 xv0 = ((uint)mr0 < m_tile_rem)
          ? *((__global const uint4*)(x_q8 + (size_t)(m_tile + (uint)mr0) * (size_t)K_pad +
                                      ((size_t)ks << 7) + ((size_t)c8 << 4)))
          : (uint4)(0u);
      ((__local uint4*)sXq[mr0])[c8] = xv0;
      int mr1 = mr0 + 32;
      uint4 xv1 = ((uint)mr1 < m_tile_rem)
          ? *((__global const uint4*)(x_q8 + (size_t)(m_tile + (uint)mr1) * (size_t)K_pad +
                                      ((size_t)ks << 7) + ((size_t)c8 << 4)))
          : (uint4)(0u);
      ((__local uint4*)sXq[mr1])[c8] = xv1;
    }
    if (tid < 64) {
      sXds[tid] = ((uint)tid < m_tile_rem)
          ? x_ds[(size_t)(m_tile + (uint)tid) * (size_t)n_ksup + (size_t)ks].x
          : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (has_row && m_rem > 0) {
      __global const uint4* w_ks = w_row + ((size_t)ks << 7);
      int mb = m_grp * 16;
      int8 isum0 = (int8)(0);
      int8 isum1 = (int8)(0);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint4 lo = w_ks[(size_t)(c << 5) + (size_t)lane];
        uint4 hi = w_ks[(size_t)((c << 5) + 16) + (size_t)lane];
        int8 bv = as_int8((uint8)(lo, hi));
        int kc = (c << 4) + lane;
        short8 av0 = as_short8((ushort8)(
            sXq[mb+0][kc], sXq[mb+1][kc], sXq[mb+2][kc], sXq[mb+3][kc],
            sXq[mb+4][kc], sXq[mb+5][kc], sXq[mb+6][kc], sXq[mb+7][kc]));
        isum0 = intel_sub_group_i8_i8_matrix_mad_k32(av0, bv, isum0);
        if (m_rem > 8) {
          short8 av1 = as_short8((ushort8)(
              sXq[mb+8][kc],  sXq[mb+9][kc],  sXq[mb+10][kc], sXq[mb+11][kc],
              sXq[mb+12][kc], sXq[mb+13][kc], sXq[mb+14][kc], sXq[mb+15][kc]));
          isum1 = intel_sub_group_i8_i8_matrix_mad_k32(av1, bv, isum1);
        }
      }
      float8 dv0 = (float8)(
          sXds[mb+0], sXds[mb+1], sXds[mb+2], sXds[mb+3],
          sXds[mb+4], sXds[mb+5], sXds[mb+6], sXds[mb+7]);
      acc0 = fma(dv0, convert_float8(isum0), acc0);
      if (m_rem > 8) {
        float8 dv1 = (float8)(
            sXds[mb+8],  sXds[mb+9],  sXds[mb+10], sXds[mb+11],
            sXds[mb+12], sXds[mb+13], sXds[mb+14], sXds[mb+15]);
        acc1 = fma(dv1, convert_float8(isum1), acc1);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (has_row && m_rem > 0) {
    uint out_n = (tr << 4) + (uint)lane;
    if (out_n < rows) {
      uint stride = (out_stride > 0u) ? out_stride : rows;
      float sc = s_eff[out_n];
      float bi = (bias != 0) ? bias[out_n] : 0.0f;
      float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
      for (int i = 0; i < 8 && i < m_rem; ++i) {
        size_t oi = (size_t)(m_base + (uint)i) * (size_t)stride + (size_t)(col_offset + out_n);
        float v = fma(sc, a0[i], bi);
        y[oi] = add_mode ? (y[oi] + v) : v;
      }
      if (m_rem > 8) {
        float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
        for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {
          size_t oi = (size_t)(m_base + 8u + (uint)i) * (size_t)stride + (size_t)(col_offset + out_n);
          float v = fma(sc, a1[i], bi);
          y[oi] = add_mode ? (y[oi] + v) : v;
        }
      }
    }
  }
}

// Specialized T5P5 (code_id=5) M>=2 Tiled XMX DPAS.s8 Prefill GEMM.
// Tile: BM=32, BN=64 (4 N-tiles), BK=128 (1 K_SUPER); Local: 256 (4 N x 4 M = 8 M-rows/sg).
// Compact 9.9 KiB SLM, single float8 acc/lane -> 0 spills guaranteed!
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemm_fitq2_t5p5_dpas(
    __global const uint* tiles,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  uint m_tile = (uint)get_group_id(1) * 32u;
  uint tiles_r = rows >> 4;
  uint tr_base = (uint)get_group_id(0) * 4u;
  if (m_tile >= batch || tr_base >= tiles_r) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  uint tr = tr_base + (uint)n_grp;
  int has_row = (tr < tiles_r);
  uint m_base = m_tile + (uint)(m_grp * 8);
  int m_rem = max(0, min(8, (int)batch - (int)m_base));
  uint m_tile_rem = min(32u, batch - m_tile);
  uint n_ksup = K_pad >> 7;
  size_t row_stride = (size_t)(K_pad >> 4) * 44u;

  __local ushort __attribute__((aligned(16))) sXq[32][64];
  __local float2 sXds[32];
  __local uint __attribute__((aligned(16))) sW[4][352];

  float8 acc = (float8)(0.0f);

  // Thread mapping for cooperative sW load: 4 N-tiles x 64 threads/tile!
  int w_tile = tid >> 6;  // 0..3
  int w_lane = tid & 63;  // 0..63
  uint w_tr = tr_base + (uint)w_tile;
  int w_has = (w_tr < tiles_r);
  __global const uint* w_rt = w_has ? (tiles + (size_t)w_tr * row_stride) : 0;

  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = 0u; ks < n_ksup; ++ks) {
    // 32 rows x 8 uint4s (128 bytes) = 256 uint4s -> 1 coalesced uint4/thr!
    {
      int mr = tid >> 3;
      int c8 = tid & 7;
      uint4 xv = ((uint)mr < m_tile_rem)
          ? *((__global const uint4*)(x_q8 + (size_t)(m_tile + (uint)mr) * (size_t)K_pad +
                                      ((size_t)ks << 7) + ((size_t)c8 << 4)))
          : (uint4)(0u);
      ((__local uint4*)sXq[mr])[c8] = xv;
    }
    if (tid < 32) {
      sXds[tid] = ((uint)tid < m_tile_rem)
          ? x_ds[(size_t)(m_tile + (uint)tid) * (size_t)n_ksup + (size_t)ks]
          : (float2)(0.0f, 0.0f);
    }
    if (w_has) {
      __global const uint* src = w_rt + (size_t)ks * 352u;
      for (int u = w_lane; u < 352; u += 64) {
        sW[w_tile][u] = src[u];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (has_row && m_rem > 0) {
      __local const uint* sw = sW[n_grp];
      int mb = m_grp * 8;
      int8 isum = (int8)(0);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        __local const uint* ta = sw + (size_t)(c * 2) * 44u;
        uint4 lo = dory_fitq2_dec16_t5p5_slm(ta, (uint)lane);
        uint4 hi = dory_fitq2_dec16_t5p5_slm(ta + 44u, (uint)lane);
        int8 bv = as_int8((uint8)(lo, hi));
        int kc = (c << 4) + lane;
        short8 av = as_short8((ushort8)(
            sXq[mb+0][kc], sXq[mb+1][kc], sXq[mb+2][kc], sXq[mb+3][kc],
            sXq[mb+4][kc], sXq[mb+5][kc], sXq[mb+6][kc], sXq[mb+7][kc]));
        isum = intel_sub_group_i8_i8_matrix_mad_k32(av, bv, isum);
      }
      float8 dv = (float8)(
          sXds[mb+0].x, sXds[mb+1].x, sXds[mb+2].x, sXds[mb+3].x,
          sXds[mb+4].x, sXds[mb+5].x, sXds[mb+6].x, sXds[mb+7].x);
      acc = fma(dv, convert_float8(isum), acc);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (has_row && m_rem > 0) {
    uint out_n = (tr << 4) + (uint)lane;
    if (out_n < rows) {
      uint stride = (out_stride > 0u) ? out_stride : rows;
      float sc = s_eff[out_n];
      float bi = (bias != 0) ? bias[out_n] : 0.0f;
      float a[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
      for (int i = 0; i < 8 && i < m_rem; ++i) {
        size_t oi = (size_t)(m_base + (uint)i) * (size_t)stride + (size_t)(col_offset + out_n);
        float v = fma(sc, a[i], bi);
        y[oi] = add_mode ? (y[oi] + v) : v;
      }
    }
  }
}

// Generic FTQ2 (code_id 0..5) M>=2 Tiled XMX DPAS.s8 Prefill GEMM.
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemm_fitq2_gen_dpas(
    __global const uint* tiles,
    __global const float* s_eff,
    __global const char* x_q8,
    __global const float2* x_ds,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint K_pad,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint code_id,
    float centre_f32,
    uint add_mode) {
  uint m_tile = (uint)get_group_id(1) * 32u;
  uint tiles_r = rows >> 4;
  uint tr_base = (uint)get_group_id(0) * 4u;
  if (m_tile >= batch || tr_base >= tiles_r) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  uint tr = tr_base + (uint)n_grp;
  int has_row = (tr < tiles_r);
  uint m_base = m_tile + (uint)(m_grp * 8);
  int m_rem = max(0, min(8, (int)batch - (int)m_base));
  uint m_tile_rem = min(32u, batch - m_tile);
  uint n_ksup = K_pad >> 7;
  uint tw_u32 = dory_fitq2_tile_words(code_id);
  uint sup_u32 = tw_u32 << 3;
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  float k_bias = (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);

  __local ushort __attribute__((aligned(16))) sXq[32][64];
  __local float2 sXds[32];
  __local uint __attribute__((aligned(16))) sW[4][352];

  DoryFitq2WinParams wp = dory_fitq2_make_win_params_cid(code_id, (uint)lane);
  float8 acc = (float8)(0.0f);

  int w_tile = tid >> 6;
  int w_lane = tid & 63;
  uint w_tr = tr_base + (uint)w_tile;
  int w_has = (w_tr < tiles_r);
  __global const uint* w_rt = w_has ? (tiles + (size_t)w_tr * row_stride) : 0;

  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = 0u; ks < n_ksup; ++ks) {
    {
      int mr = tid >> 3;
      int c8 = tid & 7;
      uint4 xv = ((uint)mr < m_tile_rem)
          ? *((__global const uint4*)(x_q8 + (size_t)(m_tile + (uint)mr) * (size_t)K_pad +
                                      ((size_t)ks << 7) + ((size_t)c8 << 4)))
          : (uint4)(0u);
      ((__local uint4*)sXq[mr])[c8] = xv;
    }
    if (tid < 32) {
      sXds[tid] = ((uint)tid < m_tile_rem)
          ? x_ds[(size_t)(m_tile + (uint)tid) * (size_t)n_ksup + (size_t)ks]
          : (float2)(0.0f, 0.0f);
    }
    if (w_has) {
      __global const uint* src = w_rt + (size_t)ks * (size_t)sup_u32;
      for (uint u = (uint)w_lane; u < sup_u32; u += 64u) {
        sW[w_tile][u] = src[u];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (has_row && m_rem > 0) {
      __local const uint* sw = sW[n_grp];
      int mb = m_grp * 8;
      int8 isum = (int8)(0);
      __attribute__((opencl_unroll_hint(1)))
      for (int c = 0; c < 4; ++c) {
        __local const uint* ta = sw + (size_t)(c * 2) * (size_t)tw_u32;
        uint4 lo = dory_fitq2_dec16_gen_slm(ta, code_id, wp, (uint)lane);
        uint4 hi = dory_fitq2_dec16_gen_slm(ta + tw_u32, code_id, wp, (uint)lane);
        int8 bv = as_int8((uint8)(lo, hi));
        int kc = (c << 4) + lane;
        short8 av = as_short8((ushort8)(
            sXq[mb+0][kc], sXq[mb+1][kc], sXq[mb+2][kc], sXq[mb+3][kc],
            sXq[mb+4][kc], sXq[mb+5][kc], sXq[mb+6][kc], sXq[mb+7][kc]));
        isum = intel_sub_group_i8_i8_matrix_mad_k32(av, bv, isum);
      }
      float8 dv = (float8)(
          sXds[mb+0].x, sXds[mb+1].x, sXds[mb+2].x, sXds[mb+3].x,
          sXds[mb+4].x, sXds[mb+5].x, sXds[mb+6].x, sXds[mb+7].x);
      acc = fma(dv, convert_float8(isum), acc);
      if (k_bias != 0.0f) {
        float8 yv = (float8)(
            sXds[mb+0].y, sXds[mb+1].y, sXds[mb+2].y, sXds[mb+3].y,
            sXds[mb+4].y, sXds[mb+5].y, sXds[mb+6].y, sXds[mb+7].y);
        acc = fma((float8)(k_bias), yv, acc);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (has_row && m_rem > 0) {
    uint out_n = (tr << 4) + (uint)lane;
    if (out_n < rows) {
      uint stride = (out_stride > 0u) ? out_stride : rows;
      float sc = s_eff[out_n];
      float bi = (bias != 0) ? bias[out_n] : 0.0f;
      float a[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
      for (int i = 0; i < 8 && i < m_rem; ++i) {
        size_t oi = (size_t)(m_base + (uint)i) * (size_t)stride + (size_t)(col_offset + out_n);
        float v = fma(sc, a[i], bi);
        y[oi] = add_mode ? (y[oi] + v) : v;
      }
    }
  }
}

// ===========================================================================
// 4. LM Head Exact Slice & Option Gather (BOTH BF16 and Q8_0 SOA!)
// ===========================================================================

// BF16 exact-slice overlay into logits[batch, vocab].
// Grid: (ceil(n_slice / 8), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_exact_slice_bf16(
    __global const ushort* slice_w_bf16,
    __global const int* slice_token_ids,
    __global const float* x,
    __global float* logits,
    uint n_slice,
    uint cols,
    uint vocab,
    uint batch) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint s_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  uint m = (uint)get_group_id(1);
  if (s_idx >= n_slice || m >= batch) return;

  __global const uint4* wv = (__global const uint4*)(slice_w_bf16 + (size_t)s_idx * (size_t)cols);
  __global const float4* xv = (__global const float4*)(x + (size_t)m * (size_t)cols);
  uint n_vec = cols >> 3;
  float acc = 0.0f;
  for (uint v = (uint)lane; v < n_vec; v += 16u) {
    uint4 p = wv[v];
    float4 x0 = xv[v * 2u];
    float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory_bf16_to_f32((ushort)(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.x >> 16u)), x0.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y >> 16u)), x0.w, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z >> 16u)), x1.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w >> 16u)), x1.w, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) {
    int tok = slice_token_ids[s_idx];
    if (tok >= 0 && (uint)tok < vocab) {
      logits[(size_t)m * (size_t)vocab + (size_t)(uint)tok] = acc;
    }
  }
}

// Fast BF16 option-slice gather from lm_head[vocab, cols] into compact out_logits[n_opts].
// Grid: (ceil(n_opts / 8), 1, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_gather_bf16(
    __global const ushort* lm_head_bf16,
    __global const int* option_token_ids,
    __global const float* x,
    __global float* out_logits,
    uint n_opts,
    uint cols,
    uint vocab) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint o_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  if (o_idx >= n_opts) return;

  int tok = option_token_ids[o_idx];
  if (tok < 0 || (uint)tok >= vocab) {
    if (lane == 0) out_logits[o_idx] = -1e30f;
    return;
  }

  __global const uint4* wv = (__global const uint4*)(lm_head_bf16 + (size_t)(uint)tok * (size_t)cols);
  __global const float4* xv = (__global const float4*)x;
  uint n_vec = cols >> 3;
  float acc = 0.0f;
  for (uint v = (uint)lane; v < n_vec; v += 16u) {
    uint4 p = wv[v];
    float4 x0 = xv[v * 2u];
    float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory_bf16_to_f32((ushort)(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.x >> 16u)), x0.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y >> 16u)), x0.w, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z >> 16u)), x1.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w >> 16u)), x1.w, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out_logits[o_idx] = acc;
}

// Q8_0 SOA exact-slice overlay into logits[batch, vocab].
// Grid: (ceil(n_slice / 8), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_exact_slice_q8_0(
    __global const uchar* slice_w_qs,
    __global const ushort* slice_w_d,
    __global const int* slice_token_ids,
    __global const char* x_qs,
    __global const float* x_d,
    __global float* logits,
    uint n_slice,
    uint cols,
    uint vocab,
    uint batch) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint s_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  uint m = (uint)get_group_id(1);
  if (s_idx >= n_slice || m >= batch) return;

  uint n16 = cols >> 4;
  uint nblk = cols >> 5;
  __global const uint4* wv = (__global const uint4*)(slice_w_qs + (size_t)s_idx * (size_t)cols);
  __global const ushort* wd = slice_w_d + (size_t)s_idx * (size_t)nblk;
  __global const uint4* x4 = (__global const uint4*)(x_qs + (size_t)m * (size_t)cols);
  __global const float* xd = x_d + (size_t)m * (size_t)nblk;

  float acc = 0.0f;
  for (uint i = (uint)lane; i < n16; i += 16u) {
    uint b = i >> 1;
    int dp = dory_sdot16(wv[i], x4[i]);
    acc = fma(dory_f16_to_f32(wd[b]) * xd[b], (float)dp, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) {
    int tok = slice_token_ids[s_idx];
    if (tok >= 0 && (uint)tok < vocab) {
      logits[(size_t)m * (size_t)vocab + (size_t)(uint)tok] = acc;
    }
  }
}

// Fast Q8_0 SOA option-slice gather from lm_head[vocab, cols] into compact out_logits[n_opts].
// Bit-exact parity with full Q8_0 lm_head at < 0.02 ms!
// Grid: (ceil(n_opts / 8), 1, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_gather_q8_0(
    __global const uchar* lm_head_qs,
    __global const ushort* lm_head_d,
    __global const int* option_token_ids,
    __global const char* x_qs,
    __global const float* x_d,
    __global float* out_logits,
    uint n_opts,
    uint cols,
    uint vocab) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint o_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  if (o_idx >= n_opts) return;

  int tok = option_token_ids[o_idx];
  if (tok < 0 || (uint)tok >= vocab) {
    if (lane == 0) out_logits[o_idx] = -1e30f;
    return;
  }

  uint n16 = cols >> 4;
  uint nblk = cols >> 5;
  __global const uint4* wv = (__global const uint4*)(lm_head_qs + (size_t)(uint)tok * (size_t)cols);
  __global const ushort* wd = lm_head_d + (size_t)(uint)tok * (size_t)nblk;
  __global const uint4* x4 = (__global const uint4*)x_qs;

  float acc = 0.0f;
  for (uint i = (uint)lane; i < n16; i += 16u) {
    uint b = i >> 1;
    int dp = dory_sdot16(wv[i], x4[i]);
    acc = fma(dory_f16_to_f32(wd[b]) * x_d[b], (float)dp, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out_logits[o_idx] = acc;
}

// ===========================================================================
// 5. Structural, Loop Conditioning & Activation Kernels
// ===========================================================================

// RMSNorm: y[m, j] = x[m, j] * rsqrt(mean(x^2) + eps) * w[j].
// Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_rmsnorm(
    __global const float* x,
    __global const float* w,
    __global float* y,
    uint M,
    uint D,
    float eps) {
  uint m = (uint)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  __global const float* xm = x + (size_t)m * (size_t)D;
  __global float* ym = y + (size_t)m * (size_t)D;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < D; j += 256u) {
    float v = xm[j];
    sq = fma(v, v, sq);
  }
  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / (float)D + eps);
  for (uint j = (uint)tid; j < D; j += 256u) {
    ym[j] = xm[j] * inv * w[j];
  }
}

// Affine loop modulation: out[m, j] = (1 + gamma[j]) * normed[m, j] + beta[j].
// Grid: (ceil(M * D / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_affine_mod(
    __global const float* normed,
    __global const float* gamma,
    __global const float* beta,
    __global float* out,
    uint M,
    uint D) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total = M * D;
  if (idx >= total) return;
  uint j = idx % D;
  out[idx] = fma(1.0f + gamma[j], normed[idx], beta[j]);
}

// Adapter gate scale: x[m, r] *= adapter_gate[r].
// Grid: (ceil(M * rank / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_adapter_scale(
    __global float* x,
    __global const float* adapter_gate,
    uint M,
    uint rank) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total = M * rank;
  if (idx >= total) return;
  x[idx] *= adapter_gate[idx % rank];
}

// Gated residual add: out[m, j] = x[m, j] + (1 + gate[j]) * y[m, j].
// Grid: (ceil(M * D / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gated_residual(
    __global const float* x,
    __global const float* y,
    __global const float* gate,
    __global float* out,
    uint M,
    uint D) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total = M * D;
  if (idx >= total) return;
  uint j = idx % D;
  out[idx] = fma(1.0f + gate[j], y[idx], x[idx]);
}

// Elementwise add: out[i] = a[i] + b[i].
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_add(
    __global const float* a,
    __global const float* b,
    __global float* out,
    uint n) {
  uint i = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  if (i < n) out[i] = a[i] + b[i];
}

// ReLU-squared in-place: x[i] = max(0, x[i])^2.
// Grid: (ceil(n / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_relu2(
    __global float* x,
    uint n) {
  uint i = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  if (i < n) {
    float r = fmax(0.0f, x[i]);
    x[i] = r * r;
  }
}

// ===========================================================================
// 6. Exact Dory 2.0 GDP (Gated DeltaProduct) Kernels (FP32 State)
// ===========================================================================

// Causal depthwise conv1d (k=4) + SiLU + 3-token conv state update.
// Grid: (ceil(channels / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gdp_conv1d_silu(
    __global const float* raw,
    __global const float* conv_w,
    __global float* conv_state,
    __global float* conv_out,
    uint T,
    uint channels) {
  uint ch = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  if (ch >= channels) return;

  __global const float* w = conv_w + (size_t)ch * 4u;
  float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  float s0 = conv_state[(size_t)0u * (size_t)channels + (size_t)ch];
  float s1 = conv_state[(size_t)1u * (size_t)channels + (size_t)ch];
  float s2 = conv_state[(size_t)2u * (size_t)channels + (size_t)ch];

  for (uint t = 0u; t < T; ++t) {
    float cur = raw[(size_t)t * (size_t)channels + (size_t)ch];
    float acc = fma(cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
    conv_out[(size_t)t * (size_t)channels + (size_t)ch] = dory_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }

  conv_state[(size_t)0u * (size_t)channels + (size_t)ch] = s0;
  conv_state[(size_t)1u * (size_t)channels + (size_t)ch] = s1;
  conv_state[(size_t)2u * (size_t)channels + (size_t)ch] = s2;
}

// L2-normalize q (8 heads x 64, scale 1/(sqrt(sq+1e-6)*8)) and
// k (3*8 heads x 64, scale 1/sqrt(sq+1e-6)) from conv_out[T, channels].
// Grid: (32, T, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gdp_qk_norm(
    __global const float* conv_out,
    __global float* q_norm,
    __global float* k_norm,
    uint T,
    uint channels,
    uint k_offset,
    uint q_offset) {
  uint head = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (t >= T) return;
  uint d = (uint)get_local_id(0);
  uint sg = d >> 4;
  uint lane = d & 15u;

  __local float s_sg[4];
  __global const float* src_row = conv_out + (size_t)t * (size_t)channels;
  int is_q = (head < 8u);
  float x = is_q ? src_row[q_offset + head * 64u + d]
                 : src_row[k_offset + (head - 8u) * 64u + d];

  float sq = sub_group_reduce_add(x * x);
  if (lane == 0u) s_sg[sg] = sq;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total_sq = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3];
  float scale = is_q ? (rsqrt(total_sq + 1e-6f) * 0.125f) : rsqrt(total_sq + 1e-6f);
  float y = x * scale;

  if (is_q) {
    q_norm[((size_t)t * 8u + (size_t)head) * 64u + (size_t)d] = y;
  } else {
    k_norm[((size_t)t * 24u + (size_t)(head - 8u)) * 64u + (size_t)d] = y;
  }
}

// Compute GDP decay and beta scalars for T tokens.
// Grid: (ceil(T * 288 / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gdp_scalars(
    __global const float* a_raw,
    __global const float* b_raw,
    __global const float* a_log,
    __global const float* dt_bias,
    __global float* decay_out,
    __global float* beta_out,
    uint T) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total_beta = T * (uint)(DORY_GDP_UPDATES * DORY_GDP_VALUE_HEADS);
  if (idx < total_beta) {
    beta_out[idx] = dory_sigmoid(b_raw[idx]);
  }
  uint total_decay = T * (uint)DORY_GDP_VALUE_HEADS;
  if (idx < total_decay) {
    uint vh = idx % (uint)DORY_GDP_VALUE_HEADS;
    decay_out[idx] = exp(-exp(a_log[vh]) * dory_softplus(a_raw[idx] + dt_bias[vh]));
  }
}

// Exact 3-Householder recurrent GDP scan over S[96, 64, 32] in FP32 registers.
// Zero-barrier 2-subgroup (32-thread) design: each thread owns 1 full column (64 rows in registers).
// Grid: (96, 1, 1), Local: (32, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void k_dory2_gdp_scan(
    __global const float* q_norm,
    __global const float* k_norm,
    __global const float* v_conv,
    __global const float* decay,
    __global const float* beta,
    __global float* state_s,
    __global float* readout_out,
    uint T,
    uint v_stride) {
  int vh = (int)get_group_id(0);
  if (vh >= DORY_GDP_VALUE_HEADS) return;
  int kh = vh / DORY_GDP_GROUP_SIZE;
  int col = (int)get_local_id(0);  // 0..31 (2 simd16 subgroups, 0 barriers, 0 SLM)
  if (col >= DORY_GDP_VALUE_DIM) return;

  __global float* sh = state_s + (size_t)vh * (size_t)(DORY_GDP_KEY_DIM * DORY_GDP_VALUE_DIM);
  float4 st[16];
  #pragma unroll
  for (int m = 0; m < 16; ++m) {
    int kd0 = m << 2;
    st[m] = (float4)(
        sh[(kd0 + 0) * DORY_GDP_VALUE_DIM + col],
        sh[(kd0 + 1) * DORY_GDP_VALUE_DIM + col],
        sh[(kd0 + 2) * DORY_GDP_VALUE_DIM + col],
        sh[(kd0 + 3) * DORY_GDP_VALUE_DIM + col]);
  }

  __attribute__((opencl_unroll_hint(1)))
  for (uint t = 0u; t < T; ++t) {
    float dec = decay[(size_t)t * (size_t)DORY_GDP_VALUE_HEADS + (size_t)vh];
    #pragma unroll
    for (int m = 0; m < 16; ++m) st[m] *= dec;

    __global const float* v_row = v_conv + (size_t)t * (size_t)v_stride;
    #pragma unroll
    for (int u = 0; u < DORY_GDP_UPDATES; ++u) {
      size_t sub = (size_t)t * (size_t)DORY_GDP_UPDATES + (size_t)u;
      __global const float4* k4 = (__global const float4*)(
          k_norm + (sub * (size_t)DORY_GDP_KEY_HEADS + (size_t)kh) * (size_t)DORY_GDP_KEY_DIM);
      float sk = 0.0f;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        float4 kv = k4[m];
        sk = fma(st[m].x, kv.x, sk);
        sk = fma(st[m].y, kv.y, sk);
        sk = fma(st[m].z, kv.z, sk);
        sk = fma(st[m].w, kv.w, sk);
      }
      float target = v_row[(u * DORY_GDP_VALUE_HEADS + vh) * DORY_GDP_VALUE_DIM + col];
      float b = beta[sub * (size_t)DORY_GDP_VALUE_HEADS + (size_t)vh];
      float delta = b * (target - sk);
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        float4 kv = k4[m];
        st[m] = fma((float4)(delta), kv, st[m]);
      }
    }

    __global const float4* q4 = (__global const float4*)(
        q_norm + ((size_t)t * (size_t)DORY_GDP_KEY_HEADS + (size_t)kh) * (size_t)DORY_GDP_KEY_DIM);
    float ro = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      float4 qv = q4[m];
      ro = fma(st[m].x, qv.x, ro);
      ro = fma(st[m].y, qv.y, ro);
      ro = fma(st[m].z, qv.z, ro);
      ro = fma(st[m].w, qv.w, ro);
    }
    readout_out[((size_t)t * (size_t)DORY_GDP_VALUE_HEADS + (size_t)vh) * (size_t)DORY_GDP_VALUE_DIM + (size_t)col] = ro;
  }

  #pragma unroll
  for (int m = 0; m < 16; ++m) {
    int kd0 = m << 2;
    sh[(kd0 + 0) * DORY_GDP_VALUE_DIM + col] = st[m].x;
    sh[(kd0 + 1) * DORY_GDP_VALUE_DIM + col] = st[m].y;
    sh[(kd0 + 2) * DORY_GDP_VALUE_DIM + col] = st[m].z;
    sh[(kd0 + 3) * DORY_GDP_VALUE_DIM + col] = st[m].w;
  }
}

// Per key-head group (12 * 32 = 384 dims) gated RMSNorm.
// Grid: (8, T, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gdp_gated_rmsnorm(
    __global const float* readout,
    __global const float* z,
    __global const float* norm_w,
    __global float* out,
    uint T,
    float eps) {
  uint kh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (kh >= (uint)DORY_GDP_KEY_HEADS || t >= T) return;

  int tid = (int)get_local_id(0);
  __local float s16[16];
  size_t base = (size_t)t * (size_t)DORY_HIDDEN + (size_t)kh * 384u;
  __global const float* nw = norm_w + (size_t)kh * 384u;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < 384u; j += 256u) {
    float g = readout[base + (size_t)j] * dory_silu(z[base + (size_t)j]);
    out[base + (size_t)j] = g;
    sq = fma(g, g, sq);
  }
  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / 384.0f + eps);
  for (uint j = (uint)tid; j < 384u; j += 256u) {
    out[base + (size_t)j] *= inv * nw[j];
  }
}

// ===========================================================================
// 7. Full NoPE Causal GQA Attention (24Q:8KV, head_dim=128, FP16 KV Cache)
// ===========================================================================

// Append T tokens of K, V (FP32) into FP16 KV cache starting at `pos`.
// Grid: (ceil(T * kv_dim / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_fp16(
    __global const float* k_in,
    __global const float* v_in,
    __global ushort* k_cache,
    __global ushort* v_cache,
    uint T,
    uint pos,
    uint kv_dim) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total = T * kv_dim;
  if (idx >= total) return;
  uint t = idx / kv_dim;
  uint d = idx % kv_dim;
  size_t dst = (size_t)(pos + t) * (size_t)kv_dim + (size_t)d;
  k_cache[dst] = dory_f32_to_f16(k_in[idx]);
  v_cache[dst] = dory_f32_to_f16(v_in[idx]);
}

// Shared zero-barrier-in-KV-loop simd16 split-KV causal NoPE GQA decode core.
// 8 subgroups (128 threads): each subgroup owns full head_dim=128 (8 dims = 1 uint4 FP16 load/lane)
// and strides seq_len by 8 with 0 barriers in the KV loop + 1 final online-softmax merge across 8 sgs.
inline void dory_gqa_decode_sg16_core(
    __global const float* q_vec,
    __global const ushort* k_cache,
    __global const ushort* v_cache,
    __global float* out_vec,
    uint kvh,
    uint seq_len,
    int tid,
    __local float* s_m,
    __local float* s_l,
    __local float s_o[8][128]) {
  int sg = tid >> 4;
  int lane = tid & 15;
  __global const float4* q4 = (__global const float4*)q_vec;
  float4 qa = q4[lane * 2 + 0] * DORY_INV_SQRT_128;
  float4 qb = q4[lane * 2 + 1] * DORY_INV_SQRT_128;

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float4 o0 = (float4)(0.0f);
  float4 o1 = (float4)(0.0f);

  size_t kv_head_off = (size_t)kvh * (size_t)DORY_ATTN_HEAD_DIM;
  __attribute__((opencl_unroll_hint(1)))
  for (uint tt = (uint)sg; tt < seq_len; tt += 8u) {
    size_t off = (size_t)tt * (size_t)(DORY_ATTN_KV_HEADS * DORY_ATTN_HEAD_DIM) + kv_head_off;
    uint4 kp = ((__global const uint4*)(k_cache + off))[lane];
    float4 kf0 = convert_float4(as_half4(kp.xy));
    float4 kf1 = convert_float4(as_half4(kp.zw));
    float dot = fma(qa.x, kf0.x, fma(qa.y, kf0.y, fma(qa.z, kf0.z, qa.w * kf0.w)))
              + fma(qb.x, kf1.x, fma(qb.y, kf1.y, fma(qb.z, kf1.z, qb.w * kf1.w)));
    float score = sub_group_reduce_add(dot);
    float m_new = fmax(m_max, score);
    float alpha = exp(m_max - m_new);
    float p = exp(score - m_new);
    uint4 vp = ((__global const uint4*)(v_cache + off))[lane];
    float4 vf0 = convert_float4(as_half4(vp.xy));
    float4 vf1 = convert_float4(as_half4(vp.zw));
    o0 = fma((float4)(p), vf0, o0 * alpha);
    o1 = fma((float4)(p), vf1, o1 * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0) {
    s_m[sg] = m_max;
    s_l[sg] = l_sum;
  }
  ((__local float4*)s_o[sg])[lane * 2 + 0] = o0;
  ((__local float4*)s_o[sg])[lane * 2 + 1] = o1;
  barrier(CLK_LOCAL_MEM_FENCE);

  float m_global = s_m[0];
  #pragma unroll
  for (int s = 1; s < 8; ++s) m_global = fmax(m_global, s_m[s]);
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    float ls = s_l[s];
    if (ls > 0.0f) {
      float w = exp(s_m[s] - m_global);
      l_tot = fma(ls, w, l_tot);
      o_tot = fma(s_o[s][tid], w, o_tot);
    }
  }
  out_vec[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// Fast zero-barrier-in-KV-loop causal NoPE GQA decode attention (24Q:8KV, head_dim=128).
// Grid: (24, T, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_decode_fast(
    __global const float* q,
    __global const ushort* k_cache,
    __global const ushort* v_cache,
    __global float* out,
    uint T,
    uint pos) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, pos + t + 1u, (int)get_local_id(0), s_m, s_l, s_o);
}

// Legacy entrypoint upgraded to the same zero-barrier simd16 split-KV core.
// Grid: (24, T, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn(
    __global const float* q,
    __global const ushort* k_cache,
    __global const ushort* v_cache,
    __global float* out,
    uint T,
    uint pos) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, pos + t + 1u, (int)get_local_id(0), s_m, s_l, s_o);
}

// Tiled Xe2 XMX DPAS.f16 FlashAttention-2 Prefill for NoPE GQA (24Q:8KV, head_dim=128, T >= 16).
// 1 WG = 1 KV head x 3 GQA heads x BM=8 query tokens (24 query rows, 3 query groups x 4 D-quarters
// = 12 simd16 subgroups = 192 threads) sharing ONE BN=32 FP16 K/V SLM tile (24x KV reuse).
// Splitting head_dim=128 into 4x32 across subgroup quads keeps O accumulators to 2x float8
// -> strictly grf=128, spill=0, priv=0 (full 8-thread/XVE Xe2 occupancy) with zero duplicate QK^T!
// Grid: (8, ceil(T / 8), 1), Local: (192, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_prefill_fa2(
    __global const float* q,
    __global const ushort* k_cache,
    __global const ushort* v_cache,
    __global float* out,
    uint T,
    uint pos) {
  uint kvh = (uint)get_group_id(0);
  uint t0 = (uint)get_group_id(1) * 8u;
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || t0 >= T) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;       // 0..11
  int lane = tid & 15;     // 0..15
  int g = sg >> 2;         // 0..2 GQA head within KV head group
  int d_q = sg & 3;        // 0..3 D-quarter (32 dims each: [0..31], [32..63], [64..95], [96..127])
  uint qh = kvh * 3u + (uint)g;
  int q_off = sg << 3;     // subgroup's private 8x32 quarter-Q slice in sQ[96][32]
  int d_base = d_q << 5;

  __local ushort sQ[96][32];     // 12 sgs x 8 rows x 32 FP16 (6,144 B, subgroup-private)
  __local uint sK[32][65];       // 32 rows x 128 FP16 packed as 64 uints + 1 pad (8,320 B)
  __local ushort sV[32][128];    // 32 rows x 128 FP16 (8,192 B)
  __local float sS[3][4][128];   // 3 GQA heads x 4 D-quarters x (8 rows x 16 KV) (6,144 B)

  // Preload this subgroup's 8x32 scaled Q slice into sQ as FP16 (coalesced float2 loads).
  __attribute__((opencl_unroll_hint(1)))
  for (int m = 0; m < 8; ++m) {
    uint qt = t0 + (uint)m;
    uint h1 = 0u;
    if (qt < T) {
      __global const float2* qp = (__global const float2*)(
          q + ((size_t)qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM
            + (size_t)d_base);
      float2 fv = qp[lane] * DORY_INV_SQRT_128;
      h1 = as_uint(convert_half2_rte(fv));
    }
    ((__local uint*)sQ[q_off + m])[lane] = h1;
  }

  float8 m_max = (float8)(-1e38f);
  float8 l_sum = (float8)(0.0f);
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f);

  uint max_q_pos = pos + min(t0 + 7u, T - 1u);
  size_t kv_head_off = (size_t)kvh * (size_t)DORY_ATTN_HEAD_DIM;
  uint kv_stride = (uint)(DORY_ATTN_KV_HEADS * DORY_ATTN_HEAD_DIM);

  __attribute__((opencl_unroll_hint(1)))
  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Coalesced uint4 load of BN=32 FP16 K and V rows into SLM (512 uint4s across 192 threads).
    for (int idx = tid; idx < 512; idx += 192) {
      int r = idx >> 4;
      int u4 = idx & 15;
      uint kv_pos = kv0 + (uint)r;
      uint4 kv_v = (uint4)(0u);
      uint4 vv_v = (uint4)(0u);
      if (kv_pos <= max_q_pos) {
        size_t base = (size_t)kv_pos * (size_t)kv_stride + kv_head_off;
        kv_v = ((__global const uint4*)(k_cache + base))[u4];
        vv_v = ((__global const uint4*)(v_cache + base))[u4];
      }
      int uc = u4 << 2;
      sK[r][uc + 0] = kv_v.x;
      sK[r][uc + 1] = kv_v.y;
      sK[r][uc + 2] = kv_v.z;
      sK[r][uc + 3] = kv_v.w;
      ((__local uint4*)sV[r])[u4] = vv_v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (int sub = 0; sub < 2; ++sub) {
      uint kv_sub = kv0 + (uint)(sub << 4);
      if (kv_sub > max_q_pos) break;
      uint kv_tok = kv_sub + (uint)lane;

      // 1. Quarter-D QK^T: Sp[8, 16] = Q_q[8, 32] @ K_q[16, 32]^T via 2x XMX DPAS.f16
      float8 Sp = (float8)(0.0f);
      int kr = (sub << 4) + lane;
      int ku_base = d_q << 4;  // 0, 16, 32, or 48 uints (32 halfs)
      __attribute__((opencl_unroll_hint(1)))
      for (int kb = 0; kb < 2; ++kb) {
        int kc = (kb << 4) + lane;
        short8 qa = as_short8((ushort8)(
            sQ[q_off + 0][kc], sQ[q_off + 1][kc], sQ[q_off + 2][kc], sQ[q_off + 3][kc],
            sQ[q_off + 4][kc], sQ[q_off + 5][kc], sQ[q_off + 6][kc], sQ[q_off + 7][kc]));
        int ku = ku_base + (kb << 3);
        int8 kbv = as_int8((uint8)(
            sK[kr][ku + 0], sK[kr][ku + 1], sK[kr][ku + 2], sK[kr][ku + 3],
            sK[kr][ku + 4], sK[kr][ku + 5], sK[kr][ku + 6], sK[kr][ku + 7]));
        Sp = intel_sub_group_f16_f16_matrix_mad_k16(qa, kbv, Sp);
      }

      // Reduce 4 D-quarters via SLM so all 4 subgroups of head g obtain exact full S[8, 16].
      sS[g][d_q][  0 + lane] = Sp.s0; sS[g][d_q][ 16 + lane] = Sp.s1;
      sS[g][d_q][ 32 + lane] = Sp.s2; sS[g][d_q][ 48 + lane] = Sp.s3;
      sS[g][d_q][ 64 + lane] = Sp.s4; sS[g][d_q][ 80 + lane] = Sp.s5;
      sS[g][d_q][ 96 + lane] = Sp.s6; sS[g][d_q][112 + lane] = Sp.s7;
      barrier(CLK_LOCAL_MEM_FENCE);

      // 2. Online softmax across 16 KV tokens (bit-identical across all 4 D-quarters)
      short8 P = (short8)(0);
      #define _DORY_FA2_SM(R, PVAL, MVAL, LVAL) do {                                         \
        uint _qpos = pos + t0 + (uint)(R);                                                   \
        if (kv_sub <= _qpos) {                                                               \
          int _ok = (kv_tok <= _qpos && kv_tok <= max_q_pos);                                \
          int _si = ((R) << 4) + lane;                                                       \
          float _sv = _ok                                                                    \
              ? ((sS[g][0][_si] + sS[g][1][_si]) + (sS[g][2][_si] + sS[g][3][_si]))          \
              : -1e38f;                                                                      \
          float _rm = sub_group_reduce_max(_sv);                                             \
          float _mn = fmax((MVAL), _rm);                                                     \
          float _al = exp((MVAL) - _mn);                                                     \
          float _pv = _ok ? exp(_sv - _mn) : 0.0f;                                           \
          float _rs = sub_group_reduce_add(_pv);                                             \
          (LVAL) = (LVAL) * _al + _rs;                                                       \
          (MVAL) = _mn;                                                                      \
          o0.s##R *= _al; o1.s##R *= _al;                                                    \
          (PVAL) = as_short(convert_half_rte(_pv));                                          \
        }                                                                                    \
      } while (0)

      _DORY_FA2_SM(0, P.s0, m_max.s0, l_sum.s0);
      _DORY_FA2_SM(1, P.s1, m_max.s1, l_sum.s1);
      _DORY_FA2_SM(2, P.s2, m_max.s2, l_sum.s2);
      _DORY_FA2_SM(3, P.s3, m_max.s3, l_sum.s3);
      _DORY_FA2_SM(4, P.s4, m_max.s4, l_sum.s4);
      _DORY_FA2_SM(5, P.s5, m_max.s5, l_sum.s5);
      _DORY_FA2_SM(6, P.s6, m_max.s6, l_sum.s6);
      _DORY_FA2_SM(7, P.s7, m_max.s7, l_sum.s7);
      #undef _DORY_FA2_SM

      // 3. O_q[8, 32] += P[8, 16] @ V_sub[16, 32] via 2x XMX DPAS.f16
      int vr = sub << 4;
      #define _DORY_FA2_PV(DB, OACC) do {                                                    \
        int _d = d_base + ((DB) << 4) + lane;                                                \
        int8 _vb = as_int8((uint8)(                                                          \
            (uint)sV[vr +  0][_d] | ((uint)sV[vr +  1][_d] << 16u),                          \
            (uint)sV[vr +  2][_d] | ((uint)sV[vr +  3][_d] << 16u),                          \
            (uint)sV[vr +  4][_d] | ((uint)sV[vr +  5][_d] << 16u),                          \
            (uint)sV[vr +  6][_d] | ((uint)sV[vr +  7][_d] << 16u),                          \
            (uint)sV[vr +  8][_d] | ((uint)sV[vr +  9][_d] << 16u),                          \
            (uint)sV[vr + 10][_d] | ((uint)sV[vr + 11][_d] << 16u),                          \
            (uint)sV[vr + 12][_d] | ((uint)sV[vr + 13][_d] << 16u),                          \
            (uint)sV[vr + 14][_d] | ((uint)sV[vr + 15][_d] << 16u)));                        \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(P, _vb, (OACC));                     \
      } while (0)

      _DORY_FA2_PV(0, o0);
      _DORY_FA2_PV(1, o1);
      #undef _DORY_FA2_PV

      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Write normalized FP32 quarter-D output rows.
  #define _DORY_FA2_STORE(R, LVAL) do {                                                      \
    uint _qt = t0 + (uint)(R);                                                               \
    if (_qt < T) {                                                                           \
      float _inv = ((LVAL) > 0.0f) ? (1.0f / (LVAL)) : 0.0f;                                 \
      __global float* _dst = out + ((size_t)_qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh)    \
                                   * (size_t)DORY_ATTN_HEAD_DIM + (size_t)d_base;            \
      _dst[ 0 + lane] = o0.s##R * _inv;                                                      \
      _dst[16 + lane] = o1.s##R * _inv;                                                      \
    }                                                                                        \
  } while (0)

  _DORY_FA2_STORE(0, l_sum.s0); _DORY_FA2_STORE(1, l_sum.s1);
  _DORY_FA2_STORE(2, l_sum.s2); _DORY_FA2_STORE(3, l_sum.s3);
  _DORY_FA2_STORE(4, l_sum.s4); _DORY_FA2_STORE(5, l_sum.s5);
  _DORY_FA2_STORE(6, l_sum.s6); _DORY_FA2_STORE(7, l_sum.s7);
  #undef _DORY_FA2_STORE
}

// ===========================================================================
// 7b. Dory 2.0 BlendQ KV (K=TQ8 1040 B/tok, V=TQ4 528 B/tok, FWHT-128)
//     Bit-exact match to turboquant_kv.hpp, metal_common.metal, muse_core_ze.cl.
// ===========================================================================

#define DORY_TQ8_K_ROW_BYTES 1040u
#define DORY_TQ8_K_SCALE_OFF 1024u
#define DORY_TQ4_V_ROW_BYTES 528u
#define DORY_TQ4_V_SCALE_OFF 512u
#define DORY_FWHT_SIGN0 0x9e3779b9u
#define DORY_FWHT_SIGN1 0x7f4a7c15u
#define DORY_FWHT_SIGN2 0xf39cc060u
#define DORY_FWHT_SIGN3 0x4b9ace1du
#define DORY_TQ_INV_SQRT_128 0.08838834764831844f

inline uint dory_tq_splitmix32(uint x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

inline uint dory_tq_kv_salt(uint vattn, uint kvh) {
  return dory_tq_splitmix32(vattn * 131u + kvh);
}

inline float dory_tq_fwht_sign(int d, uint salt) {
  uint w = ((d < 32) ? DORY_FWHT_SIGN0
          : (d < 64) ? DORY_FWHT_SIGN1
          : (d < 96) ? DORY_FWHT_SIGN2
                     : DORY_FWHT_SIGN3) ^ salt;
  return ((w >> (uint)(d & 31)) & 1u) ? 1.0f : -1.0f;
}

inline uint dory_tq4_quantize(float xn) {
  if (xn >= 0.0f) {
    if (xn >= 1.0992858f) {
      return (xn >= 1.8435318f) ? ((xn >= 2.4008034f) ? 15u : 14u)
                                : ((xn >= 1.4371388f) ? 13u : 12u);
    } else {
      return (xn >= 0.5224037f) ? ((xn >= 0.7995498f) ? 11u : 10u)
                                : ((xn >= 0.2582216f) ? 9u : 8u);
    }
  } else {
    if (xn >= -1.0992858f) {
      return (xn >= -0.5224037f) ? ((xn >= -0.2582216f) ? 7u : 6u)
                                 : ((xn >= -0.7995498f) ? 5u : 4u);
    } else {
      return (xn >= -1.8435318f) ? ((xn >= -1.4371388f) ? 3u : 2u)
                                 : ((xn >= -2.4008034f) ? 1u : 0u);
    }
  }
}

inline float dory_tq4_centroid(uint q) {
  __constant static const float kCent[16] = {
      -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
      -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
       0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
       1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
  };
  return kCent[q & 15u];
}

// Register-only 128-dim signed FWHT across 16 lanes x 8 contiguous floats/lane (0 SLM, 0 barriers).
inline void dory_tq_fwht128_sg16(float v[8], int lane, int inverse, uint salt) {
  int d0 = lane << 3;
  if (!inverse) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= dory_tq_fwht_sign(d0 + i, salt);
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a = v[i], b = v[i + 1];
    v[i] = a + b; v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
    v[i] = a0 + b0; v[i + 1] = a1 + b1;
    v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = v[i], b = v[i + 4];
    v[i] = a + b; v[i + 4] = a - b;
  }
  #pragma unroll
  for (uint mask = 1u; mask <= 8u; mask <<= 1u) {
    int hi = (lane & (int)mask) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float other = intel_sub_group_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = v[i] * DORY_TQ_INV_SQRT_128;
    v[i] = inverse ? (val * dory_tq_fwht_sign(d0 + i, salt)) : val;
  }
}

inline void dory_tq8_quant_store_sg16(
    float k[8], __global uchar* k_row, uint kvh, int lane, uint salt) {
  dory_tq_fwht128_sg16(k, lane, 0, salt);
  float local_amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) local_amax = fmax(local_amax, fabs(k[i]));
  float amax = sub_group_reduce_max(local_amax);
  ushort sc_h = dory_f32_to_f16(fmax(amax * (1.0f / 127.0f), 1e-8f));
  float sc_f = dory_f16_to_f32(sc_h);
  char4 q0, q1;
  if (sc_f > 0.0f) {
    q0.s0 = (char)clamp((int)rint(k[0] / sc_f), -127, 127);
    q0.s1 = (char)clamp((int)rint(k[1] / sc_f), -127, 127);
    q0.s2 = (char)clamp((int)rint(k[2] / sc_f), -127, 127);
    q0.s3 = (char)clamp((int)rint(k[3] / sc_f), -127, 127);
    q1.s0 = (char)clamp((int)rint(k[4] / sc_f), -127, 127);
    q1.s1 = (char)clamp((int)rint(k[5] / sc_f), -127, 127);
    q1.s2 = (char)clamp((int)rint(k[6] / sc_f), -127, 127);
    q1.s3 = (char)clamp((int)rint(k[7] / sc_f), -127, 127);
  } else {
    q0 = (char4)(0);
    q1 = (char4)(0);
  }
  ((__global uint2*)(k_row + (size_t)kvh * 128u))[lane] = (uint2)(as_uint(q0), as_uint(q1));
  if (lane == 0) {
    *((__global ushort*)(k_row + DORY_TQ8_K_SCALE_OFF + (size_t)kvh * 2u)) = sc_h;
  }
}

inline void dory_tq4_quant_store_sg16(
    float v[8], __global uchar* v_row, uint kvh, int lane, uint salt) {
  dory_tq_fwht128_sg16(v, lane, 0, salt);
  float local_uu = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) local_uu = fma(v[i], v[i], local_uu);
  float uu = sub_group_reduce_add(local_uu);
  float rms = sqrt(uu * (1.0f / 128.0f));
  uint pk = 0u;
  ushort sc_h = 0u;
  if (rms > 1e-12f) {
    float ir = 1.0f / rms;
    float local_uz = 0.0f;
    float local_zz = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint qi = dory_tq4_quantize(v[i] * ir);
      float c = dory_tq4_centroid(qi);
      local_uz = fma(v[i], c, local_uz);
      local_zz = fma(c, c, local_zz);
      pk |= (qi << (uint)(i * 4));
    }
    float uz = sub_group_reduce_add(local_uz);
    float zz = sub_group_reduce_add(local_zz);
    float alpha = (zz > 1e-12f) ? (uz / zz) : rms;
    sc_h = dory_f32_to_f16(alpha);
  }
  ((__global uint*)(v_row + (size_t)kvh * 64u))[lane] = pk;
  if (lane == 0) {
    *((__global ushort*)(v_row + DORY_TQ4_V_SCALE_OFF + (size_t)kvh * 2u)) = sc_h;
  }
}

inline uint dory2_phys_tok(uint tok_pos, __global const int* pt) {
  return (pt == 0) ? tok_pos : (((uint)pt[tok_pos >> 4u] << 4u) | (tok_pos & 15u));
}

// Append T tokens of K (FP32 -> TQ8 1040B/tok) and V (FP32 -> TQ4 528B/tok) at `pos`.
// Grid: (8, T, 1), Local: (32, 1, 1) — sg0 encodes K, sg1 encodes V in parallel.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_blendq(
    __global const float* k_in,
    __global const float* v_in,
    __global uchar* k_cache,
    __global uchar* v_cache,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint kvh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || t >= T) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint salt = dory_tq_kv_salt(vattn, kvh);
  uint phys_tok = dory2_phys_tok(pos + t, page_table);
  size_t in_off = ((size_t)t * (size_t)DORY_ATTN_KV_HEADS + (size_t)kvh) * (size_t)DORY_ATTN_HEAD_DIM;
  if (sg == 0) {
    __global const float4* k4 = (__global const float4*)(k_in + in_off);
    float4 a = k4[lane * 2 + 0];
    float4 b = k4[lane * 2 + 1];
    float kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __global uchar* k_row = k_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
    dory_tq8_quant_store_sg16(kv, k_row, kvh, lane, salt);
  } else {
    __global const float4* v4 = (__global const float4*)(v_in + in_off);
    float4 a = v4[lane * 2 + 0];
    float4 b = v4[lane * 2 + 1];
    float vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __global uchar* v_row = v_cache + (size_t)phys_tok * (size_t)DORY_TQ4_V_ROW_BYTES;
    dory_tq4_quant_store_sg16(vv, v_row, kvh, lane, salt);
  }
}

// Shared zero-barrier-in-KV-loop simd16 split-KV causal NoPE GQA BlendQ decode core.
// Rotates Q ONCE on entry via FWHT-128, dots directly against TQ8 K, accumulates TQ4 V,
// merges across 8 subgroups, and applies inverse FWHT-128 ONCE on exit.
inline void dory_gqa_decode_blendq_sg16_core_ex(
    __global const float* q_vec,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_vec,
    __global const int* page_table,
    uint kvh,
    uint seq_len,
    uint vattn,
    int tid,
    __local float* s_m,
    __local float* s_l,
    __local float s_o[8][128],
    int v_is_tq8) {
  int sg = tid >> 4;
  int lane = tid & 15;
  int d0 = lane << 3;
  uint salt = dory_tq_kv_salt(vattn, kvh);

  __global const float4* q4 = (__global const float4*)q_vec;
  float4 qa = q4[lane * 2 + 0] * DORY_TQ_INV_SQRT_128;
  float4 qb = q4[lane * 2 + 1] * DORY_TQ_INV_SQRT_128;
  float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
  dory_tq_fwht128_sg16(qv, lane, 0, salt);

  float lut_c = dory_tq4_centroid((uint)lane);
  float m_max = -1e38f;
  float l_sum = 0.0f;
  float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  size_t k_head_off = (size_t)kvh * 128u;
  size_t k_sc_off = (size_t)DORY_TQ8_K_SCALE_OFF + (size_t)kvh * 2u;
  size_t v_row_bytes = (v_is_tq8 != 0) ? (size_t)DORY_TQ8_K_ROW_BYTES : (size_t)DORY_TQ4_V_ROW_BYTES;
  size_t v_head_off = (v_is_tq8 != 0) ? k_head_off : ((size_t)kvh * 64u);
  size_t v_sc_off = ((v_is_tq8 != 0) ? (size_t)DORY_TQ8_K_SCALE_OFF : (size_t)DORY_TQ4_V_SCALE_OFF) + (size_t)kvh * 2u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint tt = (uint)sg; tt < seq_len; tt += 8u) {
    uint phys_tok = dory2_phys_tok(tt, page_table);
    __global const uchar* k_row = k_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
    uint2 kpk = ((__global const uint2*)(k_row + k_head_off))[lane];
    float k_sc = dory_f16_to_f32(*((__global const ushort*)(k_row + k_sc_off)));
    char4 k0 = as_char4(kpk.x);
    char4 k1 = as_char4(kpk.y);
    float dot = (fma(qv[0], (float)k0.s0, fma(qv[1], (float)k0.s1,
                 fma(qv[2], (float)k0.s2, qv[3] * (float)k0.s3)))
               + fma(qv[4], (float)k1.s0, fma(qv[5], (float)k1.s1,
                 fma(qv[6], (float)k1.s2, qv[7] * (float)k1.s3)))) * k_sc;
    float score = sub_group_reduce_add(dot);
    float m_new = fmax(m_max, score);
    float alpha = exp(m_max - m_new);
    float p = exp(score - m_new);

    __global const uchar* v_row = v_cache + (size_t)phys_tok * v_row_bytes;
    float v_sc = dory_f16_to_f32(*((__global const ushort*)(v_row + v_sc_off)));
    float pv = p * v_sc;
    if (v_is_tq8 != 0) {
      uint2 vpk8 = ((__global const uint2*)(v_row + v_head_off))[lane];
      char4 v0 = as_char4(vpk8.x);
      char4 v1 = as_char4(vpk8.y);
      o[0] = fma(pv, (float)v0.s0, o[0] * alpha);
      o[1] = fma(pv, (float)v0.s1, o[1] * alpha);
      o[2] = fma(pv, (float)v0.s2, o[2] * alpha);
      o[3] = fma(pv, (float)v0.s3, o[3] * alpha);
      o[4] = fma(pv, (float)v1.s0, o[4] * alpha);
      o[5] = fma(pv, (float)v1.s1, o[5] * alpha);
      o[6] = fma(pv, (float)v1.s2, o[6] * alpha);
      o[7] = fma(pv, (float)v1.s3, o[7] * alpha);
    } else {
      uint vpk = ((__global const uint*)(v_row + v_head_off))[lane];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float cv = intel_sub_group_shuffle(lut_c, (vpk >> (uint)(i * 4)) & 15u);
        o[i] = fma(pv, cv, o[i] * alpha);
      }
    }
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0) {
    s_m[sg] = m_max;
    s_l[sg] = l_sum;
  }
  ((__local float4*)s_o[sg])[lane * 2 + 0] = (float4)(o[0], o[1], o[2], o[3]);
  ((__local float4*)s_o[sg])[lane * 2 + 1] = (float4)(o[4], o[5], o[6], o[7]);
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sg == 0) {
    float m_global = s_m[0];
    #pragma unroll
    for (int s = 1; s < 8; ++s) m_global = fmax(m_global, s_m[s]);
    float l_tot = 0.0f;
    float ov[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      float ls = s_l[s];
      if (ls > 0.0f) {
        float w = exp(s_m[s] - m_global);
        l_tot = fma(ls, w, l_tot);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = fma(s_o[s][d0 + i], w, ov[i]);
      }
    }
    float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] *= inv;
    dory_tq_fwht128_sg16(ov, lane, 1, salt);
    ((__global float4*)out_vec)[lane * 2 + 0] = (float4)(ov[0], ov[1], ov[2], ov[3]);
    ((__global float4*)out_vec)[lane * 2 + 1] = (float4)(ov[4], ov[5], ov[6], ov[7]);
  }
}

inline void dory_gqa_decode_blendq_sg16_core(
    __global const float* q_vec,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out_vec,
    __global const int* page_table,
    uint kvh,
    uint seq_len,
    uint vattn,
    int tid,
    __local float* s_m,
    __local float* s_l,
    __local float s_o[8][128]) {
  dory_gqa_decode_blendq_sg16_core_ex(
      q_vec, k_cache, v_cache, out_vec, page_table, kvh, seq_len, vattn, tid, s_m, s_l, s_o, 0);
}

// Fast zero-barrier-in-KV-loop causal NoPE GQA BlendQ decode attention.
// Grid: (24, T, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_decode_fast_blendq(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, (int)get_local_id(0), s_m, s_l, s_o);
}

// Legacy entrypoint mirroring k_dory2_gqa_decode_fast_blendq.
// Grid: (24, T, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn_blendq(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, (int)get_local_id(0), s_m, s_l, s_o);
}

// Tiled Xe2 XMX DPAS.f16 FlashAttention-2 Prefill for BlendQ KV (K=TQ8, V=TQ4, T >= 16).
// Rotates all 24 query rows ONCE at entry via register FWHT-128, unpacks BN=32 TQ8 K / TQ4 V
// tiles into SLM for hardware XMX DPAS.f16, and inverse-rotates O ONCE at exit reusing SLM.
// Grid: (8, ceil(T / 8), 1), Local: (192, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_prefill_fa2_blendq(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint kvh = (uint)get_group_id(0);
  uint t0 = (uint)get_group_id(1) * 8u;
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || t0 >= T) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;       // 0..11
  int lane = tid & 15;     // 0..15
  int g = sg >> 2;         // 0..2 GQA head within KV head group
  int d_q = sg & 3;        // 0..3 D-quarter (32 dims each)
  int q_off = sg << 3;     // subgroup's private 8x32 quarter-Q slice in sQ[96][32]
  int d_base = d_q << 5;
  uint salt = dory_tq_kv_salt(vattn, kvh);

  __local ushort sQ[96][32];     // 12 sgs x 8 rows x 32 FP16 (6,144 B)
  __local union {
    struct {
      uint sK[32][65];           // 32 rows x 128 FP16 packed as 64 uints + 1 pad (8,320 B)
      ushort sV[32][128];        // 32 rows x 128 FP16 (8,192 B)
    } kv;
    float sO[24][128];           // 3 GQA heads x 8 rows x 128 FP32 (12,288 B, aliased after KV loop)
  } sm;
  __local float sS[3][4][128];   // 3 GQA heads x 4 D-quarters x (8 rows x 16 KV) (6,144 B)

  // Rotate all 24 query rows ONCE at entry (12 sgs x 2 rows/sg = 24 rows) and scatter into sQ.
  __attribute__((opencl_unroll_hint(1)))
  for (int step = 0; step < 2; ++step) {
    int r = (sg << 1) + step;
    int gr = r >> 3;
    int mr = r & 7;
    uint qt = t0 + (uint)mr;
    uint4 h4 = (uint4)(0u);
    if (qt < T) {
      uint qhr = kvh * 3u + (uint)gr;
      __global const float4* qp = (__global const float4*)(
          q + ((size_t)qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qhr) * (size_t)DORY_ATTN_HEAD_DIM);
      float4 f0 = qp[lane * 2 + 0] * DORY_TQ_INV_SQRT_128;
      float4 f1 = qp[lane * 2 + 1] * DORY_TQ_INV_SQRT_128;
      float qv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
      dory_tq_fwht128_sg16(qv, lane, 0, salt);
      h4 = (uint4)(
          as_uint(convert_half2_rte((float2)(qv[0], qv[1]))),
          as_uint(convert_half2_rte((float2)(qv[2], qv[3]))),
          as_uint(convert_half2_rte((float2)(qv[4], qv[5]))),
          as_uint(convert_half2_rte((float2)(qv[6], qv[7]))));
    }
    ((__local uint4*)sQ[(gr * 4 + (lane >> 2)) * 8 + mr])[lane & 3] = h4;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float lut_c = dory_tq4_centroid((uint)lane);
  float8 m_max = (float8)(-1e38f);
  float8 l_sum = (float8)(0.0f);
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f);

  uint max_q_pos = pos + min(t0 + 7u, T - 1u);
  size_t k_head_off = (size_t)kvh * 128u;
  size_t k_sc_off = (size_t)DORY_TQ8_K_SCALE_OFF + (size_t)kvh * 2u;
  size_t v_head_off = (size_t)kvh * 64u;
  size_t v_sc_off = (size_t)DORY_TQ4_V_SCALE_OFF + (size_t)kvh * 2u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Unpack BN=32 TQ8 K and TQ4 V rows into FP16 SLM tiles (512 8-elem chunks across 192 threads).
    // Within each subgroup, r = idx >> 4 is uniform and u4 = idx & 15 == lane.
    for (int idx = tid; idx < 512; idx += 192) {
      int r = idx >> 4;
      int u4 = idx & 15;
      uint kv_pos = kv0 + (uint)r;
      uint4 kv_v = (uint4)(0u);
      uint4 vv_v = (uint4)(0u);
      if (kv_pos <= max_q_pos) {
        uint phys_tok = dory2_phys_tok(kv_pos, page_table);
        __global const uchar* k_row = k_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
        uint2 kpk = ((__global const uint2*)(k_row + k_head_off))[u4];
        float k_sc = dory_f16_to_f32(*((__global const ushort*)(k_row + k_sc_off)));
        char4 k0 = as_char4(kpk.x);
        char4 k1 = as_char4(kpk.y);
        kv_v = (uint4)(
            as_uint(convert_half2_rte((float2)((float)k0.s0 * k_sc, (float)k0.s1 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k0.s2 * k_sc, (float)k0.s3 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k1.s0 * k_sc, (float)k1.s1 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k1.s2 * k_sc, (float)k1.s3 * k_sc))));

        __global const uchar* v_row = v_cache + (size_t)phys_tok * (size_t)DORY_TQ4_V_ROW_BYTES;
        uint vpk = ((__global const uint*)(v_row + v_head_off))[u4];
        float v_sc = dory_f16_to_f32(*((__global const ushort*)(v_row + v_sc_off)));
        float vc0 = intel_sub_group_shuffle(lut_c, (vpk >>  0u) & 15u) * v_sc;
        float vc1 = intel_sub_group_shuffle(lut_c, (vpk >>  4u) & 15u) * v_sc;
        float vc2 = intel_sub_group_shuffle(lut_c, (vpk >>  8u) & 15u) * v_sc;
        float vc3 = intel_sub_group_shuffle(lut_c, (vpk >> 12u) & 15u) * v_sc;
        float vc4 = intel_sub_group_shuffle(lut_c, (vpk >> 16u) & 15u) * v_sc;
        float vc5 = intel_sub_group_shuffle(lut_c, (vpk >> 20u) & 15u) * v_sc;
        float vc6 = intel_sub_group_shuffle(lut_c, (vpk >> 24u) & 15u) * v_sc;
        float vc7 = intel_sub_group_shuffle(lut_c, (vpk >> 28u) & 15u) * v_sc;
        vv_v = (uint4)(
            as_uint(convert_half2_rte((float2)(vc0, vc1))),
            as_uint(convert_half2_rte((float2)(vc2, vc3))),
            as_uint(convert_half2_rte((float2)(vc4, vc5))),
            as_uint(convert_half2_rte((float2)(vc6, vc7))));
      }
      int uc = u4 << 2;
      sm.kv.sK[r][uc + 0] = kv_v.x;
      sm.kv.sK[r][uc + 1] = kv_v.y;
      sm.kv.sK[r][uc + 2] = kv_v.z;
      sm.kv.sK[r][uc + 3] = kv_v.w;
      ((__local uint4*)sm.kv.sV[r])[u4] = vv_v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (int sub = 0; sub < 2; ++sub) {
      uint kv_sub = kv0 + (uint)(sub << 4);
      if (kv_sub > max_q_pos) break;
      uint kv_tok = kv_sub + (uint)lane;

      // 1. Quarter-D QK^T via 2x XMX DPAS.f16
      float8 Sp = (float8)(0.0f);
      int kr = (sub << 4) + lane;
      int ku_base = d_q << 4;
      __attribute__((opencl_unroll_hint(1)))
      for (int kb = 0; kb < 2; ++kb) {
        int kc = (kb << 4) + lane;
        short8 qa = as_short8((ushort8)(
            sQ[q_off + 0][kc], sQ[q_off + 1][kc], sQ[q_off + 2][kc], sQ[q_off + 3][kc],
            sQ[q_off + 4][kc], sQ[q_off + 5][kc], sQ[q_off + 6][kc], sQ[q_off + 7][kc]));
        int ku = ku_base + (kb << 3);
        int8 kbv = as_int8((uint8)(
            sm.kv.sK[kr][ku + 0], sm.kv.sK[kr][ku + 1], sm.kv.sK[kr][ku + 2], sm.kv.sK[kr][ku + 3],
            sm.kv.sK[kr][ku + 4], sm.kv.sK[kr][ku + 5], sm.kv.sK[kr][ku + 6], sm.kv.sK[kr][ku + 7]));
        Sp = intel_sub_group_f16_f16_matrix_mad_k16(qa, kbv, Sp);
      }

      sS[g][d_q][  0 + lane] = Sp.s0; sS[g][d_q][ 16 + lane] = Sp.s1;
      sS[g][d_q][ 32 + lane] = Sp.s2; sS[g][d_q][ 48 + lane] = Sp.s3;
      sS[g][d_q][ 64 + lane] = Sp.s4; sS[g][d_q][ 80 + lane] = Sp.s5;
      sS[g][d_q][ 96 + lane] = Sp.s6; sS[g][d_q][112 + lane] = Sp.s7;
      barrier(CLK_LOCAL_MEM_FENCE);

      // 2. Online softmax across 16 KV tokens
      short8 P = (short8)(0);
      #define _DORY_BQ_FA2_SM(R, PVAL, MVAL, LVAL) do {                                      \
        uint _qpos = pos + t0 + (uint)(R);                                                   \
        if (kv_sub <= _qpos) {                                                               \
          int _ok = (kv_tok <= _qpos && kv_tok <= max_q_pos);                                \
          int _si = ((R) << 4) + lane;                                                       \
          float _sv = _ok                                                                    \
              ? ((sS[g][0][_si] + sS[g][1][_si]) + (sS[g][2][_si] + sS[g][3][_si]))          \
              : -1e38f;                                                                      \
          float _rm = sub_group_reduce_max(_sv);                                             \
          float _mn = fmax((MVAL), _rm);                                                     \
          float _al = exp((MVAL) - _mn);                                                     \
          float _pv = _ok ? exp(_sv - _mn) : 0.0f;                                           \
          float _rs = sub_group_reduce_add(_pv);                                             \
          (LVAL) = (LVAL) * _al + _rs;                                                       \
          (MVAL) = _mn;                                                                      \
          o0.s##R *= _al; o1.s##R *= _al;                                                    \
          (PVAL) = as_short(convert_half_rte(_pv));                                          \
        }                                                                                    \
      } while (0)

      _DORY_BQ_FA2_SM(0, P.s0, m_max.s0, l_sum.s0);
      _DORY_BQ_FA2_SM(1, P.s1, m_max.s1, l_sum.s1);
      _DORY_BQ_FA2_SM(2, P.s2, m_max.s2, l_sum.s2);
      _DORY_BQ_FA2_SM(3, P.s3, m_max.s3, l_sum.s3);
      _DORY_BQ_FA2_SM(4, P.s4, m_max.s4, l_sum.s4);
      _DORY_BQ_FA2_SM(5, P.s5, m_max.s5, l_sum.s5);
      _DORY_BQ_FA2_SM(6, P.s6, m_max.s6, l_sum.s6);
      _DORY_BQ_FA2_SM(7, P.s7, m_max.s7, l_sum.s7);
      #undef _DORY_BQ_FA2_SM

      // 3. O_q[8, 32] += P[8, 16] @ V_sub[16, 32] via 2x XMX DPAS.f16
      int vr = sub << 4;
      #define _DORY_BQ_FA2_PV(DB, OACC) do {                                                 \
        int _d = d_base + ((DB) << 4) + lane;                                                \
        int8 _vb = as_int8((uint8)(                                                          \
            (uint)sm.kv.sV[vr +  0][_d] | ((uint)sm.kv.sV[vr +  1][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  2][_d] | ((uint)sm.kv.sV[vr +  3][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  4][_d] | ((uint)sm.kv.sV[vr +  5][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  6][_d] | ((uint)sm.kv.sV[vr +  7][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  8][_d] | ((uint)sm.kv.sV[vr +  9][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 10][_d] | ((uint)sm.kv.sV[vr + 11][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 12][_d] | ((uint)sm.kv.sV[vr + 13][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 14][_d] | ((uint)sm.kv.sV[vr + 15][_d] << 16u)));            \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(P, _vb, (OACC));                     \
      } while (0)

      _DORY_BQ_FA2_PV(0, o0);
      _DORY_BQ_FA2_PV(1, o1);
      #undef _DORY_BQ_FA2_PV

      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Stage normalized rotated O rows into aliased sm.sO[24][128], then inverse FWHT-128 ONCE.
  barrier(CLK_LOCAL_MEM_FENCE);
  #define _DORY_BQ_FA2_STAGE(R, LVAL) do {                                                   \
    float _inv = ((LVAL) > 0.0f) ? (1.0f / (LVAL)) : 0.0f;                                   \
    int _row = (g << 3) + (R);                                                               \
    sm.sO[_row][d_base +  0 + lane] = o0.s##R * _inv;                                        \
    sm.sO[_row][d_base + 16 + lane] = o1.s##R * _inv;                                        \
  } while (0)

  _DORY_BQ_FA2_STAGE(0, l_sum.s0); _DORY_BQ_FA2_STAGE(1, l_sum.s1);
  _DORY_BQ_FA2_STAGE(2, l_sum.s2); _DORY_BQ_FA2_STAGE(3, l_sum.s3);
  _DORY_BQ_FA2_STAGE(4, l_sum.s4); _DORY_BQ_FA2_STAGE(5, l_sum.s5);
  _DORY_BQ_FA2_STAGE(6, l_sum.s6); _DORY_BQ_FA2_STAGE(7, l_sum.s7);
  #undef _DORY_BQ_FA2_STAGE
  barrier(CLK_LOCAL_MEM_FENCE);

  __attribute__((opencl_unroll_hint(1)))
  for (int step = 0; step < 2; ++step) {
    int r = (sg << 1) + step;
    int gr = r >> 3;
    int mr = r & 7;
    uint qt = t0 + (uint)mr;
    if (qt < T) {
      float4 a0 = ((__local const float4*)sm.sO[r])[lane * 2 + 0];
      float4 a1 = ((__local const float4*)sm.sO[r])[lane * 2 + 1];
      float ov[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      dory_tq_fwht128_sg16(ov, lane, 1, salt);
      uint qhr = kvh * 3u + (uint)gr;
      __global float4* dst = (__global float4*)(
          out + ((size_t)qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qhr) * (size_t)DORY_ATTN_HEAD_DIM);
      dst[lane * 2 + 0] = (float4)(ov[0], ov[1], ov[2], ov[3]);
      dst[lane * 2 + 1] = (float4)(ov[4], ov[5], ov[6], ov[7]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_prefill_fa2_tq8(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint kvh = (uint)get_group_id(0);
  uint t0 = (uint)get_group_id(1) * 8u;
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || t0 >= T) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;       // 0..11
  int lane = tid & 15;     // 0..15
  int g = sg >> 2;         // 0..2 GQA head within KV head group
  int d_q = sg & 3;        // 0..3 D-quarter (32 dims each)
  int q_off = sg << 3;     // subgroup's private 8x32 quarter-Q slice in sQ[96][32]
  int d_base = d_q << 5;
  uint salt = dory_tq_kv_salt(vattn, kvh);

  __local ushort sQ[96][32];     // 12 sgs x 8 rows x 32 FP16 (6,144 B)
  __local union {
    struct {
      uint sK[32][65];           // 32 rows x 128 FP16 packed as 64 uints + 1 pad (8,320 B)
      ushort sV[32][128];        // 32 rows x 128 FP16 (8,192 B)
    } kv;
    float sO[24][128];           // 3 GQA heads x 8 rows x 128 FP32 (12,288 B, aliased after KV loop)
  } sm;
  __local float sS[3][4][128];   // 3 GQA heads x 4 D-quarters x (8 rows x 16 KV) (6,144 B)

  // Rotate all 24 query rows ONCE at entry (12 sgs x 2 rows/sg = 24 rows) and scatter into sQ.
  __attribute__((opencl_unroll_hint(1)))
  for (int step = 0; step < 2; ++step) {
    int r = (sg << 1) + step;
    int gr = r >> 3;
    int mr = r & 7;
    uint qt = t0 + (uint)mr;
    uint4 h4 = (uint4)(0u);
    if (qt < T) {
      uint qhr = kvh * 3u + (uint)gr;
      __global const float4* qp = (__global const float4*)(
          q + ((size_t)qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qhr) * (size_t)DORY_ATTN_HEAD_DIM);
      float4 f0 = qp[lane * 2 + 0] * DORY_TQ_INV_SQRT_128;
      float4 f1 = qp[lane * 2 + 1] * DORY_TQ_INV_SQRT_128;
      float qv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
      dory_tq_fwht128_sg16(qv, lane, 0, salt);
      h4 = (uint4)(
          as_uint(convert_half2_rte((float2)(qv[0], qv[1]))),
          as_uint(convert_half2_rte((float2)(qv[2], qv[3]))),
          as_uint(convert_half2_rte((float2)(qv[4], qv[5]))),
          as_uint(convert_half2_rte((float2)(qv[6], qv[7]))));
    }
    ((__local uint4*)sQ[(gr * 4 + (lane >> 2)) * 8 + mr])[lane & 3] = h4;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float8 m_max = (float8)(-1e38f);
  float8 l_sum = (float8)(0.0f);
  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f);

  uint max_q_pos = pos + min(t0 + 7u, T - 1u);
  size_t k_head_off = (size_t)kvh * 128u;
  size_t k_sc_off = (size_t)DORY_TQ8_K_SCALE_OFF + (size_t)kvh * 2u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Unpack BN=32 TQ8 K and TQ4 V rows into FP16 SLM tiles (512 8-elem chunks across 192 threads).
    // Within each subgroup, r = idx >> 4 is uniform and u4 = idx & 15 == lane.
    for (int idx = tid; idx < 512; idx += 192) {
      int r = idx >> 4;
      int u4 = idx & 15;
      uint kv_pos = kv0 + (uint)r;
      uint4 kv_v = (uint4)(0u);
      uint4 vv_v = (uint4)(0u);
      if (kv_pos <= max_q_pos) {
        uint phys_tok = dory2_phys_tok(kv_pos, page_table);
        __global const uchar* k_row = k_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
        uint2 kpk = ((__global const uint2*)(k_row + k_head_off))[u4];
        float k_sc = dory_f16_to_f32(*((__global const ushort*)(k_row + k_sc_off)));
        char4 k0 = as_char4(kpk.x);
        char4 k1 = as_char4(kpk.y);
        kv_v = (uint4)(
            as_uint(convert_half2_rte((float2)((float)k0.s0 * k_sc, (float)k0.s1 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k0.s2 * k_sc, (float)k0.s3 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k1.s0 * k_sc, (float)k1.s1 * k_sc))),
            as_uint(convert_half2_rte((float2)((float)k1.s2 * k_sc, (float)k1.s3 * k_sc))));

        __global const uchar* v_row = v_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
        uint2 vpk8 = ((__global const uint2*)(v_row + k_head_off))[u4];
        float v_sc = dory_f16_to_f32(*((__global const ushort*)(v_row + k_sc_off)));
        char4 v_lo = as_char4(vpk8.x);
        char4 v_hi = as_char4(vpk8.y);
        float vc0 = (float)v_lo.s0 * v_sc;
        float vc1 = (float)v_lo.s1 * v_sc;
        float vc2 = (float)v_lo.s2 * v_sc;
        float vc3 = (float)v_lo.s3 * v_sc;
        float vc4 = (float)v_hi.s0 * v_sc;
        float vc5 = (float)v_hi.s1 * v_sc;
        float vc6 = (float)v_hi.s2 * v_sc;
        float vc7 = (float)v_hi.s3 * v_sc;
        vv_v = (uint4)(
            as_uint(convert_half2_rte((float2)(vc0, vc1))),
            as_uint(convert_half2_rte((float2)(vc2, vc3))),
            as_uint(convert_half2_rte((float2)(vc4, vc5))),
            as_uint(convert_half2_rte((float2)(vc6, vc7))));
      }
      int uc = u4 << 2;
      sm.kv.sK[r][uc + 0] = kv_v.x;
      sm.kv.sK[r][uc + 1] = kv_v.y;
      sm.kv.sK[r][uc + 2] = kv_v.z;
      sm.kv.sK[r][uc + 3] = kv_v.w;
      ((__local uint4*)sm.kv.sV[r])[u4] = vv_v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (int sub = 0; sub < 2; ++sub) {
      uint kv_sub = kv0 + (uint)(sub << 4);
      if (kv_sub > max_q_pos) break;
      uint kv_tok = kv_sub + (uint)lane;

      // 1. Quarter-D QK^T via 2x XMX DPAS.f16
      float8 Sp = (float8)(0.0f);
      int kr = (sub << 4) + lane;
      int ku_base = d_q << 4;
      __attribute__((opencl_unroll_hint(1)))
      for (int kb = 0; kb < 2; ++kb) {
        int kc = (kb << 4) + lane;
        short8 qa = as_short8((ushort8)(
            sQ[q_off + 0][kc], sQ[q_off + 1][kc], sQ[q_off + 2][kc], sQ[q_off + 3][kc],
            sQ[q_off + 4][kc], sQ[q_off + 5][kc], sQ[q_off + 6][kc], sQ[q_off + 7][kc]));
        int ku = ku_base + (kb << 3);
        int8 kbv = as_int8((uint8)(
            sm.kv.sK[kr][ku + 0], sm.kv.sK[kr][ku + 1], sm.kv.sK[kr][ku + 2], sm.kv.sK[kr][ku + 3],
            sm.kv.sK[kr][ku + 4], sm.kv.sK[kr][ku + 5], sm.kv.sK[kr][ku + 6], sm.kv.sK[kr][ku + 7]));
        Sp = intel_sub_group_f16_f16_matrix_mad_k16(qa, kbv, Sp);
      }

      sS[g][d_q][  0 + lane] = Sp.s0; sS[g][d_q][ 16 + lane] = Sp.s1;
      sS[g][d_q][ 32 + lane] = Sp.s2; sS[g][d_q][ 48 + lane] = Sp.s3;
      sS[g][d_q][ 64 + lane] = Sp.s4; sS[g][d_q][ 80 + lane] = Sp.s5;
      sS[g][d_q][ 96 + lane] = Sp.s6; sS[g][d_q][112 + lane] = Sp.s7;
      barrier(CLK_LOCAL_MEM_FENCE);

      // 2. Online softmax across 16 KV tokens
      short8 P = (short8)(0);
      #define _DORY_BQ_FA2_SM(R, PVAL, MVAL, LVAL) do {                                      \
        uint _qpos = pos + t0 + (uint)(R);                                                   \
        if (kv_sub <= _qpos) {                                                               \
          int _ok = (kv_tok <= _qpos && kv_tok <= max_q_pos);                                \
          int _si = ((R) << 4) + lane;                                                       \
          float _sv = _ok                                                                    \
              ? ((sS[g][0][_si] + sS[g][1][_si]) + (sS[g][2][_si] + sS[g][3][_si]))          \
              : -1e38f;                                                                      \
          float _rm = sub_group_reduce_max(_sv);                                             \
          float _mn = fmax((MVAL), _rm);                                                     \
          float _al = exp((MVAL) - _mn);                                                     \
          float _pv = _ok ? exp(_sv - _mn) : 0.0f;                                           \
          float _rs = sub_group_reduce_add(_pv);                                             \
          (LVAL) = (LVAL) * _al + _rs;                                                       \
          (MVAL) = _mn;                                                                      \
          o0.s##R *= _al; o1.s##R *= _al;                                                    \
          (PVAL) = as_short(convert_half_rte(_pv));                                          \
        }                                                                                    \
      } while (0)

      _DORY_BQ_FA2_SM(0, P.s0, m_max.s0, l_sum.s0);
      _DORY_BQ_FA2_SM(1, P.s1, m_max.s1, l_sum.s1);
      _DORY_BQ_FA2_SM(2, P.s2, m_max.s2, l_sum.s2);
      _DORY_BQ_FA2_SM(3, P.s3, m_max.s3, l_sum.s3);
      _DORY_BQ_FA2_SM(4, P.s4, m_max.s4, l_sum.s4);
      _DORY_BQ_FA2_SM(5, P.s5, m_max.s5, l_sum.s5);
      _DORY_BQ_FA2_SM(6, P.s6, m_max.s6, l_sum.s6);
      _DORY_BQ_FA2_SM(7, P.s7, m_max.s7, l_sum.s7);
      #undef _DORY_BQ_FA2_SM

      // 3. O_q[8, 32] += P[8, 16] @ V_sub[16, 32] via 2x XMX DPAS.f16
      int vr = sub << 4;
      #define _DORY_BQ_FA2_PV(DB, OACC) do {                                                 \
        int _d = d_base + ((DB) << 4) + lane;                                                \
        int8 _vb = as_int8((uint8)(                                                          \
            (uint)sm.kv.sV[vr +  0][_d] | ((uint)sm.kv.sV[vr +  1][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  2][_d] | ((uint)sm.kv.sV[vr +  3][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  4][_d] | ((uint)sm.kv.sV[vr +  5][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  6][_d] | ((uint)sm.kv.sV[vr +  7][_d] << 16u),              \
            (uint)sm.kv.sV[vr +  8][_d] | ((uint)sm.kv.sV[vr +  9][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 10][_d] | ((uint)sm.kv.sV[vr + 11][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 12][_d] | ((uint)sm.kv.sV[vr + 13][_d] << 16u),              \
            (uint)sm.kv.sV[vr + 14][_d] | ((uint)sm.kv.sV[vr + 15][_d] << 16u)));            \
        (OACC) = intel_sub_group_f16_f16_matrix_mad_k16(P, _vb, (OACC));                     \
      } while (0)

      _DORY_BQ_FA2_PV(0, o0);
      _DORY_BQ_FA2_PV(1, o1);
      #undef _DORY_BQ_FA2_PV

      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }

  // Stage normalized rotated O rows into aliased sm.sO[24][128], then inverse FWHT-128 ONCE.
  barrier(CLK_LOCAL_MEM_FENCE);
  #define _DORY_BQ_FA2_STAGE(R, LVAL) do {                                                   \
    float _inv = ((LVAL) > 0.0f) ? (1.0f / (LVAL)) : 0.0f;                                   \
    int _row = (g << 3) + (R);                                                               \
    sm.sO[_row][d_base +  0 + lane] = o0.s##R * _inv;                                        \
    sm.sO[_row][d_base + 16 + lane] = o1.s##R * _inv;                                        \
  } while (0)

  _DORY_BQ_FA2_STAGE(0, l_sum.s0); _DORY_BQ_FA2_STAGE(1, l_sum.s1);
  _DORY_BQ_FA2_STAGE(2, l_sum.s2); _DORY_BQ_FA2_STAGE(3, l_sum.s3);
  _DORY_BQ_FA2_STAGE(4, l_sum.s4); _DORY_BQ_FA2_STAGE(5, l_sum.s5);
  _DORY_BQ_FA2_STAGE(6, l_sum.s6); _DORY_BQ_FA2_STAGE(7, l_sum.s7);
  #undef _DORY_BQ_FA2_STAGE
  barrier(CLK_LOCAL_MEM_FENCE);

  __attribute__((opencl_unroll_hint(1)))
  for (int step = 0; step < 2; ++step) {
    int r = (sg << 1) + step;
    int gr = r >> 3;
    int mr = r & 7;
    uint qt = t0 + (uint)mr;
    if (qt < T) {
      float4 a0 = ((__local const float4*)sm.sO[r])[lane * 2 + 0];
      float4 a1 = ((__local const float4*)sm.sO[r])[lane * 2 + 1];
      float ov[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      dory_tq_fwht128_sg16(ov, lane, 1, salt);
      uint qhr = kvh * 3u + (uint)gr;
      __global float4* dst = (__global float4*)(
          out + ((size_t)qt * (size_t)DORY_ATTN_Q_HEADS + (size_t)qhr) * (size_t)DORY_ATTN_HEAD_DIM);
      dst[lane * 2 + 0] = (float4)(ov[0], ov[1], ov[2], ov[3]);
      dst[lane * 2 + 1] = (float4)(ov[4], ov[5], ov[6], ov[7]);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_tq8(
    __global const float* k_in,
    __global const float* v_in,
    __global uchar* k_cache,
    __global uchar* v_cache,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint kvh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || t >= T) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint salt = dory_tq_kv_salt(vattn, kvh);
  uint phys_tok = dory2_phys_tok(pos + t, page_table);
  size_t in_off = ((size_t)t * (size_t)DORY_ATTN_KV_HEADS + (size_t)kvh) * (size_t)DORY_ATTN_HEAD_DIM;
  if (sg == 0) {
    __global const float4* k4 = (__global const float4*)(k_in + in_off);
    float4 a = k4[lane * 2 + 0];
    float4 b = k4[lane * 2 + 1];
    float kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __global uchar* k_row = k_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
    dory_tq8_quant_store_sg16(kv, k_row, kvh, lane, salt);
  } else {
    __global const float4* v4 = (__global const float4*)(v_in + in_off);
    float4 a = v4[lane * 2 + 0];
    float4 b = v4[lane * 2 + 1];
    float vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __global uchar* v_row = v_cache + (size_t)phys_tok * (size_t)DORY_TQ8_K_ROW_BYTES;
    dory_tq8_quant_store_sg16(vv, v_row, kvh, lane, salt);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_decode_fast_tq8(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;
  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core_ex(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, (int)get_local_id(0), s_m, s_l, s_o, 1);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn_tq8(
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global float* out,
    uint T,
    uint pos,
    uint vattn,
    __global const int* page_table) {
  uint qh = (uint)get_group_id(0);
  uint t = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || t >= T) return;
  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)t * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core_ex(
      q + q_base, k_cache, v_cache, out + q_base, page_table,
      qh / 3u, pos + t + 1u, vattn, (int)get_local_id(0), s_m, s_l, s_o, 1);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_tq8_batched(
    __global const float* k_in,
    __global const float* v_in,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    uint vattn,
    uint kv_layer_stride,
    uint B,
    __global const int* page_table,
    uint page_table_stride) {
  uint kvh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || b >= B) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int sl = batch_slots[b];
  uint pos = batch_pos[b];
  __global const int* pt =
      (page_table != 0) ? (page_table + (size_t)sl * (size_t)page_table_stride) : 0;
  uint phys_tok = dory2_phys_tok(pos, pt);
  uint salt = dory_tq_kv_salt(vattn, kvh);
  size_t in_off = ((size_t)b * (size_t)DORY_ATTN_KV_HEADS + (size_t)kvh) * (size_t)DORY_ATTN_HEAD_DIM;
  size_t kv_off = ((size_t)vattn * (size_t)kv_layer_stride + (size_t)phys_tok) * (size_t)DORY_TQ8_K_ROW_BYTES;
  if (sg == 0) {
    __global const float4* k4 = (__global const float4*)(k_in + in_off);
    float4 a = k4[lane * 2 + 0];
    float4 b4 = k4[lane * 2 + 1];
    float kv[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
    __global uchar* k_row = (__global uchar*)(uintptr_t)slot_kv_k_ptrs[sl] + kv_off;
    dory_tq8_quant_store_sg16(kv, k_row, kvh, lane, salt);
  } else {
    __global const float4* v4 = (__global const float4*)(v_in + in_off);
    float4 a = v4[lane * 2 + 0];
    float4 b4 = v4[lane * 2 + 1];
    float vv[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
    __global uchar* v_row = (__global uchar*)(uintptr_t)slot_kv_v_ptrs[sl] + kv_off;
    dory_tq8_quant_store_sg16(vv, v_row, kvh, lane, salt);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn_batched_tq8(
    __global const float* q,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    __global float* out,
    uint vattn,
    uint kv_layer_stride,
    uint B,
    __global const int* page_table,
    uint page_table_stride) {
  uint qh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || b >= B) return;
  int sl = batch_slots[b];
  uint seq_len = batch_pos[b] + 1u;
  size_t layer_bytes = (size_t)kv_layer_stride * (size_t)DORY_TQ8_K_ROW_BYTES;
  __global const uchar* k_cache =
      (__global const uchar*)(uintptr_t)slot_kv_k_ptrs[sl] + (size_t)vattn * layer_bytes;
  __global const uchar* v_cache =
      (__global const uchar*)(uintptr_t)slot_kv_v_ptrs[sl] + (size_t)vattn * layer_bytes;
  __global const int* pt =
      (page_table != 0) ? (page_table + (size_t)sl * (size_t)page_table_stride) : 0;
  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)b * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core_ex(
      q + q_base, k_cache, v_cache, out + q_base, pt,
      qh / 3u, seq_len, vattn, (int)get_local_id(0), s_m, s_l, s_o, 1);
}

// ===========================================================================
// 8. ELR Loop Seam Entry & Adaptive-Delta State Update / Exit Kernels
// ===========================================================================

// Loop seam entry. Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_seam_entry(
    __global const float* state,
    __global const float* h_in,
    __global const float* entry_norm,
    __global const float* entry_gamma,
    __global const float* entry_beta,
    __global const float* input_mix,
    __global float* loop_input_out,
    __global float* cur_out,
    uint M,
    uint D,
    uint depth,
    float eps) {
  uint m = (uint)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  size_t row = (size_t)m * (size_t)D;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < D; j += 256u) {
    float li = state[row + (size_t)j] + h_in[row + (size_t)j];
    loop_input_out[row + (size_t)j] = li;
    if (depth == 0u) {
      cur_out[row + (size_t)j] = li;
    } else {
      sq = fma(li, li, sq);
    }
  }
  if (depth == 0u) return;

  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / (float)D + eps);
  for (uint j = (uint)tid; j < D; j += 256u) {
    float nrm = loop_input_out[row + (size_t)j] * inv * entry_norm[j];
    cur_out[row + (size_t)j] = fma(1.0f + entry_gamma[j], nrm,
                                   fma(input_mix[j], h_in[row + (size_t)j], entry_beta[j]));
  }
}

// State update + exit gate. Grid: (ceil(M * D / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_state_update_exit(
    __global float* state,
    __global const float* cur,
    __global const float* update_proj,
    __global const float* base_alpha_raw,
    __global const float* exit_gate,
    uint M,
    uint D,
    uint depth) {
  uint idx = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint total = M * D;
  if (idx >= total) return;
  uint j = idx % D;
  float st = state[idx];
  float beta = dory_sigmoid(update_proj[idx]) * dory_softplus(base_alpha_raw[j]);
  float new_state = fma(beta, cur[idx] - st, st);
  float prior = (depth == 0u) ? 1.0f : 0.0f;
  state[idx] = fma(prior + exit_gate[j], new_state - st, st);
}

// ===========================================================================
// 9. Argmax & Calibration Hessian Accumulation Kernels
// ===========================================================================

// Greedy argmax over vocab logits (lowest-index tie-break).
// Grid: (M, 1, 1) (M=1..8), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_argmax(
    __global const float* logits,
    __global int* out_idx,
    uint vocab) {
  uint row = (uint)get_group_id(0);
  __global const float* row_logits = logits + (size_t)row * (size_t)vocab;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;

  float bv = -1e38f;
  int bi = 0;
  for (uint i = (uint)tid; i < vocab; i += 256u) {
    float v = row_logits[i];
    if (i == (uint)tid || v > bv || (v == bv && (int)i < bi)) {
      bv = v;
      bi = (int)i;
    }
  }
  for (uint off = 8u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(bv, off);
    int oi = intel_sub_group_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __local float sv[16];
  __local int si[16];
  if (lane == 0) {
    sv[sg] = bv;
    si[sg] = bi;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float gv = sv[0];
    int gi = si[0];
    for (int s = 1; s < 16; ++s) {
      if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) {
        gv = sv[s];
        gi = si[s];
      }
    }
    out_idx[row] = gi;
  }
}

// Accumulate diagonal of H = X^T X. Grid: (ceil(K / 256), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gram_diag(
    __global const float* x,
    __global float* diag_out,
    uint M,
    uint K) {
  uint k = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  if (k >= K) return;
  float acc = 0.0f;
  for (uint m = 0u; m < M; ++m) {
    float v = x[(size_t)m * (size_t)K + (size_t)k];
    acc = fma(v, v, acc);
  }
  diag_out[k] = acc;
}

// Accumulate block-128 Gram matrices H_b[128, 128] = X_b^T X_b.
// Grid: (K / 128, 128, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gram_block128(
    __global const float* x,
    __global float* blk_out,
    uint M,
    uint K) {
  uint blk = (uint)get_group_id(0);
  uint i = (uint)get_group_id(1);
  uint j = (uint)get_local_id(0);
  uint c0 = blk * 128u;
  if (c0 + i >= K || c0 + j >= K) return;

  float acc = 0.0f;
  for (uint m = 0u; m < M; ++m) {
    __global const float* xm = x + (size_t)m * (size_t)K + (size_t)c0;
    acc = fma(xm[i], xm[j], acc);
  }
  blk_out[((size_t)blk * 128u + (size_t)i) * 128u + (size_t)j] = acc;
}

// ===========================================================================
// 10. Wave A High-Throughput Xe2 Kernels: Packed Gather, Hot Fusions & C=32 Batch
// ===========================================================================

// Gather selected rows from src[total_tok, D] into compact dst[n_rows, D].
// Grid: (n_rows, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gather_rows_f32(
    __global const float* src,
    __global const int* row_indices,
    __global float* dst,
    uint n_rows,
    uint D) {
  uint r = (uint)get_group_id(0);
  if (r >= n_rows) return;
  int src_row = row_indices[r];
  if (src_row < 0) return;
  __global const float4* sp4 = (__global const float4*)(src + (size_t)(uint)src_row * (size_t)D);
  __global float4* dp4 = (__global float4*)(dst + (size_t)r * (size_t)D);
  uint n4 = D >> 2;
  for (uint i = (uint)get_local_id(0); i < n4; i += 256u) {
    dp4[i] = sp4[i];
  }
}

// Fast packed BF16 multi-row option-slice gather.
// Grid: (ceil(n_opts / 8), 1, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_gather_bf16_packed(
    __global const ushort* lm_head_bf16,
    __global const int* opt_tok_ids,
    __global const int* opt_row_ids,
    __global const float* x,
    __global float* out_logits,
    uint n_opts,
    uint cols,
    uint vocab) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint o_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  if (o_idx >= n_opts) return;

  int tok = opt_tok_ids[o_idx];
  if (tok < 0 || (uint)tok >= vocab) {
    if (lane == 0) out_logits[o_idx] = -1e30f;
    return;
  }
  uint row = (opt_row_ids != 0) ? (uint)opt_row_ids[o_idx] : 0u;
  __global const uint4* wv = (__global const uint4*)(lm_head_bf16 + (size_t)(uint)tok * (size_t)cols);
  __global const float4* xv = (__global const float4*)(x + (size_t)row * (size_t)cols);
  uint n_vec = cols >> 3;
  float acc = 0.0f;
  for (uint v = (uint)lane; v < n_vec; v += 16u) {
    uint4 p = wv[v];
    float4 x0 = xv[v * 2u];
    float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory_bf16_to_f32((ushort)(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.x >> 16u)), x0.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.y >> 16u)), x0.w, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.z >> 16u)), x1.y, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory_bf16_to_f32((ushort)(p.w >> 16u)), x1.w, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out_logits[o_idx] = acc;
}

// Fast packed Q8_0 SOA multi-row option-slice gather.
// Grid: (ceil(n_opts / 8), 1, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_lm_head_gather_q8_0_packed(
    __global const uchar* lm_head_qs,
    __global const ushort* lm_head_d,
    __global const int* opt_tok_ids,
    __global const int* opt_row_ids,
    __global const char* x_qs,
    __global const float* x_d,
    __global float* out_logits,
    uint n_opts,
    uint cols,
    uint vocab) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint o_idx = (uint)get_group_id(0) * 8u + (uint)sg;
  if (o_idx >= n_opts) return;

  int tok = opt_tok_ids[o_idx];
  if (tok < 0 || (uint)tok >= vocab) {
    if (lane == 0) out_logits[o_idx] = -1e30f;
    return;
  }
  uint row = (opt_row_ids != 0) ? (uint)opt_row_ids[o_idx] : 0u;
  uint n16 = cols >> 4;
  uint nblk = cols >> 5;
  __global const uint4* wv = (__global const uint4*)(lm_head_qs + (size_t)(uint)tok * (size_t)cols);
  __global const ushort* wd = lm_head_d + (size_t)(uint)tok * (size_t)nblk;
  __global const uint4* x4 = (__global const uint4*)(x_qs + (size_t)row * (size_t)cols);
  __global const float* xd = x_d + (size_t)row * (size_t)nblk;

  float acc = 0.0f;
  for (uint i = (uint)lane; i < n16; i += 16u) {
    uint b = i >> 1;
    int dp = dory_sdot16(wv[i], x4[i]);
    acc = fma(dory_f16_to_f32(wd[b]) * xd[b], (float)dp, acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out_logits[o_idx] = acc;
}

// Fused RMSNorm + affine loop modulation.
// Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_rmsnorm_affine_mod(
    __global const float* x,
    __global const float* w,
    __global const float* gamma,
    __global const float* beta,
    __global float* out,
    uint M,
    uint D,
    float eps) {
  uint m = (uint)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  __global const float* xm = x + (size_t)m * (size_t)D;
  __global float* om = out + (size_t)m * (size_t)D;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < D; j += 256u) {
    float v = xm[j];
    sq = fma(v, v, sq);
  }
  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / (float)D + eps);
  for (uint j = (uint)tid; j < D; j += 256u) {
    float nrm = xm[j] * inv * w[j];
    om[j] = fma(1.0f + gamma[j], nrm, beta[j]);
  }
}

// Fused unconditioned residual add + next layer's RMSNorm.
// Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_add_rmsnorm(
    __global float* x,
    __global const float* y,
    __global const float* next_w,
    __global float* out_normed,
    uint M,
    uint D,
    float eps) {
  uint m = (uint)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  __global float* xm = x + (size_t)m * (size_t)D;
  __global const float* ym = y + (size_t)m * (size_t)D;
  __global float* om = out_normed + (size_t)m * (size_t)D;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < D; j += 256u) {
    float v = xm[j] + ym[j];
    xm[j] = v;
    sq = fma(v, v, sq);
  }
  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / (float)D + eps);
  for (uint j = (uint)tid; j < D; j += 256u) {
    om[j] = xm[j] * inv * next_w[j];
  }
}

// Fused gated residual add + next conditioned layer's RMSNorm + affine loop modulation.
// Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gated_residual_rmsnorm_affine(
    __global float* x,
    __global const float* y,
    __global const float* gate,
    __global const float* next_w,
    __global const float* next_gamma,
    __global const float* next_beta,
    __global float* out_x_hat,
    uint M,
    uint D,
    float eps) {
  uint m = (uint)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  __local float s16[16];
  __global float* xm = x + (size_t)m * (size_t)D;
  __global const float* ym = y + (size_t)m * (size_t)D;
  __global float* om = out_x_hat + (size_t)m * (size_t)D;

  float sq = 0.0f;
  for (uint j = (uint)tid; j < D; j += 256u) {
    float v = fma(1.0f + gate[j], ym[j], xm[j]);
    xm[j] = v;
    sq = fma(v, v, sq);
  }
  float total_sq = dory_wg256_sum(sq, s16, tid);
  float inv = rsqrt(total_sq / (float)D + eps);
  for (uint j = (uint)tid; j < D; j += 256u) {
    float nrm = xm[j] * inv * next_w[j];
    om[j] = fma(1.0f + next_gamma[j], nrm, next_beta[j]);
  }
}

// Fused adapter gate scale + BF16 cond_up_proj accumulate (x_hat += W_up @ (adapter * gate)).
// Grid: (ceil(rows / 16), batch, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_adapter_scale_up_bf16(
    __global const ushort* w_up_bf16,
    __global const float* adapter_in,
    __global const float* adapter_gate,
    __global float* x_hat_io,
    uint rows,
    uint rank,
    uint batch) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint row0 = (uint)get_group_id(0) * 16u + (uint)(sg << 1);
  uint m = (uint)get_group_id(1);
  if (row0 >= rows || m >= batch) return;
  int has1 = (row0 + 1u < rows);

  __global const uint4* wv0 = (__global const uint4*)(w_up_bf16 + (size_t)row0 * (size_t)rank);
  __global const uint4* wv1 = has1 ? (__global const uint4*)(w_up_bf16 + (size_t)(row0 + 1u) * (size_t)rank) : wv0;
  __global const float4* av = (__global const float4*)(adapter_in + (size_t)m * (size_t)rank);
  __global const float4* gv = (__global const float4*)adapter_gate;
  uint n_vec = rank >> 3;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (uint v = (uint)lane; v < n_vec; v += 16u) {
    float4 x0 = av[v * 2u] * gv[v * 2u];
    float4 x1 = av[v * 2u + 1u] * gv[v * 2u + 1u];
    uint4 p0 = wv0[v];
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.x & 0xFFFFu)), x0.x, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.x >> 16u)), x0.y, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.y & 0xFFFFu)), x0.z, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.y >> 16u)), x0.w, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.z & 0xFFFFu)), x1.x, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.z >> 16u)), x1.y, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.w & 0xFFFFu)), x1.z, acc0);
    acc0 = fma(dory_bf16_to_f32((ushort)(p0.w >> 16u)), x1.w, acc0);
    if (has1) {
      uint4 p1 = wv1[v];
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.x & 0xFFFFu)), x0.x, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.x >> 16u)), x0.y, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.y & 0xFFFFu)), x0.z, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.y >> 16u)), x0.w, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.z & 0xFFFFu)), x1.x, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.z >> 16u)), x1.y, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.w & 0xFFFFu)), x1.z, acc1);
      acc1 = fma(dory_bf16_to_f32((ushort)(p1.w >> 16u)), x1.w, acc1);
    }
  }
  acc0 = sub_group_reduce_add(acc0);
  if (has1) acc1 = sub_group_reduce_add(acc1);
  if (lane == 0) {
    __global float* dst0 = x_hat_io + (size_t)m * (size_t)rows + (size_t)row0;
    dst0[0] += acc0;
    if (has1) dst0[1] += acc1;
  }
}

// Single-launch fused M=1 / B-slot GDP step:
//   conv1d_silu + qk_norm + scalars + 3-Householder gdp_scan + gdp_gated_rmsnorm!
// Grid: (8, B, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gdp_step_m1_fused(
    __global const float* conv_raw,
    __global const float* conv_w,
    __global const float* a_raw,
    __global const float* b_raw,
    __global const float* a_log,
    __global const float* dt_bias,
    __global const float* z,
    __global const float* gdp_norm_w,
    __global const ulong* slot_gdp_s_ptrs,
    __global const ulong* slot_gdp_conv_ptrs,
    __global const int* batch_slots,
    __global float* out,
    uint vgdp,
    uint B,
    float eps) {
  uint kh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (kh >= 8u || b >= B) return;

  int tid = (int)get_local_id(0);
  int sl = batch_slots[b];
  __global float* state_s = (__global float*)(uintptr_t)slot_gdp_s_ptrs[sl] +
                            (size_t)vgdp * (size_t)(96u * 64u * 32u);
  __global float* conv_state = (__global float*)(uintptr_t)slot_gdp_conv_ptrs[sl] +
                               (size_t)vgdp * (size_t)(3u * 11264u);
  __global const float* raw_b = conv_raw + (size_t)b * 11264u;

  __local float s_q[64];
  __local float s_k[3][64];
  __local float s_dec[12];
  __local float s_beta[3][12];
  __local float s_red[8][32];
  __local float s_delta[32];
  __local float s_g[384];
  __local float s_sg[16];

  if (tid < 12) {
    uint vh = kh * 12u + (uint)tid;
    s_dec[tid] = exp(-exp(a_log[vh]) * dory_softplus(a_raw[(size_t)b * 96u + vh] + dt_bias[vh]));
  }
  if (tid < 36) {
    uint u = (uint)tid / 12u;
    uint g = (uint)tid % 12u;
    uint vh = kh * 12u + g;
    s_beta[u][g] = dory_sigmoid(b_raw[((size_t)b * 3u + u) * 96u + vh]);
  }

  {
    uint h = (uint)tid >> 6;
    uint d = (uint)tid & 63u;
    uint ch = (h == 0u) ? (10752u + kh * 64u + d)
                        : (9216u + ((h - 1u) * 8u + kh) * 64u + d);
    __global const float* w = conv_w + (size_t)ch * 4u;
    float s0 = conv_state[(size_t)0u * 11264u + (size_t)ch];
    float s1 = conv_state[(size_t)1u * 11264u + (size_t)ch];
    float s2 = conv_state[(size_t)2u * 11264u + (size_t)ch];
    float cur = raw_b[ch];
    float cv = dory_silu(fma(cur, w[3], fma(s2, w[2], fma(s1, w[1], s0 * w[0]))));
    conv_state[(size_t)0u * 11264u + (size_t)ch] = s1;
    conv_state[(size_t)1u * 11264u + (size_t)ch] = s2;
    conv_state[(size_t)2u * 11264u + (size_t)ch] = cur;

    float sq = sub_group_reduce_add(cv * cv);
    if ((tid & 15) == 0) s_sg[tid >> 4] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = s_sg[h * 4u] + s_sg[h * 4u + 1u] + s_sg[h * 4u + 2u] + s_sg[h * 4u + 3u];
    float sc = (h == 0u) ? (rsqrt(tot + 1e-6f) * 0.125f) : rsqrt(tot + 1e-6f);
    float nv = cv * sc;
    if (h == 0u) s_q[d] = nv;
    else s_k[h - 1u][d] = nv;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  int col = tid & 31;
  int grp = tid >> 5;
  __global const float* z_base = z + (size_t)b * 3072u + (size_t)kh * 384u;

  __attribute__((opencl_unroll_hint(1)))
  for (uint g = 0u; g < 12u; ++g) {
    uint vh = kh * 12u + g;
    __global float* sh = state_s + (size_t)vh * (size_t)(64u * 32u);
    float dec = s_dec[g];

    float lane_s[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      lane_s[n] = sh[(grp + 8 * n) * 32 + col] * dec;
    }

    __attribute__((opencl_unroll_hint(1)))
    for (uint u = 0u; u < 3u; ++u) {
      float inner = 0.0f;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        inner = fma(lane_s[n], s_k[u][grp + 8 * n], inner);
      }
      s_red[grp][col] = inner;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (grp == 0) {
        float sk = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col]
                 + s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
        uint vch = (u * 96u + vh) * 32u + (uint)col;
        __global const float* vw = conv_w + (size_t)vch * 4u;
        float vs0 = conv_state[(size_t)0u * 11264u + (size_t)vch];
        float vs1 = conv_state[(size_t)1u * 11264u + (size_t)vch];
        float vs2 = conv_state[(size_t)2u * 11264u + (size_t)vch];
        float vcur = raw_b[vch];
        float vconv = dory_silu(fma(vcur, vw[3], fma(vs2, vw[2], fma(vs1, vw[1], vs0 * vw[0]))));
        conv_state[(size_t)0u * 11264u + (size_t)vch] = vs1;
        conv_state[(size_t)1u * 11264u + (size_t)vch] = vs2;
        conv_state[(size_t)2u * 11264u + (size_t)vch] = vcur;
        s_delta[col] = s_beta[u][g] * (vconv - sk);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      float delta = s_delta[col];
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        lane_s[n] = fma(delta, s_k[u][grp + 8 * n], lane_s[n]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    float ro = 0.0f;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      sh[(grp + 8 * n) * 32 + col] = lane_s[n];
      ro = fma(lane_s[n], s_q[grp + 8 * n], ro);
    }
    s_red[grp][col] = ro;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (grp == 0) {
      float ro_tot = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col]
                   + s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
      uint j = g * 32u + (uint)col;
      s_g[j] = ro_tot * dory_silu(z_base[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  float sq = 0.0f;
  for (uint j = (uint)tid; j < 384u; j += 256u) {
    float gv = s_g[j];
    sq = fma(gv, gv, sq);
  }
  float total_sq = dory_wg256_sum(sq, s_sg, tid);
  float inv = rsqrt(total_sq / 384.0f + eps);
  __global const float* nw = gdp_norm_w + (size_t)kh * 384u;
  __global float* out_b = out + (size_t)b * 3072u + (size_t)kh * 384u;
  for (uint j = (uint)tid; j < 384u; j += 256u) {
    out_b[j] = s_g[j] * inv * nw[j];
  }
}

// Batched B-slot single-token FP16 KV cache append.
// Grid: (ceil(kv_dim / 256), B, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_fp16_batched(
    __global const float* k_in,
    __global const float* v_in,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    uint vattn,
    uint max_ctx,
    uint B,
    uint kv_dim) {
  uint d = (uint)get_group_id(0) * 256u + (uint)get_local_id(0);
  uint b = (uint)get_group_id(1);
  if (b >= B || d >= kv_dim) return;
  int sl = batch_slots[b];
  uint pos = batch_pos[b];
  size_t layer_elems = (size_t)max_ctx * (size_t)kv_dim;
  __global ushort* kc = (__global ushort*)(uintptr_t)slot_kv_k_ptrs[sl] + (size_t)vattn * layer_elems;
  __global ushort* vc = (__global ushort*)(uintptr_t)slot_kv_v_ptrs[sl] + (size_t)vattn * layer_elems;
  size_t src = (size_t)b * (size_t)kv_dim + (size_t)d;
  size_t dst = (size_t)pos * (size_t)kv_dim + (size_t)d;
  kc[dst] = dory_f32_to_f16(k_in[src]);
  vc[dst] = dory_f32_to_f16(v_in[src]);
}

// Batched B-slot single-token causal NoPE GQA attention (zero-barrier-in-KV-loop simd16 split-KV).
// Grid: (24, B, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn_batched(
    __global const float* q,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    __global float* out,
    uint vattn,
    uint max_ctx,
    uint B) {
  uint qh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || b >= B) return;

  int sl = batch_slots[b];
  uint seq_len = batch_pos[b] + 1u;
  uint kv_stride = (uint)(DORY_ATTN_KV_HEADS * DORY_ATTN_HEAD_DIM);
  size_t layer_elems = (size_t)max_ctx * (size_t)kv_stride;
  __global const ushort* k_cache =
      (__global const ushort*)(uintptr_t)slot_kv_k_ptrs[sl] + (size_t)vattn * layer_elems;
  __global const ushort* v_cache =
      (__global const ushort*)(uintptr_t)slot_kv_v_ptrs[sl] + (size_t)vattn * layer_elems;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)b * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base,
      qh / 3u, seq_len, (int)get_local_id(0), s_m, s_l, s_o);
}

// Batched B-slot single-token BlendQ KV cache append (K=TQ8 1040B/tok, V=TQ4 528B/tok).
// Grid: (8, B, 1), Local: (32, 1, 1) — sg0 encodes K, sg1 encodes V in parallel.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_kv_append_blendq_batched(
    __global const float* k_in,
    __global const float* v_in,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    uint vattn,
    uint kv_layer_stride,
    uint B,
    __global const int* page_table,
    uint page_table_stride) {
  uint kvh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (kvh >= (uint)DORY_ATTN_KV_HEADS || b >= B) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int sl = batch_slots[b];
  uint pos = batch_pos[b];
  __global const int* pt =
      (page_table != 0) ? (page_table + (size_t)sl * (size_t)page_table_stride) : 0;
  uint phys_tok = dory2_phys_tok(pos, pt);
  uint salt = dory_tq_kv_salt(vattn, kvh);
  size_t in_off = ((size_t)b * (size_t)DORY_ATTN_KV_HEADS + (size_t)kvh) * (size_t)DORY_ATTN_HEAD_DIM;
  if (sg == 0) {
    __global const float4* k4 = (__global const float4*)(k_in + in_off);
    float4 a = k4[lane * 2 + 0];
    float4 b4 = k4[lane * 2 + 1];
    float kv[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
    size_t k_off = ((size_t)vattn * (size_t)kv_layer_stride + (size_t)phys_tok) * (size_t)DORY_TQ8_K_ROW_BYTES;
    __global uchar* k_row = (__global uchar*)(uintptr_t)slot_kv_k_ptrs[sl] + k_off;
    dory_tq8_quant_store_sg16(kv, k_row, kvh, lane, salt);
  } else {
    __global const float4* v4 = (__global const float4*)(v_in + in_off);
    float4 a = v4[lane * 2 + 0];
    float4 b4 = v4[lane * 2 + 1];
    float vv[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
    size_t v_off = ((size_t)vattn * (size_t)kv_layer_stride + (size_t)phys_tok) * (size_t)DORY_TQ4_V_ROW_BYTES;
    __global uchar* v_row = (__global uchar*)(uintptr_t)slot_kv_v_ptrs[sl] + v_off;
    dory_tq4_quant_store_sg16(vv, v_row, kvh, lane, salt);
  }
}

// Batched B-slot single-token causal NoPE GQA BlendQ attention (zero-barrier simd16 split-KV).
// Grid: (24, B, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gqa_attn_batched_blendq(
    __global const float* q,
    __global const ulong* slot_kv_k_ptrs,
    __global const ulong* slot_kv_v_ptrs,
    __global const int* batch_slots,
    __global const uint* batch_pos,
    __global float* out,
    uint vattn,
    uint kv_layer_stride,
    uint B,
    __global const int* page_table,
    uint page_table_stride) {
  uint qh = (uint)get_group_id(0);
  uint b = (uint)get_group_id(1);
  if (qh >= (uint)DORY_ATTN_Q_HEADS || b >= B) return;

  int sl = batch_slots[b];
  uint seq_len = batch_pos[b] + 1u;
  size_t layer_k_bytes = (size_t)kv_layer_stride * (size_t)DORY_TQ8_K_ROW_BYTES;
  size_t layer_v_bytes = (size_t)kv_layer_stride * (size_t)DORY_TQ4_V_ROW_BYTES;
  __global const uchar* k_cache =
      (__global const uchar*)(uintptr_t)slot_kv_k_ptrs[sl] + (size_t)vattn * layer_k_bytes;
  __global const uchar* v_cache =
      (__global const uchar*)(uintptr_t)slot_kv_v_ptrs[sl] + (size_t)vattn * layer_v_bytes;
  __global const int* pt =
      (page_table != 0) ? (page_table + (size_t)sl * (size_t)page_table_stride) : 0;

  __local float s_m[8];
  __local float s_l[8];
  __local float s_o[8][128];
  size_t q_base = ((size_t)b * (size_t)DORY_ATTN_Q_HEADS + (size_t)qh) * (size_t)DORY_ATTN_HEAD_DIM;
  dory_gqa_decode_blendq_sg16_core(
      q + q_base, k_cache, v_cache, out + q_base, pt,
      qh / 3u, seq_len, vattn, (int)get_local_id(0), s_m, s_l, s_o);
}


// ---------------------------------------------------------------------------
// Wave-2 Roofline Kernels for Intel Xe2 BMG (M=1..8 Native T5P5 XMX Quad MR8,
// Q8_0 SOA MR8 lm_head, BF16 Pair MR8, Fused ReLU^2 + FITQ2 Prep-X)
// ---------------------------------------------------------------------------

// Grid: (ceil((K_pad / 128) / 8), M, 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_relu2_fitq2_prep_x(
    __global const float* x_f32,
    __global const uchar* suh_bits,
    __global char* x_q8,
    __global float2* x_ds,
    uint M,
    uint logical_K,
    uint K_pad) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int blk = (int)get_group_id(0) * 8 + sg;
  uint m = (uint)get_group_id(1);
  if (m >= M || (uint)(blk << 7) >= K_pad) return;

  int c0 = (blk << 7) + (lane << 3);
  __global const float* xm = x_f32 + (size_t)m * (size_t)logical_K;
  float v[8];
  if ((uint)(c0 + 7) < logical_K) {
    float4 a = fmax((float4)(0.0f), vload4(0, xm + c0));
    float4 b = fmax((float4)(0.0f), vload4(1, xm + c0));
    a = a * a;
    b = b * b;
    if (suh_bits != 0) {
      uchar sb = suh_bits[c0 >> 3];
      v[0] = (sb & 1u) ? -a.x : a.x;
      v[1] = (sb & 2u) ? -a.y : a.y;
      v[2] = (sb & 4u) ? -a.z : a.z;
      v[3] = (sb & 8u) ? -a.w : a.w;
      v[4] = (sb & 16u) ? -b.x : b.x;
      v[5] = (sb & 32u) ? -b.y : b.y;
      v[6] = (sb & 64u) ? -b.z : b.z;
      v[7] = (sb & 128u) ? -b.w : b.w;
    } else {
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      float r = ((uint)c < logical_K) ? fmax(0.0f, xm[c]) : 0.0f;
      float val = r * r;
      v[i] = (suh_bits != 0 && (uint)c < logical_K) ? (val * dory_suh_sign_at(suh_bits, c)) : val;
    }
  }

  if (suh_bits != 0) {
    dory_fwht128_simd16(v, lane);
  }

  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmax(amax, fabs(v[i]));
  amax = sub_group_reduce_max(amax);

  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = clamp((int)rint(v[i] * inv_d), -127, 127);
    q[i] = qi;
    qsum += qi;
  }
  qsum = sub_group_reduce_add(qsum);

  uint n_ksup = K_pad >> 7;
  if (lane == 0) {
    x_ds[(size_t)m * (size_t)n_ksup + (size_t)blk] = (float2)(d, d * (float)qsum);
  }
  uint pk0 = ((uint)q[0] & 0xFFu) | (((uint)q[1] & 0xFFu) << 8u) |
             (((uint)q[2] & 0xFFu) << 16u) | (((uint)q[3] & 0xFFu) << 24u);
  uint pk1 = ((uint)q[4] & 0xFFu) | (((uint)q[5] & 0xFFu) << 8u) |
             (((uint)q[6] & 0xFFu) << 16u) | (((uint)q[7] & 0xFFu) << 24u);
  __global uint2* dst = (__global uint2*)(x_q8 + (size_t)m * (size_t)K_pad + (size_t)c0);
  *dst = (uint2)(pk0, pk1);
}

// Multi-row M=1..8 Q8_0 SOA GEMV (replaces 64x64 k_gemm_q8_0_dpas cliff at M=2..8!).
// Grid: (ceil(rows / 16), ceil(batch / 8), 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_q8_0_soa_mr8(
    __global const uchar* w_qs,
    __global const ushort* w_d,
    __global const char* x_qs,
    __global const float* x_d,
    __global const float* bias,
    __global float* y,
    uint rows,
    uint cols,
    uint batch,
    uint out_stride,
    uint col_offset,
    uint add_mode) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint r0 = (uint)get_group_id(0) * 16u + (uint)(sg << 1);
  uint m_base = (uint)get_group_id(1) * 8u;
  if (r0 >= rows || m_base >= batch) return;
  uint m_cnt = min(8u, batch - m_base);
  int has1 = (r0 + 1u < rows);

  uint n16 = cols >> 4;
  uint nblk = cols >> 5;
  __global const uint4* w0 = (__global const uint4*)(w_qs + (size_t)r0 * (size_t)cols);
  __global const uint4* w1 = has1 ? (__global const uint4*)(w_qs + (size_t)(r0 + 1u) * (size_t)cols) : w0;
  __global const ushort* d0 = w_d + (size_t)r0 * (size_t)nblk;
  __global const ushort* d1 = has1 ? (w_d + (size_t)(r0 + 1u) * (size_t)nblk) : d0;

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  __attribute__((opencl_unroll_hint(1)))
  for (uint i = (uint)lane; i < n16; i += 16u) {
    uint b = i >> 1;
    uint4 qv0 = w0[i];
    float wd0 = dory_f16_to_f32(d0[b]);
    uint4 qv1 = has1 ? w1[i] : qv0;
    float wd1 = has1 ? dory_f16_to_f32(d1[b]) : 0.0f;
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      uint m = m_base + mi;
      uint4 xv = ((__global const uint4*)(x_qs + (size_t)m * (size_t)cols))[i];
      float xdv = x_d[(size_t)m * (size_t)nblk + (size_t)b];
      int dp0 = dory_sdot16(qv0, xv);
      acc0[mi] = fma(wd0 * xdv, (float)dp0, acc0[mi]);
      if (has1) {
        int dp1 = dory_sdot16(qv1, xv);
        acc1[mi] = fma(wd1 * xdv, (float)dp1, acc1[mi]);
      }
    }
  }
  uint stride = (out_stride > 0u) ? out_stride : rows;
  float b0 = (bias != 0) ? bias[r0] : 0.0f;
  float b1 = (has1 && bias != 0) ? bias[r0 + 1u] : 0.0f;
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    float v0 = sub_group_reduce_add(acc0[mi]) + b0;
    float v1 = has1 ? (sub_group_reduce_add(acc1[mi]) + b1) : 0.0f;
    if (lane == 0) {
      size_t oi = (size_t)(m_base + mi) * (size_t)stride + (size_t)(col_offset + r0);
      y[oi] = add_mode ? (y[oi] + v0) : v0;
      if (has1) {
        y[oi + 1u] = add_mode ? (y[oi + 1u] + v1) : v1;
      }
    }
  }
}

// Fused 2-way BF16 MR8 GEMV (GDP a_proj[96] + b_proj[288], M=1..256, zero f32_to_bf16!).
// Grid: (ceil((rows0 + rows1) / 8), ceil(batch / 8), 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_bf16_mr8_pair(
    __global const ushort* w0,
    __global const ushort* w1,
    __global float* y0,
    __global float* y1,
    __global const float* x,
    uint rows0,
    uint rows1,
    uint cols,
    uint batch) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  uint g_row = (uint)get_group_id(0) * 8u + (uint)sg;
  uint m_base = (uint)get_group_id(1) * 8u;
  uint tot_rows = rows0 + rows1;
  if (g_row >= tot_rows || m_base >= batch) return;
  uint m_cnt = min(8u, batch - m_base);
  int is1 = (g_row >= rows0);
  uint r = is1 ? (g_row - rows0) : g_row;
  uint rows_m = is1 ? rows1 : rows0;
  __global const uint4* wv = (__global const uint4*)((is1 ? w1 : w0) + (size_t)r * (size_t)cols);
  __global float* y_dst = is1 ? y1 : y0;
  uint n_vec = cols >> 3;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  __attribute__((opencl_unroll_hint(1)))
  for (uint v = (uint)lane; v < n_vec; v += 16u) {
    uint4 p = wv[v];
    float fw0 = as_float(((uint)(p.x & 0xFFFFu)) << 16);
    float fw1 = as_float(p.x & 0xFFFF0000u);
    float fw2 = as_float(((uint)(p.y & 0xFFFFu)) << 16);
    float fw3 = as_float(p.y & 0xFFFF0000u);
    float fw4 = as_float(((uint)(p.z & 0xFFFFu)) << 16);
    float fw5 = as_float(p.z & 0xFFFF0000u);
    float fw6 = as_float(((uint)(p.w & 0xFFFFu)) << 16);
    float fw7 = as_float(p.w & 0xFFFF0000u);
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      __global const float4* xv = (__global const float4*)(x + (size_t)(m_base + mi) * (size_t)cols);
      float4 x0 = xv[v * 2u];
      float4 x1 = xv[v * 2u + 1u];
      float a = acc[mi];
      a = fma(fw0, x0.x, a);
      a = fma(fw1, x0.y, a);
      a = fma(fw2, x0.z, a);
      a = fma(fw3, x0.w, a);
      a = fma(fw4, x1.x, a);
      a = fma(fw5, x1.y, a);
      a = fma(fw6, x1.z, a);
      a = fma(fw7, x1.w, a);
      acc[mi] = a;
    }
  }
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    float s = sub_group_reduce_add(acc[mi]);
    if (lane == 0) {
      y_dst[(size_t)(m_base + mi) * (size_t)rows_m + (size_t)r] = s;
    }
  }
}

// Native 6.00-bpw T5P5 M=1..8 4-Way Multi-Output XMX DPAS MR8 GEMV (tile_r = 32, 0 ULP diff!).
// Grid: (tg_total, ceil(batch / 8), 1), Local: (128, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_dory2_gemv_fitq2_t5p5_mr8_quad(
    __global const uint* tiles0, __global const float* s0, __global float* y0,
    uint rows0, uint stride0, uint col_off0,
    __global const uint* tiles1, __global const float* s1, __global float* y1,
    uint rows1, uint stride1, uint col_off1,
    __global const uint* tiles2, __global const float* s2, __global float* y2,
    uint rows2, uint stride2, uint col_off2,
    __global const uint* tiles3, __global const float* s3, __global float* y3,
    uint rows3, uint stride3, uint col_off3,
    uint tg_p1, uint tg_p2, uint tg_p3,
    __global const char* x_q8,
    __global const float2* x_ds,
    uint n_mats,
    uint K_pad,
    uint batch) {
  uint gx = (uint)get_group_id(0);
  uint m_base = (uint)get_group_id(1) * 8u;
  if (m_base >= batch) return;
  uint m_cnt = min(8u, batch - m_base);

  uint mi_mat = 0u;
  uint tg_base = 0u;
  if (n_mats > 1u && gx >= tg_p1) { mi_mat = 1u; tg_base = tg_p1; }
  if (n_mats > 2u && gx >= tg_p2) { mi_mat = 2u; tg_base = tg_p2; }
  if (n_mats > 3u && gx >= tg_p3) { mi_mat = 3u; tg_base = tg_p3; }
  uint local_tgx = gx - tg_base;

  __global const uint* tiles = (mi_mat == 0u) ? tiles0 : (mi_mat == 1u) ? tiles1 : (mi_mat == 2u) ? tiles2 : tiles3;
  __global const float* s_eff= (mi_mat == 0u) ? s0     : (mi_mat == 1u) ? s1     : (mi_mat == 2u) ? s2     : s3;
  __global float* y          = (mi_mat == 0u) ? y0     : (mi_mat == 1u) ? y1     : (mi_mat == 2u) ? y2     : y3;
  uint rows                  = (mi_mat == 0u) ? rows0  : (mi_mat == 1u) ? rows1  : (mi_mat == 2u) ? rows2  : rows3;
  uint out_st                = (mi_mat == 0u) ? stride0: (mi_mat == 1u) ? stride1: (mi_mat == 2u) ? stride2: stride3;
  uint col_off               = (mi_mat == 0u) ? col_off0:(mi_mat == 1u) ? col_off1:(mi_mat == 2u) ? col_off2:col_off3;

  uint tiles_r = rows >> 4;
  uint tr0 = local_tgx << 1;
  if (tr0 >= tiles_r) return;
  uint tr1 = tr0 + 1u;
  int has_t1 = (tr1 < tiles_r);

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint n_ksup = K_pad >> 7;
  size_t row_stride = (size_t)(K_pad >> 4) * 44u;
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : rt0;

  __local union {
    uint w[2][8][352];
    float red[8][2][8][16];
  } __attribute__((aligned(16))) sm;
  __local uint* sw0 = sm.w[0][sg];
  __local uint* sw1 = sm.w[1][sg];

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #define _DEC_T5P5_Q(P) dory_fitq2_dec16_t5p5_slm((P), (uint)lane)
  __attribute__((opencl_unroll_hint(1)))
  for (uint ks = (uint)sg; ks < n_ksup; ks += 8u) {
    dory_fitq2_copy_ksup_t5p5_to_slm(sw0, rt0 + (size_t)ks * 352u, lane);
    if (has_t1) dory_fitq2_copy_ksup_t5p5_to_slm(sw1, rt1 + (size_t)ks * 352u, lane);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    uint4 lo00 = _DEC_T5P5_Q(sw0 + 0u * 44u), hi00 = _DEC_T5P5_Q(sw0 + 1u * 44u);
    uint4 lo01 = _DEC_T5P5_Q(sw0 + 2u * 44u), hi01 = _DEC_T5P5_Q(sw0 + 3u * 44u);
    uint4 lo02 = _DEC_T5P5_Q(sw0 + 4u * 44u), hi02 = _DEC_T5P5_Q(sw0 + 5u * 44u);
    uint4 lo03 = _DEC_T5P5_Q(sw0 + 6u * 44u), hi03 = _DEC_T5P5_Q(sw0 + 7u * 44u);
    int8 w8_00 = as_int8((uint8)(lo00, hi00));
    int8 w8_01 = as_int8((uint8)(lo01, hi01));
    int8 w8_02 = as_int8((uint8)(lo02, hi02));
    int8 w8_03 = as_int8((uint8)(lo03, hi03));

    int8 w8_10 = (int8)(0), w8_11 = (int8)(0), w8_12 = (int8)(0), w8_13 = (int8)(0);
    if (has_t1) {
      w8_10 = as_int8((uint8)(_DEC_T5P5_Q(sw1 + 0u * 44u), _DEC_T5P5_Q(sw1 + 1u * 44u)));
      w8_11 = as_int8((uint8)(_DEC_T5P5_Q(sw1 + 2u * 44u), _DEC_T5P5_Q(sw1 + 3u * 44u)));
      w8_12 = as_int8((uint8)(_DEC_T5P5_Q(sw1 + 4u * 44u), _DEC_T5P5_Q(sw1 + 5u * 44u)));
      w8_13 = as_int8((uint8)(_DEC_T5P5_Q(sw1 + 6u * 44u), _DEC_T5P5_Q(sw1 + 7u * 44u)));
    }

    for (uint mi = 0u; mi < m_cnt; ++mi) {
      uint m = m_base + mi;
      __global const ushort* x_u16 = (__global const ushort*)(x_q8 + (size_t)m * (size_t)K_pad);
      float2 ds = x_ds[(size_t)m * (size_t)n_ksup + (size_t)ks];
      short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + ((size_t)ks << 6)));
      int isum0 = 0;
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s0, w8_00, isum0);
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s1, w8_01, isum0);
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s2, w8_02, isum0);
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s3, w8_03, isum0);
      acc0[mi] = fma(ds.x, (float)isum0, acc0[mi]);
      if (has_t1) {
        int isum1 = 0;
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s0, w8_10, isum1);
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s1, w8_11, isum1);
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s2, w8_12, isum1);
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax.s3, w8_13, isum1);
        acc1[mi] = fma(ds.x, (float)isum1, acc1[mi]);
      }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _DEC_T5P5_Q

  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    sm.red[mi][0][sg][lane] = acc0[mi];
    sm.red[mi][1][sg][lane] = acc1[mi];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint stride = (out_st > 0u) ? out_st : rows;
  if ((uint)sg < m_cnt) {
    uint mi = (uint)sg;
    uint n0 = (tr0 << 4) + (uint)lane;
    if (n0 < rows) {
      float sum0 = sm.red[mi][0][0][lane] + sm.red[mi][0][1][lane]
                 + sm.red[mi][0][2][lane] + sm.red[mi][0][3][lane]
                 + sm.red[mi][0][4][lane] + sm.red[mi][0][5][lane]
                 + sm.red[mi][0][6][lane] + sm.red[mi][0][7][lane];
      y[(size_t)(m_base + mi) * (size_t)stride + (size_t)(col_off + n0)] = sum0 * s_eff[n0];
    }
    if (has_t1) {
      uint n1 = (tr1 << 4) + (uint)lane;
      if (n1 < rows) {
        float sum1 = sm.red[mi][1][0][lane] + sm.red[mi][1][1][lane]
                   + sm.red[mi][1][2][lane] + sm.red[mi][1][3][lane]
                   + sm.red[mi][1][4][lane] + sm.red[mi][1][5][lane]
                   + sm.red[mi][1][6][lane] + sm.red[mi][1][7][lane];
        y[(size_t)(m_base + mi) * (size_t)stride + (size_t)(col_off + n1)] = sum1 * s_eff[n1];
      }
    }
  }
}
