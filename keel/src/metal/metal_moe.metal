// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 MoE Kernels:
//   - Zero-Extra-VRAM SOA IQ2_XXS W13 (Gate+Up+SiTU) Decode (4 KiB half4 LUT + exact FP32 FMA + 0-spill kCnt=1..4)
//   - Zero-Extra-VRAM SOA IQ2_S W2 (Down, 320B 4-row packed) Decode (exact FP32 FMA + 0-spill kCnt=1..4)
//   - Hardware simdgroup_bfloat8x8 SOA Prefill W13 (16 KiB TG, M_TILE=64) & W2 (12.25 KiB TG, M_TILE=64)
//   - Clean Fallback Raw Decode W13 & W2 (IQ2_XXS / IQ2_S / IQ3_S / MXFP4)
//
// Consumes the exact 0-extra-VRAM SOA layout from keel/include/kps/keel/inkwell_moe_soa_fdot2.hpp.
// Note: metal_common.metal is automatically prepended by MetalModule.

// ---------------------------------------------------------------------------
// 1. E8 Lattice Decode & Exact-FP32 Dot Helpers (Zero FP16 Truncation!)
// ---------------------------------------------------------------------------

// Expand 8 unsigned byte magnitudes in a ulong codebook entry into 2 x half4.
// Exact representation: all E8 codebook integers fit losslessly in binary16.
inline void metal_u64_to_h4x2(ulong g, thread half4& w0, thread half4& w1) {
  const uint lo = uint(g);
  const uint hi = uint(g >> 32ul);
  w0 = half4(
      half(lo & 0xffu),
      half((lo >> 8u) & 0xffu),
      half((lo >> 16u) & 0xffu),
      half(lo >> 24u));
  w1 = half4(
      half(hi & 0xffu),
      half((hi >> 8u) & 0xffu),
      half((hi >> 16u) & 0xffu),
      half(hi >> 24u));
}

// Apply 4 sign bits (bit j == 1 -> negative) to a positive half4 via 2-word packed XOR.
inline half4 metal_apply_sign4_h4(half4 w, uint sg4) {
  uint2 u = as_type<uint2>(w);
  u.x ^= ((sg4 << 15u) | (sg4 << 30u)) & 0x80008000u;
  u.y ^= ((sg4 << 13u) | (sg4 << 28u)) & 0x80008000u;
  return as_type<half4>(u);
}

// Exact FP32 dot product of 8 signed E8 magnitudes (exact half4) with 2 x FP32 float4 activations.
// Eliminates FP16 truncation of activations/SiTU mid_in and FP16 intermediate rounding!
inline float metal_dot_h4lut_f32_signed(half4 w0, half4 w1, uint sg8, float4 x0, float4 x1) {
  const half4 sw0 = metal_apply_sign4_h4(w0, sg8 & 0x0fu);
  const half4 sw1 = metal_apply_sign4_h4(w1, sg8 >> 4u);
  return fma(float(sw0.x), x0.x, fma(float(sw0.y), x0.y, fma(float(sw0.z), x0.z, fma(float(sw0.w), x0.w,
         fma(float(sw1.x), x1.x, fma(float(sw1.y), x1.y, fma(float(sw1.z), x1.z, float(sw1.w) * x1.w)))))));
}

inline float metal_dot_h4lut_f32(half4 sw0, half4 sw1, float4 x0, float4 x1) {
  return fma(float(sw0.x), x0.x, fma(float(sw0.y), x0.y, fma(float(sw0.z), x0.z, fma(float(sw0.w), x0.w,
         fma(float(sw1.x), x1.x, fma(float(sw1.y), x1.y, fma(float(sw1.z), x1.z, float(sw1.w) * x1.w)))))));
}

inline void metal_moe_load_x_f4x2(
    device const float* m_row,
    int col,
    int logical_inter,
    thread float4& x0,
    thread float4& x1) {
  if (col + 8 <= logical_inter) {
    x0 = *((device const float4*)(m_row + col));
    x1 = *((device const float4*)(m_row + col + 4));
  } else {
    x0 = float4(0.0f);
    x1 = float4(0.0f);
    if (col < logical_inter) {
      if (col + 0 < logical_inter) x0.x = m_row[col + 0];
      if (col + 1 < logical_inter) x0.y = m_row[col + 1];
      if (col + 2 < logical_inter) x0.z = m_row[col + 2];
      if (col + 3 < logical_inter) x0.w = m_row[col + 3];
      if (col + 4 < logical_inter) x1.x = m_row[col + 4];
      if (col + 5 < logical_inter) x1.y = m_row[col + 5];
      if (col + 6 < logical_inter) x1.z = m_row[col + 6];
      if (col + 7 < logical_inter) x1.w = m_row[col + 7];
    }
  }
}

// ---------------------------------------------------------------------------
// 2. SOA Decode W13 (IQ2_XXS, 4 KiB half4 LUT + Exact FP32 FMA + 0-Spill kCnt=1..4)
//    Grid: (ceil(logical_inter / 8), max_tickets, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------

struct MetalMoeW13Iq2XxsSoaDecodeArgs {
  device const uchar*                 gu_soa_base;
  ulong                               gu_expert_stride;
  device const float*                 X;
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_token;
  device const int*                   bucket_slot;
  device float*                       mid_out;
  int                                 D;
  int                                 logical_inter;
  float                               situ_beta;
  float                               situ_lb;
};

template <int kCnt>
inline void metal_moe_w13_iq2xxs_soa_chunk(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a,
    threadgroup const half4 s_cb[256][2],
    device const uint4* p0,
    device const uint4* p1,
    device const uint*  d0,
    device const uint*  d1,
    int bucket_base,
    int r0,
    bool has1,
    int nb,
    uint lane,
    uint sh8,
    uint sh7) {
  int slot_reg[kCnt];
  device const float* x_ptr[kCnt];
  float ag0[kCnt], au0[kCnt], ag1[kCnt], au1[kCnt];
#pragma unroll
  for (int t = 0; t < kCnt; ++t) {
    const int tok = a.bucket_token[bucket_base + t];
    slot_reg[t] = a.bucket_slot[bucket_base + t];
    x_ptr[t] = a.X + ulong(tok) * ulong(a.D) + ulong(lane * 8u);
    ag0[t] = 0.0f;
    au0[t] = 0.0f;
    ag1[t] = 0.0f;
    au1[t] = 0.0f;
  }

  for (int b = 0; b < nb; ++b) {
    const uint4 gu0 = p0[ulong(b) * 8ul];
    const uint4 gu1 = p1[ulong(b) * 8ul];
    const uint  dp0 = d0[b];
    const uint  dp1 = d1[b];
    const ulong col_off = ulong(b) * 256ul;

    const float dg0 = f16_to_f32(ushort(dp0 & 0xffffu)) * 0.25f * (0.5f + float(gu0.y >> 28u));
    const float du0 = f16_to_f32(ushort(dp0 >> 16u))    * 0.25f * (0.5f + float(gu0.w >> 28u));
    const float dg1 = f16_to_f32(ushort(dp1 & 0xffffu)) * 0.25f * (0.5f + float(gu1.y >> 28u));
    const float du1 = f16_to_f32(ushort(dp1 >> 16u))    * 0.25f * (0.5f + float(gu1.w >> 28u));

    const uint ig0 = (gu0.x >> sh8) & 0xffu;
    const uint iu0 = (gu0.z >> sh8) & 0xffu;
    const uint ig1 = (gu1.x >> sh8) & 0xffu;
    const uint iu1 = (gu1.z >> sh8) & 0xffu;

    if (kCnt == 1) {
      device const float* xb = x_ptr[0] + col_off;
      const float4 x0 = *((device const float4*)xb);
      const float4 x1 = *((device const float4*)(xb + 4));
      ag0[0] = fma(dg0, metal_dot_h4lut_f32_signed(s_cb[ig0][0], s_cb[ig0][1], dev_iq2xs_sign8(gu0.y >> sh7), x0, x1), ag0[0]);
      au0[0] = fma(du0, metal_dot_h4lut_f32_signed(s_cb[iu0][0], s_cb[iu0][1], dev_iq2xs_sign8(gu0.w >> sh7), x0, x1), au0[0]);
      ag1[0] = fma(dg1, metal_dot_h4lut_f32_signed(s_cb[ig1][0], s_cb[ig1][1], dev_iq2xs_sign8(gu1.y >> sh7), x0, x1), ag1[0]);
      au1[0] = fma(du1, metal_dot_h4lut_f32_signed(s_cb[iu1][0], s_cb[iu1][1], dev_iq2xs_sign8(gu1.w >> sh7), x0, x1), au1[0]);
    } else {
      const uint sg_g0 = dev_iq2xs_sign8(gu0.y >> sh7);
      const uint sg_u0 = dev_iq2xs_sign8(gu0.w >> sh7);
      const uint sg_g1 = dev_iq2xs_sign8(gu1.y >> sh7);
      const uint sg_u1 = dev_iq2xs_sign8(gu1.w >> sh7);
      const half4 wg0_a = metal_apply_sign4_h4(s_cb[ig0][0], sg_g0 & 0x0fu);
      const half4 wg0_b = metal_apply_sign4_h4(s_cb[ig0][1], sg_g0 >> 4u);
      const half4 wu0_a = metal_apply_sign4_h4(s_cb[iu0][0], sg_u0 & 0x0fu);
      const half4 wu0_b = metal_apply_sign4_h4(s_cb[iu0][1], sg_u0 >> 4u);
      const half4 wg1_a = metal_apply_sign4_h4(s_cb[ig1][0], sg_g1 & 0x0fu);
      const half4 wg1_b = metal_apply_sign4_h4(s_cb[ig1][1], sg_g1 >> 4u);
      const half4 wu1_a = metal_apply_sign4_h4(s_cb[iu1][0], sg_u1 & 0x0fu);
      const half4 wu1_b = metal_apply_sign4_h4(s_cb[iu1][1], sg_u1 >> 4u);
#pragma unroll
      for (int t = 0; t < kCnt; ++t) {
        device const float* xb = x_ptr[t] + col_off;
        const float4 x0 = *((device const float4*)xb);
        const float4 x1 = *((device const float4*)(xb + 4));
        ag0[t] = fma(dg0, metal_dot_h4lut_f32(wg0_a, wg0_b, x0, x1), ag0[t]);
        au0[t] = fma(du0, metal_dot_h4lut_f32(wu0_a, wu0_b, x0, x1), au0[t]);
        ag1[t] = fma(dg1, metal_dot_h4lut_f32(wg1_a, wg1_b, x0, x1), ag1[t]);
        au1[t] = fma(du1, metal_dot_h4lut_f32(wu1_a, wu1_b, x0, x1), au1[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kCnt; ++t) {
    const float g0v = simd_sum(ag0[t]);
    const float u0v = simd_sum(au0[t]);
    const float g1v = simd_sum(ag1[t]);
    const float u1v = simd_sum(au1[t]);
    if (lane == 0u) {
      const ulong base = ulong(slot_reg[t]) * ulong(a.logical_inter) + ulong(r0);
      a.mid_out[base] = situ_f32(g0v, u0v, a.situ_beta, a.situ_lb);
      if (has1) a.mid_out[base + 1ul] = situ_f32(g1v, u1v, a.situ_beta, a.situ_lb);
    }
  }
}

template <int kMaxCnt>
inline void metal_moe_w13_iq2xxs_soa_decode_impl(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg,
    threadgroup half4 s_cb[256][2]) {
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  const int cnt = tk.count;
  if (cnt <= 0) return;

  // Expand 256-entry IQ2_XXS E8 grid into exact 4 KiB threadgroup memory (1 barrier total!).
  for (uint i = tid; i < 256u; i += 128u) {
    half4 w0, w1;
    metal_u64_to_h4x2(kDevIq2XxsGrid[i], w0, w1);
    s_cb[i][0] = w0;
    s_cb[i][1] = w1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int r0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (r0 >= a.logical_inter) return;
  const bool has1 = (r0 + 1 < a.logical_inter);
  const int nb = a.D >> 8;
  const uint ib = lane >> 2u;  // 0..7
  const uint l  = lane & 3u;   // 0..3
  const uint sh8 = l * 8u;
  const uint sh7 = l * 7u;

  device const uchar* exp_ptr = a.gu_soa_base + ulong(tk.expert_id) * a.gu_expert_stride;
  device const uint4* sub_slab = (device const uint4*)exp_ptr;
  device const uint* d_slab = (device const uint*)(
      exp_ptr + ulong(a.logical_inter) * ulong(nb) * kMetalIq2XxsW13SoaSubBytesPerBlk);

  const ulong row_sub_stride = ulong(nb) * 8ul;
  device const uint4* p0 = sub_slab + ulong(r0) * row_sub_stride + ulong(ib);
  device const uint4* p1 = has1 ? (p0 + row_sub_stride) : p0;
  device const uint* d0 = d_slab + ulong(r0) * ulong(nb);
  device const uint* d1 = has1 ? (d0 + ulong(nb)) : d0;

  if (kMaxCnt == 1) {
    for (int t_base = 0; t_base < cnt; ++t_base) {
      metal_moe_w13_iq2xxs_soa_chunk<1>(
          a, s_cb, p0, p1, d0, d1, tk.bucket_start + t_base, r0, has1, nb, lane, sh8, sh7);
    }
    return;
  }

  for (int t_base = 0; t_base < cnt; t_base += 4) {
    const int lim = min(4, cnt - t_base);
    switch (lim) {
      case 1:
        metal_moe_w13_iq2xxs_soa_chunk<1>(
            a, s_cb, p0, p1, d0, d1, tk.bucket_start + t_base, r0, has1, nb, lane, sh8, sh7);
        break;
      case 2:
        metal_moe_w13_iq2xxs_soa_chunk<2>(
            a, s_cb, p0, p1, d0, d1, tk.bucket_start + t_base, r0, has1, nb, lane, sh8, sh7);
        break;
      case 3:
        metal_moe_w13_iq2xxs_soa_chunk<3>(
            a, s_cb, p0, p1, d0, d1, tk.bucket_start + t_base, r0, has1, nb, lane, sh8, sh7);
        break;
      default:
        metal_moe_w13_iq2xxs_soa_chunk<4>(
            a, s_cb, p0, p1, d0, d1, tk.bucket_start + t_base, r0, has1, nb, lane, sh8, sh7);
        break;
    }
  }
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  metal_moe_w13_iq2xxs_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc1(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  metal_moe_w13_iq2xxs_soa_decode_impl<1>(a, tgid, tid, lane, sg, s_cb);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc4(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  metal_moe_w13_iq2xxs_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc8(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  metal_moe_w13_iq2xxs_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb);
}

// ---------------------------------------------------------------------------
// 3. SOA Decode W2 (IQ2_S 320B 4-row packed + Exact FP32 FMA + 0-Spill kCnt=1..4)
//    Grid: (ceil(D / 16), max_tickets, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------

struct MetalMoeW2Iq2SSoaDecodeArgs {
  device const uchar*                 dn_soa_base;
  ulong                               dn_expert_stride;
  device const float*                 mid_in;
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_slot;
  device const ulong*                 iq2s_cb;
  device float*                       slot_out;
  int                                 D;
  int                                 logical_inter;
  int                                 stored_dn_inter;
};

inline float metal_moe_iq2s_decode_row(
    threadgroup const ulong* s_cb2,
    uint qsg16,
    uint meta16,
    uint d16,
    uint qh_shift,
    bool hi_sc,
    thread half4& sw0,
    thread half4& sw1) {
  const uint qh = meta16 & 0xffu;
  const uint sc = (meta16 >> 8u) & 0xffu;
  const float db = f16_to_f32(ushort(d16)) * 0.25f *
                   (0.5f + float(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
  const uint idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
  const uint sg8 = (qsg16 >> 8u) & 0xffu;
  half4 w0, w1;
  metal_u64_to_h4x2(s_cb2[idx], w0, w1);
  sw0 = metal_apply_sign4_h4(w0, sg8 & 0x0fu);
  sw1 = metal_apply_sign4_h4(w1, sg8 >> 4u);
  return db;
}

template <int kCnt>
inline void metal_moe_w2_iq2s_soa_chunk(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a,
    threadgroup const ulong* s_cb2,
    device const uchar* grp_ptr,
    device const uint2* d_ptr,
    int bucket_base,
    int r0,
    int nb_logic,
    uint lane,
    uint ib,
    uint qh_shift,
    bool hi_sc) {
  int slot_reg[kCnt];
  device const float* m_ptr[kCnt];
  float acc0[kCnt], acc1[kCnt], acc2[kCnt], acc3[kCnt];
#pragma unroll
  for (int t = 0; t < kCnt; ++t) {
    slot_reg[t] = a.bucket_slot[bucket_base + t];
    m_ptr[t] = a.mid_in + ulong(slot_reg[t]) * ulong(a.logical_inter);
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
    acc2[t] = 0.0f;
    acc3[t] = 0.0f;
  }

  for (int b = 0; b < nb_logic; ++b) {
    device const uchar* blk = grp_ptr + ulong(b) * kMetalIq2SW2SoaGrp320Bytes;
    const uint2 qsg4  = ((device const uint2*)blk)[lane];
    const uint2 meta4 = ((device const uint2*)(blk + 256))[ib];
    const uint2 d4    = d_ptr[b];
    const int col = (b << 8) + int(lane << 3u);

    if (kCnt == 1) {
      float4 x0, x1;
      metal_moe_load_x_f4x2(m_ptr[0], col, a.logical_inter, x0, x1);
      half4 sw0, sw1;
      float db = metal_moe_iq2s_decode_row(s_cb2, qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, qh_shift, hi_sc, sw0, sw1);
      acc0[0] = fma(db, metal_dot_h4lut_f32(sw0, sw1, x0, x1), acc0[0]);
      db = metal_moe_iq2s_decode_row(s_cb2, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, qh_shift, hi_sc, sw0, sw1);
      acc1[0] = fma(db, metal_dot_h4lut_f32(sw0, sw1, x0, x1), acc1[0]);
      db = metal_moe_iq2s_decode_row(s_cb2, qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, qh_shift, hi_sc, sw0, sw1);
      acc2[0] = fma(db, metal_dot_h4lut_f32(sw0, sw1, x0, x1), acc2[0]);
      db = metal_moe_iq2s_decode_row(s_cb2, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, qh_shift, hi_sc, sw0, sw1);
      acc3[0] = fma(db, metal_dot_h4lut_f32(sw0, sw1, x0, x1), acc3[0]);
    } else {
      half4 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
      const float db0 = metal_moe_iq2s_decode_row(s_cb2, qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, qh_shift, hi_sc, w0a, w0b);
      const float db1 = metal_moe_iq2s_decode_row(s_cb2, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, qh_shift, hi_sc, w1a, w1b);
      const float db2 = metal_moe_iq2s_decode_row(s_cb2, qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, qh_shift, hi_sc, w2a, w2b);
      const float db3 = metal_moe_iq2s_decode_row(s_cb2, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, qh_shift, hi_sc, w3a, w3b);
#pragma unroll
      for (int t = 0; t < kCnt; ++t) {
        float4 x0, x1;
        metal_moe_load_x_f4x2(m_ptr[t], col, a.logical_inter, x0, x1);
        acc0[t] = fma(db0, metal_dot_h4lut_f32(w0a, w0b, x0, x1), acc0[t]);
        acc1[t] = fma(db1, metal_dot_h4lut_f32(w1a, w1b, x0, x1), acc1[t]);
        acc2[t] = fma(db2, metal_dot_h4lut_f32(w2a, w2b, x0, x1), acc2[t]);
        acc3[t] = fma(db3, metal_dot_h4lut_f32(w3a, w3b, x0, x1), acc3[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kCnt; ++t) {
    const float v0 = simd_sum(acc0[t]);
    const float v1 = simd_sum(acc1[t]);
    const float v2 = simd_sum(acc2[t]);
    const float v3 = simd_sum(acc3[t]);
    if (lane == 0u) {
      const ulong base = ulong(slot_reg[t]) * ulong(a.D) + ulong(r0);
      a.slot_out[base + 0ul] = v0;
      if (r0 + 1 < a.D) a.slot_out[base + 1ul] = v1;
      if (r0 + 2 < a.D) a.slot_out[base + 2ul] = v2;
      if (r0 + 3 < a.D) a.slot_out[base + 3ul] = v3;
    }
  }
}

template <int kMaxCnt>
inline void metal_moe_w2_iq2s_soa_decode_impl(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg,
    threadgroup ulong* s_cb2) {
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  const int cnt = tk.count;
  if (cnt <= 0) return;

  for (uint i = tid; i < 1024u; i += 128u) {
    s_cb2[i] = a.iq2s_cb[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int rg = int(tgid.x) * 4 + int(sg);
  const int r0 = rg * 4;
  if (r0 >= a.D) return;

  const int nb_stored = a.stored_dn_inter >> 8;
  const int nb_logic = (a.logical_inter + 255) >> 8;
  const uint ib = lane >> 2u;  // 0..7
  const uint l = lane & 3u;    // 0..3
  const uint qh_shift = 8u - 2u * l;
  const bool hi_sc = (l >= 2u);

  device const uchar* exp_ptr = a.dn_soa_base + ulong(tk.expert_id) * a.dn_expert_stride;
  device const uchar* grp_ptr = exp_ptr + ulong(rg) * ulong(nb_stored) * kMetalIq2SW2SoaGrp320Bytes;
  device const uint2* d_ptr =
      ((device const uint2*)(exp_ptr + ulong(a.D) * ulong(nb_stored) * kMetalIq2SW2SoaBlk80Bytes)) +
      ulong(rg) * ulong(nb_stored);

  if (kMaxCnt == 1) {
    for (int t_base = 0; t_base < cnt; ++t_base) {
      metal_moe_w2_iq2s_soa_chunk<1>(
          a, s_cb2, grp_ptr, d_ptr, tk.bucket_start + t_base, r0, nb_logic, lane, ib, qh_shift, hi_sc);
    }
    return;
  }

  for (int t_base = 0; t_base < cnt; t_base += 4) {
    const int lim = min(4, cnt - t_base);
    switch (lim) {
      case 1:
        metal_moe_w2_iq2s_soa_chunk<1>(
            a, s_cb2, grp_ptr, d_ptr, tk.bucket_start + t_base, r0, nb_logic, lane, ib, qh_shift, hi_sc);
        break;
      case 2:
        metal_moe_w2_iq2s_soa_chunk<2>(
            a, s_cb2, grp_ptr, d_ptr, tk.bucket_start + t_base, r0, nb_logic, lane, ib, qh_shift, hi_sc);
        break;
      case 3:
        metal_moe_w2_iq2s_soa_chunk<3>(
            a, s_cb2, grp_ptr, d_ptr, tk.bucket_start + t_base, r0, nb_logic, lane, ib, qh_shift, hi_sc);
        break;
      default:
        metal_moe_w2_iq2s_soa_chunk<4>(
            a, s_cb2, grp_ptr, d_ptr, tk.bucket_start + t_base, r0, nb_logic, lane, ib, qh_shift, hi_sc);
        break;
    }
  }
}

kernel void k_metal_moe_w2_iq2s_soa_decode(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc1(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl<1>(a, tgid, tid, lane, sg, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc4(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc8(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl<4>(a, tgid, tid, lane, sg, s_cb2);
}

// ---------------------------------------------------------------------------
// 4. Hardware simdgroup_bfloat8x8 SOA Prefill W13 & W2 (M_TILE=64, Vectorized!)
//    W13: EXACT 16 KiB TG (2 WGs/core on M3 Ultra!) via sWg/sWu -> sC epilogue reuse
//    W2 : 12.25 KiB TG (2 WGs/core on M3 Ultra!), direct L1/L2 cached iq2s_cb
// ---------------------------------------------------------------------------

// Grid: (ceil(logical_inter / 64), max_tickets, 1), Block: (256, 1, 1)
// Supports both BF16 bucket-contiguous X/mid (x_is_bf16=1, out_is_bf16=1)
// AND F32 token/slot-indexed X/mid (x_is_bf16=0, out_is_bf16=0).
struct MetalMoeW13Iq2XxsSoaPrefillArgs {
  device const uchar*                 gu_soa_base;
  ulong                               gu_expert_stride;
  device const uchar*                 X_ptr;        // ushort* (bucket-contig) if x_is_bf16, else float* (X[tok])
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_token; // used when x_is_bf16 == 0
  device const int*                   bucket_slot;  // used when out_is_bf16 == 0
  device uchar*                       mid_out_ptr;  // ushort* (bucket-contig) if out_is_bf16, else float* (mid[slot])
  int                                 D;
  int                                 logical_inter;
  float                               situ_beta;
  float                               situ_lb;
  int                                 x_is_bf16;
  int                                 out_is_bf16;
};

kernel void k_metal_moe_w13_iq2xxs_soa_prefill(
    constant MetalMoeW13Iq2XxsSoaPrefillArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  const int total_cnt = tk.count;
  if (total_cnt <= 0) return;

  // Exact 16 KiB total threadgroup memory -> 2 concurrent WGs/core on M3 Ultra!
  threadgroup half4  s_cb[256][2];  // 4 KiB
  threadgroup bfloat sX[64][32];    // 4 KiB
  threadgroup uint   s_pool[2048];  // 8 KiB: sWg[64][32] + sWu[64][32] during K-loop, reused as sC[2][16][64] in epilogue!

  threadgroup bfloat* sWg_flat = (threadgroup bfloat*)(s_pool + 0);     // 64 x 32 bfloat (4 KiB)
  threadgroup bfloat* sWu_flat = (threadgroup bfloat*)(s_pool + 1024);  // 64 x 32 bfloat (4 KiB)
  threadgroup float*  sCg_flat = (threadgroup float*)(s_pool + 0);      // 16 x 64 float  (4 KiB)
  threadgroup float*  sCu_flat = (threadgroup float*)(s_pool + 1024);   // 16 x 64 float  (4 KiB)

  {
    half4 w0, w1;
    metal_u64_to_h4x2(kDevIq2XxsGrid[tid], w0, w1);
    s_cb[tid][0] = w0;
    s_cb[tid][1] = w1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tile_n = int(tgid.x) * 64;
  const int nb = a.D >> 8;
  device const uchar* exp_ptr = a.gu_soa_base + ulong(tk.expert_id) * a.gu_expert_stride;
  device const uint4* sub_slab = (device const uint4*)exp_ptr;
  device const uint* d_slab = (device const uint*)(
      exp_ptr + ulong(a.logical_inter) * ulong(nb) * kMetalIq2XxsW13SoaSubBytesPerBlk);

  // 8 simdgroups -> 4 along M (16 rows each) x 2 along N (32 cols each).
  const int wm = int(sg >> 1u) * 16;  // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  // 256 threads load 64 gate + 64 up rows x 16 cols each = 256 x 16 = 4096 weights/step.
  const int is_up = int(tid >> 7u);           // 0 or 1
  const int w_r = int((tid & 127u) >> 1u);    // 0..63
  const int w_c = int((tid & 1u) << 4u);      // 0 or 16
  const int l0 = (w_c >> 3) & 2;              // 0 or 2
  const int gr = tile_n + w_r;
  const bool w_valid = (gr < a.logical_inter);

  // All 256 threads load sX[64][32] (8 elements per thread = 2048 elements!).
  const int x_r = int(tid >> 2u);             // 0..63
  const int x_c = int((tid & 3u) << 3u);      // 0, 8, 16, 24

  device const ushort* X_bf16 = (device const ushort*)a.X_ptr;
  device const float*  X_f32  = (device const float*)a.X_ptr;
  device ushort* mid_bf16 = (device ushort*)a.mid_out_ptr;
  device float*  mid_f32  = (device float*)a.mid_out_ptr;

  for (int m0 = 0; m0 < total_cnt; m0 += 64) {
    const int cnt = min(64, total_cnt - m0);

    simdgroup_float8x8 acc_g[2][4];
    simdgroup_float8x8 acc_u[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        acc_g[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    int x_src_row = -1;
    if (x_r < cnt) {
      x_src_row = (a.x_is_bf16 != 0)
          ? (tk.bucket_start + m0 + x_r)
          : a.bucket_token[tk.bucket_start + m0 + x_r];
    }

    for (int k0 = 0; k0 < a.D; k0 += 32) {
      // 1. Load sX[64][32] (256 threads x 8 elems each).
      if (x_src_row >= 0) {
        if (a.x_is_bf16 != 0) {
          *((threadgroup uint4*)(&sX[x_r][x_c])) =
              *((device const uint4*)(X_bf16 + ulong(x_src_row) * ulong(a.D) + ulong(k0 + x_c)));
        } else {
          device const float* xp = X_f32 + ulong(x_src_row) * ulong(a.D) + ulong(k0 + x_c);
          const float4 v0 = *((device const float4*)xp);
          const float4 v1 = *((device const float4*)(xp + 4));
          *((threadgroup bfloat4*)(&sX[x_r][x_c + 0])) = bfloat4(v0);
          *((threadgroup bfloat4*)(&sX[x_r][x_c + 4])) = bfloat4(v1);
        }
      } else {
        *((threadgroup uint4*)(&sX[x_r][x_c])) = uint4(0u);
      }

      // 2. Vectorized decode of 16 IQ2_XXS weights into sWg / sWu via pre-unpacked half4 LUT!
      threadgroup bfloat* w_dst = ((is_up != 0) ? sWu_flat : sWg_flat) + w_r * 32 + w_c;
      if (w_valid) {
        const int b = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const ulong rb = ulong(gr) * ulong(nb) + ulong(b);
        const uint4 sub = sub_slab[rb * 8ul + ulong(ib)];
        const uint q4  = (is_up != 0) ? sub.z : sub.x;
        const uint aux = (is_up != 0) ? sub.w : sub.y;
        const uint dp  = d_slab[rb];
        const float d  = f16_to_f32(ushort((is_up != 0) ? (dp >> 16u) : (dp & 0xffffu)));
        const float db = d * (0.5f + float(aux >> 28u)) * 0.25f;

#pragma unroll
        for (int dl = 0; dl < 2; ++dl) {
          const uint ll = uint(l0 + dl);
          const uint idx = (q4 >> (8u * ll)) & 0xffu;
          const uint sg8 = dev_iq2xs_sign8(aux >> (7u * ll));
          const half4 sw0 = metal_apply_sign4_h4(s_cb[idx][0], sg8 & 0x0fu);
          const half4 sw1 = metal_apply_sign4_h4(s_cb[idx][1], sg8 >> 4u);
          *((threadgroup bfloat4*)(w_dst + dl * 8 + 0)) = bfloat4(db * float4(sw0));
          *((threadgroup bfloat4*)(w_dst + dl * 8 + 4)) = bfloat4(db * float4(sw1));
        }
      } else {
        *((threadgroup uint4*)(w_dst + 0)) = uint4(0u);
        *((threadgroup uint4*)(w_dst + 8)) = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_bfloat8x8 MMA over K=32 (4 steps of 8).
      if (wm < cnt) {
        const bool has_m1 = (wm + 8 < cnt);
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
          simdgroup_bfloat8x8 fa0, fa1;
          simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
          if (has_m1) simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_bfloat8x8 fg, fu;
            simdgroup_load(fg, sWg_flat + (wn + in * 8) * 32 + ks, 32, ulong2(0, 0), true);
            simdgroup_load(fu, sWu_flat + (wn + in * 8) * 32 + ks, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g[0][in], fa0, fg, acc_g[0][in]);
            simdgroup_multiply_accumulate(acc_u[0][in], fa0, fu, acc_u[0][in]);
            if (has_m1) {
              simdgroup_multiply_accumulate(acc_g[1][in], fa1, fg, acc_g[1][in]);
              simdgroup_multiply_accumulate(acc_u[1][in], fa1, fu, acc_u[1][in]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Staged 16x64 SiTU epilogue reusing s_pool (4 bands of 16 rows!).
    const int my_m_band = int(sg >> 1u);
    for (int band = 0; band < 4; ++band) {
      if (band * 16 >= cnt) break;
      if (my_m_band == band) {
#pragma unroll
        for (int im = 0; im < 2; ++im) {
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_store(acc_g[im][in], sCg_flat + (im * 8) * 64 + (wn + in * 8), 64, ulong2(0, 0), false);
            simdgroup_store(acc_u[im][in], sCu_flat + (im * 8) * 64 + (wn + in * 8), 64, ulong2(0, 0), false);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int idx = int(tid); idx < 16 * 64; idx += 256) {
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int lm = band * 16 + lr;
        const int gn = tile_n + lc;
        if (lm < cnt && gn < a.logical_inter) {
          const float sv = situ_f32(sCg_flat[idx], sCu_flat[idx], a.situ_beta, a.situ_lb);
          if (a.out_is_bf16 != 0) {
            mid_bf16[ulong(tk.bucket_start + m0 + lm) * ulong(a.logical_inter) + ulong(gn)] =
                f32_to_bf16(sv);
          } else {
            const int slot = a.bucket_slot[tk.bucket_start + m0 + lm];
            mid_f32[ulong(slot) * ulong(a.logical_inter) + ulong(gn)] = sv;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Grid: (ceil(D / 64), max_tickets, 1), Block: (256, 1, 1)
// Supports both BF16 bucket-contiguous mid / slot_out_bf16 (x_is_bf16=1, out_is_bf16=1)
// AND F32 slot-indexed mid / slot_out_f32 (x_is_bf16=0, out_is_bf16=0).
struct MetalMoeW2Iq2SSoaPrefillArgs {
  device const uchar*                 dn_soa_base;
  ulong                               dn_expert_stride;
  device const uchar*                 mid_in_ptr;   // ushort* (bucket-contig) if x_is_bf16, else float* (mid[slot])
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_slot;
  device const ulong*                 iq2s_cb;
  device uchar*                       slot_out_ptr; // ushort* if out_is_bf16, else float*
  int                                 D;
  int                                 logical_inter;
  int                                 stored_dn_inter;
  int                                 x_is_bf16;
  int                                 out_is_bf16;
};

kernel void k_metal_moe_w2_iq2s_soa_prefill(
    constant MetalMoeW2Iq2SSoaPrefillArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  const int total_cnt = tk.count;
  if (total_cnt <= 0) return;

  // 12.25 KiB total TG memory (direct L1/L2 cached iq2s_cb) -> 2 concurrent WGs/core on M3 Ultra!
  threadgroup bfloat sX[64][32];    // 4 KiB
  threadgroup bfloat sW[64][32];    // 4 KiB
  threadgroup float  sC[16][64];    // 4 KiB
  threadgroup int    s_slot[64];    // 256 B

  const int tile_n = int(tgid.x) * 64;
  const int nb_stored = a.stored_dn_inter >> 8;
  device const uchar* exp_ptr = a.dn_soa_base + ulong(tk.expert_id) * a.dn_expert_stride;
  device const ushort* d_slab = (device const ushort*)(
      exp_ptr + ulong(a.D) * ulong(nb_stored) * kMetalIq2SW2SoaBlk80Bytes);

  // 8 simdgroups -> 4 along M (16 rows each) x 2 along N (32 cols each).
  const int wm = int(sg >> 1u) * 16;  // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  // 256 threads decode 64 rows x 32 cols = 2048 weights -> 8 weights per thread (1 group g)!
  const int w_r = int(tid >> 2u);     // 0..63
  const int w_l = int(tid & 3u);      // 0..3 -> 8 cols each
  const int gr = tile_n + w_r;
  const bool w_valid = (gr < a.D);

  // All 256 threads load sX[64][32] (8 elements per thread).
  const int x_r = int(tid >> 2u);        // 0..63
  const int x_c = int((tid & 3u) << 3u); // 0, 8, 16, 24

  device const ushort* mid_bf16 = (device const ushort*)a.mid_in_ptr;
  device const float*  mid_f32  = (device const float*)a.mid_in_ptr;
  device ushort* out_bf16 = (device ushort*)a.slot_out_ptr;
  device float*  out_f32  = (device float*)a.slot_out_ptr;

  for (int m0 = 0; m0 < total_cnt; m0 += 64) {
    const int cnt = min(64, total_cnt - m0);
    if (int(tid) < cnt) s_slot[tid] = a.bucket_slot[tk.bucket_start + m0 + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    const int x_src_row = (x_r < cnt)
        ? ((a.x_is_bf16 != 0) ? (tk.bucket_start + m0 + x_r) : s_slot[x_r])
        : -1;

    for (int k0 = 0; k0 < a.logical_inter; k0 += 32) {
      // 1. Load sX[64][32].
      if (x_src_row >= 0 && k0 + x_c + 8 <= a.logical_inter) {
        if (a.x_is_bf16 != 0) {
          *((threadgroup uint4*)(&sX[x_r][x_c])) =
              *((device const uint4*)(mid_bf16 + ulong(x_src_row) * ulong(a.logical_inter) + ulong(k0 + x_c)));
        } else {
          device const float* xp = mid_f32 + ulong(x_src_row) * ulong(a.logical_inter) + ulong(k0 + x_c);
          const float4 v0 = *((device const float4*)xp);
          const float4 v1 = *((device const float4*)(xp + 4));
          *((threadgroup bfloat4*)(&sX[x_r][x_c + 0])) = bfloat4(v0);
          *((threadgroup bfloat4*)(&sX[x_r][x_c + 4])) = bfloat4(v1);
        }
      } else {
        for (int j = 0; j < 8; ++j) {
          const int gk = k0 + x_c + j;
          if (x_src_row >= 0 && gk < a.logical_inter) {
            sX[x_r][x_c + j] = (a.x_is_bf16 != 0)
                ? as_type<bfloat>(mid_bf16[ulong(x_src_row) * ulong(a.logical_inter) + ulong(gk)])
                : bfloat(mid_f32[ulong(x_src_row) * ulong(a.logical_inter) + ulong(gk)]);
          } else {
            sX[x_r][x_c + j] = bfloat(0.0f);
          }
        }
      }

      // 2. Vectorized decode of 8 IQ2_S SOA weights per thread into sW[64][32].
      const int col0 = k0 + w_l * 8;
      if (w_valid && col0 + 8 <= a.logical_inter) {
        const int b = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const int rg = gr >> 2;
        const int sr = gr & 3;
        const ulong rgb = ulong(rg) * ulong(nb_stored) + ulong(b);
        device const uchar* blk320 = exp_ptr + rgb * kMetalIq2SW2SoaGrp320Bytes;
        const uint qsg  = uint(((device const ushort*)blk320)[(ib * 4 + w_l) * 4 + sr]);
        const uint meta = uint(((device const ushort*)(blk320 + 256))[ib * 4 + sr]);
        const float d   = f16_to_f32(d_slab[rgb * 4ul + ulong(sr)]);
        const uint qh = meta & 0xffu;
        const uint sc = meta >> 8u;
        const float db = d * (0.5f + float((w_l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
        const uint idx = (qsg & 0xffu) | ((qh << uint(8 - 2 * w_l)) & 0x300u);
        const uint sg8 = qsg >> 8u;
        half4 w0, w1;
        metal_u64_to_h4x2(a.iq2s_cb[idx], w0, w1);
        const half4 sw0 = metal_apply_sign4_h4(w0, sg8 & 0x0fu);
        const half4 sw1 = metal_apply_sign4_h4(w1, sg8 >> 4u);
        *((threadgroup bfloat4*)(&sW[w_r][w_l * 8 + 0])) = bfloat4(db * float4(sw0));
        *((threadgroup bfloat4*)(&sW[w_r][w_l * 8 + 4])) = bfloat4(db * float4(sw1));
      } else if (w_valid && col0 < a.logical_inter) {
        const int b = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const int rg = gr >> 2;
        const int sr = gr & 3;
        const ulong rgb = ulong(rg) * ulong(nb_stored) + ulong(b);
        device const uchar* blk320 = exp_ptr + rgb * kMetalIq2SW2SoaGrp320Bytes;
        const uint qsg  = uint(((device const ushort*)blk320)[(ib * 4 + w_l) * 4 + sr]);
        const uint meta = uint(((device const ushort*)(blk320 + 256))[ib * 4 + sr]);
        const float d   = f16_to_f32(d_slab[rgb * 4ul + ulong(sr)]);
        const uint qh = meta & 0xffu;
        const uint sc = meta >> 8u;
        const float db = d * (0.5f + float((w_l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
        const uint idx = (qsg & 0xffu) | ((qh << uint(8 - 2 * w_l)) & 0x300u);
        const uint sg8 = qsg >> 8u;
        const ulong g = a.iq2s_cb[idx];
        for (int j = 0; j < 8; ++j) {
          const float mag = db * float((g >> (8u * uint(j))) & 0xfful);
          const float val = (((sg8 >> uint(j)) & 1u) != 0u) ? -mag : mag;
          sW[w_r][w_l * 8 + j] = (col0 + j < a.logical_inter) ? bfloat(val) : bfloat(0.0f);
        }
      } else {
        *((threadgroup uint4*)(&sW[w_r][w_l * 8])) = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_bfloat8x8 MMA over K=32.
      if (wm < cnt) {
        const bool has_m1 = (wm + 8 < cnt);
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
          simdgroup_bfloat8x8 fa0, fa1;
          simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
          if (has_m1) simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_bfloat8x8 fb;
            simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
            if (has_m1) simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Staged 4 x (16x64) epilogue writeback to slot_out.
    const int my_m_band = int(sg >> 1u);
    for (int band = 0; band < 4; ++band) {
      if (band * 16 >= cnt) break;
      if (my_m_band == band) {
#pragma unroll
        for (int im = 0; im < 2; ++im) {
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_store(acc[im][in], &sC[im * 8][wn + in * 8], 64, ulong2(0, 0), false);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int idx = int(tid); idx < 16 * 64; idx += 256) {
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int lm = band * 16 + lr;
        const int gn = tile_n + lc;
        if (lm < cnt && gn < a.D) {
          const int slot = s_slot[lm];
          if (a.out_is_bf16 != 0) {
            out_bf16[ulong(slot) * ulong(a.D) + ulong(gn)] = f32_to_bf16(sC[lr][lc]);
          } else {
            out_f32[ulong(slot) * ulong(a.D) + ulong(gn)] = sC[lr][lc];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Raw Fallback MoE Decode Kernels (IQ2_XXS / IQ2_S / IQ3_S / MXFP4 — Vellum Compat)
// ---------------------------------------------------------------------------

inline ulong metal_quant_row_bytes(uint fmt, int cols) {
  if (fmt == kMetalFmtIq2Xxs) return ulong(cols >> 8) * kMetalIq2XxsBlockBytes;
  if (fmt == kMetalFmtIq2S)   return ulong(cols >> 8) * kMetalIq2SBlockBytes;
  if (fmt == kMetalFmtIq3S)   return ulong(cols >> 8) * kMetalIq3SBlockBytes;
  if (fmt == kMetalFmtMxfp4)  return ulong(cols >> 5) * kMetalMxfp4BlockBytes;
  return 0ul;
}

inline ushort metal_ld_u16_unaligned(device const uchar* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint metal_ld_u32_unaligned(device const uchar* p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline void metal_decode_raw_8(
    device const uchar* row,
    int col,
    uint fmt,
    device const ulong* iq2s_cb,
    device const uint*  iq3s_cb,
    thread float out8[8]) {
  if (fmt == kMetalFmtIq2Xxs) {
    const int blk_idx = col >> 8;
    const int in_blk = col & 255;
    const int ib = in_blk >> 5;
    const int l = (in_blk >> 3) & 3;
    device const uchar* blk = row + ulong(blk_idx) * kMetalIq2XxsBlockBytes;
    const float d = f16_to_f32(metal_ld_u16_unaligned(blk));
    device const uchar* sub = blk + 2 + ib * 8;
    const uint aux32 = metal_ld_u32_unaligned(sub + 4);
    const float db = d * (0.5f + float(aux32 >> 28u)) * 0.25f;
    const ulong g = kDevIq2XxsGrid[sub[l]];
    const uint sg8 = dev_iq2xs_sign8(aux32 >> (7u * uint(l)));
    for (int j = 0; j < 8; ++j) {
      const float mag = db * float((g >> (8u * uint(j))) & 0xfful);
      out8[j] = (((sg8 >> uint(j)) & 1u) != 0u) ? -mag : mag;
    }
  } else if (fmt == kMetalFmtIq2S) {
    const int blk_idx = col >> 8;
    const int in_blk = col & 255;
    const int ib = in_blk >> 5;
    const int l = (in_blk >> 3) & 3;
    device const uchar* blk = row + ulong(blk_idx) * kMetalIq2SBlockBytes;
    const float d = f16_to_f32(metal_ld_u16_unaligned(blk));
    const uchar sc = blk[74 + ib];
    const float db = d * (0.5f + float((l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
    const uint qh = uint(blk[66 + ib]);
    const uint idx = uint(blk[2 + ib * 4 + l]) | ((qh << uint(8 - 2 * l)) & 0x300u);
    const ulong g = iq2s_cb[idx];
    const uint sg8 = uint(blk[34 + ib * 4 + l]);
    for (int j = 0; j < 8; ++j) {
      const float mag = db * float((g >> (8u * uint(j))) & 0xfful);
      out8[j] = (((sg8 >> uint(j)) & 1u) != 0u) ? -mag : mag;
    }
  } else if (fmt == kMetalFmtIq3S) {
    const int blk_idx = col >> 8;
    const int in_blk = col & 255;
    const int ib = in_blk >> 5;
    const int l = (in_blk >> 3) & 3;
    device const uchar* blk = row + ulong(blk_idx) * kMetalIq3SBlockBytes;
    const float d = f16_to_f32(metal_ld_u16_unaligned(blk));
    const uchar sb = blk[106 + (ib >> 1)];
    const uint nib = ((ib & 1) != 0) ? uint(sb >> 4u) : uint(sb & 0x0fu);
    const float db = d * float(1u + 2u * nib);
    const uint qh = uint(blk[66 + ib]);
    const uint q12 = uint(metal_ld_u16_unaligned(blk + 2 + ib * 8 + 2 * l));
    const uint idx1 = (q12 & 0xffu) | ((qh << uint(8 - 2 * l)) & 0x100u);
    const uint idx2 = (q12 >> 8u)   | ((qh << uint(7 - 2 * l)) & 0x100u);
    const uint g1 = iq3s_cb[idx1];
    const uint g2 = iq3s_cb[idx2];
    const uint sg8 = uint(blk[74 + ib * 4 + l]);
    for (int j = 0; j < 4; ++j) {
      const float m1 = db * float((g1 >> (8u * uint(j))) & 0xffu);
      const float m2 = db * float((g2 >> (8u * uint(j))) & 0xffu);
      out8[j]     = (((sg8 >> uint(j)) & 1u) != 0u) ? -m1 : m1;
      out8[j + 4] = (((sg8 >> uint(j + 4)) & 1u) != 0u) ? -m2 : m2;
    }
  } else {
    // MXFP4 (32 elems = 17 bytes)
    const int blk_idx = col >> 5;
    const int in_blk = col & 31;
    device const uchar* blk = row + ulong(blk_idx) * kMetalMxfp4BlockBytes;
    const float sc = metal_mxfp4_e8m0_half_scale(blk[0]);
    device const uchar* qs = blk + 1;
    const int q_off = in_blk & 15;
    const uint shift = (in_blk < 16) ? 0u : 4u;
    for (int j = 0; j < 8; ++j) {
      const uchar nib = (qs[q_off + j] >> shift) & 0x0fu;
      out8[j] = sc * float(kMetalMxfp4E2M1Doubled[nib]);
    }
  }
}

// Grid: (ceil(logical_inter / 4), max_tickets, 1), Block: (128, 1, 1)
struct MetalMoeW13RawDecodeArgs {
  device const uchar*                 gu_base;
  ulong                               gu_expert_stride;
  uint                                gu_fmt;
  device const float*                 X;
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_token;
  device const int*                   bucket_slot;
  device const ulong*                 iq2s_cb;
  device const uint*                  iq3s_cb;
  device float*                       mid_out;
  int                                 D;
  int                                 logical_inter;
  float                               situ_beta;
  float                               situ_lb;
  int                                 interleaved_gu;
};

kernel void k_metal_moe_w13_raw_decode(
    constant MetalMoeW13RawDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row_i = int(tgid.x) * 4 + int(sg);
  if (row_i >= a.logical_inter) return;
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  if (tk.count <= 0) return;

  const ulong row_bytes = metal_quant_row_bytes(a.gu_fmt, a.D);
  device const uchar* exp_ptr = a.gu_base + ulong(tk.expert_id) * a.gu_expert_stride;
  const ulong g_idx = (a.interleaved_gu != 0) ? ulong(2 * row_i) : ulong(row_i);
  const ulong u_idx = (a.interleaved_gu != 0) ? ulong(2 * row_i + 1) : ulong(a.logical_inter + row_i);
  device const uchar* g_row = exp_ptr + g_idx * row_bytes;
  device const uchar* u_row = exp_ptr + u_idx * row_bytes;

  for (int t_base = 0; t_base < tk.count; t_base += 4) {
    const int lim = min(4, tk.count - t_base);
    int tok[4], slt[4];
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < lim; ++t) {
      tok[t] = a.bucket_token[tk.bucket_start + t_base + t];
      slt[t] = a.bucket_slot[tk.bucket_start + t_base + t];
    }

    for (int col = int(lane) * 8; col < a.D; col += 256) {
      float gw[8], uw[8];
      metal_decode_raw_8(g_row, col, a.gu_fmt, a.iq2s_cb, a.iq3s_cb, gw);
      metal_decode_raw_8(u_row, col, a.gu_fmt, a.iq2s_cb, a.iq3s_cb, uw);
      for (int t = 0; t < lim; ++t) {
        device const float* xp = a.X + ulong(tok[t]) * ulong(a.D) + ulong(col);
        const float4 x0 = *((device const float4*)xp);
        const float4 x1 = *((device const float4*)(xp + 4));
        ag[t] = fma(gw[0], x0.x, fma(gw[1], x0.y, fma(gw[2], x0.z, fma(gw[3], x0.w, ag[t]))));
        ag[t] = fma(gw[4], x1.x, fma(gw[5], x1.y, fma(gw[6], x1.z, fma(gw[7], x1.w, ag[t]))));
        au[t] = fma(uw[0], x0.x, fma(uw[1], x0.y, fma(uw[2], x0.z, fma(uw[3], x0.w, au[t]))));
        au[t] = fma(uw[4], x1.x, fma(uw[5], x1.y, fma(uw[6], x1.z, fma(uw[7], x1.w, au[t]))));
      }
    }

    for (int t = 0; t < lim; ++t) {
      const float gv = simd_sum(ag[t]);
      const float uv = simd_sum(au[t]);
      if (lane == 0u) {
        a.mid_out[ulong(slt[t]) * ulong(a.logical_inter) + ulong(row_i)] =
            situ_f32(gv, uv, a.situ_beta, a.situ_lb);
      }
    }
  }
}

// Grid: (ceil(D / 4), max_tickets, 1), Block: (128, 1, 1)
struct MetalMoeW2RawDecodeArgs {
  device const uchar*                 dn_base;
  ulong                               dn_expert_stride;
  uint                                dn_fmt;
  device const float*                 mid_in;
  device const MetalExpertTileTicket* tickets;
  device const int*                   bucket_slot;
  device const ulong*                 iq2s_cb;
  device const uint*                  iq3s_cb;
  device float*                       slot_out;
  int                                 D;
  int                                 logical_inter;
  int                                 stored_dn_inter;
};

kernel void k_metal_moe_w2_raw_decode(
    constant MetalMoeW2RawDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row_d = int(tgid.x) * 4 + int(sg);
  if (row_d >= a.D) return;
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  if (tk.count <= 0) return;

  const ulong row_bytes = metal_quant_row_bytes(a.dn_fmt, a.stored_dn_inter);
  device const uchar* w_row =
      a.dn_base + ulong(tk.expert_id) * a.dn_expert_stride + ulong(row_d) * row_bytes;

  for (int t_base = 0; t_base < tk.count; t_base += 4) {
    const int lim = min(4, tk.count - t_base);
    int slt[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < lim; ++t) slt[t] = a.bucket_slot[tk.bucket_start + t_base + t];

    for (int col = int(lane) * 8; col < a.logical_inter; col += 256) {
      float dw[8];
      metal_decode_raw_8(w_row, col, a.dn_fmt, a.iq2s_cb, a.iq3s_cb, dw);
      for (int t = 0; t < lim; ++t) {
        device const float* mp = a.mid_in + ulong(slt[t]) * ulong(a.logical_inter);
        if (col + 8 <= a.logical_inter) {
          const float4 x0 = *((device const float4*)(mp + col));
          const float4 x1 = *((device const float4*)(mp + col + 4));
          acc[t] = fma(dw[0], x0.x, fma(dw[1], x0.y, fma(dw[2], x0.z, fma(dw[3], x0.w, acc[t]))));
          acc[t] = fma(dw[4], x1.x, fma(dw[5], x1.y, fma(dw[6], x1.z, fma(dw[7], x1.w, acc[t]))));
        } else {
          for (int j = 0; j < 8; ++j) {
            if (col + j < a.logical_inter) acc[t] = fma(dw[j], mp[col + j], acc[t]);
          }
        }
      }
    }

    for (int t = 0; t < lim; ++t) {
      const float v = simd_sum(acc[t]);
      if (lane == 0u) {
        a.slot_out[ulong(slt[t]) * ulong(a.D) + ulong(row_d)] = v;
      }
    }
  }
}
