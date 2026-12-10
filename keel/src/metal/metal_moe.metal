// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 MoE Kernels:
//   - Zero-Extra-VRAM SOA IQ2_XXS W13 (Gate+Up+SiTU) Decode (4 KiB TG LUT + uint4 + half4 FMA)
//   - Zero-Extra-VRAM SOA IQ2_S W2 (Down, 320B 4-row packed) Decode (8 KiB TG LUT + half4 FMA)
//   - Hardware simdgroup_bfloat8x8 SOA Prefill W13 & W2 Tiled GEMM
//   - Clean Fallback Raw Decode W13 & W2 (IQ2_XXS / IQ2_S / IQ3_S / MXFP4)
//
// Consumes the exact 0-extra-VRAM SOA layout from keel/include/kps/keel/inkwell_moe_soa_fdot2.hpp.
// Note: metal_common.metal is automatically prepended by MetalModule.

// ---------------------------------------------------------------------------
// 1. Native Apple Silicon half4 E8 Lattice Decode & Dot Helpers
// ---------------------------------------------------------------------------

// Expand 8 unsigned byte magnitudes in a ulong codebook entry into 2 x half4.
inline void metal_u64_to_h4x2(ulong g, thread half4& w0, thread half4& w1) {
  const uint lo = uint(g);
  const uint hi = uint(g >> 32ul);
  w0 = half4(
      half(lo & 0xffu),
      half((lo >> 8u) & 0xffu),
      half((lo >> 16u) & 0xffu),
      half((lo >> 24u) & 0xffu));
  w1 = half4(
      half(hi & 0xffu),
      half((hi >> 8u) & 0xffu),
      half((hi >> 16u) & 0xffu),
      half((hi >> 24u) & 0xffu));
}

// Apply 4 sign bits (bit j == 1 -> negative) to a positive half4 via 2-word packed XOR.
inline half4 metal_apply_sign4_h4(half4 w, uint sg4) {
  uint2 u = as_type<uint2>(w);
  u.x ^= ((sg4 << 15u) | (sg4 << 30u)) & 0x80008000u;
  u.y ^= ((sg4 << 13u) | (sg4 << 28u)) & 0x80008000u;
  return as_type<half4>(u);
}

// Dot 8 signed positive-magnitude half weights (2 x half4) with 2 x half4 activations.
// Uses native 2x Apple Silicon half4 FMA and exact FP32 horizontal sum (overflow-free:
// |w| <= 43 and |x| <= 100 -> |w*x| <= 4300, 2*4300 = 8600 << 65504 FP16 max).
inline float metal_dot_h4x2_signed(half4 w0, half4 w1, uint sg8, half4 x0, half4 x1) {
  const half4 sw0 = metal_apply_sign4_h4(w0, sg8 & 0x0fu);
  const half4 sw1 = metal_apply_sign4_h4(w1, (sg8 >> 4u) & 0x0fu);
  const half4 p = fma(sw0, x0, sw1 * x1);
  return (float(p.x) + float(p.y)) + (float(p.z) + float(p.w));
}

inline float metal_dot_h4x2(half4 sw0, half4 sw1, half4 x0, half4 x1) {
  const half4 p = fma(sw0, x0, sw1 * x1);
  return (float(p.x) + float(p.y)) + (float(p.z) + float(p.w));
}

// ---------------------------------------------------------------------------
// 2. SOA Decode W13 (IQ2_XXS, 4 KiB TG LUT + uint4 + Native half4 FMA + SiTU)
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

inline void metal_moe_w13_iq2xxs_soa_decode_impl(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg,
    int   kMaxCnt,
    threadgroup half4 s_cb[256][2],
    threadgroup int   s_tok[8],
    threadgroup int   s_slot[8]) {
  const MetalExpertTileTicket tk = a.tickets[tgid.y];
  const int cnt = tk.count;
  if (cnt <= 0) return;

  // Expand 256-entry IQ2_XXS E8 grid into exact 4 KiB threadgroup memory.
  for (uint i = tid; i < 256u; i += 128u) {
    half4 w0, w1;
    metal_u64_to_h4x2(kDevIq2XxsGrid[i], w0, w1);
    s_cb[i][0] = w0;
    s_cb[i][1] = w1;
  }

  const int r0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const bool row_ok = (r0 < a.logical_inter);
  const bool has1 = (r0 + 1 < a.logical_inter);
  const int nb = a.D >> 8;
  const uint ib = lane >> 2u;  // 0..7
  const uint l = lane & 3u;    // 0..3
  const uint sh8 = l * 8u;
  const uint sh7 = l * 7u;

  device const uchar* exp_ptr = a.gu_soa_base + ulong(tk.expert_id) * a.gu_expert_stride;
  device const uint4* sub_slab = (device const uint4*)exp_ptr;
  device const uint* d_slab = (device const uint*)(
      exp_ptr + ulong(a.logical_inter) * ulong(nb) * kMetalIq2XxsW13SoaSubBytesPerBlk);

  const ulong row_sub_stride = ulong(nb) * 8ul;
  device const uint4* p0 = row_ok ? (sub_slab + ulong(r0) * row_sub_stride + ulong(ib)) : sub_slab;
  device const uint4* p1 = (row_ok && has1) ? (p0 + row_sub_stride) : p0;
  device const uint* d0 = row_ok ? (d_slab + ulong(r0) * ulong(nb)) : d_slab;
  device const uint* d1 = (row_ok && has1) ? (d0 + ulong(nb)) : d0;

  const int step_max = (kMaxCnt <= 1) ? 1 : ((kMaxCnt <= 4) ? 4 : 8);

  for (int t_base = 0; t_base < cnt; t_base += step_max) {
    const int lim = min(step_max, cnt - t_base);
    if (tid < 8u) {
      const bool valid_t = (int(tid) < lim);
      s_tok[tid] = valid_t ? a.bucket_token[tk.bucket_start + t_base + int(tid)] : 0;
      s_slot[tid] = valid_t ? a.bucket_slot[tk.bucket_start + t_base + int(tid)] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!row_ok) {
      if (t_base + step_max < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    if (step_max == 1 || lim == 1) {
      device const float* xm = a.X + ulong(s_tok[0]) * ulong(a.D) + ulong(lane * 8u);
      float ag0 = 0.0f, au0 = 0.0f;
      float ag1 = 0.0f, au1 = 0.0f;

      for (int b = 0; b < nb; ++b) {
        const uint4 gu0 = p0[ulong(b) * 8ul];
        const uint4 gu1 = p1[ulong(b) * 8ul];
        const uint dp0 = d0[b];
        const uint dp1 = d1[b];

        device const float* xb = xm + ulong(b) * 256ul;
        const half4 x0 = half4(*((device const float4*)xb));
        const half4 x1 = half4(*((device const float4*)(xb + 4)));

        const float dg0 = f16_to_f32(ushort(dp0 & 0xffffu)) * 0.25f * (0.5f + float(gu0.y >> 28u));
        const float du0 = f16_to_f32(ushort(dp0 >> 16u))    * 0.25f * (0.5f + float(gu0.w >> 28u));
        const float dg1 = f16_to_f32(ushort(dp1 & 0xffffu)) * 0.25f * (0.5f + float(gu1.y >> 28u));
        const float du1 = f16_to_f32(ushort(dp1 >> 16u))    * 0.25f * (0.5f + float(gu1.w >> 28u));

        const uint ig0 = (gu0.x >> sh8) & 0xffu;
        const uint iu0 = (gu0.z >> sh8) & 0xffu;
        const uint ig1 = (gu1.x >> sh8) & 0xffu;
        const uint iu1 = (gu1.z >> sh8) & 0xffu;

        ag0 = fma(dg0, metal_dot_h4x2_signed(s_cb[ig0][0], s_cb[ig0][1], dev_iq2xs_sign8(gu0.y >> sh7), x0, x1), ag0);
        au0 = fma(du0, metal_dot_h4x2_signed(s_cb[iu0][0], s_cb[iu0][1], dev_iq2xs_sign8(gu0.w >> sh7), x0, x1), au0);
        ag1 = fma(dg1, metal_dot_h4x2_signed(s_cb[ig1][0], s_cb[ig1][1], dev_iq2xs_sign8(gu1.y >> sh7), x0, x1), ag1);
        au1 = fma(du1, metal_dot_h4x2_signed(s_cb[iu1][0], s_cb[iu1][1], dev_iq2xs_sign8(gu1.w >> sh7), x0, x1), au1);
      }

      ag0 = simd_sum(ag0);
      au0 = simd_sum(au0);
      ag1 = simd_sum(ag1);
      au1 = simd_sum(au1);
      if (lane == 0u) {
        const ulong base = ulong(s_slot[0]) * ulong(a.logical_inter) + ulong(r0);
        a.mid_out[base] = situ_f32(ag0, au0, a.situ_beta, a.situ_lb);
        if (has1) a.mid_out[base + 1ul] = situ_f32(ag1, au1, a.situ_beta, a.situ_lb);
      }
    } else if (step_max <= 4 || lim <= 4) {
      float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      for (int b = 0; b < nb; ++b) {
        const uint4 gu0 = p0[ulong(b) * 8ul];
        const uint4 gu1 = p1[ulong(b) * 8ul];
        const uint dp0 = d0[b];
        const uint dp1 = d1[b];

        const float dg0 = f16_to_f32(ushort(dp0 & 0xffffu)) * 0.25f * (0.5f + float(gu0.y >> 28u));
        const float du0 = f16_to_f32(ushort(dp0 >> 16u))    * 0.25f * (0.5f + float(gu0.w >> 28u));
        const float dg1 = f16_to_f32(ushort(dp1 & 0xffffu)) * 0.25f * (0.5f + float(gu1.y >> 28u));
        const float du1 = f16_to_f32(ushort(dp1 >> 16u))    * 0.25f * (0.5f + float(gu1.w >> 28u));

        const uint ig0 = (gu0.x >> sh8) & 0xffu;
        const uint iu0 = (gu0.z >> sh8) & 0xffu;
        const uint ig1 = (gu1.x >> sh8) & 0xffu;
        const uint iu1 = (gu1.z >> sh8) & 0xffu;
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

        const ulong col = ulong(b) * 256ul + ulong(lane * 8u);
        for (int t = 0; t < lim; ++t) {
          device const float* xb = a.X + ulong(s_tok[t]) * ulong(a.D) + col;
          const half4 x0 = half4(*((device const float4*)xb));
          const half4 x1 = half4(*((device const float4*)(xb + 4)));
          ag0[t] = fma(dg0, metal_dot_h4x2(wg0_a, wg0_b, x0, x1), ag0[t]);
          au0[t] = fma(du0, metal_dot_h4x2(wu0_a, wu0_b, x0, x1), au0[t]);
          ag1[t] = fma(dg1, metal_dot_h4x2(wg1_a, wg1_b, x0, x1), ag1[t]);
          au1[t] = fma(du1, metal_dot_h4x2(wu1_a, wu1_b, x0, x1), au1[t]);
        }
      }

      for (int t = 0; t < lim; ++t) {
        const float g0v = simd_sum(ag0[t]);
        const float u0v = simd_sum(au0[t]);
        const float g1v = simd_sum(ag1[t]);
        const float u1v = simd_sum(au1[t]);
        if (lane == 0u) {
          const ulong base = ulong(s_slot[t]) * ulong(a.logical_inter) + ulong(r0);
          a.mid_out[base] = situ_f32(g0v, u0v, a.situ_beta, a.situ_lb);
          if (has1) a.mid_out[base + 1ul] = situ_f32(g1v, u1v, a.situ_beta, a.situ_lb);
        }
      }
    } else {
      float ag0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float au0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float ag1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float au1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

      for (int b = 0; b < nb; ++b) {
        const uint4 gu0 = p0[ulong(b) * 8ul];
        const uint4 gu1 = p1[ulong(b) * 8ul];
        const uint dp0 = d0[b];
        const uint dp1 = d1[b];
        const ulong col = ulong(b) * 256ul + ulong(lane * 8u);

        {
          const float dg0 = f16_to_f32(ushort(dp0 & 0xffffu)) * 0.25f * (0.5f + float(gu0.y >> 28u));
          const float du0 = f16_to_f32(ushort(dp0 >> 16u))    * 0.25f * (0.5f + float(gu0.w >> 28u));
          const uint ig0 = (gu0.x >> sh8) & 0xffu;
          const uint iu0 = (gu0.z >> sh8) & 0xffu;
          const uint sg_g0 = dev_iq2xs_sign8(gu0.y >> sh7);
          const uint sg_u0 = dev_iq2xs_sign8(gu0.w >> sh7);
          const half4 wg0_a = metal_apply_sign4_h4(s_cb[ig0][0], sg_g0 & 0x0fu);
          const half4 wg0_b = metal_apply_sign4_h4(s_cb[ig0][1], sg_g0 >> 4u);
          const half4 wu0_a = metal_apply_sign4_h4(s_cb[iu0][0], sg_u0 & 0x0fu);
          const half4 wu0_b = metal_apply_sign4_h4(s_cb[iu0][1], sg_u0 >> 4u);
          for (int t = 0; t < lim; ++t) {
            device const float* xb = a.X + ulong(s_tok[t]) * ulong(a.D) + col;
            const half4 x0 = half4(*((device const float4*)xb));
            const half4 x1 = half4(*((device const float4*)(xb + 4)));
            ag0[t] = fma(dg0, metal_dot_h4x2(wg0_a, wg0_b, x0, x1), ag0[t]);
            au0[t] = fma(du0, metal_dot_h4x2(wu0_a, wu0_b, x0, x1), au0[t]);
          }
        }
        {
          const float dg1 = f16_to_f32(ushort(dp1 & 0xffffu)) * 0.25f * (0.5f + float(gu1.y >> 28u));
          const float du1 = f16_to_f32(ushort(dp1 >> 16u))    * 0.25f * (0.5f + float(gu1.w >> 28u));
          const uint ig1 = (gu1.x >> sh8) & 0xffu;
          const uint iu1 = (gu1.z >> sh8) & 0xffu;
          const uint sg_g1 = dev_iq2xs_sign8(gu1.y >> sh7);
          const uint sg_u1 = dev_iq2xs_sign8(gu1.w >> sh7);
          const half4 wg1_a = metal_apply_sign4_h4(s_cb[ig1][0], sg_g1 & 0x0fu);
          const half4 wg1_b = metal_apply_sign4_h4(s_cb[ig1][1], sg_g1 >> 4u);
          const half4 wu1_a = metal_apply_sign4_h4(s_cb[iu1][0], sg_u1 & 0x0fu);
          const half4 wu1_b = metal_apply_sign4_h4(s_cb[iu1][1], sg_u1 >> 4u);
          for (int t = 0; t < lim; ++t) {
            device const float* xb = a.X + ulong(s_tok[t]) * ulong(a.D) + col;
            const half4 x0 = half4(*((device const float4*)xb));
            const half4 x1 = half4(*((device const float4*)(xb + 4)));
            ag1[t] = fma(dg1, metal_dot_h4x2(wg1_a, wg1_b, x0, x1), ag1[t]);
            au1[t] = fma(du1, metal_dot_h4x2(wu1_a, wu1_b, x0, x1), au1[t]);
          }
        }
      }

      for (int t = 0; t < lim; ++t) {
        const float g0v = simd_sum(ag0[t]);
        const float u0v = simd_sum(au0[t]);
        const float g1v = simd_sum(ag1[t]);
        const float u1v = simd_sum(au1[t]);
        if (lane == 0u) {
          const ulong base = ulong(s_slot[t]) * ulong(a.logical_inter) + ulong(r0);
          a.mid_out[base] = situ_f32(g0v, u0v, a.situ_beta, a.situ_lb);
          if (has1) a.mid_out[base + 1ul] = situ_f32(g1v, u1v, a.situ_beta, a.situ_lb);
        }
      }
    }

    if (t_base + step_max < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  threadgroup int   s_tok[8];
  threadgroup int   s_slot[8];
  metal_moe_w13_iq2xxs_soa_decode_impl(a, tgid, tid, lane, sg, 8, s_cb, s_tok, s_slot);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc1(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  threadgroup int   s_tok[8];
  threadgroup int   s_slot[8];
  metal_moe_w13_iq2xxs_soa_decode_impl(a, tgid, tid, lane, sg, 1, s_cb, s_tok, s_slot);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc4(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  threadgroup int   s_tok[8];
  threadgroup int   s_slot[8];
  metal_moe_w13_iq2xxs_soa_decode_impl(a, tgid, tid, lane, sg, 4, s_cb, s_tok, s_slot);
}

kernel void k_metal_moe_w13_iq2xxs_soa_decode_mc8(
    constant MetalMoeW13Iq2XxsSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half4 s_cb[256][2];
  threadgroup int   s_tok[8];
  threadgroup int   s_slot[8];
  metal_moe_w13_iq2xxs_soa_decode_impl(a, tgid, tid, lane, sg, 8, s_cb, s_tok, s_slot);
}

// ---------------------------------------------------------------------------
// 3. SOA Decode W2 (IQ2_S 320B 4-row packed + Exact 8 KiB TG LUT + half4 FMA)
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

inline void metal_moe_load_x_h4x2(
    device const float* m_row,
    int col,
    int logical_inter,
    thread half4& x0,
    thread half4& x1) {
  if (col + 8 <= logical_inter) {
    x0 = half4(*((device const float4*)(m_row + col)));
    x1 = half4(*((device const float4*)(m_row + col + 4)));
  } else {
    float tmp[8];
    for (int j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? m_row[col + j] : 0.0f;
    x0 = half4(tmp[0], tmp[1], tmp[2], tmp[3]);
    x1 = half4(tmp[4], tmp[5], tmp[6], tmp[7]);
  }
}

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

inline void metal_moe_w2_iq2s_soa_decode_impl(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg,
    int   kMaxCnt,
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

  const int step_max = (kMaxCnt <= 1) ? 1 : ((kMaxCnt <= 4) ? 4 : 8);

  for (int t_base = 0; t_base < cnt; t_base += step_max) {
    const int lim = min(step_max, cnt - t_base);

    if (step_max == 1 || lim == 1) {
      const int slot0 = a.bucket_slot[tk.bucket_start + t_base];
      device const float* m0 = a.mid_in + ulong(slot0) * ulong(a.logical_inter);
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

      for (int b = 0; b < nb_logic; ++b) {
        device const uchar* blk = grp_ptr + ulong(b) * kMetalIq2SW2SoaGrp320Bytes;
        const uint2 qsg4 = ((device const uint2*)blk)[lane];
        const uint2 meta4 = ((device const uint2*)(blk + 256))[ib];
        const uint2 d4 = d_ptr[b];
        const int col = (b << 8) + int(lane << 3u);

        half4 x0, x1;
        metal_moe_load_x_h4x2(m0, col, a.logical_inter, x0, x1);

        half4 sw0, sw1;
        float db = metal_moe_iq2s_decode_row(s_cb2, qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, qh_shift, hi_sc, sw0, sw1);
        acc0 = fma(db, metal_dot_h4x2(sw0, sw1, x0, x1), acc0);
        db = metal_moe_iq2s_decode_row(s_cb2, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, qh_shift, hi_sc, sw0, sw1);
        acc1 = fma(db, metal_dot_h4x2(sw0, sw1, x0, x1), acc1);
        db = metal_moe_iq2s_decode_row(s_cb2, qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, qh_shift, hi_sc, sw0, sw1);
        acc2 = fma(db, metal_dot_h4x2(sw0, sw1, x0, x1), acc2);
        db = metal_moe_iq2s_decode_row(s_cb2, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, qh_shift, hi_sc, sw0, sw1);
        acc3 = fma(db, metal_dot_h4x2(sw0, sw1, x0, x1), acc3);
      }

      acc0 = simd_sum(acc0);
      acc1 = simd_sum(acc1);
      acc2 = simd_sum(acc2);
      acc3 = simd_sum(acc3);
      if (lane == 0u) {
        const ulong base = ulong(slot0) * ulong(a.D) + ulong(r0);
        a.slot_out[base + 0ul] = acc0;
        if (r0 + 1 < a.D) a.slot_out[base + 1ul] = acc1;
        if (r0 + 2 < a.D) a.slot_out[base + 2ul] = acc2;
        if (r0 + 3 < a.D) a.slot_out[base + 3ul] = acc3;
      }
    } else {
      int tok_slot[8];
      for (int t = 0; t < lim; ++t) tok_slot[t] = a.bucket_slot[tk.bucket_start + t_base + t];
      float acc[4][8];
      for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.0f;

      for (int b = 0; b < nb_logic; ++b) {
        device const uchar* blk = grp_ptr + ulong(b) * kMetalIq2SW2SoaGrp320Bytes;
        const uint2 qsg4 = ((device const uint2*)blk)[lane];
        const uint2 meta4 = ((device const uint2*)(blk + 256))[ib];
        const uint2 d4 = d_ptr[b];
        const int col = (b << 8) + int(lane << 3u);

        {
          half4 w0a, w0b, w1a, w1b;
          const float db0 = metal_moe_iq2s_decode_row(s_cb2, qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, qh_shift, hi_sc, w0a, w0b);
          const float db1 = metal_moe_iq2s_decode_row(s_cb2, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, qh_shift, hi_sc, w1a, w1b);
          for (int t = 0; t < lim; ++t) {
            device const float* mt = a.mid_in + ulong(tok_slot[t]) * ulong(a.logical_inter);
            half4 x0, x1;
            metal_moe_load_x_h4x2(mt, col, a.logical_inter, x0, x1);
            acc[0][t] = fma(db0, metal_dot_h4x2(w0a, w0b, x0, x1), acc[0][t]);
            acc[1][t] = fma(db1, metal_dot_h4x2(w1a, w1b, x0, x1), acc[1][t]);
          }
        }
        {
          half4 w2a, w2b, w3a, w3b;
          const float db2 = metal_moe_iq2s_decode_row(s_cb2, qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, qh_shift, hi_sc, w2a, w2b);
          const float db3 = metal_moe_iq2s_decode_row(s_cb2, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, qh_shift, hi_sc, w3a, w3b);
          for (int t = 0; t < lim; ++t) {
            device const float* mt = a.mid_in + ulong(tok_slot[t]) * ulong(a.logical_inter);
            half4 x0, x1;
            metal_moe_load_x_h4x2(mt, col, a.logical_inter, x0, x1);
            acc[2][t] = fma(db2, metal_dot_h4x2(w2a, w2b, x0, x1), acc[2][t]);
            acc[3][t] = fma(db3, metal_dot_h4x2(w3a, w3b, x0, x1), acc[3][t]);
          }
        }
      }

      for (int r = 0; r < 4; ++r) {
        if (r0 + r >= a.D) continue;
        for (int t = 0; t < lim; ++t) {
          const float v = simd_sum(acc[r][t]);
          if (lane == 0u) {
            a.slot_out[ulong(tok_slot[t]) * ulong(a.D) + ulong(r0 + r)] = v;
          }
        }
      }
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
  metal_moe_w2_iq2s_soa_decode_impl(a, tgid, tid, lane, sg, 8, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc1(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl(a, tgid, tid, lane, sg, 1, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc4(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl(a, tgid, tid, lane, sg, 4, s_cb2);
}

kernel void k_metal_moe_w2_iq2s_soa_decode_mc8(
    constant MetalMoeW2Iq2SSoaDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ulong s_cb2[1024];
  metal_moe_w2_iq2s_soa_decode_impl(a, tgid, tid, lane, sg, 8, s_cb2);
}

// ---------------------------------------------------------------------------
// 4. Hardware simdgroup_bfloat8x8 SOA Prefill W13 (IQ2_XXS) & W2 (IQ2_S)
//    16-18 KiB TG memory -> 2 WGs/core on M3 Ultra!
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

  threadgroup ulong  s_cb2[256];      // 2 KiB
  threadgroup bfloat sX[32][32];      // 2 KiB
  threadgroup bfloat sWg[64][32];     // 4 KiB
  threadgroup bfloat sWu[64][32];     // 4 KiB
  threadgroup float  sC[2][8][64];    // 4 KiB (16 KiB total!)

  s_cb2[tid] = kDevIq2XxsGrid[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tile_n = int(tgid.x) * 64;
  const int nb = a.D >> 8;
  device const uchar* exp_ptr = a.gu_soa_base + ulong(tk.expert_id) * a.gu_expert_stride;
  device const uint4* sub_slab = (device const uint4*)exp_ptr;
  device const uint* d_slab = (device const uint*)(
      exp_ptr + ulong(a.logical_inter) * ulong(nb) * kMetalIq2XxsW13SoaSubBytesPerBlk);

  const int wm = int(sg >> 1u) * 8;   // 0, 8, 16, 24
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  // 256 threads load 64 gate + 64 up rows x 16 cols each = 256 x 16 = 4096 weights/step.
  const int is_up = int(tid >> 7u);           // 0 or 1
  const int w_r = int((tid & 127u) >> 1u);    // 0..63
  const int w_c = int((tid & 1u) << 4u);      // 0 or 16
  const int l0 = (w_c >> 3) & 2;              // 0 or 2
  const int gr = tile_n + w_r;
  const bool w_valid = (gr < a.logical_inter);

  // First 128 threads load sX[32][32] (8 elements per thread).
  const int x_r = int(tid >> 2u);             // 0..31 (for tid < 128)
  const int x_c = int((tid & 3u) << 3u);      // 0, 8, 16, 24

  device const ushort* X_bf16 = (device const ushort*)a.X_ptr;
  device const float*  X_f32  = (device const float*)a.X_ptr;
  device ushort* mid_bf16 = (device ushort*)a.mid_out_ptr;
  device float*  mid_f32  = (device float*)a.mid_out_ptr;

  for (int m0 = 0; m0 < total_cnt; m0 += 32) {
    const int cnt = min(32, total_cnt - m0);

    simdgroup_float8x8 acc_g[4];
    simdgroup_float8x8 acc_u[4];
    for (int in = 0; in < 4; ++in) {
      acc_g[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_u[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    int x_src_row = -1;
    if (tid < 128u && x_r < cnt) {
      x_src_row = (a.x_is_bf16 != 0)
          ? (tk.bucket_start + m0 + x_r)
          : a.bucket_token[tk.bucket_start + m0 + x_r];
    }

    for (int k0 = 0; k0 < a.D; k0 += 32) {
      // 1. Load sX[32][32].
      if (tid < 128u) {
        if (x_src_row >= 0) {
          if (a.x_is_bf16 != 0) {
            *((threadgroup uint4*)(&sX[x_r][x_c])) =
                *((device const uint4*)(X_bf16 + ulong(x_src_row) * ulong(a.D) + ulong(k0 + x_c)));
          } else {
            device const float* xp = X_f32 + ulong(x_src_row) * ulong(a.D) + ulong(k0 + x_c);
            const float4 v0 = *((device const float4*)xp);
            const float4 v1 = *((device const float4*)(xp + 4));
            sX[x_r][x_c + 0] = bfloat(v0.x); sX[x_r][x_c + 1] = bfloat(v0.y);
            sX[x_r][x_c + 2] = bfloat(v0.z); sX[x_r][x_c + 3] = bfloat(v0.w);
            sX[x_r][x_c + 4] = bfloat(v1.x); sX[x_r][x_c + 5] = bfloat(v1.y);
            sX[x_r][x_c + 6] = bfloat(v1.z); sX[x_r][x_c + 7] = bfloat(v1.w);
          }
        } else {
          *((threadgroup uint4*)(&sX[x_r][x_c])) = uint4(0u);
        }
      }

      // 2. Decode 16 IQ2_XXS weights into sWg / sWu.
      threadgroup bfloat* w_dst = (is_up != 0) ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
      if (w_valid) {
        const int b = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const ulong rb = ulong(gr) * ulong(nb) + ulong(b);
        const uint4 sub = sub_slab[rb * 8ul + ulong(ib)];
        const uint q4 = (is_up != 0) ? sub.z : sub.x;
        const uint aux = (is_up != 0) ? sub.w : sub.y;
        const uint dp = d_slab[rb];
        const float d = f16_to_f32(ushort((is_up != 0) ? (dp >> 16u) : (dp & 0xffffu)));
        const float db = d * (0.5f + float(aux >> 28u)) * 0.25f;

        for (int dl = 0; dl < 2; ++dl) {
          const uint ll = uint(l0 + dl);
          const ulong g = s_cb2[(q4 >> (8u * ll)) & 0xffu];
          const uint sg8 = dev_iq2xs_sign8(aux >> (7u * ll));
          for (int j = 0; j < 8; ++j) {
            const float mag = db * float((g >> (8u * uint(j))) & 0xfful);
            const float val = (((sg8 >> uint(j)) & 1u) != 0u) ? -mag : mag;
            w_dst[dl * 8 + j] = bfloat(val);
          }
        }
      } else {
        for (int j = 0; j < 16; ++j) w_dst[j] = bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_bfloat8x8 MMA over K=32 (4 steps of 8).
      if (wm < cnt) {
        for (int ks = 0; ks < 32; ks += 8) {
          simdgroup_bfloat8x8 fa;
          simdgroup_load(fa, &sX[wm][ks], 32, ulong2(0, 0), false);
          for (int in = 0; in < 4; ++in) {
            simdgroup_bfloat8x8 fg, fu;
            simdgroup_load(fg, &sWg[wn + in * 8][ks], 32, ulong2(0, 0), true);
            simdgroup_load(fu, &sWu[wn + in * 8][ks], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g[in], fa, fg, acc_g[in]);
            simdgroup_multiply_accumulate(acc_u[in], fa, fu, acc_u[in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Staged 8x64 SiTU epilogue (4 iterations of 8 rows, exact 4 KiB sC!).
    const int my_m_band = int(sg >> 1u);
    for (int band = 0; band < 4; ++band) {
      if (band * 8 >= cnt) break;
      if (my_m_band == band) {
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc_g[in], &sC[0][0][wn + in * 8], 64, ulong2(0, 0), false);
          simdgroup_store(acc_u[in], &sC[1][0][wn + in * 8], 64, ulong2(0, 0), false);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int idx = int(tid); idx < 8 * 64; idx += 256) {
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int lm = band * 8 + lr;
        const int gn = tile_n + lc;
        if (lm < cnt && gn < a.logical_inter) {
          const float sv = situ_f32(sC[0][lr][lc], sC[1][lr][lc], a.situ_beta, a.situ_lb);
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

  threadgroup ulong  s_cb2[1024];   // 8 KiB
  threadgroup bfloat sX[32][32];    // 2 KiB
  threadgroup bfloat sW[64][32];    // 4 KiB
  threadgroup float  sC[16][64];    // 4 KiB (18 KiB total!)
  threadgroup int    s_slot[32];

  for (uint i = tid; i < 1024u; i += 256u) s_cb2[i] = a.iq2s_cb[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tile_n = int(tgid.x) * 64;
  const int nb_stored = a.stored_dn_inter >> 8;
  device const uchar* exp_ptr = a.dn_soa_base + ulong(tk.expert_id) * a.dn_expert_stride;
  device const ushort* d_slab = (device const ushort*)(
      exp_ptr + ulong(a.D) * ulong(nb_stored) * kMetalIq2SW2SoaBlk80Bytes);

  const int wm = int(sg >> 1u) * 8;   // 0, 8, 16, 24
  const int wn = int(sg & 1u) * 32;   // 0 or 32

  // 256 threads decode 64 rows x 32 cols = 2048 weights -> 8 weights per thread (1 group g)!
  const int w_r = int(tid >> 2u);     // 0..63
  const int w_l = int(tid & 3u);      // 0..3 -> 8 cols each
  const int gr = tile_n + w_r;
  const bool w_valid = (gr < a.D);

  const int x_r = int(tid >> 2u);     // 0..31 (for tid < 128)
  const int x_c = int((tid & 3u) << 3u);

  device const ushort* mid_bf16 = (device const ushort*)a.mid_in_ptr;
  device const float*  mid_f32  = (device const float*)a.mid_in_ptr;
  device ushort* out_bf16 = (device ushort*)a.slot_out_ptr;
  device float*  out_f32  = (device float*)a.slot_out_ptr;

  for (int m0 = 0; m0 < total_cnt; m0 += 32) {
    const int cnt = min(32, total_cnt - m0);
    if (int(tid) < cnt) s_slot[tid] = a.bucket_slot[tk.bucket_start + m0 + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4];
    for (int in = 0; in < 4; ++in) acc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int x_src_row = (tid < 128u && x_r < cnt)
        ? ((a.x_is_bf16 != 0) ? (tk.bucket_start + m0 + x_r) : s_slot[x_r])
        : -1;

    for (int k0 = 0; k0 < a.logical_inter; k0 += 32) {
      // 1. Load sX[32][32].
      if (tid < 128u) {
        if (x_src_row >= 0 && k0 + x_c + 8 <= a.logical_inter) {
          if (a.x_is_bf16 != 0) {
            *((threadgroup uint4*)(&sX[x_r][x_c])) =
                *((device const uint4*)(mid_bf16 + ulong(x_src_row) * ulong(a.logical_inter) + ulong(k0 + x_c)));
          } else {
            device const float* xp = mid_f32 + ulong(x_src_row) * ulong(a.logical_inter) + ulong(k0 + x_c);
            const float4 v0 = *((device const float4*)xp);
            const float4 v1 = *((device const float4*)(xp + 4));
            sX[x_r][x_c + 0] = bfloat(v0.x); sX[x_r][x_c + 1] = bfloat(v0.y);
            sX[x_r][x_c + 2] = bfloat(v0.z); sX[x_r][x_c + 3] = bfloat(v0.w);
            sX[x_r][x_c + 4] = bfloat(v1.x); sX[x_r][x_c + 5] = bfloat(v1.y);
            sX[x_r][x_c + 6] = bfloat(v1.z); sX[x_r][x_c + 7] = bfloat(v1.w);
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
      }

      // 2. Decode 8 IQ2_S SOA weights per thread into sW[64][32].
      const int col0 = k0 + w_l * 8;
      if (w_valid && col0 < a.logical_inter) {
        const int b = k0 >> 8;
        const int ib = (k0 >> 5) & 7;
        const int rg = gr >> 2;
        const int sr = gr & 3;
        const ulong rgb = ulong(rg) * ulong(nb_stored) + ulong(b);
        device const uchar* blk320 = exp_ptr + rgb * kMetalIq2SW2SoaGrp320Bytes;
        const uint qsg = uint(((device const ushort*)blk320)[(ib * 4 + w_l) * 4 + sr]);
        const uint meta = uint(((device const ushort*)(blk320 + 256))[ib * 4 + sr]);
        const float d = f16_to_f32(d_slab[rgb * 4ul + ulong(sr)]);
        const uint qh = meta & 0xffu;
        const uint sc = meta >> 8u;
        const float db = d * (0.5f + float((w_l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
        const uint idx = (qsg & 0xffu) | ((qh << uint(8 - 2 * w_l)) & 0x300u);
        const uint sg8 = qsg >> 8u;
        const ulong g = s_cb2[idx];
        for (int j = 0; j < 8; ++j) {
          const float mag = db * float((g >> (8u * uint(j))) & 0xfful);
          const float val = (((sg8 >> uint(j)) & 1u) != 0u) ? -mag : mag;
          sW[w_r][w_l * 8 + j] = (col0 + j < a.logical_inter) ? bfloat(val) : bfloat(0.0f);
        }
      } else {
        for (int j = 0; j < 8; ++j) sW[w_r][w_l * 8 + j] = bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_bfloat8x8 MMA over K=32.
      if (wm < cnt) {
        for (int ks = 0; ks < 32; ks += 8) {
          simdgroup_bfloat8x8 fa;
          simdgroup_load(fa, &sX[wm][ks], 32, ulong2(0, 0), false);
          for (int in = 0; in < 4; ++in) {
            simdgroup_bfloat8x8 fb;
            simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[in], fa, fb, acc[in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Two-half 16x64 epilogue writeback to slot_out.
    const int my_half = int(sg >> 2u);       // 0 or 1
    const int my_local_r = int((sg >> 1u) & 1u) * 8;
    for (int half_i = 0; half_i < 2; ++half_i) {
      if (half_i * 16 >= cnt) break;
      if (my_half == half_i) {
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[in], &sC[my_local_r][wn + in * 8], 64, ulong2(0, 0), false);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int idx = int(tid); idx < 16 * 64; idx += 256) {
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int lm = half_i * 16 + lr;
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

  for (int t_base = 0; t_base < tk.count; t_base += 8) {
    const int lim = min(8, tk.count - t_base);
    int tok[8], slt[8];
    float ag[8], au[8];
    for (int t = 0; t < lim; ++t) {
      tok[t] = a.bucket_token[tk.bucket_start + t_base + t];
      slt[t] = a.bucket_slot[tk.bucket_start + t_base + t];
      ag[t] = 0.0f;
      au[t] = 0.0f;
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

  for (int t_base = 0; t_base < tk.count; t_base += 8) {
    const int lim = min(8, tk.count - t_base);
    int slt[8];
    float acc[8];
    for (int t = 0; t < lim; ++t) {
      slt[t] = a.bucket_slot[tk.bucket_start + t_base + t];
      acc[t] = 0.0f;
    }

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
