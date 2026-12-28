// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Core Ops, ShortConv4,
// QRKV/TurboQuant Scatter, MoE Reduction, and Top-8 Router/Ticket Kernels.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// Every kernel takes a single `constant <Name>Args& a [[buffer(0)]]`.

// ---------------------------------------------------------------------------
// 1. Token Embeddings & Basic Tensor Utilities
// ---------------------------------------------------------------------------

// Grid: (ceil(D / 256), M, 1), Block: (256, 1, 1)
struct MetalEmbedQ8Args {
  device const uchar* embd_q8;
  device const int*   tokens;
  device float*       out;
  int                 M;
  int                 D;
};

kernel void k_metal_embed_q8_0(
    constant MetalEmbedQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int d = int(tgid.x) * 256 + int(tid);
  if (m >= a.M || d >= a.D) return;
  const int tok = a.tokens[m];
  const ulong row_bytes = ulong(a.D >> 5) * kMetalQ8_0BlockBytes;
  device const uchar* blk = a.embd_q8 + ulong(tok) * row_bytes + ulong(d >> 5) * kMetalQ8_0BlockBytes;
  const ushort dbits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
  const float scale = f16_to_f32(dbits);
  const char q = char(blk[2 + (d & 31)]);
  a.out[ulong(m) * ulong(a.D) + ulong(d)] = scale * float(q);
}

// Grid: (ceil(D / 256), M, 1), Block: (256, 1, 1)
struct MetalEmbedBf16Args {
  device const ushort* embd_bf16;
  device const int*    tokens;
  device float*        out;
  int                  M;
  int                  D;
};

kernel void k_metal_embed_bf16(
    constant MetalEmbedBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int d = int(tgid.x) * 256 + int(tid);
  if (m >= a.M || d >= a.D) return;
  const int tok = a.tokens[m];
  a.out[ulong(m) * ulong(a.D) + ulong(d)] =
      bf16_to_f32(a.embd_bf16[ulong(tok) * ulong(a.D) + ulong(d)]);
}

// Grid: (ceil(n4 / 256), 1, 1) when (n & 3) == 0 else (ceil(n / 256), 1, 1), Block: (256, 1, 1)
struct MetalF32ToBf16Args {
  device const float* src;
  device ushort*      dst;
  ulong               n;
};

kernel void k_metal_f32_to_bf16(
    constant MetalF32ToBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if ((a.n & 3ul) == 0ul) {
    const ulong i4 = ulong(tgid.x) * 256ul + ulong(tid);
    if (i4 < (a.n >> 2ul)) {
      const float4 v = ((device const float4*)a.src)[i4];
      ((device uint2*)a.dst)[i4] = uint2(pack_bf16_pair(v.x, v.y), pack_bf16_pair(v.z, v.w));
    }
    return;
  }
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) a.dst[i] = f32_to_bf16(a.src[i]);
}

// Grid: (ceil(n / 256), 1, 1) (or ceil((n/4)/256) if caller launches vec4; safe for both via n check)
// Note: launch with ceil(n / 256) threads or ceil((n/4)/256) when (n&3)==0; matches k_engine_copy_f32.
struct MetalCopyF32Args {
  device const float* src;
  device float*       dst;
  ulong               n;
};

kernel void k_metal_copy_f32(
    constant MetalCopyF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if ((a.n & 3ul) == 0ul &&
      ((ulong(a.src) & 15ul) == 0ul) &&
      ((ulong(a.dst) & 15ul) == 0ul)) {
    const ulong i4 = ulong(tgid.x) * 256ul + ulong(tid);
    if (i4 < (a.n >> 2ul)) {
      ((device float4*)a.dst)[i4] = ((device const float4*)a.src)[i4];
    }
    return;
  }
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) a.dst[i] = a.src[i];
}

// Deterministic FP32 row-wise argmax over [0, vocab_unpadded) with smallest-ID tie-break.
// Grid: (n_rows, 1, 1), Block: (256, 1, 1) (8 SIMD32 groups).
struct MetalRowArgmaxF32Args {
  device const float* logits;
  device int*         argmax_out;
  int                 n_rows;
  int                 row_stride;
  int                 vocab_unpadded;
};

kernel void k_metal_row_argmax_f32(
    constant MetalRowArgmaxF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.n_rows) return;
  device const float* src = a.logits + ulong(row) * ulong(a.row_stride);

  const int wave = int(tid >> 5u);
  const int lane = int(tid & 31u);
  const int v_unpad = a.vocab_unpadded;

  float best_v = 0.0f;
  int best_i = v_unpad;

  // Bit-level finite check so Metal fast-math (-ffinite-math-only) never drops NaN/Inf guards.
  if ((ulong(src) & 15ul) == 0ul) {
    const int n4 = v_unpad >> 2;
    device const float4* src4 = (device const float4*)src;
    for (int i4 = int(tid); i4 < n4; i4 += 256) {
      const float4 v = src4[i4];
      const int base = i4 << 2;
      if ((as_type<uint>(v.x) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || v.x > best_v || (v.x == best_v && base < best_i))) {
        best_v = v.x;
        best_i = base;
      }
      if ((as_type<uint>(v.y) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || v.y > best_v || (v.y == best_v && (base + 1) < best_i))) {
        best_v = v.y;
        best_i = base + 1;
      }
      if ((as_type<uint>(v.z) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || v.z > best_v || (v.z == best_v && (base + 2) < best_i))) {
        best_v = v.z;
        best_i = base + 2;
      }
      if ((as_type<uint>(v.w) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || v.w > best_v || (v.w == best_v && (base + 3) < best_i))) {
        best_v = v.w;
        best_i = base + 3;
      }
    }
    for (int i = (n4 << 2) + int(tid); i < v_unpad; i += 256) {
      const float val = src[i];
      if ((as_type<uint>(val) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || val > best_v || (val == best_v && i < best_i))) {
        best_v = val;
        best_i = i;
      }
    }
  } else {
    for (int i = int(tid); i < v_unpad; i += 256) {
      const float val = src[i];
      if ((as_type<uint>(val) & 0x7fffffffu) < 0x7f800000u &&
          (best_i == v_unpad || val > best_v || (val == best_v && i < best_i))) {
        best_v = val;
        best_i = i;
      }
    }
  }

  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_xor(best_v, off);
    const int oi = simd_shuffle_xor(best_i, off);
    if (oi < v_unpad && (best_i == v_unpad || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  threadgroup float s_v[8];
  threadgroup int s_i[8];
  if (lane == 0) {
    s_v[wave] = best_v;
    s_i[wave] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float gv = 0.0f;
    int gi = v_unpad;
    for (int w = 0; w < 8; ++w) {
      const float wv = s_v[w];
      const int wi = s_i[w];
      if (wi < v_unpad && (gi == v_unpad || wv > gv || (wv == gv && wi < gi))) {
        gv = wv;
        gi = wi;
      }
    }
    a.argmax_out[row] = (gi < v_unpad) ? gi : 0;
  }
}

struct MetalCopyU16Args {
  device const ushort* src;
  device ushort*       dst;
  ulong                n;
};

kernel void k_metal_copy_u16(
    constant MetalCopyU16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if ((a.n & 7ul) == 0ul &&
      ((ulong(a.src) & 15ul) == 0ul) &&
      ((ulong(a.dst) & 15ul) == 0ul)) {
    const ulong i8 = ulong(tgid.x) * 256ul + ulong(tid);
    if (i8 < (a.n >> 3ul)) {
      ((device uint4*)a.dst)[i8] = ((device const uint4*)a.src)[i8];
    }
    return;
  }
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) a.dst[i] = a.src[i];
}

struct MetalZeroF32Args {
  device float* dst;
  ulong         n;
};

kernel void k_metal_zero_f32(
    constant MetalZeroF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if ((a.n & 3ul) == 0ul && ((ulong(a.dst) & 15ul) == 0ul)) {
    const ulong i4 = ulong(tgid.x) * 256ul + ulong(tid);
    if (i4 < (a.n >> 2ul)) {
      ((device float4*)a.dst)[i4] = float4(0.0f);
    }
    return;
  }
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) a.dst[i] = 0.0f;
}

// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
struct MetalAddF32Args {
  device float*       dst;
  device const float* src;
  ulong               n;
};

kernel void k_metal_add_f32(
    constant MetalAddF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) a.dst[i] += a.src[i];
}

// Grid: (ceil((n_elems / 4) / 256), 1, 1), Block: (256, 1, 1)
struct MetalSplitKReduce4Args {
  device const float* part;
  device float*       dst;
  int                 n_elems;
};

kernel void k_metal_splitk_reduce4_f32(
    constant MetalSplitKReduce4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int n4 = a.n_elems >> 2;
  const int i4 = int(tgid.x) * 256 + int(tid);
  if (i4 < n4) {
    device const float4* p4 = (device const float4*)a.part;
    ((device float4*)a.dst)[i4] = p4[i4] + p4[n4 + i4] + p4[2 * n4 + i4] + p4[3 * n4 + i4];
  }
}

// Grid: (ceil(D/8 / 256) when (D&7)==0 && top_k<=32 else ceil(D/256), M, 1), Block: (256, 1, 1)
struct MetalScatterXBf16Args {
  device const ushort* X_bf16;
  device const int*    slot_to_bucket;
  device ushort*       X_bucket;
  int                  M;
  int                  D;
  int                  top_k;
};

kernel void k_metal_scatter_x_bf16(
    constant MetalScatterXBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  if (m >= a.M) return;
  threadgroup int s_dst[32];
  if (int(tid) < a.top_k && tid < 32u) {
    s_dst[tid] = a.slot_to_bucket[m * a.top_k + int(tid)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((a.D & 7) == 0 && a.top_k <= 32) {
    const int d8 = int(tgid.x) * 256 + int(tid);
    const int D8 = a.D >> 3;
    if (d8 >= D8) return;
    const uint4 xv = ((device const uint4*)(a.X_bf16 + ulong(m) * ulong(a.D)))[d8];
    if (a.top_k == 8) {
      for (int k = 0; k < 8; ++k) {
        ((device uint4*)(a.X_bucket + ulong(s_dst[k]) * ulong(a.D)))[d8] = xv;
      }
    } else {
      for (int k = 0; k < a.top_k; ++k) {
        ((device uint4*)(a.X_bucket + ulong(s_dst[k]) * ulong(a.D)))[d8] = xv;
      }
    }
    return;
  }
  const int d = int(tgid.x) * 256 + int(tid);
  if (d >= a.D) return;
  const ushort xv = a.X_bf16[ulong(m) * ulong(a.D) + ulong(d)];
  for (int k = 0; k < a.top_k; ++k) {
    const int dst = (k < 32) ? s_dst[k] : a.slot_to_bucket[m * a.top_k + k];
    a.X_bucket[ulong(dst) * ulong(a.D) + ulong(d)] = xv;
  }
}

// Grid: (ceil(M * inter / 256), 1, 1), Block: (256, 1, 1)
struct MetalSwigluSplitF32Args {
  device const float* gu;
  device float*       out;
  int                 M;
  int                 inter;
};

kernel void k_metal_swiglu_split_f32(
    constant MetalSwigluSplitF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  const ulong tot = ulong(a.M) * ulong(a.inter);
  if (idx >= tot) return;
  const ulong row = idx / ulong(a.inter);
  const ulong col = idx - row * ulong(a.inter);
  const float g = a.gu[row * ulong(2 * a.inter) + col];
  const float u = a.gu[row * ulong(2 * a.inter) + ulong(a.inter) + col];
  a.out[idx] = (g / (1.0f + exp(-g))) * u;
}

// Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1)
struct MetalBroadcastSinkArgs {
  device const float* sink_head;
  device float*       sink_all;
  int                 M;
  int                 H;
};

kernel void k_metal_broadcast_sink_f32(
    constant MetalBroadcastSinkArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int h = int(tgid.x) * 256 + int(tid);
  if (m < a.M && h < a.H) {
    a.sink_all[ulong(m) * ulong(a.H) + ulong(h)] = a.sink_head[h];
  }
}

// ---------------------------------------------------------------------------
// 2. RMSNorm, Final Gather RMSNorm, AttnRes, & Rank-64 MessageGate
// ---------------------------------------------------------------------------

// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// Matches k_rmsnorm_f32 (supports optional out_f32 and/or out_bf16).
struct MetalRmsNormF32Args {
  device const float* x;
  device const float* weight;
  device float*       out;
  int                 n_rows;
  int                 dim;
  float               eps;
  device ushort*      out_bf16;
};

kernel void k_metal_rmsnorm_f32(
    constant MetalRmsNormF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.n_rows) return;
  threadgroup float smem[8];
  const ulong row_off = ulong(row) * ulong(a.dim);
  device const float* xr = a.x + row_off;
  device float* yr = a.out ? (a.out + row_off) : nullptr;
  device ushort* ybf = a.out_bf16 ? (a.out_bf16 + row_off) : nullptr;
  const bool vec4 = ((a.dim & 3) == 0);

  float local_sq = 0.0f;
  if (vec4 && a.dim <= 5120) {
    const int d4 = a.dim >> 2;
    device const float4* x4 = (device const float4*)xr;
    float4 cv[5];
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        local_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_sq))));
      }
    }
    const float total_sq = metal_tg_sum256(local_sq, smem, lane, sg);
    const float inv_rms = rsqrt(total_sq / float(a.dim) + a.eps);
    device const float4* w4 = a.weight ? (device const float4*)a.weight : nullptr;
    device float4* y4 = yr ? (device float4*)yr : nullptr;
    device uint2* ybf2 = ybf ? (device uint2*)ybf : nullptr;
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 v = cv[k];
        const float4 w = w4 ? w4[j] : float4(1.0f);
        const float4 res = v * inv_rms * w;
        if (ybf2) {
          ybf2[j] = uint2(pack_bf16_pair(res.x, res.y), pack_bf16_pair(res.z, res.w));
        }
        if (y4) y4[j] = res;
      }
    }
    return;
  }

  if (vec4) {
    const int d4 = a.dim >> 2;
    device const float4* x4 = (device const float4*)xr;
    for (int j = int(tid); j < d4; j += 256) {
      const float4 v = x4[j];
      local_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_sq))));
    }
  } else {
    for (int j = int(tid); j < a.dim; j += 256) {
      const float v = xr[j];
      local_sq = fma(v, v, local_sq);
    }
  }
  const float total_sq = metal_tg_sum256(local_sq, smem, lane, sg);
  const float inv_rms = rsqrt(total_sq / float(a.dim) + a.eps);

  if (vec4) {
    const int d4 = a.dim >> 2;
    device const float4* x4 = (device const float4*)xr;
    device const float4* w4 = a.weight ? (device const float4*)a.weight : nullptr;
    device float4* y4 = yr ? (device float4*)yr : nullptr;
    device uint2* ybf2 = ybf ? (device uint2*)ybf : nullptr;
    for (int j = int(tid); j < d4; j += 256) {
      const float4 v = x4[j];
      const float4 w = w4 ? w4[j] : float4(1.0f);
      const float4 res = v * inv_rms * w;
      if (ybf2) {
        ybf2[j] = uint2(pack_bf16_pair(res.x, res.y), pack_bf16_pair(res.z, res.w));
      }
      if (y4) y4[j] = res;
    }
  } else {
    for (int j = int(tid); j < a.dim; j += 256) {
      const float w = a.weight ? a.weight[j] : 1.0f;
      const float res = xr[j] * inv_rms * w;
      if (ybf) ybf[j] = f32_to_bf16(res);
      if (yr) yr[j] = res;
    }
  }
}

// Dual F32 + BF16 RMSNorm entry point (same ABI as k_metal_rmsnorm_f32 for explicit BF16 output).
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
kernel void k_metal_rmsnorm_f32_bf16(
    constant MetalRmsNormF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.n_rows) return;
  threadgroup float smem[8];
  const ulong row_off = ulong(row) * ulong(a.dim);
  device const float* xr = a.x + row_off;
  device float* yr = a.out ? (a.out + row_off) : nullptr;
  device ushort* ybf = a.out_bf16 ? (a.out_bf16 + row_off) : nullptr;

  float local_sq = 0.0f;
  if ((a.dim & 3) == 0 && a.dim <= 5120) {
    const int d4 = a.dim >> 2;
    device const float4* x4 = (device const float4*)xr;
    float4 cv[5];
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        local_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_sq))));
      }
    }
    const float total_sq = metal_tg_sum256(local_sq, smem, lane, sg);
    const float inv_rms = rsqrt(total_sq / float(a.dim) + a.eps);
    device const float4* w4 = a.weight ? (device const float4*)a.weight : nullptr;
    device float4* y4 = yr ? (device float4*)yr : nullptr;
    device uint2* ybf2 = ybf ? (device uint2*)ybf : nullptr;
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 res = cv[k] * inv_rms * (w4 ? w4[j] : float4(1.0f));
        if (ybf2) ybf2[j] = uint2(pack_bf16_pair(res.x, res.y), pack_bf16_pair(res.z, res.w));
        if (y4) y4[j] = res;
      }
    }
    return;
  }
  for (int j = int(tid); j < a.dim; j += 256) {
    const float v = xr[j];
    local_sq = fma(v, v, local_sq);
  }
  const float total_sq = metal_tg_sum256(local_sq, smem, lane, sg);
  const float inv_rms = rsqrt(total_sq / float(a.dim) + a.eps);
  for (int j = int(tid); j < a.dim; j += 256) {
    const float w = a.weight ? a.weight[j] : 1.0f;
    const float res = xr[j] * inv_rms * w;
    if (ybf) ybf[j] = f32_to_bf16(res);
    if (yr) yr[j] = res;
  }
}

// Grid: (M, 1, 1), Block: (256, 1, 1)
struct MetalUnitRmsNormF32Args {
  device const float* src;
  device float*       dst;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_metal_unit_rmsnorm_f32(
    constant MetalUnitRmsNormF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  threadgroup float smem[8];
  const ulong row_off = ulong(m) * ulong(a.D);
  device const float* xr = a.src + row_off;
  device float* yr = a.dst + row_off;

  float ss = 0.0f;
  if ((a.D & 3) == 0 && a.D <= 5120) {
    const int d4 = a.D >> 2;
    device const float4* x4 = (device const float4*)xr;
    float4 cv[5];
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
      }
    }
    const float inv = rsqrt(metal_tg_sum256(ss, smem, lane, sg) / float(a.D) + a.eps);
    device float4* y4 = (device float4*)yr;
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) y4[j] = cv[k] * inv;
    }
    return;
  }
  for (int j = int(tid); j < a.D; j += 256) ss = fma(xr[j], xr[j], ss);
  const float inv = rsqrt(metal_tg_sum256(ss, smem, lane, sg) / float(a.D) + a.eps);
  for (int j = int(tid); j < a.D; j += 256) yr[j] = xr[j] * inv;
}

// Grid: (M, 1, 1), Block: (256, 1, 1)
struct MetalUnitRmsNormBf16Args {
  device const float* src;
  device ushort*      dst;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_metal_unit_rmsnorm_bf16(
    constant MetalUnitRmsNormBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  threadgroup float smem[8];
  const ulong row_off = ulong(m) * ulong(a.D);
  device const float* xr = a.src + row_off;
  device ushort* ybf = a.dst + row_off;

  float ss = 0.0f;
  if ((a.D & 3) == 0 && a.D <= 5120) {
    const int d4 = a.D >> 2;
    device const float4* x4 = (device const float4*)xr;
    float4 cv[5];
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
      }
    }
    const float inv = rsqrt(metal_tg_sum256(ss, smem, lane, sg) / float(a.D) + a.eps);
    device uint2* ybf2 = (device uint2*)ybf;
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < d4) {
        const float4 r = cv[k] * inv;
        ybf2[j] = uint2(pack_bf16_pair(r.x, r.y), pack_bf16_pair(r.z, r.w));
      }
    }
    return;
  }
  for (int j = int(tid); j < a.D; j += 256) ss = fma(xr[j], xr[j], ss);
  const float inv = rsqrt(metal_tg_sum256(ss, smem, lane, sg) / float(a.D) + a.eps);
  for (int j = int(tid); j < a.D; j += 256) ybf[j] = f32_to_bf16(xr[j] * inv);
}

// Grid: (n_logit_rows, 1, 1), Block: (256, 1, 1)
struct MetalFinalRmsNormGatherArgs {
  device const float* hidden_all;
  device const int*   want_logits_rows;
  device const float* output_norm_w;
  device float*       norm_out;
  int                 n_logit_rows;
  int                 hidden;
  float               eps;
};

kernel void k_metal_final_rmsnorm_gather_f32(
    constant MetalFinalRmsNormGatherArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int out_i = int(tgid.x);
  if (out_i >= a.n_logit_rows) return;
  threadgroup float smem[8];
  const int src_row = a.want_logits_rows[out_i];
  device const float* hr = a.hidden_all + ulong(src_row) * ulong(a.hidden);
  device float* yr = a.norm_out + ulong(out_i) * ulong(a.hidden);

  float sq = 0.0f;
  if ((a.hidden & 3) == 0 && a.hidden <= 5120) {
    const int h4 = a.hidden >> 2;
    device const float4* h4p = (device const float4*)hr;
    device const float4* w4p = a.output_norm_w ? (device const float4*)a.output_norm_w : nullptr;
    device float4* y4p = (device float4*)yr;
    float4 cv[5];
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < h4) {
        const float4 v = h4p[j];
        cv[k] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
      }
    }
    const float inv = rsqrt(metal_tg_sum256(sq, smem, lane, sg) / float(a.hidden) + a.eps);
    for (int k = 0; k < 5; ++k) {
      const int j = int(tid) + k * 256;
      if (j < h4) {
        const float4 w = w4p ? w4p[j] : float4(1.0f);
        y4p[j] = cv[k] * inv * w;
      }
    }
    return;
  }
  for (int j = int(tid); j < a.hidden; j += 256) sq = fma(hr[j], hr[j], sq);
  const float inv = rsqrt(metal_tg_sum256(sq, smem, lane, sg) / float(a.hidden) + a.eps);
  for (int j = int(tid); j < a.hidden; j += 256) {
    const float w = a.output_norm_w ? a.output_norm_w[j] : 1.0f;
    yr[j] = hr[j] * inv * w;
  }
}

// Fused unit-RMSNorm(cur_hidden) + Block-AttnRes(NQ=1) + weighted RMSNorm -> out_f32 / out_bf16.
// Supports both FP32 completed blocks (blocks_are_bf16 == 0) and BF16 completed blocks (blocks_are_bf16 != 0).
// Grid: (M, 1, 1), Block: (256, 1, 1)
struct MetalAttnResRmsNormArgs {
  MetalEnginePtrs16   completed_blocks;
  int                 n_blocks;
  device const float* cur_hidden;
  device const float* query;
  device const float* norm_w;
  device float*       out_f32;
  device ushort*      out_bf16;
  int                 M;
  int                 D;
  float               eps;
  int                 blocks_are_bf16;
};

kernel void k_metal_attnres_rmsnorm_f32(
    constant MetalAttnResRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.n_blocks <= 0 || a.n_blocks > 15 || (a.D & 3) != 0 || a.D > 5120) return;

  threadgroup float smem[15][8];
  threadgroup float smem_ss[8];
  threadgroup float logits[16];
  threadgroup float s_inv[1];

  const int d4 = a.D >> 2;
  const ulong row_off = ulong(m) * ulong(a.D);
  const float scale = rsqrt(float(a.D));
  device const float4* q4 = (device const float4*)a.query;
  device const float4* cur4 = (device const float4*)(a.cur_hidden + row_off);

  float4 h_reg[5];
  float4 q_reg[5];
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
  for (int k = 0; k < 5; ++k) {
    const int j = int(tid) + k * 256;
    if (j < d4) {
      const float4 hv = cur4[j];
      const float4 qv = q4[j];
      h_reg[k] = hv;
      q_reg[k] = qv;
      cur_ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, cur_ss))));
      cur_dot = fma(hv.x, qv.x, fma(hv.y, qv.y, fma(hv.z, qv.z, fma(hv.w, qv.w, cur_dot))));
    }
  }
  cur_ss = simd_sum(cur_ss);
  cur_dot = simd_sum(cur_dot);
  if (lane == 0u) {
    smem_ss[sg] = cur_ss;
    smem[0][sg] = cur_dot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot_ss = simd_sum((lane < 8u) ? smem_ss[lane] : 0.0f);
    const float tot_dot = simd_sum((lane < 8u) ? smem[0][lane] : 0.0f);
    if (lane == 0u) {
      const float ci = rsqrt(tot_ss / float(a.D) + a.eps);
      s_inv[0] = ci;
      logits[a.n_blocks] = tot_dot * ci * scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float cur_inv = s_inv[0];

  for (int s = 0; s < a.n_blocks; ++s) {
    float dot = 0.0f;
    if (a.blocks_are_bf16 != 0) {
      device const uint2* xs2 =
          (device const uint2*)(((device const ushort*)a.completed_blocks.p[s]) + row_off);
      for (int k = 0; k < 5; ++k) {
        const int j = int(tid) + k * 256;
        if (j < d4) {
          const uint2 u = xs2[j];
          const float4 bv = float4(
              bf16_to_f32(ushort(u.x & 0xffffu)), bf16_to_f32(ushort(u.x >> 16u)),
              bf16_to_f32(ushort(u.y & 0xffffu)), bf16_to_f32(ushort(u.y >> 16u)));
          const float4 qv = q_reg[k];
          dot = fma(bv.x, qv.x, fma(bv.y, qv.y, fma(bv.z, qv.z, fma(bv.w, qv.w, dot))));
        }
      }
    } else {
      device const float4* xs4 = (device const float4*)(a.completed_blocks.p[s] + row_off);
      for (int k = 0; k < 5; ++k) {
        const int j = int(tid) + k * 256;
        if (j < d4) {
          const float4 bv = xs4[j];
          const float4 qv = q_reg[k];
          dot = fma(bv.x, qv.x, fma(bv.y, qv.y, fma(bv.z, qv.z, fma(bv.w, qv.w, dot))));
        }
      }
    }
    dot = simd_sum(dot);
    if (lane == 0u) smem[s][sg] = dot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    for (int s = 0; s < a.n_blocks; ++s) {
      const float tot = simd_sum((lane < 8u) ? smem[s][lane] : 0.0f);
      if (lane == 0u) logits[s] = tot * scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_src = a.n_blocks + 1;
  if (tid == 0u) {
    float mx = logits[0];
    for (int s = 1; s < n_src; ++s) mx = fmax(mx, logits[s]);
    float sum = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      logits[s] = exp(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float w_cur = logits[a.n_blocks] * cur_inv;
  float4 acc[5];
  float rms_ss = 0.0f;
  for (int k = 0; k < 5; ++k) {
    const int j = int(tid) + k * 256;
    if (j < d4) {
      float4 v = h_reg[k] * w_cur;
      for (int s = 0; s < a.n_blocks; ++s) {
        const float ws = logits[s];
        if (a.blocks_are_bf16 != 0) {
          const uint2 u = ((device const uint2*)(((device const ushort*)a.completed_blocks.p[s]) + row_off))[j];
          v.x = fma(ws, bf16_to_f32(ushort(u.x & 0xffffu)), v.x);
          v.y = fma(ws, bf16_to_f32(ushort(u.x >> 16u)), v.y);
          v.z = fma(ws, bf16_to_f32(ushort(u.y & 0xffffu)), v.z);
          v.w = fma(ws, bf16_to_f32(ushort(u.y >> 16u)), v.w);
        } else {
          const float4 bs = ((device const float4*)(a.completed_blocks.p[s] + row_off))[j];
          v = fma(float4(ws), bs, v);
        }
      }
      acc[k] = v;
      rms_ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, rms_ss))));
    }
  }
  const float tot_rms = metal_tg_sum256(rms_ss, smem_ss, lane, sg);
  const float inv_rms = rsqrt(tot_rms / float(a.D) + a.eps);

  device const float4* nw4 = a.norm_w ? (device const float4*)a.norm_w : nullptr;
  device float4* y4 = a.out_f32 ? (device float4*)(a.out_f32 + row_off) : nullptr;
  device uint2* ybf2 = a.out_bf16 ? (device uint2*)(a.out_bf16 + row_off) : nullptr;
  for (int k = 0; k < 5; ++k) {
    const int j = int(tid) + k * 256;
    if (j < d4) {
      const float4 w = nw4 ? nw4[j] : float4(1.0f);
      const float4 res = acc[k] * inv_rms * w;
      if (ybf2) ybf2[j] = uint2(pack_bf16_pair(res.x, res.y), pack_bf16_pair(res.z, res.w));
      if (y4) y4[j] = res;
    }
  }
}

// General Block-AttnRes depth mix (NQ in 1..4, optional cur_hidden fused unit-RMSNorm,
// optional BF16 source blocks, optional BF16 output, optional gather_rows).
// Grid: (n_out_rows, 1, 1), Block: (256, 1, 1)
struct MetalAttnResDepthMixArgs {
  MetalEnginePtrs16   sources;
  int                 n_blocks;       // completed blocks (or total sources if cur_hidden == nullptr)
  device const float* cur_hidden;     // optional: if non-null, appended as unit-RMSNormed source
  device const float* queries;        // [nq, D]
  device float*       out;            // [nq, M, D] (or ushort* when out_bf16 != 0)
  device const int*   gather_rows;    // optional [n_out_rows]
  int                 M;
  int                 D;
  int                 nq;             // 1..4
  float               eps;
  int                 src_bf16;
  int                 out_bf16;
};

kernel void k_metal_attnres_depth_mix_f32(
    constant MetalAttnResDepthMixArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = a.gather_rows ? a.gather_rows[int(tgid.x)] : int(tgid.x);
  if (m < 0 || m >= a.M || a.n_blocks <= 0 || a.n_blocks > 16 || a.nq <= 0 || a.nq > 4) return;
  const bool has_cur = (a.cur_hidden != nullptr);
  const int n_src = a.n_blocks + (has_cur ? 1 : 0);
  if (n_src > 16) return;

  threadgroup float smem[4][8];
  threadgroup float smem_ss[8];
  threadgroup float logits[4][16];
  threadgroup float s_cur_inv;

  const ulong row_off = ulong(m) * ulong(a.D);
  const float scale = rsqrt(float(a.D));
  const int d4 = a.D >> 2;
  const bool vec4 = ((a.D & 3) == 0);

  if (has_cur) {
    float cur_ss = 0.0f;
    float cur_dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (vec4) {
      device const float4* cur4 = (device const float4*)(a.cur_hidden + row_off);
      for (int j = int(tid); j < d4; j += 256) {
        const float4 hv = cur4[j];
        cur_ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, cur_ss))));
        for (int qi = 0; qi < a.nq; ++qi) {
          const float4 qv = ((device const float4*)(a.queries + ulong(qi) * ulong(a.D)))[j];
          cur_dot[qi] = fma(hv.x, qv.x, fma(hv.y, qv.y, fma(hv.z, qv.z, fma(hv.w, qv.w, cur_dot[qi]))));
        }
      }
    } else {
      device const float* cur = a.cur_hidden + row_off;
      for (int j = int(tid); j < a.D; j += 256) {
        const float hv = cur[j];
        cur_ss = fma(hv, hv, cur_ss);
        for (int qi = 0; qi < a.nq; ++qi) {
          cur_dot[qi] = fma(hv, a.queries[ulong(qi) * ulong(a.D) + ulong(j)], cur_dot[qi]);
        }
      }
    }
    const float tot_ss = metal_tg_sum256(cur_ss, smem_ss, lane, sg);
    if (tid == 0u) s_cur_inv = rsqrt(tot_ss / float(a.D) + a.eps);
    for (int qi = 0; qi < a.nq; ++qi) {
      const float wd = simd_sum(cur_dot[qi]);
      if (lane == 0u) smem[qi][sg] = wd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (int qi = 0; qi < a.nq; ++qi) {
        const float tot = simd_sum((lane < 8u) ? smem[qi][lane] : 0.0f);
        if (lane == 0u) logits[qi][a.n_blocks] = tot * s_cur_inv * scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int s = 0; s < a.n_blocks; ++s) {
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (vec4 && a.src_bf16 != 0) {
      device const uint2* xs2 =
          (device const uint2*)(((device const ushort*)a.sources.p[s]) + row_off);
      for (int j = int(tid); j < d4; j += 256) {
        const uint2 u = xs2[j];
        const float4 bv = float4(
            bf16_to_f32(ushort(u.x & 0xffffu)), bf16_to_f32(ushort(u.x >> 16u)),
            bf16_to_f32(ushort(u.y & 0xffffu)), bf16_to_f32(ushort(u.y >> 16u)));
        for (int qi = 0; qi < a.nq; ++qi) {
          const float4 qv = ((device const float4*)(a.queries + ulong(qi) * ulong(a.D)))[j];
          dot[qi] = fma(bv.x, qv.x, fma(bv.y, qv.y, fma(bv.z, qv.z, fma(bv.w, qv.w, dot[qi]))));
        }
      }
    } else if (vec4) {
      device const float4* xs4 = (device const float4*)(a.sources.p[s] + row_off);
      for (int j = int(tid); j < d4; j += 256) {
        const float4 bv = xs4[j];
        for (int qi = 0; qi < a.nq; ++qi) {
          const float4 qv = ((device const float4*)(a.queries + ulong(qi) * ulong(a.D)))[j];
          dot[qi] = fma(bv.x, qv.x, fma(bv.y, qv.y, fma(bv.z, qv.z, fma(bv.w, qv.w, dot[qi]))));
        }
      }
    } else {
      for (int j = int(tid); j < a.D; j += 256) {
        const float bv = a.src_bf16 ? bf16_to_f32(((device const ushort*)a.sources.p[s])[row_off + ulong(j)])
                                    : a.sources.p[s][row_off + ulong(j)];
        for (int qi = 0; qi < a.nq; ++qi) {
          dot[qi] = fma(bv, a.queries[ulong(qi) * ulong(a.D) + ulong(j)], dot[qi]);
        }
      }
    }
    for (int qi = 0; qi < a.nq; ++qi) {
      const float wd = simd_sum(dot[qi]);
      if (lane == 0u) smem[qi][sg] = wd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (int qi = 0; qi < a.nq; ++qi) {
        const float tot = simd_sum((lane < 8u) ? smem[qi][lane] : 0.0f);
        if (lane == 0u) logits[qi][s] = tot * scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < a.nq) {
    float mx = logits[tid][0];
    for (int s = 1; s < n_src; ++s) mx = fmax(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      logits[tid][s] = exp(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float cur_inv = has_cur ? s_cur_inv : 0.0f;
  if (vec4) {
    for (int j = int(tid); j < d4; j += 256) {
      float4 acc[4];
      if (has_cur) {
        const float4 hv = ((device const float4*)(a.cur_hidden + row_off))[j];
        for (int qi = 0; qi < a.nq; ++qi) acc[qi] = hv * (logits[qi][a.n_blocks] * cur_inv);
      } else {
        for (int qi = 0; qi < a.nq; ++qi) acc[qi] = float4(0.0f);
      }
      for (int s = 0; s < a.n_blocks; ++s) {
        float4 bv;
        if (a.src_bf16 != 0) {
          const uint2 u = ((device const uint2*)(((device const ushort*)a.sources.p[s]) + row_off))[j];
          bv = float4(
              bf16_to_f32(ushort(u.x & 0xffffu)), bf16_to_f32(ushort(u.x >> 16u)),
              bf16_to_f32(ushort(u.y & 0xffffu)), bf16_to_f32(ushort(u.y >> 16u)));
        } else {
          bv = ((device const float4*)(a.sources.p[s] + row_off))[j];
        }
        for (int qi = 0; qi < a.nq; ++qi) acc[qi] = fma(float4(logits[qi][s]), bv, acc[qi]);
      }
      for (int qi = 0; qi < a.nq; ++qi) {
        const ulong out_off = (ulong(qi) * ulong(a.M) + ulong(m)) * ulong(a.D);
        if (a.out_bf16 != 0) {
          device uint2* ybf2 = (device uint2*)(((device ushort*)a.out) + out_off);
          ybf2[j] = uint2(pack_bf16_pair(acc[qi].x, acc[qi].y), pack_bf16_pair(acc[qi].z, acc[qi].w));
        } else {
          ((device float4*)(a.out + out_off))[j] = acc[qi];
        }
      }
    }
  } else {
    for (int j = int(tid); j < a.D; j += 256) {
      float acc[4];
      for (int qi = 0; qi < a.nq; ++qi) {
        acc[qi] = has_cur ? (a.cur_hidden[row_off + ulong(j)] * logits[qi][a.n_blocks] * cur_inv) : 0.0f;
      }
      for (int s = 0; s < a.n_blocks; ++s) {
        const float bv = a.src_bf16 ? bf16_to_f32(((device const ushort*)a.sources.p[s])[row_off + ulong(j)])
                                    : a.sources.p[s][row_off + ulong(j)];
        for (int qi = 0; qi < a.nq; ++qi) acc[qi] = fma(logits[qi][s], bv, acc[qi]);
      }
      for (int qi = 0; qi < a.nq; ++qi) {
        const ulong out_off = (ulong(qi) * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(j);
        if (a.out_bf16 != 0) {
          ((device ushort*)a.out)[out_off] = f32_to_bf16(acc[qi]);
        } else {
          a.out[out_off] = acc[qi];
        }
      }
    }
  }
}

// Rank-64 MessageGate norms: inv_out[m, 0..1] = (inv_h, inv_m).
// Grid: (M, 1, 1), Block: (256, 1, 1)
struct MetalMsgGateNormsArgs {
  device const float* h_cur;
  device const float* h_msg;
  device float*       inv_out;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_metal_msggate_norms_f32(
    constant MetalMsgGateNormsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  threadgroup float smem[8];
  const ulong off = ulong(m) * ulong(a.D);
  device const float4* hc4 = (device const float4*)(a.h_cur + off);
  device const float4* hm4 = (device const float4*)(a.h_msg + off);
  const int d4 = a.D >> 2;
  float ssh = 0.0f, ssm = 0.0f;
  for (int j = int(tid); j < d4; j += 256) {
    const float4 ah = hc4[j];
    const float4 am = hm4[j];
    ssh = fma(ah.x, ah.x, fma(ah.y, ah.y, fma(ah.z, ah.z, fma(ah.w, ah.w, ssh))));
    ssm = fma(am.x, am.x, fma(am.y, am.y, fma(am.z, am.z, fma(am.w, am.w, ssm))));
  }
  const float th = metal_tg_sum256(ssh, smem, lane, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tm = metal_tg_sum256(ssm, smem, lane, sg);
  if (tid == 0u) {
    a.inv_out[ulong(m) * 2ul + 0ul] = rsqrt(th / float(a.D) + a.eps);
    a.inv_out[ulong(m) * 2ul + 1ul] = rsqrt(tm / float(a.D) + a.eps);
  }
}

// Rank-64 MessageGate Down-Proj (BF16 weights [rank, 2*D]): z_out[m, k].
// Grid: (rank, M, 1), Block: (128, 1, 1)
struct MetalMsgGateDownBf16Args {
  device const float*  h_cur;
  device const float*  h_msg;
  device const float*  inv_in;
  device const ushort* w_down_bf16;
  device float*        z_out;
  int                  M;
  int                  D;
  int                  rank;
};

kernel void k_metal_msggate_down_bf16(
    constant MetalMsgGateDownBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int k = int(tgid.x);
  const int m = int(tgid.y);
  if (k >= a.rank || m >= a.M) return;

  const float ih = a.inv_in[ulong(m) * 2ul + 0ul];
  const float im = a.inv_in[ulong(m) * 2ul + 1ul];
  device const float* hc = a.h_cur + ulong(m) * ulong(a.D);
  device const float* hm = a.h_msg + ulong(m) * ulong(a.D);
  device const uint4* wdh4 = (device const uint4*)(a.w_down_bf16 + ulong(k) * ulong(2 * a.D));
  device const uint4* wdm4 = (device const uint4*)(a.w_down_bf16 + ulong(k) * ulong(2 * a.D) + ulong(a.D));
  const int d8 = a.D >> 3;

  float acc_h = 0.0f, acc_m = 0.0f;
  for (int i8 = int(tid); i8 < d8; i8 += 128) {
    const int col = i8 << 3;
    const uint4 wh = wdh4[i8];
    const uint4 wm = wdm4[i8];
    const float4 ch0 = *((device const float4*)(hc + col));
    const float4 ch1 = *((device const float4*)(hc + col + 4));
    const float4 cm0 = *((device const float4*)(hm + col));
    const float4 cm1 = *((device const float4*)(hm + col + 4));
    acc_h = fma(bf16_to_f32(ushort(wh.x & 0xffffu)), ch0.x, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.x >> 16u)),    ch0.y, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.y & 0xffffu)), ch0.z, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.y >> 16u)),    ch0.w, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.z & 0xffffu)), ch1.x, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.z >> 16u)),    ch1.y, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.w & 0xffffu)), ch1.z, acc_h);
    acc_h = fma(bf16_to_f32(ushort(wh.w >> 16u)),    ch1.w, acc_h);
    acc_m = fma(bf16_to_f32(ushort(wm.x & 0xffffu)), cm0.x, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.x >> 16u)),    cm0.y, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.y & 0xffffu)), cm0.z, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.y >> 16u)),    cm0.w, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.z & 0xffffu)), cm1.x, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.z >> 16u)),    cm1.y, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.w & 0xffffu)), cm1.z, acc_m);
    acc_m = fma(bf16_to_f32(ushort(wm.w >> 16u)),    cm1.w, acc_m);
  }
  threadgroup float s_red[4];
  const float wsum = simd_sum(acc_h * ih + acc_m * im);
  if (lane == 0u) s_red[sg] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.z_out[ulong(m) * ulong(a.rank) + ulong(k)] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
  }
}

// Rank-64 MessageGate Apply (BF16 weights [D, rank]):
//   out[m, j] = (1 - tanh(wf[j]@z)) * h_cur[m, j] + tanh(wg[j]@z) * h_msg[m, j]
// Grid: (ceil(D / 4), M, 1), Block: (128, 1, 1)
struct MetalMsgGateApplyBf16Args {
  device const float*  h_cur;
  device const float*  h_msg;
  device const float*  z_in;
  device const ushort* w_forget_bf16;
  device const ushort* w_gain_bf16;
  device float*        out;
  int                  M;
  int                  D;
  int                  rank;
};

kernel void k_metal_msggate_apply_bf16(
    constant MetalMsgGateApplyBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int j = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (j >= a.D || m >= a.M) return;

  device const float* zm = a.z_in + ulong(m) * ulong(a.rank);
  device const ushort* wf = a.w_forget_bf16 + ulong(j) * ulong(a.rank);
  device const ushort* wg = a.w_gain_bf16 + ulong(j) * ulong(a.rank);

  float df = 0.0f, dg = 0.0f;
  for (int k = int(lane) * 2; k < a.rank; k += 64) {
    if (k + 1 < a.rank) {
      const uint f2 = *((device const uint*)(wf + k));
      const uint g2 = *((device const uint*)(wg + k));
      const float z0 = zm[k], z1 = zm[k + 1];
      df = fma(bf16_to_f32(ushort(f2 & 0xffffu)), z0, fma(bf16_to_f32(ushort(f2 >> 16u)), z1, df));
      dg = fma(bf16_to_f32(ushort(g2 & 0xffffu)), z0, fma(bf16_to_f32(ushort(g2 >> 16u)), z1, dg));
    } else {
      const float z0 = zm[k];
      df = fma(bf16_to_f32(wf[k]), z0, df);
      dg = fma(bf16_to_f32(wg[k]), z0, dg);
    }
  }
  df = simd_sum(df);
  dg = simd_sum(dg);
  if (lane == 0u) {
    const ulong off = ulong(m) * ulong(a.D) + ulong(j);
    a.out[off] = (1.0f - tanh(df)) * a.h_cur[off] + tanh(dg) * a.h_msg[off];
  }
}

// ---------------------------------------------------------------------------
// 3. ShortConv4 (Decode, Prefill, Commit, Tail Rollback, Trace Commit, Zero)
// ---------------------------------------------------------------------------

// Grid: (ceil(channels / 256), n_spans, 1), Block: (256, 1, 1)
// Supports hist_trace == nullptr fast skip on dl=0!
struct MetalShortConv4DecodeArgs {
  device const float*                  x_in;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const float*                  dyn_w;
  int                                  head_dim;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       hist_trace;
  int                                  n_visits;
  int                                  visit;
  int                                  channels;
  int                                  add_to_out;
};

kernel void k_metal_shortconv4_decode(
    constant MetalShortConv4DecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.channels) return;

  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const ulong ch = ulong(a.channels);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;

  ushort t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
  ushort t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
  ushort t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const int kv_h = (a.dyn_w != nullptr && a.head_dim > 0) ? (c / a.head_dim) : 0;
  const int n_kv = (a.dyn_w != nullptr && a.head_dim > 0) ? (a.channels / a.head_dim) : 0;
  const float inv_norm = (a.dyn_w != nullptr) ? (1.0f / 3.0f) : kMetalShortConvInvSqrt5;

  if (a.hist_trace != nullptr) {
    const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
    a.hist_trace[tr0 + 0ul * ch + ulong(c)] = t0;
    a.hist_trace[tr0 + 1ul * ch + ulong(c)] = t1;
    a.hist_trace[tr0 + 2ul * ch + ulong(c)] = t2;
  }

  for (int r = 0; r < sp.n_rows; ++r) {
    const int row = sp.row_offset + r;
    const ulong row_off = ulong(row) * ch + ulong(c);
    const float xc = a.x_in[row_off];
    float w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
    if (a.dyn_w != nullptr) {
      const float4 dw = *((device const float4*)(
          a.dyn_w + (ulong(row) * ulong(n_kv) + ulong(kv_h)) * 4ul));
      w3 += dw.x;
      w2 += dw.y;
      w1 += dw.z;
      w0 += dw.w;
    }
    const float conv = w0 * bf16_to_f32(t0) + w1 * bf16_to_f32(t1) +
                       w2 * bf16_to_f32(t2) + w3 * xc;
    const float val = (conv + xc) * inv_norm;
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

// Grid: (ceil(channels / 256), ceil(max_rows / rows_per_wg), n_spans), Block: (256, 1, 1)
struct MetalShortConv4PrefillArgs {
  device const float*                  x_in;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const float*                  dyn_w;
  int                                  head_dim;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const ushort*                 hist_in;
  device ushort*                       hist_out;
  int                                  n_visits;
  int                                  visit;
  int                                  channels;
  int                                  add_to_out;
  int                                  rows_per_wg;
};

inline float4 metal_bf16x4_to_f32x4(device const ushort* p) {
  const uint2 u = *((device const uint2*)p);
  return float4(
      bf16_to_f32(ushort(u.x & 0xffffu)),
      bf16_to_f32(ushort(u.x >> 16u)),
      bf16_to_f32(ushort(u.y & 0xffffu)),
      bf16_to_f32(ushort(u.y >> 16u)));
}

kernel void k_metal_shortconv4_prefill(
    constant MetalShortConv4PrefillArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.z);
  const int r0 = int(tgid.y) * a.rows_per_wg;
  if (sp_idx >= a.n_spans) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const ulong ch = ulong(a.channels);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  const float inv_norm = (a.dyn_w != nullptr) ? (1.0f / 3.0f) : kMetalShortConvInvSqrt5;
  const int r_end = min(r0 + a.rows_per_wg, sp.n_rows);

  // Vectorized float4 fast path (4x wider coalesced memory transactions & FMA throughput!).
  // Drop-in compatible with both existing Grid.x=ceil(ch/256) and shrunk Grid.x=ceil(ch/1024).
  if ((a.channels & 3) == 0 && (a.dyn_w == nullptr || a.head_dim <= 0 || (a.head_dim & 3) == 0)) {
    const int c0 = (int(tgid.x) * 256 + int(tid)) * 4;
    if (c0 >= a.channels) return;

    float4 x0 = (r0 - 3 < 0)
        ? metal_bf16x4_to_f32x4(a.hist_in + h_base + ulong(r0) * ch + ulong(c0))
        : *((device const float4*)(a.x_in + ulong(sp.row_offset + r0 - 3) * ch + ulong(c0)));
    float4 x1 = (r0 - 2 < 0)
        ? metal_bf16x4_to_f32x4(a.hist_in + h_base + ulong(r0 + 1) * ch + ulong(c0))
        : *((device const float4*)(a.x_in + ulong(sp.row_offset + r0 - 2) * ch + ulong(c0)));
    float4 x2 = (r0 - 1 < 0)
        ? metal_bf16x4_to_f32x4(a.hist_in + h_base + ulong(r0 + 2) * ch + ulong(c0))
        : *((device const float4*)(a.x_in + ulong(sp.row_offset + r0 - 1) * ch + ulong(c0)));

    // Load 4x float4 static weights for channels c0..c0+3 and transpose to tap vectors w0_s..w3_s.
    device const float4* wp4 = (device const float4*)(a.weight_c4 + ulong(c0) * 4ul);
    const float4 bw0 = wp4[0];
    const float4 bw1 = wp4[1];
    const float4 bw2 = wp4[2];
    const float4 bw3 = wp4[3];
    const float4 w0_s = float4(bw0.x, bw1.x, bw2.x, bw3.x);
    const float4 w1_s = float4(bw0.y, bw1.y, bw2.y, bw3.y);
    const float4 w2_s = float4(bw0.z, bw1.z, bw2.z, bw3.z);
    const float4 w3_s = float4(bw0.w, bw1.w, bw2.w, bw3.w);

    const bool has_dyn = (a.dyn_w != nullptr && a.head_dim > 0);
    const int kv_h = has_dyn ? (c0 / a.head_dim) : 0;
    const int n_kv = has_dyn ? (a.channels / a.head_dim) : 0;

    for (int r = r0; r < r_end; ++r) {
      const ulong row_off = ulong(sp.row_offset + r) * ch + ulong(c0);
      const float4 x3 = *((device const float4*)(a.x_in + row_off));
      float4 w0 = w0_s, w1 = w1_s, w2 = w2_s, w3 = w3_s;
      if (has_dyn) {
        const float4 dw = *((device const float4*)(
            a.dyn_w + (ulong(sp.row_offset + r) * ulong(n_kv) + ulong(kv_h)) * 4ul));
        w3 += dw.x;
        w2 += dw.y;
        w1 += dw.z;
        w0 += dw.w;
      }
      const float4 val = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, x3)))) * inv_norm;
      if (a.add_to_out != 0) {
        *((device float4*)(a.y_out + row_off)) += val;
      } else {
        *((device float4*)(a.y_out + row_off)) = val;
      }
      x0 = x1;
      x1 = x2;
      x2 = x3;
    }
    return;
  }

  // Scalar fallback for unaligned channels / head_dim.
  const int c = int(tgid.x) * 256 + int(tid);
  if (c >= a.channels) return;

  float x0 = (r0 - 3 < 0)
      ? bf16_to_f32(a.hist_in[h_base + ulong(r0) * ch + ulong(c)])
      : a.x_in[ulong(sp.row_offset + r0 - 3) * ch + ulong(c)];
  float x1 = (r0 - 2 < 0)
      ? bf16_to_f32(a.hist_in[h_base + ulong(r0 + 1) * ch + ulong(c)])
      : a.x_in[ulong(sp.row_offset + r0 - 2) * ch + ulong(c)];
  float x2 = (r0 - 1 < 0)
      ? bf16_to_f32(a.hist_in[h_base + ulong(r0 + 2) * ch + ulong(c)])
      : a.x_in[ulong(sp.row_offset + r0 - 1) * ch + ulong(c)];

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const int kv_h = (a.dyn_w != nullptr && a.head_dim > 0) ? (c / a.head_dim) : 0;
  const int n_kv = (a.dyn_w != nullptr && a.head_dim > 0) ? (a.channels / a.head_dim) : 0;

  for (int r = r0; r < r_end; ++r) {
    const float x3 = a.x_in[ulong(sp.row_offset + r) * ch + ulong(c)];
    float w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
    if (a.dyn_w != nullptr && a.head_dim > 0) {
      const float4 dw = *((device const float4*)(
          a.dyn_w + (ulong(sp.row_offset + r) * ulong(n_kv) + ulong(kv_h)) * 4ul));
      w3 += dw.x;
      w2 += dw.y;
      w1 += dw.z;
      w0 += dw.w;
    }
    const float val = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x3) * inv_norm;
    const ulong dst_off = ulong(sp.row_offset + r) * ch + ulong(c);
    if (a.add_to_out != 0) {
      a.y_out[dst_off] += val;
    } else {
      a.y_out[dst_off] = val;
    }
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
}

// Grid: (ceil(channels / 256), n_spans, 1), Block: (256, 1, 1)
struct MetalShortConv4PrefillCommitArgs {
  device const float*                  x_in;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_live;
  int                                  n_visits;
  int                                  visit;
  int                                  channels;
};

kernel void k_metal_shortconv4_prefill_commit(
    constant MetalShortConv4PrefillCommitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.channels) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const ulong ch = ulong(a.channels);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  const int rel0 = sp.n_rows - 3;
  const int rel1 = sp.n_rows - 2;
  const int rel2 = sp.n_rows - 1;
  const ushort t0 = (rel0 < 0) ? a.hist_live[h_base + ulong(rel0 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel0) * ch + ulong(c)]);
  const ushort t1 = (rel1 < 0) ? a.hist_live[h_base + ulong(rel1 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel1) * ch + ulong(c)]);
  const ushort t2 = (rel2 < 0) ? a.hist_live[h_base + ulong(rel2 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel2) * ch + ulong(c)]);
  a.hist_live[h_base + 0ul * ch + ulong(c)] = t0;
  a.hist_live[h_base + 1ul * ch + ulong(c)] = t1;
  a.hist_live[h_base + 2ul * ch + ulong(c)] = t2;
}

// Grid: (ceil(channels / 256), n_spans, 1), Block: (256, 1, 1)
struct MetalShortConv4PrefillCommitTailArgs {
  device const float*                  x_in;
  device const MetalShortConvSpanDesc* spans;
  device const MetalQrkvRowMeta*       row_meta;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       tail_hist;
  int                                  tail_cap;
  int                                  n_visits;
  int                                  visit;
  int                                  channels;
};

kernel void k_metal_shortconv4_prefill_commit_tail_f32(
    constant MetalShortConv4PrefillCommitTailArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.channels) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const ulong ch = ulong(a.channels);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  const int rel0 = sp.n_rows - 3;
  const int rel1 = sp.n_rows - 2;
  const int rel2 = sp.n_rows - 1;
  const ushort t0 = (rel0 < 0) ? a.hist_live[h_base + ulong(rel0 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel0) * ch + ulong(c)]);
  const ushort t1 = (rel1 < 0) ? a.hist_live[h_base + ulong(rel1 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel1) * ch + ulong(c)]);
  const ushort t2 = (rel2 < 0) ? a.hist_live[h_base + ulong(rel2 + 3) * ch + ulong(c)]
                               : f32_to_bf16(a.x_in[ulong(sp.row_offset + rel2) * ch + ulong(c)]);
  a.hist_live[h_base + 0ul * ch + ulong(c)] = t0;
  a.hist_live[h_base + 1ul * ch + ulong(c)] = t1;
  a.hist_live[h_base + 2ul * ch + ulong(c)] = t2;

  if (a.tail_hist == nullptr || a.tail_cap <= 0 || a.row_meta == nullptr) return;
  const int first_pos = a.row_meta[sp.row_offset].pos;
  const int r_beg = (sp.n_rows > a.tail_cap) ? (sp.n_rows - a.tail_cap) : 0;
  for (int r = r_beg; r < sp.n_rows; ++r) {
    const int pos = first_pos + r;
    const int t_idx = pos % a.tail_cap;
    const ulong dst =
        ((ulong(sp.slot) * ulong(a.tail_cap) + ulong(t_idx)) * ulong(a.n_visits) +
         ulong(a.visit)) * ch + ulong(c);
    a.tail_hist[dst] = f32_to_bf16(a.x_in[ulong(sp.row_offset + r) * ch + ulong(c)]);
  }
}

// Grid: (ceil(channels / 256), n_visits, 1), Block: (256, 1, 1)
struct MetalShortConv4RestoreTailArgs {
  device ushort*       hist_live;
  device const ushort* tail_hist;
  int                  slot;
  int                  target_seq_len;
  int                  tail_cap;
  int                  n_visits;
  int                  channels;
};

kernel void k_metal_shortconv4_restore_tail_f32(
    constant MetalShortConv4RestoreTailArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int visit = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (visit >= a.n_visits || c >= a.channels) return;
  const ulong ch = ulong(a.channels);
  const ulong dst_base = (ulong(a.slot) * ulong(a.n_visits) + ulong(visit)) * 3ul * ch + ulong(c);
  for (int tap = 0; tap < 3; ++tap) {
    const int p = a.target_seq_len - 3 + tap;
    ushort val = 0u;
    if (p >= 0 && a.tail_hist != nullptr && a.tail_cap > 0) {
      const int t_idx = p % a.tail_cap;
      val = a.tail_hist[((ulong(a.slot) * ulong(a.tail_cap) + ulong(t_idx)) * ulong(a.n_visits) +
                         ulong(visit)) * ch + ulong(c)];
    }
    a.hist_live[dst_base + ulong(tap) * ch] = val;
  }
}

// Grid: (ceil(channels / 256), n_visits, 1), Block: (256, 1, 1)
struct MetalShortConvCommitTraceArgs {
  device ushort*       hist_live;
  device const ushort* hist_trace;
  int                  slot;
  int                  n_visits;
  int                  accepted_idx;
  int                  channels;
};

kernel void k_metal_shortconv_commit_trace(
    constant MetalShortConvCommitTraceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int v = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (v >= a.n_visits || c >= a.channels) return;
  const ulong ch = ulong(a.channels);
  const ulong live_base = (ulong(a.slot) * ulong(a.n_visits) + ulong(v)) * 3ul * ch;
  const ulong trace_base =
      ((ulong(a.slot) * ulong(a.n_visits) + ulong(v)) * kMetalSconvTraceSlots + ulong(a.accepted_idx)) * 3ul * ch;
  a.hist_live[live_base + 0ul * ch + ulong(c)] = a.hist_trace[trace_base + 0ul * ch + ulong(c)];
  a.hist_live[live_base + 1ul * ch + ulong(c)] = a.hist_trace[trace_base + 1ul * ch + ulong(c)];
  a.hist_live[live_base + 2ul * ch + ulong(c)] = a.hist_trace[trace_base + 2ul * ch + ulong(c)];
}

// Grid: (ceil(channels / 256), n_visits, 1), Block: (256, 1, 1)
struct MetalZeroSlotSconvArgs {
  device ushort* hist_live;
  int            slot;
  int            n_visits;
  int            channels;
};

kernel void k_metal_zero_slot_sconv_f32(
    constant MetalZeroSlotSconvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int v = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (v >= a.n_visits || c >= a.channels) return;
  const ulong ch = ulong(a.channels);
  const ulong base = (ulong(a.slot) * ulong(a.n_visits) + ulong(v)) * 3ul * ch;
  a.hist_live[base + 0ul * ch + ulong(c)] = 0u;
  a.hist_live[base + 1ul * ch + ulong(c)] = 0u;
  a.hist_live[base + 2ul * ch + ulong(c)] = 0u;
}

// ---------------------------------------------------------------------------
// 4. Fused ShortConv4+KV Store, QR Clip, TurboQuant TQ4/TQ8/FP16 Scatter, RelPos Bias
// ---------------------------------------------------------------------------

// Grid: (n_spans, 1, 1), Block: (256, 1, 1) (8 simdgroups for KV <= 8, head_dim == 128)
struct MetalSconvKvDecodeStoreArgs {
  device const float*                  k_in;
  device const float*                  v_in;
  device const float*                  k_w_c4;
  device const float*                  v_w_c4;
  device const float*                  k_dyn_w;
  device const float*                  v_dyn_w;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_k_live;
  device ushort*                       hist_v_live;
  device ushort*                       hist_k_trace;
  device ushort*                       hist_v_trace;
  int                                  n_visits;
  int                                  visit;
  device const MetalQrkvRowMeta*       rows;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device ushort*                       kv_pool_k;
  device ushort*                       kv_pool_v;
  int                                  page_tokens;
  int                                  swa_ring_tokens;
  int                                  n_kv_heads;
  float                                rms_eps;
  float                                qk_l2_clip;
};

kernel void k_metal_sconv_kv_decode_store_f32(
    constant MetalSconvKvDecodeStoreArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.x);
  const int kv_h = int(sg);
  if (kv_h >= a.n_kv_heads || sp_idx >= a.n_spans) return;

  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const int d4 = int(lane << 2u);
  const int c0 = kv_h * 128 + d4;
  const ulong ch = ulong(a.n_kv_heads) * 128ul;
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;

  uint2 kt0 = *((device const uint2*)(a.hist_k_live + h_base + 0ul * ch + ulong(c0)));
  uint2 kt1 = *((device const uint2*)(a.hist_k_live + h_base + 1ul * ch + ulong(c0)));
  uint2 kt2 = *((device const uint2*)(a.hist_k_live + h_base + 2ul * ch + ulong(c0)));
  uint2 vt0 = *((device const uint2*)(a.hist_v_live + h_base + 0ul * ch + ulong(c0)));
  uint2 vt1 = *((device const uint2*)(a.hist_v_live + h_base + 1ul * ch + ulong(c0)));
  uint2 vt2 = *((device const uint2*)(a.hist_v_live + h_base + 2ul * ch + ulong(c0)));

  if (a.hist_k_trace != nullptr) {
    const ulong tr0 = ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + 0ul) * 3ul * ch;
    *((device uint2*)(a.hist_k_trace + tr0 + 0ul * ch + ulong(c0))) = kt0;
    *((device uint2*)(a.hist_k_trace + tr0 + 1ul * ch + ulong(c0))) = kt1;
    *((device uint2*)(a.hist_k_trace + tr0 + 2ul * ch + ulong(c0))) = kt2;
    *((device uint2*)(a.hist_v_trace + tr0 + 0ul * ch + ulong(c0))) = vt0;
    *((device uint2*)(a.hist_v_trace + tr0 + 1ul * ch + ulong(c0))) = vt1;
    *((device uint2*)(a.hist_v_trace + tr0 + 2ul * ch + ulong(c0))) = vt2;
  }

  const float4 kbw0 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 0) * 4ul));
  const float4 kbw1 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 1) * 4ul));
  const float4 kbw2 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 2) * 4ul));
  const float4 kbw3 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 3) * 4ul));
  const float4 vbw0 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 0) * 4ul));
  const float4 vbw1 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 1) * 4ul));
  const float4 vbw2 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 2) * 4ul));
  const float4 vbw3 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 3) * 4ul));
  const float inv_norm = (a.k_dyn_w != nullptr) ? (1.0f / 3.0f) : kMetalShortConvInvSqrt5;
  const bool is_global = (a.swa_ring_tokens <= 0);

  for (int r = 0; r < sp.n_rows; ++r) {
    const int row = sp.row_offset + r;
    const ulong src_off = ulong(row) * ch + ulong(c0);
    const float4 kx3 = *((device const float4*)(a.k_in + src_off));
    const float4 vx3 = *((device const float4*)(a.v_in + src_off));

    const float4 kx0 = float4(bf16_to_f32(ushort(kt0.x & 0xffffu)), bf16_to_f32(ushort(kt0.x >> 16u)),
                              bf16_to_f32(ushort(kt0.y & 0xffffu)), bf16_to_f32(ushort(kt0.y >> 16u)));
    const float4 kx1 = float4(bf16_to_f32(ushort(kt1.x & 0xffffu)), bf16_to_f32(ushort(kt1.x >> 16u)),
                              bf16_to_f32(ushort(kt1.y & 0xffffu)), bf16_to_f32(ushort(kt1.y >> 16u)));
    const float4 kx2 = float4(bf16_to_f32(ushort(kt2.x & 0xffffu)), bf16_to_f32(ushort(kt2.x >> 16u)),
                              bf16_to_f32(ushort(kt2.y & 0xffffu)), bf16_to_f32(ushort(kt2.y >> 16u)));
    const float4 vx0 = float4(bf16_to_f32(ushort(vt0.x & 0xffffu)), bf16_to_f32(ushort(vt0.x >> 16u)),
                              bf16_to_f32(ushort(vt0.y & 0xffffu)), bf16_to_f32(ushort(vt0.y >> 16u)));
    const float4 vx1 = float4(bf16_to_f32(ushort(vt1.x & 0xffffu)), bf16_to_f32(ushort(vt1.x >> 16u)),
                              bf16_to_f32(ushort(vt1.y & 0xffffu)), bf16_to_f32(ushort(vt1.y >> 16u)));
    const float4 vx2 = float4(bf16_to_f32(ushort(vt2.x & 0xffffu)), bf16_to_f32(ushort(vt2.x >> 16u)),
                              bf16_to_f32(ushort(vt2.y & 0xffffu)), bf16_to_f32(ushort(vt2.y >> 16u)));

    float4 kdw = float4(0.0f);
    float4 vdw = float4(0.0f);
    if (a.k_dyn_w != nullptr) {
      const ulong dw_off = (ulong(row) * ulong(a.n_kv_heads) + ulong(kv_h)) * 4ul;
      kdw = *((device const float4*)(a.k_dyn_w + dw_off));
      vdw = *((device const float4*)(a.v_dyn_w + dw_off));
    }

    const float kc0 = ((kbw0.x + kdw.w) * kx0.x + (kbw0.y + kdw.z) * kx1.x +
                       (kbw0.z + kdw.y) * kx2.x + (kbw0.w + kdw.x) * kx3.x + kx3.x) * inv_norm;
    const float kc1 = ((kbw1.x + kdw.w) * kx0.y + (kbw1.y + kdw.z) * kx1.y +
                       (kbw1.z + kdw.y) * kx2.y + (kbw1.w + kdw.x) * kx3.y + kx3.y) * inv_norm;
    const float kc2 = ((kbw2.x + kdw.w) * kx0.z + (kbw2.y + kdw.z) * kx1.z +
                       (kbw2.z + kdw.y) * kx2.z + (kbw2.w + kdw.x) * kx3.z + kx3.z) * inv_norm;
    const float kc3 = ((kbw3.x + kdw.w) * kx0.w + (kbw3.y + kdw.z) * kx1.w +
                       (kbw3.z + kdw.y) * kx2.w + (kbw3.w + kdw.x) * kx3.w + kx3.w) * inv_norm;

    const float vc0 = ((vbw0.x + vdw.w) * vx0.x + (vbw0.y + vdw.z) * vx1.x +
                       (vbw0.z + vdw.y) * vx2.x + (vbw0.w + vdw.x) * vx3.x + vx3.x) * inv_norm;
    const float vc1 = ((vbw1.x + vdw.w) * vx0.y + (vbw1.y + vdw.z) * vx1.y +
                       (vbw1.z + vdw.y) * vx2.y + (vbw1.w + vdw.x) * vx3.y + vx3.y) * inv_norm;
    const float vc2 = ((vbw2.x + vdw.w) * vx0.z + (vbw2.y + vdw.z) * vx1.z +
                       (vbw2.z + vdw.y) * vx2.z + (vbw2.w + vdw.x) * vx3.z + vx3.z) * inv_norm;
    const float vc3 = ((vbw3.x + vdw.w) * vx0.w + (vbw3.y + vdw.z) * vx1.w +
                       (vbw3.z + vdw.y) * vx2.w + (vbw3.w + vdw.x) * vx3.w + vx3.w) * inv_norm;

    const float kl2 = sqrt(simd_sum(fma(kc0, kc0, fma(kc1, kc1, fma(kc2, kc2, kc3 * kc3)))));
    const float ksc = fmin(a.qk_l2_clip / (kl2 + 1e-6f), 1.0f);
    const float v_inv = rsqrt(
        simd_sum(fma(vc0, vc0, fma(vc1, vc1, fma(vc2, vc2, vc3 * vc3)))) * (1.0f / 128.0f) + a.rms_eps);

    const MetalQrkvRowMeta meta = a.rows[row];
    const int eff_pos = is_global ? meta.pos : (meta.pos % a.swa_ring_tokens);
    const int lpage = eff_pos / a.page_tokens;
    const int in_page = eff_pos % a.page_tokens;
    const int phys_page = a.page_table[meta.slot * a.max_pages_per_slot + lpage];
    if (phys_page >= 0) {
      const ulong kv_dst =
          ((ulong(phys_page) * ulong(a.page_tokens) + ulong(in_page)) * ulong(a.n_kv_heads) +
           ulong(kv_h)) * 128ul + ulong(d4);
      const half4 kh = half4(kc0 * ksc, kc1 * ksc, kc2 * ksc, kc3 * ksc);
      const half4 vh = half4(vc0 * v_inv, vc1 * v_inv, vc2 * v_inv, vc3 * v_inv);
      *((device half4*)(a.kv_pool_k + kv_dst)) = kh;
      *((device half4*)(a.kv_pool_v + kv_dst)) = vh;
    }

    kt0 = kt1;
    kt1 = kt2;
    kt2 = uint2(pack_bf16_pair(kx3.x, kx3.y), pack_bf16_pair(kx3.z, kx3.w));
    vt0 = vt1;
    vt1 = vt2;
    vt2 = uint2(pack_bf16_pair(vx3.x, vx3.y), pack_bf16_pair(vx3.z, vx3.w));

    if (a.hist_k_trace != nullptr) {
      const ulong tr_base =
          ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * kMetalSconvTraceSlots + ulong(r + 1)) * 3ul * ch;
      *((device uint2*)(a.hist_k_trace + tr_base + 0ul * ch + ulong(c0))) = kt0;
      *((device uint2*)(a.hist_k_trace + tr_base + 1ul * ch + ulong(c0))) = kt1;
      *((device uint2*)(a.hist_k_trace + tr_base + 2ul * ch + ulong(c0))) = kt2;
      *((device uint2*)(a.hist_v_trace + tr_base + 0ul * ch + ulong(c0))) = vt0;
      *((device uint2*)(a.hist_v_trace + tr_base + 1ul * ch + ulong(c0))) = vt1;
      *((device uint2*)(a.hist_v_trace + tr_base + 2ul * ch + ulong(c0))) = vt2;
    }
  }
  *((device uint2*)(a.hist_k_live + h_base + 0ul * ch + ulong(c0))) = kt0;
  *((device uint2*)(a.hist_k_live + h_base + 1ul * ch + ulong(c0))) = kt1;
  *((device uint2*)(a.hist_k_live + h_base + 2ul * ch + ulong(c0))) = kt2;
  *((device uint2*)(a.hist_v_live + h_base + 0ul * ch + ulong(c0))) = vt0;
  *((device uint2*)(a.hist_v_live + h_base + 1ul * ch + ulong(c0))) = vt1;
  *((device uint2*)(a.hist_v_live + h_base + 2ul * ch + ulong(c0))) = vt2;
}

// Grid: (ceil(max_pf_rows / rows_per_wg), n_spans, 1), Block: (256, 1, 1)
struct MetalSconvKvPrefillStoreArgs {
  device const float*                  k_in;
  device const float*                  v_in;
  device const float*                  k_w_c4;
  device const float*                  v_w_c4;
  device const float*                  k_dyn_w;
  device const float*                  v_dyn_w;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const ushort*                 hist_k_live;
  device const ushort*                 hist_v_live;
  int                                  n_visits;
  int                                  visit;
  device const MetalQrkvRowMeta*       rows;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device ushort*                       kv_pool_k;
  device ushort*                       kv_pool_v;
  int                                  page_tokens;
  int                                  swa_ring_tokens;
  int                                  n_kv_heads;
  float                                rms_eps;
  float                                qk_l2_clip;
  int                                  rows_per_wg;
};

inline float4 metal_sconv_kv_load_tap(
    device const ushort* hist,
    device const float* src,
    ulong h_base,
    ulong ch,
    int row_offset,
    int c0,
    int rel) {
  if (rel < 0) {
    const uint2 u = *((device const uint2*)(hist + h_base + ulong(rel + 3) * ch + ulong(c0)));
    return float4(bf16_to_f32(ushort(u.x & 0xffffu)), bf16_to_f32(ushort(u.x >> 16u)),
                  bf16_to_f32(ushort(u.y & 0xffffu)), bf16_to_f32(ushort(u.y >> 16u)));
  }
  return *((device const float4*)(src + ulong(row_offset + rel) * ch + ulong(c0)));
}

kernel void k_metal_sconv_kv_prefill_store_f32(
    constant MetalSconvKvPrefillStoreArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int r0 = int(tgid.x) * a.rows_per_wg;
  const int kv_h = int(sg);
  if (kv_h >= a.n_kv_heads || sp_idx >= a.n_spans) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const int r_end = min(r0 + a.rows_per_wg, sp.n_rows);
  if (r0 >= r_end) return;

  const int d4 = int(lane << 2u);
  const int c0 = kv_h * 128 + d4;
  const ulong ch = ulong(a.n_kv_heads) * 128ul;
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;

  const float4 kbw0 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 0) * 4ul));
  const float4 kbw1 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 1) * 4ul));
  const float4 kbw2 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 2) * 4ul));
  const float4 kbw3 = *((device const float4*)(a.k_w_c4 + ulong(c0 + 3) * 4ul));
  const float4 vbw0 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 0) * 4ul));
  const float4 vbw1 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 1) * 4ul));
  const float4 vbw2 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 2) * 4ul));
  const float4 vbw3 = *((device const float4*)(a.v_w_c4 + ulong(c0 + 3) * 4ul));

  float4 kx0 = metal_sconv_kv_load_tap(a.hist_k_live, a.k_in, h_base, ch, sp.row_offset, c0, r0 - 3);
  float4 kx1 = metal_sconv_kv_load_tap(a.hist_k_live, a.k_in, h_base, ch, sp.row_offset, c0, r0 - 2);
  float4 kx2 = metal_sconv_kv_load_tap(a.hist_k_live, a.k_in, h_base, ch, sp.row_offset, c0, r0 - 1);
  float4 vx0 = metal_sconv_kv_load_tap(a.hist_v_live, a.v_in, h_base, ch, sp.row_offset, c0, r0 - 3);
  float4 vx1 = metal_sconv_kv_load_tap(a.hist_v_live, a.v_in, h_base, ch, sp.row_offset, c0, r0 - 2);
  float4 vx2 = metal_sconv_kv_load_tap(a.hist_v_live, a.v_in, h_base, ch, sp.row_offset, c0, r0 - 1);

  const float inv_norm = (a.k_dyn_w != nullptr) ? (1.0f / 3.0f) : kMetalShortConvInvSqrt5;
  const bool is_global = (a.swa_ring_tokens <= 0);

  for (int r = r0; r < r_end; ++r) {
    const int row = sp.row_offset + r;
    const ulong src_off = ulong(row) * ch + ulong(c0);
    const MetalQrkvRowMeta meta = a.rows[row];
    const int eff_pos = is_global ? meta.pos : (meta.pos % a.swa_ring_tokens);
    const int lpage = eff_pos / a.page_tokens;
    const int in_page = eff_pos % a.page_tokens;
    const int phys_page = a.page_table[meta.slot * a.max_pages_per_slot + lpage];

    const float4 kx3 = *((device const float4*)(a.k_in + src_off));
    const float4 vx3 = *((device const float4*)(a.v_in + src_off));

    if (phys_page >= 0) {
      float4 kdw = float4(0.0f), vdw = float4(0.0f);
      if (a.k_dyn_w != nullptr) {
        const ulong dw_off = (ulong(row) * ulong(a.n_kv_heads) + ulong(kv_h)) * 4ul;
        kdw = *((device const float4*)(a.k_dyn_w + dw_off));
        vdw = *((device const float4*)(a.v_dyn_w + dw_off));
      }
      const float kc0 = ((kbw0.x + kdw.w) * kx0.x + (kbw0.y + kdw.z) * kx1.x +
                         (kbw0.z + kdw.y) * kx2.x + (kbw0.w + kdw.x) * kx3.x + kx3.x) * inv_norm;
      const float kc1 = ((kbw1.x + kdw.w) * kx0.y + (kbw1.y + kdw.z) * kx1.y +
                         (kbw1.z + kdw.y) * kx2.y + (kbw1.w + kdw.x) * kx3.y + kx3.y) * inv_norm;
      const float kc2 = ((kbw2.x + kdw.w) * kx0.z + (kbw2.y + kdw.z) * kx1.z +
                         (kbw2.z + kdw.y) * kx2.z + (kbw2.w + kdw.x) * kx3.z + kx3.z) * inv_norm;
      const float kc3 = ((kbw3.x + kdw.w) * kx0.w + (kbw3.y + kdw.z) * kx1.w +
                         (kbw3.z + kdw.y) * kx2.w + (kbw3.w + kdw.x) * kx3.w + kx3.w) * inv_norm;
      const float vc0 = ((vbw0.x + vdw.w) * vx0.x + (vbw0.y + vdw.z) * vx1.x +
                         (vbw0.z + vdw.y) * vx2.x + (vbw0.w + vdw.x) * vx3.x + vx3.x) * inv_norm;
      const float vc1 = ((vbw1.x + vdw.w) * vx0.y + (vbw1.y + vdw.z) * vx1.y +
                         (vbw1.z + vdw.y) * vx2.y + (vbw1.w + vdw.x) * vx3.y + vx3.y) * inv_norm;
      const float vc2 = ((vbw2.x + vdw.w) * vx0.z + (vbw2.y + vdw.z) * vx1.z +
                         (vbw2.z + vdw.y) * vx2.z + (vbw2.w + vdw.x) * vx3.z + vx3.z) * inv_norm;
      const float vc3 = ((vbw3.x + vdw.w) * vx0.w + (vbw3.y + vdw.z) * vx1.w +
                         (vbw3.z + vdw.y) * vx2.w + (vbw3.w + vdw.x) * vx3.w + vx3.w) * inv_norm;

      const float kl2 = sqrt(simd_sum(fma(kc0, kc0, fma(kc1, kc1, fma(kc2, kc2, kc3 * kc3)))));
      const float ksc = fmin(a.qk_l2_clip / (kl2 + 1e-6f), 1.0f);
      const float v_inv = rsqrt(
          simd_sum(fma(vc0, vc0, fma(vc1, vc1, fma(vc2, vc2, vc3 * vc3)))) * (1.0f / 128.0f) + a.rms_eps);
      const ulong kv_dst =
          ((ulong(phys_page) * ulong(a.page_tokens) + ulong(in_page)) * ulong(a.n_kv_heads) +
           ulong(kv_h)) * 128ul + ulong(d4);
      *((device half4*)(a.kv_pool_k + kv_dst)) = half4(kc0 * ksc, kc1 * ksc, kc2 * ksc, kc3 * ksc);
      *((device half4*)(a.kv_pool_v + kv_dst)) = half4(vc0 * v_inv, vc1 * v_inv, vc2 * v_inv, vc3 * v_inv);
    }
    kx0 = kx1; kx1 = kx2; kx2 = kx3;
    vx0 = vx1; vx1 = vx2; vx2 = vx3;
  }
}

// Grid: (ceil(channels / 256), n_spans, 1), Block: (256, 1, 1)
struct MetalSconvKvCommitArgs {
  device const float*                  k_in;
  device const float*                  v_in;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_k_live;
  device ushort*                       hist_v_live;
  int                                  n_visits;
  int                                  visit;
  int                                  channels;
};

inline ushort metal_sconv_kv_commit_tap(
    device const float* src,
    device const ushort* hist,
    ulong h_base,
    ulong ch,
    int row_offset,
    int c,
    int rel) {
  if (rel < 0) return hist[h_base + ulong(rel + 3) * ch + ulong(c)];
  return f32_to_bf16(src[ulong(row_offset + rel) * ch + ulong(c)]);
}

kernel void k_metal_sconv_kv_commit_f32(
    constant MetalSconvKvCommitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.channels) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (sp.n_rows <= 0) return;
  const ulong ch = ulong(a.channels);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  const ushort kt0 = metal_sconv_kv_commit_tap(a.k_in, a.hist_k_live, h_base, ch, sp.row_offset, c, sp.n_rows - 3);
  const ushort kt1 = metal_sconv_kv_commit_tap(a.k_in, a.hist_k_live, h_base, ch, sp.row_offset, c, sp.n_rows - 2);
  const ushort kt2 = metal_sconv_kv_commit_tap(a.k_in, a.hist_k_live, h_base, ch, sp.row_offset, c, sp.n_rows - 1);
  const ushort vt0 = metal_sconv_kv_commit_tap(a.v_in, a.hist_v_live, h_base, ch, sp.row_offset, c, sp.n_rows - 3);
  const ushort vt1 = metal_sconv_kv_commit_tap(a.v_in, a.hist_v_live, h_base, ch, sp.row_offset, c, sp.n_rows - 2);
  const ushort vt2 = metal_sconv_kv_commit_tap(a.v_in, a.hist_v_live, h_base, ch, sp.row_offset, c, sp.n_rows - 1);
  a.hist_k_live[h_base + 0ul * ch + ulong(c)] = kt0;
  a.hist_k_live[h_base + 1ul * ch + ulong(c)] = kt1;
  a.hist_k_live[h_base + 2ul * ch + ulong(c)] = kt2;
  a.hist_v_live[h_base + 0ul * ch + ulong(c)] = vt0;
  a.hist_v_live[h_base + 1ul * ch + ulong(c)] = vt1;
  a.hist_v_live[h_base + 2ul * ch + ulong(c)] = vt2;
}

// Q + R L2-clip + tau (head_dim == 128).
// Grid: (ceil(n_q_heads / 8), n_rows, 1), Block: (256, 1, 1) (8 heads/WG)
struct MetalQrClipArgs {
  device const MetalQrkvRowMeta* rows;
  int                            n_rows;
  device const float*            q_in;
  device const float*            r_in;
  device const float*            q_clip_w;
  device const float*            r_clip_w;
  device float*                  q_out;
  device float*                  r_out;
  int                            swa_ring_tokens;
  int                            n_q_heads;
  int                            d_rel;
  float                          qk_l2_clip;
  float                          rel_l2_clip;
  int                            log_scale_floor;
  float                          log_scale_alpha;
};

kernel void k_metal_qr_clip_f32(
    constant MetalQrClipArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.y);
  const int h = int(tgid.x) * 8 + int(sg);
  if (row >= a.n_rows || h >= a.n_q_heads) return;

  const MetalQrkvRowMeta meta = a.rows[row];
  float tau = 1.0f;
  if (a.swa_ring_tokens <= 0 && a.log_scale_floor > 0 && meta.pos >= a.log_scale_floor) {
    tau = 1.0f + a.log_scale_alpha * log(float(meta.pos + 1) / float(a.log_scale_floor));
  }
  const int d4 = int(lane << 2u);
  const ulong q_off = (ulong(row) * ulong(a.n_q_heads) + ulong(h)) * 128ul;
  const ulong qw_off = ulong(h) * 128ul;
  float4 qv = *((device const float4*)(a.q_in + q_off + ulong(d4)));
  if (a.q_clip_w != nullptr) {
    qv *= *((device const float4*)(a.q_clip_w + qw_off + ulong(d4)));
  }
  const float l2 = sqrt(simd_sum(fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, qv.w * qv.w)))));
  const float sc = fmin(a.qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
  *((device float4*)(a.q_out + q_off + ulong(d4))) = qv * sc;

  if (a.r_in != nullptr && a.r_out != nullptr && a.d_rel > 0) {
    const ulong r_off = (ulong(row) * ulong(a.n_q_heads) + ulong(h)) * ulong(a.d_rel);
    const ulong rw_off = ulong(h) * ulong(a.d_rel);
    float rv = 0.0f, rl2_sq = 0.0f;
    if (int(lane) < a.d_rel) {
      const float w = (a.r_clip_w != nullptr) ? a.r_clip_w[rw_off + ulong(lane)] : 1.0f;
      rv = a.r_in[r_off + ulong(lane)] * w;
      rl2_sq = rv * rv;
    }
    const float rl2 = sqrt(simd_sum(rl2_sq));
    const float rsc = fmin(a.rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
    if (int(lane) < a.d_rel) a.r_out[r_off + ulong(lane)] = rv * rsc;
  }
}

// Unified QR clip + Paged KV Scatter supporting FP16 (kv_bits=16), TQ8 (kv_bits=8), and TQ4 (kv_bits=4).
// Uses exact turboquant_kv.hpp FWHT-128 + Lloyd-Max codebook + unbiased alpha_K & MSE alpha_V.
// Grid: (ceil(max(n_q_heads, n_kv_heads) / 8), n_rows, 1), Block: (256, 1, 1) (8 heads/WG!)
struct MetalQrClipKvScatterArgs {
  device const MetalQrkvRowMeta* rows;
  int                            n_rows;
  device const float*            q_in;
  device const float*            k_in;
  device const float*            v_in;
  device const float*            r_in;
  device const float*            q_clip_w;
  device const float*            r_clip_w;
  device float*                  q_out;
  device float*                  r_out;
  device const int*              page_table;
  int                            max_pages_per_slot;
  device uchar*                  kv_pool_k;   // ushort* for FP16, uchar* for TQ4/TQ8
  device uchar*                  kv_pool_v;
  device ushort*                 kv_scale_k;  // nullptr for FP16
  device ushort*                 kv_scale_v;
  int                            page_tokens;
  int                            swa_ring_tokens;  // >0 SWA ring, <=0 Global
  int                            n_q_heads;
  int                            n_kv_heads;
  int                            d_rel;
  int                            kv_bits;     // 16=FP16, 8=TQ8, 4=TQ4
  float                          rms_eps;
  float                          qk_l2_clip;
  float                          rel_l2_clip;
  int                            log_scale_floor;
  float                          log_scale_alpha;
};

inline uint metal_tq8_pack4(float4 x, float inv_s) {
  const int4 q = clamp(int4(rint(x * inv_s)), int4(-127), int4(127));
  return uint(uchar(char(q.x))) |
         (uint(uchar(char(q.y))) << 8u) |
         (uint(uchar(char(q.z))) << 16u) |
         (uint(uchar(char(q.w))) << 24u);
}

kernel void k_metal_qr_clip_kv_scatter(
    constant MetalQrClipKvScatterArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.y);
  const int h = int(tgid.x) * 8 + int(sg);
  if (row >= a.n_rows || (h >= a.n_q_heads && h >= a.n_kv_heads)) return;

  const MetalQrkvRowMeta meta = a.rows[row];
  const bool is_global = (a.swa_ring_tokens <= 0);
  const bool use_tq = (a.kv_bits == 4 || a.kv_bits == 8);
  float tau = 1.0f;
  if (is_global && a.log_scale_floor > 0 && meta.pos >= a.log_scale_floor) {
    tau = 1.0f + a.log_scale_alpha * log(float(meta.pos + 1) / float(a.log_scale_floor));
  }
  const int d4 = int(lane << 2u);

  if (h < a.n_q_heads) {
    const ulong q_off = (ulong(row) * ulong(a.n_q_heads) + ulong(h)) * 128ul;
    const ulong qw_off = ulong(h) * 128ul;
    float4 qv = *((device const float4*)(a.q_in + q_off + ulong(d4)));
    if (a.q_clip_w != nullptr) {
      qv *= *((device const float4*)(a.q_clip_w + qw_off + ulong(d4)));
    }
    const float l2 = sqrt(simd_sum(fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, qv.w * qv.w)))));
    const float sc = fmin(a.qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
    qv *= sc;
    if (use_tq) {
      tq_fwht128_simd32(qv, lane, false);
    }
    *((device float4*)(a.q_out + q_off + ulong(d4))) = qv;

    if (a.r_in != nullptr && a.r_out != nullptr && a.d_rel > 0) {
      const ulong r_off = (ulong(row) * ulong(a.n_q_heads) + ulong(h)) * ulong(a.d_rel);
      const ulong rw_off = ulong(h) * ulong(a.d_rel);
      float rv = 0.0f, rl2_sq = 0.0f;
      if (int(lane) < a.d_rel) {
        const float w = (a.r_clip_w != nullptr) ? a.r_clip_w[rw_off + ulong(lane)] : 1.0f;
        rv = a.r_in[r_off + ulong(lane)] * w;
        rl2_sq = rv * rv;
      }
      const float rl2 = sqrt(simd_sum(rl2_sq));
      const float rsc = fmin(a.rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
      if (int(lane) < a.d_rel) a.r_out[r_off + ulong(lane)] = rv * rsc;
    }
  }

  if (h < a.n_kv_heads && a.page_table != nullptr && a.kv_pool_k != nullptr && a.kv_pool_v != nullptr) {
    const int eff_pos = is_global ? meta.pos : (meta.pos % a.swa_ring_tokens);
    const int lpage = eff_pos / a.page_tokens;
    const int in_page = eff_pos % a.page_tokens;
    const int phys_page = a.page_table[meta.slot * a.max_pages_per_slot + lpage];
    if (phys_page < 0) return;

    const ulong kv_src = (ulong(row) * ulong(a.n_kv_heads) + ulong(h)) * 128ul;
    const ulong head_idx =
        (ulong(phys_page) * ulong(a.page_tokens) + ulong(in_page)) * ulong(a.n_kv_heads) + ulong(h);

    float4 kv = *((device const float4*)(a.k_in + kv_src + ulong(d4)));
    float4 vv = *((device const float4*)(a.v_in + kv_src + ulong(d4)));
    const float kl2 = sqrt(simd_sum(fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, kv.w * kv.w)))));
    const float ksc = fmin(a.qk_l2_clip / (kl2 + 1e-6f), 1.0f);
    const float v_inv = rsqrt(
        simd_sum(fma(vv.x, vv.x, fma(vv.y, vv.y, fma(vv.z, vv.z, vv.w * vv.w)))) * (1.0f / 128.0f) + a.rms_eps);
    kv *= ksc;
    vv *= v_inv;

    if (a.kv_bits == 16) {
      device ushort* pk = (device ushort*)a.kv_pool_k;
      device ushort* pv = (device ushort*)a.kv_pool_v;
      *((device half4*)(pk + head_idx * 128ul + ulong(d4))) = half4(kv);
      *((device half4*)(pv + head_idx * 128ul + ulong(d4))) = half4(vv);
      return;
    }

    tq_fwht128_simd32(kv, lane, false);
    tq_fwht128_simd32(vv, lane, false);

    if (a.kv_bits == 4) {
      // K: 4-bit Lloyd-Max + inner-product unbiased alpha_K = ||u||^2 / <u, z_hat>.
      const float k_uu = simd_sum(fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, kv.w * kv.w))));
      const float k_rms = sqrt(k_uu * (1.0f / 128.0f));
      if (k_rms > 1e-12f) {
        const float k_inv = 1.0f / k_rms;
        const uint q0 = tq_tq4_quantize(kv.x * k_inv);
        const uint q1 = tq_tq4_quantize(kv.y * k_inv);
        const uint q2 = tq_tq4_quantize(kv.z * k_inv);
        const uint q3 = tq_tq4_quantize(kv.w * k_inv);
        const float c0 = tq_tq4_centroid(q0);
        const float c1 = tq_tq4_centroid(q1);
        const float c2 = tq_tq4_centroid(q2);
        const float c3 = tq_tq4_centroid(q3);
        const float k_uz = simd_sum(fma(kv.x, c0, fma(kv.y, c1, fma(kv.z, c2, kv.w * c3))));
        const float alpha_k = (k_uz > 1e-12f) ? (k_uu / k_uz) : k_rms;
        const ushort pack4 = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *((device ushort*)(a.kv_pool_k + head_idx * 64ul + ulong(lane << 1u))) = pack4;
        if (lane == 0u) a.kv_scale_k[head_idx] = f32_to_f16(alpha_k);
      } else {
        *((device ushort*)(a.kv_pool_k + head_idx * 64ul + ulong(lane << 1u))) = 0u;
        if (lane == 0u) a.kv_scale_k[head_idx] = 0u;
      }

      // V: 4-bit Lloyd-Max + MSE-optimal alpha_V = <u, z_hat> / ||z_hat||^2.
      const float v_uu = simd_sum(fma(vv.x, vv.x, fma(vv.y, vv.y, fma(vv.z, vv.z, vv.w * vv.w))));
      const float v_rms = sqrt(v_uu * (1.0f / 128.0f));
      if (v_rms > 1e-12f) {
        const float v_inv_r = 1.0f / v_rms;
        const uint q0 = tq_tq4_quantize(vv.x * v_inv_r);
        const uint q1 = tq_tq4_quantize(vv.y * v_inv_r);
        const uint q2 = tq_tq4_quantize(vv.z * v_inv_r);
        const uint q3 = tq_tq4_quantize(vv.w * v_inv_r);
        const float c0 = tq_tq4_centroid(q0);
        const float c1 = tq_tq4_centroid(q1);
        const float c2 = tq_tq4_centroid(q2);
        const float c3 = tq_tq4_centroid(q3);
        const float v_uz = simd_sum(fma(vv.x, c0, fma(vv.y, c1, fma(vv.z, c2, vv.w * c3))));
        const float v_zz = simd_sum(fma(c0, c0, fma(c1, c1, fma(c2, c2, c3 * c3))));
        const float alpha_v = (v_zz > 1e-12f) ? (v_uz / v_zz) : v_rms;
        const ushort pack4 = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *((device ushort*)(a.kv_pool_v + head_idx * 64ul + ulong(lane << 1u))) = pack4;
        if (lane == 0u) a.kv_scale_v[head_idx] = f32_to_f16(alpha_v);
      } else {
        *((device ushort*)(a.kv_pool_v + head_idx * 64ul + ulong(lane << 1u))) = 0u;
        if (lane == 0u) a.kv_scale_v[head_idx] = 0u;
      }
    } else {
      // TQ8: FWHT-preconditioned symmetric int8 (128B + 2B FP16 scale).
      const float k_am = simd_max(fmax(fmax(fabs(kv.x), fabs(kv.y)), fmax(fabs(kv.z), fabs(kv.w))));
      const float k_inv = (k_am > 1e-12f) ? (127.0f / k_am) : 0.0f;
      *((device uint*)(a.kv_pool_k + head_idx * 128ul + ulong(d4))) = metal_tq8_pack4(kv, k_inv);
      if (lane == 0u) a.kv_scale_k[head_idx] = (k_am > 1e-12f) ? f32_to_f16(k_am * (1.0f / 127.0f)) : 0u;

      const float v_am = simd_max(fmax(fmax(fabs(vv.x), fabs(vv.y)), fmax(fabs(vv.z), fabs(vv.w))));
      const float v_inv8 = (v_am > 1e-12f) ? (127.0f / v_am) : 0.0f;
      *((device uint*)(a.kv_pool_v + head_idx * 128ul + ulong(d4))) = metal_tq8_pack4(vv, v_inv8);
      if (lane == 0u) a.kv_scale_v[head_idx] = (v_am > 1e-12f) ? f32_to_f16(v_am * (1.0f / 127.0f)) : 0u;
    }
  }
}

// Relative position bias projection: [n_rows, n_q_heads, d_rel] @ [rel_extent, d_rel]^T
// Grid: (ceil(rel_extent / 256), n_q_heads, n_rows), Block: (256, 1, 1)
struct MetalRelPosBiasProjArgs {
  device const float* r_clipped;
  device const float* rel_bias_w;
  device float*       rel_bias_out;
  int                 n_rows;
  int                 n_q_heads;
  int                 d_rel;
  int                 rel_extent;
};

kernel void k_metal_relpos_bias_proj_f32(
    constant MetalRelPosBiasProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int row = int(tgid.z);
  const int h = int(tgid.y);
  const int d = int(tgid.x) * 256 + int(tid);
  if (row >= a.n_rows || h >= a.n_q_heads || d >= a.rel_extent) return;

  device const float* rv = a.r_clipped + (ulong(row) * ulong(a.n_q_heads) + ulong(h)) * ulong(a.d_rel);
  device const float* wd = a.rel_bias_w + ulong(d) * ulong(a.d_rel);
  float acc = 0.0f;
  if (a.d_rel == 16) {
    const float4 r0 = *((device const float4*)(rv + 0));
    const float4 r1 = *((device const float4*)(rv + 4));
    const float4 r2 = *((device const float4*)(rv + 8));
    const float4 r3 = *((device const float4*)(rv + 12));
    const float4 w0 = *((device const float4*)(wd + 0));
    const float4 w1 = *((device const float4*)(wd + 4));
    const float4 w2 = *((device const float4*)(wd + 8));
    const float4 w3 = *((device const float4*)(wd + 12));
    acc = dot(r0, w0) + dot(r1, w1) + dot(r2, w2) + dot(r3, w3);
  } else {
    for (int k = 0; k < a.d_rel; ++k) acc = fma(rv[k], wd[k], acc);
  }
  a.rel_bias_out[(ulong(row) * ulong(a.n_q_heads) + ulong(h)) * ulong(a.rel_extent) + ulong(d)] = acc;
}

// Tiled d_rel=16 RelPos Bias Projection: 32 (row,head) x 64 dist per WG in 6 KiB TG (4 WGs/core!).
// Stages BOTH sR[32][16] (2 KiB) AND sW[64][16] (4 KiB, 1 coalesced float4/thread!) -> 32x less rel_bias_w DRAM traffic!
inline void metal_relpos_bias_proj_tiled16_core(
    device const float* r_clipped,
    device const float* rel_bias_w,
    device float*       rel_bias_out,
    int                 total_rh,
    int                 rel_extent,
    int                 active_extent,
    threadgroup float4* sR,  // 32 * 4 = 128 float4 (2,048 B)
    threadgroup float4* sW,  // 64 * 4 = 256 float4 (4,096 B)
    uint3               tgid,
    uint                tid) {
  const int d_base = int(tgid.x) * 64;
  const int rh_base = int(tgid.y) * 32;
  if (d_base >= active_extent || rh_base >= total_rh) return;

  // 256 threads load 64 x 16 = 256 float4 of rel_bias_w (1 coalesced float4/thread!).
  {
    const int ld = int(tid >> 2u);
    const int k4 = int(tid & 3u);
    const int gd = d_base + ld;
    sW[ld * 4 + k4] = (gd < active_extent)
        ? *((device const float4*)(rel_bias_w + ulong(gd) * 16ul + ulong(k4 * 4)))
        : float4(0.0f);
  }
  // First 128 threads load 32 x 16 = 128 float4 of r_clipped.
  if (tid < 128u) {
    const int lrh = int(tid >> 2u);
    const int k4  = int(tid & 3u);
    const int grh = rh_base + lrh;
    sR[lrh * 4 + k4] = (grh < total_rh)
        ? *((device const float4*)(r_clipped + ulong(grh) * 16ul + ulong(k4 * 4)))
        : float4(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 256 threads = 16 (rh pairs) x 16 (dist quads) -> each thread computes 2x4 = 8 outputs!
  const int tr = int(tid >> 4u) * 2;   // 0, 2, ..., 30
  const int td = int(tid & 15u) * 4;   // 0, 4, ..., 60
  const int grh0 = rh_base + tr;
  const int grh1 = grh0 + 1;

  const float4 r0_0 = sR[(tr + 0) * 4 + 0];
  const float4 r0_1 = sR[(tr + 0) * 4 + 1];
  const float4 r0_2 = sR[(tr + 0) * 4 + 2];
  const float4 r0_3 = sR[(tr + 0) * 4 + 3];
  const float4 r1_0 = sR[(tr + 1) * 4 + 0];
  const float4 r1_1 = sR[(tr + 1) * 4 + 1];
  const float4 r1_2 = sR[(tr + 1) * 4 + 2];
  const float4 r1_3 = sR[(tr + 1) * 4 + 3];

  float4 o0, o1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 w0 = sW[(td + j) * 4 + 0];
    const float4 w1 = sW[(td + j) * 4 + 1];
    const float4 w2 = sW[(td + j) * 4 + 2];
    const float4 w3 = sW[(td + j) * 4 + 3];
    o0[j] = (dot(r0_0, w0) + dot(r0_1, w1)) + (dot(r0_2, w2) + dot(r0_3, w3));
    o1[j] = (dot(r1_0, w0) + dot(r1_1, w1)) + (dot(r1_2, w2) + dot(r1_3, w3));
  }

  const int gd0 = d_base + td;
  if (gd0 + 4 <= active_extent) {
    if (grh0 < total_rh) {
      *((device float4*)(rel_bias_out + ulong(grh0) * ulong(rel_extent) + ulong(gd0))) = o0;
    }
    if (grh1 < total_rh) {
      *((device float4*)(rel_bias_out + ulong(grh1) * ulong(rel_extent) + ulong(gd0))) = o1;
    }
  } else {
    for (int j = 0; j < 4; ++j) {
      if (gd0 + j < active_extent) {
        if (grh0 < total_rh) rel_bias_out[ulong(grh0) * ulong(rel_extent) + ulong(gd0 + j)] = o0[j];
        if (grh1 < total_rh) rel_bias_out[ulong(grh1) * ulong(rel_extent) + ulong(gd0 + j)] = o1[j];
      }
    }
  }
}

// Grid: (ceil(rel_extent / 64), ceil(total_rh / 32), 1), Block: (256, 1, 1)
struct MetalRelPosBiasProjTiled16Args {
  device const float* r_clipped;
  device const float* rel_bias_w;
  device float*       rel_bias_out;
  int                 total_rh;
  int                 rel_extent;
};

kernel void k_metal_relpos_bias_proj_tiled16_f32(
    constant MetalRelPosBiasProjTiled16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  threadgroup float4 sR[128]; // 2,048 B
  threadgroup float4 sW[256]; // 4,096 B -> 6 KiB total (4 WGs/core!)
  metal_relpos_bias_proj_tiled16_core(
      a.r_clipped, a.rel_bias_w, a.rel_bias_out,
      a.total_rh, a.rel_extent, a.rel_extent, sR, sW, tgid, tid);
}

// Bounded Tiled d_rel=16 RelPos Bias Projection: bounds decode extent to min(rel_extent, max_pos + 1)!
// Grid: (ceil(active_extent / 64), ceil(total_rh / 32), 1), Block: (256, 1, 1)
struct MetalRelPosBiasProjTiled16BoundedArgs {
  device const float* r_clipped;
  device const float* rel_bias_w;
  device float*       rel_bias_out;
  int                 total_rh;
  int                 rel_extent;
  int                 active_extent;
};

kernel void k_metal_relpos_bias_proj_tiled16_bounded_f32(
    constant MetalRelPosBiasProjTiled16BoundedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  threadgroup float4 sR[128]; // 2,048 B
  threadgroup float4 sW[256]; // 4,096 B -> 6 KiB total (4 WGs/core!)
  const int act = min(a.active_extent, a.rel_extent);
  metal_relpos_bias_proj_tiled16_core(
      a.r_clipped, a.rel_bias_w, a.rel_bias_out,
      a.total_rh, a.rel_extent, act, sR, sW, tgid, tid);
}

// ---------------------------------------------------------------------------
// 5. MoE Weighted Reduce & Fused MoE Reduce + ShortConv4 (+ Residual)
// ---------------------------------------------------------------------------

// Grid: (ceil(D / 256), n_spans, 1), Block: (256, 1, 1)
// Handles hist_trace == nullptr fast skip and both F32/BF16 slot_out!
struct MetalMoeReduceSconvDecodeArgs {
  device const uchar*                  slot_out_ptr;  // float* or ushort* (when slot_is_bf16 != 0)
  device const float*                  topk_weights;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       hist_trace;
  int                                  n_visits;
  int                                  visit;
  int                                  D;
  int                                  top_k;
  int                                  slot_is_bf16;
};

kernel void k_metal_moe_reduce_sconv_decode_f32(
    constant MetalMoeReduceSconvDecodeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.D) return;

  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const ulong ch = ulong(a.D);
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

  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  device const float* slot_f32 = (device const float*)a.slot_out_ptr;
  device const ushort* slot_bf16 = (device const ushort*)a.slot_out_ptr;

  for (int r = 0; r < sp.n_rows; ++r) {
    const int row = sp.row_offset + r;
    float xc = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
      const int slot = row * a.top_k + k;
      const ulong off = ulong(slot) * ch + ulong(c);
      const float sv = (a.slot_is_bf16 != 0) ? bf16_to_f32(slot_bf16[off]) : slot_f32[off];
      xc = fma(a.topk_weights[slot], sv, xc);
    }
    const float conv = bw.x * bf16_to_f32(t0) + bw.y * bf16_to_f32(t1) +
                       bw.z * bf16_to_f32(t2) + bw.w * xc + xc;
    a.y_out[ulong(row) * ch + ulong(c)] += conv * kMetalShortConvInvSqrt5;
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

// Grid: (ceil((D/4) / 256), ceil(max_pf_rows / rows_per_wg), n_spans), Block: (256, 1, 1)
struct MetalMoeReduceSconvPrefillArgs {
  device const uchar*                  slot_out_ptr;
  device const float*                  topk_weights;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const ushort*                 hist_live;
  int                                  n_visits;
  int                                  visit;
  int                                  D;
  int                                  top_k;
  int                                  rows_per_wg;
  int                                  slot_is_bf16;
};

inline float4 metal_moe_sconv_eval_row4(
    constant MetalMoeReduceSconvPrefillArgs& a,
    device const float* slot_f32,
    device const ushort* slot_bf16,
    ulong h_base,
    ulong ch,
    int row_offset,
    int c0,
    int rel) {
  if (rel < 0) {
    const uint2 u = *((device const uint2*)(a.hist_live + h_base + ulong(rel + 3) * ch + ulong(c0)));
    return float4(bf16_to_f32(ushort(u.x & 0xffffu)), bf16_to_f32(ushort(u.x >> 16u)),
                  bf16_to_f32(ushort(u.y & 0xffffu)), bf16_to_f32(ushort(u.y >> 16u)));
  }
  const int row = row_offset + rel;
  float4 xc = float4(0.0f);
  if (a.top_k == 8) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int slot = row * 8 + k;
      const float w = a.topk_weights[slot];
      const ulong off = ulong(slot) * ch + ulong(c0);
      if (a.slot_is_bf16 != 0) {
        const uint2 sv = *((device const uint2*)(slot_bf16 + off));
        xc.x = fma(w, bf16_to_f32(ushort(sv.x & 0xffffu)), xc.x);
        xc.y = fma(w, bf16_to_f32(ushort(sv.x >> 16u)), xc.y);
        xc.z = fma(w, bf16_to_f32(ushort(sv.y & 0xffffu)), xc.z);
        xc.w = fma(w, bf16_to_f32(ushort(sv.y >> 16u)), xc.w);
      } else {
        xc = fma(float4(w), *((device const float4*)(slot_f32 + off)), xc);
      }
    }
    return xc;
  }
  for (int k = 0; k < a.top_k; ++k) {
    const int slot = row * a.top_k + k;
    const float w = a.topk_weights[slot];
    const ulong off = ulong(slot) * ch + ulong(c0);
    if (a.slot_is_bf16 != 0) {
      const uint2 sv = *((device const uint2*)(slot_bf16 + off));
      xc.x = fma(w, bf16_to_f32(ushort(sv.x & 0xffffu)), xc.x);
      xc.y = fma(w, bf16_to_f32(ushort(sv.x >> 16u)), xc.y);
      xc.z = fma(w, bf16_to_f32(ushort(sv.y & 0xffffu)), xc.z);
      xc.w = fma(w, bf16_to_f32(ushort(sv.y >> 16u)), xc.w);
    } else {
      xc = fma(float4(w), *((device const float4*)(slot_f32 + off)), xc);
    }
  }
  return xc;
}

kernel void k_metal_moe_reduce_sconv_prefill_f32(
    constant MetalMoeReduceSconvPrefillArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.z);
  const int r0 = int(tgid.y) * a.rows_per_wg;
  const int c4 = int(tgid.x) * 256 + int(tid);
  const int ch4 = a.D >> 2;
  if (sp_idx >= a.n_spans || c4 >= ch4) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const int c0 = c4 << 2;
  const ulong ch = ulong(a.D);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  device const float* slot_f32 = (device const float*)a.slot_out_ptr;
  device const ushort* slot_bf16 = (device const ushort*)a.slot_out_ptr;

  float4 x0 = metal_moe_sconv_eval_row4(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c0, r0 - 3);
  float4 x1 = metal_moe_sconv_eval_row4(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c0, r0 - 2);
  float4 x2 = metal_moe_sconv_eval_row4(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c0, r0 - 1);
  const float4 bw0 = *((device const float4*)(a.weight_c4 + ulong(c0 + 0) * 4ul));
  const float4 bw1 = *((device const float4*)(a.weight_c4 + ulong(c0 + 1) * 4ul));
  const float4 bw2 = *((device const float4*)(a.weight_c4 + ulong(c0 + 2) * 4ul));
  const float4 bw3 = *((device const float4*)(a.weight_c4 + ulong(c0 + 3) * 4ul));
  const int r_end = min(r0 + a.rows_per_wg, sp.n_rows);

  for (int r = r0; r < r_end; ++r) {
    const float4 x3 = metal_moe_sconv_eval_row4(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c0, r);
    const float4 val = float4(
        (bw0.x * x0.x + bw0.y * x1.x + bw0.z * x2.x + bw0.w * x3.x + x3.x) * kMetalShortConvInvSqrt5,
        (bw1.x * x0.y + bw1.y * x1.y + bw1.z * x2.y + bw1.w * x3.y + x3.y) * kMetalShortConvInvSqrt5,
        (bw2.x * x0.z + bw2.y * x1.z + bw2.z * x2.z + bw2.w * x3.z + x3.z) * kMetalShortConvInvSqrt5,
        (bw3.x * x0.w + bw3.y * x1.w + bw3.z * x2.w + bw3.w * x3.w + x3.w) * kMetalShortConvInvSqrt5);
    const ulong dst_off = ulong(sp.row_offset + r) * ch + ulong(c0);
    *((device float4*)(a.y_out + dst_off)) += val;
    x0 = x1; x1 = x2; x2 = x3;
  }
}

// Grid: (ceil(D / 256), n_spans, 1), Block: (256, 1, 1)
// Commits both hist_live (last 3 taps) and optional prefix-cache ring buffer tail_hist!
struct MetalMoeReduceSconvCommitArgs {
  device const uchar*                  slot_out_ptr;
  device const float*                  topk_weights;
  device const MetalShortConvSpanDesc* spans;
  device const MetalQrkvRowMeta*       row_meta;
  int                                  n_spans;
  device ushort*                       hist_live;
  device ushort*                       tail_hist;
  int                                  tail_cap;
  int                                  n_visits;
  int                                  visit;
  int                                  D;
  int                                  top_k;
  int                                  slot_is_bf16;
};

inline ushort metal_moe_sconv_commit_tap(
    constant MetalMoeReduceSconvCommitArgs& a,
    device const float* slot_f32,
    device const ushort* slot_bf16,
    ulong h_base,
    ulong ch,
    int row_offset,
    int c,
    int rel) {
  if (rel < 0) return a.hist_live[h_base + ulong(rel + 3) * ch + ulong(c)];
  const int row = row_offset + rel;
  float xc = 0.0f;
  for (int k = 0; k < a.top_k; ++k) {
    const int slot = row * a.top_k + k;
    const ulong off = ulong(slot) * ch + ulong(c);
    const float sv = (a.slot_is_bf16 != 0) ? bf16_to_f32(slot_bf16[off]) : slot_f32[off];
    xc = fma(a.topk_weights[slot], sv, xc);
  }
  return f32_to_bf16(xc);
}

kernel void k_metal_moe_reduce_sconv_commit_f32(
    constant MetalMoeReduceSconvCommitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.D) return;
  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const ulong ch = ulong(a.D);
  const ulong h_base = (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.visit)) * 3ul * ch;
  device const float* slot_f32 = (device const float*)a.slot_out_ptr;
  device const ushort* slot_bf16 = (device const ushort*)a.slot_out_ptr;

  const ushort t0 = metal_moe_sconv_commit_tap(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c, sp.n_rows - 3);
  const ushort t1 = metal_moe_sconv_commit_tap(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c, sp.n_rows - 2);
  const ushort t2 = metal_moe_sconv_commit_tap(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c, sp.n_rows - 1);
  a.hist_live[h_base + 0ul * ch + ulong(c)] = t0;
  a.hist_live[h_base + 1ul * ch + ulong(c)] = t1;
  a.hist_live[h_base + 2ul * ch + ulong(c)] = t2;

  if (a.tail_hist == nullptr || a.tail_cap <= 0 || a.row_meta == nullptr) return;
  const int first_pos = a.row_meta[sp.row_offset].pos;
  const int r_beg = (sp.n_rows > a.tail_cap) ? (sp.n_rows - a.tail_cap) : 0;
  for (int r = r_beg; r < sp.n_rows; ++r) {
    const int pos = first_pos + r;
    const int t_idx = pos % a.tail_cap;
    const ulong dst =
        ((ulong(sp.slot) * ulong(a.tail_cap) + ulong(t_idx)) * ulong(a.n_visits) +
         ulong(a.visit)) * ch + ulong(c);
    a.tail_hist[dst] = metal_moe_sconv_commit_tap(a, slot_f32, slot_bf16, h_base, ch, sp.row_offset, c, r);
  }
}

// Standalone MoE weighted reduce (no ShortConv4): Y[m, d] = sum_k w[m, k] * slot_out[m*K+k, d].
// Grid: (ceil((D/4)/256) when (D&3)==0 else ceil(D/256), M, 1), Block: (256, 1, 1)
struct MetalMoeReduceArgs {
  device const uchar* slot_out_ptr;
  device const float* topk_weights;
  device float*       Y;
  int                 M;
  int                 D;
  int                 top_k;
  int                 slot_is_bf16;
};

kernel void k_metal_moe_reduce_f32(
    constant MetalMoeReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  if (m >= a.M) return;
  device const float* slot_f32 = (device const float*)a.slot_out_ptr;
  device const ushort* slot_bf16 = (device const ushort*)a.slot_out_ptr;

  if ((a.D & 3) == 0) {
    const int d4 = int(tgid.x) * 256 + int(tid);
    const int D4 = a.D >> 2;
    if (d4 >= D4) return;
    float4 acc = float4(0.0f);
    for (int k = 0; k < a.top_k; ++k) {
      const int slot = m * a.top_k + k;
      const float w = a.topk_weights[slot];
      if (a.slot_is_bf16 != 0) {
        const uint2 v = ((device const uint2*)(slot_bf16 + ulong(slot) * ulong(a.D)))[d4];
        acc.x = fma(w, bf16_to_f32(ushort(v.x & 0xffffu)), acc.x);
        acc.y = fma(w, bf16_to_f32(ushort(v.x >> 16u)), acc.y);
        acc.z = fma(w, bf16_to_f32(ushort(v.y & 0xffffu)), acc.z);
        acc.w = fma(w, bf16_to_f32(ushort(v.y >> 16u)), acc.w);
      } else {
        const float4 v = ((device const float4*)(slot_f32 + ulong(slot) * ulong(a.D)))[d4];
        acc = fma(float4(w), v, acc);
      }
    }
    ((device float4*)(a.Y + ulong(m) * ulong(a.D)))[d4] = acc;
    return;
  }
  const int d = int(tgid.x) * 256 + int(tid);
  if (d >= a.D) return;
  float acc = 0.0f;
  for (int k = 0; k < a.top_k; ++k) {
    const int slot = m * a.top_k + k;
    const ulong off = ulong(slot) * ulong(a.D) + ulong(d);
    const float sv = (a.slot_is_bf16 != 0) ? bf16_to_f32(slot_bf16[off]) : slot_f32[off];
    acc = fma(a.topk_weights[slot], sv, acc);
  }
  a.Y[ulong(m) * ulong(a.D) + ulong(d)] = acc;
}

// ---------------------------------------------------------------------------
// 6. Router & MoE Ticket Builder Kernels (Inkwell Ragged <= 256 & Vellum 128)
// ---------------------------------------------------------------------------

// Fused M=1 Top-8 Sigmoid+Bias Router + Direct Ticket Builder (1..256 experts, 1 simdgroup).
// Grid: (1, 1, 1), Block: (32, 1, 1)
struct MetalRouterTop8TicketsM1RaggedArgs {
  device const float*           logits;
  device const float*           bias;
  int                           n_experts;
  device int*                   topk_ids;
  device float*                 topk_weights;
  device int*                   bucket_token;
  device int*                   bucket_slot;
  device MetalExpertTileTicket* tickets;
  device int*                   num_tickets;
  float                         route_scale;
};

kernel void k_metal_router_top8_tickets_m1_ragged(
    constant MetalRouterTop8TicketsM1RaggedArgs& a [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]]) {
  float p[8];
  float sc[8];
  for (int r = 0; r < 8; ++r) {
    const int e = int(lane) + r * 32;
    if (e < a.n_experts) {
      float pv = 1.0f / (1.0f + exp(-a.logits[e]));
      if (!(pv == pv)) pv = 0.0f;
      p[r] = pv;
      float s = pv + ((a.bias != nullptr) ? a.bias[e] : 0.0f);
      if (!(s == s)) s = -1e29f;
      sc[r] = s;
    } else {
      p[r] = 0.0f;
      sc[r] = -1e30f;
    }
  }

  float sum_p = 0.0f;
  int my_cid = 0;
  float my_cp = 0.0f;
  for (int k = 0; k < 8; ++k) {
    float bv = sc[0];
    int bi = int(lane);
    for (int r = 1; r < 8; ++r) {
      if (sc[r] > bv) {
        bv = sc[r];
        bi = int(lane) + r * 32;
      }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    const int win_lane = bi & 31;
    const int win_r = bi >> 5;
    float local_win_p = 0.0f;
    if (int(lane) == win_lane) {
      for (int r = 0; r < 8; ++r) {
        if (r == win_r) {
          local_win_p = p[r];
          sc[r] = -1e30f;
        }
      }
    }
    const float win_p = simd_shuffle(local_win_p, ushort(win_lane));
    sum_p += win_p;
    if (int(lane) == k) {
      my_cid = bi;
      my_cp = win_p;
    }
  }
  if (lane < 8u) {
    const float inv = (sum_p > 0.0f) ? (a.route_scale / sum_p) : 0.0f;
    a.topk_ids[lane] = my_cid;
    a.topk_weights[lane] = my_cp * inv;
    a.bucket_token[lane] = 0;
    a.bucket_slot[lane] = int(lane);
    a.tickets[lane] = MetalExpertTileTicket{my_cid, int(lane), 1};
    if (lane == 0u) a.num_tickets[0] = 8;
  }
}

// General Ragged Top-K (<= 8) Sigmoid+Bias Router for arbitrary M (1..256 experts).
// Grid: (M, 1, 1), Block: (256, 1, 1)
struct MetalRouterTop8SigmoidBiasRaggedArgs {
  device const float* logits;
  device const float* bias;
  device int*         topk_ids;
  device float*       topk_weights;
  int                 M;
  int                 n_experts;
  int                 top_k;
  float               route_scale;
};

kernel void k_metal_router_top8_sigmoid_bias_ragged(
    constant MetalRouterTop8SigmoidBiasRaggedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.n_experts <= 0 || a.n_experts > 256 || a.top_k <= 0 || a.top_k > 8) return;
  const int e = int(tid);

  threadgroup float s_prob[256];
  threadgroup float s_wmax[8];
  threadgroup int   s_wid[8];
  threadgroup int   s_chosen[8];

  float my_sc = -INFINITY;
  if (e < a.n_experts) {
    const float lg = a.logits[ulong(m) * ulong(a.n_experts) + ulong(e)];
    float p = 1.0f / (1.0f + exp(-lg));
    if (!(p == p)) p = 0.0f;
    s_prob[e] = p;
    my_sc = p + ((a.bias != nullptr) ? a.bias[e] : 0.0f);
    if (!(my_sc == my_sc)) my_sc = -1e29f;
  } else {
    s_prob[e] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < a.top_k; ++k) {
    float bv = my_sc;
    int bi = e;
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      s_wmax[sg] = bv;
      s_wid[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
      float gv = s_wmax[0];
      int gi = s_wid[0];
      for (int w = 1; w < 8; ++w) {
        if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) {
          gv = s_wmax[w];
          gi = s_wid[w];
        }
      }
      s_chosen[k] = gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == s_chosen[k]) my_sc = -INFINITY;
  }

  if (e == 0) {
    float sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) sum += s_prob[s_chosen[k]];
    const float inv = (sum > 0.0f) ? (a.route_scale / sum) : 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
      const int cid = s_chosen[k];
      a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(k)] = cid;
      a.topk_weights[ulong(m) * ulong(a.top_k) + ulong(k)] = s_prob[cid] * inv;
    }
  }
}

// Fused Multi-Row (M <= 32) Top-8 Sigmoid+Bias Ragged Router + Parallel Bucket & Ticket Builder.
// Grid: (1, 1, 1), Block: (256, 1, 1)
struct MetalRouterTop8TicketsMultiArgs {
  device const float*           logits;
  device const float*           bias;
  int                           M;
  int                           n_experts;
  int                           tile_rows;
  int                           max_tickets;
  float                         route_scale;
  device int*                   topk_ids;
  device float*                 topk_weights;
  device int*                   expert_offsets;
  device int*                   bucket_token;
  device int*                   bucket_slot;
  device MetalExpertTileTicket* tickets;
  device int*                   num_tickets;
  device int*                   slot_to_bucket;
};

kernel void k_metal_router_top8_tickets_multi(
    constant MetalRouterTop8TicketsMultiArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (tgid.x != 0u) return;
  const int itid = int(tid);
  const int total = a.M * 8;

  threadgroup atomic_int s_cnt[256];
  threadgroup int        s_off[257];
  threadgroup atomic_int s_cur[256];
  threadgroup int        s_topk[256];
  threadgroup int        s_wsum[8];
  threadgroup int        s_twsum[8];
  threadgroup int        s_nt;

  atomic_store_explicit(&s_cnt[itid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float b_reg[8];
  for (int r = 0; r < 8; ++r) {
    const int e = int(lane) + r * 32;
    b_reg[r] = (a.bias != nullptr && e < a.n_experts) ? a.bias[e] : 0.0f;
  }

  for (int m = int(sg); m < a.M; m += 8) {
    device const float* row_lg = a.logits + ulong(m) * ulong(a.n_experts);
    float p[8];
    float sc[8];
    for (int r = 0; r < 8; ++r) {
      const int e = int(lane) + r * 32;
      if (e < a.n_experts) {
        float pv = 1.0f / (1.0f + exp(-row_lg[e]));
        if (!(pv == pv)) pv = 0.0f;
        p[r] = pv;
        float s = pv + b_reg[r];
        if (!(s == s)) s = -1e29f;
        sc[r] = s;
      } else {
        p[r] = 0.0f;
        sc[r] = -1e30f;
      }
    }

    float sum_p = 0.0f;
    int my_cid = 0;
    float my_cp = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float bv = sc[0];
      int bi = int(lane);
      for (int r = 1; r < 8; ++r) {
        if (sc[r] > bv) {
          bv = sc[r];
          bi = int(lane) + r * 32;
        }
      }
      for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const int win_lane = bi & 31;
      const int win_r = bi >> 5;
      float local_win_p = 0.0f;
      if (int(lane) == win_lane) {
        for (int r = 0; r < 8; ++r) {
          if (r == win_r) {
            local_win_p = p[r];
            sc[r] = -1e30f;
          }
        }
      }
      const float win_p = simd_shuffle(local_win_p, ushort(win_lane));
      sum_p += win_p;
      if (int(lane) == k) {
        my_cid = bi;
        my_cp = win_p;
      }
    }
    if (lane < 8u) {
      const float inv = (sum_p > 0.0f) ? (a.route_scale / sum_p) : 0.0f;
      const int slot = m * 8 + int(lane);
      a.topk_ids[slot] = my_cid;
      a.topk_weights[slot] = my_cp * inv;
      s_topk[slot] = my_cid;
      if (my_cid >= 0 && my_cid < a.n_experts && my_cid < 256) {
        atomic_fetch_add_explicit(&s_cnt[my_cid], 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c = (itid < a.n_experts) ? atomic_load_explicit(&s_cnt[itid], memory_order_relaxed) : 0;
  int v = c;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(v, off);
    if (lane >= uint(off)) v += up;
  }
  if (lane == 31u) s_wsum[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_wsum[w];
      s_wsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int end = v + s_wsum[sg];
  const int beg = end - c;
  atomic_store_explicit(&s_cur[itid], beg, memory_order_relaxed);
  s_off[itid] = beg;
  if (itid == 255) s_off[256] = end;

  const int t_cnt = (itid < a.n_experts && c > 0) ? ((c + a.tile_rows - 1) / a.tile_rows) : 0;
  int tv = t_cnt;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(tv, off);
    if (lane >= uint(off)) tv += up;
  }
  if (lane == 31u) s_twsum[sg] = tv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_twsum[w];
      s_twsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int t_end = tv + s_twsum[sg];
  const int t_beg = t_end - t_cnt;
  if (itid == 255) {
    const int nt = min(t_end, a.max_tickets);
    s_nt = nt;
    a.num_tickets[0] = nt;
  }
  for (int k = 0; k < t_cnt; ++k) {
    if (t_beg + k < a.max_tickets) {
      const int pos = beg + k * a.tile_rows;
      const int cnt = min(end - pos, a.tile_rows);
      a.tickets[t_beg + k] = MetalExpertTileTicket{itid, pos, cnt};
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.expert_offsets != nullptr) {
    if (itid <= a.n_experts) a.expert_offsets[itid] = s_off[itid];
    if (itid == 0 && a.n_experts == 256) a.expert_offsets[256] = s_off[256];
  }

  if (itid < total) {
    const int e = s_topk[itid];
    if (e >= 0 && e < a.n_experts && e < 256) {
      const int dst = atomic_fetch_add_explicit(&s_cur[e], 1, memory_order_relaxed);
      a.bucket_token[dst] = itid >> 3;
      a.bucket_slot[dst] = itid;
      if (a.slot_to_bucket != nullptr) a.slot_to_bucket[itid] = dst;
    }
  }

  const int nt = s_nt;
  for (int i = nt + itid; i < a.max_tickets; i += 256) {
    a.tickets[i] = MetalExpertTileTicket{0, 0, 0};
  }
}

// Parallel 256-thread GPU expert bucket & striped tile ticket builder (arbitrary M, <= 256 experts).
// Grid: (1, 1, 1), Block: (256, 1, 1)
struct MetalMoeBuildTicketsArgs {
  device const int*             topk_ids;
  int                           M;
  int                           n_experts;
  int                           top_k;
  int                           tile_rows;
  int                           max_tickets;
  device int*                   expert_offsets;
  device int*                   bucket_token;
  device int*                   bucket_slot;
  device MetalExpertTileTicket* tickets;
  device int*                   num_tickets;
  device int*                   slot_to_bucket;
};

kernel void k_metal_moe_build_tickets(
    constant MetalMoeBuildTicketsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (tgid.x != 0u) return;
  const int itid = int(tid);
  const int total = a.M * a.top_k;

  threadgroup atomic_int s_cnt[256];
  threadgroup int        s_off[257];
  threadgroup atomic_int s_cur[256];
  threadgroup int        s_wsum[8];
  threadgroup int        s_twsum[8];
  threadgroup int        s_nt;

  atomic_store_explicit(&s_cnt[itid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = itid; i < total; i += 256) {
    const int e = a.topk_ids[i];
    if (e >= 0 && e < a.n_experts && e < 256) {
      atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c = (itid < a.n_experts) ? atomic_load_explicit(&s_cnt[itid], memory_order_relaxed) : 0;
  int v = c;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(v, off);
    if (lane >= uint(off)) v += up;
  }
  if (lane == 31u) s_wsum[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_wsum[w];
      s_wsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int end = v + s_wsum[sg];
  const int beg = end - c;
  atomic_store_explicit(&s_cur[itid], beg, memory_order_relaxed);
  s_off[itid] = beg;
  if (itid == 255) s_off[256] = end;

  const int t_cnt = (itid < a.n_experts && c > 0) ? ((c + a.tile_rows - 1) / a.tile_rows) : 0;
  int tv = t_cnt;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(tv, off);
    if (lane >= uint(off)) tv += up;
  }
  if (lane == 31u) s_twsum[sg] = tv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_twsum[w];
      s_twsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int t_end = tv + s_twsum[sg];
  const int t_beg = t_end - t_cnt;
  if (itid == 255) {
    const int nt = min(t_end, a.max_tickets);
    s_nt = nt;
    a.num_tickets[0] = nt;
  }
  for (int k = 0; k < t_cnt; ++k) {
    if (t_beg + k < a.max_tickets) {
      const int pos = beg + k * a.tile_rows;
      const int cnt = min(end - pos, a.tile_rows);
      a.tickets[t_beg + k] = MetalExpertTileTicket{itid, pos, cnt};
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.expert_offsets != nullptr) {
    if (itid <= a.n_experts) a.expert_offsets[itid] = s_off[itid];
    if (itid == 0 && a.n_experts == 256) a.expert_offsets[256] = s_off[256];
  }

  for (int slot = itid; slot < total; slot += 256) {
    const int e = a.topk_ids[slot];
    if (e >= 0 && e < a.n_experts && e < 256) {
      const int dst = atomic_fetch_add_explicit(&s_cur[e], 1, memory_order_relaxed);
      a.bucket_token[dst] = slot / a.top_k;
      a.bucket_slot[dst] = slot;
      if (a.slot_to_bucket != nullptr) a.slot_to_bucket[slot] = dst;
    }
  }

  const int nt = s_nt;
  for (int i = nt + itid; i < a.max_tickets; i += 256) {
    a.tickets[i] = MetalExpertTileTicket{0, 0, 0};
  }
}

// ---------------------------------------------------------------------------
// 6b. 40-WG Parallel MoE Ticket Builder (exact HIP ABI match!)
//     Pass 1: k_metal_moe_hist_blocks   Grid (40, 1, 1), Block (256, 1, 1)
//     Pass 2: k_metal_moe_scan_tickets  Grid (1, 1, 1),  Block (256, 1, 1)
//     Pass 3: k_metal_moe_scatter_slots Grid (40, 1, 1), Block (256, 1, 1)
// ---------------------------------------------------------------------------
constant int kMetalMoeParTicketBlocks = 40;

struct MetalMoeHistBlocksArgs {
  device const int* topk_ids;
  int               total;
  int               n_experts;
  device int*       blk_cnts;  // [40 * 256]
};

kernel void k_metal_moe_hist_blocks(
    constant MetalMoeHistBlocksArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int b = int(tgid.x);
  if (b >= kMetalMoeParTicketBlocks) return;
  const int itid = int(tid);

  threadgroup atomic_int s_cnt[256];
  atomic_store_explicit(&s_cnt[itid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int chunk = (a.total + kMetalMoeParTicketBlocks - 1) / kMetalMoeParTicketBlocks;
  const int s_beg = b * chunk;
  const int s_end = min(s_beg + chunk, a.total);
  for (int i = s_beg + itid; i < s_end; i += 256) {
    const int e = a.topk_ids[i];
    if (e >= 0 && e < a.n_experts && e < 256) {
      atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  a.blk_cnts[b * 256 + itid] = atomic_load_explicit(&s_cnt[itid], memory_order_relaxed);
}

struct MetalMoeScanTicketsArgs {
  device int*                   blk_cnts;        // in: [40 * 256] counts, out: [40 * 256] per-block offsets
  int                           n_experts;
  int                           tile_rows;
  int                           max_tickets;
  device int*                   expert_offsets;  // [n_experts + 1] (nullable)
  device MetalExpertTileTicket* tickets;         // [max_tickets]
  device int*                   num_tickets;     // [1]
};

kernel void k_metal_moe_scan_tickets(
    constant MetalMoeScanTicketsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (tgid.x != 0u) return;
  const int itid = int(tid);

  threadgroup int s_wsum[8];
  threadgroup int s_twsum[8];
  threadgroup int s_nt;

  int c = 0;
  if (itid < a.n_experts) {
    for (int b = 0; b < kMetalMoeParTicketBlocks; ++b) {
      c += a.blk_cnts[b * 256 + itid];
    }
  }

  int v = c;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(v, off);
    if (lane >= uint(off)) v += up;
  }
  if (lane == 31u) s_wsum[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_wsum[w];
      s_wsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int end = v + s_wsum[sg];
  const int beg = end - c;

  if (a.expert_offsets != nullptr) {
    if (itid < a.n_experts) a.expert_offsets[itid] = beg;
    if (itid == a.n_experts) a.expert_offsets[itid] = beg;
    if (itid == 255 && a.n_experts == 256) a.expert_offsets[256] = end;
  }

  if (itid < a.n_experts) {
    int run = beg;
    for (int b = 0; b < kMetalMoeParTicketBlocks; ++b) {
      const int cnt_b = a.blk_cnts[b * 256 + itid];
      a.blk_cnts[b * 256 + itid] = run;
      run += cnt_b;
    }
  }

  const int t_cnt = (itid < a.n_experts && c > 0) ? ((c + a.tile_rows - 1) / a.tile_rows) : 0;
  int tv = t_cnt;
  for (ushort off = 1u; off < 32u; off <<= 1u) {
    const int up = simd_shuffle_up(tv, off);
    if (lane >= uint(off)) tv += up;
  }
  if (lane == 31u) s_twsum[sg] = tv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (itid == 0) {
    int acc = 0;
    for (int w = 0; w < 8; ++w) {
      const int cur = s_twsum[w];
      s_twsum[w] = acc;
      acc += cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int t_end = tv + s_twsum[sg];
  const int t_beg = t_end - t_cnt;
  if (itid == 255) {
    const int nt = min(t_end, a.max_tickets);
    s_nt = nt;
    a.num_tickets[0] = nt;
  }
  for (int k = 0; k < t_cnt; ++k) {
    if (t_beg + k < a.max_tickets) {
      const int pos = beg + k * a.tile_rows;
      const int cnt = min(end - pos, a.tile_rows);
      a.tickets[t_beg + k] = MetalExpertTileTicket{itid, pos, cnt};
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int nt = s_nt;
  for (int i = nt + itid; i < a.max_tickets; i += 256) {
    a.tickets[i] = MetalExpertTileTicket{0, 0, 0};
  }
}

struct MetalMoeScatterSlotsArgs {
  device const int* topk_ids;
  int               total;
  int               n_experts;
  int               top_k;
  device const int* blk_offs;        // [40 * 256]
  device int*       bucket_token;
  device int*       bucket_slot;
  device int*       slot_to_bucket;  // nullable
};

kernel void k_metal_moe_scatter_slots(
    constant MetalMoeScatterSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int b = int(tgid.x);
  if (b >= kMetalMoeParTicketBlocks) return;
  const int itid = int(tid);

  threadgroup atomic_int s_cur[256];
  atomic_store_explicit(&s_cur[itid], a.blk_offs[b * 256 + itid], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int chunk = (a.total + kMetalMoeParTicketBlocks - 1) / kMetalMoeParTicketBlocks;
  const int s_beg = b * chunk;
  const int s_end = min(s_beg + chunk, a.total);
  for (int slot = s_beg + itid; slot < s_end; slot += 256) {
    const int e = a.topk_ids[slot];
    if (e >= 0 && e < a.n_experts && e < 256) {
      const int dst = atomic_fetch_add_explicit(&s_cur[e], 1, memory_order_relaxed);
      a.bucket_token[dst] = slot / a.top_k;
      a.bucket_slot[dst] = slot;
      if (a.slot_to_bucket != nullptr) a.slot_to_bucket[slot] = dst;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. SoloSpec Self-Speculative Diffusion Drafting & Tree-Verify Kernels
// ---------------------------------------------------------------------------

// Grid: (ceil(D / 256), M, 1), Block: (256, 1, 1)
struct MetalSoloSpecEmbedBf16Args {
  device const ushort* embd_bf16;
  device const int*    tokens;
  device const int*    carry_counts;
  device const int*    carry_toks;
  device const float*  carry_probs;
  device float*        out;
  int                  M;
  int                  D;
};

kernel void k_metal_solospec_embed_bf16(
    constant MetalSoloSpecEmbedBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int d = int(tgid.x) * 256 + int(tid);
  if (m >= a.M || d >= a.D) return;
  const int ck = (a.carry_counts != nullptr) ? a.carry_counts[m] : 0;
  float val = 0.0f;
  if (ck > 0) {
    const int base = m * kMetalMaxSoloSpecCarryK;
    for (int c = 0; c < ck && c < kMetalMaxSoloSpecCarryK; ++c) {
      const float p = a.carry_probs[base + c];
      if (p > 0.0f) {
        const int tok = a.carry_toks[base + c];
        val = fma(p, bf16_to_f32(a.embd_bf16[ulong(tok) * ulong(a.D) + ulong(d)]), val);
      }
    }
  } else {
    const int tok = a.tokens[m];
    val = bf16_to_f32(a.embd_bf16[ulong(tok) * ulong(a.D) + ulong(d)]);
  }
  a.out[ulong(m) * ulong(a.D) + ulong(d)] = val;
}

// Grid: (ceil(D / 256), M, 1), Block: (256, 1, 1)
struct MetalSoloSpecEmbedQ8Args {
  device const uchar* embd_q8;
  device const int*   tokens;
  device const int*   carry_counts;
  device const int*   carry_toks;
  device const float* carry_probs;
  device float*       out;
  int                 M;
  int                 D;
};

inline float metal_solospec_load_q8_elem(
    device const uchar* embd_q8,
    ulong               row_bytes,
    ulong               blk_off,
    int                 sub,
    int                 tok) {
  device const uchar* blk = embd_q8 + ulong(tok) * row_bytes + blk_off;
  const ushort dbits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
  const float sc = f16_to_f32(dbits);
  return sc * float(char(blk[2 + sub]));
}

kernel void k_metal_solospec_embed_q8_0(
    constant MetalSoloSpecEmbedQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int d = int(tgid.x) * 256 + int(tid);
  if (m >= a.M || d >= a.D) return;
  const ulong row_bytes = ulong(a.D >> 5) * kMetalQ8_0BlockBytes;
  const ulong blk_off = ulong(d >> 5) * kMetalQ8_0BlockBytes;
  const int sub = d & 31;
  const int ck = (a.carry_counts != nullptr) ? a.carry_counts[m] : 0;
  float val = 0.0f;
  if (ck > 0) {
    const int base = m * kMetalMaxSoloSpecCarryK;
    for (int c = 0; c < ck && c < kMetalMaxSoloSpecCarryK; ++c) {
      const float p = a.carry_probs[base + c];
      if (p > 0.0f) {
        val = fma(p, metal_solospec_load_q8_elem(a.embd_q8, row_bytes, blk_off, sub,
                                                 a.carry_toks[base + c]),
                  val);
      }
    }
  } else {
    val = metal_solospec_load_q8_elem(a.embd_q8, row_bytes, blk_off, sub, a.tokens[m]);
  }
  a.out[ulong(m) * ulong(a.D) + ulong(d)] = val;
}

// SoloSpec ShortConv4 kernel supporting TWO exact modes:
//   mode == 0 (Draft read-only): reads committed hist_live[slot, read_visit], runs causal
//     conv over the B-token draft block, writes y_out, NEVER mutates hist_live or hist_trace.
//   mode == 1 (Tree verify): reads committed hist_live[slot, read_visit], saves rollback slot 0,
//     walks tree_parents[row0 + u] for branch-isolated 4-tap conv per node u, and saves each
//     node's post-node 3-tap ring into hist_trace[slot, write_visit, u + 1].
// Grid: (ceil(channels / 256), n_spans, 1), Block: (256, 1, 1)
struct MetalShortConv4SoloSpecArgs {
  device const float*                  x_in;
  device float*                        y_out;
  device const float*                  weight_c4;
  device const float*                  dyn_w;
  int                                  head_dim;
  device const MetalShortConvSpanDesc* spans;
  device const char*                   tree_parents;
  int                                  n_spans;
  device const ushort*                 hist_live;
  device ushort*                       hist_trace;
  int                                  n_visits;
  int                                  read_visit;
  int                                  write_visit;
  int                                  channels;
  int                                  mode;
  int                                  add_to_out;
};

kernel void k_metal_shortconv4_solospec_f32(
    constant MetalShortConv4SoloSpecArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  if (sp_idx >= a.n_spans || c >= a.channels) return;

  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const ulong ch = ulong(a.channels);
  const ulong h_base =
      (ulong(sp.slot) * ulong(a.n_visits) + ulong(a.read_visit)) * 3ul * ch;
  const ushort init_t0 = a.hist_live[h_base + 0ul * ch + ulong(c)];
  const ushort init_t1 = a.hist_live[h_base + 1ul * ch + ulong(c)];
  const ushort init_t2 = a.hist_live[h_base + 2ul * ch + ulong(c)];
  const float4 bw = *((device const float4*)(a.weight_c4 + ulong(c) * 4ul));
  const int kv_h = (a.dyn_w != nullptr && a.head_dim > 0) ? (c / a.head_dim) : 0;
  const int n_kv = (a.dyn_w != nullptr && a.head_dim > 0) ? (a.channels / a.head_dim) : 0;
  const float inv_norm = (a.dyn_w != nullptr) ? (1.0f / 3.0f) : kMetalShortConvInvSqrt5;

  if (a.mode == 1 && a.hist_trace != nullptr) {
    const ulong tr0 =
        ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.write_visit)) * kMetalSconvTraceSlots + 0ul) *
        3ul * ch;
    a.hist_trace[tr0 + 0ul * ch + ulong(c)] = init_t0;
    a.hist_trace[tr0 + 1ul * ch + ulong(c)] = init_t1;
    a.hist_trace[tr0 + 2ul * ch + ulong(c)] = init_t2;
  }

  if (a.mode == 0) {
    ushort t0 = init_t0, t1 = init_t1, t2 = init_t2;
    for (int r = 0; r < sp.n_rows; ++r) {
      const int row = sp.row_offset + r;
      const ulong row_off = ulong(row) * ch + ulong(c);
      const float xc = a.x_in[row_off];
      float w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
      if (a.dyn_w != nullptr) {
        const float4 dw = *((device const float4*)(
            a.dyn_w + (ulong(row) * ulong(n_kv) + ulong(kv_h)) * 4ul));
        w3 += dw.x; w2 += dw.y; w1 += dw.z; w0 += dw.w;
      }
      const float conv = w0 * bf16_to_f32(t0) + w1 * bf16_to_f32(t1) +
                         w2 * bf16_to_f32(t2) + w3 * xc;
      const float val = (conv + xc) * inv_norm;
      if (a.add_to_out != 0) a.y_out[row_off] += val;
      else a.y_out[row_off] = val;
      t0 = t1;
      t1 = t2;
      t2 = f32_to_bf16(xc);
    }
    return;
  }

  // mode == 1: exact branch-isolated tree ShortConv4.
  for (int u = 0; u < sp.n_rows; ++u) {
    const int p1 = (a.tree_parents != nullptr) ? int(a.tree_parents[sp.row_offset + u]) : (u - 1);
    const int p2 = (p1 >= 0)
                       ? ((a.tree_parents != nullptr) ? int(a.tree_parents[sp.row_offset + p1]) : (p1 - 1))
                       : -1;
    const int p3 = (p2 >= 0)
                       ? ((a.tree_parents != nullptr) ? int(a.tree_parents[sp.row_offset + p2]) : (p2 - 1))
                       : -1;
    ushort t0 = init_t0, t1 = init_t1, t2 = init_t2;
    if (p1 < 0) {
      // Root node: uses committed (init_t0, init_t1, init_t2).
    } else if (p2 < 0) {
      t0 = init_t1;
      t1 = init_t2;
      t2 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p1) * ch + ulong(c)]);
    } else if (p3 < 0) {
      t0 = init_t2;
      t1 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p2) * ch + ulong(c)]);
      t2 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p1) * ch + ulong(c)]);
    } else {
      t0 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p3) * ch + ulong(c)]);
      t1 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p2) * ch + ulong(c)]);
      t2 = f32_to_bf16(a.x_in[ulong(sp.row_offset + p1) * ch + ulong(c)]);
    }
    const int row = sp.row_offset + u;
    const ulong row_off = ulong(row) * ch + ulong(c);
    const float xc = a.x_in[row_off];
    float w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
    if (a.dyn_w != nullptr) {
      const float4 dw = *((device const float4*)(
          a.dyn_w + (ulong(row) * ulong(n_kv) + ulong(kv_h)) * 4ul));
      w3 += dw.x; w2 += dw.y; w1 += dw.z; w0 += dw.w;
    }
    const float conv = w0 * bf16_to_f32(t0) + w1 * bf16_to_f32(t1) +
                       w2 * bf16_to_f32(t2) + w3 * xc;
    const float val = (conv + xc) * inv_norm;
    if (a.add_to_out != 0) a.y_out[row_off] += val;
    else a.y_out[row_off] = val;

    if (a.hist_trace != nullptr) {
      const ulong tr_base =
          ((ulong(sp.slot) * ulong(a.n_visits) + ulong(a.write_visit)) * kMetalSconvTraceSlots +
           ulong(u + 1)) * 3ul * ch;
      a.hist_trace[tr_base + 0ul * ch + ulong(c)] = t1;
      a.hist_trace[tr_base + 1ul * ch + ulong(c)] = t2;
      a.hist_trace[tr_base + 2ul * ch + ulong(c)] = f32_to_bf16(xc);
    }
  }
}

// Block-shared MoE routing for SoloSpec draft pass (depth-weighted pool + early-row reserve
// + eta gate renormalization). Supports up to 512 experts within ~2.1 KiB threadgroup memory.
// Grid: (n_spans, 1, 1), Block: (256, 1, 1)
struct MetalSoloSpecSharedRouteArgs {
  device const float*                  router_logits;
  device const float*                  router_bias;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  int                                  n_experts;
  int                                  top_k;
  float                                eta;
  float                                route_scale;
  device int*                          topk_ids;
  device float*                        topk_weights;
};

inline void metal_solospec_pick_parallel(
    int                 row_idx,
    bool                use_pool,
    int                 want,
    int                 B,
    int                 Ke,
    int                 itid,
    int                 e0,
    int                 e1,
    int                 n_experts,
    float               b0,
    float               b1,
    float               pool0,
    float               pool1,
    float4              rho0,
    float4              rho1,
    thread bool&        used0,
    thread bool&        used1,
    threadgroup float*  s_red_v,
    threadgroup int*    s_red_i,
    threadgroup int*    s_sel,
    threadgroup int&    s_cnt) {
  if (!use_pool && row_idx >= B) return;
  const float r0_val = (row_idx == 0) ? rho0.x : ((row_idx == 1) ? rho0.y : ((row_idx == 2) ? rho0.z : rho0.w));
  const float r1_val = (row_idx == 0) ? rho1.x : ((row_idx == 1) ? rho1.y : ((row_idx == 2) ? rho1.z : rho1.w));
  for (int w = 0; w < want; ++w) {
    if (s_cnt >= Ke) break;
    float v = -1e30f;
    int ei = -1;
    if (e0 < n_experts && !used0) {
      const float cand = use_pool ? pool0 : (r0_val + b0);
      v = cand;
      ei = e0;
    }
    if (e1 < n_experts && !used1) {
      const float cand = use_pool ? pool1 : (r1_val + b1);
      if (ei < 0 || cand > v || (cand == v && e1 < ei)) {
        v = cand;
        ei = e1;
      }
    }
    s_red_v[itid] = v;
    s_red_i[itid] = ei;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
      if (itid < off) {
        const int oi = s_red_i[itid + off];
        const float ov = s_red_v[itid + off];
        if (oi >= 0 && (s_red_i[itid] < 0 || ov > s_red_v[itid] ||
                        (ov == s_red_v[itid] && oi < s_red_i[itid]))) {
          s_red_v[itid] = ov;
          s_red_i[itid] = oi;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int best_e = s_red_i[0];
    if (best_e >= 0) {
      if (best_e == e0) used0 = true;
      if (best_e == e1) used1 = true;
      if (itid == 0) {
        s_sel[s_cnt++] = best_e;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_metal_solospec_shared_route_f32(
    constant MetalSoloSpecSharedRouteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int sp_idx = int(tgid.x);
  const int itid = int(tid);
  if (sp_idx >= a.n_spans) return;

  const MetalShortConvSpanDesc sp = a.spans[sp_idx];
  const int B = min(sp.n_rows, kMetalMaxSoloSpecBlock);
  if (B <= 0 || a.n_experts <= 0 || a.n_experts > 512) return;

  threadgroup int   s_sel[16];
  threadgroup float s_red_v[256];
  threadgroup int   s_red_i[256];
  threadgroup int   s_cnt;
  if (itid < 16) s_sel[itid] = 0;
  if (itid == 0) s_cnt = 0;

  // Exact SoloSpec depth weights nu_0 = 0, nu_r = B - r + 1 for r = 1..B-1 (linspace(B, 2, B-1)).
  float nu[kMetalMaxSoloSpecBlock];
  nu[0] = 0.0f;
  float nu_sum = 0.0f;
  for (int r = 1; r < B; ++r) {
    nu[r] = float(B - r + 1);
    nu_sum += nu[r];
  }
  if (nu_sum <= 0.0f) nu_sum = 1.0f;

  const int e0 = itid;
  const int e1 = itid + 256;
  const float b0 = (a.router_bias != nullptr && e0 < a.n_experts) ? a.router_bias[e0] : 0.0f;
  const float b1 = (a.router_bias != nullptr && e1 < a.n_experts) ? a.router_bias[e1] : 0.0f;
  float4 rho0 = float4(0.0f);
  float4 rho1 = float4(0.0f);
  float pool0 = -1e30f;
  float pool1 = -1e30f;
  bool used0 = false;
  bool used1 = false;

  if (e0 < a.n_experts) {
    float acc = 0.0f;
    for (int r = 0; r < B; ++r) {
      const float z = a.router_logits[ulong(sp.row_offset + r) * ulong(a.n_experts) + ulong(e0)];
      const float p = 1.0f / (1.0f + exp(-z));
      if (r == 0) rho0.x = p;
      else if (r == 1) rho0.y = p;
      else if (r == 2) rho0.z = p;
      else if (r == 3) rho0.w = p;
      acc = fma(nu[r], p, acc);
    }
    pool0 = acc / nu_sum + b0;
  }
  if (e1 < a.n_experts) {
    float acc = 0.0f;
    for (int r = 0; r < B; ++r) {
      const float z = a.router_logits[ulong(sp.row_offset + r) * ulong(a.n_experts) + ulong(e1)];
      const float p = 1.0f / (1.0f + exp(-z));
      if (r == 0) rho1.x = p;
      else if (r == 1) rho1.y = p;
      else if (r == 2) rho1.z = p;
      else if (r == 3) rho1.w = p;
      acc = fma(nu[r], p, acc);
    }
    pool1 = acc / nu_sum + b1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int Ke = min(a.top_k, 16);
  // Early-position reserve: top-2 of first draft row (1), top-2 of pending (0), top-1 of (2, 3), then pool.
  metal_solospec_pick_parallel(1, false, 2, B, Ke, itid, e0, e1, a.n_experts, b0, b1,
                               pool0, pool1, rho0, rho1, used0, used1, s_red_v, s_red_i, s_sel, s_cnt);
  metal_solospec_pick_parallel(0, false, 2, B, Ke, itid, e0, e1, a.n_experts, b0, b1,
                               pool0, pool1, rho0, rho1, used0, used1, s_red_v, s_red_i, s_sel, s_cnt);
  metal_solospec_pick_parallel(2, false, 1, B, Ke, itid, e0, e1, a.n_experts, b0, b1,
                               pool0, pool1, rho0, rho1, used0, used1, s_red_v, s_red_i, s_sel, s_cnt);
  metal_solospec_pick_parallel(3, false, 1, B, Ke, itid, e0, e1, a.n_experts, b0, b1,
                               pool0, pool1, rho0, rho1, used0, used1, s_red_v, s_red_i, s_sel, s_cnt);
  metal_solospec_pick_parallel(0, true, Ke, B, Ke, itid, e0, e1, a.n_experts, b0, b1,
                               pool0, pool1, rho0, rho1, used0, used1, s_red_v, s_red_i, s_sel, s_cnt);

  if (itid < B) {
    const int r = itid;
    float w_pow[16];
    float sum = 0.0f;
    for (int k = 0; k < Ke; ++k) {
      const int se = s_sel[k];
      const float z = a.router_logits[ulong(sp.row_offset + r) * ulong(a.n_experts) + ulong(se)];
      const float p = max(1.0f / (1.0f + exp(-z)), 1e-7f);
      w_pow[k] = pow(p, a.eta);
      sum += w_pow[k];
    }
    const float inv = (sum > 0.0f) ? (a.route_scale / sum) : 0.0f;
    const ulong dst = ulong(sp.row_offset + r) * ulong(a.top_k);
    for (int k = 0; k < a.top_k; ++k) {
      a.topk_ids[dst + ulong(k)] = (k < Ke) ? s_sel[k] : 0;
      a.topk_weights[dst + ulong(k)] = (k < Ke) ? (w_pow[k] * inv) : 0.0f;
    }
  }
}

// Single-pass GPU online log-softmax + top-K candidate extractor for SoloSpec draft logits.
// Grid: (M, 1, 1), Block: (256, 1, 1).
struct MetalSoloSpecTopkArgs {
  device const float* logits;
  int                 M;
  int                 vocab_stride;
  int                 vocab_unpadded;
  int                 K;
  device int*         top1_out;
  device int*         cand_tok_out;
  device float*       cand_lp_out;
};

kernel void k_metal_solospec_topk_f32(
    constant MetalSoloSpecTopkArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  const int itid = int(tid);
  const int vocab = a.vocab_unpadded;
  if (m >= a.M || vocab <= 0 || a.vocab_stride < vocab) return;
  const int keff = min(a.K, kMetalMaxSoloSpecTopK);
  device const float* row = a.logits + ulong(m) * ulong(a.vocab_stride);

  // Separate s_val (max) and s_sum (exp-sum) avoid an intra-threadgroup WAR
  // race between reading row_max = s_val[0] and thread 0 overwriting s_val[0].
  threadgroup float s_val[256];
  threadgroup float s_sum[256];
  threadgroup int   s_idx[256];
  threadgroup float s_cv[1024];
  threadgroup int   s_ci[1024];
  threadgroup float s_lse;

  float tmax = -3.402823466e38f;
  float tsum = 0.0f;
  float lv0 = -3.402823466e38f, lv1 = -3.402823466e38f, lv2 = -3.402823466e38f, lv3 = -3.402823466e38f;
  int li0 = -1, li1 = -1, li2 = -1, li3 = -1;

  for (int v = itid; v < vocab; v += 256) {
    const float x = row[v];
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) >= 0x7f800000u) continue;
    if (x > tmax) {
      tsum = (tsum > 0.0f) ? (tsum * exp(tmax - x) + 1.0f) : 1.0f;
      tmax = x;
    } else {
      tsum += exp(x - tmax);
    }
    if (x > lv3) {
      if (x > lv0) {
        lv3 = lv2; li3 = li2;
        lv2 = lv1; li2 = li1;
        lv1 = lv0; li1 = li0;
        lv0 = x;   li0 = v;
      } else if (x > lv1) {
        lv3 = lv2; li3 = li2;
        lv2 = lv1; li2 = li1;
        lv1 = x;   li1 = v;
      } else if (x > lv2) {
        lv3 = lv2; li3 = li2;
        lv2 = x;   li2 = v;
      } else {
        lv3 = x;   li3 = v;
      }
    }
  }

  // Exact block-level log-sum-exp reduction from per-thread (tmax, tsum).
  s_val[itid] = tmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = 128; off > 0; off >>= 1) {
    if (itid < off && s_val[itid + off] > s_val[itid]) s_val[itid] = s_val[itid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float row_max = s_val[0];
  s_sum[itid] = (tsum > 0.0f) ? (tsum * exp(tmax - row_max)) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = 128; off > 0; off >>= 1) {
    if (itid < off) s_sum[itid] += s_sum[itid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (itid == 0) s_lse = row_max + log(max(s_sum[0], 1e-30f));

  // Publish 4 local candidates per thread (1024 total) into threadgroup memory.
  s_cv[itid * 4 + 0] = lv0; s_ci[itid * 4 + 0] = li0;
  s_cv[itid * 4 + 1] = lv1; s_ci[itid * 4 + 1] = li1;
  s_cv[itid * 4 + 2] = lv2; s_ci[itid * 4 + 2] = li2;
  s_cv[itid * 4 + 3] = lv3; s_ci[itid * 4 + 3] = li3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float lse = s_lse;

  int my_head = 0;
  for (int k = 0; k < keff; ++k) {
    const int slot = itid * 4 + my_head;
    s_val[itid] = (my_head < 4 && s_ci[slot] >= 0) ? s_cv[slot] : -3.402823466e38f;
    s_idx[itid] = (my_head < 4) ? s_ci[slot] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = 128; off > 0; off >>= 1) {
      if (itid < off) {
        const bool take = (s_idx[itid + off] >= 0) &&
                          (s_idx[itid] < 0 || s_val[itid + off] > s_val[itid] ||
                           (s_val[itid + off] == s_val[itid] && s_idx[itid + off] < s_idx[itid]));
        if (take) {
          s_val[itid] = s_val[itid + off];
          s_idx[itid] = s_idx[itid + off];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int chosen = (s_idx[0] >= 0) ? s_idx[0] : 0;
    if (my_head < 4 && s_ci[slot] == chosen) ++my_head;
    if (itid == 0) {
      if (k == 0 && a.top1_out != nullptr) a.top1_out[m] = chosen;
      a.cand_tok_out[ulong(m) * ulong(a.K) + ulong(k)] = chosen;
      a.cand_lp_out[ulong(m) * ulong(a.K) + ulong(k)] = s_val[0] - lse;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Compact one accepted tree KV position from src_pos -> dst_pos across FP16 (SWA/Global) pool.
// Grid: (ceil(kv_dim / 256), 1, 1), Block: (256, 1, 1)
struct MetalSoloSpecKvCopyF16Args {
  device const int* page_table;
  int               max_pages_per_slot;
  device ushort*    pool_k;
  device ushort*    pool_v;
  int               slot;
  int               src_pos;
  int               dst_pos;
  int               swa_ring_tokens;
  int               page_tokens;
  int               kv_dim;
};

kernel void k_metal_solospec_kv_copy_f16(
    constant MetalSoloSpecKvCopyF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  if (c >= a.kv_dim) return;
  const int sp = (a.swa_ring_tokens > 0) ? (a.src_pos % a.swa_ring_tokens) : a.src_pos;
  const int dp = (a.swa_ring_tokens > 0) ? (a.dst_pos % a.swa_ring_tokens) : a.dst_pos;
  const ulong pt_base = ulong(a.slot) * ulong(a.max_pages_per_slot);
  const int s_pg = a.page_table[pt_base + ulong(sp / a.page_tokens)];
  const int d_pg = a.page_table[pt_base + ulong(dp / a.page_tokens)];
  if (s_pg < 0 || d_pg < 0) return;
  const ulong s_off =
      (ulong(s_pg) * ulong(a.page_tokens) + ulong(sp % a.page_tokens)) * ulong(a.kv_dim) + ulong(c);
  const ulong d_off =
      (ulong(d_pg) * ulong(a.page_tokens) + ulong(dp % a.page_tokens)) * ulong(a.kv_dim) + ulong(c);
  a.pool_k[d_off] = a.pool_k[s_off];
  a.pool_v[d_off] = a.pool_v[s_off];
}

// Compact one accepted tree KV position from src_pos -> dst_pos across TQ4/TQ8 Global pool.
// Grid: (ceil(total_bytes / 256), 1, 1), Block: (256, 1, 1)
struct MetalSoloSpecKvCopyTqArgs {
  device const int* page_table;
  int               max_pages_per_slot;
  device uchar*     pool_k;
  device uchar*     pool_v;
  device ushort*    scale_k;
  device ushort*    scale_v;
  int               slot;
  int               src_pos;
  int               dst_pos;
  int               page_tokens;
  int               n_kv_heads;
};

template <int kKvBits>
inline void solospec_kv_copy_tq_core(
    constant MetalSoloSpecKvCopyTqArgs& a,
    uint3 tgid,
    uint  tid) {
  const int gtid = int(tgid.x) * 256 + int(tid);
  const int head_bytes = (kKvBits == 4) ? 64 : 128;
  const int total_bytes = a.n_kv_heads * head_bytes;
  const ulong pt_base = ulong(a.slot) * ulong(a.max_pages_per_slot);
  const int s_pg = a.page_table[pt_base + ulong(a.src_pos / a.page_tokens)];
  const int d_pg = a.page_table[pt_base + ulong(a.dst_pos / a.page_tokens)];
  if (s_pg < 0 || d_pg < 0) return;
  const ulong s_tok = ulong(s_pg) * ulong(a.page_tokens) + ulong(a.src_pos % a.page_tokens);
  const ulong d_tok = ulong(d_pg) * ulong(a.page_tokens) + ulong(a.dst_pos % a.page_tokens);
  if (gtid < total_bytes) {
    a.pool_k[d_tok * ulong(total_bytes) + ulong(gtid)] =
        a.pool_k[s_tok * ulong(total_bytes) + ulong(gtid)];
    a.pool_v[d_tok * ulong(total_bytes) + ulong(gtid)] =
        a.pool_v[s_tok * ulong(total_bytes) + ulong(gtid)];
  }
  if (gtid < a.n_kv_heads) {
    a.scale_k[d_tok * ulong(a.n_kv_heads) + ulong(gtid)] =
        a.scale_k[s_tok * ulong(a.n_kv_heads) + ulong(gtid)];
    a.scale_v[d_tok * ulong(a.n_kv_heads) + ulong(gtid)] =
        a.scale_v[s_tok * ulong(a.n_kv_heads) + ulong(gtid)];
  }
}

kernel void k_metal_solospec_kv_copy_tq4(
    constant MetalSoloSpecKvCopyTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  solospec_kv_copy_tq_core<4>(a, tgid, tid);
}

kernel void k_metal_solospec_kv_copy_tq8(
    constant MetalSoloSpecKvCopyTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  solospec_kv_copy_tq_core<8>(a, tgid, tid);
}
