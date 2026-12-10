// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 DSpark v2 Speculative Drafter Kernels.
//
// Automatically concatenated after keel/src/metal/metal_common.metal by MetalModule.
// Implements the complete DSpark v2 (5L BF16, D=4608, inter=18432, rank-R Markov GRU,
// SWA ring + Global 1M paged BF16/TQ4/TQ8 KV, full-vocab Markov bias + softcap + Top-64
// radix draw) kernel set matching vellum_hip_dspark.hpp math bit-for-bit.
//
// Notes on Metal 3.1 ABI compatibility:
//   - Pointer-to-pointer arrays (uint16_t* const*, const int32_t* const*) use 8-byte
//     wrapper entries (MetalU16PtrEntry / MetalConstI32PtrEntry), matching arm64/C++
//     pointer-array memory layout byte-for-byte.
//   - C++ `const double* uniforms` is typed as `device const ulong*` (size=8, align=8)
//     and decoded from exact IEEE-754 binary64 bits to float32 on-device.
//   - All NaN / sentinel checks operate on raw IEEE-754 integer bits so Metal fast-math
//     (-ffinite-math-only) never miscompiles NaN guards.

// ---------------------------------------------------------------------------
// 1. DSpark Constants, ABI Wrappers & Helpers
// ---------------------------------------------------------------------------

constant int   kDSparkMaxTaps     = 8;
constant int   kDSparkMaxDraft    = 7;
constant int   kDSparkV2TopK      = 64;
constant float kDSparkNegInf      = -1e30f;

// 8-byte pointer wrappers matching C++ uint16_t* const* and const int32_t* const*.
struct MetalU16PtrEntry {
  device ushort* ptr;
};

struct MetalConstI32PtrEntry {
  device const int* ptr;
};

// Matches C++ hip_dspark::DSparkTapPtrs (kVellumMaxDSparkTaps = 8, sizeof=64, align=8).
struct MetalDSparkTapPtrs {
  device const float* p[8];
};

// Matches C++ hip_dspark::DSparkTapWeights (kVellumMaxDSparkTaps = 8, sizeof=32, align=4).
struct MetalDSparkTapWeights {
  float w[8];
};

inline float ds_f64_bits_to_f32(ulong bits) {
  const uint sign = uint((bits >> 63ul) & 1ul);
  const int exp = int((bits >> 52ul) & 0x7fful) - 1023;
  const ulong frac = bits & 0x000ffffffffffffful;
  if (exp == -1023) {
    return sign ? -0.0f : 0.0f;
  }
  if (exp == 1024) {
    return (frac != 0ul) ? 0.0f : (sign ? kDSparkNegInf : 1e30f);
  }
  int f_exp = exp + 127;
  if (f_exp <= 0) return sign ? -0.0f : 0.0f;
  if (f_exp >= 255) return sign ? kDSparkNegInf : 1e30f;
  uint f_mant = uint(frac >> 29ul);
  const ulong rem = frac & 0x1ffffffful;
  if (rem > 0x10000000ul || (rem == 0x10000000ul && ((f_mant & 1u) != 0u))) {
    f_mant += 1u;
    if (f_mant >= 0x00800000u) {
      f_mant = 0u;
      f_exp += 1;
      if (f_exp >= 255) return sign ? kDSparkNegInf : 1e30f;
    }
  }
  const uint f_bits = (sign << 31u) | (uint(f_exp) << 23u) | (f_mant & 0x007fffffu);
  return as_type<float>(f_bits);
}

inline uint ds_float_to_sortable_asc(float f) {
  uint bits = as_type<uint>(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    bits = as_type<uint>(kDSparkNegInf);
  }
  return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits | 0x80000000u);
}

inline float ds_dot4_bf16_f32(ushort4 w4, float4 xv, float acc) {
  acc = fma(bf16_to_f32(w4.x), xv.x, acc);
  acc = fma(bf16_to_f32(w4.y), xv.y, acc);
  acc = fma(bf16_to_f32(w4.z), xv.z, acc);
  acc = fma(bf16_to_f32(w4.w), xv.w, acc);
  return acc;
}

inline float ds_dot4_bf16_bf16(ushort4 w4, ushort4 x4, float acc) {
  acc = fma(bf16_to_f32(w4.x), bf16_to_f32(x4.x), acc);
  acc = fma(bf16_to_f32(w4.y), bf16_to_f32(x4.y), acc);
  acc = fma(bf16_to_f32(w4.z), bf16_to_f32(x4.z), acc);
  acc = fma(bf16_to_f32(w4.w), bf16_to_f32(x4.w), acc);
  return acc;
}

inline float4 ds_tq4_unpack4_f32(ushort pk, float sc) {
  return float4(
      kTq4Centroids[pk & 15u] * sc,
      kTq4Centroids[(pk >> 4u) & 15u] * sc,
      kTq4Centroids[(pk >> 8u) & 15u] * sc,
      kTq4Centroids[(pk >> 12u) & 15u] * sc);
}

inline float4 ds_tq8_unpack4_f32(uint pk, float sc) {
  return float4(
      float(char(pk & 0xffu)) * sc,
      float(char((pk >> 8u) & 0xffu)) * sc,
      float(char((pk >> 16u) & 0xffu)) * sc,
      float(char((pk >> 24u) & 0xffu)) * sc);
}

inline uint ds_quant_i8(float x, float inv_s) {
  int qi = int(rint(x * inv_s));
  qi = clamp(qi, -127, 127);
  return uint(uchar(char(qi)));
}

// ---------------------------------------------------------------------------
// 2. Tap Mixing + RMSNorm & f_rnn Scatter Kernels
// ---------------------------------------------------------------------------

// Args for k_metal_dspark_v2_mix_taps_rmsnorm_f32.
// Grid: (M, 1, 1), Block: (256, 1, 1).
struct MetalDSparkV2MixTapsRmsnormArgs {
  MetalDSparkTapPtrs    taps;
  MetalDSparkTapWeights weights;
  int                   n_taps;
  device const float*   norm_w;
  device float*         out;
  int                   M;
  int                   D;
  float                 rms_eps;
};

kernel void k_metal_dspark_v2_mix_taps_rmsnorm_f32(
    constant MetalDSparkV2MixTapsRmsnormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const ulong row_off = ulong(m) * ulong(a.D);
  device float* dst = a.out + row_off;
  const int n_taps = min(a.n_taps, kDSparkMaxTaps);

  float ss = 0.0f;
  for (int d = int(tid); d < a.D; d += 256) {
    float v = 0.0f;
    for (int t = 0; t < n_taps; ++t) {
      v = fma(a.weights.w[t], a.taps.p[t][row_off + ulong(d)], v);
    }
    dst[d] = v;
    ss = fma(v, v, ss);
  }

  threadgroup float s_w[8];
  const float tot = metal_tg_sum256(ss, s_w, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.rms_eps);
  for (int d = int(tid); d < a.D; d += 256) {
    dst[d] = dst[d] * inv * ((a.norm_w != nullptr) ? a.norm_w[d] : 1.0f);
  }
}

// Args for k_metal_dspark_v2_mix_taps_scatter_frnn_bf16.
// Grid: (M, 1, 1), Block: (256, 1, 1).
struct MetalDSparkV2MixTapsScatterFrnnArgs {
  MetalDSparkTapPtrs             taps;
  MetalDSparkTapWeights          weights;
  int                            n_taps;
  device const float*            norm_w;
  device const MetalU16PtrEntry* frnn_ptrs;
  device const int*              row_slot_pos_pairs;
  int                            M;
  int                            D;
  int                            ring_cap;
  float                          rms_eps;
};

kernel void k_metal_dspark_v2_mix_taps_scatter_frnn_bf16(
    constant MetalDSparkV2MixTapsScatterFrnnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const int sl = a.row_slot_pos_pairs[m * 2 + 0];
  const int pos = a.row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0 || a.ring_cap <= 0) return;

  const ulong row_off = ulong(m) * ulong(a.D);
  const int n_taps = min(a.n_taps, kDSparkMaxTaps);

  // 5120 floats = 20 KiB TG memory (fits D=4608 in a single tap read pass).
  threadgroup float s_x[5120];
  threadgroup float s_w[8];

  float ss = 0.0f;
  for (int d = int(tid); d < a.D; d += 256) {
    float v = 0.0f;
    for (int t = 0; t < n_taps; ++t) {
      v = fma(a.weights.w[t], a.taps.p[t][row_off + ulong(d)], v);
    }
    if (d < 5120) s_x[d] = v;
    ss = fma(v, v, ss);
  }

  const float tot = metal_tg_sum256(ss, s_w, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.rms_eps);
  const int rpos = pos % a.ring_cap;
  device ushort* dst = a.frnn_ptrs[sl].ptr + ulong(rpos) * ulong(a.D);

  for (int d = int(tid); d < a.D; d += 256) {
    float v;
    if (d < 5120) {
      v = s_x[d];
    } else {
      v = 0.0f;
      for (int t = 0; t < n_taps; ++t) {
        v = fma(a.weights.w[t], a.taps.p[t][row_off + ulong(d)], v);
      }
    }
    dst[d] = f32_to_bf16(v * inv * ((a.norm_w != nullptr) ? a.norm_w[d] : 1.0f));
  }
}

// ---------------------------------------------------------------------------
// 3. Context KV Norm + RoPE + Scatter (SWA Ring BF16, Global Paged BF16 / TQ4 / TQ8)
// ---------------------------------------------------------------------------

// Args for k_metal_dspark_ctx_kv_norm_rope_scatter_bf16 (SWA ring layers).
// Grid: (2 * KV, M, 1), Block: (128, 1, 1).
struct MetalDSparkCtxKvScatterRingBf16Args {
  device const float*            kv_src;
  device const float*            k_ctx_norm;
  device const MetalU16PtrEntry* slot_ctx_k;
  device const MetalU16PtrEntry* slot_ctx_v;
  device const int*              row_slot_pos_pairs;
  int                            M;
  int                            KV;
  int                            hd;
  int                            ring_cap;
  int                            rope_dim;
  float                          rms_eps;
  float                          rope_theta;
};

kernel void k_metal_dspark_ctx_kv_norm_rope_scatter_bf16(
    constant MetalDSparkCtxKvScatterRingBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || a.ring_cap <= 0 || a.hd > 128) return;

  const int sl = a.row_slot_pos_pairs[m * 2 + 0];
  const int pos = a.row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;

  const int rpos = pos % a.ring_cap;
  const int kv_dim = a.KV * a.hd;
  const bool in_hd = (int(tid) < a.hd);
  const float x = in_hd ? a.kv_src[ulong(m) * ulong(2 * kv_dim) + ulong(h_idx * a.hd + int(tid))] : 0.0f;

  if (h_idx >= a.KV) {
    if (in_hd) {
      const int vh = h_idx - a.KV;
      a.slot_ctx_v[sl].ptr[(ulong(rpos) * ulong(a.KV) + ulong(vh)) * ulong(a.hd) + ulong(tid)] =
          f32_to_bf16(x);
    }
    return;
  }

  threadgroup float s_buf[128];
  threadgroup float s_sum[4];
  const float wsum = simd_sum(x * x);
  if (lane == 0u) s_sum[sg] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrt(tot / float(a.hd) + a.rms_eps);
  s_buf[tid] = in_hd ? (x * inv * ((a.k_ctx_norm != nullptr) ? a.k_ctx_norm[tid] : 1.0f)) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (in_hd) {
    const int rot_dim = (a.rope_dim > 0 && a.rope_dim <= a.hd) ? a.rope_dim : a.hd;
    const int half_rot = rot_dim >> 1;
    float out_v = s_buf[tid];
    if (int(tid) < rot_dim) {
      const int pair_i = (int(tid) < half_rot) ? int(tid) : (int(tid) - half_rot);
      const float freq = pow(a.rope_theta, -2.0f * float(pair_i) / float(rot_dim));
      float c_a = 1.0f;
      const float s_a = sincos(float(pos) * freq, c_a);
      const float a0 = s_buf[pair_i];
      const float a1 = s_buf[pair_i + half_rot];
      out_v = (int(tid) < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
    }
    a.slot_ctx_k[sl].ptr[(ulong(rpos) * ulong(a.KV) + ulong(h_idx)) * ulong(a.hd) + ulong(tid)] =
        f32_to_bf16(out_v);
  }
}

// Args for k_metal_dspark_ctx_kv_norm_rope_scatter_paged_bf16.
// Grid: (2 * KV, M, 1), Block: (128, 1, 1).
struct MetalDSparkCtxKvScatterPagedBf16Args {
  device const float*                 kv_src;
  device const float*                 k_ctx_norm;
  device ushort*                      pool_k;
  device ushort*                      pool_v;
  device const MetalConstI32PtrEntry* page_tables;
  device const int*                   row_slot_pos_pairs;
  int                                 M;
  int                                 KV;
  int                                 hd;
  int                                 page_size;
  int                                 rope_dim;
  float                               rms_eps;
  float                               rope_theta;
};

kernel void k_metal_dspark_ctx_kv_norm_rope_scatter_paged_bf16(
    constant MetalDSparkCtxKvScatterPagedBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || a.page_size <= 0 || a.hd > 128) return;

  const int sl = a.row_slot_pos_pairs[m * 2 + 0];
  const int pos = a.row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;

  const int pid = a.page_tables[sl].ptr[pos / a.page_size];
  if (pid < 0) return;

  const ulong slot_idx = ulong(pid) * ulong(a.page_size) + ulong(pos % a.page_size);
  const int kv_dim = a.KV * a.hd;
  const bool in_hd = (int(tid) < a.hd);
  const float x = in_hd ? a.kv_src[ulong(m) * ulong(2 * kv_dim) + ulong(h_idx * a.hd + int(tid))] : 0.0f;

  if (h_idx >= a.KV) {
    if (in_hd) {
      const int vh = h_idx - a.KV;
      a.pool_v[(slot_idx * ulong(a.KV) + ulong(vh)) * ulong(a.hd) + ulong(tid)] = f32_to_bf16(x);
    }
    return;
  }

  threadgroup float s_buf[128];
  threadgroup float s_sum[4];
  const float wsum = simd_sum(x * x);
  if (lane == 0u) s_sum[sg] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrt(tot / float(a.hd) + a.rms_eps);
  s_buf[tid] = in_hd ? (x * inv * ((a.k_ctx_norm != nullptr) ? a.k_ctx_norm[tid] : 1.0f)) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (in_hd) {
    const int rot_dim = (a.rope_dim > 0 && a.rope_dim <= a.hd) ? a.rope_dim : a.hd;
    const int half_rot = rot_dim >> 1;
    float out_v = s_buf[tid];
    if (int(tid) < rot_dim) {
      const int pair_i = (int(tid) < half_rot) ? int(tid) : (int(tid) - half_rot);
      const float freq = pow(a.rope_theta, -2.0f * float(pair_i) / float(rot_dim));
      float c_a = 1.0f;
      const float s_a = sincos(float(pos) * freq, c_a);
      const float a0 = s_buf[pair_i];
      const float a1 = s_buf[pair_i + half_rot];
      out_v = (int(tid) < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
    }
    a.pool_k[(slot_idx * ulong(a.KV) + ulong(h_idx)) * ulong(a.hd) + ulong(tid)] = f32_to_bf16(out_v);
  }
}

// Args for k_metal_dspark_ctx_kv_norm_rope_scatter_paged_tq4 / _tq8.
// Grid: (KV, M, 1), Block: (128, 1, 1).
struct MetalDSparkCtxKvScatterPagedTqArgs {
  device const float*                 kv_src;
  device const float*                 k_ctx_norm;
  device uchar*                       pool_k;
  device uchar*                       pool_v;
  device ushort*                      scale_k;
  device ushort*                      scale_v;
  device const MetalConstI32PtrEntry* page_tables;
  device const int*                   row_slot_pos_pairs;
  int                                 M;
  int                                 KV;
  int                                 hd;
  int                                 page_size;
  int                                 rope_dim;
  float                               rms_eps;
  float                               rope_theta;
};

struct DSparkCtxScatterSmem {
  float s_buf[128];
  float s_sum[4];
};

template <int kKvBits>
inline void ds_ctx_kv_scatter_paged_tq_core(
    constant MetalDSparkCtxKvScatterPagedTqArgs& a,
    threadgroup DSparkCtxScatterSmem& smem,
    uint3 tgid,
    uint  tid,
    uint  sg,
    uint  lane) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.KV || m >= a.M || a.hd != 128 || a.page_size <= 0) return;

  const int sl = a.row_slot_pos_pairs[m * 2 + 0];
  const int pos = a.row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;

  const int pid = a.page_tables[sl].ptr[pos / a.page_size];
  if (pid < 0) return;

  const ulong tok_slot = ulong(pid) * ulong(a.page_size) + ulong(pos % a.page_size);
  const int kv_dim = a.KV * 128;
  const ulong row_base = ulong(m) * ulong(2 * kv_dim);
  const float x = a.kv_src[row_base + ulong(h * 128 + int(tid))];

  const float wsum = simd_sum(x * x);
  if (lane == 0u) smem.s_sum[sg] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = smem.s_sum[0] + smem.s_sum[1] + smem.s_sum[2] + smem.s_sum[3];
  const float inv = rsqrt(tot * (1.0f / 128.0f) + a.rms_eps);
  smem.s_buf[tid] = x * inv * ((a.k_ctx_norm != nullptr) ? a.k_ctx_norm[tid] : 1.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int rot_dim = (a.rope_dim > 0 && a.rope_dim <= 128) ? a.rope_dim : 128;
  const int half_rot = rot_dim >> 1;
  float out_v = smem.s_buf[tid];
  if (int(tid) < rot_dim) {
    const int pair_i = (int(tid) < half_rot) ? int(tid) : (int(tid) - half_rot);
    const float freq = pow(a.rope_theta, -2.0f * float(pair_i) / float(rot_dim));
    float c_a = 1.0f;
    const float s_a = sincos(float(pos) * freq, c_a);
    const float a0 = smem.s_buf[pair_i];
    const float a1 = smem.s_buf[pair_i + half_rot];
    out_v = (int(tid) < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  smem.s_buf[tid] = out_v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const ulong head_idx = tok_slot * ulong(a.KV) + ulong(h);
    const ulong v_base = row_base + ulong((a.KV + h) * 128);
    float4 kv = float4(smem.s_buf[lane * 4u + 0u], smem.s_buf[lane * 4u + 1u],
                       smem.s_buf[lane * 4u + 2u], smem.s_buf[lane * 4u + 3u]);
    float4 vv = *reinterpret_cast<device const float4*>(a.kv_src + v_base + ulong(lane * 4u));
    tq_fwht128_simd32(kv, lane, /*inverse=*/false);
    tq_fwht128_simd32(vv, lane, /*inverse=*/false);

    if (kKvBits == 4) {
      // K: 4-bit Lloyd-Max + inner-product-unbiased scale alpha_K = ||u||^2 / <u, z_hat>.
      const float k_uu = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
      const float k_rms = sqrt(k_uu * (1.0f / 128.0f));
      if (k_rms > 1e-12f) {
        const float k_inv = 1.0f / k_rms;
        const uint q0 = tq_tq4_quantize(kv.x * k_inv);
        const uint q1 = tq_tq4_quantize(kv.y * k_inv);
        const uint q2 = tq_tq4_quantize(kv.z * k_inv);
        const uint q3 = tq_tq4_quantize(kv.w * k_inv);
        const float k_uz = simd_sum(
            kv.x * kTq4Centroids[q0] + kv.y * kTq4Centroids[q1] +
            kv.z * kTq4Centroids[q2] + kv.w * kTq4Centroids[q3]);
        const float alpha_k = (k_uz > 1e-12f) ? (k_uu / k_uz) : k_rms;
        const ushort p4 = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<device ushort*>(a.pool_k + head_idx * 64ul + ulong(lane * 2u)) = p4;
        if (lane == 0u) a.scale_k[head_idx] = f32_to_f16(alpha_k);
      } else {
        *reinterpret_cast<device ushort*>(a.pool_k + head_idx * 64ul + ulong(lane * 2u)) = 0u;
        if (lane == 0u) a.scale_k[head_idx] = 0u;
      }

      // V: 4-bit Lloyd-Max + MSE-optimal scale alpha_V = <u, z_hat> / ||z_hat||^2.
      const float v_uu = simd_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
      const float v_rms = sqrt(v_uu * (1.0f / 128.0f));
      if (v_rms > 1e-12f) {
        const float v_inv = 1.0f / v_rms;
        const uint q0 = tq_tq4_quantize(vv.x * v_inv);
        const uint q1 = tq_tq4_quantize(vv.y * v_inv);
        const uint q2 = tq_tq4_quantize(vv.z * v_inv);
        const uint q3 = tq_tq4_quantize(vv.w * v_inv);
        const float c0 = kTq4Centroids[q0];
        const float c1 = kTq4Centroids[q1];
        const float c2 = kTq4Centroids[q2];
        const float c3 = kTq4Centroids[q3];
        const float v_uz = simd_sum(vv.x * c0 + vv.y * c1 + vv.z * c2 + vv.w * c3);
        const float v_zz = simd_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
        const float alpha_v = (v_zz > 1e-12f) ? (v_uz / v_zz) : v_rms;
        const ushort p4 = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<device ushort*>(a.pool_v + head_idx * 64ul + ulong(lane * 2u)) = p4;
        if (lane == 0u) a.scale_v[head_idx] = f32_to_f16(alpha_v);
      } else {
        *reinterpret_cast<device ushort*>(a.pool_v + head_idx * 64ul + ulong(lane * 2u)) = 0u;
        if (lane == 0u) a.scale_v[head_idx] = 0u;
      }
    } else {
      // TQ8: FWHT-preconditioned symmetric int8 (128B + 2B FP16 scale).
      const float k_am = simd_max(max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w))));
      const float v_am = simd_max(max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w))));
      const float k_inv = (k_am > 1e-12f) ? (127.0f / k_am) : 0.0f;
      const float v_inv = (v_am > 1e-12f) ? (127.0f / v_am) : 0.0f;
      *reinterpret_cast<device uint*>(a.pool_k + head_idx * 128ul + ulong(lane * 4u)) =
          ds_quant_i8(kv.x, k_inv) |
          (ds_quant_i8(kv.y, k_inv) << 8u) |
          (ds_quant_i8(kv.z, k_inv) << 16u) |
          (ds_quant_i8(kv.w, k_inv) << 24u);
      *reinterpret_cast<device uint*>(a.pool_v + head_idx * 128ul + ulong(lane * 4u)) =
          ds_quant_i8(vv.x, v_inv) |
          (ds_quant_i8(vv.y, v_inv) << 8u) |
          (ds_quant_i8(vv.z, v_inv) << 16u) |
          (ds_quant_i8(vv.w, v_inv) << 24u);
      if (lane == 0u) {
        a.scale_k[head_idx] = (k_am > 1e-12f) ? f32_to_f16(k_am * (1.0f / 127.0f)) : 0u;
        a.scale_v[head_idx] = (v_am > 1e-12f) ? f32_to_f16(v_am * (1.0f / 127.0f)) : 0u;
      }
    }
  }
}

kernel void k_metal_dspark_ctx_kv_norm_rope_scatter_paged_tq4(
    constant MetalDSparkCtxKvScatterPagedTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup DSparkCtxScatterSmem smem;
  ds_ctx_kv_scatter_paged_tq_core<4>(a, smem, tgid, tid, sg, lane);
}

kernel void k_metal_dspark_ctx_kv_norm_rope_scatter_paged_tq8(
    constant MetalDSparkCtxKvScatterPagedTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup DSparkCtxScatterSmem smem;
  ds_ctx_kv_scatter_paged_tq_core<8>(a, smem, tgid, tid, sg, lane);
}

// ---------------------------------------------------------------------------
// 4. Draft Embedding Interleave & QKV Split/Norm/RoPE
// ---------------------------------------------------------------------------

// Args for k_metal_dspark_embed_interleave_norm_multi.
// Grid: (K * block_rows, 1, 1), Block: (256, 1, 1).
struct MetalDSparkEmbedInterleaveNormArgs {
  device const uchar* embed_raw;
  uint                embd_fmt;  // 8=Q8_0, 30=BF16, 0=F32
  device const float* embed_norm_w;
  device const float* mask_embed;
  device const int*   anchor_tokens;
  device float*       x_out;
  int                 K;
  int                 block_rows;
  int                 D;
  bool                per_row_mask;
  float               rms_eps;
};

kernel void k_metal_dspark_embed_interleave_norm_multi(
    constant MetalDSparkEmbedInterleaveNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.K * a.block_rows) return;

  const int si = row / a.block_rows;
  const int r = row - si * a.block_rows;
  device float* dst = a.x_out + ulong(row) * ulong(a.D);

  if (r > 0) {
    device const float* msrc =
        a.per_row_mask ? (a.mask_embed + ulong(r - 1) * ulong(a.D)) : a.mask_embed;
    for (int d = int(tid); d < a.D; d += 256) {
      dst[d] = msrc[d];
    }
    return;
  }

  const int tok = a.anchor_tokens[si];
  const ulong n_blocks = ulong(a.D / 32);
  float ss = 0.0f;
  for (int d = int(tid); d < a.D; d += 256) {
    float v = 0.0f;
    if (a.embd_fmt == kMetalFmtQ8_0) {
      const ulong blk = ulong(d >> 5);
      const int q_i = d & 31;
      device const uchar* bp = a.embed_raw + (ulong(tok) * n_blocks + blk) * 34ul;
      const ushort d16 = ushort(bp[0]) | (ushort(bp[1]) << 8u);
      v = f16_to_f32(d16) * float(char(bp[2 + q_i]));
    } else if (a.embd_fmt == kMetalFmtF32) {
      v = reinterpret_cast<device const float*>(a.embed_raw)[ulong(tok) * ulong(a.D) + ulong(d)];
    } else {
      v = bf16_to_f32(
          reinterpret_cast<device const ushort*>(a.embed_raw)[ulong(tok) * ulong(a.D) + ulong(d)]);
    }
    dst[d] = v;
    ss = fma(v, v, ss);
  }

  if (a.embed_norm_w == nullptr) return;
  threadgroup float s_w[8];
  const float tot = metal_tg_sum256(ss, s_w, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.rms_eps);
  for (int d = int(tid); d < a.D; d += 256) {
    dst[d] = dst[d] * inv * a.embed_norm_w[d];
  }
}

// Args for k_metal_dspark_split_qkv_norm_rope_multi.
// Grid: (H + 2 * KV, K * block_rows, 1), Block: (128, 1, 1).
struct MetalDSparkSplitQkvNormRopeArgs {
  device const float* qkv;
  device const float* q_norm;
  device const float* k_norm;
  device const int*   anchor_pos;
  device float*       Q;
  device float*       drf_K;
  device float*       drf_V;
  int                 block_rows;
  int                 H;
  int                 KV;
  int                 hd;
  int                 rope_dim;
  float               rms_eps;
  float               rope_theta;
};

kernel void k_metal_dspark_split_qkv_norm_rope_multi(
    constant MetalDSparkSplitQkvNormRopeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int head_idx = int(tgid.x);
  const int row = int(tgid.y);
  if (a.hd > 128) return;

  const int si = row / a.block_rows;
  const int r = row - si * a.block_rows;
  const int pos = a.anchor_pos[si] + r;
  const int qkv_dim = (a.H + 2 * a.KV) * a.hd;
  const bool in_hd = (int(tid) < a.hd);
  const float x = in_hd ? a.qkv[ulong(row) * ulong(qkv_dim) + ulong(head_idx * a.hd + int(tid))] : 0.0f;

  if (head_idx >= a.H + a.KV) {
    if (in_hd) {
      const int vh = head_idx - (a.H + a.KV);
      a.drf_V[(ulong(row) * ulong(a.KV) + ulong(vh)) * ulong(a.hd) + ulong(tid)] = x;
    }
    return;
  }

  threadgroup float s_buf[128];
  threadgroup float s_sum[4];
  const float wsum = simd_sum(x * x);
  if (lane == 0u) s_sum[sg] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrt(tot / float(a.hd) + a.rms_eps);
  device const float* nw = (head_idx < a.H) ? a.q_norm : a.k_norm;
  s_buf[tid] = in_hd ? (x * inv * ((nw != nullptr) ? nw[tid] : 1.0f)) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (in_hd) {
    const int rot_dim = (a.rope_dim > 0 && a.rope_dim <= a.hd) ? a.rope_dim : a.hd;
    const int half_rot = rot_dim >> 1;
    float out_v = s_buf[tid];
    if (int(tid) < rot_dim) {
      const int pair_i = (int(tid) < half_rot) ? int(tid) : (int(tid) - half_rot);
      const float freq = pow(a.rope_theta, -2.0f * float(pair_i) / float(rot_dim));
      float c_a = 1.0f;
      const float s_a = sincos(float(pos) * freq, c_a);
      const float a0 = s_buf[pair_i];
      const float a1 = s_buf[pair_i + half_rot];
      out_v = (int(tid) < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
    }
    if (head_idx < a.H) {
      a.Q[(ulong(row) * ulong(a.H) + ulong(head_idx)) * ulong(a.hd) + ulong(tid)] = out_v;
    } else {
      const int kh = head_idx - a.H;
      a.drf_K[(ulong(row) * ulong(a.KV) + ulong(kh)) * ulong(a.hd) + ulong(tid)] = out_v;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Owner-Local Split-KV Pair Attention (BF16 Ring/Paged, TQ4/TQ8 Paged) & Reduce
// ---------------------------------------------------------------------------

// Args for k_metal_dspark_pair_attn_multi_bf16.
// Grid: (H * num_splits, K * ((block_rows + 1) / 2), 1), Block: (128, 1, 1).
struct MetalDSparkPairAttnBf16Args {
  device const float*                 Q;
  device const MetalU16PtrEntry*      ctx_k_ptrs;
  device const MetalU16PtrEntry*      ctx_v_ptrs;
  device const ushort*                pool_k;
  device const ushort*                pool_v;
  device const MetalConstI32PtrEntry* page_tables;
  device const float*                 drf_K;
  device const float*                 drf_V;
  device const int*                   slot_arr;
  device const int*                   anchor_pos;
  device float*                       part_m;
  device float*                       part_l;
  device float*                       part_o;
  int                                 block_rows;
  int                                 H;
  int                                 KV;
  int                                 swa_win;
  int                                 ring_cap;
  int                                 page_size;
  int                                 num_splits;
  bool                                is_inkwell_v2;
};

kernel void k_metal_dspark_pair_attn_multi_bf16(
    constant MetalDSparkPairAttnBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  constexpr int kHd = 128;
  const int splits = max(1, a.num_splits);
  const int h = int(tgid.x) / splits;
  const int sp = int(tgid.x) % splits;
  const int pairs_per_owner = (a.block_rows + 1) >> 1;
  const int si = int(tgid.y) / pairs_per_owner;
  const int pair = int(tgid.y) - si * pairs_per_owner;
  const int r0_local = pair * 2;
  const int r1_local = r0_local + 1;
  const bool has_r1 = (r1_local < a.block_rows);
  const int r0 = si * a.block_rows + r0_local;
  const int r1 = r0 + 1;
  const int sl = a.slot_arr[si];
  const int apos = a.anchor_pos[si];
  const int kvh = h / (a.H / a.KV);
  const float scale = rsqrt(float(kHd));

  const float q0 = a.Q[(ulong(r0) * ulong(a.H) + ulong(h)) * ulong(kHd) + ulong(tid)];
  const float q1 = has_r1 ? a.Q[(ulong(r1) * ulong(a.H) + ulong(h)) * ulong(kHd) + ulong(tid)] : 0.0f;

  const int eff_swa = (a.is_inkwell_v2 && a.swa_win > 0) ? (a.swa_win - 1) : a.swa_win;
  const int k_start = (eff_swa > 0 && apos > eff_swa) ? (apos - eff_swa) : 0;
  const int span = (apos > k_start) ? (apos - k_start) : 0;
  const int beg = k_start + int((long(span) * long(sp)) / long(splits));
  const int end = k_start + int((long(span) * long(sp + 1)) / long(splits));

  const bool use_paged = (a.pool_k != nullptr && a.page_tables != nullptr && a.page_size > 0);
  device const ushort* ck_bf16 = (!use_paged) ? a.ctx_k_ptrs[sl].ptr : nullptr;
  device const ushort* cv_bf16 = (!use_paged) ? a.ctx_v_ptrs[sl].ptr : nullptr;
  device const int* pt = use_paged ? a.page_tables[sl].ptr : nullptr;

  float m0 = kDSparkNegInf, l0 = 0.0f, o0 = 0.0f;
  float m1 = kDSparkNegInf, l1 = 0.0f, o1 = 0.0f;
  threadgroup float s_red[4][2];

  for (int p = beg; p < end; ++p) {
    const bool m0_mask = (a.is_inkwell_v2 && a.swa_win > 0 && ((apos + r0_local - p) >= a.swa_win));
    const bool m1_mask = (!has_r1) || (a.is_inkwell_v2 && a.swa_win > 0 && ((apos + r1_local - p) >= a.swa_win));
    float kv_k = 0.0f;
    float kv_v = 0.0f;
    bool valid_p = true;
    if (use_paged) {
      const int pid = pt[p / a.page_size];
      if (pid < 0) {
        valid_p = false;
      } else {
        const ulong slot_idx = ulong(pid) * ulong(a.page_size) + ulong(p % a.page_size);
        const ulong off = (slot_idx * ulong(a.KV) + ulong(kvh)) * ulong(kHd) + ulong(tid);
        kv_k = bf16_to_f32(a.pool_k[off]);
        kv_v = bf16_to_f32(a.pool_v[off]);
      }
    } else {
      const int rp = (a.ring_cap > 0) ? (p % a.ring_cap) : p;
      const ulong off = (ulong(rp) * ulong(a.KV) + ulong(kvh)) * ulong(kHd) + ulong(tid);
      kv_k = bf16_to_f32(ck_bf16[off]);
      kv_v = bf16_to_f32(cv_bf16[off]);
    }
    if (!valid_p) continue;

    const float d0 = simd_sum(q0 * kv_k);
    const float d1 = simd_sum(q1 * kv_k);
    if (lane == 0u) {
      s_red[sg][0] = d0;
      s_red[sg][1] = d1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc0 = (s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]) * scale;
    const float sc1 = (s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!m0_mask) {
      const float nm0 = (l0 > 0.0f) ? max(m0, sc0) : sc0;
      const float a0 = (l0 > 0.0f) ? exp(m0 - nm0) : 0.0f;
      const float b0 = exp(sc0 - nm0);
      l0 = fma(l0, a0, b0);
      o0 = fma(o0, a0, b0 * kv_v);
      m0 = nm0;
    }
    if (has_r1 && !m1_mask) {
      const float nm1 = (l1 > 0.0f) ? max(m1, sc1) : sc1;
      const float a1 = (l1 > 0.0f) ? exp(m1 - nm1) : 0.0f;
      const float b1 = exp(sc1 - nm1);
      l1 = fma(l1, a1, b1);
      o1 = fma(o1, a1, b1 * kv_v);
      m1 = nm1;
    }
  }

  if (sp == splits - 1) {
    for (int dr = 0; dr < a.block_rows; ++dr) {
      const ulong off = (ulong(si * a.block_rows + dr) * ulong(a.KV) + ulong(kvh)) * ulong(kHd) + ulong(tid);
      const float kv_k = a.drf_K[off];
      const float kv_v = a.drf_V[off];
      const float d0 = simd_sum(q0 * kv_k);
      const float d1 = simd_sum(q1 * kv_k);
      if (lane == 0u) {
        s_red[sg][0] = d0;
        s_red[sg][1] = d1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float sc0 = (s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]) * scale;
      const float sc1 = (s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]) * scale;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      {
        const float nm0 = (l0 > 0.0f) ? max(m0, sc0) : sc0;
        const float a0 = (l0 > 0.0f) ? exp(m0 - nm0) : 0.0f;
        const float b0 = exp(sc0 - nm0);
        l0 = fma(l0, a0, b0);
        o0 = fma(o0, a0, b0 * kv_v);
        m0 = nm0;
      }
      if (has_r1) {
        const float nm1 = (l1 > 0.0f) ? max(m1, sc1) : sc1;
        const float a1 = (l1 > 0.0f) ? exp(m1 - nm1) : 0.0f;
        const float b1 = exp(sc1 - nm1);
        l1 = fma(l1, a1, b1);
        o1 = fma(o1, a1, b1 * kv_v);
        m1 = nm1;
      }
    }
  }

  const ulong idx0 = (ulong(r0) * ulong(a.H) + ulong(h)) * ulong(splits) + ulong(sp);
  if (tid == 0u) {
    a.part_m[idx0] = m0;
    a.part_l[idx0] = l0;
  }
  a.part_o[idx0 * ulong(kHd) + ulong(tid)] = o0;
  if (has_r1) {
    const ulong idx1 = (ulong(r1) * ulong(a.H) + ulong(h)) * ulong(splits) + ulong(sp);
    if (tid == 0u) {
      a.part_m[idx1] = m1;
      a.part_l[idx1] = l1;
    }
    a.part_o[idx1 * ulong(kHd) + ulong(tid)] = o1;
  }
}

// Args for k_metal_dspark_pair_attn_multi_tq4 / _tq8.
// Grid: (H * num_splits, K * ((block_rows + 1) / 2), 1), Block: (128, 1, 1).
struct MetalDSparkPairAttnTqArgs {
  device const float*                 Q;
  device const uchar*                 pool_k;
  device const uchar*                 pool_v;
  device const ushort*                scale_k;
  device const ushort*                scale_v;
  device const MetalConstI32PtrEntry* page_tables;
  device const float*                 drf_K;
  device const float*                 drf_V;
  device const int*                   slot_arr;
  device const int*                   anchor_pos;
  device float*                       part_m;
  device float*                       part_l;
  device float*                       part_o;
  int                                 block_rows;
  int                                 H;
  int                                 KV;
  int                                 swa_win;
  int                                 page_size;
  int                                 num_splits;
  bool                                is_inkwell_v2;
};

struct DSparkPairAttnTqSmem {
  float  s_m[4][2];
  float  s_l[4][2];
  float4 s_o[4][2][32];
  float  s_tq4[16];
};

inline float4 ds_tq4_unpack4_tg(ushort pk, const threadgroup float* s_tq4) {
  return float4(
      s_tq4[pk & 15u],
      s_tq4[(pk >> 4u) & 15u],
      s_tq4[(pk >> 8u) & 15u],
      s_tq4[(pk >> 12u) & 15u]);
}

inline float4 ds_tq8_unpack4_raw(uint pk) {
  return float4(
      float(char(pk & 0xffu)),
      float(char((pk >> 8u) & 0xffu)),
      float(char((pk >> 16u) & 0xffu)),
      float(char((pk >> 24u) & 0xffu)));
}

template <int kKvBits>
inline void ds_pair_attn_multi_tq_core(
    constant MetalDSparkPairAttnTqArgs& a,
    threadgroup DSparkPairAttnTqSmem& smem,
    uint3 tgid,
    uint  tid,
    uint  sg,
    uint  lane) {
  if (kKvBits == 4 && tid < 16u) smem.s_tq4[tid] = kTq4Centroids[tid];
  if (kKvBits == 4) threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int kHd = 128;
  const int splits = max(1, a.num_splits);
  const int h = int(tgid.x) / splits;
  const int sp = int(tgid.x) % splits;
  const int pairs_per_owner = (a.block_rows + 1) >> 1;
  const int si = int(tgid.y) / pairs_per_owner;
  const int pair = int(tgid.y) - si * pairs_per_owner;
  const int r0_local = pair * 2;
  const int r1_local = r0_local + 1;
  const bool has_r1 = (r1_local < a.block_rows);
  const int r0 = si * a.block_rows + r0_local;
  const int r1 = r0 + 1;
  const int sl = a.slot_arr[si];
  const int apos = a.anchor_pos[si];
  const int kvh = h / (a.H / a.KV);
  const float scale = rsqrt(float(kHd));

  const int eff_swa = (a.is_inkwell_v2 && a.swa_win > 0) ? (a.swa_win - 1) : a.swa_win;
  const int k_start = (eff_swa > 0 && apos > eff_swa) ? (apos - eff_swa) : 0;
  const int span = (apos > k_start) ? (apos - k_start) : 0;
  const int beg = k_start + int((long(span) * long(sp)) / long(splits));
  const int end = k_start + int((long(span) * long(sp + 1)) / long(splits));

  const ulong q0_base = (ulong(r0) * ulong(a.H) + ulong(h)) * ulong(kHd);
  const ulong q1_base = (ulong(r1) * ulong(a.H) + ulong(h)) * ulong(kHd);
  const float4 q0_u = *reinterpret_cast<device const float4*>(a.Q + q0_base + ulong(lane * 4u));
  float4 q0_rot = q0_u;
  tq_fwht128_simd32(q0_rot, lane, /*inverse=*/false);
  float4 q1_u = float4(0.0f);
  float4 q1_rot = float4(0.0f);
  if (has_r1) {
    q1_u = *reinterpret_cast<device const float4*>(a.Q + q1_base + ulong(lane * 4u));
    q1_rot = q1_u;
    tq_fwht128_simd32(q1_rot, lane, /*inverse=*/false);
  }

  device const int* pt = a.page_tables[sl].ptr;
  float m0 = kDSparkNegInf, l0 = 0.0f;
  float4 o0_rot = float4(0.0f);
  float m1 = kDSparkNegInf, l1 = 0.0f;
  float4 o1_rot = float4(0.0f);

  for (int p = beg + int(sg); p < end; p += 4) {
    const int pid = pt[p / a.page_size];
    if (pid < 0) continue;
    const ulong slot_idx = ulong(pid) * ulong(a.page_size) + ulong(p % a.page_size);
    const ulong head_idx = slot_idx * ulong(a.KV) + ulong(kvh);
    const float sc_k = f16_to_f32(a.scale_k[head_idx]);
    const float sc_v = f16_to_f32(a.scale_v[head_idx]);
    float4 kv_f, vv_f;
    if (kKvBits == 4) {
      const ushort pk = *reinterpret_cast<device const ushort*>(a.pool_k + head_idx * 64ul + ulong(lane * 2u));
      const ushort pv = *reinterpret_cast<device const ushort*>(a.pool_v + head_idx * 64ul + ulong(lane * 2u));
      kv_f = ds_tq4_unpack4_tg(pk, smem.s_tq4);
      vv_f = ds_tq4_unpack4_tg(pv, smem.s_tq4);
    } else {
      const uint pk = *reinterpret_cast<device const uint*>(a.pool_k + head_idx * 128ul + ulong(lane * 4u));
      const uint pv = *reinterpret_cast<device const uint*>(a.pool_v + head_idx * 128ul + ulong(lane * 4u));
      kv_f = ds_tq8_unpack4_raw(pk);
      vv_f = ds_tq8_unpack4_raw(pv);
    }

    const float k_sc = sc_k * scale;
    const bool m0_mask = (a.is_inkwell_v2 && a.swa_win > 0 && ((apos + r0_local - p) >= a.swa_win));
    const bool m1_mask = (!has_r1) || (a.is_inkwell_v2 && a.swa_win > 0 && ((apos + r1_local - p) >= a.swa_win));
    if (!m0_mask) {
      const float d0 = fma(q0_rot.x, kv_f.x, fma(q0_rot.y, kv_f.y, fma(q0_rot.z, kv_f.z, q0_rot.w * kv_f.w)));
      const float sc0 = simd_sum(d0) * k_sc;
      const float nm0 = (l0 > 0.0f) ? max(m0, sc0) : sc0;
      const float a0 = (l0 > 0.0f) ? exp(m0 - nm0) : 0.0f;
      const float b0 = exp(sc0 - nm0);
      l0 = fma(l0, a0, b0);
      o0_rot = fma(o0_rot, float4(a0), vv_f * (b0 * sc_v));
      m0 = nm0;
    }
    if (!m1_mask) {
      const float d1 = fma(q1_rot.x, kv_f.x, fma(q1_rot.y, kv_f.y, fma(q1_rot.z, kv_f.z, q1_rot.w * kv_f.w)));
      const float sc1 = simd_sum(d1) * k_sc;
      const float nm1 = (l1 > 0.0f) ? max(m1, sc1) : sc1;
      const float a1 = (l1 > 0.0f) ? exp(m1 - nm1) : 0.0f;
      const float b1 = exp(sc1 - nm1);
      l1 = fma(l1, a1, b1);
      o1_rot = fma(o1_rot, float4(a1), vv_f * (b1 * sc_v));
      m1 = nm1;
    }
  }

  if (lane == 0u) {
    smem.s_m[sg][0] = m0;
    smem.s_l[sg][0] = l0;
    smem.s_m[sg][1] = m1;
    smem.s_l[sg][1] = l1;
  }
  smem.s_o[sg][0][lane] = o0_rot;
  smem.s_o[sg][1][lane] = o1_rot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    m0 = kDSparkNegInf; l0 = 0.0f;
    m1 = kDSparkNegInf; l1 = 0.0f;
    bool has0 = false, has1 = false;
    for (int ww = 0; ww < 4; ++ww) {
      if (smem.s_l[ww][0] > 0.0f) {
        m0 = has0 ? max(m0, smem.s_m[ww][0]) : smem.s_m[ww][0];
        has0 = true;
      }
      if (has_r1 && smem.s_l[ww][1] > 0.0f) {
        m1 = has1 ? max(m1, smem.s_m[ww][1]) : smem.s_m[ww][1];
        has1 = true;
      }
    }
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    for (int ww = 0; ww < 4; ++ww) {
      if (smem.s_l[ww][0] > 0.0f) {
        const float fac0 = exp(smem.s_m[ww][0] - m0);
        l0 += smem.s_l[ww][0] * fac0;
        o0 = fma(smem.s_o[ww][0][lane], float4(fac0), o0);
      }
      if (has_r1 && smem.s_l[ww][1] > 0.0f) {
        const float fac1 = exp(smem.s_m[ww][1] - m1);
        l1 += smem.s_l[ww][1] * fac1;
        o1 = fma(smem.s_o[ww][1][lane], float4(fac1), o1);
      }
    }
    if (l0 > 0.0f) tq_fwht128_simd32(o0, lane, /*inverse=*/true);
    if (has_r1 && l1 > 0.0f) tq_fwht128_simd32(o1, lane, /*inverse=*/true);

    if (sp == splits - 1) {
      for (int dr = 0; dr < a.block_rows; ++dr) {
        const ulong base_off = (ulong(si * a.block_rows + dr) * ulong(a.KV) + ulong(kvh)) * ulong(kHd);
        const float4 dk = *reinterpret_cast<device const float4*>(a.drf_K + base_off + ulong(lane * 4u));
        const float4 dv = *reinterpret_cast<device const float4*>(a.drf_V + base_off + ulong(lane * 4u));
        const float d0 = fma(q0_u.x, dk.x, fma(q0_u.y, dk.y, fma(q0_u.z, dk.z, q0_u.w * dk.w)));
        const float sc0 = simd_sum(d0) * scale;
        const float nm0 = (l0 > 0.0f) ? max(m0, sc0) : sc0;
        const float a0 = (l0 > 0.0f) ? exp(m0 - nm0) : 0.0f;
        const float b0 = exp(sc0 - nm0);
        l0 = fma(l0, a0, b0);
        o0 = fma(o0, float4(a0), dv * b0);
        m0 = nm0;
        if (has_r1) {
          const float d1 = fma(q1_u.x, dk.x, fma(q1_u.y, dk.y, fma(q1_u.z, dk.z, q1_u.w * dk.w)));
          const float sc1 = simd_sum(d1) * scale;
          const float nm1 = (l1 > 0.0f) ? max(m1, sc1) : sc1;
          const float a1 = (l1 > 0.0f) ? exp(m1 - nm1) : 0.0f;
          const float b1 = exp(sc1 - nm1);
          l1 = fma(l1, a1, b1);
          o1 = fma(o1, float4(a1), dv * b1);
          m1 = nm1;
        }
      }
    }

    const ulong idx0 = (ulong(r0) * ulong(a.H) + ulong(h)) * ulong(splits) + ulong(sp);
    if (lane == 0u) {
      a.part_m[idx0] = m0;
      a.part_l[idx0] = l0;
    }
    *reinterpret_cast<device float4*>(a.part_o + idx0 * ulong(kHd) + ulong(lane * 4u)) = o0;
    if (has_r1) {
      const ulong idx1 = (ulong(r1) * ulong(a.H) + ulong(h)) * ulong(splits) + ulong(sp);
      if (lane == 0u) {
        a.part_m[idx1] = m1;
        a.part_l[idx1] = l1;
      }
      *reinterpret_cast<device float4*>(a.part_o + idx1 * ulong(kHd) + ulong(lane * 4u)) = o1;
    }
  }
}

kernel void k_metal_dspark_pair_attn_multi_tq4(
    constant MetalDSparkPairAttnTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup DSparkPairAttnTqSmem smem;
  ds_pair_attn_multi_tq_core<4>(a, smem, tgid, tid, sg, lane);
}

kernel void k_metal_dspark_pair_attn_multi_tq8(
    constant MetalDSparkPairAttnTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup DSparkPairAttnTqSmem smem;
  ds_pair_attn_multi_tq_core<8>(a, smem, tgid, tid, sg, lane);
}

// Args for k_metal_dspark_pair_attn_reduce.
// Grid: (H, K * block_rows, 1), Block: (128, 1, 1).
struct MetalDSparkPairAttnReduceArgs {
  device const float* part_m;
  device const float* part_l;
  device const float* part_o;
  device float*       out;
  int                 H;
  int                 num_splits;
};

kernel void k_metal_dspark_pair_attn_reduce(
    constant MetalDSparkPairAttnReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  constexpr int kHd = 128;
  const int h = int(tgid.x);
  const int row = int(tgid.y);
  const int splits = max(1, a.num_splits);
  const ulong base = (ulong(row) * ulong(a.H) + ulong(h)) * ulong(splits);

  bool has_m = false;
  float gm = kDSparkNegInf;
  for (int sp = 0; sp < splits; ++sp) {
    if (a.part_l[base + ulong(sp)] > 0.0f) {
      const float pm = a.part_m[base + ulong(sp)];
      gm = has_m ? max(gm, pm) : pm;
      has_m = true;
    }
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float pl = a.part_l[base + ulong(sp)];
    if (pl <= 0.0f) continue;
    const float fac = exp(a.part_m[base + ulong(sp)] - gm);
    gl += pl * fac;
    go = fma(a.part_o[(base + ulong(sp)) * ulong(kHd) + ulong(tid)], fac, go);
  }
  a.out[(ulong(row) * ulong(a.H) + ulong(h)) * ulong(kHd) + ulong(tid)] =
      (gl > 0.0f) ? (go / gl) : 0.0f;
}

// ---------------------------------------------------------------------------
// 6. Draft Gather, Markov State Init, GRU Step, Hidden Out, Bias+Softcap, Top-64 Draw
// ---------------------------------------------------------------------------

// Args for k_metal_dspark_gather_draft_rows.
// Grid: ((K * n_draft * D + 255) / 256, 1, 1), Block: (256, 1, 1).
struct MetalDSparkGatherDraftRowsArgs {
  device const float* cur;
  device float*       dst;
  int                 K;
  int                 block_rows;
  int                 n_draft;
  int                 D;
};

kernel void k_metal_dspark_gather_draft_rows(
    constant MetalDSparkGatherDraftRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int idx = int(tgid.x) * 256 + int(tid);
  const int tot = a.K * a.n_draft * a.D;
  if (idx >= tot) return;
  const int row = idx / a.D;
  const int d = idx - row * a.D;
  const int si = row / a.n_draft;
  const int t = row - si * a.n_draft;
  a.dst[idx] = a.cur[ulong(si * a.block_rows + 1 + t) * ulong(a.D) + ulong(d)];
}

// Args for k_metal_dspark_init_markov_state.
// Grid: ((max(D, rank) + 255) / 256, K, 1), Block: (256, 1, 1).
struct MetalDSparkInitMarkovStateArgs {
  device const MetalU16PtrEntry* frnn_ptrs;
  device const int*              slot_arr;
  device const int*              anchor_pos;
  device const int*              anchor_toks;
  device float*                  dst_frnn;
  device float*                  dst_state;
  device int*                    dst_prev_tok;
  int                            K;
  int                            D;
  int                            rank;
  int                            ring_cap;
};

kernel void k_metal_dspark_init_markov_state(
    constant MetalDSparkInitMarkovStateArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  const int si = int(tgid.y);
  if (si >= a.K) return;
  if (i == 0) a.dst_prev_tok[si] = a.anchor_toks[si];
  if (i < a.rank) a.dst_state[ulong(si) * ulong(a.rank) + ulong(i)] = 0.0f;
  if (i < a.D) {
    const int sl = a.slot_arr[si];
    const int p = a.anchor_pos[si] - 1;
    if (p >= 0 && a.ring_cap > 0) {
      const int rp = p % a.ring_cap;
      a.dst_frnn[ulong(si) * ulong(a.D) + ulong(i)] =
          bf16_to_f32(a.frnn_ptrs[sl].ptr[ulong(rp) * ulong(a.D) + ulong(i)]);
    } else {
      a.dst_frnn[ulong(si) * ulong(a.D) + ulong(i)] = 0.0f;
    }
  }
}

// Args for k_metal_dspark_markov_gru_step_bf16 (K <= 8 per dispatch).
// Grid: ((rank + 7) / 8, 1, 1), Block: (256, 1, 1).
struct MetalDSparkMarkovGruStepBf16Args {
  device const int*    prev_toks;
  device const float*  state_in;
  device float*        state_out;
  device float*        latent_out;
  device const float*  cur_batch;
  device const float*  frnn_batch;
  device const ushort* markov_w1_bf16;
  device const ushort* rnn_proj_w;
  device const float*  rnn_proj_b;
  int                  K;
  int                  step;
  int                  cur_row_stride;
  int                  cur_row_off;
  int                  D;
  int                  rank;
};

template <int kK>
inline void ds_markov_gru_step_k(
    constant MetalDSparkMarkovGruStepBf16Args& a,
    int  r,
    int  K_actual,
    uint lane) {
  const int in_dim = 2 * a.rank + 2 * a.D;
  device const ushort* w0 = a.rnn_proj_w + ulong(r) * ulong(in_dim);
  device const ushort* w1 = a.rnn_proj_w + ulong(a.rank + r) * ulong(in_dim);
  device const ushort* w2 = a.rnn_proj_w + ulong(2 * a.rank + r) * ulong(in_dim);

  device const ushort* mw_rows[kK];
  #pragma unroll
  for (int si = 0; si < kK; ++si) {
    const int s_clamped = (si < K_actual) ? si : 0;
    mw_rows[si] = a.markov_w1_bf16 + ulong(a.prev_toks[s_clamped]) * ulong(a.rank);
  }

  float d0[kK], d1[kK], d2[kK];
  #pragma unroll
  for (int si = 0; si < kK; ++si) {
    d0[si] = 0.0f;
    d1[si] = 0.0f;
    d2[si] = 0.0f;
  }

  for (int i = int(lane) * 4; i < a.rank; i += 128) {
    const ushort4 a0 = *reinterpret_cast<device const ushort4*>(w0 + i);
    const ushort4 b0 = *reinterpret_cast<device const ushort4*>(w0 + a.rank + i);
    const ushort4 a1 = *reinterpret_cast<device const ushort4*>(w1 + i);
    const ushort4 b1 = *reinterpret_cast<device const ushort4*>(w1 + a.rank + i);
    const ushort4 a2 = *reinterpret_cast<device const ushort4*>(w2 + i);
    const ushort4 b2 = *reinterpret_cast<device const ushort4*>(w2 + a.rank + i);
    #pragma unroll
    for (int si = 0; si < kK; ++si) {
      if (kK < 8 || si < K_actual) {
        const float4 sv = *reinterpret_cast<device const float4*>(
            a.state_in + ulong(si) * ulong(a.rank) + ulong(i));
        const ushort4 mv = *reinterpret_cast<device const ushort4*>(mw_rows[si] + i);
        d0[si] = ds_dot4_bf16_f32(a0, sv, ds_dot4_bf16_bf16(b0, mv, d0[si]));
        d1[si] = ds_dot4_bf16_f32(a1, sv, ds_dot4_bf16_bf16(b1, mv, d1[si]));
        d2[si] = ds_dot4_bf16_f32(a2, sv, ds_dot4_bf16_bf16(b2, mv, d2[si]));
      }
    }
  }

  const int off_h = 2 * a.rank;
  const int off_c = 2 * a.rank + a.D;
  for (int i = int(lane) * 4; i < a.D; i += 128) {
    const ushort4 a0 = *reinterpret_cast<device const ushort4*>(w0 + off_h + i);
    const ushort4 b0 = *reinterpret_cast<device const ushort4*>(w0 + off_c + i);
    const ushort4 a1 = *reinterpret_cast<device const ushort4*>(w1 + off_h + i);
    const ushort4 b1 = *reinterpret_cast<device const ushort4*>(w1 + off_c + i);
    const ushort4 a2 = *reinterpret_cast<device const ushort4*>(w2 + off_h + i);
    const ushort4 b2 = *reinterpret_cast<device const ushort4*>(w2 + off_c + i);
    #pragma unroll
    for (int si = 0; si < kK; ++si) {
      if (kK < 8 || si < K_actual) {
        const float4 hv = *reinterpret_cast<device const float4*>(
            a.cur_batch + ulong(si * a.cur_row_stride + a.cur_row_off) * ulong(a.D) + ulong(i));
        const float4 cv = *reinterpret_cast<device const float4*>(
            a.frnn_batch + ulong(si) * ulong(a.D) + ulong(i));
        d0[si] = ds_dot4_bf16_f32(a0, hv, ds_dot4_bf16_f32(b0, cv, d0[si]));
        d1[si] = ds_dot4_bf16_f32(a1, hv, ds_dot4_bf16_f32(b1, cv, d1[si]));
        d2[si] = ds_dot4_bf16_f32(a2, hv, ds_dot4_bf16_f32(b2, cv, d2[si]));
      }
    }
  }

  const float rb0 = (a.rnn_proj_b != nullptr) ? a.rnn_proj_b[r] : 0.0f;
  const float rb1 = (a.rnn_proj_b != nullptr) ? a.rnn_proj_b[a.rank + r] : 0.0f;
  const float rb2 = (a.rnn_proj_b != nullptr) ? a.rnn_proj_b[2 * a.rank + r] : 0.0f;
  #pragma unroll
  for (int si = 0; si < kK; ++si) {
    if (kK < 8 || si < K_actual) {
      const float s0 = simd_sum(d0[si]) + rb0;
      const float s1 = simd_sum(d1[si]) + rb1;
      const float s2 = simd_sum(d2[si]) + rb2;
      if (lane == 0u) {
        const float gate = 1.0f / (1.0f + exp(-s0));
        const float cand = tanh(s1);
        const ulong idx = ulong(si) * ulong(a.rank) + ulong(r);
        a.state_out[idx] = fma(gate, a.state_in[idx] - cand, cand);
        a.latent_out[idx] = tanh(s2);
      }
    }
  }
}

kernel void k_metal_dspark_markov_gru_step_bf16(
    constant MetalDSparkMarkovGruStepBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int r = int(tgid.x) * 8 + int(sg);
  if (r >= a.rank) return;
  const int K = min(a.K, 8);
  if (K <= 0) return;
  switch (K) {
    case 1: ds_markov_gru_step_k<1>(a, r, 1, lane); break;
    case 2: ds_markov_gru_step_k<2>(a, r, 2, lane); break;
    case 3: ds_markov_gru_step_k<3>(a, r, 3, lane); break;
    case 4: ds_markov_gru_step_k<4>(a, r, 4, lane); break;
    default: ds_markov_gru_step_k<8>(a, r, K, lane); break;
  }
}

// Args for k_metal_dspark_markov_hidden_out_bf16 (K <= 8 per dispatch).
// Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1).
struct MetalDSparkMarkovHiddenOutBf16Args {
  device const float*  latent_batch;
  device const ushort* hidden_out_w;
  device const float*  hidden_out_b;
  device float*        corr_batch;
  int                  K;
  int                  D;
  int                  rank;
};

template <int kK>
inline void ds_markov_hidden_out_k(
    constant MetalDSparkMarkovHiddenOutBf16Args& a,
    int  d,
    int  K_actual,
    uint lane) {
  device const ushort* wh = a.hidden_out_w + ulong(d) * ulong(a.rank);
  float acc[kK];
  #pragma unroll
  for (int si = 0; si < kK; ++si) acc[si] = 0.0f;
  for (int r = int(lane) * 8; r < a.rank; r += 256) {
    const ushort4 w0 = *reinterpret_cast<device const ushort4*>(wh + r);
    const ushort4 w1 = *reinterpret_cast<device const ushort4*>(wh + r + 4);
    #pragma unroll
    for (int si = 0; si < kK; ++si) {
      if (kK < 8 || si < K_actual) {
        device const float* lat = a.latent_batch + ulong(si) * ulong(a.rank) + ulong(r);
        const float4 l0 = *reinterpret_cast<device const float4*>(lat);
        const float4 l1 = *reinterpret_cast<device const float4*>(lat + 4);
        acc[si] = ds_dot4_bf16_f32(w1, l1, ds_dot4_bf16_f32(w0, l0, acc[si]));
      }
    }
  }
  const float hb = (a.hidden_out_b != nullptr) ? a.hidden_out_b[d] : 0.0f;
  #pragma unroll
  for (int si = 0; si < kK; ++si) {
    if (kK < 8 || si < K_actual) {
      const float v = simd_sum(acc[si]) + hb;
      if (lane == 0u) a.corr_batch[ulong(si) * ulong(a.D) + ulong(d)] = v;
    }
  }
}

kernel void k_metal_dspark_markov_hidden_out_bf16(
    constant MetalDSparkMarkovHiddenOutBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int d = int(tgid.x) * 8 + int(sg);
  if (d >= a.D) return;
  const int K = min(a.K, 8);
  if (K <= 0) return;
  switch (K) {
    case 1: ds_markov_hidden_out_k<1>(a, d, 1, lane); break;
    case 2: ds_markov_hidden_out_k<2>(a, d, 2, lane); break;
    case 3: ds_markov_hidden_out_k<3>(a, d, 3, lane); break;
    case 4: ds_markov_hidden_out_k<4>(a, d, 4, lane); break;
    default: ds_markov_hidden_out_k<8>(a, d, K, lane); break;
  }
}

// Args for k_metal_dspark_v2_add_markov_bias_softcap_bf16 (K <= 8 per dispatch).
// Grid: ((V + 7) / 8, 1, 1), Block: (256, 1, 1).
struct MetalDSparkV2AddMarkovBiasSoftcapArgs {
  device const float*  latent_batch;
  device const ushort* markov_w2_bf16;
  device const float*  markov_w2_bias;
  device const float*  base_logits;
  device float*        final_logits;
  int                  K;
  int                  n_draft;
  int                  step_idx;
  int                  V;
  int                  rank;
  float                softcap;
};

template <int kK>
inline void ds_v2_add_markov_bias_k(
    constant MetalDSparkV2AddMarkovBiasSoftcapArgs& a,
    int  v,
    int  K_actual,
    uint lane) {
  device const ushort* w_row = a.markov_w2_bf16 + ulong(v) * ulong(a.rank);
  float acc[kK];
  #pragma unroll
  for (int si = 0; si < kK; ++si) acc[si] = 0.0f;
  for (int r = int(lane) * 8; r < a.rank; r += 256) {
    const ushort4 w0 = *reinterpret_cast<device const ushort4*>(w_row + r);
    const ushort4 w1 = *reinterpret_cast<device const ushort4*>(w_row + r + 4);
    #pragma unroll
    for (int si = 0; si < kK; ++si) {
      if (kK < 8 || si < K_actual) {
        device const float* lat = a.latent_batch + ulong(si) * ulong(a.rank) + ulong(r);
        const float4 l0 = *reinterpret_cast<device const float4*>(lat);
        const float4 l1 = *reinterpret_cast<device const float4*>(lat + 4);
        acc[si] = ds_dot4_bf16_f32(w1, l1, ds_dot4_bf16_f32(w0, l0, acc[si]));
      }
    }
  }

  const float mb = (a.markov_w2_bias != nullptr) ? a.markov_w2_bias[v] : 0.0f;
  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;
  #pragma unroll
  for (int si = 0; si < kK; ++si) {
    if (kK < 8 || si < K_actual) {
      const float bias = simd_sum(acc[si]) + mb;
      if (lane == 0u) {
        const ulong base_idx = ulong(si * a.n_draft + a.step_idx) * ulong(a.V) + ulong(v);
        const float raw = a.base_logits[base_idx] + bias;
        const float out_v = (a.softcap > 0.0f) ? (a.softcap * tanh(raw * inv_cap)) : raw;
        a.final_logits[ulong(si) * ulong(a.V) + ulong(v)] = out_v;
      }
    }
  }
}

kernel void k_metal_dspark_v2_add_markov_bias_softcap_bf16(
    constant MetalDSparkV2AddMarkovBiasSoftcapArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int v = int(tgid.x) * 8 + int(sg);
  if (v >= a.V) return;
  const int K = min(a.K, 8);
  if (K <= 0) return;
  switch (K) {
    case 1: ds_v2_add_markov_bias_k<1>(a, v, 1, lane); break;
    case 2: ds_v2_add_markov_bias_k<2>(a, v, 2, lane); break;
    case 3: ds_v2_add_markov_bias_k<3>(a, v, 3, lane); break;
    case 4: ds_v2_add_markov_bias_k<4>(a, v, 4, lane); break;
    default: ds_v2_add_markov_bias_k<8>(a, v, K, lane); break;
  }
}

// Args for k_metal_dspark_v2_top64_draw.
// Grid: (K, 1, 1), Block: (256, 1, 1).
// Note: `uniforms` receives C++ `const double*` (8-byte pointer) decoded via ds_f64_bits_to_f32.
struct MetalDSparkV2Top64DrawArgs {
  device const float* final_logits;  // [K, V]
  device const float* temps;         // [K]
  device const ulong* uniforms;      // [K * 7] raw IEEE-754 float64 bits
  device int*         prev_toks;     // [K]
  device int*         out_tokens;    // [K * n_draft]
  int                 K;
  int                 n_draft;
  int                 step_idx;
  int                 V;
  int                 top_k_cfg;
};

kernel void k_metal_dspark_v2_top64_draw(
    constant MetalDSparkV2Top64DrawArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int si = int(tgid.x);
  if (si >= a.K || a.V <= 0) return;

  device const float* lgs = a.final_logits + ulong(si) * ulong(a.V);
  const float temp = a.temps[si];

  if (temp <= 0.0f) {
    float bv = kDSparkNegInf;
    int bi = 0x7fffffff;
    for (int v = int(tid); v < a.V; v += 256) {
      const float val = lgs[v];
      if (val > bv || (val == bv && v < bi)) {
        bv = val;
        bi = v;
      }
    }
    threadgroup float sv[256];
    threadgroup int sid[256];
    sv[tid] = bv;
    sid[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
      if (int(tid) < s) {
        if (sv[tid + uint(s)] > sv[tid] ||
            (sv[tid + uint(s)] == sv[tid] && sid[tid + uint(s)] < sid[tid])) {
          sv[tid] = sv[tid + uint(s)];
          sid[tid] = sid[tid + uint(s)];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      const int picked = sid[0];
      a.out_tokens[ulong(si * a.n_draft + a.step_idx)] = picked;
      a.prev_toks[si] = picked;
    }
    return;
  }

  const int top_k = (a.top_k_cfg > 0 && a.top_k_cfg <= kDSparkV2TopK)
                        ? min(a.top_k_cfg, a.V)
                        : min(kDSparkV2TopK, a.V);

  threadgroup atomic_uint s_hist[256];
  threadgroup uint        s_prefix;
  threadgroup uint        s_mask;
  threadgroup int         s_rem;
  threadgroup atomic_int  s_cnt;
  threadgroup float       s_vals[64];
  threadgroup int         s_ids[64];
  threadgroup uchar       s_eq_flag[256];
  threadgroup atomic_uint s_any_eq;

  if (tid == 0u) {
    s_prefix = 0u;
    s_mask = 0u;
    s_rem = top_k;
    atomic_store_explicit(&s_cnt, 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cur_pref = s_prefix;
    const uint cur_mask = s_mask;
    for (int v = int(tid); v < a.V; v += 256) {
      const uint u = ds_float_to_sortable_asc(lgs[v]);
      if ((u & cur_mask) == cur_pref) {
        atomic_fetch_add_explicit(&s_hist[(u >> uint(shift)) & 0xffu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      int cum = 0;
      const int rem = s_rem;
      uint win_b = 0u;
      for (int b = 255; b >= 0; --b) {
        const int c = int(atomic_load_explicit(&s_hist[b], memory_order_relaxed));
        if (cum + c >= rem) {
          win_b = uint(b);
          s_rem = rem - cum;
          break;
        }
        cum += c;
      }
      s_prefix = cur_pref | (win_b << uint(shift));
      s_mask = cur_mask | (0xffu << uint(shift));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint thresh = s_prefix;
  for (int v = int(tid); v < a.V; v += 256) {
    const float val = lgs[v];
    if (ds_float_to_sortable_asc(val) > thresh) {
      const int idx = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
      if (idx < top_k) {
        s_vals[idx] = val;
        s_ids[idx] = v;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int v0 = 0; v0 < a.V; v0 += 256) {
    const int cur_cnt = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    if (cur_cnt >= top_k) break;
    if (tid == 0u) atomic_store_explicit(&s_any_eq, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int v = v0 + int(tid);
    const uchar eq = (v < a.V && ds_float_to_sortable_asc(lgs[v]) == thresh) ? 1u : 0u;
    s_eq_flag[tid] = eq;
    if (simd_any(eq != 0u) && lane == 0u) {
      atomic_store_explicit(&s_any_eq, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&s_any_eq, memory_order_relaxed) != 0u) {
      if (tid == 0u) {
        int c = atomic_load_explicit(&s_cnt, memory_order_relaxed);
        for (int j = 0; j < 256 && c < top_k; ++j) {
          if (s_eq_flag[j] != 0u) {
            const int vj = v0 + j;
            s_vals[c] = lgs[vj];
            s_ids[c] = vj;
            ++c;
          }
        }
        atomic_store_explicit(&s_cnt, c, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid != 0u) return;
  const int n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), top_k);
  if (n <= 0) {
    a.out_tokens[ulong(si * a.n_draft + a.step_idx)] = 0;
    a.prev_toks[si] = 0;
    return;
  }

  for (int i = 0; i < n; ++i) {
    int best = i;
    for (int j = i + 1; j < n; ++j) {
      if (s_vals[j] > s_vals[best] || (s_vals[j] == s_vals[best] && s_ids[j] < s_ids[best])) {
        best = j;
      }
    }
    if (best != i) {
      const float tv = s_vals[i];
      const int ti = s_ids[i];
      s_vals[i] = s_vals[best];
      s_ids[i] = s_ids[best];
      s_vals[best] = tv;
      s_ids[best] = ti;
    }
  }

  const float max_v = s_vals[0];
  const float inv_t = 1.0f / temp;
  float z = 0.0f;
  for (int i = 0; i < n; ++i) {
    z += exp((s_vals[i] - max_v) * inv_t);
  }
  const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  float u = ds_f64_bits_to_f32(a.uniforms[ulong(si * kDSparkMaxDraft + a.step_idx)]);
  if (u < 0.0f) u = 0.0f;
  float cdf = 0.0f;
  int picked = s_ids[n - 1];
  for (int i = 0; i < n; ++i) {
    cdf += exp((s_vals[i] - max_v) * inv_t) * inv_z;
    if (u < cdf) {
      picked = s_ids[i];
      break;
    }
  }
  a.out_tokens[ulong(si * a.n_draft + a.step_idx)] = picked;
  a.prev_toks[si] = picked;
}
