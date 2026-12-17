// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Kernels for Gemma-4 Text Trunk.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// Provides:
//   - Q8_0 and BF16 matrix-vector/matrix-matrix kernels (4-row batching)
//   - RMSNorm (scaled BF16 weights and unscaled v_norm)
//   - Per-head RMSNorm + exact split-half RoPE (default & proportional)
//   - Multi-block (N*128) paged/ring KV writer & online-softmax attention (FP16/TQ8/TQ4)
//   - GeGLU (gelu_pytorch_tanh), PLE combine/gate, layer_scalar, softcap, upper-loop feedback

// ---------------------------------------------------------------------------
// 1. Q8_0 & BF16 Dense Linear Kernels (M-batched up to 4 rows per TG)
// ---------------------------------------------------------------------------

struct MetalG4MatmulQ8Args {
  device const float* X;      // [M, K]
  device const uchar* W_q8;   // [N, K] Q8_0 (34 B / 32 elems)
  device float*       Y;      // [M, N]
  int                 M;
  int                 N;
  int                 K;
};

// Grid: (N, ceil(M / 4), 1), Block: (128, 1, 1)
kernel void k_metal_g4_matmul_q8_0(
    constant MetalG4MatmulQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x);
  const int m0 = int(tgid.y) * 4;
  if (n >= a.N || m0 >= a.M) return;

  const int n_blk = a.K >> 5;
  const ulong row_bytes = ulong(n_blk) * kMetalQ8_0BlockBytes;
  device const uchar* w_row = a.W_q8 + ulong(n) * row_bytes;

  const bool has1 = (m0 + 1 < a.M);
  const bool has2 = (m0 + 2 < a.M);
  const bool has3 = (m0 + 3 < a.M);
  device const float4* x0 = (device const float4*)(a.X + ulong(m0) * ulong(a.K));
  device const float4* x1 = has1 ? (device const float4*)(a.X + ulong(m0 + 1) * ulong(a.K)) : x0;
  device const float4* x2 = has2 ? (device const float4*)(a.X + ulong(m0 + 2) * ulong(a.K)) : x0;
  device const float4* x3 = has3 ? (device const float4*)(a.X + ulong(m0 + 3) * ulong(a.K)) : x0;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int sub = int(tid & 7u);
  for (int b = int(tid >> 3u); b < n_blk; b += 16) {
    device const uchar* blk = w_row + ulong(b) * kMetalQ8_0BlockBytes;
    const ushort dbits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
    const float sc = f16_to_f32(dbits);
    device const ushort* q2 = (device const ushort*)(blk + 2 + sub * 4);
    const ushort u0 = q2[0];
    const ushort u1 = q2[1];
    const float4 wv = float4(float(char(u0 & 0xffu)),
                             float(char(u0 >> 8u)),
                             float(char(u1 & 0xffu)),
                             float(char(u1 >> 8u))) * sc;
    const int k4 = (b << 3) + sub;
    const float4 v0 = x0[k4];
    acc0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, acc0))));
    if (has1) {
      const float4 v1 = x1[k4];
      acc1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, acc1))));
    }
    if (has2) {
      const float4 v2 = x2[k4];
      acc2 = fma(wv.x, v2.x, fma(wv.y, v2.y, fma(wv.z, v2.z, fma(wv.w, v2.w, acc2))));
    }
    if (has3) {
      const float4 v3 = x3[k4];
      acc3 = fma(wv.x, v3.x, fma(wv.y, v3.y, fma(wv.z, v3.z, fma(wv.w, v3.w, acc3))));
    }
  }

  threadgroup float s_red[4][4];
  const float s0 = simd_sum(acc0);
  const float s1 = has1 ? simd_sum(acc1) : 0.0f;
  const float s2 = has2 ? simd_sum(acc2) : 0.0f;
  const float s3 = has3 ? simd_sum(acc3) : 0.0f;
  if (lane == 0u) {
    s_red[0][sg] = s0;
    s_red[1][sg] = s1;
    s_red[2][sg] = s2;
    s_red[3][sg] = s3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 4u && (m0 + int(tid)) < a.M) {
    const float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    a.Y[ulong(m0 + int(tid)) * ulong(a.N) + ulong(n)] = tot;
  }
}

struct MetalG4MatmulBf16Args {
  device const float*  X;       // [M, K]
  device const ushort* W_bf16;  // [N, K] BF16
  device float*        Y;       // [M, N]
  int                  M;
  int                  N;
  int                  K;
};

// Grid: (N, ceil(M / 4), 1), Block: (128, 1, 1)
kernel void k_metal_g4_matmul_bf16(
    constant MetalG4MatmulBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x);
  const int m0 = int(tgid.y) * 4;
  if (n >= a.N || m0 >= a.M) return;

  const int k4_max = a.K >> 2;
  device const uint2* w4 = (device const uint2*)(a.W_bf16 + ulong(n) * ulong(a.K));

  const bool has1 = (m0 + 1 < a.M);
  const bool has2 = (m0 + 2 < a.M);
  const bool has3 = (m0 + 3 < a.M);
  device const float4* x0 = (device const float4*)(a.X + ulong(m0) * ulong(a.K));
  device const float4* x1 = has1 ? (device const float4*)(a.X + ulong(m0 + 1) * ulong(a.K)) : x0;
  device const float4* x2 = has2 ? (device const float4*)(a.X + ulong(m0 + 2) * ulong(a.K)) : x0;
  device const float4* x3 = has3 ? (device const float4*)(a.X + ulong(m0 + 3) * ulong(a.K)) : x0;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int j = int(tid); j < k4_max; j += 128) {
    const uint2 wp = w4[j];
    const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xffffu)),
                             bf16_to_f32(ushort(wp.x >> 16u)),
                             bf16_to_f32(ushort(wp.y & 0xffffu)),
                             bf16_to_f32(ushort(wp.y >> 16u)));
    const float4 v0 = x0[j];
    acc0 = fma(wv.x, v0.x, fma(wv.y, v0.y, fma(wv.z, v0.z, fma(wv.w, v0.w, acc0))));
    if (has1) {
      const float4 v1 = x1[j];
      acc1 = fma(wv.x, v1.x, fma(wv.y, v1.y, fma(wv.z, v1.z, fma(wv.w, v1.w, acc1))));
    }
    if (has2) {
      const float4 v2 = x2[j];
      acc2 = fma(wv.x, v2.x, fma(wv.y, v2.y, fma(wv.z, v2.z, fma(wv.w, v2.w, acc2))));
    }
    if (has3) {
      const float4 v3 = x3[j];
      acc3 = fma(wv.x, v3.x, fma(wv.y, v3.y, fma(wv.z, v3.z, fma(wv.w, v3.w, acc3))));
    }
  }

  threadgroup float s_red[4][4];
  const float s0 = simd_sum(acc0);
  const float s1 = has1 ? simd_sum(acc1) : 0.0f;
  const float s2 = has2 ? simd_sum(acc2) : 0.0f;
  const float s3 = has3 ? simd_sum(acc3) : 0.0f;
  if (lane == 0u) {
    s_red[0][sg] = s0;
    s_red[1][sg] = s1;
    s_red[2][sg] = s2;
    s_red[3][sg] = s3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 4u && (m0 + int(tid)) < a.M) {
    const float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    a.Y[ulong(m0 + int(tid)) * ulong(a.N) + ulong(n)] = tot;
  }
}

// ---------------------------------------------------------------------------
// 2. RMSNorm & Per-Head RMSNorm + Split-Half RoPE
// ---------------------------------------------------------------------------

struct MetalG4RmsNormArgs {
  device const float*  src;
  device const ushort* w_bf16;  // nullable for unscaled RMSNorm
  device float*        dst;
  int                  M;
  int                  D;
  float                eps;
  float                pre_scale;
};

// Grid: (M, 1, 1), Block: (256, 1, 1)
kernel void k_metal_g4_rmsnorm_f32(
    constant MetalG4RmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  device const float* x = a.src + ulong(m) * ulong(a.D);
  device float* y = a.dst + ulong(m) * ulong(a.D);

  float sum_sq = 0.0f;
  for (int i = int(tid); i < a.D; i += 256) {
    const float v = x[i] * a.pre_scale;
    sum_sq = fma(v, v, sum_sq);
  }
  threadgroup float smem[8];
  const float tot = metal_tg_sum256(sum_sq, smem, lane, sg);
  threadgroup float s_inv;
  if (tid == 0u) {
    s_inv = rsqrt(tot / float(a.D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = s_inv;

  for (int i = int(tid); i < a.D; i += 256) {
    const float w = (a.w_bf16 != nullptr) ? bf16_to_f32(a.w_bf16[i]) : 1.0f;
    y[i] = (x[i] * a.pre_scale) * inv * w;
  }
}

struct MetalG4HeadNormRopeArgs {
  device const float*  src;       // [M, n_heads, hd]
  device const ushort* w_bf16;    // [hd] or nullptr
  device const float*  cos_sin;   // [max_seq, hd] packed [cos(0..half), sin(0..half)]
  device float*        dst;       // [M, n_heads, hd]
  int                  M;
  int                  n_heads;
  int                  hd;
  int                  pos_offset;
  float                eps;
  int                  apply_rope;
};

// Grid: (n_heads, M, 1), Block: (256, 1, 1)
kernel void k_metal_g4_head_rmsnorm_rope_f32(
    constant MetalG4HeadNormRopeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.M) return;

  const ulong base = (ulong(m) * ulong(a.n_heads) + ulong(h)) * ulong(a.hd);
  device const float* x = a.src + base;
  device float* y = a.dst + base;

  float sum_sq = 0.0f;
  for (int i = int(tid); i < a.hd; i += 256) {
    const float v = x[i];
    sum_sq = fma(v, v, sum_sq);
  }
  threadgroup float smem[8];
  const float tot = metal_tg_sum256(sum_sq, smem, lane, sg);
  threadgroup float s_inv;
  if (tid == 0u) {
    s_inv = rsqrt(tot / float(a.hd) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = s_inv;

  if (a.apply_rope == 0) {
    for (int i = int(tid); i < a.hd; i += 256) {
      const float w = (a.w_bf16 != nullptr) ? bf16_to_f32(a.w_bf16[i]) : 1.0f;
      y[i] = x[i] * inv * w;
    }
    return;
  }

  const int half_dim = a.hd >> 1;
  const int pos = a.pos_offset + m;
  device const float* cs = a.cos_sin + ulong(pos) * ulong(a.hd);
  for (int i = int(tid); i < half_dim; i += 256) {
    const float w0 = (a.w_bf16 != nullptr) ? bf16_to_f32(a.w_bf16[i]) : 1.0f;
    const float w1 = (a.w_bf16 != nullptr) ? bf16_to_f32(a.w_bf16[i + half_dim]) : 1.0f;
    const float x0 = x[i] * inv * w0;
    const float x1 = x[i + half_dim] * inv * w1;
    const float c = cs[i];
    const float s = cs[half_dim + i];
    y[i] = x0 * c - x1 * s;
    y[i + half_dim] = x1 * c + x0 * s;
  }
}

// ---------------------------------------------------------------------------
// 3. Multi-Block (N*128) Paged/Ring KV Cache Write (FP16 / TQ8 / TQ4)
// ---------------------------------------------------------------------------

struct MetalG4KvWriteArgs {
  device const float* K;          // [M, n_kv, hd]
  device const float* V;          // [M, n_kv, hd]
  device uchar*       kv_pool;    // slot pool base
  int                 M;
  int                 n_kv;
  int                 hd;
  int                 pos_offset;
  int                 ring_tokens;  // >0 for sliding ring, 0 for full linear
  int                 page_tokens;
  int                 kv_mode;      // 0=FP16, 1=TQ8, 2=TQ4
  ulong               page_bytes;
  ulong               half_stride;
  ulong               half_payload;
};

// Grid: (n_blocks * n_kv, M, 1), Block: (32, 1, 1) (1 simdgroup per 128-dim block)
kernel void k_metal_g4_kv_write(
    constant MetalG4KvWriteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int n_blocks = a.hd >> 7;
  const int kv_blk = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || kv_blk >= n_blocks * a.n_kv) return;

  const int kv_h = kv_blk / n_blocks;
  const int blk_b = kv_blk % n_blocks;

  const int log_pos = a.pos_offset + m;
  const int phys_pos = (a.ring_tokens > 0) ? (log_pos % a.ring_tokens) : log_pos;
  const int page_idx = phys_pos / a.page_tokens;
  const int tok_in_page = phys_pos % a.page_tokens;

  device uchar* page_ptr = a.kv_pool + ulong(page_idx) * a.page_bytes;
  const ulong tok_head_idx = ulong(tok_in_page) * ulong(a.n_kv) + ulong(kv_h);
  const ulong elem_off = (ulong(m) * ulong(a.n_kv) + ulong(kv_h)) * ulong(a.hd) + ulong(blk_b) * 128ul;

  const float4 k4_in = ((device const float4*)(a.K + elem_off))[lane];
  const float4 v4_in = ((device const float4*)(a.V + elem_off))[lane];

  if (a.kv_mode == 0) {
    // FP16: 512 B per 256-dim head, 1024 B per 512-dim head
    const ulong hd_bytes = ulong(a.hd) * 2ul;
    const ulong b_off = ulong(blk_b) * 256ul + ulong(lane) * 8ul;
    device ushort* kp = (device ushort*)(page_ptr + tok_head_idx * hd_bytes + b_off);
    device ushort* vp = (device ushort*)(page_ptr + a.half_stride + tok_head_idx * hd_bytes + b_off);
    kp[0] = f32_to_f16(k4_in.x); kp[1] = f32_to_f16(k4_in.y);
    kp[2] = f32_to_f16(k4_in.z); kp[3] = f32_to_f16(k4_in.w);
    vp[0] = f32_to_f16(v4_in.x); vp[1] = f32_to_f16(v4_in.y);
    vp[2] = f32_to_f16(v4_in.z); vp[3] = f32_to_f16(v4_in.w);
    return;
  }

  float4 rk = k4_in;
  float4 rv = v4_in;
  tq_fwht128_simd32(rk, lane, false);
  tq_fwht128_simd32(rv, lane, false);

  const ulong scale_row_off = tok_head_idx * ulong(n_blocks) * 2ul + ulong(blk_b) * 2ul;

  if (a.kv_mode == 1) {
    // TQ8: 128 B payload + 2 B FP16 scale per 128-dim block
    const float kmax = simd_max(max(max(fabs(rk.x), fabs(rk.y)), max(fabs(rk.z), fabs(rk.w))));
    const float vmax = simd_max(max(max(fabs(rv.x), fabs(rv.y)), max(fabs(rv.z), fabs(rv.w))));
    const float ksc = (kmax > 1e-12f) ? (kmax / 127.0f) : 0.0f;
    const float kinv = (kmax > 1e-12f) ? (127.0f / kmax) : 0.0f;
    const float vsc = (vmax > 1e-12f) ? (vmax / 127.0f) : 0.0f;
    const float vinv = (vmax > 1e-12f) ? (127.0f / vmax) : 0.0f;

    const ulong hd_pay = ulong(a.hd);
    const ulong p_off = ulong(blk_b) * 128ul + ulong(lane) * 4ul;
    device char* kp = (device char*)(page_ptr + tok_head_idx * hd_pay + p_off);
    device char* vp = (device char*)(page_ptr + a.half_stride + tok_head_idx * hd_pay + p_off);
    kp[0] = char(clamp(int(rint(rk.x * kinv)), -127, 127));
    kp[1] = char(clamp(int(rint(rk.y * kinv)), -127, 127));
    kp[2] = char(clamp(int(rint(rk.z * kinv)), -127, 127));
    kp[3] = char(clamp(int(rint(rk.w * kinv)), -127, 127));
    vp[0] = char(clamp(int(rint(rv.x * vinv)), -127, 127));
    vp[1] = char(clamp(int(rint(rv.y * vinv)), -127, 127));
    vp[2] = char(clamp(int(rint(rv.z * vinv)), -127, 127));
    vp[3] = char(clamp(int(rint(rv.w * vinv)), -127, 127));
    if (lane == 0u) {
      *(device ushort*)(page_ptr + a.half_payload + scale_row_off) = f32_to_f16(ksc);
      *(device ushort*)(page_ptr + a.half_stride + a.half_payload + scale_row_off) = f32_to_f16(vsc);
    }
    return;
  }

  // TQ4: 64 B payload + 2 B FP16 scale per 128-dim block
  const float kuu = simd_sum(dot(rk, rk));
  const float krms = sqrt(kuu * (1.0f / 128.0f));
  const float vuu = simd_sum(dot(rv, rv));
  const float vrms = sqrt(vuu * (1.0f / 128.0f));

  uint4 kq = uint4(0u);
  uint4 vq = uint4(0u);
  float kc_dot = 0.0f;
  float vc_dot = 0.0f;
  float vc_sq = 0.0f;
  if (krms > 1e-12f) {
    const float ik = 1.0f / krms;
    kq = uint4(tq_tq4_quantize(rk.x * ik), tq_tq4_quantize(rk.y * ik),
               tq_tq4_quantize(rk.z * ik), tq_tq4_quantize(rk.w * ik));
    const float4 kc = float4(tq_tq4_centroid(kq.x), tq_tq4_centroid(kq.y),
                             tq_tq4_centroid(kq.z), tq_tq4_centroid(kq.w));
    kc_dot = dot(rk, kc);
  }
  if (vrms > 1e-12f) {
    const float iv = 1.0f / vrms;
    vq = uint4(tq_tq4_quantize(rv.x * iv), tq_tq4_quantize(rv.y * iv),
               tq_tq4_quantize(rv.z * iv), tq_tq4_quantize(rv.w * iv));
    const float4 vc = float4(tq_tq4_centroid(vq.x), tq_tq4_centroid(vq.y),
                             tq_tq4_centroid(vq.z), tq_tq4_centroid(vq.w));
    vc_dot = dot(rv, vc);
    vc_sq = dot(vc, vc);
  }
  const float kuz = simd_sum(kc_dot);
  const float vuz = simd_sum(vc_dot);
  const float vzz = simd_sum(vc_sq);
  const float kalpha = (krms > 1e-12f) ? ((kuz > 1e-12f) ? (kuu / kuz) : krms) : 0.0f;
  const float valpha = (vrms > 1e-12f) ? ((vzz > 1e-12f) ? (vuz / vzz) : vrms) : 0.0f;

  const ulong hd_pay = ulong(a.hd >> 1);
  const ulong p_off = ulong(blk_b) * 64ul + ulong(lane) * 2ul;
  device uchar* kp = page_ptr + tok_head_idx * hd_pay + p_off;
  device uchar* vp = page_ptr + a.half_stride + tok_head_idx * hd_pay + p_off;
  kp[0] = uchar((kq.x & 0x0fu) | ((kq.y & 0x0fu) << 4u));
  kp[1] = uchar((kq.z & 0x0fu) | ((kq.w & 0x0fu) << 4u));
  vp[0] = uchar((vq.x & 0x0fu) | ((vq.y & 0x0fu) << 4u));
  vp[1] = uchar((vq.z & 0x0fu) | ((vq.w & 0x0fu) << 4u));
  if (lane == 0u) {
    *(device ushort*)(page_ptr + a.half_payload + scale_row_off) = f32_to_f16(kalpha);
    *(device ushort*)(page_ptr + a.half_stride + a.half_payload + scale_row_off) = f32_to_f16(valpha);
  }
}

// ---------------------------------------------------------------------------
// 4. Online-Softmax Multi-Block Attention (scaling = 1.0, FP16 / TQ8 / TQ4)
// ---------------------------------------------------------------------------

struct MetalG4AttnArgs {
  device const float* Q;          // [M, n_q, hd]
  device const uchar* kv_pool;    // slot pool base
  device float*       O;          // [M, n_q, hd]
  int                 M;
  int                 n_q;
  int                 n_kv;
  int                 hd;
  int                 pos_offset;
  int                 sliding_window;  // >0 for sliding, 0 for full
  int                 ring_tokens;     // >0 for sliding ring, 0 for full linear
  int                 page_tokens;
  int                 kv_mode;         // 0=FP16, 1=TQ8, 2=TQ4
  ulong               page_bytes;
  ulong               half_stride;
  ulong               half_payload;
};

// Grid: (n_q, M, 1), Block: (32 * (hd / 128), 1, 1) -> 64 threads for hd=256, 128 for hd=512
kernel void k_metal_g4_attn_f32(
    constant MetalG4AttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int hq = int(tgid.x);
  const int m = int(tgid.y);
  const int n_blocks = a.hd >> 7;
  if (hq >= a.n_q || m >= a.M || int(sg) >= n_blocks) return;

  const int kv_h = hq / (a.n_q / a.n_kv);
  const int q_pos = a.pos_offset + m;
  const int k_start = (a.sliding_window > 0 && q_pos >= a.sliding_window)
                          ? (q_pos - a.sliding_window + 1)
                          : 0;
  const int k_end = q_pos + 1;

  const ulong q_off = (ulong(m) * ulong(a.n_q) + ulong(hq)) * ulong(a.hd) + ulong(sg) * 128ul;
  float4 q4 = ((device const float4*)(a.Q + q_off))[lane];
  if (a.kv_mode != 0) {
    tq_fwht128_simd32(q4, lane, false);
  }

  float4 acc4 = float4(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;
  threadgroup float s_dot[4];

  for (int k_pos = k_start; k_pos < k_end; ++k_pos) {
    const int phys_pos = (a.ring_tokens > 0) ? (k_pos % a.ring_tokens) : k_pos;
    const int page_idx = phys_pos / a.page_tokens;
    const int tok_in_page = phys_pos % a.page_tokens;
    device const uchar* page_ptr = a.kv_pool + ulong(page_idx) * a.page_bytes;
    const ulong tok_head_idx = ulong(tok_in_page) * ulong(a.n_kv) + ulong(kv_h);

    float4 k4, v4;
    if (a.kv_mode == 0) {
      const ulong hd_bytes = ulong(a.hd) * 2ul;
      const ulong b_off = ulong(sg) * 256ul + ulong(lane) * 8ul;
      device const ushort* kp = (device const ushort*)(page_ptr + tok_head_idx * hd_bytes + b_off);
      device const ushort* vp =
          (device const ushort*)(page_ptr + a.half_stride + tok_head_idx * hd_bytes + b_off);
      k4 = float4(f16_to_f32(kp[0]), f16_to_f32(kp[1]), f16_to_f32(kp[2]), f16_to_f32(kp[3]));
      v4 = float4(f16_to_f32(vp[0]), f16_to_f32(vp[1]), f16_to_f32(vp[2]), f16_to_f32(vp[3]));
    } else if (a.kv_mode == 1) {
      const ulong scale_row_off = tok_head_idx * ulong(n_blocks) * 2ul + ulong(sg) * 2ul;
      const float ksc = f16_to_f32(*(device const ushort*)(page_ptr + a.half_payload + scale_row_off));
      const float vsc = f16_to_f32(
          *(device const ushort*)(page_ptr + a.half_stride + a.half_payload + scale_row_off));
      const ulong hd_pay = ulong(a.hd);
      const ulong p_off = ulong(sg) * 128ul + ulong(lane) * 4ul;
      device const char* kp = (device const char*)(page_ptr + tok_head_idx * hd_pay + p_off);
      device const char* vp =
          (device const char*)(page_ptr + a.half_stride + tok_head_idx * hd_pay + p_off);
      k4 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3])) * ksc;
      v4 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3])) * vsc;
    } else {
      const ulong scale_row_off = tok_head_idx * ulong(n_blocks) * 2ul + ulong(sg) * 2ul;
      const float ksc = f16_to_f32(*(device const ushort*)(page_ptr + a.half_payload + scale_row_off));
      const float vsc = f16_to_f32(
          *(device const ushort*)(page_ptr + a.half_stride + a.half_payload + scale_row_off));
      const ulong hd_pay = ulong(a.hd >> 1);
      const ulong p_off = ulong(sg) * 64ul + ulong(lane) * 2ul;
      device const uchar* kp = page_ptr + tok_head_idx * hd_pay + p_off;
      device const uchar* vp = page_ptr + a.half_stride + tok_head_idx * hd_pay + p_off;
      const uchar kb0 = kp[0], kb1 = kp[1];
      const uchar vb0 = vp[0], vb1 = vp[1];
      k4 = float4(tq_tq4_centroid(kb0 & 0x0fu), tq_tq4_centroid(kb0 >> 4u),
                  tq_tq4_centroid(kb1 & 0x0fu), tq_tq4_centroid(kb1 >> 4u)) * ksc;
      v4 = float4(tq_tq4_centroid(vb0 & 0x0fu), tq_tq4_centroid(vb0 >> 4u),
                  tq_tq4_centroid(vb1 & 0x0fu), tq_tq4_centroid(vb1 >> 4u)) * vsc;
    }

    const float p_dot = simd_sum(dot(q4, k4));
    if (lane == 0u) s_dot[sg] = p_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float score = s_dot[0];
    for (int b = 1; b < n_blocks; ++b) score += s_dot[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_pos == k_start) {
      m_max = score;
      acc4 = v4;
      l_sum = 1.0f;
    } else {
      const float m_new = max(m_max, score);
      const float alpha = exp(m_max - m_new);
      const float p = exp(score - m_new);
      acc4 = acc4 * alpha + p * v4;
      l_sum = l_sum * alpha + p;
      m_max = m_new;
    }
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  acc4 *= inv_l;
  if (a.kv_mode != 0) {
    tq_fwht128_simd32(acc4, lane, true);
  }
  ((device float4*)(a.O + q_off))[lane] = acc4;
}

// ---------------------------------------------------------------------------
// 5. GeGLU, PLE, Residual Add/Scale, Softcap & Upper-Loop Damped Feedback
// ---------------------------------------------------------------------------

inline float g4_gelu_tanh(float x) {
  const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  const float t = (fabs(u) >= 9.0f) ? copysign(1.0f, u) : metal_fast_tanh(u);
  return 0.5f * x * (1.0f + t);
}

struct MetalG4GegluArgs {
  device const float* gate;
  device const float* up;
  device float*       dst;
  ulong               n;
};

kernel void k_metal_g4_geglu_f32(
    constant MetalG4GegluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) {
    a.dst[i] = g4_gelu_tanh(a.gate[i]) * a.up[i];
  }
}

struct MetalG4PleCombineArgs {
  device const float*  ctx_proj;  // [M, L, ple_dim]
  device const float*  tok_ple;   // [M, L, ple_dim]
  device const ushort* norm_bf16; // [ple_dim]
  device float*        out_ple;   // [M, L, ple_dim]
  int                  M;
  int                  L;
  int                  ple_dim;
  float                inv_sqrt_h;
  float                inv_sqrt_2;
  float                eps;
};

// Grid: (L, M, 1), Block: (256, 1, 1)
kernel void k_metal_g4_ple_combine_f32(
    constant MetalG4PleCombineArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int l = int(tgid.x);
  const int m = int(tgid.y);
  if (l >= a.L || m >= a.M) return;

  const ulong base = (ulong(m) * ulong(a.L) + ulong(l)) * ulong(a.ple_dim);
  device const float* cp = a.ctx_proj + base;
  device const float* tp = a.tok_ple + base;
  device float* op = a.out_ple + base;

  float sum_sq = 0.0f;
  for (int i = int(tid); i < a.ple_dim; i += 256) {
    const float v = cp[i] * a.inv_sqrt_h;
    sum_sq = fma(v, v, sum_sq);
  }
  threadgroup float smem[8];
  const float tot = metal_tg_sum256(sum_sq, smem, lane, sg);
  threadgroup float s_inv;
  if (tid == 0u) {
    s_inv = rsqrt(tot / float(a.ple_dim) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = s_inv;

  for (int i = int(tid); i < a.ple_dim; i += 256) {
    const float nw = bf16_to_f32(a.norm_bf16[i]);
    const float cnorm = (cp[i] * a.inv_sqrt_h) * inv * nw;
    op[i] = (cnorm + tp[i]) * a.inv_sqrt_2;
  }
}

struct MetalG4PleGateMulArgs {
  device const float* gate;     // [M, ple_dim]
  device const float* ple_all;  // [M, L, ple_dim]
  device float*       dst;      // [M, ple_dim]
  int                 M;
  int                 L;
  int                 layer_idx;
  int                 ple_dim;
};

// Grid: (ceil(ple_dim / 256), M, 1), Block: (256, 1, 1)
kernel void k_metal_g4_ple_gate_mul_f32(
    constant MetalG4PleGateMulArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (d >= a.ple_dim || m >= a.M) return;

  const ulong g_idx = ulong(m) * ulong(a.ple_dim) + ulong(d);
  const ulong p_idx = (ulong(m) * ulong(a.L) + ulong(a.layer_idx)) * ulong(a.ple_dim) + ulong(d);
  a.dst[g_idx] = g4_gelu_tanh(a.gate[g_idx]) * a.ple_all[p_idx];
}

struct MetalG4AddScaleArgs {
  device float*       h;
  device const float* delta;  // nullable if scale-only
  ulong               n;
  float               scale;
};

kernel void k_metal_g4_add_scale_f32(
    constant MetalG4AddScaleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) {
    const float v = (a.delta != nullptr) ? (a.h[i] + a.delta[i]) : a.h[i];
    a.h[i] = v * a.scale;
  }
}

struct MetalG4SoftcapArgs {
  device float* logits;
  ulong         n;
  float         cap;
};

kernel void k_metal_g4_softcap_f32(
    constant MetalG4SoftcapArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n && a.cap > 0.0f) {
    const float u = a.logits[i] / a.cap;
    a.logits[i] = a.cap * metal_fast_tanh(u);
  }
}

struct MetalG4DampedFeedbackArgs {
  device const float* h_base;  // [D]
  device const float* h_prev;  // [D]
  device const float* g_res;   // nullable [D] or [1]
  device float*       h_out;   // [D]
  int                 D;
  int                 g_res_len;
  float               alpha;
};

// Grid: (1, 1, 1), Block: (256, 1, 1)
kernel void k_metal_g4_damped_feedback_f32(
    constant MetalG4DampedFeedbackArgs& a [[buffer(0)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.g_res != nullptr && a.g_res_len > 0) {
    for (int i = int(tid); i < a.D; i += 256) {
      const float g = (a.g_res_len == 1) ? a.g_res[0] : a.g_res[i];
      const float gate = metal_fast_tanh(g);
      a.h_out[i] = a.h_base[i] + gate * (a.h_prev[i] - a.h_base[i]);
    }
    return;
  }

  float sq_base = 0.0f;
  float sq_prev = 0.0f;
  for (int i = int(tid); i < a.D; i += 256) {
    const float b = a.h_base[i];
    const float p = a.h_prev[i];
    sq_base = fma(b, b, sq_base);
    sq_prev = fma(p, p, sq_prev);
  }
  threadgroup float smem0[8];
  threadgroup float smem1[8];
  const float tot_b = metal_tg_sum256(sq_base, smem0, lane, sg);
  const float tot_p = metal_tg_sum256(sq_prev, smem1, lane, sg);
  threadgroup float s_ratio;
  if (tid == 0u) {
    const float rms_b = sqrt(tot_b / float(a.D));
    const float rms_p = max(sqrt(tot_p / float(a.D)), 1e-6f);
    s_ratio = rms_b / rms_p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ratio = s_ratio;

  for (int i = int(tid); i < a.D; i += 256) {
    const float matched = a.h_prev[i] * ratio;
    a.h_out[i] = (1.0f - a.alpha) * a.h_base[i] + a.alpha * matched;
  }
}
