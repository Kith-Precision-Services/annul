// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Multimodal Helper Kernels.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// Provides ClippableLinear clamping, 2D axial RoPE (vision H-H-W-W),
// multimodal embedding scatter, and BF16 encoder matrix primitives.

struct MetalMmClipArgs {
  device float* data;
  ulong         n;
  float         min_val;
  float         max_val;
  uint          has_min;
  uint          has_max;
};

kernel void k_metal_mm_clip_f32(
    constant MetalMmClipArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const ulong i = ulong(tgid.x) * 256ul + ulong(tid);
  if (i < a.n) {
    float v = a.data[i];
    if (a.has_min != 0u) v = max(v, a.min_val);
    if (a.has_max != 0u) v = min(v, a.max_val);
    a.data[i] = v;
  }
}

struct MetalMmAxialRope2dArgs {
  device const float* src;      // [n_patches, n_heads, hd]
  device const int*   pos_xy;   // [n_patches, 2] (-1, -1 for pad)
  device float*       dst;      // [n_patches, n_heads, hd]
  int                 n_patches;
  int                 n_heads;
  int                 hd;       // 64
  float               theta;    // 100.0
};

// Grid: (n_heads, n_patches, 1), Block: (32, 1, 1)
// Vision 2D axial RoPE: first half (0..hd/2-1) uses X (pos_xy[p*2+0]),
// second half (hd/2..hd-1) uses Y (pos_xy[p*2+1]), each split-half over ndim = hd/2.
kernel void k_metal_mm_2d_axial_rope_f32(
    constant MetalMmAxialRope2dArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int p = int(tgid.y);
  if (h >= a.n_heads || p >= a.n_patches) return;

  const int px = max(0, a.pos_xy[p * 2 + 0]);
  const int py = max(0, a.pos_xy[p * 2 + 1]);
  const ulong base = (ulong(p) * ulong(a.n_heads) + ulong(h)) * ulong(a.hd);
  device const float* x = a.src + base;
  device float* y = a.dst + base;

  const int ndim = a.hd >> 1;      // 32
  const int half_d = ndim >> 1;    // 16
  if (int(tid) >= ndim) return;

  const int axis = (int(tid) < half_d) ? 0 : 1;
  const int k = (int(tid) < half_d) ? int(tid) : (int(tid) - half_d);
  const float pos = float((axis == 0) ? px : py);
  const float freq = 1.0f / pow(a.theta, float(2 * k) / float(ndim));
  const float angle = pos * freq;
  const float c = cos(angle);
  const float s = sin(angle);

  const int off = axis * ndim;
  const float v0 = x[off + k];
  const float v1 = x[off + k + half_d];
  y[off + k] = v0 * c - v1 * s;
  y[off + k + half_d] = v1 * c + v0 * s;
}

struct MetalMmScatterArgs {
  device const float* mm_embeds;   // [n_mm, H]
  device const uint*  dst_indices; // [n_mm] token indices in [0, T)
  device float*       dst;         // [T, H]
  int                 n_mm;
  int                 H;
};

// Grid: (ceil(H / 256), n_mm, 1), Block: (256, 1, 1)
kernel void k_metal_mm_scatter_embeds_f32(
    constant MetalMmScatterArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (d >= a.H || m >= a.n_mm) return;
  const uint dst_tok = a.dst_indices[m];
  a.dst[ulong(dst_tok) * ulong(a.H) + ulong(d)] = a.mm_embeds[ulong(m) * ulong(a.H) + ulong(d)];
}
