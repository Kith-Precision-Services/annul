// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room 16-Byte-Aligned SOA Repack & Hardware fdot2 / WMMA
// MoE Kernels for IQ2_XXS (W13 Gate+Up) and IQ2_S (W2 Down) on RDNA3.5 (gfx1151).
//
// Zero extra VRAM per expert: each expert's raw packed superblocks are repacked
// in-place (exact same byte count as raw storage) into 16B-aligned SOA slabs:
//
//   1. IQ2_XXS W13 (Gate + Up interleaved, 132 B / 256-elem pair = 2 * 66 B):
//        - Region 0 (offset 0, size inter * nb * 128 B, 128B per (row, blk)):
//            uint4 sub_slab[(r * nb + b) * 8 + ib]:
//              .x = gate qs[4] (4 grid indices for l = 0..3)
//              .y = gate aux32 (4 x 7-bit sign indices + 4-bit scale)
//              .z = up   qs[4]
//              .w = up   aux32
//        - Region 1 (offset inter * nb * 128 B, size inter * nb * 4 B):
//            uint32_t d_slab[r * nb + b]:
//              bits [0..15]  = gate FP16 d
//              bits [16..31] = up   FP16 d
//      Every wave issues ONE coalesced 128-bit load (`uint4`) per row per
//      superblock for BOTH gate & up simultaneously, expands the 256-entry
//      IQ2_XXS grid into 4 KiB LDS (`fp16_vec2_t[256][4]`, zero occupancy
//      penalty), flips sign bits via 2-op packed XOR, and dots with hardware
//      `__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`).
//
//   2. IQ2_S W2 (Down projection, 4-row packed 320B-aligned SOA, 82 B/256):
//        For each 4-row group rg = r >> 2 (r0..r3) and superblock b:
//        - Region 0 (offset 0, size (D/4) * nb * 320 B, 64B aligned = 5 lines):
//            blk320 at (rg * nb + b) * 320:
//              [0..255]   uint2 qsg4[32]  (4 rows' qs|signs<<8 per group g)
//              [256..319] uint2 meta4[8]  (4 rows' qh|scales<<8 per ib)
//        - Region 1 (offset D * nb * 80 B, size (D/4) * nb * 8 B):
//            uint2 d4[rg * nb + b]        (4 rows' FP16 d)
//      Every wave processes 1 4-row group via 1x global_load_b64 (256B = 4 exact
//      cache lines) + 1x global_load_b64 (64B = 1 exact cache line) + 1x s_load_b64,
//      caches the 1024-entry uint64 IQ2_S codebook in EXACT 8,192 B LDS (16 waves/SIMD,
//      zero VALU fill), and dots via hardware `__builtin_amdgcn_fdot2`.
//
//   3. Prefill SOA WMMA (M >= 64, BF16 inputs/outputs):
//        Provides matching 64x64 / 128x64 (W13) and 64x128 / 128x128 (W2)
//        Wave32 BF16 WMMA kernels reading the exact same SOA buffers so
//        prefill and decode share one zero-overhead expert representation.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace kps::keel::inkwell_moe_soa {

// ---------------------------------------------------------------------------
// 1. SOA Layout Geometry & Zero-Overhead Eligibility Helpers (Host + Device)
// ---------------------------------------------------------------------------

inline constexpr size_t kIq2XxsW13SoaSubBytesPerBlk = 128u;  // 8 x uint4 (gate + up)
inline constexpr size_t kIq2XxsW13SoaDBytesPerBlk = 4u;      // 1 x uint32 (d_gate | d_up<<16)
inline constexpr size_t kIq2XxsW13SoaTotalBytesPerBlk = 132u; // == 2 * 66 B (zero overhead!)

inline constexpr size_t kIq2SW2SoaBlk80Bytes = 80u;          // 80 B/row-blk (320 B per 4-row group)
inline constexpr size_t kIq2SW2SoaGrp320Bytes = 320u;        // 256 B qsg4 + 64 B meta4 (5 exact 64B lines)
inline constexpr size_t kIq2SW2SoaDBytesPerBlk = 2u;         // 1 x uint16 (d) -> 8 B per 4-row group
inline constexpr size_t kIq2SW2SoaTotalBytesPerBlk = 82u;    // == 82 B (zero overhead!)

[[nodiscard]] constexpr size_t iq2xxs_w13_soa_sub_slab_bytes(int32_t D, int32_t inter) noexcept {
  if (D <= 0 || inter <= 0 || (D % 256) != 0) return 0u;
  return static_cast<size_t>(inter) * static_cast<size_t>(D / 256) * kIq2XxsW13SoaSubBytesPerBlk;
}

[[nodiscard]] constexpr size_t iq2xxs_w13_soa_expert_bytes(int32_t D, int32_t inter) noexcept {
  if (D <= 0 || inter <= 0 || (D % 256) != 0) return 0u;
  return static_cast<size_t>(inter) * static_cast<size_t>(D / 256) * kIq2XxsW13SoaTotalBytesPerBlk;
}

[[nodiscard]] constexpr bool can_repack_iq2xxs_w13_soa(
    int32_t D, int32_t inter, size_t expert_stride_bytes) noexcept {
  if (D <= 0 || inter <= 0 || (D % 256) != 0) return false;
  const size_t expected = iq2xxs_w13_soa_expert_bytes(D, inter);
  return expected > 0u && expert_stride_bytes == expected && (expert_stride_bytes % 16u) == 0u;
}

[[nodiscard]] constexpr size_t iq2s_w2_soa_blk80_slab_bytes(
    int32_t D, int32_t stored_dn_inter) noexcept {
  if (D <= 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return 0u;
  return static_cast<size_t>(D) * static_cast<size_t>(stored_dn_inter / 256) * kIq2SW2SoaBlk80Bytes;
}

[[nodiscard]] constexpr size_t iq2s_w2_soa_expert_bytes(
    int32_t D, int32_t stored_dn_inter) noexcept {
  if (D <= 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return 0u;
  return static_cast<size_t>(D) * static_cast<size_t>(stored_dn_inter / 256) * kIq2SW2SoaTotalBytesPerBlk;
}

[[nodiscard]] constexpr bool can_repack_iq2s_w2_soa(
    int32_t D, int32_t stored_dn_inter, size_t expert_stride_bytes) noexcept {
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;
  const size_t expected = iq2s_w2_soa_expert_bytes(D, stored_dn_inter);
  return expected > 0u && expert_stride_bytes == expected && (expert_stride_bytes % 16u) == 0u;
}

// ---------------------------------------------------------------------------
// 2. Host Upload-Time Zero-Extra-RAM Repack & Lossless Unrepack Functions
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline uint16_t host_load_u16(const uint8_t* p) noexcept {
  uint16_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline uint32_t host_load_u32(const uint8_t* p) noexcept {
  uint32_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void host_store_u16(uint8_t* p, uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

inline void host_store_u32(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

// Exact IEEE-754 binary32 -> binary16 RNE conversion for host reference fdot2 testing.
[[nodiscard]] inline uint16_t host_f32_to_f16_bits(float x) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const uint32_t exp = (bits >> 23u) & 0xffu;
  const uint32_t mant = bits & 0x007fffffu;

  if (exp == 0xffu) {
    if (mant != 0u) return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13u));
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  if (unbiased < -24) return static_cast<uint16_t>(sign);
  if (unbiased < -14) {
    const uint32_t full = 0x00800000u | mant;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
    const uint32_t rounded = (full + (1u << (shift - 1u)) - 1u + ((full >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  const uint32_t round_add = 0x00000fffu + ((mant >> 13u) & 1u);
  const uint32_t mant_r = mant + round_add;
  if ((mant_r & 0x00800000u) != 0u) {
    const uint32_t next_exp = h_exp + 1u;
    if (next_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (next_exp << 10u));
  }
  return static_cast<uint16_t>(sign | (h_exp << 10u) | (mant_r >> 13u));
}

[[nodiscard]] inline float host_round_f32_to_f16(float x) noexcept {
  return quant::f16_to_f32(host_f32_to_f16_bits(x));
}

}  // namespace detail

// Repack one raw IQ2_XXS W13 expert (`2 * inter` rows of `D` elements, 66 B/256)
// into 16B-aligned gate+up interleaved SOA format (exact same byte count!).
// `raw_expert` and `soa_expert` must NOT alias.
inline bool repack_iq2xxs_w13_expert_soa(
    const uint8_t* raw_expert,
    uint8_t* soa_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!raw_expert || !soa_expert || raw_expert == soa_expert) return false;
  if (D <= 0 || inter <= 0 || (D % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t raw_row_bytes = nb * quant::kIq2XxsBlockBytes;
  const size_t sub_slab_bytes = iq2xxs_w13_soa_sub_slab_bytes(D, inter);
  uint8_t* sub_base = soa_expert;
  uint8_t* d_base = soa_expert + sub_slab_bytes;

  for (int32_t r = 0; r < inter; ++r) {
    const size_t g_row_idx = interleaved_gu ? static_cast<size_t>(2 * r)
                                            : static_cast<size_t>(r);
    const size_t u_row_idx = interleaved_gu ? static_cast<size_t>(2 * r + 1)
                                            : static_cast<size_t>(inter + r);
    const uint8_t* g_row = raw_expert + g_row_idx * raw_row_bytes;
    const uint8_t* u_row = raw_expert + u_row_idx * raw_row_bytes;

    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* g_blk = g_row + b * quant::kIq2XxsBlockBytes;
      const uint8_t* u_blk = u_row + b * quant::kIq2XxsBlockBytes;

      const uint16_t dg = detail::host_load_u16(g_blk);
      const uint16_t du = detail::host_load_u16(u_blk);
      const uint32_t d_pair = static_cast<uint32_t>(dg) | (static_cast<uint32_t>(du) << 16u);
      const size_t rb = static_cast<size_t>(r) * nb + b;
      detail::host_store_u32(d_base + rb * 4u, d_pair);

      uint8_t* sub_dst = sub_base + rb * kIq2XxsW13SoaSubBytesPerBlk;
      for (size_t ib = 0; ib < 8u; ++ib) {
        const uint8_t* gs = g_blk + 2u + ib * 8u;
        const uint8_t* us = u_blk + 2u + ib * 8u;
        uint8_t* dst16 = sub_dst + ib * 16u;
        std::memcpy(dst16 + 0u, gs, 8u);   // {.x = g_q4, .y = g_aux32}
        std::memcpy(dst16 + 8u, us, 8u);   // {.z = u_q4, .w = u_aux32}
      }
    }
  }
  return true;
}

// Inverse repack of one SOA IQ2_XXS W13 expert back to raw GGUF layout (lossless check).
inline bool unrepack_iq2xxs_w13_expert_soa(
    const uint8_t* soa_expert,
    uint8_t* raw_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!soa_expert || !raw_expert || soa_expert == raw_expert) return false;
  if (D <= 0 || inter <= 0 || (D % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t raw_row_bytes = nb * quant::kIq2XxsBlockBytes;
  const size_t sub_slab_bytes = iq2xxs_w13_soa_sub_slab_bytes(D, inter);
  const uint8_t* sub_base = soa_expert;
  const uint8_t* d_base = soa_expert + sub_slab_bytes;

  for (int32_t r = 0; r < inter; ++r) {
    const size_t g_row_idx = interleaved_gu ? static_cast<size_t>(2 * r)
                                            : static_cast<size_t>(r);
    const size_t u_row_idx = interleaved_gu ? static_cast<size_t>(2 * r + 1)
                                            : static_cast<size_t>(inter + r);
    uint8_t* g_row = raw_expert + g_row_idx * raw_row_bytes;
    uint8_t* u_row = raw_expert + u_row_idx * raw_row_bytes;

    for (size_t b = 0; b < nb; ++b) {
      uint8_t* g_blk = g_row + b * quant::kIq2XxsBlockBytes;
      uint8_t* u_blk = u_row + b * quant::kIq2XxsBlockBytes;
      const size_t rb = static_cast<size_t>(r) * nb + b;
      const uint32_t d_pair = detail::host_load_u32(d_base + rb * 4u);
      detail::host_store_u16(g_blk, static_cast<uint16_t>(d_pair & 0xffffu));
      detail::host_store_u16(u_blk, static_cast<uint16_t>(d_pair >> 16u));

      const uint8_t* sub_src = sub_base + rb * kIq2XxsW13SoaSubBytesPerBlk;
      for (size_t ib = 0; ib < 8u; ++ib) {
        const uint8_t* src16 = sub_src + ib * 16u;
        std::memcpy(g_blk + 2u + ib * 8u, src16 + 0u, 8u);
        std::memcpy(u_blk + 2u + ib * 8u, src16 + 8u, 8u);
      }
    }
  }
  return true;
}

// Stream-repack an entire W13 tensor from `raw_base` (e.g. mmap) into `soa_base` (UMA).
// Zero extra UMA RAM, single pass over source pages!
inline bool repack_iq2xxs_w13_tensor_soa(
    const uint8_t* raw_base,
    uint8_t* soa_base,
    int32_t n_experts,
    int32_t D,
    int32_t inter,
    size_t expert_stride_bytes,
    bool interleaved_gu = false) noexcept {
  if (!raw_base || !soa_base || raw_base == soa_base || n_experts <= 0) return false;
  if (!can_repack_iq2xxs_w13_soa(D, inter, expert_stride_bytes)) return false;
  for (int32_t e = 0; e < n_experts; ++e) {
    const size_t off = static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq2xxs_w13_expert_soa(raw_base + off, soa_base + off, D, inter, interleaved_gu)) {
      return false;
    }
  }
  return true;
}

// In-place repack of an already-uploaded W13 UMA buffer (uses only 1-expert transient CPU scratch).
inline bool repack_iq2xxs_w13_tensor_soa_inplace(
    uint8_t* base,
    int32_t n_experts,
    int32_t D,
    int32_t inter,
    size_t expert_stride_bytes,
    bool interleaved_gu = false) {
  if (!base || n_experts <= 0) return false;
  if (!can_repack_iq2xxs_w13_soa(D, inter, expert_stride_bytes)) return false;
  std::vector<uint8_t> scratch(expert_stride_bytes);
  for (int32_t e = 0; e < n_experts; ++e) {
    uint8_t* exp_ptr = base + static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq2xxs_w13_expert_soa(exp_ptr, scratch.data(), D, inter, interleaved_gu)) {
      return false;
    }
    std::memcpy(exp_ptr, scratch.data(), expert_stride_bytes);
  }
  return true;
}

// Repack one raw IQ2_S W2 expert (`D` rows of `stored_dn_inter` elements, 82 B/256)
// into 4-row packed 320B-aligned SOA format (exact same byte count!).
// `raw_expert` and `soa_expert` must NOT alias.
inline bool repack_iq2s_w2_expert_soa(
    const uint8_t* raw_expert,
    uint8_t* soa_expert,
    int32_t D,
    int32_t stored_dn_inter) noexcept {
  if (!raw_expert || !soa_expert || raw_expert == soa_expert) return false;
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t n_rg = static_cast<size_t>(D / 4);
  const size_t raw_row_bytes = nb * quant::kIq2SBlockBytes;
  const size_t blk320_slab_bytes = iq2s_w2_soa_blk80_slab_bytes(D, stored_dn_inter);
  uint8_t* blk320_base = soa_expert;
  uint8_t* d_base = soa_expert + blk320_slab_bytes;

  for (size_t rg = 0; rg < n_rg; ++rg) {
    for (size_t b = 0; b < nb; ++b) {
      const size_t rgb = rg * nb + b;
      uint8_t* dst320 = blk320_base + rgb * kIq2SW2SoaGrp320Bytes;
      uint8_t* d_dst = d_base + rgb * 8u;

      for (size_t sr = 0; sr < 4u; ++sr) {
        const size_t r = rg * 4u + sr;
        const uint8_t* blk = raw_expert + r * raw_row_bytes + b * quant::kIq2SBlockBytes;

        // Region 1: d4[rgb] = {d_r0, d_r1, d_r2, d_r3}
        detail::host_store_u16(d_dst + sr * 2u, detail::host_load_u16(blk));

        // Region 0: blk320 = [qsg4[32] (256B), meta4[8] (64B)]
        const uint8_t* qs = blk + 2u;
        const uint8_t* signs = blk + 34u;
        const uint8_t* qh = blk + 66u;
        const uint8_t* scales = blk + 74u;

        for (size_t g = 0; g < 32u; ++g) {
          const uint16_t qsg = static_cast<uint16_t>(qs[g]) |
                               (static_cast<uint16_t>(signs[g]) << 8u);
          detail::host_store_u16(dst320 + (g * 4u + sr) * 2u, qsg);
        }
        for (size_t ib = 0; ib < 8u; ++ib) {
          const uint16_t meta = static_cast<uint16_t>(qh[ib]) |
                                (static_cast<uint16_t>(scales[ib]) << 8u);
          detail::host_store_u16(dst320 + 256u + (ib * 4u + sr) * 2u, meta);
        }
      }
    }
  }
  return true;
}

// Inverse repack of one SOA IQ2_S W2 expert back to raw GGUF layout (lossless check).
inline bool unrepack_iq2s_w2_expert_soa(
    const uint8_t* soa_expert,
    uint8_t* raw_expert,
    int32_t D,
    int32_t stored_dn_inter) noexcept {
  if (!soa_expert || !raw_expert || soa_expert == raw_expert) return false;
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t n_rg = static_cast<size_t>(D / 4);
  const size_t raw_row_bytes = nb * quant::kIq2SBlockBytes;
  const size_t blk320_slab_bytes = iq2s_w2_soa_blk80_slab_bytes(D, stored_dn_inter);
  const uint8_t* blk320_base = soa_expert;
  const uint8_t* d_base = soa_expert + blk320_slab_bytes;

  for (size_t rg = 0; rg < n_rg; ++rg) {
    for (size_t b = 0; b < nb; ++b) {
      const size_t rgb = rg * nb + b;
      const uint8_t* src320 = blk320_base + rgb * kIq2SW2SoaGrp320Bytes;
      const uint8_t* d_src = d_base + rgb * 8u;

      for (size_t sr = 0; sr < 4u; ++sr) {
        const size_t r = rg * 4u + sr;
        uint8_t* blk = raw_expert + r * raw_row_bytes + b * quant::kIq2SBlockBytes;

        detail::host_store_u16(blk, detail::host_load_u16(d_src + sr * 2u));

        uint8_t* qs = blk + 2u;
        uint8_t* signs = blk + 34u;
        uint8_t* qh = blk + 66u;
        uint8_t* scales = blk + 74u;

        for (size_t g = 0; g < 32u; ++g) {
          const uint16_t qsg = detail::host_load_u16(src320 + (g * 4u + sr) * 2u);
          qs[g] = static_cast<uint8_t>(qsg & 0xffu);
          signs[g] = static_cast<uint8_t>(qsg >> 8u);
        }
        for (size_t ib = 0; ib < 8u; ++ib) {
          const uint16_t meta = detail::host_load_u16(src320 + 256u + (ib * 4u + sr) * 2u);
          qh[ib] = static_cast<uint8_t>(meta & 0xffu);
          scales[ib] = static_cast<uint8_t>(meta >> 8u);
        }
      }
    }
  }
  return true;
}

// Stream-repack an entire W2 tensor from `raw_base` (e.g. mmap) into `soa_base` (UMA).
inline bool repack_iq2s_w2_tensor_soa(
    const uint8_t* raw_base,
    uint8_t* soa_base,
    int32_t n_experts,
    int32_t D,
    int32_t stored_dn_inter,
    size_t expert_stride_bytes) noexcept {
  if (!raw_base || !soa_base || raw_base == soa_base || n_experts <= 0) return false;
  if (!can_repack_iq2s_w2_soa(D, stored_dn_inter, expert_stride_bytes)) return false;
  for (int32_t e = 0; e < n_experts; ++e) {
    const size_t off = static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq2s_w2_expert_soa(raw_base + off, soa_base + off, D, stored_dn_inter)) {
      return false;
    }
  }
  return true;
}

// In-place repack of an already-uploaded W2 UMA buffer (uses only 1-expert transient CPU scratch).
inline bool repack_iq2s_w2_tensor_soa_inplace(
    uint8_t* base,
    int32_t n_experts,
    int32_t D,
    int32_t stored_dn_inter,
    size_t expert_stride_bytes) {
  if (!base || n_experts <= 0) return false;
  if (!can_repack_iq2s_w2_soa(D, stored_dn_inter, expert_stride_bytes)) return false;
  std::vector<uint8_t> scratch(expert_stride_bytes);
  for (int32_t e = 0; e < n_experts; ++e) {
    uint8_t* exp_ptr = base + static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq2s_w2_expert_soa(exp_ptr, scratch.data(), D, stored_dn_inter)) {
      return false;
    }
    std::memcpy(exp_ptr, scratch.data(), expert_stride_bytes);
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. Host Reference Decoders & Exact fdot2 Simulation (for CPU Unit Tests)
// ---------------------------------------------------------------------------

inline bool host_decode_iq2xxs_w13_soa_row_pair(
    const uint8_t* soa_expert,
    int32_t D,
    int32_t inter,
    int32_t row_i,
    float* gate_out,
    float* up_out,
    std::span<const uint64_t, quant::kIq2XxsCodebookSize> codebook =
        quant::gguf_iq2xxs_format_codebook()) noexcept {
  if (!soa_expert || !gate_out || !up_out || D <= 0 || (D % 256) != 0) return false;
  if (row_i < 0 || row_i >= inter) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const uint8_t* sub_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq2xxs_w13_soa_sub_slab_bytes(D, inter);

  for (size_t b = 0; b < nb; ++b) {
    const size_t rb = static_cast<size_t>(row_i) * nb + b;
    const uint32_t d_pair = detail::host_load_u32(d_base + rb * 4u);
    const float dg = quant::f16_to_f32(static_cast<uint16_t>(d_pair & 0xffffu));
    const float du = quant::f16_to_f32(static_cast<uint16_t>(d_pair >> 16u));
    const uint8_t* sub_blk = sub_base + rb * kIq2XxsW13SoaSubBytesPerBlk;

    for (size_t ib = 0; ib < 8u; ++ib) {
      const uint8_t* s16 = sub_blk + ib * 16u;
      const uint32_t g_q4 = detail::host_load_u32(s16 + 0u);
      const uint32_t g_aux = detail::host_load_u32(s16 + 4u);
      const uint32_t u_q4 = detail::host_load_u32(s16 + 8u);
      const uint32_t u_aux = detail::host_load_u32(s16 + 12u);
      const float dbg = dg * (0.5f + static_cast<float>(g_aux >> 28u)) * 0.25f;
      const float dbu = du * (0.5f + static_cast<float>(u_aux >> 28u)) * 0.25f;

      for (size_t l = 0; l < 4u; ++l) {
        const uint64_t gg = codebook[(g_q4 >> (8u * l)) & 0xffu];
        const uint64_t gu = codebook[(u_q4 >> (8u * l)) & 0xffu];
        const uint8_t sg_g = quant::kGgufIq2XsSigns[(g_aux >> (7u * l)) & 0x7fu];
        const uint8_t sg_u = quant::kGgufIq2XsSigns[(u_aux >> (7u * l)) & 0x7fu];
        const size_t col0 = b * 256u + (ib * 4u + l) * 8u;
        for (size_t j = 0; j < 8u; ++j) {
          const float mg = static_cast<float>((gg >> (8u * j)) & 0xffu);
          const float mu = static_cast<float>((gu >> (8u * j)) & 0xffu);
          gate_out[col0 + j] = dbg * mg * (((sg_g >> j) & 1u) ? -1.0f : 1.0f);
          up_out[col0 + j] = dbu * mu * (((sg_u >> j) & 1u) ? -1.0f : 1.0f);
        }
      }
    }
  }
  return true;
}

inline bool host_decode_iq2s_w2_soa_row(
    const uint8_t* soa_expert,
    int32_t D,
    int32_t stored_dn_inter,
    int32_t row_r,
    float* out,
    std::span<const uint64_t, quant::kIq2SCodebookSize> codebook =
        quant::gguf_iq2s_format_codebook()) noexcept {
  if (!soa_expert || !out || D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 ||
      (stored_dn_inter % 256) != 0) {
    return false;
  }
  if (row_r < 0 || row_r >= D) return false;

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t rg = static_cast<size_t>(row_r >> 2);
  const size_t sr = static_cast<size_t>(row_r & 3);
  const uint8_t* blk320_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq2s_w2_soa_blk80_slab_bytes(D, stored_dn_inter);

  for (size_t b = 0; b < nb; ++b) {
    const size_t rgb = rg * nb + b;
    const float d = quant::f16_to_f32(detail::host_load_u16(d_base + (rgb * 4u + sr) * 2u));
    const uint8_t* blk320 = blk320_base + rgb * kIq2SW2SoaGrp320Bytes;

    for (size_t ib = 0; ib < 8u; ++ib) {
      const uint16_t meta = detail::host_load_u16(blk320 + 256u + (ib * 4u + sr) * 2u);
      const uint32_t qh = meta & 0xffu;
      const uint32_t sc = meta >> 8u;
      const float db0 = d * (0.5f + static_cast<float>(sc & 0x0fu)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f;

      for (size_t l = 0; l < 4u; ++l) {
        const float db = (l < 2u) ? db0 : db1;
        const size_t g = ib * 4u + l;
        const uint16_t qsg = detail::host_load_u16(blk320 + (g * 4u + sr) * 2u);
        const uint32_t idx = (qsg & 0xffu) | ((qh << (8u - 2u * l)) & 0x300u);
        const uint32_t sg = qsg >> 8u;
        const uint64_t grid = codebook[idx];
        const size_t col0 = b * 256u + g * 8u;
        for (size_t j = 0; j < 8u; ++j) {
          const float mag = static_cast<float>((grid >> (8u * j)) & 0xffu);
          out[col0 + j] = (((sg >> j) & 1u) ? -db : db) * mag;
        }
      }
    }
  }
  return true;
}

// Exact host simulation of `k_inkwell_moe_w13_iq2xxs_soa_fdot2` (FP16 x, exact FP16 LUT, FP32 acc).
inline bool host_w13_iq2xxs_soa_fdot2_ref(
    const uint8_t* soa_expert,
    const float* x,
    float* mid_out,
    int32_t D,
    int32_t inter,
    float situ_beta = hip_gemm_moe::kDefaultSituBeta,
    float situ_lb = hip_gemm_moe::kDefaultSituLinearBeta,
    std::span<const uint64_t, quant::kIq2XxsCodebookSize> codebook =
        quant::gguf_iq2xxs_format_codebook()) noexcept {
  if (!soa_expert || !x || !mid_out || D <= 0 || inter <= 0 || (D % 256) != 0) return false;
  const size_t nb = static_cast<size_t>(D / 256);
  const uint8_t* sub_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq2xxs_w13_soa_sub_slab_bytes(D, inter);

  for (int32_t r = 0; r < inter; ++r) {
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
      const size_t rb = static_cast<size_t>(r) * nb + b;
      const uint32_t d_pair = detail::host_load_u32(d_base + rb * 4u);
      const float dg_q = quant::f16_to_f32(static_cast<uint16_t>(d_pair & 0xffffu)) * 0.25f;
      const float du_q = quant::f16_to_f32(static_cast<uint16_t>(d_pair >> 16u)) * 0.25f;
      const uint8_t* sub_blk = sub_base + rb * kIq2XxsW13SoaSubBytesPerBlk;

      for (size_t ib = 0; ib < 8u; ++ib) {
        const uint8_t* s16 = sub_blk + ib * 16u;
        const uint32_t g_q4 = detail::host_load_u32(s16 + 0u);
        const uint32_t g_aux = detail::host_load_u32(s16 + 4u);
        const uint32_t u_q4 = detail::host_load_u32(s16 + 8u);
        const uint32_t u_aux = detail::host_load_u32(s16 + 12u);
        const float dbg = dg_q * (0.5f + static_cast<float>(g_aux >> 28u));
        const float dbu = du_q * (0.5f + static_cast<float>(u_aux >> 28u));

        for (size_t l = 0; l < 4u; ++l) {
          const uint64_t gg = codebook[(g_q4 >> (8u * l)) & 0xffu];
          const uint64_t gu = codebook[(u_q4 >> (8u * l)) & 0xffu];
          const uint32_t b7g = (g_aux >> (7u * l)) & 0x7fu;
          const uint32_t b7u = (u_aux >> (7u * l)) & 0x7fu;
          const uint32_t sg_g = b7g | ((static_cast<uint32_t>(__builtin_popcount(b7g)) & 1u) << 7u);
          const uint32_t sg_u = b7u | ((static_cast<uint32_t>(__builtin_popcount(b7u)) & 1u) << 7u);
          const size_t col0 = b * 256u + (ib * 4u + l) * 8u;
          float dg_dot = 0.0f;
          float du_dot = 0.0f;
          for (size_t j = 0; j < 8u; ++j) {
            const float xh = detail::host_round_f32_to_f16(x[col0 + j]);
            const float mg = static_cast<float>((gg >> (8u * j)) & 0xffu) *
                             (((sg_g >> j) & 1u) ? -1.0f : 1.0f);
            const float mu = static_cast<float>((gu >> (8u * j)) & 0xffu) *
                             (((sg_u >> j) & 1u) ? -1.0f : 1.0f);
            dg_dot = std::fma(mg, xh, dg_dot);
            du_dot = std::fma(mu, xh, du_dot);
          }
          g_acc = std::fma(dbg, dg_dot, g_acc);
          u_acc = std::fma(dbu, du_dot, u_acc);
        }
      }
    }
    mid_out[r] = hip_gemm_moe::situ_f32(g_acc, u_acc, situ_beta, situ_lb);
  }
  return true;
}

// Exact host simulation of `k_inkwell_moe_w2_iq2s_soa_fdot2` (FP16 mid_in, exact FP16 LUT, FP32 acc).
inline bool host_w2_iq2s_soa_fdot2_ref(
    const uint8_t* soa_expert,
    const float* mid_in,
    float* out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter,
    std::span<const uint64_t, quant::kIq2SCodebookSize> codebook =
        quant::gguf_iq2s_format_codebook()) noexcept {
  if (!soa_expert || !mid_in || !out || D <= 0 || (D % 4) != 0 || logical_inter <= 0 ||
      stored_dn_inter < logical_inter || (stored_dn_inter % 256) != 0) {
    return false;
  }
  const size_t nb_stored = static_cast<size_t>(stored_dn_inter / 256);
  const size_t nb_logic = static_cast<size_t>((logical_inter + 255) / 256);
  const uint8_t* blk320_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq2s_w2_soa_blk80_slab_bytes(D, stored_dn_inter);

  for (int32_t r = 0; r < D; ++r) {
    const size_t rg = static_cast<size_t>(r >> 2);
    const size_t sr = static_cast<size_t>(r & 3);
    float acc = 0.0f;
    for (size_t b = 0; b < nb_logic; ++b) {
      const size_t rgb = rg * nb_stored + b;
      const float d_q = quant::f16_to_f32(detail::host_load_u16(d_base + (rgb * 4u + sr) * 2u)) * 0.25f;
      const uint8_t* blk320 = blk320_base + rgb * kIq2SW2SoaGrp320Bytes;

      for (size_t ib = 0; ib < 8u; ++ib) {
        const uint16_t meta = detail::host_load_u16(blk320 + 256u + (ib * 4u + sr) * 2u);
        const uint32_t qh = meta & 0xffu;
        const uint32_t sc = meta >> 8u;

        for (size_t l = 0; l < 4u; ++l) {
          const size_t g = ib * 4u + l;
          const size_t col0 = b * 256u + g * 8u;
          if (static_cast<int32_t>(col0) >= logical_inter) continue;
          const float db = d_q * (0.5f + static_cast<float>((l < 2u) ? (sc & 0x0fu) : (sc >> 4u)));
          const uint16_t qsg = detail::host_load_u16(blk320 + (g * 4u + sr) * 2u);
          const uint32_t idx = (qsg & 0xffu) | ((qh << (8u - 2u * l)) & 0x300u);
          const uint32_t sg = qsg >> 8u;
          const uint64_t grid = codebook[idx];
          float dot = 0.0f;
          for (size_t j = 0; j < 8u; ++j) {
            if (static_cast<int32_t>(col0 + j) >= logical_inter) break;
            const float xh = detail::host_round_f32_to_f16(mid_in[col0 + j]);
            const float mag = static_cast<float>((grid >> (8u * j)) & 0xffu) *
                              (((sg >> j) & 1u) ? -1.0f : 1.0f);
            dot = std::fma(mag, xh, dot);
          }
          acc = std::fma(db, dot, acc);
        }
      }
    }
    out[r] = acc;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 4. AMDGPU RDNA3.5 (gfx1151) Wave32 Hardware fdot2 & SOA WMMA Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using fp16_t = kps::keel::gpu_compat::fp16_t;
using fp16_vec2_t = kps::keel::gpu_compat::fp16_vec2_t;
using bf16_vec16_t = hip_gemm_moe::hip_kernels::bf16_vec16_t;
using f32_vec8_t = hip_gemm_moe::hip_kernels::f32_vec8_t;

__device__ __forceinline__ float dev_fdot2(
    fp16_vec2_t a, fp16_vec2_t b, float acc) noexcept {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1011__) || \
    defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || \
    defined(__gfx1032__) || defined(__gfx906__) || defined(__gfx908__) || \
    defined(__gfx90a__) || defined(__gfx942__)
  return __builtin_amdgcn_fdot2(a, b, acc, false);
#elif defined(__CUDACC__)
  return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
  return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
              fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ fp16_vec2_t dev_make_fp16x2(float a, float b) noexcept {
#if defined(__CUDACC__)
  return __floats2half2_rn(a, b);
#else
  return fp16_vec2_t{static_cast<fp16_t>(a), static_cast<fp16_t>(b)};
#endif
}

// Direct FP32 dot product of 8 signed uint8 magnitudes (packed as two uint32 words)
// against 8 FP32 activations (2 x float4). Zero FP16 conversion overhead on CUDA!
__device__ __forceinline__ float dev_dot_u32x2_signed_f32(
    uint32_t lo, uint32_t hi, uint32_t sg, float4 x0, float4 x1) noexcept {
  auto sgn = [&](uint32_t byte, int32_t bit) noexcept -> float {
    const uint32_t fb = __float_as_uint(static_cast<float>(byte));
    return __uint_as_float(fb ^ ((sg << (31 - bit)) & 0x80000000u));
  };
  float s = sgn(lo & 0xffu, 0) * x0.x;
  s = fmaf(sgn((lo >> 8u) & 0xffu, 1), x0.y, s);
  s = fmaf(sgn((lo >> 16u) & 0xffu, 2), x0.z, s);
  s = fmaf(sgn(lo >> 24u, 3), x0.w, s);
  s = fmaf(sgn(hi & 0xffu, 4), x1.x, s);
  s = fmaf(sgn((hi >> 8u) & 0xffu, 5), x1.y, s);
  s = fmaf(sgn((hi >> 16u) & 0xffu, 6), x1.z, s);
  s = fmaf(sgn(hi >> 24u, 7), x1.w, s);
  return s;
}

__device__ __forceinline__ float dev_dot_u64_signed_f32(
    uint64_t g, uint32_t sg, float4 x0, float4 x1) noexcept {
  return dev_dot_u32x2_signed_f32(
      static_cast<uint32_t>(g), static_cast<uint32_t>(g >> 32u), sg, x0, x1);
}

// Expand 8 unsigned byte magnitudes packed in a uint64_t codebook entry into
// 4 packed FP16x2 pairs (128 bits = uint4). Exact for every byte in 0..255!
__device__ __forceinline__ uint4 dev_u64_bytes_to_fp16x8(uint64_t g) noexcept {
  const uint32_t lo = static_cast<uint32_t>(g);
  const uint32_t hi = static_cast<uint32_t>(g >> 32u);
  auto pack2 = [](uint32_t a, uint32_t b) noexcept -> uint32_t {
    const fp16_vec2_t v = dev_make_fp16x2(static_cast<float>(a), static_cast<float>(b));
    uint32_t out;
    __builtin_memcpy(&out, &v, 4);
    return out;
  };
  return make_uint4(
      pack2(lo & 0xffu, (lo >> 8u) & 0xffu),
      pack2((lo >> 16u) & 0xffu, (lo >> 24u) & 0xffu),
      pack2(hi & 0xffu, (hi >> 8u) & 0xffu),
      pack2((hi >> 16u) & 0xffu, (hi >> 24u) & 0xffu));
}

// Convert 8 contiguous FP32 activations (2 x float4) into 4 packed FP16x2 pairs.
__device__ __forceinline__ void dev_pack_f4x2_seq_to_fp16x2(
    float4 x0, float4 x1, fp16_vec2_t xp[4]) noexcept {
  xp[0] = dev_make_fp16x2(x0.x, x0.y);
  xp[1] = dev_make_fp16x2(x0.z, x0.w);
  xp[2] = dev_make_fp16x2(x1.x, x1.y);
  xp[3] = dev_make_fp16x2(x1.z, x1.w);
}

// Apply 8 sign bits `sg` (0..255, bit j == 1 -> negative) to 4 positive FP16x2 pairs.
__device__ __forceinline__ void dev_apply_sign8_fp16x8(
    uint4 w4, uint32_t sg, fp16_vec2_t out[4]) noexcept {
  const uint32_t u0 = w4.x ^ (((sg << 15u) | (sg << 30u)) & 0x80008000u);
  const uint32_t u1 = w4.y ^ (((sg << 13u) | (sg << 28u)) & 0x80008000u);
  const uint32_t u2 = w4.z ^ (((sg << 11u) | (sg << 26u)) & 0x80008000u);
  const uint32_t u3 = w4.w ^ (((sg << 9u)  | (sg << 24u)) & 0x80008000u);
  __builtin_memcpy(&out[0], &u0, 4);
  __builtin_memcpy(&out[1], &u1, 4);
  __builtin_memcpy(&out[2], &u2, 4);
  __builtin_memcpy(&out[3], &u3, 4);
}

__device__ __forceinline__ float dev_dot_fp16x8_fdot2(
    const fp16_vec2_t w[4], const fp16_vec2_t xp[4]) noexcept {
  float s = 0.0f;
  s = dev_fdot2(w[0], xp[0], s);
  s = dev_fdot2(w[1], xp[1], s);
  s = dev_fdot2(w[2], xp[2], s);
  s = dev_fdot2(w[3], xp[3], s);
  return s;
}

// Convert 8 contiguous FP32 activations (2 x float4) into 4 packed FP16x2 pairs as uint4 (LDS-friendly).
__device__ __forceinline__ uint4 dev_pack_f4x2_seq_to_u4(float4 x0, float4 x1) noexcept {
  auto pack2 = [](float a, float b) noexcept -> uint32_t {
    const fp16_vec2_t v = dev_make_fp16x2(a, b);
    uint32_t out;
    __builtin_memcpy(&out, &v, 4);
    return out;
  };
  return make_uint4(
      pack2(x0.x, x0.y), pack2(x0.z, x0.w),
      pack2(x1.x, x1.y), pack2(x1.z, x1.w));
}

__device__ __forceinline__ float dev_dot_fp16x8_u4_fdot2(
    const fp16_vec2_t w[4], uint4 xp4) noexcept {
  fp16_vec2_t x0, x1, x2, x3;
  __builtin_memcpy(&x0, &xp4.x, 4);
  __builtin_memcpy(&x1, &xp4.y, 4);
  __builtin_memcpy(&x2, &xp4.z, 4);
  __builtin_memcpy(&x3, &xp4.w, 4);
  float s = 0.0f;
  s = dev_fdot2(w[0], x0, s);
  s = dev_fdot2(w[1], x1, s);
  s = dev_fdot2(w[2], x2, s);
  s = dev_fdot2(w[3], x3, s);
  return s;
}

__device__ __forceinline__ float dev_dot_fp16x8_signed_fdot2(
    uint4 w4, uint32_t sg, const fp16_vec2_t xp[4]) noexcept {
  fp16_vec2_t w[4];
  dev_apply_sign8_fp16x8(w4, sg, w);
  return dev_dot_fp16x8_fdot2(w, xp);
}

// ---------------------------------------------------------------------------
// 4A. Decode W13 (IQ2_XXS SOA + 4 KiB LDS FP16x2 LUT + Hardware fdot2)
// Grid:  ((logical_inter + 7) / 8, max_tickets, 1)
// Block: 128 (4 waves, 2 logical rows = 4 weight rows per wave)
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_inkwell_moe_w13_iq2xxs_soa_fdot2(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ alignas(16) uint4 s_cb[256];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_slot[8];
  __shared__ alignas(16) uint4 s_x[kMaxCnt][32];

  // Expand 256-entry IQ2_XXS grid into 4 KiB LDS (2 iterations per thread).
#pragma unroll
  for (int32_t i = tid; i < 256; i += 128) {
    s_cb[i] = dev_u64_bytes_to_fp16x8(hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[i]);
  }
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  if (tid < 8) {
    const bool valid_t = (tid < lim);
    s_tok[tid] = valid_t ? bucket_token[tk.bucket_start + tid] : 0;
    s_slot[tid] = valid_t ? bucket_slot[tk.bucket_start + tid] : 0;
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * 2;
  const bool row_valid = (r0 < logical_inter);
  const bool has1 = (r0 + 1 < logical_inter);

  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;  // 0..7
  const int32_t l = lane & 3;    // 0..3
  const uint32_t sh8 = static_cast<uint32_t>(l) * 8u;
  const uint32_t sh7 = static_cast<uint32_t>(l) * 7u;

  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);

  const size_t row_sub_stride = static_cast<size_t>(nb) * 8u;
  const int32_t safe_r0 = row_valid ? r0 : 0;
  const uint4* p0 = sub_slab + static_cast<size_t>(safe_r0) * row_sub_stride + static_cast<size_t>(ib);
  const uint4* p1 = has1 ? (p0 + row_sub_stride) : p0;
  const uint32_t* d0 = d_slab + static_cast<size_t>(safe_r0) * static_cast<size_t>(nb);
  const uint32_t* d1 = has1 ? (d0 + static_cast<size_t>(nb)) : d0;

  if (kMaxCnt == 1 || lim == 1) {
    if (!row_valid) return;
    const float* xm = X + static_cast<size_t>(s_tok[0]) * static_cast<size_t>(D) +
                      static_cast<size_t>(lane * 8);
    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const uint4 gu0 = p0[static_cast<size_t>(b) * 8u];
      const uint4 gu1 = p1[static_cast<size_t>(b) * 8u];
      const uint32_t dp0 = d0[b];
      const uint32_t dp1 = d1[b];

      const float* xb = xm + static_cast<size_t>(b) * 256u;
      const float4 x0 = *reinterpret_cast<const float4*>(xb);
      const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
      fp16_vec2_t xp[4];
      dev_pack_f4x2_seq_to_fp16x2(x0, x1, xp);

      const float dg0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 & 0xffffu)) *
                        0.25f * (0.5f + static_cast<float>(gu0.y >> 28u));
      const float du0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 >> 16u)) *
                        0.25f * (0.5f + static_cast<float>(gu0.w >> 28u));
      const float dg1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 & 0xffffu)) *
                        0.25f * (0.5f + static_cast<float>(gu1.y >> 28u));
      const float du1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 >> 16u)) *
                        0.25f * (0.5f + static_cast<float>(gu1.w >> 28u));

      const uint32_t g0_sg = hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.y >> sh7);
      const uint32_t u0_sg = hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.w >> sh7);
      const uint32_t g1_sg = hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.y >> sh7);
      const uint32_t u1_sg = hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.w >> sh7);

      ag0 = fmaf(dg0, dev_dot_fp16x8_signed_fdot2(s_cb[(gu0.x >> sh8) & 0xffu], g0_sg, xp), ag0);
      au0 = fmaf(du0, dev_dot_fp16x8_signed_fdot2(s_cb[(gu0.z >> sh8) & 0xffu], u0_sg, xp), au0);
      ag1 = fmaf(dg1, dev_dot_fp16x8_signed_fdot2(s_cb[(gu1.x >> sh8) & 0xffu], g1_sg, xp), ag1);
      au1 = fmaf(du1, dev_dot_fp16x8_signed_fdot2(s_cb[(gu1.z >> sh8) & 0xffu], u1_sg, xp), au1);
    }

#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      ag0 += __shfl_xor(ag0, off, 32);
      au0 += __shfl_xor(au0, off, 32);
      ag1 += __shfl_xor(ag1, off, 32);
      au1 += __shfl_xor(au1, off, 32);
    }
    if (lane == 0) {
      const size_t base = static_cast<size_t>(s_slot[0]) * static_cast<size_t>(logical_inter) +
                          static_cast<size_t>(r0);
      mid_out[base] = hip_gemm_moe::situ_f32(ag0, au0, situ_beta, situ_lb);
      if (has1) {
        mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
      }
    }
    return;
  }

  if constexpr (kMaxCnt > 1) {
    if (kMaxCnt <= 4 || lim <= 4) {
      float ag0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float ag1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
      for (int32_t b = 0; b < nb; ++b) {
        const size_t col = static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        // Cooperatively stage 1 token per wave into bank-conflict-free LDS (4x less X traffic & FP16 cvt!).
        if (wave < lim) {
          const float* xb = X + static_cast<size_t>(s_tok[wave]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xb);
          const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
          s_x[wave][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
        }
        uint4 gu0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 gu1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t dp0 = 0u, dp1 = 0u;
        if (row_valid) {
          gu0 = p0[static_cast<size_t>(b) * 8u];
          gu1 = p1[static_cast<size_t>(b) * 8u];
          dp0 = d0[b];
          dp1 = d1[b];
        }
        hip_gemm_moe::hip_kernels::lds_wg_barrier();

        if (row_valid) {
          const float dg0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu0.y >> 28u));
          const float du0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu0.w >> 28u));
          const float dg1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu1.y >> 28u));
          const float du1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu1.w >> 28u));

          fp16_vec2_t wg0[4], wu0[4], wg1[4], wu1[4];
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.y >> sh7), wg0);
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.w >> sh7), wu0);
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.y >> sh7), wg1);
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.w >> sh7), wu1);

#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x[t][lane];
              ag0[t] = fmaf(dg0, dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0[t]);
              au0[t] = fmaf(du0, dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0[t]);
              ag1[t] = fmaf(dg1, dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1[t]);
              au1[t] = fmaf(du1, dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1[t]);
            }
          }
        }
        if (b + 1 < nb) hip_gemm_moe::hip_kernels::lds_wg_barrier();
      }

      if (!row_valid) return;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        if (t < lim) {
          float g0v = ag0[t], u0v = au0[t], g1v = ag1[t], u1v = au1[t];
#pragma unroll
          for (int32_t off = 16; off > 0; off >>= 1) {
            g0v += __shfl_xor(g0v, off, 32);
            u0v += __shfl_xor(u0v, off, 32);
            g1v += __shfl_xor(g1v, off, 32);
            u1v += __shfl_xor(u1v, off, 32);
          }
          if (lane == 0) {
            const size_t base = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter) +
                                static_cast<size_t>(r0);
            mid_out[base] = hip_gemm_moe::situ_f32(g0v, u0v, situ_beta, situ_lb);
            if (has1) {
              mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
            }
          }
        }
      }
      return;
    }
  }

  if constexpr (kMaxCnt > 4) {
    float ag0[kMaxCnt];
    float au0[kMaxCnt];
    float ag1[kMaxCnt];
    float au1[kMaxCnt];
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      ag0[t] = 0.0f;
      au0[t] = 0.0f;
      ag1[t] = 0.0f;
      au1[t] = 0.0f;
    }

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const size_t col = static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
      // Cooperatively stage all lim tokens (1-2 tokens/wave) into LDS once per superblock:
      // eliminates 8x redundant global X loads & FP32->FP16 packs across 4 waves x 2 rows!
#pragma unroll
      for (int32_t t = wave; t < kMaxCnt; t += 4) {
        if (t < lim) {
          const float* xb = X + static_cast<size_t>(s_tok[t]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xb);
          const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
          s_x[t][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
        }
      }
      uint4 gu0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 gu1 = make_uint4(0u, 0u, 0u, 0u);
      uint32_t dp0 = 0u, dp1 = 0u;
      if (row_valid) {
        gu0 = p0[static_cast<size_t>(b) * 8u];
        gu1 = p1[static_cast<size_t>(b) * 8u];
        dp0 = d0[b];
        dp1 = d1[b];
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();

      if (row_valid) {
        // Process row 0, then reuse weight VGPRs for row 1 to keep VGPR count <= 72 (0 spill!).
        {
          const float dg0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu0.y >> 28u));
          const float du0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu0.w >> 28u));
          fp16_vec2_t wg0[4], wu0[4];
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.y >> sh7), wg0);
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.w >> sh7), wu0);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x[t][lane];
              ag0[t] = fmaf(dg0, dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0[t]);
              au0[t] = fmaf(du0, dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0[t]);
            }
          }
        }
        {
          const float dg1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu1.y >> 28u));
          const float du1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu1.w >> 28u));
          fp16_vec2_t wg1[4], wu1[4];
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.y >> sh7), wg1);
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.w >> sh7), wu1);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x[t][lane];
              ag1[t] = fmaf(dg1, dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1[t]);
              au1[t] = fmaf(du1, dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1[t]);
            }
          }
        }
      }
      if (b + 1 < nb) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }

    if (!row_valid) return;
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      if (t < lim) {
        float g0v = ag0[t], u0v = au0[t], g1v = ag1[t], u1v = au1[t];
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          g0v += __shfl_xor(g0v, off, 32);
          u0v += __shfl_xor(u0v, off, 32);
          g1v += __shfl_xor(g1v, off, 32);
          u1v += __shfl_xor(u1v, off, 32);
        }
        if (lane == 0) {
          const size_t base = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(g0v, u0v, situ_beta, situ_lb);
          if (has1) {
            mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4B. Decode W2 (4-Row Packed 320B SOA + L0/L1-Resident 8 KiB CB + Hardware fdot2)
// Grid:  ((D + 15) / 16, max_tickets, 1)
// Block: 128 (4 waves, 4 output rows per wave = 16 output rows per WG)
// LDS:   0 B (zero per-WG 8 KiB codebook copy, zero barrier; 8 KiB codebook stays
//        100% resident in 32 KiB L0/L1 read-only cache across all WGs!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t dev_ld_iq2s_cb_u64(
    const uint64_t* __restrict__ iq2s_cb, uint32_t idx) noexcept {
#if defined(__CUDACC__)
  return __ldg(iq2s_cb + idx);
#else
  return iq2s_cb[idx];
#endif
}

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_inkwell_moe_w2_iq2s_soa_fdot2(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t rg = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t r0 = rg * 4;
  const bool row_valid = (r0 < D);

  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nb_logic = (logical_inter + 255) >> 8;
  const int32_t ib = lane >> 2;  // 0..7
  const int32_t l = lane & 3;    // 0..3
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);

  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t safe_rg = row_valid ? rg : 0;
  const uint8_t* grp_ptr =
      exp_ptr + static_cast<size_t>(safe_rg) * static_cast<size_t>(nb_stored) * kIq2SW2SoaGrp320Bytes;
  const uint2* d_ptr =
      reinterpret_cast<const uint2*>(
          exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes) +
      static_cast<size_t>(safe_rg) * static_cast<size_t>(nb_stored);

  auto load_x_f4 = [&](const float* m_row, int32_t col, float4& x0, float4& x1) noexcept {
    if (col + 8 <= logical_inter) {
      x0 = *reinterpret_cast<const float4*>(m_row + col);
      x1 = *reinterpret_cast<const float4*>(m_row + col + 4);
    } else {
      float tmp[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        tmp[j] = (col + j < logical_inter) ? m_row[col + j] : 0.0f;
      }
      x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
      x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    }
  };

#if !defined(__CUDACC__)
  auto load_x_fp16x2 = [&](const float* m_row, int32_t col, fp16_vec2_t xp[4]) noexcept {
    float4 x0, x1;
    load_x_f4(m_row, col, x0, x1);
    dev_pack_f4x2_seq_to_fp16x2(x0, x1, xp);
  };

  auto load_x_u4 = [&](const float* m_row, int32_t col) noexcept -> uint4 {
    float4 x0, x1;
    load_x_f4(m_row, col, x0, x1);
    return dev_pack_f4x2_seq_to_u4(x0, x1);
  };
#endif

#if defined(__CUDACC__)
  struct DecRowU64 {
    uint64_t g;
    uint32_t sg;
    float db;
  };
  auto decode_row_u64 = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16) noexcept -> DecRowU64 {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    return {dev_ld_iq2s_cb_u64(iq2s_cb, idx), sg, db};
  };
#else
  auto decode_row_u16 = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16,
                            fp16_vec2_t wd_out[4]) noexcept -> float {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    const uint4 w4 = dev_u64_bytes_to_fp16x8(dev_ld_iq2s_cb_u64(iq2s_cb, idx));
    dev_apply_sign8_fp16x8(w4, sg, wd_out);
    return db;
  };
#endif

  if (kMaxCnt == 1 || lim == 1) {
    if (!row_valid) return;
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* m0 = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t b = 0; b < nb_logic; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW2SoaGrp320Bytes;
      const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
      const uint2 d4 = d_ptr[b];

      const int32_t col = (b << 8) + (lane << 3);
#if defined(__CUDACC__)
      float4 x0, x1;
      load_x_f4(m0, col, x0, x1);
      const auto r0d = decode_row_u64(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu);
      acc[0] = fmaf(r0d.db, dev_dot_u64_signed_f32(r0d.g, r0d.sg, x0, x1), acc[0]);
      const auto r1d = decode_row_u64(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u);
      acc[1] = fmaf(r1d.db, dev_dot_u64_signed_f32(r1d.g, r1d.sg, x0, x1), acc[1]);
      const auto r2d = decode_row_u64(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu);
      acc[2] = fmaf(r2d.db, dev_dot_u64_signed_f32(r2d.g, r2d.sg, x0, x1), acc[2]);
      const auto r3d = decode_row_u64(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u);
      acc[3] = fmaf(r3d.db, dev_dot_u64_signed_f32(r3d.g, r3d.sg, x0, x1), acc[3]);
#else
      fp16_vec2_t xp[4];
      load_x_fp16x2(m0, col, xp);

      fp16_vec2_t wd[4];
      float db = decode_row_u16(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd);
      acc[0] = fmaf(db, dev_dot_fp16x8_fdot2(wd, xp), acc[0]);
      db = decode_row_u16(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd);
      acc[1] = fmaf(db, dev_dot_fp16x8_fdot2(wd, xp), acc[1]);
      db = decode_row_u16(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd);
      acc[2] = fmaf(db, dev_dot_fp16x8_fdot2(wd, xp), acc[2]);
      db = decode_row_u16(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd);
      acc[3] = fmaf(db, dev_dot_fp16x8_fdot2(wd, xp), acc[3]);
#endif
    }

#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      float v = acc[r];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) {
        slot_out[static_cast<size_t>(slot0) * static_cast<size_t>(D) +
                 static_cast<size_t>(r0 + r)] = v;
      }
    }
    return;
  }

  if constexpr (kMaxCnt > 1) {
    // Keep kMaxCnt == 1 at 0 B LDS; for multi-token (<4>/<8>) cooperatively stage packed mid_in
    // and tok_slot in compact LDS (2-4 KiB -> 8 WGs/CU, 8x fewer mid_in loads & FP16 packs, 0 spill!).
    __shared__ int32_t s_slot[kMaxCnt];
#if !defined(__CUDACC__)
    __shared__ alignas(16) uint4 s_mid[kMaxCnt][32];
#endif
    if (tid < kMaxCnt) {
      s_slot[tid] = (tid < lim) ? bucket_slot[tk.bucket_start + tid] : 0;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    if (kMaxCnt <= 4 || lim <= 4) {
      float acc[4][4];
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) acc[r][t] = 0.0f;
      }

#pragma unroll 1
      for (int32_t b = 0; b < nb_logic; ++b) {
        const int32_t col = (b << 8) + (lane << 3);
#if defined(__CUDACC__)
        if (row_valid) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW2SoaGrp320Bytes;
          const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
          const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
          const uint2 d4 = d_ptr[b];
          const auto r0d = decode_row_u64(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu);
          const auto r1d = decode_row_u64(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u);
          const auto r2d = decode_row_u64(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu);
          const auto r3d = decode_row_u64(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            if (t < lim) {
              const float* mt = mid_in + static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter);
              float4 x0, x1;
              load_x_f4(mt, col, x0, x1);
              acc[0][t] = fmaf(r0d.db, dev_dot_u64_signed_f32(r0d.g, r0d.sg, x0, x1), acc[0][t]);
              acc[1][t] = fmaf(r1d.db, dev_dot_u64_signed_f32(r1d.g, r1d.sg, x0, x1), acc[1][t]);
              acc[2][t] = fmaf(r2d.db, dev_dot_u64_signed_f32(r2d.g, r2d.sg, x0, x1), acc[2][t]);
              acc[3][t] = fmaf(r3d.db, dev_dot_u64_signed_f32(r3d.g, r3d.sg, x0, x1), acc[3][t]);
            }
          }
        }
#else
        if (wave < lim) {
          const float* mt = mid_in + static_cast<size_t>(s_slot[wave]) * static_cast<size_t>(logical_inter);
          s_mid[wave][lane] = load_x_u4(mt, col);
        }
        uint2 qsg4 = make_uint2(0u, 0u);
        uint2 meta4 = make_uint2(0u, 0u);
        uint2 d4 = make_uint2(0u, 0u);
        if (row_valid) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW2SoaGrp320Bytes;
          qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
          meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
          d4 = d_ptr[b];
        }
        hip_gemm_moe::hip_kernels::lds_wg_barrier();

        if (row_valid) {
          // Process 2 rows at a time to stay <= 72 VGPRs (16 waves/SIMD, 0 spill!).
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_row_u16(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_row_u16(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
#pragma unroll
            for (int32_t t = 0; t < 4; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_mid[t][lane];
                acc[0][t] = fmaf(db0, dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc[0][t]);
                acc[1][t] = fmaf(db1, dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc[1][t]);
              }
            }
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_row_u16(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_row_u16(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);
#pragma unroll
            for (int32_t t = 0; t < 4; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_mid[t][lane];
                acc[2][t] = fmaf(db2, dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc[2][t]);
                acc[3][t] = fmaf(db3, dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc[3][t]);
              }
            }
          }
        }
        if (b + 1 < nb_logic) hip_gemm_moe::hip_kernels::lds_wg_barrier();
#endif
      }

      if (!row_valid) return;
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          if (t < lim) {
            float v = acc[r][t];
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) {
              slot_out[static_cast<size_t>(s_slot[t]) * static_cast<size_t>(D) +
                       static_cast<size_t>(r0 + r)] = v;
            }
          }
        }
      }
      return;
    }

    if constexpr (kMaxCnt > 4) {
      float acc[4][kMaxCnt];
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) acc[r][t] = 0.0f;
      }

#pragma unroll 1
      for (int32_t b = 0; b < nb_logic; ++b) {
        const int32_t col = (b << 8) + (lane << 3);
#if defined(__CUDACC__)
        if (row_valid) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW2SoaGrp320Bytes;
          const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
          const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
          const uint2 d4 = d_ptr[b];
          const auto r0d = decode_row_u64(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu);
          const auto r1d = decode_row_u64(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u);
          const auto r2d = decode_row_u64(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu);
          const auto r3d = decode_row_u64(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const float* mt = mid_in + static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter);
              float4 x0, x1;
              load_x_f4(mt, col, x0, x1);
              acc[0][t] = fmaf(r0d.db, dev_dot_u64_signed_f32(r0d.g, r0d.sg, x0, x1), acc[0][t]);
              acc[1][t] = fmaf(r1d.db, dev_dot_u64_signed_f32(r1d.g, r1d.sg, x0, x1), acc[1][t]);
              acc[2][t] = fmaf(r2d.db, dev_dot_u64_signed_f32(r2d.g, r2d.sg, x0, x1), acc[2][t]);
              acc[3][t] = fmaf(r3d.db, dev_dot_u64_signed_f32(r3d.g, r3d.sg, x0, x1), acc[3][t]);
            }
          }
        }
#else
#pragma unroll
        for (int32_t t = wave; t < kMaxCnt; t += 4) {
          if (t < lim) {
            const float* mt = mid_in + static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter);
            s_mid[t][lane] = load_x_u4(mt, col);
          }
        }
        uint2 qsg4 = make_uint2(0u, 0u);
        uint2 meta4 = make_uint2(0u, 0u);
        uint2 d4 = make_uint2(0u, 0u);
        if (row_valid) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW2SoaGrp320Bytes;
          qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
          meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
          d4 = d_ptr[b];
        }
        hip_gemm_moe::hip_kernels::lds_wg_barrier();

        if (row_valid) {
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_row_u16(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_row_u16(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
#pragma unroll
            for (int32_t t = 0; t < kMaxCnt; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_mid[t][lane];
                acc[0][t] = fmaf(db0, dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc[0][t]);
                acc[1][t] = fmaf(db1, dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc[1][t]);
              }
            }
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_row_u16(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_row_u16(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);
#pragma unroll
            for (int32_t t = 0; t < kMaxCnt; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_mid[t][lane];
                acc[2][t] = fmaf(db2, dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc[2][t]);
                acc[3][t] = fmaf(db3, dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc[3][t]);
              }
            }
          }
        }
        if (b + 1 < nb_logic) hip_gemm_moe::hip_kernels::lds_wg_barrier();
#endif
      }

      if (!row_valid) return;
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) {
          if (t < lim) {
            float v = acc[r][t];
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) {
              slot_out[static_cast<size_t>(s_slot[t]) * static_cast<size_t>(D) +
                       static_cast<size_t>(r0 + r)] = v;
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4B-2. 8-Wave Double-Buffered LDS-Staged Decode W13 & W2 (IQ2_XXS / IQ2_S SOA)
//   - W13: Grid ((logical_inter + 15) / 16, max_tickets, 1), Block 256 (8 waves)
//          4 KiB s_cb[256] (1 load/thread) + double-buffered s_x (1 barrier/block,
//          8x fewer X loads & FP16 packs for M=1..4). Exact fdot2 FMA order.
//   - W2:  Grid ((D + 31) / 32, max_tickets, 1), Block 256 (8 waves)
//          16 KiB pre-converted FP16x8 s_cb[1024] (4 coalesced loads/thread ->
//          eliminates all 32-lane global iq2s_cb gathers and byte->FP16 unpacks
//          in the inner loop!) + double-buffered s_mid. Exact fdot2 FMA order.
// ---------------------------------------------------------------------------
#if !defined(__CUDACC__)
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_inkwell_moe_w13_iq2xxs_soa_fdot2_lds8(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb = D >> 8;

  if constexpr (kMaxCnt == 1) {
    // Zero-loop-barrier 2-rowgroup W13 (32 inter rows/WG): stages all nb<=20 blocks of X once into 10 KiB LDS
    // (total LDS 14.3 KiB <= 16 KiB -> 4 WGs/WGP!) and runs 2-deep software-pipelined weight loads with 1 barrier!
    alignas(16) __shared__ uint4 s_cb[256];
    alignas(16) __shared__ uint4 s_x_all[20][32];  // 10,240 B (total LDS 14,336 B <= 16 KiB -> 4 WGs/WGP!)
    s_cb[tid] = dev_u64_bytes_to_fp16x8(hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid]);
    const int32_t tok0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* x_row = X + static_cast<size_t>(tok0) * static_cast<size_t>(D);
    const bool all_in_lds = (nb <= 20);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb; b += 8) {
        const float* xb = x_row + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        s_x_all[b][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t ib = lane >> 2;
    const int32_t l = lane & 3;
    const uint32_t sh8 = static_cast<uint32_t>(l) * 8u;
    const uint32_t sh7 = static_cast<uint32_t>(l) * 7u;
    const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
    const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
    const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
        exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                      kIq2XxsW13SoaSubBytesPerBlk);
    const size_t row_sub_stride = static_cast<size_t>(nb) * 8u;

#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t r0 = (static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave) * 2;
      if (r0 >= logical_inter) continue;
      const bool has1 = (r0 + 1 < logical_inter);
      const uint4* p0 = sub_slab + static_cast<size_t>(r0) * row_sub_stride + static_cast<size_t>(ib);
      const uint4* p1 = has1 ? (p0 + row_sub_stride) : p0;
      const uint32_t* d0 = d_slab + static_cast<size_t>(r0) * static_cast<size_t>(nb);
      const uint32_t* d1 = has1 ? (d0 + static_cast<size_t>(nb)) : d0;

      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      if (nb > 0) {
        uint4 gu0 = p0[0];
        uint4 gu1 = p1[0];
        uint32_t dp0 = d0[0];
        uint32_t dp1 = d1[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb; ++b) {
          uint4 gu0_n = make_uint4(0u, 0u, 0u, 0u), gu1_n = make_uint4(0u, 0u, 0u, 0u);
          uint32_t dp0_n = 0u, dp1_n = 0u;
          if (b + 1 < nb) {
            gu0_n = p0[static_cast<size_t>(b + 1) * 8u];
            gu1_n = p1[static_cast<size_t>(b + 1) * 8u];
            dp0_n = d0[b + 1];
            dp1_n = d1[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_x_all[b][lane];
          } else {
            const float* xb = x_row + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
            xp4 = dev_pack_f4x2_seq_to_u4(*reinterpret_cast<const float4*>(xb),
                                          *reinterpret_cast<const float4*>(xb + 4));
          }
          const float dg0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu0.y >> 28u));
          const float du0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu0.w >> 28u));
          {
            fp16_vec2_t wg0[4], wu0[4];
            dev_apply_sign8_fp16x8(
                s_cb[(gu0.x >> sh8) & 0xffu],
                hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.y >> sh7), wg0);
            dev_apply_sign8_fp16x8(
                s_cb[(gu0.z >> sh8) & 0xffu],
                hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.w >> sh7), wu0);
            ag0 = fmaf(dg0, dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0);
            au0 = fmaf(du0, dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0);
          }
          const float dg1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 & 0xffffu)) *
                            0.25f * (0.5f + static_cast<float>(gu1.y >> 28u));
          const float du1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 >> 16u)) *
                            0.25f * (0.5f + static_cast<float>(gu1.w >> 28u));
          {
            fp16_vec2_t wg1[4], wu1[4];
            dev_apply_sign8_fp16x8(
                s_cb[(gu1.x >> sh8) & 0xffu],
                hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.y >> sh7), wg1);
            dev_apply_sign8_fp16x8(
                s_cb[(gu1.z >> sh8) & 0xffu],
                hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.w >> sh7), wu1);
            ag1 = fmaf(dg1, dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1);
            au1 = fmaf(du1, dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1);
          }
          gu0 = gu0_n; gu1 = gu1_n; dp0 = dp0_n; dp1 = dp1_n;
        }
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        ag0 += __shfl_xor(ag0, off, 32);
        au0 += __shfl_xor(au0, off, 32);
        ag1 += __shfl_xor(ag1, off, 32);
        au1 += __shfl_xor(au1, off, 32);
      }
      if (lane == 0) {
        const size_t base = static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter) +
                            static_cast<size_t>(r0);
        mid_out[base] = hip_gemm_moe::situ_f32(ag0, au0, situ_beta, situ_lb);
        if (has1) {
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
        }
      }
    }
    return;
  }

  constexpr int32_t kRowSteps = (kMaxCnt == 4) ? 2 : 1;
  constexpr int32_t kBufs = 2;

  alignas(16) __shared__ uint4 s_cb[256];
  alignas(16) __shared__ uint4 s_x[kBufs][kMaxCnt][32];
  __shared__ int32_t s_slot[kMaxCnt];

  s_cb[tid] = dev_u64_bytes_to_fp16x8(hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid]);
  if (tid < kMaxCnt) {
    s_slot[tid] = (tid < lim) ? bucket_slot[tk.bucket_start + tid] : 0;
  }
  const int32_t my_tok = (wave < lim) ? bucket_token[tk.bucket_start + wave] : 0;

  auto stage_x = [&](int32_t buf, int32_t blk) __attribute__((always_inline)) {
    if (wave < lim) {
      const float* xb = X + static_cast<size_t>(my_tok) * static_cast<size_t>(D) +
                        static_cast<size_t>(blk) * 256u + static_cast<size_t>(lane * 8);
      const float4 x0 = *reinterpret_cast<const float4*>(xb);
      const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
      s_x[buf][wave][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
    }
  };

  if (nb > 0) stage_x(0, 0);
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t sh8 = static_cast<uint32_t>(l) * 8u;
  const uint32_t sh7 = static_cast<uint32_t>(l) * 7u;

  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);
  const size_t row_sub_stride = static_cast<size_t>(nb) * 8u;

  float ag0[kRowSteps][kMaxCnt], au0[kRowSteps][kMaxCnt], ag1[kRowSteps][kMaxCnt], au1[kRowSteps][kMaxCnt];
#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      ag0[rs][t] = 0.0f;
      au0[rs][t] = 0.0f;
      ag1[rs][t] = 0.0f;
      au1[rs][t] = 0.0f;
    }
  }

  const int32_t base_rw = static_cast<int32_t>(blockIdx.x) * (8 * kRowSteps) + wave;
  int32_t cur = 0;
#pragma unroll 1
  for (int32_t b = 0; b < nb; ++b) {
    if constexpr (kBufs == 2) {
      if (b + 1 < nb) stage_x(cur ^ 1, b + 1);
    }
#pragma unroll
    for (int32_t rs = 0; rs < kRowSteps; ++rs) {
      const int32_t r0 = (base_rw + rs * 8) * 2;
      if (r0 < logical_inter) {
        const bool has1 = (r0 + 1 < logical_inter);
        const uint4* p0 = sub_slab + static_cast<size_t>(r0) * row_sub_stride + static_cast<size_t>(ib);
        const uint4* p1 = has1 ? (p0 + row_sub_stride) : p0;
        const uint32_t* d0 = d_slab + static_cast<size_t>(r0) * static_cast<size_t>(nb);
        const uint32_t* d1 = has1 ? (d0 + static_cast<size_t>(nb)) : d0;
        const uint4 gu0 = p0[static_cast<size_t>(b) * 8u];
        const uint4 gu1 = p1[static_cast<size_t>(b) * 8u];
        const uint32_t dp0 = d0[b];
        const uint32_t dp1 = d1[b];
        const float dg0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 & 0xffffu)) *
                          0.25f * (0.5f + static_cast<float>(gu0.y >> 28u));
        const float du0 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp0 >> 16u)) *
                          0.25f * (0.5f + static_cast<float>(gu0.w >> 28u));
        {
          fp16_vec2_t wg0[4], wu0[4];
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.y >> sh7), wg0);
          dev_apply_sign8_fp16x8(
              s_cb[(gu0.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu0.w >> sh7), wu0);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x[cur][t][lane];
              ag0[rs][t] = fmaf(dg0, dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0[rs][t]);
              au0[rs][t] = fmaf(du0, dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0[rs][t]);
            }
          }
        }
        const float dg1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 & 0xffffu)) *
                          0.25f * (0.5f + static_cast<float>(gu1.y >> 28u));
        const float du1 = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(dp1 >> 16u)) *
                          0.25f * (0.5f + static_cast<float>(gu1.w >> 28u));
        {
          fp16_vec2_t wg1[4], wu1[4];
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.x >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.y >> sh7), wg1);
          dev_apply_sign8_fp16x8(
              s_cb[(gu1.z >> sh8) & 0xffu],
              hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(gu1.w >> sh7), wu1);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x[cur][t][lane];
              ag1[rs][t] = fmaf(dg1, dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1[rs][t]);
              au1[rs][t] = fmaf(du1, dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1[rs][t]);
            }
          }
        }
      }
    }

    if (b + 1 < nb) {
      if constexpr (kBufs == 2) {
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
        cur ^= 1;
      } else {
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
        stage_x(0, b + 1);
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
      }
    }
  }

#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
    const int32_t r0 = (base_rw + rs * 8) * 2;
    if (r0 >= logical_inter) continue;
    const bool has1 = (r0 + 1 < logical_inter);
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      if (t < lim) {
        float g0v = ag0[rs][t], u0v = au0[rs][t], g1v = ag1[rs][t], u1v = au1[rs][t];
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          g0v += __shfl_xor(g0v, off, 32);
          u0v += __shfl_xor(u0v, off, 32);
          g1v += __shfl_xor(g1v, off, 32);
          u1v += __shfl_xor(u1v, off, 32);
        }
        if (lane == 0) {
          const size_t base = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(g0v, u0v, situ_beta, situ_lb);
          if (has1) {
            mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
          }
        }
      }
    }
  }
}

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_inkwell_moe_w2_iq2s_soa_fdot2_lds8(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nb_logic = (logical_inter + 255) >> 8;

  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  if constexpr (kMaxCnt == 1) {
    // 2-rowgroup amortized (64 rows/WG -> 576 WGs across 40 CUs, balanced CU waves!) + zero-loop-barrier
    // full-mid LDS staging (<=10 blocks = 5.1 KiB; total LDS 21,504 B <= 21,845 B -> 3 FULL WGs/WGP!) + 2-deep weight prefetch!
    alignas(16) __shared__ uint4 s_cb[1024];
    alignas(16) __shared__ uint4 s_mid_all[10][32];  // 5,120 B (total LDS 21,504 B <= 64 KiB / 3!)
#pragma unroll
    for (int32_t i = tid; i < 1024; i += 256) {
      s_cb[i] = dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
    }
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* mt = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    const bool all_in_lds = (nb_logic <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb_logic; b += 8) {
        const int32_t col = (b << 8) + (lane << 3);
        float4 x0, x1;
        if (col + 8 <= logical_inter) {
          x0 = *reinterpret_cast<const float4*>(mt + col);
          x1 = *reinterpret_cast<const float4*>(mt + col + 4);
        } else {
          float tmp[8];
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
          x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
          x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
        s_mid_all[b][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    auto decode_row_lds = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16,
                              fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
      const uint32_t qh = meta16 & 0xffu;
      const uint32_t sc = (meta16 >> 8u) & 0xffu;
      const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                       0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
      const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
      const uint32_t sg = (qsg16 >> 8u) & 0xffu;
      dev_apply_sign8_fp16x8(s_cb[idx], sg, wd_out);
      return db;
    };

    const uint2* d_base =
        reinterpret_cast<const uint2*>(
            exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes);

#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * kIq2SW2SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);

      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      if (nb_logic > 0) {
        uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb_logic; ++b) {
          uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          if (b + 1 < nb_logic) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq2SW2SoaGrp320Bytes;
            qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_mid_all[b][lane];
          } else {
            const int32_t col = (b << 8) + (lane << 3);
            float4 x0, x1;
            if (col + 8 <= logical_inter) {
              x0 = *reinterpret_cast<const float4*>(mt + col);
              x1 = *reinterpret_cast<const float4*>(mt + col + 4);
            } else {
              float tmp[8];
#pragma unroll
              for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
              x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
              x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            xp4 = dev_pack_f4x2_seq_to_u4(x0, x1);
          }
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
            acc0 = fmaf(db0, dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc0);
            acc1 = fmaf(db1, dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc1);
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);
            acc2 = fmaf(db2, dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc2);
            acc3 = fmaf(db3, dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc3);
          }
          qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
        }
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        acc1 += __shfl_xor(acc1, off, 32);
        acc2 += __shfl_xor(acc2, off, 32);
        acc3 += __shfl_xor(acc3, off, 32);
      }
      if (lane == 0) {
        const size_t dst_base = static_cast<size_t>(slot0) * static_cast<size_t>(D) + static_cast<size_t>(r0);
        slot_out[dst_base + 0u] = acc0;
        slot_out[dst_base + 1u] = acc1;
        slot_out[dst_base + 2u] = acc2;
        slot_out[dst_base + 3u] = acc3;
      }
    }
    return;
  }

  constexpr int32_t kRowSteps = 2;
  constexpr int32_t kBufs = (kMaxCnt <= 4) ? 2 : 1;

  alignas(16) __shared__ uint4 s_cb[1024];
  __shared__ union {
    alignas(16) uint4 buf[kBufs][kMaxCnt][32];
    alignas(16) uint4 all[10][32];
  } s_mid;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb[i] = dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
  }
  const uint2* d_base =
      reinterpret_cast<const uint2*>(
          exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes);

  auto decode_row_lds = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16,
                            fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    dev_apply_sign8_fp16x8(s_cb[idx], sg, wd_out);
    return db;
  };
  if (lim == 1) {
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* mt = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    const bool all_in_lds = (nb_logic <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb_logic; b += 8) {
        const int32_t col = (b << 8) + (lane << 3);
        float4 x0, x1;
        if (col + 8 <= logical_inter) {
          x0 = *reinterpret_cast<const float4*>(mt + col);
          x1 = *reinterpret_cast<const float4*>(mt + col + 4);
        } else {
          float tmp[8];
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
          x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
          x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
        s_mid.all[b][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * kIq2SW2SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      if (nb_logic > 0) {
        uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb_logic; ++b) {
          uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          if (b + 1 < nb_logic) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq2SW2SoaGrp320Bytes;
            qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_mid.all[b][lane];
          } else {
            const int32_t col = (b << 8) + (lane << 3);
            float4 x0, x1;
            if (col + 8 <= logical_inter) {
              x0 = *reinterpret_cast<const float4*>(mt + col);
              x1 = *reinterpret_cast<const float4*>(mt + col + 4);
            } else {
              float tmp[8];
#pragma unroll
              for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
              x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
              x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
            xp4 = dev_pack_f4x2_seq_to_u4(x0, x1);
          }
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
            acc0 = fmaf(db0, dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc0);
            acc1 = fmaf(db1, dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc1);
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);
            acc2 = fmaf(db2, dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc2);
            acc3 = fmaf(db3, dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc3);
          }
          qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
        }
      }
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        acc1 += __shfl_xor(acc1, off, 32);
        acc2 += __shfl_xor(acc2, off, 32);
        acc3 += __shfl_xor(acc3, off, 32);
      }
      if (lane == 0) {
        const size_t dst_base = static_cast<size_t>(slot0) * static_cast<size_t>(D) + static_cast<size_t>(r0);
        slot_out[dst_base + 0u] = acc0;
        slot_out[dst_base + 1u] = acc1;
        slot_out[dst_base + 2u] = acc2;
        slot_out[dst_base + 3u] = acc3;
      }
    }
    return;
  }
  if (tid < kMaxCnt) {
    s_slot[tid] = (tid < lim) ? bucket_slot[tk.bucket_start + tid] : 0;
  }
  const int32_t my_slot = (wave < lim) ? bucket_slot[tk.bucket_start + wave] : 0;

  auto stage_mid = [&](int32_t buf, int32_t blk) __attribute__((always_inline)) {
    if (wave < lim) {
      const float* mt = mid_in + static_cast<size_t>(my_slot) * static_cast<size_t>(logical_inter);
      const int32_t col = (blk << 8) + (lane << 3);
      float4 x0, x1;
      if (col + 8 <= logical_inter) {
        x0 = *reinterpret_cast<const float4*>(mt + col);
        x1 = *reinterpret_cast<const float4*>(mt + col + 4);
      } else {
        float tmp[8];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
        }
        x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
      }
      s_mid.buf[buf][wave][lane] = dev_pack_f4x2_seq_to_u4(x0, x1);
    }
  };

  if (nb_logic > 0) stage_mid(0, 0);
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float acc[kRowSteps][4][kMaxCnt];
#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
      for (int32_t t = 0; t < kMaxCnt; ++t) acc[rs][r][t] = 0.0f;
    }
  }

  const int32_t base_rg = static_cast<int32_t>(blockIdx.x) * (8 * kRowSteps) + wave;
  int32_t cur = 0;
#pragma unroll 1
  for (int32_t b = 0; b < nb_logic; ++b) {
    if constexpr (kBufs == 2) {
      if (b + 1 < nb_logic) stage_mid(cur ^ 1, b + 1);
    }
#pragma unroll
    for (int32_t rs = 0; rs < kRowSteps; ++rs) {
      const int32_t rg = base_rg + rs * 8;
      if (rg * 4 < D) {
        const uint8_t* blk =
            exp_ptr + (static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)) *
                          kIq2SW2SoaGrp320Bytes;
        const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
        const uint2 d4 = d_base[static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)];
        {
          fp16_vec2_t wd0[4], wd1[4];
          const float db0 = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd0);
          const float db1 = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_mid.buf[cur][t][lane];
              acc[rs][0][t] = fmaf(db0, dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc[rs][0][t]);
              acc[rs][1][t] = fmaf(db1, dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc[rs][1][t]);
            }
          }
        }
        {
          fp16_vec2_t wd2[4], wd3[4];
          const float db2 = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd2);
          const float db3 = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_mid.buf[cur][t][lane];
              acc[rs][2][t] = fmaf(db2, dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc[rs][2][t]);
              acc[rs][3][t] = fmaf(db3, dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc[rs][3][t]);
            }
          }
        }
      }
    }

    if (b + 1 < nb_logic) {
      if constexpr (kBufs == 2) {
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
        cur ^= 1;
      } else {
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
        stage_mid(0, b + 1);
        hip_gemm_moe::hip_kernels::lds_wg_barrier();
      }
    }
  }

#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
    const int32_t r0 = (base_rg + rs * 8) * 4;
    if (r0 >= D) continue;
#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
      for (int32_t t = 0; t < kMaxCnt; ++t) {
        if (t < lim) {
          float v = acc[rs][r][t];
#pragma unroll
          for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
          if (lane == 0) {
            slot_out[static_cast<size_t>(s_slot[t]) * static_cast<size_t>(D) +
                     static_cast<size_t>(r0 + r)] = v;
          }
        }
      }
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// 4C. Prefill SOA WMMA Helpers & Kernels (M >= 64, BF16 inputs/outputs)
// ---------------------------------------------------------------------------

// Decode 16 BF16 weights from IQ2_XXS W13 SOA (for either gate or up, l0 in {0, 2}).
__device__ __forceinline__ void dev_prefetch_w13_iq2xxs_soa_32(
    const uint4* __restrict__ sub_slab,
    const uint32_t* __restrict__ d_slab,
    int32_t gr,
    int32_t nb,
    int32_t is_up,
    int32_t k0,
    bool valid,
    uint2& out_q_aux,
    float& out_d) noexcept {
  if (!valid) {
    out_q_aux = make_uint2(0u, 0u);
    out_d = 0.0f;
    return;
  }
  const int32_t b = k0 >> 8;
  const int32_t ib = (k0 >> 5) & 7;
  const size_t rb = static_cast<size_t>(gr) * static_cast<size_t>(nb) + static_cast<size_t>(b);
  const uint2* p2 = reinterpret_cast<const uint2*>(sub_slab + rb * 8u + static_cast<size_t>(ib));
  out_q_aux = p2[is_up];
  const uint32_t dp = d_slab[rb];
  out_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
      static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
}

__device__ __forceinline__ void dev_decode_w13_iq2xxs_soa_16(
    uint2 q_aux,
    float d,
    int32_t l0,
    const uint64_t* __restrict__ s_cb2,
    uint16_t* dst16) noexcept {
  const uint32_t q_w1 = (l0 == 0) ? (q_aux.x & 0xffffu) : (q_aux.x >> 16u);
  hip_gemm_moe::hip_kernels::dev_decode_iq2xxs_16_bf16_words(
      q_aux.y, q_w1, d, l0, s_cb2, dst16);
}

// Prefetch 16 or 32 weights from 4-row packed IQ2_S W2 SOA (coalesced across adjacent gr!).
__device__ __forceinline__ void dev_prefetch_w2_iq2s_soa_16(
    const uint8_t* __restrict__ exp_ptr,
    const uint16_t* __restrict__ d_slab,
    int32_t gr,
    int32_t nb_stored,
    int32_t k0,
    int32_t l0,
    bool valid,
    uint32_t& out_qw0,
    uint32_t& out_qw1,
    float& out_d) noexcept {
  if (!valid) {
    out_qw0 = 0u;
    out_qw1 = 0u;
    out_d = 0.0f;
    return;
  }
  const int32_t b = k0 >> 8;
  const int32_t ib = (k0 >> 5) & 7;
  const int32_t rg = gr >> 2;
  const int32_t sr = gr & 3;
  const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
  const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
  const uint16_t* qsg16 = reinterpret_cast<const uint16_t*>(blk320);
  const int32_t g0 = ib * 4 + l0;
  const uint32_t q0 = static_cast<uint32_t>(qsg16[g0 * 4 + sr]);
  const uint32_t q1 = static_cast<uint32_t>(qsg16[(g0 + 1) * 4 + sr]);
  out_qw0 = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
            (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
  out_qw1 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk320 + 256u)[ib * 4 + sr]);
  out_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d_slab[rgb * 4u + static_cast<size_t>(sr)]);
}

__device__ __forceinline__ void dev_prefetch_w2_iq2s_soa_32(
    const uint8_t* __restrict__ exp_ptr,
    const uint16_t* __restrict__ d_slab,
    int32_t gr,
    int32_t nb_stored,
    int32_t k0,
    bool valid,
    uint32_t& out_qw0_lo,
    uint32_t& out_qw0_hi,
    uint32_t& out_qw1,
    float& out_d) noexcept {
  if (!valid) {
    out_qw0_lo = 0u;
    out_qw0_hi = 0u;
    out_qw1 = 0u;
    out_d = 0.0f;
    return;
  }
  const int32_t b = k0 >> 8;
  const int32_t ib = (k0 >> 5) & 7;
  const int32_t rg = gr >> 2;
  const int32_t sr = gr & 3;
  const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
  const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
  const uint16_t* qsg16 = reinterpret_cast<const uint16_t*>(blk320);
  const int32_t g0 = ib * 4;
  const uint32_t q0 = static_cast<uint32_t>(qsg16[g0 * 4 + sr]);
  const uint32_t q1 = static_cast<uint32_t>(qsg16[(g0 + 1) * 4 + sr]);
  const uint32_t q2 = static_cast<uint32_t>(qsg16[(g0 + 2) * 4 + sr]);
  const uint32_t q3 = static_cast<uint32_t>(qsg16[(g0 + 3) * 4 + sr]);
  out_qw0_lo = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
               (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
  out_qw0_hi = ((q2 & 0xffu) | ((q3 & 0xffu) << 8u)) |
               (((q2 >> 8u) | ((q3 >> 8u) << 8u)) << 16u);
  out_qw1 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk320 + 256u)[ib * 4 + sr]);
  out_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d_slab[rgb * 4u + static_cast<size_t>(sr)]);
}

// 4C-1. Prefill W13 IQ2_XXS SOA WMMA 64x64 BF16 (64 <= M < 512).
// Grid: ((logical_inter + 63) / 64, max_tickets, 1), Block: 256.
__global__ void __launch_bounds__(256, 2) k_inkwell_moe_w13_iq2xxs_soa_wmma64_bf16(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 64) ? tk.count : 64;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0, 16, 32, 48
  const int32_t wn = (wave & 1) * 32;   // 0, 32
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint4 s_sub[64][4];
  __shared__ alignas(16) uint64_t s_cb2[256];

  s_cb2[tid] = hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid];
  __syncthreads();

  const int32_t nb = D >> 8;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);

  f32_vec8_t acc_g[2]{};
  f32_vec8_t acc_u[2]{};
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[in][i] = 0.0f;
      acc_u[in][i] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;        // 0..63
  const int32_t x_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const uint16_t* x_ptr =
      (x_r < cnt)
          ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D))
          : nullptr;

  // Coalesced 64B superblock staging: 256 threads = 64 rows x 4 contiguous uint4s (1 full 64B line/row)!
  const int32_t sub_r = tid >> 2;      // 0..63
  const int32_t sub_ib = tid & 3;      // 0..3
  const int32_t gr_sub = tile_n + sub_r;

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid & 127) >> 1;  // 0..63
  const int32_t w_c = (tid & 1) << 4;    // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  uint16_t* w_lds_dst = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
  const int32_t row_in_16 = lane & 15;
  const int32_t l0_const = (w_c >> 3) & 2;

  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D && x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
  float d_reg = 0.0f;

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    const int32_t b = k0 >> 8;
    const int32_t ib = (k0 >> 5) & 7;
    if ((ib & 3) == 0) {
      if (gr_sub < logical_inter) {
        const size_t rb = static_cast<size_t>(gr_sub) * static_cast<size_t>(nb) + static_cast<size_t>(b);
        s_sub[sub_r][sub_ib] = sub_slab[rb * 8u + static_cast<size_t>(ib + sub_ib)];
      } else {
        s_sub[sub_r][sub_ib] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (ib == 0 && w_valid) {
        const uint32_t dp = d_slab[static_cast<size_t>(gr) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
        d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
            static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
      }
      __syncthreads();
    }

    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    if (w_valid) {
      const uint4 sub = s_sub[w_r][ib & 3];
      const uint2 qa = is_up ? make_uint2(sub.z, sub.w) : make_uint2(sub.x, sub.y);
      dev_decode_w13_iq2xxs_soa_16(qa, d_reg, l0_const, s_cb2, w_lds_dst);
    } else {
      *reinterpret_cast<uint4*>(w_lds_dst) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(w_lds_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < D && x_ptr) {
      pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
    }

    if (wm < cnt) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[wm + row_in_16][ks]);
        const bf16_vec16_t fg0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWg[wn + row_in_16][ks]);
        const bf16_vec16_t fg1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWg[wn + 16 + row_in_16][ks]);
        const bf16_vec16_t fu0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWu[wn + row_in_16][ks]);
        const bf16_vec16_t fu1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWu[wn + 16 + row_in_16][ks]);
        acc_g[0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg0, acc_g[0]);
        acc_g[1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg1, acc_g[1]);
        acc_u[0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu0, acc_u[0]);
        acc_u[1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu1, acc_u[1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + i * 2 + half_off;
        if (gm < cnt) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                           static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[in][i], acc_u[in][i], situ_beta, situ_lb));
        }
      }
    }
  }
}

#if defined(__gfx1151__)
// Each selector addresses the same low byte for either sign. Bit 2
// selects the sign-flipped bank for the high byte.
struct PackedIq2 {
  uint2 grid[256];
  static __device__ __forceinline__ uint2 indices(uint64_t g) {
    const uint64_t v = (g >> 4) & 0x0303030303030303ull;
    return make_uint2(uint32_t(v), uint32_t(v >> 32));
  }
  static __device__ __forceinline__ uint2 sign_bank(unsigned s) {
    auto spread = [](unsigned bits) { return ((bits * 0x204081u) & 0x01010101u) << 2; };
    return make_uint2(spread(s & 15), spread(s >> 4));
  }
  __device__ void init(int t) {
    grid[t] = indices(hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[t]);
  }
  template<class Grid, class Signs>
  static __device__ __forceinline__ void emit_2x8(
      float scale, Grid at, Signs sign, uint16_t* dst0, uint16_t* dst1) {
    const uint2 g0 = at(0);
    const uint2 g1 = at(1);
    const uint2 s0 = sign(0);
    const uint2 s1 = sign(1);
    const unsigned a = hip_gemm_moe::hip_kernels::dev_pack_bf16_pair_pos_sign(
        scale * 8.f, scale * 25.f, 0u);
    const unsigned b = (__float_as_uint(scale * 43.f) + 0x8000u) >> 16;
    const unsigned lo = __builtin_amdgcn_perm(b, a, 0x00040200u);
    const unsigned hi = __builtin_amdgcn_perm(b, a, 0x01050301u);
    auto four = [&](unsigned sel) {
      const unsigned low = __builtin_amdgcn_perm(lo, lo, sel);
      const unsigned high = __builtin_amdgcn_perm(hi ^ 0x80808080u, hi, sel);
      return make_uint2(__builtin_amdgcn_perm(high, low, 0x05010400u),
                        __builtin_amdgcn_perm(high, low, 0x07030602u));
    };
    const uint2 x0 = four(g0.x | s0.x);
    const uint2 y0 = four(g0.y | s0.y);
    *reinterpret_cast<uint4*>(dst0) = make_uint4(x0.x, x0.y, y0.x, y0.y);
    const uint2 x1 = four(g1.x | s1.x);
    const uint2 y1 = four(g1.y | s1.y);
    *reinterpret_cast<uint4*>(dst1) = make_uint4(x1.x, x1.y, y1.x, y1.y);
  }
  template<class Grid, class Signs>
  static __device__ __forceinline__ void emit(float scale, Grid at, Signs sign, uint16_t* dst) {
    emit_2x8(scale, at, sign, dst, dst + 8);
  }
  __device__ __forceinline__ void unpack(uint2 q, float d, int l, uint16_t* dst) const {
    emit(d * (0.5f + float(q.y >> 28)) * 0.25f,
         [&](int i){ return grid[(q.x >> (8 * (l + i))) & 255u]; },
         [&](int i){ return sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8((q.y >> (7 * (l + i))) & 127u)); }, dst);
  }
  __device__ __forceinline__ void unpack_32_swiz(
      uint2 q, float d, uint16_t* dst0, uint16_t* dst1, uint16_t* dst2, uint16_t* dst3) const {
    const float scale = d * (0.5f + float(q.y >> 28)) * 0.25f;
    const unsigned a = hip_gemm_moe::hip_kernels::dev_pack_bf16_pair_pos_sign(
        scale * 8.f, scale * 25.f, 0u);
    const unsigned b = (__float_as_uint(scale * 43.f) + 0x8000u) >> 16;
    const unsigned lo = __builtin_amdgcn_perm(b, a, 0x00040200u);
    const unsigned hi = __builtin_amdgcn_perm(b, a, 0x01050301u);
    auto four = [&](unsigned sel) {
      const unsigned low = __builtin_amdgcn_perm(lo, lo, sel);
      const unsigned high = __builtin_amdgcn_perm(hi ^ 0x80808080u, hi, sel);
      return make_uint2(__builtin_amdgcn_perm(high, low, 0x05010400u),
                        __builtin_amdgcn_perm(high, low, 0x07030602u));
    };
    const uint2 g0 = grid[q.x & 255u];
    const uint2 g1 = grid[(q.x >> 8) & 255u];
    const uint2 g2 = grid[(q.x >> 16) & 255u];
    const uint2 g3 = grid[(q.x >> 24) & 255u];
    const uint2 s0 = sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(q.y & 127u));
    const uint2 s1 = sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8((q.y >> 7) & 127u));
    const uint2 s2 = sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8((q.y >> 14) & 127u));
    const uint2 s3 = sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8((q.y >> 21) & 127u));
    const uint2 x0 = four(g0.x | s0.x), y0 = four(g0.y | s0.y);
    *reinterpret_cast<uint4*>(dst0) = make_uint4(x0.x, x0.y, y0.x, y0.y);
    const uint2 x1 = four(g1.x | s1.x), y1 = four(g1.y | s1.y);
    *reinterpret_cast<uint4*>(dst1) = make_uint4(x1.x, x1.y, y1.x, y1.y);
    const uint2 x2 = four(g2.x | s2.x), y2 = four(g2.y | s2.y);
    *reinterpret_cast<uint4*>(dst2) = make_uint4(x2.x, x2.y, y2.x, y2.y);
    const uint2 x3 = four(g3.x | s3.x), y3 = four(g3.y | s3.y);
    *reinterpret_cast<uint4*>(dst3) = make_uint4(x3.x, x3.y, y3.x, y3.y);
  }
  __device__ __forceinline__ void unpack_2x8(
      uint2 q, float d, int l, uint16_t* dst0, uint16_t* dst1) const {
    emit_2x8(d * (0.5f + float(q.y >> 28)) * 0.25f,
             [&](int i){ return grid[(q.x >> (8 * (l + i))) & 255u]; },
             [&](int i){ return sign_bank(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8((q.y >> (7 * (l + i))) & 127u)); }, dst0, dst1);
  }
  static __device__ __forceinline__ void down(uint32_t q, uint32_t aux, float d, int l,
                                              const uint2* table, uint16_t* dst) {
    // IQ2_S carries two extra index bits and an explicit sign byte per group.
    const float scale = d * (0.5f + float((aux >> (8 + 2 * l)) & 15u)) * 0.25f;
    emit(scale, [&](int i) {
      const unsigned hi = (aux >> (2 * (l + i))) & 3u;
      return table[((q >> (8 * i)) & 255u) | (hi << 8)];
    }, [&](int i) { return sign_bank((q >> (16 + 8 * i)) & 255u); }, dst);
  }
};
#endif

// 4C-2. Prefill W13 IQ2_XXS SOA WMMA 128x64 / 64x128 BF16 (M >= 512).
// Grid: ((logical_inter + 63) / 64, max_tickets, 1), Block: 256.
// Software-pipelined s_sub + once-per-superblock s_d + lds_wg_barrier() (zero vmcnt(0) stalls!),
// bank-conflict-free s_sub[64][5] (`27,904 B` / `31,232 B` <= 32 KiB -> 2 WGs/CU), split Gate/Up
// WMMA fragment loads (`SPILLS=0`).
#if defined(__CUDACC__)
__global__ void __launch_bounds__(256) k_inkwell_moe_w13_iq2xxs_soa_wmma128_bf16(
#else
__global__ void __launch_bounds__(256, 2) k_inkwell_moe_w13_iq2xxs_soa_wmma128_bf16(
#endif
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;
  if (cnt <= 64 && (static_cast<int32_t>(blockIdx.x) & 1) != 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  struct Lds128 {
    alignas(16) uint16_t sX[128][32 + 8];   // 10,240 B
    alignas(16) uint16_t sWg[64][32 + 8];   //  5,120 B
    alignas(16) uint16_t sWu[64][32 + 8];   //  5,120 B
    alignas(16) uint4 s_sub[64][5];         //  5,120 B (padded 80B stride -> 0 bank conflict!)
    alignas(16) uint32_t s_d[64];           //    256 B (total + s_cb2 = 27,904 B <= 32 KiB)
  };
  struct Lds64x128 {
    alignas(16) uint16_t sX[64][32];        //  4,096 B
    alignas(16) uint16_t sWg[128][32];      //  8,192 B
    alignas(16) uint16_t sWu[128][32];      //  8,192 B
    alignas(16) uint4 s_sub[128][4];        //  8,192 B (XOR-swizzled)
    alignas(16) uint32_t s_d[128];          //    512 B (total + s_cb2 = 31,232 B <= 32 KiB)
  };
  __shared__ union {
    Lds128 b128;
    Lds64x128 b64;
  } u_lds;
#if defined(__gfx1151__)
  __shared__ PackedIq2 packed;
  static_assert(sizeof(u_lds) + sizeof(packed) <= 32768);
  packed.init(tid);
  auto unpack = [&](uint2 q, float d, int l, uint16_t* dst) {
    packed.unpack(q, d, l, dst);
  };
#else
  __shared__ alignas(16) uint64_t s_cb2[256];

  s_cb2[tid] = hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid];
  auto unpack = [&](uint2 q, float d, int l, uint16_t* dst) {
    dev_decode_w13_iq2xxs_soa_16(q, d, l, s_cb2, dst);
  };
#endif

  const int32_t nb = D >> 8;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t row_in_16 = lane & 15;

  if (cnt <= 64) {
    const int32_t wm = (wave >> 2) * 32;  // 0, 32
    const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

    f32_vec8_t acc_g[2][2];
    f32_vec8_t acc_u[2][2];
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          acc_g[im][in][i] = 0.0f;
          acc_u[im][in][i] = 0.0f;
        }
      }
    }

    const int32_t x_r = tid >> 2;
    const int32_t x_c = (tid & 3) << 3;
    const int32_t x_sc = hip_gemm_moe::hip_kernels::dev_swiz32(x_r, x_c);
    const uint16_t* x_ptr =
        (x_r < cnt)
            ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D))
            : nullptr;

    const int32_t is_up = tid >> 7;
    const int32_t w_r = tid & 127;
    const int32_t gr = tile_n + w_r;
    const bool w_valid = (gr < logical_inter);
    uint16_t (*w_lds)[32] = is_up ? u_lds.b64.sWu : u_lds.b64.sWg;
    const int32_t w_sc0 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 0);
    const int32_t w_sc1 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 8);
    const int32_t w_sc2 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 16);
    const int32_t w_sc3 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 24);

    const int32_t sub_r0 = tid >> 2;      // 0..63 (each thread loads 2 rows: sub_r0 and sub_r0 + 64)
    const int32_t sub_ib = tid & 3;       // 0..3 (coalesced 64B line per row)
    const int32_t gr_sub0 = tile_n + sub_r0;
    const int32_t gr_sub1 = tile_n + sub_r0 + 64;
    const int32_t sub_swz0 = sub_ib ^ (sub_r0 & 3);
    const int32_t sub_swz1 = sub_ib ^ ((sub_r0 + 64) & 3);

    uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
    if (0 < D) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
      if (gr_sub0 < logical_inter) {
        const size_t rb = static_cast<size_t>(gr_sub0) * static_cast<size_t>(nb);
        u_lds.b64.s_sub[sub_r0][sub_swz0] = sub_slab[rb * 8u + static_cast<size_t>(sub_ib)];
      } else {
        u_lds.b64.s_sub[sub_r0][sub_swz0] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (gr_sub1 < logical_inter) {
        const size_t rb = static_cast<size_t>(gr_sub1) * static_cast<size_t>(nb);
        u_lds.b64.s_sub[sub_r0 + 64][sub_swz1] = sub_slab[rb * 8u + static_cast<size_t>(sub_ib)];
      } else {
        u_lds.b64.s_sub[sub_r0 + 64][sub_swz1] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 128) {
        const int32_t gr_d = tile_n + tid;
        u_lds.b64.s_d[tid] =
            (gr_d < logical_inter) ? d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb)] : 0u;
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
    float d_reg = 0.0f;

    const bool do_m0 = (wm < cnt);
    const bool do_m1 = (wm + 16 < cnt);
    uint4 pf_sub0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_sub1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_d = 0u;
#if defined(__gfx1151__)
#pragma unroll 1
#endif
    for (int32_t k0 = 0; k0 < D; k0 += 32) {
      const int32_t ib = (k0 >> 5) & 7;
      if (ib == 0 && w_valid) {
        const uint32_t dp = u_lds.b64.s_d[w_r];
        d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
            static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
      }

      *reinterpret_cast<uint4*>(&u_lds.b64.sX[x_r][x_sc]) = pf_x;
      if (w_valid) {
        const uint4 sub = u_lds.b64.s_sub[w_r][(ib & 3) ^ (w_r & 3)];
        const uint2 qa = is_up ? make_uint2(sub.z, sub.w) : make_uint2(sub.x, sub.y);
        uint16_t tmp16[16];
        unpack(qa, d_reg, 0, tmp16);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc0]) = *reinterpret_cast<const uint4*>(tmp16);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc1]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
        unpack(qa, d_reg, 2, tmp16);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc2]) = *reinterpret_cast<const uint4*>(tmp16);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc3]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      } else {
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc1]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc2]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc3]) = make_uint4(0u, 0u, 0u, 0u);
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();

      const int32_t next_k0 = k0 + 32;
      const bool has_next = (next_k0 < D);
      if (has_next && x_ptr) {
        pf_x = *reinterpret_cast<const uint4*>(x_ptr + next_k0 + x_c);
      }
      // Fetch the next four subblocks while the current four are consumed.
      // Publish only after the last reader has crossed the WG barrier.
      if ((ib & 3) == 0 && k0 + 128 < D) {
        const int32_t nb_next = (k0 + 128) >> 8;
        const int32_t ib_next = ib ^ 4;
        if (gr_sub0 < logical_inter) {
          const size_t rb = static_cast<size_t>(gr_sub0) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
          pf_sub0 = sub_slab[rb * 8u + static_cast<size_t>(ib_next + sub_ib)];
        }
        if (gr_sub1 < logical_inter) {
          const size_t rb = static_cast<size_t>(gr_sub1) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
          pf_sub1 = sub_slab[rb * 8u + static_cast<size_t>(ib_next + sub_ib)];
        }
        if (ib_next == 0 && tid < 128) {
          const int32_t gr_d = tile_n + tid;
          if (gr_d < logical_inter) {
            pf_d = d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next)];
          }
        }
      }

      if (do_m0) {
#pragma unroll
        for (int32_t ks = 0; ks < 32; ks += 16) {
          const bf16_vec16_t fa0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + row_in_16, ks);
          bf16_vec16_t fa1;
          if (do_m1) {
            fa1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + 16 + row_in_16, ks);
          }
          {
            const bf16_vec16_t fg0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sWg, wn + row_in_16, ks);
            const bf16_vec16_t fg1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sWg, wn + 16 + row_in_16, ks);
            acc_g[0][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
            acc_g[0][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
            if (do_m1) {
              acc_g[1][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
              acc_g[1][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
            }
          }
          {
            const bf16_vec16_t fu0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sWu, wn + row_in_16, ks);
            const bf16_vec16_t fu1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sWu, wn + 16 + row_in_16, ks);
            acc_u[0][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
            acc_u[0][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
            if (do_m1) {
              acc_u[1][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
              acc_u[1][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }

      if (has_next && (ib & 3) == 3) {
        u_lds.b64.s_sub[sub_r0][sub_swz0] = pf_sub0;
        u_lds.b64.s_sub[sub_r0 + 64][sub_swz1] = pf_sub1;
        if (ib == 7 && tid < 128) {
          u_lds.b64.s_d[tid] = pf_d;
        }
      }
      if (has_next) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
    if (!do_m0) return;

    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t im = 0; im < 2; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half_off;
            if (gm < cnt) {
              mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                               static_cast<size_t>(logical_inter) +
                           static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                      hip_gemm_moe::situ_f32(acc_g[im][in][i], acc_u[im][in][i], situ_beta, situ_lb));
            }
          }
        }
      }
    }
    return;
  }

  // cnt > 64: 128 x 64
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 32;   // 0, 32

  f32_vec8_t acc_g[2][2];
  f32_vec8_t acc_u[2][2];
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_g[im][in][i] = 0.0f;
        acc_u[im][in][i] = 0.0f;
      }
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const uint16_t* x_ptr0 =
      (x_r0 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* x_ptr1 =
      ((x_r0 + 64) < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(D)) : nullptr;

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t w_c = (tid & 1) << 4;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  uint16_t* w_lds_dst = is_up ? &u_lds.b128.sWu[w_r][w_c] : &u_lds.b128.sWg[w_r][w_c];
  const int32_t l0_const = (w_c >> 3) & 2;

  const int32_t sub_r = tid >> 2;
  const int32_t sub_ib = tid & 3;
  const int32_t gr_sub = tile_n + sub_r;

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    if (gr_sub < logical_inter) {
      const size_t rb = static_cast<size_t>(gr_sub) * static_cast<size_t>(nb);
      u_lds.b128.s_sub[sub_r][sub_ib] = sub_slab[rb * 8u + static_cast<size_t>(sub_ib)];
    } else {
      u_lds.b128.s_sub[sub_r][sub_ib] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64) {
      const int32_t gr_d = tile_n + tid;
      u_lds.b128.s_d[tid] =
          (gr_d < logical_inter) ? d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb)] : 0u;
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();
  float d_reg = 0.0f;

  const bool do_m0 = (wm < cnt);
  const bool do_m1 = (wm + 16 < cnt);
  uint4 pf_sub = make_uint4(0u, 0u, 0u, 0u);
  uint32_t pf_d = 0u;
#if defined(__gfx1151__)
#pragma unroll 1
#endif
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    const int32_t ib = (k0 >> 5) & 7;
    if (ib == 0 && w_valid) {
      const uint32_t dp = u_lds.b128.s_d[w_r];
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
          static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
    }

    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0][x_c]) = pf_x0;
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0 + 64][x_c]) = pf_x1;
    if (w_valid) {
      const uint4 sub = u_lds.b128.s_sub[w_r][ib & 3];
      const uint2 qa = is_up ? make_uint2(sub.z, sub.w) : make_uint2(sub.x, sub.y);
      unpack(qa, d_reg, l0_const, w_lds_dst);
    } else {
      *reinterpret_cast<uint4*>(w_lds_dst) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(w_lds_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t next_k0 = k0 + 32;
    const bool has_next = (next_k0 < D);
    if (has_next) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + next_k0 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + next_k0 + x_c);
    }
    // Fetch the next four subblocks while the current four are consumed.
    // Publish only after the last reader has crossed the WG barrier.
    if ((ib & 3) == 0 && k0 + 128 < D) {
      const int32_t nb_next = (k0 + 128) >> 8;
      const int32_t ib_next = ib ^ 4;
      if (gr_sub < logical_inter) {
        const size_t rb = static_cast<size_t>(gr_sub) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
        pf_sub = sub_slab[rb * 8u + static_cast<size_t>(ib_next + sub_ib)];
      }
      if (ib_next == 0 && tid < 64) {
        const int32_t gr_d = tile_n + tid;
        if (gr_d < logical_inter) {
          pf_d = d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next)];
        }
      }
    }

    if (do_m0) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sX[wm + row_in_16][ks]);
        bf16_vec16_t fa1;
        if (do_m1) {
          fa1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sX[wm + 16 + row_in_16][ks]);
        }
        {
          const bf16_vec16_t fg0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sWg[wn + row_in_16][ks]);
          const bf16_vec16_t fg1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sWg[wn + 16 + row_in_16][ks]);
          acc_g[0][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
          acc_g[0][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
          if (do_m1) {
            acc_g[1][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
            acc_g[1][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
          }
        }
        {
          const bf16_vec16_t fu0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sWu[wn + row_in_16][ks]);
          const bf16_vec16_t fu1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&u_lds.b128.sWu[wn + 16 + row_in_16][ks]);
          acc_u[0][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
          acc_u[0][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
          if (do_m1) {
            acc_u[1][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
            acc_u[1][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
          }
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }

    if (has_next && (ib & 3) == 3) {
      u_lds.b128.s_sub[sub_r][sub_ib] = pf_sub;
      if (ib == 7 && tid < 64) {
        u_lds.b128.s_d[tid] = pf_d;
      }
    }
    if (has_next) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
  if (!do_m0) return;

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][in][i], acc_u[im][in][i], situ_beta, situ_lb));
          }
        }
      }
    }
  }
}

// 4C-2b. Prefill W13 IQ2_XXS SOA WMMA 128x128 BF16 (M >= 2048).
// Doubles N-tile width (64 -> 128) to halve X_bucket L2/MALL reads (36x -> 18x), halve barriers
// per FLOP (32 WMMAs per k0=32 per wave vs 16), cut LDS fragment loads per WMMA by 33% (0.50 vs
// 0.75 frags/WMMA), and unpack all 32 K-elements per row in one thread (1x scale/perm setup).
// LDS = 35,328 B <= 43,690 B (3 full WGs/WGP), exact FP32 WMMA parity against wmma128_bf16.
// Grid: ((logical_inter + 127) / 128, max_tickets, 1), Block: 256.
__global__ void __launch_bounds__(256) k_inkwell_moe_w13_iq2xxs_soa_wmma128x128_bf16(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  struct Lds128x128 {
    alignas(16) uint16_t sX[128][32];     // 8,192 B (XOR-swizzled)
    alignas(16) uint16_t sWg[128][32];    // 8,192 B (XOR-swizzled)
    alignas(16) uint16_t sWu[128][32];    // 8,192 B (XOR-swizzled)
    alignas(16) uint4 s_sub[128][4];      // 8,192 B (XOR-swizzled)
    alignas(16) uint32_t s_d[128];        //   512 B
  };
  alignas(16) __shared__ Lds128x128 s_lds;
#if defined(__gfx1151__)
  __shared__ PackedIq2 packed;
  static_assert(sizeof(s_lds) + sizeof(packed) <= 43690);
  packed.init(tid);
  auto unpack32 = [&](uint2 q, float d, uint16_t* d0, uint16_t* d1, uint16_t* d2, uint16_t* d3) {
    packed.unpack_32_swiz(q, d, d0, d1, d2, d3);
  };
#else
  alignas(16) __shared__ uint64_t s_cb2[256];
  s_cb2[tid] = hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid];
  auto unpack32 = [&](uint2 q, float d, uint16_t* d0, uint16_t* d1, uint16_t* d2, uint16_t* d3) {
    uint16_t tmp16[16];
    dev_decode_w13_iq2xxs_soa_16(q, d, 0, s_cb2, tmp16);
    *reinterpret_cast<uint4*>(d0) = *reinterpret_cast<const uint4*>(tmp16);
    *reinterpret_cast<uint4*>(d1) = *reinterpret_cast<const uint4*>(tmp16 + 8);
    dev_decode_w13_iq2xxs_soa_16(q, d, 2, s_cb2, tmp16);
    *reinterpret_cast<uint4*>(d2) = *reinterpret_cast<const uint4*>(tmp16);
    *reinterpret_cast<uint4*>(d3) = *reinterpret_cast<const uint4*>(tmp16 + 8);
  };
#endif

  const int32_t nb = D >> 8;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t row_in_16 = lane & 15;
  const int32_t wm = (wave >> 2) * 64;  // 0 or 64
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

  f32_vec8_t acc_g[4][2];
  f32_vec8_t acc_u[4][2];
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_g[im][in][i] = 0.0f;
        acc_u[im][in][i] = 0.0f;
      }
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = hip_gemm_moe::hip_kernels::dev_swiz32(x_r0, x_c);
  const int32_t x_row0 = (x_r0 < cnt)
      ? (bucket_tok ? bucket_tok[tk.bucket_start + x_r0] : (tk.bucket_start + x_r0))
      : 0;
  const int32_t x_row1 = ((x_r0 + 64) < cnt)
      ? (bucket_tok ? bucket_tok[tk.bucket_start + x_r0 + 64] : (tk.bucket_start + x_r0 + 64))
      : 0;
  const uint16_t* x_ptr0 =
      (x_r0 < cnt) ? (X_bf16 + static_cast<size_t>(x_row0) * static_cast<size_t>(D) + x_c) : nullptr;
  const uint16_t* x_ptr1 =
      ((x_r0 + 64) < cnt) ? (X_bf16 + static_cast<size_t>(x_row1) * static_cast<size_t>(D) + x_c) : nullptr;

  const int32_t is_up = tid >> 7;
  const int32_t w_r = tid & 127;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  uint16_t (*w_lds)[32] = is_up ? s_lds.sWu : s_lds.sWg;
  const int32_t w_sc0 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 0);
  const int32_t w_sc1 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 8);
  const int32_t w_sc2 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 16);
  const int32_t w_sc3 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 24);

  const int32_t sub_r0 = tid >> 2;
  const int32_t sub_ib = tid & 3;
  const int32_t gr_sub0 = tile_n + sub_r0;
  const int32_t gr_sub1 = tile_n + sub_r0 + 64;
  const int32_t sub_swz0 = sub_ib ^ (sub_r0 & 3);
  const int32_t sub_swz1 = sub_ib ^ ((sub_r0 + 64) & 3);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4;
  uint4 pf_x1 = z4;
  if (0 < D) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1);
    if (gr_sub0 < logical_inter) {
      const size_t rb = static_cast<size_t>(gr_sub0) * static_cast<size_t>(nb);
      s_lds.s_sub[sub_r0][sub_swz0] = sub_slab[rb * 8u + static_cast<size_t>(sub_ib)];
    } else {
      s_lds.s_sub[sub_r0][sub_swz0] = z4;
    }
    if (gr_sub1 < logical_inter) {
      const size_t rb = static_cast<size_t>(gr_sub1) * static_cast<size_t>(nb);
      s_lds.s_sub[sub_r0 + 64][sub_swz1] = sub_slab[rb * 8u + static_cast<size_t>(sub_ib)];
    } else {
      s_lds.s_sub[sub_r0 + 64][sub_swz1] = z4;
    }
    if (tid < 128) {
      const int32_t gr_d = tile_n + tid;
      s_lds.s_d[tid] =
          (gr_d < logical_inter) ? d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb)] : 0u;
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();
  float d_reg = 0.0f;

  uint4 pf_sub0 = z4;
  uint4 pf_sub1 = z4;
  uint32_t pf_d = 0u;
#if defined(__gfx1151__)
#pragma unroll 1
#endif
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    const int32_t ib = (k0 >> 5) & 7;
    if (ib == 0 && w_valid) {
      const uint32_t dp = s_lds.s_d[w_r];
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
          static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
    }

    *reinterpret_cast<uint4*>(&s_lds.sX[x_r0][x_sc]) = pf_x0;
    *reinterpret_cast<uint4*>(&s_lds.sX[x_r0 + 64][x_sc]) = pf_x1;
    if (w_valid) {
      const uint4 sub = s_lds.s_sub[w_r][(ib & 3) ^ (w_r & 3)];
      const uint2 qa = is_up ? make_uint2(sub.z, sub.w) : make_uint2(sub.x, sub.y);
      unpack32(qa, d_reg, &w_lds[w_r][w_sc0], &w_lds[w_r][w_sc1],
               &w_lds[w_r][w_sc2], &w_lds[w_r][w_sc3]);
    } else {
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc0]) = z4;
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc1]) = z4;
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc2]) = z4;
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc3]) = z4;
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t next_k0 = k0 + 32;
    const bool has_next = (next_k0 < D);
    if (has_next) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + next_k0);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + next_k0);
    }
    if ((ib & 3) == 0 && k0 + 128 < D) {
      const int32_t nb_next = (k0 + 128) >> 8;
      const int32_t ib_next = ib ^ 4;
      if (gr_sub0 < logical_inter) {
        const size_t rb =
            static_cast<size_t>(gr_sub0) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
        pf_sub0 = sub_slab[rb * 8u + static_cast<size_t>(ib_next + sub_ib)];
      }
      if (gr_sub1 < logical_inter) {
        const size_t rb =
            static_cast<size_t>(gr_sub1) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
        pf_sub1 = sub_slab[rb * 8u + static_cast<size_t>(ib_next + sub_ib)];
      }
      if (ib_next == 0 && tid < 128) {
        const int32_t gr_d = tile_n + tid;
        if (gr_d < logical_inter) {
          pf_d = d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb) +
                        static_cast<size_t>(nb_next)];
        }
      }
    }

    // 32 WMMAs per wave per k0=32: load fg0,fg1,fu0,fu1 once per ks and reuse across 4 fa rows
    // (0.50 LDS frags/WMMA vs 0.75 in 128x64; #pragma unroll 1 keeps VGPRs spill-free!).
    if (wm < cnt) {
#pragma unroll 1
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fg0 =
          hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(s_lds.sWg, wn + row_in_16, ks);
      const bf16_vec16_t fg1 =
          hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(s_lds.sWg, wn + 16 + row_in_16, ks);
      const bf16_vec16_t fu0 =
          hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(s_lds.sWu, wn + row_in_16, ks);
      const bf16_vec16_t fu1 =
          hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(s_lds.sWu, wn + 16 + row_in_16, ks);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#if defined(__gfx1151__)
        if (wm + im * 16 >= cnt) continue;
#endif
        const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(
            s_lds.sX, wm + im * 16 + row_in_16, ks);
        acc_g[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg0, acc_g[im][0]);
        acc_g[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg1, acc_g[im][1]);
        acc_u[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu0, acc_u[im][0]);
        acc_u[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu1, acc_u[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    }

    if (has_next && (ib & 3) == 3) {
      s_lds.s_sub[sub_r0][sub_swz0] = pf_sub0;
      s_lds.s_sub[sub_r0 + 64][sub_swz1] = pf_sub1;
      if (ib == 7 && tid < 128) {
        s_lds.s_d[tid] = pf_d;
      }
    }
    if (has_next) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }

  if (wm >= cnt) return;
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                             static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][in][i], acc_u[im][in][i], situ_beta, situ_lb));
          }
        }
      }
    }
  }
}

// 4C-3. Prefill W2 IQ2_S SOA WMMA 64x128 BF16 (64 <= M < 512).
// Coalesced 128B (2x 64B cache line) qsg + 64B meta + once-per-superblock d_slab LDS staging
// (total LDS = 30,208 B <= 32 KiB -> 2 WGs/CU, zero register spills, 1.0x cache-line amp!).
// Grid: ((D + 127) / 128, max_tickets, 1), Block: 256.
__global__ void __launch_bounds__(256, 2) k_inkwell_moe_w2_iq2s_soa_wmma64_bf16(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 64) ? tk.count : 64;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;  // 0 or 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  // Total LDS = 256 + 5,120 + 10,240 + 4,096 + 2,048 + 256 + 8,192 = 30,208 B (<= 32 KiB).
  __shared__ int32_t s_tok_slot[64];
  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sW[128][32 + 8];
  __shared__ alignas(16) uint4 s_qsg[32][8];
  __shared__ alignas(16) uint2 s_meta[32][8];
  __shared__ alignas(16) uint2 s_d[32];
  __shared__ alignas(16) uint64_t s_cb2[1024];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  __syncthreads();

  const int32_t nb_stored = stored_dn_inter >> 8;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes);

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const uint16_t* x_ptr =
      (x_r < cnt)
          ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter))
          : nullptr;

  // Coalesced superblock staging: 256 threads = 32 4-row groups x 8 contiguous uint4s (128B = 2 lines/group!).
  const int32_t sub_rg = tid >> 3;           // 0..31
  const int32_t sub_u4 = tid & 7;            // 0..7
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t w_r = tid >> 1;              // 0..127
  const int32_t w_c = (tid & 1) << 4;        // 0 or 16
  const int32_t w_rg_loc = w_r >> 2;         // 0..31
  const int32_t w_sr = w_r & 3;              // 0..3
  const int32_t l_pair = tid & 1;            // 0 or 1
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const int32_t row_in_16 = lane & 15;
  const int32_t l0_const = l_pair << 1;

  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter && x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
  float d_reg = 0.0f;

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    const int32_t b = k0 >> 8;
    const int32_t ib = (k0 >> 5) & 7;
    const int32_t ib_sub = ib & 3;
    if (ib_sub == 0) {
      if (rg_valid) {
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
        const uint4* qsg_u4 = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib) * 32u);
        s_qsg[sub_rg][qsg_st_swiz] = qsg_u4[sub_u4];
        if (ib == 0) {
          const uint2* meta_u2 = reinterpret_cast<const uint2*>(blk320 + 256u);
          s_meta[sub_rg][meta_st_swiz] = meta_u2[sub_u4];
          if (sub_u4 == 0) s_d[sub_rg] = d_slab_u2[rgb];
        }
      } else {
        s_qsg[sub_rg][qsg_st_swiz] = make_uint4(0u, 0u, 0u, 0u);
        if (ib == 0) {
          s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
          if (sub_u4 == 0) s_d[sub_rg] = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
      if (ib == 0 && w_valid) {
        const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
        d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
      }
    }

    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    if (w_valid) {
      const int32_t u4_idx = (ib_sub << 1) | l_pair;
      const uint16_t* q16 = reinterpret_cast<const uint16_t*>(
          &s_qsg[w_rg_loc][u4_idx ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t q0 = static_cast<uint32_t>(q16[w_sr]);
      const uint32_t q1 = static_cast<uint32_t>(q16[4 + w_sr]);
      const uint32_t qw0 = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
                           (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
      const uint16_t* m16 = reinterpret_cast<const uint16_t*>(
          &s_meta[w_rg_loc][ib ^ (w_rg_loc & 7)]);
      const uint32_t qw1 = static_cast<uint32_t>(m16[w_sr]);
      hip_gemm_moe::hip_kernels::dev_decode_iq2s_16_bf16_words(
          qw0, qw1, d_reg, l0_const, s_cb2, &sW[w_r][w_c]);
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < logical_inter && x_ptr) {
      pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
    }

    if (wm < cnt) {
      const bool do_m1 = (wm + 16 < cnt);
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 40, wn, ks, lane);
        const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 40, wn + 16, ks, lane);
        const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], 40, wm, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb0, acc[0][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb1, acc[0][1]);
        if (do_m1) {
          const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], 40, wm + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb0, acc[1][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb1, acc[1][1]);
        }
#else
        const bf16_vec16_t fb0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + row_in_16][ks]);
        const bf16_vec16_t fb1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
        const bf16_vec16_t fa0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[wm + row_in_16][ks]);
        acc[0][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
        acc[0][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
        if (do_m1) {
          const bf16_vec16_t fa1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
          acc[1][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
          acc[1][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < cnt && gn < D) {
          slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                        static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in].v[i]);
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                          static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#endif
}

// 4C-4. Prefill W2 IQ2_S SOA WMMA 128x128 / 64x256 BF16 (M >= 512).
// Coalesced 64B/128B LDS staging for both 64x256 and 128x128 paths with XOR-swizzled sX/sW
// (exact 32,768 B LDS <= 32 KiB -> 2 WGs/CU on gfx1151 & default 48 KiB smem on sm_86, 0 spill!).
// Grid: ((D + 127) / 128, max_tickets, 1), Block: 256.
__global__ void __launch_bounds__(256) k_inkwell_moe_w2_iq2s_soa_wmma128_bf16(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;
  if (cnt <= 64 && (static_cast<int32_t>(blockIdx.x) & 1) != 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Union max = 24,576 B + s_cb2 (8,192 B) = exact 32,768 B (32.0 KiB!).
  // Epilogue reuses dead sX for s_tok_slot[64/128].
  struct Lds128 {
    alignas(16) uint16_t sX[128][32];
    alignas(16) uint16_t sW[128][32];
    alignas(16) uint4 s_qsg[32][8];
    alignas(16) uint2 s_meta[32][8];
    alignas(16) uint2 s_d[32];
  };
  struct Lds64x256 {
    alignas(16) uint16_t sX[64][32];
    alignas(16) uint16_t sW[256][32];
    alignas(16) uint4 s_stage[64][4];
  };
  __shared__ union {
    Lds128 b128;
    Lds64x256 b64;
  } u_lds;
#if defined(__gfx1151__)
  __shared__ alignas(16) uint2 s_cb2[1024];
  for (int i = tid; i < 1024; i += 256) s_cb2[i] = PackedIq2::indices(iq2s_cb[i]);
#else
  __shared__ alignas(16) uint64_t s_cb2[1024];

  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
#endif
  auto unpack_down = [&](uint32_t q, uint32_t aux, float d, int l, uint16_t* dst) {
#if defined(__gfx1151__)
    PackedIq2::down(q, aux, d, l, s_cb2, dst);
#else
    hip_gemm_moe::hip_kernels::dev_decode_iq2s_16_bf16_words(q, aux, d, l, s_cb2, dst);
#endif
  };
  __syncthreads();

  const int32_t nb_stored = stored_dn_inter >> 8;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint16_t* d_slab = reinterpret_cast<const uint16_t*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes);
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(d_slab);
  const int32_t row_in_16 = lane & 15;

  if (cnt <= 64) {
    const int32_t wm = (wave >> 2) * 32;  // 0, 32
    const int32_t wn = (wave & 3) * 64;   // 0, 64, 128, 192
    const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

    f32_vec8_t acc[2][4]{};
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
      }
    }

    const int32_t x_r = tid >> 2;
    const int32_t x_c = (tid & 3) << 3;
    const int32_t x_sc = hip_gemm_moe::hip_kernels::dev_swiz32(x_r, x_c);
    const uint16_t* x_ptr =
        (x_r < cnt)
            ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter))
            : nullptr;

    // Coalesced 64B staging: 256 threads = 64 4-row groups x 4 contiguous uint4s (1 exact 64B line/group!).
    const int32_t sub_rg = tid >> 2;         // 0..63
    const int32_t sub_u4 = tid & 3;          // 0..3
    const int32_t rg_glob = (tile_n >> 2) + sub_rg;
    const bool rg_valid = ((rg_glob << 2) < D);
    const int32_t st_swiz = sub_u4 ^ (sub_rg & 3);

    const int32_t w_r = tid;                 // 0..255
    const int32_t w_rg_loc = w_r >> 2;       // 0..63
    const int32_t w_sr = w_r & 3;            // 0..3
    const int32_t gr = tile_n + w_r;
    const bool w_valid = (gr < D);
    const int32_t w_sc0 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 0);
    const int32_t w_sc1 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 8);
    const int32_t w_sc2 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 16);
    const int32_t w_sc3 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, 24);

    uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
    if (0 < logical_inter && x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
    float d_reg = 0.0f;
    uint32_t meta_reg0 = 0u, meta_reg1 = 0u, meta_reg2 = 0u, meta_reg3 = 0u;

    const bool do_m0 = (wm < cnt);
    const bool do_m1 = (wm + 16 < cnt);
    for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
      const int32_t b = k0 >> 8;
      const int32_t ib = (k0 >> 5) & 7;
      if (ib == 0) {
        if (rg_valid) {
          const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
          const uint4* meta_u4 = reinterpret_cast<const uint4*>(
              exp_ptr + rgb * kIq2SW2SoaGrp320Bytes + 256u);
          u_lds.b64.s_stage[sub_rg][st_swiz] = meta_u4[sub_u4];
        } else {
          u_lds.b64.s_stage[sub_rg][st_swiz] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_valid) {
          const size_t w_rgb =
              static_cast<size_t>((tile_n >> 2) + w_rg_loc) * static_cast<size_t>(nb_stored) +
              static_cast<size_t>(b);
          d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
              d_slab[w_rgb * 4u + static_cast<size_t>(w_sr)]);
        }
        __syncthreads();
        if (w_valid) {
          const uint16_t* m0 = reinterpret_cast<const uint16_t*>(&u_lds.b64.s_stage[w_rg_loc][0 ^ (w_rg_loc & 3)]);
          const uint16_t* m1 = reinterpret_cast<const uint16_t*>(&u_lds.b64.s_stage[w_rg_loc][1 ^ (w_rg_loc & 3)]);
          const uint16_t* m2 = reinterpret_cast<const uint16_t*>(&u_lds.b64.s_stage[w_rg_loc][2 ^ (w_rg_loc & 3)]);
          const uint16_t* m3 = reinterpret_cast<const uint16_t*>(&u_lds.b64.s_stage[w_rg_loc][3 ^ (w_rg_loc & 3)]);
          meta_reg0 = static_cast<uint32_t>(m0[w_sr]) | (static_cast<uint32_t>(m0[4 + w_sr]) << 16u);
          meta_reg1 = static_cast<uint32_t>(m1[w_sr]) | (static_cast<uint32_t>(m1[4 + w_sr]) << 16u);
          meta_reg2 = static_cast<uint32_t>(m2[w_sr]) | (static_cast<uint32_t>(m2[4 + w_sr]) << 16u);
          meta_reg3 = static_cast<uint32_t>(m3[w_sr]) | (static_cast<uint32_t>(m3[4 + w_sr]) << 16u);
        }
        __syncthreads();
      }
      if ((ib & 1) == 0) {
        if (rg_valid) {
          const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
          const uint4* qsg_u4 = reinterpret_cast<const uint4*>(
              exp_ptr + rgb * kIq2SW2SoaGrp320Bytes + static_cast<size_t>(ib) * 32u);
          u_lds.b64.s_stage[sub_rg][st_swiz] = qsg_u4[sub_u4];
        } else {
          u_lds.b64.s_stage[sub_rg][st_swiz] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
      }

      *reinterpret_cast<uint4*>(&u_lds.b64.sX[x_r][x_sc]) = pf_x;
      if (w_valid) {
        const int32_t u4_lo = ((ib & 1) << 1);
        const uint16_t* qlo = reinterpret_cast<const uint16_t*>(
            &u_lds.b64.s_stage[w_rg_loc][u4_lo ^ (w_rg_loc & 3)]);
        const uint16_t* qhi = reinterpret_cast<const uint16_t*>(
            &u_lds.b64.s_stage[w_rg_loc][(u4_lo | 1) ^ (w_rg_loc & 3)]);
        const uint32_t q0 = static_cast<uint32_t>(qlo[w_sr]);
        const uint32_t q1 = static_cast<uint32_t>(qlo[4 + w_sr]);
        const uint32_t q2 = static_cast<uint32_t>(qhi[w_sr]);
        const uint32_t q3 = static_cast<uint32_t>(qhi[4 + w_sr]);
        const uint32_t qw0_lo = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
                                (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
        const uint32_t qw0_hi = ((q2 & 0xffu) | ((q3 & 0xffu) << 8u)) |
                                (((q2 >> 8u) | ((q3 >> 8u) << 8u)) << 16u);
        const int32_t mj = ib >> 1;
        const uint32_t mp =
            (mj == 0) ? meta_reg0 : ((mj == 1) ? meta_reg1 : ((mj == 2) ? meta_reg2 : meta_reg3));
        const uint32_t qw1 = (ib & 1) ? (mp >> 16u) : (mp & 0xffffu);
        uint16_t tmp16[16];
        unpack_down(qw0_lo, qw1, d_reg, 0, tmp16);
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc0]) = *reinterpret_cast<const uint4*>(tmp16);
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc1]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
        unpack_down(qw0_hi, qw1, d_reg, 2, tmp16);
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc2]) = *reinterpret_cast<const uint4*>(tmp16);
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc3]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc0]) = z;
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc1]) = z;
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc2]) = z;
        *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc3]) = z;
      }
      __syncthreads();

      if (k0 + 32 < logical_inter && x_ptr) {
        pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
      }

      if (do_m0) {
#pragma unroll
        for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
          const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz32(u_lds.b64.sX, wm, ks, lane);
#pragma unroll
          for (int32_t in = 0; in < 4; ++in) {
            const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz32(u_lds.b64.sW, wn + in * 16, ks, lane);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb, acc[0][in]);
          }
          if (do_m1) {
            const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_swiz32(u_lds.b64.sX, wm + 16, ks, lane);
#pragma unroll
            for (int32_t in = 0; in < 4; ++in) {
              const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz32(u_lds.b64.sW, wn + in * 16, ks, lane);
              kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb, acc[1][in]);
            }
          }
#else
          const bf16_vec16_t fa0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + row_in_16, ks);
#pragma unroll
          for (int32_t in = 0; in < 4; ++in) {
            const bf16_vec16_t fb = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sW, wn + in * 16 + row_in_16, ks);
            acc[0][in] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa0, fb, acc[0][in]);
          }
          if (do_m1) {
            const bf16_vec16_t fa1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + 16 + row_in_16, ks);
#pragma unroll
            for (int32_t in = 0; in < 4; ++in) {
              const bf16_vec16_t fb = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b64.sW, wn + in * 16 + row_in_16, ks);
              acc[1][in] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa1, fb, acc[1][in]);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
#endif
        }
      }
      __syncthreads();
    }

    int32_t* s_tok_slot = reinterpret_cast<int32_t*>(&u_lds.b64.sX[0][0]);
    if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
    __syncthreads();
    if (!do_m0) return;

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          if (gm < cnt && gn < D) {
            slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                          static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in].v[i]);
          }
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 2; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half_off;
            if (gm < cnt) {
              slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                            static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
#endif
    return;
  }

  // cnt > 64: 128 x 128
  const int32_t wm = (wave >> 2) * 64;  // 0 or 64
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = hip_gemm_moe::hip_kernels::dev_swiz32(x_r0, x_c);
  const uint16_t* x_ptr0 =
      mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(logical_inter);
  const uint16_t* x_ptr1 =
      ((x_r0 + 64) < cnt)
          ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(logical_inter))
          : nullptr;

  // Coalesced 128B (2x 64B line) superblock staging: 256 threads = 32 4-row groups x 8 contiguous uint4s.
  const int32_t sub_rg = tid >> 3;           // 0..31
  const int32_t sub_u4 = tid & 7;            // 0..7
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t w_r = tid >> 1;              // 0..127
  const int32_t w_c = (tid & 1) << 4;        // 0 or 16
  const int32_t w_rg_loc = w_r >> 2;         // 0..31
  const int32_t w_sr = w_r & 3;              // 0..3
  const int32_t l_pair = tid & 1;            // 0 or 1
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const int32_t l0_const = l_pair << 1;
  const int32_t w_sc0 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, w_c);
  const int32_t w_sc1 = hip_gemm_moe::hip_kernels::dev_swiz32(w_r, w_c + 8);

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter) {
    pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
  }
  float d_reg = 0.0f;

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    const int32_t b = k0 >> 8;
    const int32_t ib = (k0 >> 5) & 7;
    const int32_t ib_sub = ib & 3;
    if (ib_sub == 0) {
      if (rg_valid) {
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
        const uint4* qsg_u4 = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib) * 32u);
        u_lds.b128.s_qsg[sub_rg][qsg_st_swiz] = qsg_u4[sub_u4];
        if (ib == 0) {
          const uint2* meta_u2 = reinterpret_cast<const uint2*>(blk320 + 256u);
          u_lds.b128.s_meta[sub_rg][meta_st_swiz] = meta_u2[sub_u4];
          if (sub_u4 == 0) u_lds.b128.s_d[sub_rg] = d_slab_u2[rgb];
        }
      } else {
        u_lds.b128.s_qsg[sub_rg][qsg_st_swiz] = make_uint4(0u, 0u, 0u, 0u);
        if (ib == 0) {
          u_lds.b128.s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
          if (sub_u4 == 0) u_lds.b128.s_d[sub_rg] = make_uint2(0u, 0u);
        }
      }
      __syncthreads();
      if (ib == 0 && w_valid) {
        const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&u_lds.b128.s_d[w_rg_loc]);
        d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
      }
    }

    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0][x_sc]) = pf_x0;
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0 + 64][x_sc]) = pf_x1;
    if (w_valid) {
      const int32_t u4_idx = (ib_sub << 1) | l_pair;
      const uint16_t* q16 = reinterpret_cast<const uint16_t*>(
          &u_lds.b128.s_qsg[w_rg_loc][u4_idx ^ ((w_rg_loc & 3) << 1)]);
      const uint32_t q0 = static_cast<uint32_t>(q16[w_sr]);
      const uint32_t q1 = static_cast<uint32_t>(q16[4 + w_sr]);
      const uint32_t qw0 = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
                           (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
      const uint16_t* m16 = reinterpret_cast<const uint16_t*>(
          &u_lds.b128.s_meta[w_rg_loc][ib ^ (w_rg_loc & 7)]);
      const uint32_t qw1 = static_cast<uint32_t>(m16[w_sr]);
      uint16_t tmp16[16];
      unpack_down(qw0, qw1, d_reg, l0_const, tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b128.sW[w_r][w_sc0]) = *reinterpret_cast<const uint4*>(tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b128.sW[w_r][w_sc1]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&u_lds.b128.sW[w_r][w_sc0]) = z;
      *reinterpret_cast<uint4*>(&u_lds.b128.sW[w_r][w_sc1]) = z;
    }
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
    }

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(u_lds.b128.sW, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(u_lds.b128.sW, wn + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(u_lds.b128.sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
#else
      const bf16_vec16_t fb0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b128.sW, wn + row_in_16, ks);
      const bf16_vec16_t fb1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b128.sW, wn + 16 + row_in_16, ks);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#if defined(__gfx1151__)
        // No row of this fragment is live. Skip the matrix work only;
        // the wave still participates in tile loading and WG barriers.
        if (wm + im * 16 >= cnt) continue;
#endif
        const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16_swiz32(u_lds.b128.sX, wm + im * 16 + row_in_16, ks);
        acc[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
        acc[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  int32_t* s_tok_slot = reinterpret_cast<int32_t*>(&u_lds.b128.sX[0][0]);
  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  __syncthreads();

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < cnt && gn < D) {
          slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                        static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in].v[i]);
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) +
                          static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#endif
}

// 4C-5. Direct E8-Lattice 128x64 INT4 WMMA Prefill W13 IQ2_XXS SoA (kBk=128, M >= 2048).
// 64 Gate + 64 Up = 128 weight rows/WG -> ~145 VGPRs (2 waves/SIMD = 2x occupancy!), 2 threads/row
// weight decode, 1-cycle s_qlut[256] E8 sub-scale lookup (zero divisions!), software-pipelined X_i4
// + sub_slab prefetch overlapped with WMMA (only 2 barriers per 128 K-elems = 72 barriers total!),
// single sX read for Gate+Up, and direct register->BF16 SiTU epilogue (zero epilogue barriers!).
// Grid: ((logical_inter + 63) / 64, max_tickets, 1), Block: 256.
__global__ void __launch_bounds__(256, 2) k_inkwell_moe_w13_iq2xxs_soa_tq4_i4_wmma128x128(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if defined(__gfx1151__)
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Separate __shared__ arrays: 23,808 B total (fits 4 WGs/WGP!).
  alignas(16) __shared__ uint4 sX[128][4];        // 8,192 B (XOR-swizzled)
  alignas(16) __shared__ uint4 sWg[64][4];        // 4,096 B (XOR-swizzled)
  alignas(16) __shared__ uint4 sWu[64][4];        // 4,096 B (XOR-swizzled)
  alignas(16) __shared__ float sSx[128];          //   512 B
  alignas(16) __shared__ float sSwg[64];          //   256 B
  alignas(16) __shared__ float sSwu[64];          //   256 B
  alignas(16) __shared__ uint4 s_sub[64][4];      // 4,096 B (written from pf_sub after WMMA!)
  alignas(16) __shared__ uint32_t s_d[64];        //   256 B
  alignas(16) __shared__ uint32_t s_cb4[256];     // 1,024 B ({8,25,43} -> {1,3,5} nibbles)
  alignas(16) __shared__ uint32_t s_smask1[128];  //   512 B (7-bit sign -> 8 x 1-bit/nibble)
  alignas(16) __shared__ uint16_t s_qlut[256];    //   512 B ((max_ls<<4)|ls -> q0|(q1<<4)|(q2<<8))

  s_cb4[tid] = tq_kv::dev_e8_u64_to_i4_nibbles(hip_gemm_moe::hip_kernels::kDevIq2XxsGrid[tid]);
  if (tid < 128) {
    s_smask1[tid] = tq_kv::dev_sign8_to_nmask1(hip_gemm_moe::hip_kernels::dev_iq2xs_sign8(tid));
  }
  {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls) ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls))) : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint4* sub_slab = reinterpret_cast<const uint4*>(exp_ptr);
  const uint32_t* d_slab = reinterpret_cast<const uint32_t*>(
      exp_ptr + static_cast<size_t>(logical_inter) * static_cast<size_t>(nb) *
                    kIq2XxsW13SoaSubBytesPerBlk);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;   // 0 or 64
  const int32_t wn = (wave & 3) * 16;    // 0, 16, 32, 48 (1 col-tile/wave -> 64 acc VGPRs!)
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc_g[4]{};
  f32_vec8_t acc_u[4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[im][i] = 0.0f;
      acc_u[im][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const int32_t tok0 = (xr0 < cnt) ? bucket_tok[tk.bucket_start + xr0] : -1;
  const int32_t tok1 = (xr0 + 64 < cnt) ? bucket_tok[tk.bucket_start + xr0 + 64] : -1;
  const int32_t tok_s = (tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid >> 1) & 63;
  const int32_t w_half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);

  const int32_t gr_sub = tile_n + xr0;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // Software-pipelined initial loads for b = 0.
  uint4 pf_x0 = z4, pf_x1 = z4, pf_sub = z4;
  float pf_sx = 0.0f;
  uint32_t pf_d = 0u;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s >= 0) pf_sx = Sx[static_cast<size_t>(tok_s) * static_cast<size_t>(nblk)];
    if (gr_sub < logical_inter) {
      pf_sub = sub_slab[static_cast<size_t>(gr_sub) * static_cast<size_t>(nb) * 8u + static_cast<size_t>(xc4)];
    }
    if (tid < 64) {
      const int32_t gr_d = tile_n + tid;
      if (gr_d < logical_inter) pf_d = d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb)];
    }
    s_sub[xr0][x_swz] = pf_sub;
    if (tid < 64) s_d[tid] = pf_d;
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    if ((b & 1) == 0 && w_valid) {
      const uint32_t dp = s_d[w_r];
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(
          static_cast<uint16_t>(is_up ? (dp >> 16u) : (dp & 0xffffu)));
    }

    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + 64][x_swz] = pf_x1;
    if (tid < 128) sSx[tid] = pf_sx;

    // 2 threads/row decode 64 weights each using 1-cycle s_qlut (zero float divisions!).
    if (w_valid) {
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint4 sub = s_sub[w_r][s ^ (w_r & 3)];
        const uint32_t ls = (is_up ? sub.w : sub.y) >> 28u;
        if (ls > max_ls) max_ls = ls;
      }
      if (w_half == 0) {
        const float sw128 = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
      const uint32_t lut_row = max_ls << 4u;
#pragma unroll
      for (int32_t hs = 0; hs < 2; ++hs) {
        const int32_t s = (w_half << 1) + hs;
        const int32_t w_swz = s ^ (w_r & 3);
        const uint4 sub = s_sub[w_r][w_swz];
        const uint32_t qx = is_up ? sub.z : sub.x;
        const uint32_t qy = is_up ? sub.w : sub.y;
        const uint32_t ql = static_cast<uint32_t>(s_qlut[lut_row | (qy >> 28u)]);
        const uint32_t q0 = ql & 15u;
        const uint32_t q1 = (ql >> 4u) & 15u;
        const uint32_t q2 = ql >> 8u;
        const uint32_t w0 = tq_kv::dev_e8_scale_sign_i4(s_cb4[qx & 255u], s_smask1[qy & 127u], q0, q1, q2);
        const uint32_t w1 = tq_kv::dev_e8_scale_sign_i4(s_cb4[(qx >> 8u) & 255u], s_smask1[(qy >> 7u) & 127u], q0, q1, q2);
        const uint32_t w2 = tq_kv::dev_e8_scale_sign_i4(s_cb4[(qx >> 16u) & 255u], s_smask1[(qy >> 14u) & 127u], q0, q1, q2);
        const uint32_t w3 = tq_kv::dev_e8_scale_sign_i4(s_cb4[qx >> 24u], s_smask1[(qy >> 21u) & 127u], q0, q1, q2);
        if (is_up) sWu[w_r][w_swz] = make_uint4(w0, w1, w2, w3);
        else sWg[w_r][w_swz] = make_uint4(w0, w1, w2, w3);
      }
    } else {
      if (w_half == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      const int32_t s0 = ((w_half << 1) + 0) ^ (w_r & 3);
      const int32_t s1 = ((w_half << 1) + 1) ^ (w_r & 3);
      if (is_up) { sWu[w_r][s0] = z4; sWu[w_r][s1] = z4; }
      else { sWg[w_r][s0] = z4; sWg[w_r][s1] = z4; }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    // Issue b+1 global prefetches into registers BEFORE WMMA so memory latency hides behind WMMA!
    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s >= 0) pf_sx = Sx[static_cast<size_t>(tok_s) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      const int32_t nb_next = nb_b >> 1;
      const int32_t ib_base = (nb_b & 1) << 2;
      if (gr_sub < logical_inter) {
        const size_t rb = static_cast<size_t>(gr_sub) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next);
        pf_sub = sub_slab[rb * 8u + static_cast<size_t>(ib_base + xc4)];
      }
      if (ib_base == 0 && tid < 64) {
        const int32_t gr_d = tile_n + tid;
        if (gr_d < logical_inter) {
          pf_d = d_slab[static_cast<size_t>(gr_d) * static_cast<size_t>(nb) + static_cast<size_t>(nb_next)];
        }
      }
    }

    if (wm < cnt) {
      const float swg = sSwg[wn + col16];
      const float swu = sSwu[wn + col16];
      const int32_t rb = wn + row16;

      auto do_im = [&](int32_t im, f32_vec8_t& cg, f32_vec8_t& cu) __attribute__((always_inline)) {
        if (wm + im * 16 >= cnt) return;
        i32_vec8_t tg = {}, tu = {};
        const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
          const int32_t sq = q ^ sw_r;
          const uint4 aq = sX[ra][sq];
          const uint4 bg = sWg[rb][sq];
          const uint4 bu = sWu[rb][sq];
          const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
          const i32_vec2_t fg0 = {static_cast<int32_t>(bg.x), static_cast<int32_t>(bg.y)};
          const i32_vec2_t fu0 = {static_cast<int32_t>(bu.x), static_cast<int32_t>(bu.y)};
          tg = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fg0, tg, false);
          tu = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fu0, tu, false);
          const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
          const i32_vec2_t fg1 = {static_cast<int32_t>(bg.z), static_cast<int32_t>(bg.w)};
          const i32_vec2_t fu1 = {static_cast<int32_t>(bu.z), static_cast<int32_t>(bu.w)};
          tg = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fg1, tg, false);
          tu = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fu1, tu, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx = sSx[wm + im * 16 + i * 2 + half];
          cg[i] = fmaf(sx * swg, static_cast<float>(tg[i]), cg[i]);
          cu[i] = fmaf(sx * swu, static_cast<float>(tu[i]), cu[i]);
        }
      };
      do_im(0, acc_g[0], acc_u[0]);
      do_im(1, acc_g[1], acc_u[1]);
      do_im(2, acc_g[2], acc_u[2]);
      do_im(3, acc_g[3], acc_u[3]);
    }

    // Store next s_sub/s_d BEFORE the end-of-loop barrier! s_sub is already consumed before barrier 1.
    if (nb_b < nblk) {
      s_sub[xr0][x_swz] = pf_sub;
      if ((nb_b & 1) == 0 && tid < 64) s_d[tid] = pf_d;
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  // Direct register -> BF16 SiTU epilogue (ZERO LDS, ZERO epilogue barriers!).
  if (wm >= cnt) return;
  const int32_t gn = tile_n + wn + col16;
  if (gn < logical_inter) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
      if (wm + im * 16 >= cnt) continue;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + i * 2 + half;
        if (tm < cnt) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][i], acc_u[im][i], situ_beta, situ_lb));
        }
      }
    }
  }
#else
  (void)gu_soa_base; (void)gu_expert_stride; (void)X_i4_128; (void)tickets; (void)bucket_tok;
  (void)mid_out_bf16; (void)M_tokens; (void)D; (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

// 4C-6. Direct E8-Lattice blk128 INT4 WMMA Prefill W2 IQ2_S SoA (kBm=128 or 256, kBk=128).
// kBm=256 runs two 128-row sub-tiles per decoded sW tile in LDS (2x less weight DRAM + IQ2_S decode ALU!).
// Grid: ((D + 127) / 128, max_tickets, 1), Block: 256.
template <int32_t kBm>
__device__ __forceinline__ void inkwell_moe_w2_iq2s_soa_tq4_i4_wmma_impl(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if defined(__gfx1151__)
  static_assert(kBm == 128 || kBm == 256);
  constexpr int32_t kThreads = (kBm == 256) ? 512 : 256;
  constexpr int32_t kHalfM = kBm / 2;
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < kBm) ? tk.count : kBm;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  alignas(16) __shared__ uint4 sX[kBm][4];
  alignas(16) __shared__ uint4 sW[128][4];
  alignas(16) __shared__ float sSx[kBm];
  alignas(16) __shared__ float sSw[128];
  alignas(16) __shared__ uint4 s_qsg[32][8];
  alignas(16) __shared__ uint2 s_meta[32][8];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb4[1024];
  alignas(16) __shared__ uint16_t s_nmask1[16];
  alignas(16) __shared__ uint16_t s_qlut[256];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += kThreads) {
    s_cb4[i] = tq_kv::dev_e8_u64_to_i4_nibbles(iq2s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  if (tid < 256) {
    const uint32_t ls = static_cast<uint32_t>(tid & 15);
    const uint32_t mls = static_cast<uint32_t>(tid >> 4);
    const float r = (ls <= mls) ? ((0.5f + static_cast<float>(ls)) / (0.5f + static_cast<float>(mls))) : 1.0f;
    uint32_t q0, q1, q2;
    tq_kv::dev_e8_qlevels(r, q0, q1, q2);
    s_qlut[tid] = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u));
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint16_t* d_slab = reinterpret_cast<const uint16_t*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq2SW2SoaBlk80Bytes);
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(d_slab);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(mid_in_i4_128);
  const float* Sx = reinterpret_cast<const float*>(
      mid_in_i4_128 + tq_kv::tq4_fwht128_q_bytes(total_slots, logical_inter));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t xr0 = tid >> 2;
  const int32_t xc4 = tid & 3;
  const int32_t x_swz = xc4 ^ (xr0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const bool stage_thread = (kThreads == 256) || (tid < 256);
  const int32_t tid256 = tid & 255;
  const int32_t sub_rg = tid256 >> 3;
  const int32_t sub_u4 = tid256 & 7;
  const int32_t rg_glob = (tile_n >> 2) + sub_rg;
  const bool rg_valid = stage_thread && ((rg_glob << 2) < D);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  const int32_t w_r = (kThreads == 512) ? (tid >> 2) : (tid >> 1);
  const int32_t w_sub = (kThreads == 512) ? (tid & 3) : (tid & 1);
  const int32_t w_rg_loc = w_r >> 2;
  const int32_t w_sr = w_r & 3;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + static_cast<size_t>(xc4)];
    if (xr0 + kHalfM < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + kHalfM) * stride_u4 + static_cast<size_t>(xc4)];
    if (tid < kBm && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk)];
    if (stage_thread) {
      if (rg_valid) {
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
        s_qsg[sub_rg][qsg_st_swiz] = reinterpret_cast<const uint4*>(blk320)[sub_u4];
        s_meta[sub_rg][meta_st_swiz] = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
        if (sub_u4 == 0) s_d[sub_rg] = d_slab_u2[rgb];
      } else {
        s_qsg[sub_rg][qsg_st_swiz] = z4;
        s_meta[sub_rg][meta_st_swiz] = make_uint2(0u, 0u);
        if (sub_u4 == 0) s_d[sub_rg] = make_uint2(0u, 0u);
      }
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t ib_base = (b & 1) << 2;
    if (ib_base == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + kHalfM][x_swz] = pf_x1;
    if (tid < kBm) sSx[tid] = pf_sx;

    if (w_valid) {
      uint32_t qw_a = 0u, qw_b = 0u;
      uint32_t max_ls = 0u;
#pragma unroll
      for (int32_t s = 0; s < 4; ++s) {
        const uint16_t* m16 = reinterpret_cast<const uint16_t*>(&s_meta[w_rg_loc][(ib_base + s) ^ (w_rg_loc & 7)]);
        const uint32_t qws = static_cast<uint32_t>(m16[w_sr]);
        if constexpr (kThreads == 512) {
          if (s == w_sub) qw_a = qws;
        } else {
          if (s == (w_sub << 1)) qw_a = qws;
          if (s == ((w_sub << 1) | 1)) qw_b = qws;
        }
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t ls0 = sc & 0x0fu;
        const uint32_t ls1 = sc >> 4u;
        if (ls0 > max_ls) max_ls = ls0;
        if (ls1 > max_ls) max_ls = ls1;
      }
      if (w_sub == 0) sSw[w_r] = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
      const uint32_t lut_row = max_ls << 4u;

      auto dec8 = [&](uint32_t idx, uint32_t sg, uint32_t ql) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg & 15u]) |
                             (static_cast<uint32_t>(s_nmask1[sg >> 4u]) << 16u);
        return tq_kv::dev_e8_scale_sign_i4(s_cb4[idx], sm1, ql & 15u, (ql >> 4u) & 15u, ql >> 8u);
      };
      auto emit_sub = [&](int32_t s, uint32_t qws) __attribute__((always_inline)) {
        const uint32_t qh = qws & 0xffu;
        const uint32_t sc = (qws >> 8u) & 0xffu;
        const uint32_t qla = static_cast<uint32_t>(s_qlut[lut_row | (sc & 0x0fu)]);
        const uint32_t qlb = static_cast<uint32_t>(s_qlut[lut_row | (sc >> 4u)]);
        const int32_t u4_0 = (s << 1);
        const uint16_t* q16_0 = reinterpret_cast<const uint16_t*>(
            &s_qsg[w_rg_loc][u4_0 ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p0a = static_cast<uint32_t>(q16_0[w_sr]);
        const uint32_t p0b = static_cast<uint32_t>(q16_0[4 + w_sr]);
        const uint32_t w0 = dec8((p0a & 0xffu) | ((qh << 8u) & 0x300u), p0a >> 8u, qla);
        const uint32_t w1 = dec8((p0b & 0xffu) | ((qh << 6u) & 0x300u), p0b >> 8u, qla);
        const uint16_t* q16_1 = reinterpret_cast<const uint16_t*>(
            &s_qsg[w_rg_loc][(u4_0 | 1) ^ ((w_rg_loc & 3) << 1)]);
        const uint32_t p1a = static_cast<uint32_t>(q16_1[w_sr]);
        const uint32_t p1b = static_cast<uint32_t>(q16_1[4 + w_sr]);
        const uint32_t w2 = dec8((p1a & 0xffu) | ((qh << 4u) & 0x300u), p1a >> 8u, qlb);
        const uint32_t w3 = dec8((p1b & 0xffu) | ((qh << 2u) & 0x300u), p1b >> 8u, qlb);
        sW[w_r][s ^ (w_r & 3)] = make_uint4(w0, w1, w2, w3);
      };
      if constexpr (kThreads == 512) {
        emit_sub(w_sub, qw_a);
      } else {
        emit_sub(w_sub << 1, qw_a);
        emit_sub((w_sub << 1) | 1, qw_b);
      }
    } else {
      if (w_sub == 0) sSw[w_r] = 0.0f;
      if constexpr (kThreads == 512) {
        sW[w_r][w_sub ^ (w_r & 3)] = z4;
      } else {
        sW[w_r][((w_sub << 1) + 0) ^ (w_r & 3)] = z4;
        sW[w_r][((w_sub << 1) + 1) ^ (w_r & 3)] = z4;
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + kHalfM < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + kHalfM) * stride_u4 + b_off];
      if (tid < kBm && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW2SoaGrp320Bytes;
        pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) pf_d = d_slab_u2[rgb];
        }
      }
    }

    if (wm < cnt) {
      const float sw0 = sSw[wn + col16];
      const float sw1 = sSw[wn + 16 + col16];
      const int32_t rb0 = wn + row16;

      auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1) __attribute__((always_inline)) {
        if (wm + im * 16 >= cnt) return;
        i32_vec8_t t0 = {}, t1 = {};
        const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
          const int32_t sq = q ^ sw_r;
          const uint4 aq = sX[ra][sq];
          const uint4 b0q = sW[rb0][sq];
          const uint4 b1q = sW[rb0 + 16][sq];
          const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
          const i32_vec2_t fb0 = {static_cast<int32_t>(b0q.x), static_cast<int32_t>(b0q.y)};
          const i32_vec2_t fb1 = {static_cast<int32_t>(b1q.x), static_cast<int32_t>(b1q.y)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb0, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb1, t1, false);
          const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
          const i32_vec2_t fb0h = {static_cast<int32_t>(b0q.z), static_cast<int32_t>(b0q.w)};
          const i32_vec2_t fb1h = {static_cast<int32_t>(b1q.z), static_cast<int32_t>(b1q.w)};
          t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb0h, t0, false);
          t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb1h, t1, false);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const float sx = sSx[wm + im * 16 + i * 2 + half];
          c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
          c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
        }
      };
      do_im(0, acc[0][0], acc[0][1]);
      do_im(1, acc[1][0], acc[1][1]);
      do_im(2, acc[2][0], acc[2][1]);
      do_im(3, acc[3][0], acc[3][1]);
    }

    if (nb_b < nblk) {
      if (stage_thread) {
        s_qsg[sub_rg][qsg_st_swiz] = pf_qsg;
        if ((nb_b & 1) == 0) {
          s_meta[sub_rg][meta_st_swiz] = pf_meta;
          if (sub_u4 == 0) s_d[sub_rg] = pf_d;
        }
      }
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }
  }

  if (wm < cnt) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col16;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half;
            if (gm < cnt) {
              const int32_t slot = bucket_slot[tk.bucket_start + gm];
              slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) + static_cast<size_t>(gn)] =
                  hip_gemm_moe::hip_kernels::dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
  }
#else
  (void)dn_soa_base; (void)dn_expert_stride; (void)mid_in_i4_128; (void)tickets; (void)bucket_slot;
  (void)iq2s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

__global__ void __launch_bounds__(256) k_inkwell_moe_w2_iq2s_soa_tq4_i4_wmma128x128(
    const uint8_t* __restrict__ dn_soa_base, size_t dn_expert_stride, const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb, uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots, int32_t D, int32_t logical_inter, int32_t stored_dn_inter) {
  inkwell_moe_w2_iq2s_soa_tq4_i4_wmma_impl<128>(
      dn_soa_base, dn_expert_stride, mid_in_i4_128, tickets, bucket_slot, iq2s_cb, slot_out_bf16,
      total_slots, D, logical_inter, stored_dn_inter);
}

__global__ void __launch_bounds__(512) k_inkwell_moe_w2_iq2s_soa_tq4_i4_wmma256x128(
    const uint8_t* __restrict__ dn_soa_base, size_t dn_expert_stride, const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb, uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots, int32_t D, int32_t logical_inter, int32_t stored_dn_inter) {
  inkwell_moe_w2_iq2s_soa_tq4_i4_wmma_impl<256>(
      dn_soa_base, dn_expert_stride, mid_in_i4_128, tickets, bucket_slot, iq2s_cb, slot_out_bf16,
      total_slots, D, logical_inter, stored_dn_inter);
}

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::inkwell_moe_soa
