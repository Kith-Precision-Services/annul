// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Zero-Extra-VRAM 16B-Aligned SOA Repack & Coalesced
// MoE Kernels for Vellum IQ2_S (W13) and IQ3_S (W13 + W2) on RDNA3.5 + Ampere.
//
// Composes with `inkwell_moe_soa_fdot2.hpp` (which already provides IQ2_S W2
// and IQ2_XXS W13 SOA) so 100% of Vellum's 24 Mix-a layers (IQ2_S + IQ3_S) run
// from 16B-aligned coalesced SOA slabs with shared-memory codebooks and ZERO
// extra VRAM overhead (exact same byte count as raw GGUF):
//
//   1. IQ2_S W13 (2 logical rows = 4 raw rows {g0, u0, g1, u1} per 328B group):
//        - Region 0 (offset 0, size 2*inter*nb*80 B, 64B aligned = 5 lines):
//            blk320[rg * nb + b]:
//              [0..255]   uint2 qsg4[32]  ({g0,u0,g1,u1} qs|signs<<8 per g)
//              [256..319] uint2 meta4[8]  ({g0,u0,g1,u1} qh|scales<<8 per ib)
//        - Region 1 (offset 2*inter*nb*80 B, size (inter/2)*nb*8 B):
//            uint2 d4[rg * nb + b]        ({g0,u0,g1,u1} FP16 d)
//
//   2. IQ3_S 4-Raw-Row SOA (shared for W13 {g0,u0,g1,u1} and W2 {r0,r1,r2,r3},
//      exact 440B = 4 * 110B per group):
//        - Region 0 (offset 0, size n_raw_rows*nb*108 B, 16B aligned):
//            blk432[rg * nb + b]:
//              [0..255]   uint2    qs4[32] (4 rows' uint16 q12 per g=0..31)
//              [256..383] uint32_t sg4[32] (4 rows' uint8 sign per g=0..31)
//              [384..415] uint32_t qh4[8]  (4 rows' uint8 qh   per ib=0..7)
//              [416..431] uint32_t sc4[4]  (4 rows' uint8 sb   per ib>>1=0..3)
//        - Region 1 (offset n_raw_rows*nb*108 B, size (n_raw_rows/4)*nb*8 B):
//            uint2 d4[rg * nb + b]         (4 rows' FP16 d)

#pragma once

#include "kps/keel/inkwell_moe_soa_fdot2.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace kps::keel::vellum_moe_soa {

// ---------------------------------------------------------------------------
// 1. SOA Layout Geometry & Zero-Overhead Eligibility Helpers
// ---------------------------------------------------------------------------

inline constexpr size_t kIq2SW13SoaBlk80Bytes = 80u;
inline constexpr size_t kIq2SW13SoaGrp320Bytes = 320u;
inline constexpr size_t kIq2SW13SoaTotalBytesPerBlk = 82u;

inline constexpr size_t kIq3SSoaBlk108Bytes = 108u;
inline constexpr size_t kIq3SSoaGrp432Bytes = 432u;
inline constexpr size_t kIq3SSoaTotalBytesPerBlk = 110u;

[[nodiscard]] constexpr size_t iq2s_w13_soa_blk80_slab_bytes(
    int32_t D, int32_t inter) noexcept {
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return 0u;
  return static_cast<size_t>(2 * inter) * static_cast<size_t>(D / 256) * kIq2SW13SoaBlk80Bytes;
}

[[nodiscard]] constexpr size_t iq2s_w13_soa_expert_bytes(
    int32_t D, int32_t inter) noexcept {
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return 0u;
  return static_cast<size_t>(2 * inter) * static_cast<size_t>(D / 256) * kIq2SW13SoaTotalBytesPerBlk;
}

[[nodiscard]] constexpr bool can_repack_iq2s_w13_soa(
    int32_t D, int32_t inter, size_t expert_stride_bytes) noexcept {
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;
  const size_t expected = iq2s_w13_soa_expert_bytes(D, inter);
  return expected > 0u && expert_stride_bytes == expected && (expert_stride_bytes % 16u) == 0u;
}

[[nodiscard]] constexpr size_t iq3s_4row_soa_blk108_slab_bytes(
    int32_t n_raw_rows, int32_t K) noexcept {
  if (n_raw_rows <= 0 || (n_raw_rows % 4) != 0 || K <= 0 || (K % 256) != 0) return 0u;
  return static_cast<size_t>(n_raw_rows) * static_cast<size_t>(K / 256) * kIq3SSoaBlk108Bytes;
}

[[nodiscard]] constexpr size_t iq3s_4row_soa_expert_bytes(
    int32_t n_raw_rows, int32_t K) noexcept {
  if (n_raw_rows <= 0 || (n_raw_rows % 4) != 0 || K <= 0 || (K % 256) != 0) return 0u;
  return static_cast<size_t>(n_raw_rows) * static_cast<size_t>(K / 256) * kIq3SSoaTotalBytesPerBlk;
}

[[nodiscard]] constexpr bool can_repack_iq3s_w13_soa(
    int32_t D, int32_t inter, size_t expert_stride_bytes) noexcept {
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;
  const size_t expected = iq3s_4row_soa_expert_bytes(2 * inter, D);
  return expected > 0u && expert_stride_bytes == expected && (expert_stride_bytes % 16u) == 0u;
}

[[nodiscard]] constexpr bool can_repack_iq3s_w2_soa(
    int32_t D, int32_t stored_dn_inter, size_t expert_stride_bytes) noexcept {
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;
  const size_t expected = iq3s_4row_soa_expert_bytes(D, stored_dn_inter);
  return expected > 0u && expert_stride_bytes == expected && (expert_stride_bytes % 16u) == 0u;
}

// ---------------------------------------------------------------------------
// 2. Host Upload-Time Zero-Extra-RAM Repack & Lossless Unrepack Helpers
// ---------------------------------------------------------------------------

namespace detail {

inline void pack_iq2s_4row_blk(
    const uint8_t* const raw_blks[4],
    uint8_t* dst320,
    uint8_t* d_dst8) noexcept {
  for (size_t sr = 0; sr < 4u; ++sr) {
    const uint8_t* blk = raw_blks[sr];
    inkwell_moe_soa::detail::host_store_u16(
        d_dst8 + sr * 2u, inkwell_moe_soa::detail::host_load_u16(blk));
    const uint8_t* qs = blk + 2u;
    const uint8_t* signs = blk + 34u;
    const uint8_t* qh = blk + 66u;
    const uint8_t* scales = blk + 74u;
    for (size_t g = 0; g < 32u; ++g) {
      const uint16_t qsg = static_cast<uint16_t>(qs[g]) |
                           (static_cast<uint16_t>(signs[g]) << 8u);
      inkwell_moe_soa::detail::host_store_u16(dst320 + (g * 4u + sr) * 2u, qsg);
    }
    for (size_t ib = 0; ib < 8u; ++ib) {
      const uint16_t meta = static_cast<uint16_t>(qh[ib]) |
                            (static_cast<uint16_t>(scales[ib]) << 8u);
      inkwell_moe_soa::detail::host_store_u16(dst320 + 256u + (ib * 4u + sr) * 2u, meta);
    }
  }
}

inline void unpack_iq2s_4row_blk(
    const uint8_t* src320,
    const uint8_t* d_src8,
    uint8_t* const raw_blks[4]) noexcept {
  for (size_t sr = 0; sr < 4u; ++sr) {
    uint8_t* blk = raw_blks[sr];
    inkwell_moe_soa::detail::host_store_u16(
        blk, inkwell_moe_soa::detail::host_load_u16(d_src8 + sr * 2u));
    uint8_t* qs = blk + 2u;
    uint8_t* signs = blk + 34u;
    uint8_t* qh = blk + 66u;
    uint8_t* scales = blk + 74u;
    for (size_t g = 0; g < 32u; ++g) {
      const uint16_t qsg = inkwell_moe_soa::detail::host_load_u16(src320 + (g * 4u + sr) * 2u);
      qs[g] = static_cast<uint8_t>(qsg & 0xffu);
      signs[g] = static_cast<uint8_t>(qsg >> 8u);
    }
    for (size_t ib = 0; ib < 8u; ++ib) {
      const uint16_t meta = inkwell_moe_soa::detail::host_load_u16(src320 + 256u + (ib * 4u + sr) * 2u);
      qh[ib] = static_cast<uint8_t>(meta & 0xffu);
      scales[ib] = static_cast<uint8_t>(meta >> 8u);
    }
  }
}

inline void pack_iq3s_4row_blk(
    const uint8_t* const raw_blks[4],
    uint8_t* dst432,
    uint8_t* d_dst8) noexcept {
  for (size_t sr = 0; sr < 4u; ++sr) {
    const uint8_t* blk = raw_blks[sr];
    inkwell_moe_soa::detail::host_store_u16(
        d_dst8 + sr * 2u, inkwell_moe_soa::detail::host_load_u16(blk));
    const uint8_t* qs = blk + 2u;      // 64 B = 32 x uint16
    const uint8_t* qh = blk + 66u;     // 8 B
    const uint8_t* sg = blk + 74u;     // 32 B
    const uint8_t* sb = blk + 106u;    // 4 B
    for (size_t g = 0; g < 32u; ++g) {
      const uint16_t q12 = inkwell_moe_soa::detail::host_load_u16(qs + g * 2u);
      inkwell_moe_soa::detail::host_store_u16(dst432 + (g * 4u + sr) * 2u, q12);
      dst432[256u + g * 4u + sr] = sg[g];
    }
    for (size_t ib = 0; ib < 8u; ++ib) {
      dst432[384u + ib * 4u + sr] = qh[ib];
    }
    for (size_t ip = 0; ip < 4u; ++ip) {
      dst432[416u + ip * 4u + sr] = sb[ip];
    }
  }
}

inline void unpack_iq3s_4row_blk(
    const uint8_t* src432,
    const uint8_t* d_src8,
    uint8_t* const raw_blks[4]) noexcept {
  for (size_t sr = 0; sr < 4u; ++sr) {
    uint8_t* blk = raw_blks[sr];
    inkwell_moe_soa::detail::host_store_u16(
        blk, inkwell_moe_soa::detail::host_load_u16(d_src8 + sr * 2u));
    uint8_t* qs = blk + 2u;
    uint8_t* qh = blk + 66u;
    uint8_t* sg = blk + 74u;
    uint8_t* sb = blk + 106u;
    for (size_t g = 0; g < 32u; ++g) {
      const uint16_t q12 = inkwell_moe_soa::detail::host_load_u16(src432 + (g * 4u + sr) * 2u);
      inkwell_moe_soa::detail::host_store_u16(qs + g * 2u, q12);
      sg[g] = src432[256u + g * 4u + sr];
    }
    for (size_t ib = 0; ib < 8u; ++ib) {
      qh[ib] = src432[384u + ib * 4u + sr];
    }
    for (size_t ip = 0; ip < 4u; ++ip) {
      sb[ip] = src432[416u + ip * 4u + sr];
    }
  }
}

}  // namespace detail

// --- IQ2_S W13 SOA repack / unrepack ---
inline bool repack_iq2s_w13_expert_soa(
    const uint8_t* raw_expert,
    uint8_t* soa_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!raw_expert || !soa_expert || raw_expert == soa_expert) return false;
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t n_rg = static_cast<size_t>(inter / 2);
  const size_t raw_row_bytes = nb * quant::kIq2SBlockBytes;
  uint8_t* blk320_base = soa_expert;
  uint8_t* d_base = soa_expert + iq2s_w13_soa_blk80_slab_bytes(D, inter);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    const size_t r0 = rg * 2u;
    const size_t r1 = r0 + 1u;
    const size_t row_idx[4] = {
        interleaved_gu ? (2u * r0) : r0,
        interleaved_gu ? (2u * r0 + 1u) : (static_cast<size_t>(inter) + r0),
        interleaved_gu ? (2u * r1) : r1,
        interleaved_gu ? (2u * r1 + 1u) : (static_cast<size_t>(inter) + r1),
    };
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* raw_blks[4] = {
          raw_expert + row_idx[0] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[1] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[2] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[3] * raw_row_bytes + b * quant::kIq2SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::pack_iq2s_4row_blk(
          raw_blks, blk320_base + rgb * kIq2SW13SoaGrp320Bytes, d_base + rgb * 8u);
    }
  }
  return true;
}

inline bool unrepack_iq2s_w13_expert_soa(
    const uint8_t* soa_expert,
    uint8_t* raw_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!soa_expert || !raw_expert || soa_expert == raw_expert) return false;
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t n_rg = static_cast<size_t>(inter / 2);
  const size_t raw_row_bytes = nb * quant::kIq2SBlockBytes;
  const uint8_t* blk320_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq2s_w13_soa_blk80_slab_bytes(D, inter);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    const size_t r0 = rg * 2u;
    const size_t r1 = r0 + 1u;
    const size_t row_idx[4] = {
        interleaved_gu ? (2u * r0) : r0,
        interleaved_gu ? (2u * r0 + 1u) : (static_cast<size_t>(inter) + r0),
        interleaved_gu ? (2u * r1) : r1,
        interleaved_gu ? (2u * r1 + 1u) : (static_cast<size_t>(inter) + r1),
    };
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* raw_blks[4] = {
          raw_expert + row_idx[0] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[1] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[2] * raw_row_bytes + b * quant::kIq2SBlockBytes,
          raw_expert + row_idx[3] * raw_row_bytes + b * quant::kIq2SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::unpack_iq2s_4row_blk(
          blk320_base + rgb * kIq2SW13SoaGrp320Bytes, d_base + rgb * 8u, raw_blks);
    }
  }
  return true;
}

inline bool repack_iq2s_w13_tensor_soa(
    const uint8_t* raw_base,
    uint8_t* soa_base,
    int32_t n_experts,
    int32_t D,
    int32_t inter,
    size_t expert_stride_bytes,
    bool interleaved_gu = false) noexcept {
  if (!raw_base || !soa_base || raw_base == soa_base || n_experts <= 0) return false;
  if (!can_repack_iq2s_w13_soa(D, inter, expert_stride_bytes)) return false;
  for (int32_t e = 0; e < n_experts; ++e) {
    const size_t off = static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq2s_w13_expert_soa(raw_base + off, soa_base + off, D, inter, interleaved_gu)) {
      return false;
    }
  }
  return true;
}

// --- IQ3_S W13 SOA repack / unrepack ---
inline bool repack_iq3s_w13_expert_soa(
    const uint8_t* raw_expert,
    uint8_t* soa_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!raw_expert || !soa_expert || raw_expert == soa_expert) return false;
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t n_rg = static_cast<size_t>(inter / 2);
  const size_t raw_row_bytes = nb * quant::kIq3SBlockBytes;
  uint8_t* blk432_base = soa_expert;
  uint8_t* d_base = soa_expert + iq3s_4row_soa_blk108_slab_bytes(2 * inter, D);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    const size_t r0 = rg * 2u;
    const size_t r1 = r0 + 1u;
    const size_t row_idx[4] = {
        interleaved_gu ? (2u * r0) : r0,
        interleaved_gu ? (2u * r0 + 1u) : (static_cast<size_t>(inter) + r0),
        interleaved_gu ? (2u * r1) : r1,
        interleaved_gu ? (2u * r1 + 1u) : (static_cast<size_t>(inter) + r1),
    };
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* raw_blks[4] = {
          raw_expert + row_idx[0] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[1] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[2] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[3] * raw_row_bytes + b * quant::kIq3SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::pack_iq3s_4row_blk(
          raw_blks, blk432_base + rgb * kIq3SSoaGrp432Bytes, d_base + rgb * 8u);
    }
  }
  return true;
}

inline bool unrepack_iq3s_w13_expert_soa(
    const uint8_t* soa_expert,
    uint8_t* raw_expert,
    int32_t D,
    int32_t inter,
    bool interleaved_gu = false) noexcept {
  if (!soa_expert || !raw_expert || soa_expert == raw_expert) return false;
  if (D <= 0 || (D % 256) != 0 || inter <= 0 || (inter % 2) != 0) return false;

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t n_rg = static_cast<size_t>(inter / 2);
  const size_t raw_row_bytes = nb * quant::kIq3SBlockBytes;
  const uint8_t* blk432_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq3s_4row_soa_blk108_slab_bytes(2 * inter, D);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    const size_t r0 = rg * 2u;
    const size_t r1 = r0 + 1u;
    const size_t row_idx[4] = {
        interleaved_gu ? (2u * r0) : r0,
        interleaved_gu ? (2u * r0 + 1u) : (static_cast<size_t>(inter) + r0),
        interleaved_gu ? (2u * r1) : r1,
        interleaved_gu ? (2u * r1 + 1u) : (static_cast<size_t>(inter) + r1),
    };
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* raw_blks[4] = {
          raw_expert + row_idx[0] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[1] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[2] * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + row_idx[3] * raw_row_bytes + b * quant::kIq3SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::unpack_iq3s_4row_blk(
          blk432_base + rgb * kIq3SSoaGrp432Bytes, d_base + rgb * 8u, raw_blks);
    }
  }
  return true;
}

inline bool repack_iq3s_w13_tensor_soa(
    const uint8_t* raw_base,
    uint8_t* soa_base,
    int32_t n_experts,
    int32_t D,
    int32_t inter,
    size_t expert_stride_bytes,
    bool interleaved_gu = false) noexcept {
  if (!raw_base || !soa_base || raw_base == soa_base || n_experts <= 0) return false;
  if (!can_repack_iq3s_w13_soa(D, inter, expert_stride_bytes)) return false;
  for (int32_t e = 0; e < n_experts; ++e) {
    const size_t off = static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq3s_w13_expert_soa(raw_base + off, soa_base + off, D, inter, interleaved_gu)) {
      return false;
    }
  }
  return true;
}

// --- IQ3_S W2 SOA repack / unrepack ---
inline bool repack_iq3s_w2_expert_soa(
    const uint8_t* raw_expert,
    uint8_t* soa_expert,
    int32_t D,
    int32_t stored_dn_inter) noexcept {
  if (!raw_expert || !soa_expert || raw_expert == soa_expert) return false;
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t n_rg = static_cast<size_t>(D / 4);
  const size_t raw_row_bytes = nb * quant::kIq3SBlockBytes;
  uint8_t* blk432_base = soa_expert;
  uint8_t* d_base = soa_expert + iq3s_4row_soa_blk108_slab_bytes(D, stored_dn_inter);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* raw_blks[4] = {
          raw_expert + (rg * 4u + 0u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 1u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 2u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 3u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::pack_iq3s_4row_blk(
          raw_blks, blk432_base + rgb * kIq3SSoaGrp432Bytes, d_base + rgb * 8u);
    }
  }
  return true;
}

inline bool unrepack_iq3s_w2_expert_soa(
    const uint8_t* soa_expert,
    uint8_t* raw_expert,
    int32_t D,
    int32_t stored_dn_inter) noexcept {
  if (!soa_expert || !raw_expert || soa_expert == raw_expert) return false;
  if (D <= 0 || (D % 4) != 0 || stored_dn_inter <= 0 || (stored_dn_inter % 256) != 0) return false;

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t n_rg = static_cast<size_t>(D / 4);
  const size_t raw_row_bytes = nb * quant::kIq3SBlockBytes;
  const uint8_t* blk432_base = soa_expert;
  const uint8_t* d_base = soa_expert + iq3s_4row_soa_blk108_slab_bytes(D, stored_dn_inter);

  for (size_t rg = 0; rg < n_rg; ++rg) {
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* raw_blks[4] = {
          raw_expert + (rg * 4u + 0u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 1u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 2u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
          raw_expert + (rg * 4u + 3u) * raw_row_bytes + b * quant::kIq3SBlockBytes,
      };
      const size_t rgb = rg * nb + b;
      detail::unpack_iq3s_4row_blk(
          blk432_base + rgb * kIq3SSoaGrp432Bytes, d_base + rgb * 8u, raw_blks);
    }
  }
  return true;
}

inline bool repack_iq3s_w2_tensor_soa(
    const uint8_t* raw_base,
    uint8_t* soa_base,
    int32_t n_experts,
    int32_t D,
    int32_t stored_dn_inter,
    size_t expert_stride_bytes) noexcept {
  if (!raw_base || !soa_base || raw_base == soa_base || n_experts <= 0) return false;
  if (!can_repack_iq3s_w2_soa(D, stored_dn_inter, expert_stride_bytes)) return false;
  for (int32_t e = 0; e < n_experts; ++e) {
    const size_t off = static_cast<size_t>(e) * expert_stride_bytes;
    if (!repack_iq3s_w2_expert_soa(raw_base + off, soa_base + off, D, stored_dn_inter)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. GPU Kernels (AMDGPU RDNA3.5 + NVIDIA Ampere CUDA)
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using fp16_vec2_t = inkwell_moe_soa::hip_kernels::fp16_vec2_t;
using bf16_vec16_t = hip_gemm_moe::hip_kernels::bf16_vec16_t;
using f32_vec8_t = hip_gemm_moe::hip_kernels::f32_vec8_t;

// ---------------------------------------------------------------------------
// 3A. Decode W13 IQ2_S SOA (8 KiB LDS LUT + Coalesced 64-bit Loads)
// Grid:  ((logical_inter + 7) / 8, max_tickets, 1)
// Block: 128 (4 waves, 2 logical rows = 4 weight rows per wave)
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_vellum_moe_w13_iq2s_soa_fdot2(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  __shared__ alignas(16) uint64_t s_cb2[1024];
  __shared__ int32_t s_tok_m[kMaxCnt];
  __shared__ int32_t s_tok_slot[kMaxCnt];
  if (tid < lim) {
    s_tok_m[tid] = bucket_token[tk.bucket_start + tid];
    s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }
#pragma unroll
  for (int32_t i = tid; i < 1024; i += 128) {
    s_cb2[i] = iq2s_cb[i];
  }
  __syncthreads();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t rg = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t r0 = rg * 2;
  if (r0 >= logical_inter) return;

  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);

  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint8_t* grp_ptr =
      exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq2SW13SoaGrp320Bytes;
  const uint2* d_ptr =
      reinterpret_cast<const uint2*>(
          exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                        kIq2SW13SoaBlk80Bytes) +
      static_cast<size_t>(rg) * static_cast<size_t>(nb);

#if defined(__CUDACC__)
  struct DecRow {
    uint64_t g;
    uint32_t sg;
    float db;
  };
  auto decode_row = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16) noexcept -> DecRow {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    return {s_cb2[idx], sg, db};
  };
#else
  auto decode_row = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16,
                        fp16_vec2_t wd[4]) noexcept -> float {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    const uint4 w4 = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(s_cb2[idx]);
    inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(w4, sg, wd);
    return db;
  };
#endif

  if (kMaxCnt == 1 || lim == 1) {
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D) + static_cast<size_t>(lane * 8);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW13SoaGrp320Bytes;
      const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
      const uint2 d4 = d_ptr[b];

      const float* xb = xm + static_cast<size_t>(b) * 256u;
      const float4 x0 = *reinterpret_cast<const float4*>(xb);
      const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
#if defined(__CUDACC__)
      const auto dg0 = decode_row(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu);
      ag0 = fmaf(dg0.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(dg0.g, dg0.sg, x0, x1), ag0);
      const auto du0 = decode_row(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u);
      au0 = fmaf(du0.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(du0.g, du0.sg, x0, x1), au0);
      const auto dg1 = decode_row(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu);
      ag1 = fmaf(dg1.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(dg1.g, dg1.sg, x0, x1), ag1);
      const auto du1 = decode_row(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u);
      au1 = fmaf(du1.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(du1.g, du1.sg, x0, x1), au1);
#else
      fp16_vec2_t xp[4];
      inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_fp16x2(x0, x1, xp);
      fp16_vec2_t wd[4];
      float db = decode_row(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wd);
      ag0 = fmaf(db, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wd, xp), ag0);
      db = decode_row(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd);
      au0 = fmaf(db, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wd, xp), au0);
      db = decode_row(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wd);
      ag1 = fmaf(db, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wd, xp), ag1);
      db = decode_row(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd);
      au1 = fmaf(db, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wd, xp), au1);
#endif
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
      mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
    }
    return;
  }

  auto run_multi = [&](auto kCapTag) __attribute__((always_inline)) {
    constexpr int32_t kCap = decltype(kCapTag)::value;
    float ag0[kCap], au0[kCap], ag1[kCap], au1[kCap];
#pragma unroll
    for (int32_t t = 0; t < kCap; ++t) {
      ag0[t] = 0.0f;
      au0[t] = 0.0f;
      ag1[t] = 0.0f;
      au1[t] = 0.0f;
    }

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq2SW13SoaGrp320Bytes;
      const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
      const uint2 d4 = d_ptr[b];
      const size_t col = static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);

#if defined(__CUDACC__)
      const auto dg0 = decode_row(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu);
      const auto du0 = decode_row(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u);
      const auto dg1 = decode_row(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu);
      const auto du1 = decode_row(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u);
#pragma unroll
      for (int32_t t = 0; t < kCap; ++t) {
        if (t < lim) {
          const float* xm = X + static_cast<size_t>(s_tok_m[t]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          ag0[t] = fmaf(dg0.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(dg0.g, dg0.sg, x0, x1), ag0[t]);
          au0[t] = fmaf(du0.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(du0.g, du0.sg, x0, x1), au0[t]);
          ag1[t] = fmaf(dg1.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(dg1.g, dg1.sg, x0, x1), ag1[t]);
          au1[t] = fmaf(du1.db, inkwell_moe_soa::hip_kernels::dev_dot_u64_signed_f32(du1.g, du1.sg, x0, x1), au1[t]);
        }
      }
#else
      {
        fp16_vec2_t wg[4], wu[4];
        const float dbg = decode_row(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wg);
        const float dbu = decode_row(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu);
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            const float* xm = X + static_cast<size_t>(s_tok_m[t]) * static_cast<size_t>(D) + col;
            fp16_vec2_t xp[4];
            inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_fp16x2(
                *reinterpret_cast<const float4*>(xm), *reinterpret_cast<const float4*>(xm + 4), xp);
            ag0[t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wg, xp), ag0[t]);
            au0[t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wu, xp), au0[t]);
          }
        }
      }
      {
        fp16_vec2_t wg[4], wu[4];
        const float dbg = decode_row(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wg);
        const float dbu = decode_row(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu);
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            const float* xm = X + static_cast<size_t>(s_tok_m[t]) * static_cast<size_t>(D) + col;
            fp16_vec2_t xp[4];
            inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_fp16x2(
                *reinterpret_cast<const float4*>(xm), *reinterpret_cast<const float4*>(xm + 4), xp);
            ag1[t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wg, xp), ag1[t]);
            au1[t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_fdot2(wu, xp), au1[t]);
          }
        }
      }
#endif
    }

#pragma unroll
    for (int32_t t = 0; t < kCap; ++t) {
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
          const size_t base = static_cast<size_t>(s_tok_slot[t]) * static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(g0v, u0v, situ_beta, situ_lb);
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
        }
      }
    }
  };

  if constexpr (kMaxCnt > 1) {
    if (kMaxCnt <= 4 || lim <= 4) {
      run_multi(std::integral_constant<int32_t, 4>{});
      return;
    }
  }
  if constexpr (kMaxCnt > 4) {
    run_multi(std::integral_constant<int32_t, kMaxCnt>{});
  }
}

// ---------------------------------------------------------------------------
// 3B. Decode W13 IQ3_S SOA (2 KiB LDS LUT + Coalesced Loads)
// Grid:  ((logical_inter + 7) / 8, max_tickets, 1)
// Block: 128 (4 waves, 2 logical rows = 4 weight rows per wave)
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_vellum_moe_w13_iq3s_soa_fdot2(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  __shared__ alignas(16) uint32_t s_cb3[512];
  __shared__ int32_t s_tok_m[kMaxCnt];
  __shared__ int32_t s_tok_slot[kMaxCnt];
  if (tid < lim) {
    s_tok_m[tid] = bucket_token[tk.bucket_start + tid];
    s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }
#pragma unroll
  for (int32_t i = tid; i < 512; i += 128) {
    s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t rg = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t r0 = rg * 2;
  if (r0 >= logical_inter) return;
  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);

  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint8_t* grp_ptr =
      exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq3SSoaGrp432Bytes;
  const uint2* d_ptr =
      reinterpret_cast<const uint2*>(
          exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                        kIq3SSoaBlk108Bytes) +
      static_cast<size_t>(rg) * static_cast<size_t>(nb);

  struct DecIq3 {
    uint32_t g1;
    uint32_t g2;
    uint32_t sg;
    float db;
  };
  auto decode_sr = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16) noexcept -> DecIq3 {
    const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     static_cast<float>(1u + 2u * nib);
    const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
    const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
    return {s_cb3[idx1], s_cb3[idx2], sg, db};
  };

  auto dot_iq3 = [&](const DecIq3& d, float4 x0, float4 x1) noexcept -> float {
#if defined(__CUDACC__)
    return inkwell_moe_soa::hip_kernels::dev_dot_u32x2_signed_f32(d.g1, d.g2, d.sg, x0, x1);
#else
    fp16_vec2_t xp[4];
    inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_fp16x2(x0, x1, xp);
    const uint64_t g64 = static_cast<uint64_t>(d.g1) | (static_cast<uint64_t>(d.g2) << 32u);
    const uint4 w4 = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(g64);
    return inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_signed_fdot2(w4, d.sg, xp);
#endif
  };

  if (kMaxCnt == 1 || lim == 1) {
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D) + static_cast<size_t>(lane * 8);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq3SSoaGrp432Bytes;
      const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
      const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
      const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
      const uint2 d4 = d_ptr[b];

      const float* xb = xm + static_cast<size_t>(b) * 256u;
      const float4 x0 = *reinterpret_cast<const float4*>(xb);
      const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

      const auto dg0 = decode_sr(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu);
      ag0 = fmaf(dg0.db, dot_iq3(dg0, x0, x1), ag0);
      const auto du0 = decode_sr(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u);
      au0 = fmaf(du0.db, dot_iq3(du0, x0, x1), au0);
      const auto dg1 = decode_sr(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu);
      ag1 = fmaf(dg1.db, dot_iq3(dg1, x0, x1), ag1);
      const auto du1 = decode_sr(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u);
      au1 = fmaf(du1.db, dot_iq3(du1, x0, x1), au1);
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
      mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
    }
    return;
  }

  auto run_multi = [&](auto kCapTag) __attribute__((always_inline)) {
    constexpr int32_t kCap = decltype(kCapTag)::value;
    float ag0[kCap], au0[kCap], ag1[kCap], au1[kCap];
#pragma unroll
    for (int32_t t = 0; t < kCap; ++t) {
      ag0[t] = 0.0f;
      au0[t] = 0.0f;
      ag1[t] = 0.0f;
      au1[t] = 0.0f;
    }

#pragma unroll 1
    for (int32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq3SSoaGrp432Bytes;
      const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
      const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
      const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
      const uint2 d4 = d_ptr[b];
      const size_t col = static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);

      const auto dg0 = decode_sr(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu);
      const auto du0 = decode_sr(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u);
      const auto dg1 = decode_sr(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu);
      const auto du1 = decode_sr(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u);
#pragma unroll
      for (int32_t t = 0; t < kCap; ++t) {
        if (t < lim) {
          const float* xm = X + static_cast<size_t>(s_tok_m[t]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          ag0[t] = fmaf(dg0.db, dot_iq3(dg0, x0, x1), ag0[t]);
          au0[t] = fmaf(du0.db, dot_iq3(du0, x0, x1), au0[t]);
          ag1[t] = fmaf(dg1.db, dot_iq3(dg1, x0, x1), ag1[t]);
          au1[t] = fmaf(du1.db, dot_iq3(du1, x0, x1), au1[t]);
        }
      }
    }

#pragma unroll
    for (int32_t t = 0; t < kCap; ++t) {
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
          const size_t base = static_cast<size_t>(s_tok_slot[t]) * static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(g0v, u0v, situ_beta, situ_lb);
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
        }
      }
    }
  };

  if constexpr (kMaxCnt > 1) {
    if (kMaxCnt <= 4 || lim <= 4) {
      run_multi(std::integral_constant<int32_t, 4>{});
      return;
    }
  }
  if constexpr (kMaxCnt > 4) {
    run_multi(std::integral_constant<int32_t, kMaxCnt>{});
  }
}

// ---------------------------------------------------------------------------
// 3C. Decode W2 IQ3_S SOA (2 KiB LDS LUT + Coalesced 4-Row Loads)
// Grid:  ((D + 15) / 16, max_tickets, 1)
// Block: 128 (4 waves, 4 output rows per wave = 16 output rows per WG)
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_vellum_moe_w2_iq3s_soa_fdot2(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  __shared__ alignas(16) uint32_t s_cb3[512];
  __shared__ int32_t s_tok_slot[kMaxCnt];
  if (tid < lim) {
    s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }
#pragma unroll
  for (int32_t i = tid; i < 512; i += 128) {
    s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t rg = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t r0 = rg * 4;
  if (r0 >= D) return;
  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nb_logic = (logical_inter + 255) >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);

  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint8_t* grp_ptr =
      exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * kIq3SSoaGrp432Bytes;
  const uint2* d_ptr =
      reinterpret_cast<const uint2*>(
          exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq3SSoaBlk108Bytes) +
      static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);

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

  struct DecIq3 {
    uint32_t g1;
    uint32_t g2;
    uint32_t sg;
    float db;
  };
  auto decode_sr = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16) noexcept -> DecIq3 {
    const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     static_cast<float>(1u + 2u * nib);
    const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
    const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
    return {s_cb3[idx1], s_cb3[idx2], sg, db};
  };

  auto dot_iq3 = [&](const DecIq3& d, float4 x0, float4 x1) noexcept -> float {
#if defined(__CUDACC__)
    return inkwell_moe_soa::hip_kernels::dev_dot_u32x2_signed_f32(d.g1, d.g2, d.sg, x0, x1);
#else
    fp16_vec2_t xp[4];
    inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_fp16x2(x0, x1, xp);
    const uint64_t g64 = static_cast<uint64_t>(d.g1) | (static_cast<uint64_t>(d.g2) << 32u);
    const uint4 w4 = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(g64);
    return inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_signed_fdot2(w4, d.sg, xp);
#endif
  };

  if (kMaxCnt == 1 || lim == 1) {
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* m0 = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t b = 0; b < nb_logic; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq3SSoaGrp432Bytes;
      const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
      const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
      const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
      const uint2 d4 = d_ptr[b];
      const int32_t col = (b << 8) + (lane << 3);

      float4 x0, x1;
      load_x_f4(m0, col, x0, x1);

      const auto d0 = decode_sr(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu);
      acc[0] = fmaf(d0.db, dot_iq3(d0, x0, x1), acc[0]);
      const auto d1 = decode_sr(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u);
      acc[1] = fmaf(d1.db, dot_iq3(d1, x0, x1), acc[1]);
      const auto d2 = decode_sr(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu);
      acc[2] = fmaf(d2.db, dot_iq3(d2, x0, x1), acc[2]);
      const auto d3 = decode_sr(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u);
      acc[3] = fmaf(d3.db, dot_iq3(d3, x0, x1), acc[3]);
    }

#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
      float v = acc[r];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) {
        slot_out[static_cast<size_t>(slot0) * static_cast<size_t>(D) + static_cast<size_t>(r0 + r)] = v;
      }
    }
    return;
  }

  auto run_multi = [&](auto kCapTag) __attribute__((always_inline)) {
    constexpr int32_t kCap = decltype(kCapTag)::value;
    float acc[4][kCap];
#pragma unroll
    for (int32_t t = 0; t < kCap; ++t) {
#pragma unroll
      for (int32_t r = 0; r < 4; ++r) acc[r][t] = 0.0f;
    }

#pragma unroll 1
    for (int32_t b = 0; b < nb_logic; ++b) {
      const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * kIq3SSoaGrp432Bytes;
      const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
      const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
      const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
      const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
      const uint2 d4 = d_ptr[b];
      const int32_t col = (b << 8) + (lane << 3);

      const auto d0 = decode_sr(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu);
      const auto d1 = decode_sr(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u);
      const auto d2 = decode_sr(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu);
      const auto d3 = decode_sr(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u);
#pragma unroll
      for (int32_t t = 0; t < kCap; ++t) {
        if (t < lim) {
          const float* mt = mid_in + static_cast<size_t>(s_tok_slot[t]) * static_cast<size_t>(logical_inter);
          float4 x0, x1;
          load_x_f4(mt, col, x0, x1);
          acc[0][t] = fmaf(d0.db, dot_iq3(d0, x0, x1), acc[0][t]);
          acc[1][t] = fmaf(d1.db, dot_iq3(d1, x0, x1), acc[1][t]);
          acc[2][t] = fmaf(d2.db, dot_iq3(d2, x0, x1), acc[2][t]);
          acc[3][t] = fmaf(d3.db, dot_iq3(d3, x0, x1), acc[3][t]);
        }
      }
    }

#pragma unroll
    for (int32_t r = 0; r < 4; ++r) {
#pragma unroll
      for (int32_t t = 0; t < kCap; ++t) {
        if (t < lim) {
          float v = acc[r][t];
#pragma unroll
          for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
          if (lane == 0) {
            slot_out[static_cast<size_t>(s_tok_slot[t]) * static_cast<size_t>(D) +
                     static_cast<size_t>(r0 + r)] = v;
          }
        }
      }
    }
  };

  if constexpr (kMaxCnt > 1) {
    if (kMaxCnt <= 4 || lim <= 4) {
      run_multi(std::integral_constant<int32_t, 4>{});
      return;
    }
  }
  if constexpr (kMaxCnt > 4) {
    run_multi(std::integral_constant<int32_t, kMaxCnt>{});
  }
}

// ---------------------------------------------------------------------------
// 3D. Prefill SOA WMMA64 / WMMA128 BF16 Kernels (IQ2_S W13, IQ3_S W13, IQ3_S W2)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void dev_prefetch_iq2s_4row_soa_16(
    const uint8_t* __restrict__ exp_ptr,
    const uint16_t* __restrict__ d_slab,
    int32_t rg,
    int32_t sr,
    int32_t nb,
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
  const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
  const uint8_t* blk320 = exp_ptr + rgb * kIq2SW13SoaGrp320Bytes;
  const uint16_t* qsg16 = reinterpret_cast<const uint16_t*>(blk320);
  const int32_t g0 = ib * 4 + l0;
  const uint32_t q0 = static_cast<uint32_t>(qsg16[g0 * 4 + sr]);
  const uint32_t q1 = static_cast<uint32_t>(qsg16[(g0 + 1) * 4 + sr]);
  out_qw0 = ((q0 & 0xffu) | ((q1 & 0xffu) << 8u)) |
            (((q0 >> 8u) | ((q1 >> 8u) << 8u)) << 16u);
  out_qw1 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk320 + 256u)[ib * 4 + sr]);
  out_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d_slab[rgb * 4u + static_cast<size_t>(sr)]);
}

__device__ __forceinline__ void dev_prefetch_iq3s_4row_soa_16(
    const uint8_t* __restrict__ exp_ptr,
    const uint16_t* __restrict__ d_slab,
    int32_t rg,
    int32_t sr,
    int32_t nb,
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
  const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
  const uint8_t* blk432 = exp_ptr + rgb * kIq3SSoaGrp432Bytes;
  const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk432);
  const uint8_t* sg8 = blk432 + 256u;
  const uint8_t* qh8 = blk432 + 384u;
  const uint8_t* sb8 = blk432 + 416u;
  const int32_t g0 = ib * 4 + l0;
  const uint32_t qp0 = static_cast<uint32_t>(qs16[g0 * 4 + sr]);
  const uint32_t qp1 = static_cast<uint32_t>(qs16[(g0 + 1) * 4 + sr]);
  const uint32_t sg0 = static_cast<uint32_t>(sg8[g0 * 4 + sr]);
  const uint32_t sg1 = static_cast<uint32_t>(sg8[(g0 + 1) * 4 + sr]);
  const uint32_t qh = static_cast<uint32_t>(qh8[ib * 4 + sr]);
  const uint32_t sb = static_cast<uint32_t>(sb8[(ib >> 1) * 4 + sr]);
  out_qw0 = qp0 | (qp1 << 16u);
  out_qw1 = sg0 | (sg1 << 8u) | (qh << 16u) | (sb << 24u);
  out_d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d_slab[rgb * 4u + static_cast<size_t>(sr)]);
}

// Unified Prefill W13 SOA WMMA (kBm = 64 or 128, kFmt = IQ2_S or IQ3_S).
// Grid: ((logical_inter + 63) / 64, max_tickets, 1), Block: 256.
template <uint32_t kFmt, int32_t kBm>
__global__ void __launch_bounds__(256) k_vellum_moe_w13_soa_wmma_bf16(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  static_assert(kBm == 64 || kBm == 128, "kBm must be 64 or 128");
  constexpr bool kIsIq2s = (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S));
  constexpr int32_t kImTiles = (kBm == 128) ? 2 : 1;

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < kBm) ? tk.count : kBm;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * (16 * kImTiles);  // 64: 0,16,32,48; 128: 0,32,64,96
  const int32_t wn = (wave & 1) * 32;                // 0 or 32
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[kBm][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kIsIq2s ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kIsIq2s ? 1 : 512];

  if constexpr (kIsIq2s) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const int32_t nb = D >> 8;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const size_t blk_slab = kIsIq2s
      ? (static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq2SW13SoaBlk80Bytes)
      : (static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq3SSoaBlk108Bytes);
  const uint16_t* d_slab = reinterpret_cast<const uint16_t*>(exp_ptr + blk_slab);

  f32_vec8_t acc_g[kImTiles][2]{};
  f32_vec8_t acc_u[kImTiles][2]{};
#pragma unroll
  for (int32_t im = 0; im < kImTiles; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_g[im][in][i] = 0.0f;
        acc_u[im][in][i] = 0.0f;
      }
    }
  }

  const int32_t x_r = tid >> 2;        // 0..63
  const int32_t x_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const uint16_t* x_ptr0 =
      (x_r < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* x_ptr1 =
      (kBm == 128 && (x_r + 64) < cnt)
          ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r + 64) * static_cast<size_t>(D))
          : nullptr;

  // 256 threads = 64 rows x 2 (gate/up) x 2 (k half 0/16) -> 16 weights/thread.
  const int32_t w_r = tid >> 2;          // 0..63
  const int32_t is_up = (tid >> 1) & 1;  // 0 or 1
  const int32_t w_c = (tid & 1) << 4;    // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  const int32_t rg = gr >> 1;
  const int32_t sr = ((gr & 1) << 1) | is_up;
  const int32_t l0_const = (w_c >> 3) & 2;
  const int32_t row_in_16 = lane & 15;

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t pf_w0 = 0u, pf_w1 = 0u;
  float pf_d = 0.0f;
  auto prefetch_w = [&](int32_t k0) __attribute__((always_inline)) {
    if constexpr (kIsIq2s) {
      dev_prefetch_iq2s_4row_soa_16(exp_ptr, d_slab, rg, sr, nb, k0, l0_const, w_valid, pf_w0, pf_w1, pf_d);
    } else {
      dev_prefetch_iq3s_4row_soa_16(exp_ptr, d_slab, rg, sr, nb, k0, l0_const, w_valid, pf_w0, pf_w1, pf_d);
    }
  };
  if (0 < D) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if constexpr (kBm == 128) {
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    }
    prefetch_w(0);
  }

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x0;
    if constexpr (kBm == 128) {
      *reinterpret_cast<uint4*>(&sX[x_r + 64][x_c]) = pf_x1;
    }
    uint16_t* dst16 = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
    if (w_valid) {
      if constexpr (kIsIq2s) {
        hip_gemm_moe::hip_kernels::dev_decode_iq2s_16_bf16_words(
            pf_w0, pf_w1, pf_d, l0_const, s_cb2, dst16);
      } else {
        hip_gemm_moe::hip_kernels::dev_decode_iq3s_16_bf16_words(
            pf_w0, pf_w1, pf_d, (k0 >> 5) & 7, l0_const, s_cb3, dst16);
      }
    } else {
      *reinterpret_cast<uint4*>(dst16) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < D) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if constexpr (kBm == 128) {
        if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      }
      prefetch_w(k0 + 32);
    }

    if (wm < cnt) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sWg[0][0], 40, wn, ks, lane);
        const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sWg[0][0], 40, wn + 16, ks, lane);
        const auto fu0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sWu[0][0], 40, wn, ks, lane);
        const auto fu1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sWu[0][0], 40, wn + 16, ks, lane);
#pragma unroll
        for (int32_t im = 0; im < kImTiles; ++im) {
          if (wm + im * 16 < cnt) {
            const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], 40, wm + im * 16, ks, lane);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg0, acc_g[im][0]);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg1, acc_g[im][1]);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu0, acc_u[im][0]);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu1, acc_u[im][1]);
          }
        }
#else
        const bf16_vec16_t fg0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWg[wn + row_in_16][ks]);
        const bf16_vec16_t fg1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWg[wn + 16 + row_in_16][ks]);
        const bf16_vec16_t fu0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWu[wn + row_in_16][ks]);
        const bf16_vec16_t fu1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sWu[wn + 16 + row_in_16][ks]);
#pragma unroll
        for (int32_t im = 0; im < kImTiles; ++im) {
          if (wm + im * 16 < cnt) {
            const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[wm + im * 16 + row_in_16][ks]);
            acc_g[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg0, acc_g[im][0]);
            acc_g[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fg1, acc_g[im][1]);
            acc_u[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu0, acc_u[im][0]);
            acc_u[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fu1, acc_u[im][1]);
          }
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
    for (int32_t im = 0; im < kImTiles; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) * static_cast<size_t>(logical_inter) +
                       static_cast<size_t>(gn)] =
              hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                  hip_gemm_moe::situ_f32(acc_g[im][in].v[i], acc_u[im][in].v[i], situ_beta, situ_lb));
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
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < kImTiles; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) * static_cast<size_t>(logical_inter) +
                         static_cast<size_t>(gn)] =
                hip_gemm_moe::hip_kernels::dev_f32_to_bf16(
                    hip_gemm_moe::situ_f32(acc_g[im][in][i], acc_u[im][in][i], situ_beta, situ_lb));
          }
        }
      }
    }
  }
#endif
}

// Unified Prefill W2 IQ3_S SOA WMMA (kBm = 64 or 128).
// Grid: ((D + 127) / 128, max_tickets, 1), Block: 256.
template <int32_t kBm>
__global__ void __launch_bounds__(256) k_vellum_moe_w2_iq3s_soa_wmma_bf16(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  static_assert(kBm == 64 || kBm == 128, "kBm must be 64 or 128");
  constexpr int32_t kImTiles = (kBm == 128) ? 4 : 2;

  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < kBm) ? tk.count : kBm;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * (16 * kImTiles);  // 64: 0,32; 128: 0,64
  const int32_t wn = (wave & 3) * 32;                // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ int32_t s_tok_slot[kBm];
  __shared__ alignas(16) uint16_t sX[kBm][32 + 8];
  __shared__ alignas(16) uint16_t sW[128][32 + 8];
  __shared__ alignas(16) uint32_t s_cb3[512];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  __syncthreads();

  const int32_t nb_stored = stored_dn_inter >> 8;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint16_t* d_slab = reinterpret_cast<const uint16_t*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq3SSoaBlk108Bytes);

  f32_vec8_t acc[kImTiles][2]{};
#pragma unroll
  for (int32_t im = 0; im < kImTiles; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const uint16_t* x_ptr0 =
      (x_r < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter))
                  : nullptr;
  const uint16_t* x_ptr1 =
      (kBm == 128 && (x_r + 64) < cnt)
          ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r + 64) * static_cast<size_t>(logical_inter))
          : nullptr;

  const int32_t w_r = tid >> 1;        // 0..127
  const int32_t w_c = (tid & 1) << 4;  // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const int32_t l0_const = (w_c >> 3) & 2;
  const int32_t row_in_16 = lane & 15;

  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t pf_w0 = 0u, pf_w1 = 0u;
  float pf_d = 0.0f;
  if (0 < logical_inter) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if constexpr (kBm == 128) {
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    }
    dev_prefetch_iq3s_4row_soa_16(exp_ptr, d_slab, gr >> 2, gr & 3, nb_stored, 0, l0_const, w_valid, pf_w0, pf_w1, pf_d);
  }

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x0;
    if constexpr (kBm == 128) {
      *reinterpret_cast<uint4*>(&sX[x_r + 64][x_c]) = pf_x1;
    }
    if (w_valid) {
      hip_gemm_moe::hip_kernels::dev_decode_iq3s_16_bf16_words(
          pf_w0, pf_w1, pf_d, (k0 >> 5) & 7, l0_const, s_cb3, &sW[w_r][w_c]);
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if constexpr (kBm == 128) {
        if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      }
      dev_prefetch_iq3s_4row_soa_16(
          exp_ptr, d_slab, gr >> 2, gr & 3, nb_stored, k0 + 32, l0_const, w_valid, pf_w0, pf_w1, pf_d);
    }

    if (wm < cnt) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 40, wn, ks, lane);
        const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], 40, wn + 16, ks, lane);
#pragma unroll
        for (int32_t im = 0; im < kImTiles; ++im) {
          if (wm + im * 16 < cnt) {
            const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], 40, wm + im * 16, ks, lane);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
          }
        }
#else
        const bf16_vec16_t fb0 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + row_in_16][ks]);
        const bf16_vec16_t fb1 = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
#pragma unroll
        for (int32_t im = 0; im < kImTiles; ++im) {
          if (wm + im * 16 < cnt) {
            const bf16_vec16_t fa = hip_gemm_moe::hip_kernels::ld_bf16_frag16(&sX[wm + im * 16 + row_in_16][ks]);
            acc[im][0] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
            acc[im][1] = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
          }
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
    for (int32_t im = 0; im < kImTiles; ++im) {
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
      for (int32_t im = 0; im < kImTiles; ++im) {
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

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::vellum_moe_soa
