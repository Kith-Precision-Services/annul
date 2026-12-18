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

#if !defined(__CUDACC__)
// Expand 4 packed uint8 IQ3_S codebook magnitudes into 4 packed FP16 values (uint2 = 8 bytes).
// Precomputing all 512 entries in LDS takes only 4 KiB and removes byte->FP16 conversion from inner loops!
__device__ __forceinline__ uint2 dev_u32_bytes_to_fp16x4(uint32_t g32) noexcept {
  const uint4 v = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(static_cast<uint64_t>(g32));
  return make_uint2(v.x, v.y);
}

// ---------------------------------------------------------------------------
// 3C-1. Decode/Verify/Draft W13 IQ2_S SOA LDS8 (256 threads, 32 logical rows/WG)
// Pre-expanded FP16x8 codebook in LDS (16 KiB) + packed FP16x8 X in LDS (zero redundant X loads,
// zero inner-loop byte-to-FP16 conversions, 2-rowgroup amortization, 2-deep weight prefetch).
// Grid: ((logical_inter + 31) / 32, max_tickets, 1), Block: 256.
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_vellum_moe_w13_iq2s_soa_fdot2_lds8(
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
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq2SW13SoaBlk80Bytes);

  if constexpr (kMaxCnt == 1) {
    // 21,504 B LDS <= 21,845 B (3 WGs/WGP), zero inner-loop barriers for D <= 2560 (nb <= 10).
    alignas(16) __shared__ uint4 s_cb[1024];
    alignas(16) __shared__ uint4 s_x_all[10][32];
#pragma unroll
    for (int32_t i = tid; i < 1024; i += 256) {
      s_cb[i] = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
    }
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D);
    const bool all_in_lds = (nb <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb; b += 8) {
        const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        s_x_all[b][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
            *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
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
      inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(s_cb[idx], sg, wd_out);
      return db;
    };

#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq2SW13SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);

      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      if (nb > 0) {
        uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb; ++b) {
          uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          if (b + 1 < nb) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq2SW13SoaGrp320Bytes;
            qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_x_all[b][lane];
          } else {
            const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
            xp4 = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
                *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wg);
            const float dbu = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu);
            ag0 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0);
            au0 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0);
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wg);
            const float dbu = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu);
            ag1 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1);
            au1 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1);
          }
          qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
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
        mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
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
  } s_x;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb[i] = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
  }
  auto decode_row_lds = [&](uint32_t qsg16, uint32_t meta16, uint32_t d16,
                            fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
    const uint32_t qh = meta16 & 0xffu;
    const uint32_t sc = (meta16 >> 8u) & 0xffu;
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     0.25f * (0.5f + static_cast<float>(hi_sc ? (sc >> 4u) : (sc & 0x0fu)));
    const uint32_t idx = (qsg16 & 0xffu) | ((qh << qh_shift) & 0x300u);
    const uint32_t sg = (qsg16 >> 8u) & 0xffu;
    inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(s_cb[idx], sg, wd_out);
    return db;
  };
  if (lim == 1) {
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D);
    const bool all_in_lds = (nb <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb; b += 8) {
        const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        s_x.all[b][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
            *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq2SW13SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      if (nb > 0) {
        uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb; ++b) {
          uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          if (b + 1 < nb) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq2SW13SoaGrp320Bytes;
            qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_x.all[b][lane];
          } else {
            const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
            xp4 = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
                *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wg);
            const float dbu = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu);
            ag0 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0);
            au0 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0);
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wg);
            const float dbu = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu);
            ag1 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1);
            au1 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1);
          }
          qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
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
        mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
      }
    }
    return;
  }
  if (tid < kMaxCnt) {
    s_slot[tid] = (tid < lim) ? bucket_slot[tk.bucket_start + tid] : 0;
  }
  const int32_t my_tok = (wave < lim) ? bucket_token[tk.bucket_start + wave] : 0;

  auto stage_x = [&](int32_t buf, int32_t blk) __attribute__((always_inline)) {
    if (wave < lim) {
      const float* xb = X + static_cast<size_t>(my_tok) * static_cast<size_t>(D) +
                        static_cast<size_t>(blk) * 256u + static_cast<size_t>(lane * 8);
      s_x.buf[buf][wave][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
  };

  if (nb > 0) stage_x(0, 0);
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float ag0[kRowSteps][kMaxCnt];
  float au0[kRowSteps][kMaxCnt];
  float ag1[kRowSteps][kMaxCnt];
  float au1[kRowSteps][kMaxCnt];
#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      ag0[rs][t] = 0.0f; au0[rs][t] = 0.0f; ag1[rs][t] = 0.0f; au1[rs][t] = 0.0f;
    }
  }

  const int32_t base_rg = static_cast<int32_t>(blockIdx.x) * (8 * kRowSteps) + wave;
  int32_t cur = 0;
#pragma unroll 1
  for (int32_t b = 0; b < nb; ++b) {
    if constexpr (kBufs == 2) {
      if (b + 1 < nb) stage_x(cur ^ 1, b + 1);
    }
#pragma unroll
    for (int32_t rs = 0; rs < kRowSteps; ++rs) {
      const int32_t rg = base_rg + rs * 8;
      if (rg * 2 < logical_inter) {
        const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
        const uint8_t* blk = exp_ptr + rgb * kIq2SW13SoaGrp320Bytes;
        const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
        const uint2 d4 = d_base[rgb];
        {
          fp16_vec2_t wg[4], wu[4];
          const float dbg = decode_row_lds(qsg4.x & 0xffffu, meta4.x & 0xffffu, d4.x & 0xffffu, wg);
          const float dbu = decode_row_lds(qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x.buf[cur][t][lane];
              ag0[rs][t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0[rs][t]);
              au0[rs][t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0[rs][t]);
            }
          }
        }
        {
          fp16_vec2_t wg[4], wu[4];
          const float dbg = decode_row_lds(qsg4.y & 0xffffu, meta4.y & 0xffffu, d4.y & 0xffffu, wg);
          const float dbu = decode_row_lds(qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x.buf[cur][t][lane];
              ag1[rs][t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1[rs][t]);
              au1[rs][t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1[rs][t]);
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
    const int32_t r0 = (base_rg + rs * 8) * 2;
    if (r0 >= logical_inter) continue;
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
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3C-2. Decode/Verify/Draft W13 IQ3_S SOA LDS8 (256 threads, 32 logical rows/WG)
// Pre-expanded FP16x4 codebook in LDS (ONLY 4 KiB!) -> full double-buffering even for c8
// at <=12.3 KiB LDS (4 WGs/WGP max occupancy!).
// Grid: ((logical_inter + 31) / 32, max_tickets, 1), Block: 256.
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_vellum_moe_w13_iq3s_soa_fdot2_lds8(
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
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq3SSoaBlk108Bytes);

  if constexpr (kMaxCnt == 1) {
    // 9,216 B LDS <= 16 KiB (4 WGs/WGP), zero inner-loop barriers for D <= 2560 (nb <= 10).
    alignas(16) __shared__ uint2 s_cb3_f16[512];
    alignas(16) __shared__ uint4 s_x_all[10][32];
#pragma unroll
    for (int32_t i = tid; i < 512; i += 256) {
      s_cb3_f16[i] = dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
    }
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D);
    const bool all_in_lds = (nb <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb; b += 8) {
        const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        s_x_all[b][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
            *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    auto decode_sr_lds = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16,
                             fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
      const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
      const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                       static_cast<float>(1u + 2u * nib);
      const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
      const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
      const uint2 a = s_cb3_f16[idx1];
      const uint2 b = s_cb3_f16[idx2];
      inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(make_uint4(a.x, a.y, b.x, b.y), sg, wd_out);
      return db;
    };

#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);

      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      if (nb > 0) {
        uint2 qs4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint32_t sg4 = reinterpret_cast<const uint32_t*>(grp_ptr + 256u)[lane];
        uint32_t qh4 = reinterpret_cast<const uint32_t*>(grp_ptr + 384u)[ib];
        uint32_t sc4 = reinterpret_cast<const uint32_t*>(grp_ptr + 416u)[ib >> 1];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb; ++b) {
          uint2 qs4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          uint32_t sg4_n = 0u, qh4_n = 0u, sc4_n = 0u;
          if (b + 1 < nb) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq3SSoaGrp432Bytes;
            qs4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            sg4_n = reinterpret_cast<const uint32_t*>(blk_n + 256u)[lane];
            qh4_n = reinterpret_cast<const uint32_t*>(blk_n + 384u)[ib];
            sc4_n = reinterpret_cast<const uint32_t*>(blk_n + 416u)[ib >> 1];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_x_all[b][lane];
          } else {
            const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
            xp4 = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
                *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wg);
            const float dbu = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wu);
            ag0 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0);
            au0 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0);
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wg);
            const float dbu = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wu);
            ag1 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1);
            au1 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1);
          }
          qs4 = qs4_n; sg4 = sg4_n; qh4 = qh4_n; sc4 = sc4_n; d4 = d4_n;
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
        mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
      }
    }
    return;
  }

  constexpr int32_t kRowSteps = 2;
  // 4 KiB codebook + double-buffered s_x (4 KiB for c4, 8 KiB for c8) <= 12.3 KiB -> 4 WGs/WGP!
  alignas(16) __shared__ uint2 s_cb3_f16[512];
  __shared__ union {
    alignas(16) uint4 buf[2][kMaxCnt][32];
    alignas(16) uint4 all[10][32];
  } s_x;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_f16[i] = dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
  }
  auto decode_sr_lds = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16,
                           fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
    const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     static_cast<float>(1u + 2u * nib);
    const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
    const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
    const uint2 a = s_cb3_f16[idx1];
    const uint2 b = s_cb3_f16[idx2];
    inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(make_uint4(a.x, a.y, b.x, b.y), sg, wd_out);
    return db;
  };
  if (lim == 1) {
    const int32_t m0 = bucket_token[tk.bucket_start];
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* xm = X + static_cast<size_t>(m0) * static_cast<size_t>(D);
    const bool all_in_lds = (nb <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb; b += 8) {
        const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
        s_x.all[b][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
            *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      if (nb > 0) {
        uint2 qs4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint32_t sg4 = reinterpret_cast<const uint32_t*>(grp_ptr + 256u)[lane];
        uint32_t qh4 = reinterpret_cast<const uint32_t*>(grp_ptr + 384u)[ib];
        uint32_t sc4 = reinterpret_cast<const uint32_t*>(grp_ptr + 416u)[ib >> 1];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb; ++b) {
          uint2 qs4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          uint32_t sg4_n = 0u, qh4_n = 0u, sc4_n = 0u;
          if (b + 1 < nb) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq3SSoaGrp432Bytes;
            qs4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            sg4_n = reinterpret_cast<const uint32_t*>(blk_n + 256u)[lane];
            qh4_n = reinterpret_cast<const uint32_t*>(blk_n + 384u)[ib];
            sc4_n = reinterpret_cast<const uint32_t*>(blk_n + 416u)[ib >> 1];
            d4_n = d_ptr[b + 1];
          }
          uint4 xp4;
          if (all_in_lds) {
            xp4 = s_x.all[b][lane];
          } else {
            const float* xb = xm + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
            xp4 = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
                *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wg);
            const float dbu = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wu);
            ag0 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0);
            au0 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0);
          }
          {
            fp16_vec2_t wg[4], wu[4];
            const float dbg = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wg);
            const float dbu = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wu);
            ag1 = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1);
            au1 = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1);
          }
          qs4 = qs4_n; sg4 = sg4_n; qh4 = qh4_n; sc4 = sc4_n; d4 = d4_n;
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
        mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1, au1, situ_beta, situ_lb);
      }
    }
    return;
  }
  if (tid < kMaxCnt) {
    s_slot[tid] = (tid < lim) ? bucket_slot[tk.bucket_start + tid] : 0;
  }
  const int32_t my_tok = (wave < lim) ? bucket_token[tk.bucket_start + wave] : 0;

  auto stage_x = [&](int32_t buf, int32_t blk) __attribute__((always_inline)) {
    if (wave < lim) {
      const float* xb = X + static_cast<size_t>(my_tok) * static_cast<size_t>(D) +
                        static_cast<size_t>(blk) * 256u + static_cast<size_t>(lane * 8);
      s_x.buf[buf][wave][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
  };

  if (nb > 0) stage_x(0, 0);
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float ag0[kRowSteps][kMaxCnt];
  float au0[kRowSteps][kMaxCnt];
  float ag1[kRowSteps][kMaxCnt];
  float au1[kRowSteps][kMaxCnt];
#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
#pragma unroll
    for (int32_t t = 0; t < kMaxCnt; ++t) {
      ag0[rs][t] = 0.0f; au0[rs][t] = 0.0f; ag1[rs][t] = 0.0f; au1[rs][t] = 0.0f;
    }
  }

  const int32_t base_rg = static_cast<int32_t>(blockIdx.x) * (8 * kRowSteps) + wave;
  int32_t cur = 0;
#pragma unroll 1
  for (int32_t b = 0; b < nb; ++b) {
    if (b + 1 < nb) stage_x(cur ^ 1, b + 1);
#pragma unroll
    for (int32_t rs = 0; rs < kRowSteps; ++rs) {
      const int32_t rg = base_rg + rs * 8;
      if (rg * 2 < logical_inter) {
        const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b);
        const uint8_t* blk = exp_ptr + rgb * kIq3SSoaGrp432Bytes;
        const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
        const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
        const uint2 d4 = d_base[rgb];
        {
          fp16_vec2_t wg[4], wu[4];
          const float dbg = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wg);
          const float dbu = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wu);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x.buf[cur][t][lane];
              ag0[rs][t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag0[rs][t]);
              au0[rs][t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au0[rs][t]);
            }
          }
        }
        {
          fp16_vec2_t wg[4], wu[4];
          const float dbg = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wg);
          const float dbu = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wu);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x.buf[cur][t][lane];
              ag1[rs][t] = fmaf(dbg, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg, xp4), ag1[rs][t]);
              au1[rs][t] = fmaf(dbu, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu, xp4), au1[rs][t]);
            }
          }
        }
      }
    }
    if (b + 1 < nb) {
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
      cur ^= 1;
    }
  }

#pragma unroll
  for (int32_t rs = 0; rs < kRowSteps; ++rs) {
    const int32_t r0 = (base_rg + rs * 8) * 2;
    if (r0 >= logical_inter) continue;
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
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(g1v, u1v, situ_beta, situ_lb);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3C-3. Decode/Verify/Draft W2 IQ3_S SOA LDS8 (256 threads, 64 output rows/WG)
// Pre-expanded FP16x4 codebook in LDS (4 KiB) + double-buffered packed FP16x8 mid_in (<=12.3 KiB -> 4 WGs/WGP!).
// Grid: ((D + 63) / 64, max_tickets, 1), Block: 256.
// ---------------------------------------------------------------------------
template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_vellum_moe_w2_iq3s_soa_fdot2_lds8(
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
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq3SSoaBlk108Bytes);

  auto load_mid_u4 = [&](const float* mt, int32_t blk) __attribute__((always_inline)) -> uint4 {
    const int32_t col = (blk << 8) + (lane << 3);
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
    return inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(x0, x1);
  };

  if constexpr (kMaxCnt == 1) {
    alignas(16) __shared__ uint2 s_cb3_f16[512];
    alignas(16) __shared__ uint4 s_mid_all[10][32];
#pragma unroll
    for (int32_t i = tid; i < 512; i += 256) {
      s_cb3_f16[i] = dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
    }
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* mt = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    const bool all_in_lds = (nb_logic <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb_logic; b += 8) {
        s_mid_all[b][lane] = load_mid_u4(mt, b);
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    auto decode_sr_lds = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16,
                             fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
      const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
      const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                       static_cast<float>(1u + 2u * nib);
      const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
      const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
      const uint2 a = s_cb3_f16[idx1];
      const uint2 b = s_cb3_f16[idx2];
      inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(make_uint4(a.x, a.y, b.x, b.y), sg, wd_out);
      return db;
    };

#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);

      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      if (nb_logic > 0) {
        uint2 qs4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint32_t sg4 = reinterpret_cast<const uint32_t*>(grp_ptr + 256u)[lane];
        uint32_t qh4 = reinterpret_cast<const uint32_t*>(grp_ptr + 384u)[ib];
        uint32_t sc4 = reinterpret_cast<const uint32_t*>(grp_ptr + 416u)[ib >> 1];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb_logic; ++b) {
          uint2 qs4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          uint32_t sg4_n = 0u, qh4_n = 0u, sc4_n = 0u;
          if (b + 1 < nb_logic) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq3SSoaGrp432Bytes;
            qs4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            sg4_n = reinterpret_cast<const uint32_t*>(blk_n + 256u)[lane];
            qh4_n = reinterpret_cast<const uint32_t*>(blk_n + 384u)[ib];
            sc4_n = reinterpret_cast<const uint32_t*>(blk_n + 416u)[ib >> 1];
            d4_n = d_ptr[b + 1];
          }
          const uint4 xp4 = all_in_lds ? s_mid_all[b][lane] : load_mid_u4(mt, b);
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wd1);
            acc0 = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc0);
            acc1 = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc1);
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wd3);
            acc2 = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc2);
            acc3 = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc3);
          }
          qs4 = qs4_n; sg4 = sg4_n; qh4 = qh4_n; sc4 = sc4_n; d4 = d4_n;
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
  alignas(16) __shared__ uint2 s_cb3_f16[512];
  __shared__ union {
    alignas(16) uint4 buf[2][kMaxCnt][32];
    alignas(16) uint4 all[10][32];
  } s_mid;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_f16[i] = dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
  }
  auto decode_sr_lds = [&](uint32_t q12, uint32_t sg, uint32_t qh, uint32_t sb, uint32_t d16,
                           fp16_vec2_t wd_out[4]) __attribute__((always_inline)) -> float {
    const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0fu);
    const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                     static_cast<float>(1u + 2u * nib);
    const uint32_t idx1 = (q12 & 0xffu) | ((qh << qh_sh1) & 0x100u);
    const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
    const uint2 a = s_cb3_f16[idx1];
    const uint2 b = s_cb3_f16[idx2];
    inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(make_uint4(a.x, a.y, b.x, b.y), sg, wd_out);
    return db;
  };
  if (lim == 1) {
    const int32_t slot0 = bucket_slot[tk.bucket_start];
    const float* mt = mid_in + static_cast<size_t>(slot0) * static_cast<size_t>(logical_inter);
    const bool all_in_lds = (nb_logic <= 10);
    if (all_in_lds) {
      for (int32_t b = wave; b < nb_logic; b += 8) {
        s_mid.all[b][lane] = load_mid_u4(mt, b);
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();
#pragma unroll 1
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 16 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      if (nb_logic > 0) {
        uint2 qs4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
        uint32_t sg4 = reinterpret_cast<const uint32_t*>(grp_ptr + 256u)[lane];
        uint32_t qh4 = reinterpret_cast<const uint32_t*>(grp_ptr + 384u)[ib];
        uint32_t sc4 = reinterpret_cast<const uint32_t*>(grp_ptr + 416u)[ib >> 1];
        uint2 d4 = d_ptr[0];
#pragma unroll 1
        for (int32_t b = 0; b < nb_logic; ++b) {
          uint2 qs4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
          uint32_t sg4_n = 0u, qh4_n = 0u, sc4_n = 0u;
          if (b + 1 < nb_logic) {
            const uint8_t* blk_n = grp_ptr + static_cast<size_t>(b + 1) * kIq3SSoaGrp432Bytes;
            qs4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
            sg4_n = reinterpret_cast<const uint32_t*>(blk_n + 256u)[lane];
            qh4_n = reinterpret_cast<const uint32_t*>(blk_n + 384u)[ib];
            sc4_n = reinterpret_cast<const uint32_t*>(blk_n + 416u)[ib >> 1];
            d4_n = d_ptr[b + 1];
          }
          const uint4 xp4 = all_in_lds ? s_mid.all[b][lane] : load_mid_u4(mt, b);
          {
            fp16_vec2_t wd0[4], wd1[4];
            const float db0 = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wd0);
            const float db1 = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wd1);
            acc0 = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc0);
            acc1 = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc1);
          }
          {
            fp16_vec2_t wd2[4], wd3[4];
            const float db2 = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wd2);
            const float db3 = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wd3);
            acc2 = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc2);
            acc3 = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc3);
          }
          qs4 = qs4_n; sg4 = sg4_n; qh4 = qh4_n; sc4 = sc4_n; d4 = d4_n;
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
      s_mid.buf[buf][wave][lane] = load_mid_u4(mt, blk);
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
    if (b + 1 < nb_logic) stage_mid(cur ^ 1, b + 1);
#pragma unroll
    for (int32_t rs = 0; rs < kRowSteps; ++rs) {
      const int32_t rg = base_rg + rs * 8;
      if (rg * 4 < D) {
        const size_t rgb = static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b);
        const uint8_t* blk = exp_ptr + rgb * kIq3SSoaGrp432Bytes;
        const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
        const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
        const uint2 d4 = d_base[rgb];
        {
          fp16_vec2_t wd0[4], wd1[4];
          const float db0 = decode_sr_lds(qs4.x & 0xffffu, sg4 & 0xffu, qh4 & 0xffu, sc4 & 0xffu, d4.x & 0xffffu, wd0);
          const float db1 = decode_sr_lds(qs4.x >> 16u, (sg4 >> 8u) & 0xffu, (qh4 >> 8u) & 0xffu, (sc4 >> 8u) & 0xffu, d4.x >> 16u, wd1);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_mid.buf[cur][t][lane];
              acc[rs][0][t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), acc[rs][0][t]);
              acc[rs][1][t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), acc[rs][1][t]);
            }
          }
        }
        {
          fp16_vec2_t wd2[4], wd3[4];
          const float db2 = decode_sr_lds(qs4.y & 0xffffu, (sg4 >> 16u) & 0xffu, (qh4 >> 16u) & 0xffu, (sc4 >> 16u) & 0xffu, d4.y & 0xffffu, wd2);
          const float db3 = decode_sr_lds(qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wd3);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_mid.buf[cur][t][lane];
              acc[rs][2][t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), acc[rs][2][t]);
              acc[rs][3][t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), acc[rs][3][t]);
            }
          }
        }
      }
    }
    if (b + 1 < nb_logic) {
      hip_gemm_moe::hip_kernels::lds_wg_barrier();
      cur ^= 1;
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

// ---------------------------------------------------------------------------
// 3E. Direct Lattice blk128 INT4 WMMA Prefill Kernels (IQ2_S W13, IQ3_S W13/W2)
// ---------------------------------------------------------------------------

// Shared helper: load one 128-elem half-block of IQ3_S 4-row SOA (32 groups x 4 raw rows)
// into per-WG staging buffers using 256 threads (1 coalesced uint4/thread for qs + half-threads for sg).
__device__ __forceinline__ void dev_stage_iq3s_half128_lds(
    const uint8_t* __restrict__ exp_ptr,
    const uint2* __restrict__ d_slab_u2,
    int32_t rg_glob,
    int32_t nb_stored,
    int32_t sb,
    int32_t half_blk,  // 0 or 1
    int32_t sub_rg,    // 0..31
    int32_t sub_u4,    // 0..7
    bool rg_valid,
    uint4 s_qs[32][8],
    uint4 s_sg[32][4],
    uint32_t s_qh[32][4],
    uint32_t s_sc[32][4],
    uint2 s_d[32]) noexcept {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t qs_swz = sub_u4 ^ ((sub_rg & 3) << 1);
  if (rg_valid) {
    const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb_stored) + static_cast<size_t>(sb);
    const uint8_t* blk432 = exp_ptr + rgb * kIq3SSoaGrp432Bytes;
    const uint4* qs_u4 = reinterpret_cast<const uint4*>(blk432 + static_cast<size_t>(half_blk) * 128u);
    s_qs[sub_rg][qs_swz] = qs_u4[sub_u4];
    if (sub_u4 < 4) {
      const uint4* sg_u4 = reinterpret_cast<const uint4*>(blk432 + 256u + static_cast<size_t>(half_blk) * 64u);
      s_sg[sub_rg][sub_u4 ^ (sub_rg & 3)] = sg_u4[sub_u4];
    } else {
      const int32_t s_idx = sub_u4 - 4;  // 0..3
      const uint32_t* qh_u32 = reinterpret_cast<const uint32_t*>(blk432 + 384u + static_cast<size_t>(half_blk) * 16u);
      s_qh[sub_rg][s_idx] = qh_u32[s_idx];
      if (half_blk == 0) {
        const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(blk432 + 416u);
        s_sc[sub_rg][s_idx] = sc_u32[s_idx];
        if (s_idx == 0) s_d[sub_rg] = d_slab_u2[rgb];
      }
    }
  } else {
    s_qs[sub_rg][qs_swz] = z4;
    if (sub_u4 < 4) {
      s_sg[sub_rg][sub_u4 ^ (sub_rg & 3)] = z4;
    } else {
      const int32_t s_idx = sub_u4 - 4;
      s_qh[sub_rg][s_idx] = 0u;
      if (half_blk == 0) {
        s_sc[sub_rg][s_idx] = 0u;
        if (s_idx == 0) s_d[sub_rg] = make_uint2(0u, 0u);
      }
    }
  }
}

// Shared helper: decode one 32-weight IQ3_S sub-block (s in 0..3) from staged LDS into 1 uint4.
__device__ __forceinline__ uint4 dev_decode_iq3s_sub32_i4(
    const uint4 s_qs[32][8],
    const uint4 s_sg[32][4],
    const uint32_t s_qh[32][4],
    const uint32_t s_sc[32][4],
    const uint32_t s_cb3_sel[512],
    const uint2 s_qlut3[256],
    const uint16_t s_nmask1[16],
    int32_t w_rg_loc,
    int32_t w_sr,
    int32_t s,
    int32_t half_blk,
    float d_reg,
    float& out_sw128) noexcept {
  const int32_t ip0 = half_blk << 1;  // 0 or 2
  const uint32_t sb0 = (s_sc[w_rg_loc][ip0] >> (w_sr * 8)) & 0xffu;
  const uint32_t sb1 = (s_sc[w_rg_loc][ip0 + 1] >> (w_sr * 8)) & 0xffu;
  const uint32_t n0 = sb0 & 0x0fu;
  const uint32_t n1 = sb0 >> 4u;
  const uint32_t n2 = sb1 & 0x0fu;
  const uint32_t n3 = sb1 >> 4u;
  uint32_t max_nib = (n0 > n1) ? n0 : n1;
  if (n2 > max_nib) max_nib = n2;
  if (n3 > max_nib) max_nib = n3;
  out_sw128 = d_reg * static_cast<float>(1u + 2u * max_nib) * tq_kv::kD4Iq3sBlk128Int4SubScale;
  const uint32_t lut_row = max_nib << 4u;
  const uint32_t nib_s = (s < 2) ? ((s == 0) ? n0 : n1) : ((s == 2) ? n2 : n3);
  const uint2 ql = s_qlut3[lut_row | nib_s];
  const uint32_t qh = (s_qh[w_rg_loc][s] >> (w_sr * 8)) & 0xffu;
  const uint32_t sg_w = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][s ^ (w_rg_loc & 3)])[0];
  const uint32_t sg_w1 = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][s ^ (w_rg_loc & 3)])[1];
  const uint32_t sg_w2 = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][s ^ (w_rg_loc & 3)])[2];
  const uint32_t sg_w3 = reinterpret_cast<const uint32_t*>(&s_sg[w_rg_loc][s ^ (w_rg_loc & 3)])[3];

  const uint16_t* q16_0 = reinterpret_cast<const uint16_t*>(
      &s_qs[w_rg_loc][(s << 1) ^ ((w_rg_loc & 3) << 1)]);
  const uint16_t* q16_1 = reinterpret_cast<const uint16_t*>(
      &s_qs[w_rg_loc][((s << 1) | 1) ^ ((w_rg_loc & 3) << 1)]);

  auto dec8 = [&](uint32_t q12, uint32_t sg_byte, uint32_t sh1, uint32_t sh2)
      __attribute__((always_inline)) -> uint32_t {
    const uint32_t idx1 = (q12 & 0xffu) | ((qh << sh1) & 0x100u);
    const uint32_t idx2 = (q12 >> 8u) | ((qh << sh2) & 0x100u);
    const uint32_t sm1 = static_cast<uint32_t>(s_nmask1[sg_byte & 15u]) |
                         (static_cast<uint32_t>(s_nmask1[sg_byte >> 4u]) << 16u);
    return tq_kv::dev_d4_iq3s_scale_sign_i4(s_cb3_sel[idx1], s_cb3_sel[idx2], ql, sm1);
  };

  const uint32_t w0 = dec8(static_cast<uint32_t>(q16_0[w_sr]), (sg_w >> (w_sr * 8)) & 0xffu, 8u, 7u);
  const uint32_t w1 = dec8(static_cast<uint32_t>(q16_0[4 + w_sr]), (sg_w1 >> (w_sr * 8)) & 0xffu, 6u, 5u);
  const uint32_t w2 = dec8(static_cast<uint32_t>(q16_1[w_sr]), (sg_w2 >> (w_sr * 8)) & 0xffu, 4u, 3u);
  const uint32_t w3 = dec8(static_cast<uint32_t>(q16_1[4 + w_sr]), (sg_w3 >> (w_sr * 8)) & 0xffu, 2u, 1u);
  return make_uint4(w0, w1, w2, w3);
}

// Shared helper: decode 64 IQ3_S weights (2 sub-blocks s = (w_half<<1)+0..1) from staged LDS.
__device__ __forceinline__ void dev_decode_iq3s_half64_i4(
    const uint4 s_qs[32][8],
    const uint4 s_sg[32][4],
    const uint32_t s_qh[32][4],
    const uint32_t s_sc[32][4],
    const uint32_t s_cb3_sel[512],
    const uint2 s_qlut3[256],
    const uint16_t s_nmask1[16],
    int32_t w_rg_loc,
    int32_t w_sr,
    int32_t w_half,
    int32_t half_blk,
    float d_reg,
    float& out_sw128,
    uint4& out_w0,
    uint4& out_w1) noexcept {
  out_w0 = dev_decode_iq3s_sub32_i4(
      s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
      w_rg_loc, w_sr, w_half << 1, half_blk, d_reg, out_sw128);
  float unused_sw = 0.0f;
  out_w1 = dev_decode_iq3s_sub32_i4(
      s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
      w_rg_loc, w_sr, (w_half << 1) | 1, half_blk, d_reg, unused_sw);
}

// 3E-1. Direct E8-Lattice blk128 INT4 WMMA Prefill W13 IQ2_S SoA (kBk=128).
// 64 Gate + 64 Up = 128 weight rows/WG (32 4-row SOA groups), lossless {8,25,43}->{1,3,5}
// 3E-1. Direct E8 blk128 INT4 WMMA Prefill W13 IQ2_S SoA (kBk=128, kBm in {128, 256}).
// Shared template helper: kBm=256 reuses decoded sWg/sWu across 2x128 token sub-tiles (2x less weight DRAM + ALU decode!).
// Total LDS = 28,448 B <= 32 KiB (4 WGs/WGP), direct BF16 SiTU epilogue.
template <int32_t kBm>
__device__ __forceinline__ void vellum_moe_w13_iq2s_soa_tq4_i4_wmma_impl(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if defined(__gfx1151__)
  static_assert(kBm == 128 || kBm == 256, "kBm must be 128 or 256");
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

  // Total LDS: 28,448 B (kBm=128, 256t) or 37,152 B (kBm=256, 512t -> 16 waves/CU, 0 spills!).
  alignas(16) __shared__ uint4 sX[kBm][4];
  alignas(16) __shared__ uint4 sWg[64][4];
  alignas(16) __shared__ uint4 sWu[64][4];
  alignas(16) __shared__ float sSx[kBm];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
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

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq2SW13SoaBlk80Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;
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
  const int32_t tok1 = (xr0 + kHalfM < cnt) ? bucket_tok[tk.bucket_start + xr0 + kHalfM] : -1;
  const int32_t tok_s0 = (tid < kBm && tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const bool stage_thread = (kThreads == 256) || (tid < 256);
  const int32_t tid256 = tid & 255;
  const int32_t sub_rg = tid256 >> 3;
  const int32_t sub_u4 = tid256 & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = stage_thread && ((rg_glob << 1) < logical_inter);
  const int32_t qsg_st_swiz = sub_u4 ^ ((sub_rg & 3) << 1);
  const int32_t meta_st_swiz = sub_u4 ^ (sub_rg & 7);

  // When kThreads==512, ALL 512 threads decode 1 uint4 each (0 idle waves, 2x decode speed!).
  const int32_t is_up = (kThreads == 512) ? (tid >> 8) : (tid >> 7);
  const int32_t w_r = (kThreads == 512) ? ((tid >> 2) & 63) : ((tid >> 1) & 63);
  const int32_t w_sub = (kThreads == 512) ? (tid & 3) : (tid & 1);
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    if (stage_thread) {
      if (rg_valid) {
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW13SoaGrp320Bytes;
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
      if (w_sub == 0) {
        const float sw128 = d_reg * (0.5f + static_cast<float>(max_ls)) * tq_kv::kE8Blk128Int4SubScale;
        if (is_up) sSwu[w_r] = sw128;
        else sSwg[w_r] = sw128;
      }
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
        const int32_t w_swz = s ^ (w_r & 3);
        if (is_up) sWu[w_r][w_swz] = make_uint4(w0, w1, w2, w3);
        else sWg[w_r][w_swz] = make_uint4(w0, w1, w2, w3);
      };
      if constexpr (kThreads == 512) {
        emit_sub(w_sub, qw_a);
      } else {
        emit_sub(w_sub << 1, qw_a);
        emit_sub((w_sub << 1) | 1, qw_b);
      }
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      if constexpr (kThreads == 512) {
        const int32_t s0 = w_sub ^ (w_r & 3);
        if (is_up) sWu[w_r][s0] = z4;
        else sWg[w_r][s0] = z4;
      } else {
        const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
        const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
        if (is_up) { sWu[w_r][s0] = z4; sWu[w_r][s1] = z4; }
        else { sWg[w_r][s0] = z4; sWg[w_r][s1] = z4; }
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    uint4 pf_qsg = z4;
    uint2 pf_meta = make_uint2(0u, 0u);
    uint2 pf_d = make_uint2(0u, 0u);
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (rg_valid) {
        const int32_t sb_next = nb_b >> 1;
        const int32_t ib_next = (nb_b & 1) << 2;
        const size_t rgb = static_cast<size_t>(rg_glob) * static_cast<size_t>(nb) + static_cast<size_t>(sb_next);
        const uint8_t* blk320 = exp_ptr + rgb * kIq2SW13SoaGrp320Bytes;
        pf_qsg = reinterpret_cast<const uint4*>(blk320 + static_cast<size_t>(ib_next) * 32u)[sub_u4];
        if (ib_next == 0) {
          pf_meta = reinterpret_cast<const uint2*>(blk320 + 256u)[sub_u4];
          if (sub_u4 == 0) pf_d = d_slab_u2[rgb];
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

  const int32_t gn = tile_n + wn + col16;
  if (gn < logical_inter && wm < cnt) {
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
  (void)iq2s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D; (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

__global__ void __launch_bounds__(256) k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma128x128(
    const uint8_t* __restrict__ gu_soa_base, size_t gu_expert_stride, const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb, uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens, int32_t D, int32_t logical_inter, float situ_beta, float situ_lb) {
  vellum_moe_w13_iq2s_soa_tq4_i4_wmma_impl<128>(
      gu_soa_base, gu_expert_stride, X_i4_128, tickets, bucket_tok, iq2s_cb, mid_out_bf16,
      M_tokens, D, logical_inter, situ_beta, situ_lb);
}

__global__ void __launch_bounds__(512) k_vellum_moe_w13_iq2s_soa_tq4_i4_wmma256x128(
    const uint8_t* __restrict__ gu_soa_base, size_t gu_expert_stride, const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_tok,
    const uint64_t* __restrict__ iq2s_cb, uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens, int32_t D, int32_t logical_inter, float situ_beta, float situ_lb) {
  vellum_moe_w13_iq2s_soa_tq4_i4_wmma_impl<256>(
      gu_soa_base, gu_expert_stride, X_i4_128, tickets, bucket_tok, iq2s_cb, mid_out_bf16,
      M_tokens, D, logical_inter, situ_beta, situ_lb);
}

// 3E-2. Direct D4 Odd-Lattice blk128 INT4 WMMA Prefill W13 IQ3_S SoA (kBk=128, kBm in {128, 256}).
// Total LDS = 28,960 B <= 32 KiB (4 WGs/WGP).
template <int32_t kBm>
__device__ __forceinline__ void vellum_moe_w13_iq3s_soa_tq4_i4_wmma_impl(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
#if defined(__gfx1151__)
  static_assert(kBm == 128 || kBm == 256, "kBm must be 128 or 256");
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
  alignas(16) __shared__ uint4 sWg[64][4];
  alignas(16) __shared__ uint4 sWu[64][4];
  alignas(16) __shared__ float sSx[kBm];
  alignas(16) __shared__ float sSwg[64];
  alignas(16) __shared__ float sSwu[64];
  alignas(16) __shared__ uint4 s_qs[32][8];
  alignas(16) __shared__ uint4 s_sg[32][4];
  alignas(16) __shared__ uint32_t s_qh[32][4];
  alignas(16) __shared__ uint32_t s_sc[32][4];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += kThreads) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  if (tid < 256) {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb = D >> 8;
  const int32_t nblk = D >> 7;
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) * kIq3SSoaBlk108Bytes);
  const uint4* X_i4 = reinterpret_cast<const uint4*>(X_i4_128);
  const float* Sx = reinterpret_cast<const float*>(X_i4_128 + tq_kv::tq4_fwht128_q_bytes(M_tokens, D));

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 16;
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
  const int32_t tok1 = (xr0 + kHalfM < cnt) ? bucket_tok[tk.bucket_start + xr0 + kHalfM] : -1;
  const int32_t tok_s0 = (tid < kBm && tid < cnt) ? bucket_tok[tk.bucket_start + tid] : -1;
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const bool stage_thread = (kThreads == 256) || (tid < 256);
  const int32_t tid256 = tid & 255;
  const int32_t sub_rg = tid256 >> 3;
  const int32_t sub_u4 = tid256 & 7;
  const int32_t rg_glob = (tile_n >> 1) + sub_rg;
  const bool rg_valid = stage_thread && ((rg_glob << 1) < logical_inter);

  const int32_t is_up = (kThreads == 512) ? (tid >> 8) : (tid >> 7);
  const int32_t w_r = (kThreads == 512) ? ((tid >> 2) & 63) : ((tid >> 1) & 63);
  const int32_t w_sub = (kThreads == 512) ? (tid & 3) : (tid & 1);
  const int32_t w_rg_loc = w_r >> 1;
  const int32_t w_sr = ((w_r & 1) << 1) | is_up;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x0 = z4, pf_x1 = z4;
  float pf_sx = 0.0f;
  if (0 < nblk) {
    if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + static_cast<size_t>(xc4)];
    if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk)];
    if (stage_thread) {
      dev_stage_iq3s_half128_lds(
          exp_ptr, d_slab_u2, rg_glob, nb, 0, 0, sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + kHalfM][x_swz] = pf_x1;
    if (tid < kBm) sSx[tid] = pf_sx;

    if (w_valid) {
      float sw128 = 0.0f;
      if constexpr (kThreads == 512) {
        const uint4 wv = dev_decode_iq3s_sub32_i4(
            s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
            w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128);
        if (w_sub == 0) {
          if (is_up) sSwu[w_r] = sw128;
          else sSwg[w_r] = sw128;
        }
        const int32_t s0 = w_sub ^ (w_r & 3);
        if (is_up) sWu[w_r][s0] = wv;
        else sWg[w_r][s0] = wv;
      } else {
        uint4 w0, w1;
        dev_decode_iq3s_half64_i4(
            s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
            w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128, w0, w1);
        if (w_sub == 0) {
          if (is_up) sSwu[w_r] = sw128;
          else sSwg[w_r] = sw128;
        }
        const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
        const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
        if (is_up) { sWu[w_r][s0] = w0; sWu[w_r][s1] = w1; }
        else { sWg[w_r][s0] = w0; sWg[w_r][s1] = w1; }
      }
    } else {
      if (w_sub == 0) {
        if (is_up) sSwu[w_r] = 0.0f;
        else sSwg[w_r] = 0.0f;
      }
      if constexpr (kThreads == 512) {
        const int32_t s0 = w_sub ^ (w_r & 3);
        if (is_up) sWu[w_r][s0] = z4;
        else sWg[w_r][s0] = z4;
      } else {
        const int32_t s0 = ((w_sub << 1) + 0) ^ (w_r & 3);
        const int32_t s1 = ((w_sub << 1) + 1) ^ (w_r & 3);
        if (is_up) { sWu[w_r][s0] = z4; sWu[w_r][s1] = z4; }
        else { sWg[w_r][s0] = z4; sWg[w_r][s1] = z4; }
      }
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    const int32_t nb_b = b + 1;
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (tok0 >= 0) pf_x0 = X_i4[static_cast<size_t>(tok0) * stride_u4 + b_off];
      if (tok1 >= 0) pf_x1 = X_i4[static_cast<size_t>(tok1) * stride_u4 + b_off];
      if (tok_s0 >= 0) pf_sx = Sx[static_cast<size_t>(tok_s0) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (stage_thread) {
        dev_stage_iq3s_half128_lds(
            exp_ptr, d_slab_u2, rg_glob, nb, nb_b >> 1, nb_b & 1,
            sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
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
    if (nb_b < nblk) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }

  const int32_t gn = tile_n + wn + col16;
  if (gn < logical_inter && wm < cnt) {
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
  (void)iq3s_cb; (void)mid_out_bf16; (void)M_tokens; (void)D; (void)logical_inter; (void)situ_beta; (void)situ_lb;
#endif
}

__global__ void __launch_bounds__(256) k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma128x128(
    const uint8_t* __restrict__ gu_soa_base, size_t gu_expert_stride, const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb, uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens, int32_t D, int32_t logical_inter, float situ_beta, float situ_lb) {
  vellum_moe_w13_iq3s_soa_tq4_i4_wmma_impl<128>(
      gu_soa_base, gu_expert_stride, X_i4_128, tickets, bucket_tok, iq3s_cb, mid_out_bf16,
      M_tokens, D, logical_inter, situ_beta, situ_lb);
}

__global__ void __launch_bounds__(512) k_vellum_moe_w13_iq3s_soa_tq4_i4_wmma256x128(
    const uint8_t* __restrict__ gu_soa_base, size_t gu_expert_stride, const uint8_t* __restrict__ X_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_tok,
    const uint32_t* __restrict__ iq3s_cb, uint16_t* __restrict__ mid_out_bf16,
    int32_t M_tokens, int32_t D, int32_t logical_inter, float situ_beta, float situ_lb) {
  vellum_moe_w13_iq3s_soa_tq4_i4_wmma_impl<256>(
      gu_soa_base, gu_expert_stride, X_i4_128, tickets, bucket_tok, iq3s_cb, mid_out_bf16,
      M_tokens, D, logical_inter, situ_beta, situ_lb);
}

// 3E-3. Direct D4 Odd-Lattice blk128 INT4 WMMA Prefill W2 IQ3_S SoA (kBk=128, kBm in {128, 256}).
// Total LDS = 28,960 B <= 32 KiB (4 WGs/WGP).
template <int32_t kBm>
__device__ __forceinline__ void vellum_moe_w2_iq3s_soa_tq4_i4_wmma_impl(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
#if defined(__gfx1151__)
  static_assert(kBm == 128 || kBm == 256, "kBm must be 128 or 256");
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
  alignas(16) __shared__ uint4 s_qs[32][8];
  alignas(16) __shared__ uint4 s_sg[32][4];
  alignas(16) __shared__ uint32_t s_qh[32][4];
  alignas(16) __shared__ uint32_t s_sc[32][4];
  alignas(16) __shared__ uint2 s_d[32];
  alignas(16) __shared__ uint32_t s_cb3_sel[512];
  alignas(16) __shared__ uint2 s_qlut3[256];
  alignas(16) __shared__ uint16_t s_nmask1[16];

#pragma unroll
  for (int32_t i = tid; i < 512; i += kThreads) {
    s_cb3_sel[i] = tq_kv::dev_d4_iq3s_u32_to_perm_sel(iq3s_cb[i]);
  }
  if (tid < 16) {
    s_nmask1[tid] = static_cast<uint16_t>(tq_kv::dev_sign8_to_nmask1(static_cast<uint32_t>(tid)));
  }
  if (tid < 256) {
    const uint32_t nib = static_cast<uint32_t>(tid & 15);
    const uint32_t mnib = static_cast<uint32_t>(tid >> 4);
    const float r = (nib <= mnib)
                        ? (static_cast<float>(1u + 2u * nib) / static_cast<float>(1u + 2u * mnib))
                        : 1.0f;
    s_qlut3[tid] = tq_kv::dev_d4_iq3s_qlevels(r);
  }

  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nblk = logical_inter >> 7;
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_slab_u2 = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) * kIq3SSoaBlk108Bytes);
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
      dev_stage_iq3s_half128_lds(
          exp_ptr, d_slab_u2, rg_glob, nb_stored, 0, 0, sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
    }
  }
  hip_gemm_moe::hip_kernels::lds_wg_barrier();

  float d_reg = 0.0f;

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    const int32_t half_blk = b & 1;
    if (half_blk == 0 && w_valid) {
      const uint16_t* d16 = reinterpret_cast<const uint16_t*>(&s_d[w_rg_loc]);
      d_reg = hip_gemm_moe::hip_kernels::dev_f16_to_f32(d16[w_sr]);
    }

    sX[xr0][x_swz] = pf_x0;
    sX[xr0 + kHalfM][x_swz] = pf_x1;
    if (tid < kBm) sSx[tid] = pf_sx;

    if (w_valid) {
      float sw128 = 0.0f;
      if constexpr (kThreads == 512) {
        const uint4 wv = dev_decode_iq3s_sub32_i4(
            s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
            w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128);
        if (w_sub == 0) sSw[w_r] = sw128;
        sW[w_r][w_sub ^ (w_r & 3)] = wv;
      } else {
        uint4 w0, w1;
        dev_decode_iq3s_half64_i4(
            s_qs, s_sg, s_qh, s_sc, s_cb3_sel, s_qlut3, s_nmask1,
            w_rg_loc, w_sr, w_sub, half_blk, d_reg, sw128, w0, w1);
        if (w_sub == 0) sSw[w_r] = sw128;
        sW[w_r][((w_sub << 1) + 0) ^ (w_r & 3)] = w0;
        sW[w_r][((w_sub << 1) + 1) ^ (w_r & 3)] = w1;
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
    if (nb_b < nblk) {
      const size_t b_off = static_cast<size_t>(nb_b) * 4u + static_cast<size_t>(xc4);
      if (xr0 < cnt) pf_x0 = X_i4[static_cast<size_t>(tk.bucket_start + xr0) * stride_u4 + b_off];
      if (xr0 + kHalfM < cnt) pf_x1 = X_i4[static_cast<size_t>(tk.bucket_start + xr0 + kHalfM) * stride_u4 + b_off];
      if (tid < kBm && tid < cnt) pf_sx = Sx[static_cast<size_t>(tk.bucket_start + tid) * static_cast<size_t>(nblk) + static_cast<size_t>(nb_b)];
      if (stage_thread) {
        dev_stage_iq3s_half128_lds(
            exp_ptr, d_slab_u2, rg_glob, nb_stored, nb_b >> 1, nb_b & 1,
            sub_rg, sub_u4, rg_valid, s_qs, s_sg, s_qh, s_sc, s_d);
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
    if (nb_b < nblk) hip_gemm_moe::hip_kernels::lds_wg_barrier();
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
  (void)iq3s_cb; (void)slot_out_bf16; (void)total_slots; (void)D; (void)logical_inter;
  (void)stored_dn_inter;
#endif
}

__global__ void __launch_bounds__(256) k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma128x128(
    const uint8_t* __restrict__ dn_soa_base, size_t dn_expert_stride, const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb, uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots, int32_t D, int32_t logical_inter, int32_t stored_dn_inter) {
  vellum_moe_w2_iq3s_soa_tq4_i4_wmma_impl<128>(
      dn_soa_base, dn_expert_stride, mid_in_i4_128, tickets, bucket_slot, iq3s_cb, slot_out_bf16,
      total_slots, D, logical_inter, stored_dn_inter);
}

__global__ void __launch_bounds__(512) k_vellum_moe_w2_iq3s_soa_tq4_i4_wmma256x128(
    const uint8_t* __restrict__ dn_soa_base, size_t dn_expert_stride, const uint8_t* __restrict__ mid_in_i4_128,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets, const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb, uint16_t* __restrict__ slot_out_bf16,
    int32_t total_slots, int32_t D, int32_t logical_inter, int32_t stored_dn_inter) {
  vellum_moe_w2_iq3s_soa_tq4_i4_wmma_impl<256>(
      dn_soa_base, dn_expert_stride, mid_in_i4_128, tickets, bucket_slot, iq3s_cb, slot_out_bf16,
      total_slots, D, logical_inter, stored_dn_inter);
}

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::vellum_moe_soa
