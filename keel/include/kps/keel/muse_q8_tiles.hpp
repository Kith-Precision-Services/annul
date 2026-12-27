// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Tiled layout for Q8_0 weights on AMD and Level Zero: [N/64][K/128][64 rows][128 bytes]. One definition
// for the loader that writes it and the int8 kernels that walk it. OpenCL C kernels include this file too
// and use only the macros.
#pragma once

#define MUSE_Q8_TILE_ROWS 64
#define MUSE_Q8_TILE_BYTES 128
// Byte offset of row R at its first column, and from there to its column C.
#define MUSE_Q8_TILE_ROW_OFFSET(R, COLS)                          \
  ((size_t)((R) & ~(MUSE_Q8_TILE_ROWS - 1)) * (size_t)(COLS) +    \
   (size_t)((R) & (MUSE_Q8_TILE_ROWS - 1)) * MUSE_Q8_TILE_BYTES)
#define MUSE_Q8_TILE_COL_OFFSET(C)                                               \
  ((size_t)((C) / MUSE_Q8_TILE_BYTES) * (MUSE_Q8_TILE_ROWS * MUSE_Q8_TILE_BYTES) \
   + (size_t)((C) % MUSE_Q8_TILE_BYTES))

#if !defined(__OPENCL_C_VERSION__)
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define MUSE_Q8_HD __host__ __device__ inline
#else
#define MUSE_Q8_HD inline
#endif

namespace kps::keel::muse_q8 {

inline constexpr int32_t kTileRows = MUSE_Q8_TILE_ROWS;
inline constexpr int32_t kTileBytes = MUSE_Q8_TILE_BYTES;

[[nodiscard]] constexpr bool fits_tiles(int32_t rows, int32_t cols) noexcept {
  return rows > 0 && cols > 0 && (rows % kTileRows) == 0 && (cols % kTileBytes) == 0;
}

// Byte offset of row `r` at its first column.
MUSE_Q8_HD constexpr size_t tile_row_offset(int32_t r, int32_t cols) noexcept {
  return MUSE_Q8_TILE_ROW_OFFSET(r, cols);
}

// Bytes from a row's first column to its column `c`; `c` runs contiguously only inside 128 bytes.
MUSE_Q8_HD constexpr size_t tile_col_offset(int32_t c) noexcept {
  return MUSE_Q8_TILE_COL_OFFSET(c);
}

// K splits for a narrow matrix: enough to give the GPU `target_wgs` workgroups, rounded up so every
// slice covers the same number of 128-byte steps, within `max_splits`. 1 means do not split.
[[nodiscard]] constexpr int32_t k_splits(int32_t cols, int32_t base_wgs, int32_t target_wgs, int32_t max_splits) noexcept {
  const int32_t steps = cols / kTileBytes;
  int32_t ks = (base_wgs > 0) ? (target_wgs + base_wgs - 1) / base_wgs : 1;
  while (ks > 1 && ks < steps && (steps % ks) != 0) ++ks;
  return ks < 1 ? 1 : (ks > max_splits ? (max_splits < 1 ? 1 : max_splits) : ks);
}

}  // namespace kps::keel::muse_q8
#endif  // !__OPENCL_C_VERSION__
