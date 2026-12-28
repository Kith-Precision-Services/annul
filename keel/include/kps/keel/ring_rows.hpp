// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Which rows of a page its sliding-window ring still holds.
//
// A ring of `ring` cells keeps position p in cell p % ring, so a row written at `end - 1` takes the cell of every
// earlier row `ring` below it. Cutting the page back does not return those rows: how long the page is now says
// nothing about them. A page may be cut to `keep` only while the whole window before `keep` is held.
#pragma once

#include <algorithm>
#include <cstdint>

namespace kps::keel {

struct RingRows {
  int32_t from{0};  // the lowest position still held; a new or emptied page holds all it will write

  // Rows up to `end` are written, kept or not: a rejected draft takes its cells too.
  constexpr void wrote(int32_t end, int32_t ring) noexcept {
    if (ring > 0) from = std::max(from, end - ring);
  }
  // The window before `keep` was copied back into the ring, and the page now ends there.
  constexpr void put_back(int32_t keep, int32_t window) noexcept { from = std::min(from, window_start(keep, window)); }

  [[nodiscard]] constexpr bool whole_at(int32_t keep, int32_t window) const noexcept {
    return keep <= 0 || from <= window_start(keep, window);
  }

 private:
  static constexpr int32_t window_start(int32_t keep, int32_t window) noexcept { return std::max(0, keep - window); }
};

}  // namespace kps::keel
