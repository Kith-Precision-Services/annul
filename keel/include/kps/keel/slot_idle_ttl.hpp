// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// How long an idle page is kept: every Annul serve's one default, and the time a caller may give its own page.
#pragma once

#include <chrono>
#include <cstdint>

namespace kps::keel {

inline constexpr int32_t kDefaultSlotIdleTtlS = 29 * 3600;
inline constexpr int32_t kMaxSlotIdleTtlS = 30 * 86400;

// Seconds a page may stay idle: what its caller gave it (0: nothing said), never more than the serve allows.
[[nodiscard]] constexpr int32_t page_time_s(int32_t own_s, int32_t limit_s) noexcept {
  return own_s > 0 && own_s < limit_s ? own_s : limit_s;
}

// Since when a page counts as idle, wherever one is chosen to go: given less time, it is as old as one idle for that
// much longer. So whoever's time runs out first goes first, and with the same time for all, the one longest not used.
template <class Time>
[[nodiscard]] constexpr Time idle_since(Time last_used, int32_t own_s, int32_t limit_s) noexcept {
  return last_used == Time{} ? last_used : last_used - std::chrono::seconds(limit_s - page_time_s(own_s, limit_s));
}

// A call takes a page over in place only when it leaves it at least the time it has. Else it is a stranger's page to it.
[[nodiscard]] constexpr bool may_take_over(int32_t call_s, int32_t page_s, int32_t limit_s) noexcept {
  return page_time_s(call_s, limit_s) >= page_time_s(page_s, limit_s);
}

}  // namespace kps::keel
