// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The one default for how long every Annul serve keeps an idle slot's page.
#pragma once

#include <cstdint>

namespace kps::keel {

inline constexpr int32_t kDefaultSlotIdleTtlS = 29 * 3600;
inline constexpr int32_t kMaxSlotIdleTtlS = 30 * 86400;

}  // namespace kps::keel
