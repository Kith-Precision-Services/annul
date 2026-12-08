// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <cstddef>

namespace kps::serve::borrowed {

inline constexpr std::size_t wide_default_proposals=2;
// Mini's eight-position DSpark block includes the already-owned anchor.
inline constexpr std::size_t wide_max_proposals=7;
inline constexpr std::size_t wide_mini_vocab=200058;

} // namespace kps::serve::borrowed
