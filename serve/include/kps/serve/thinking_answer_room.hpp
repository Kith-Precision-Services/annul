// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared thinking-answer-room reserve math used by Annul chat servers so tight
// max_tokens budgets close reasoning cleanly and leave room for a final answer.

#pragma once

#include <algorithm>
#include <cstdint>

namespace kps::serve {

[[nodiscard]] inline int32_t effective_thinking_answer_room(
    int32_t req_room,
    int32_t srv_room,
    int32_t max_tokens) noexcept {
  const int32_t cfg = (req_room >= 0) ? req_room : srv_room;
  if (cfg <= 0 || max_tokens <= 2) return 0;
  return std::min<int32_t>(cfg, max_tokens / 2);
}

}  // namespace kps::serve
