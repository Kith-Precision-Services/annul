// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Which idle slot a request takes: the warm page it continues, else an empty slot, else the oldest page.
//
// Every chat opens with the same template, and callers of one family with the same long opening, so any two
// prompts share a beginning. That alone never earns a warm page, since taking it cuts the page back to the
// shared part. A request continues a page when it holds the conversation's first message whole, or all that
// the page holds: the next turn, the same request again, an edited last message and a branch all do.
#pragma once

#include <cstdint>

namespace kps::serve {

struct IdleSlot {
  int32_t id{-1};
  int32_t held{0};        // tokens the page holds; 0 = an empty slot
  int32_t shared{0};      // of them, the tokens this request can keep
  uint64_t last_used{0};  // larger = more recent
};

class SlotChoice {
 public:
  // `first_message_end`: where the request's first message past the system opening ends, in tokens.
  explicit SlotChoice(int32_t first_message_end) noexcept : first_message_end_(first_message_end) {}

  void offer(const IdleSlot& s) noexcept {
    if (s.held <= 0) {
      if (empty_ < 0) empty_ = s.id;
      return;
    }
    const bool continues = s.shared > 0 && (s.shared >= first_message_end_ || s.shared >= s.held);
    if (continues && (s.shared > warm_.shared ||
                      (s.shared == warm_.shared && s.last_used > warm_.last_used))) {
      warm_ = s;
    }
    if (oldest_.id < 0 || s.last_used < oldest_.last_used) oldest_ = s;
  }

  // -1 when no idle slot was offered.
  [[nodiscard]] int32_t slot() const noexcept {
    if (warm_.id >= 0) return warm_.id;
    return empty_ >= 0 ? empty_ : oldest_.id;
  }
  // Tokens the request keeps on that slot.
  [[nodiscard]] int32_t shared() const noexcept { return warm_.id >= 0 ? warm_.shared : 0; }

 private:
  int32_t first_message_end_;
  int32_t empty_{-1};
  IdleSlot warm_{};
  IdleSlot oldest_{};
};

}  // namespace kps::serve
