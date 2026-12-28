// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Which idle slot a request takes: the warm page it continues, else an empty slot, else the oldest short page,
// else the oldest. A short page is read again in seconds, so a run of small callers never costs a long one. A page whose
// caller gave it less time than the serve does goes before that one, short or long, where its time runs out first.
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
  uint64_t last_used{0};  // larger = more recent; for a page given less time, as if idle for that much longer
  bool less_time{false};  // its caller gave it less than the serve does
};

class SlotChoice {
 public:
  // `first_message_end`: where the request's first message past the system opening ends, in tokens.
  // `short_page`: the most tokens a page may hold and still be short; 0 = no page is, and the oldest goes.
  SlotChoice(int32_t first_message_end, int32_t short_page) noexcept
      : first_message_end_(first_message_end), short_page_(short_page) {}

  // Whether a request that can keep `shared` of a page's `held` tokens is the page's own conversation.
  [[nodiscard]] bool continues(int32_t shared, int32_t held) const noexcept {
    return shared > 0 && (shared >= first_message_end_ || shared >= held);
  }

  void offer(const IdleSlot& s) noexcept {
    if (s.held <= 0) {
      if (empty_ < 0) empty_ = s.id;
      return;
    }
    if (continues(s.shared, s.held) &&
        (s.shared > warm_.shared || (s.shared == warm_.shared && s.last_used > warm_.last_used))) {
      warm_ = s;
    }
    IdleSlot& oldest = s.less_time ? oldest_less_time_ : s.held <= short_page_ ? oldest_short_ : oldest_long_;
    if (oldest.id < 0 || s.last_used < oldest.last_used) oldest = s;
  }

  // -1 when no idle slot was offered.
  [[nodiscard]] int32_t slot() const noexcept {
    if (warm_.id >= 0) return warm_.id;
    if (empty_ >= 0) return empty_;
    const IdleSlot& oldest = oldest_short_.id >= 0 ? oldest_short_ : oldest_long_;
    const IdleSlot& less = oldest_less_time_;
    return less.id >= 0 && (oldest.id < 0 || less.last_used < oldest.last_used) ? less.id : oldest.id;
  }
  // Tokens the request keeps on that slot.
  [[nodiscard]] int32_t shared() const noexcept { return warm_.id >= 0 ? warm_.shared : 0; }

 private:
  int32_t first_message_end_;
  int32_t short_page_;
  int32_t empty_{-1};
  IdleSlot warm_{};
  IdleSlot oldest_less_time_{};
  IdleSlot oldest_short_{};
  IdleSlot oldest_long_{};
};

}  // namespace kps::serve
