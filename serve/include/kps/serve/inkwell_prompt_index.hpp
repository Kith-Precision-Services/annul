// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#pragma once

#include "kps/keel/vellum_solospec.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kps::serve {

// Index only this request's immutable prompt. Every candidate match is verified
// against prompt tokens, so a hash collision never produces a false match, and
// no generated suffix can seed its own feedback.
class InkwellPromptIndex {
 public:
  static constexpr int kMatch = 8;
  static constexpr int kColdMatch = 6;
  static constexpr int kShortMatch = 4;
  static constexpr int kLocalScan = 96;
  static constexpr int kMinMatch = 3;
  static constexpr int kRampHits = 2;
  static constexpr int kStrongJumpAccept = 12;
  static constexpr int kMaxLinearWidth = 128;
  static constexpr std::array<int, 4> kTileLadder = {16, 32, 64, 128};

  // How many of the words just written must stand in the prompt before the index goes ahead of the drafter. A short match
  // lands fewer words than the drafter does; from about 32 it lands several times as many.
  void set_min_words(int n) noexcept { min_words_ = std::clamp(n, kMinMatch, 256); }
  [[nodiscard]] int min_words() const noexcept { return min_words_; }

  [[nodiscard]] int lookup_level() const noexcept { return level_; }
  [[nodiscard]] int tile_width() const noexcept { return width_; }

  void reset(std::span<const int32_t> prompt) {
    ends_.clear();
    unique_cold_.clear();
    level_ = 0;
    strong_streak_ = 0;
    width_ = kTileLadder[0];
    retry_at_ = kColdMatch;
    cursor_ = 0;
    anchor_end_ = 0;
    last_end_ = 0;
    if (prompt.size() < kColdMatch + kMinMatch) return;
    size_t cap = 64;
    while (cap < prompt.size() * 2 && cap < (1u << 18)) cap *= 2;
    unique_cold_.assign(cap, 0);
    for (size_t end = kColdMatch; end + 3 <= prompt.size(); ++end) {
      const size_t b = bucket(prompt.subspan(end - kColdMatch, kColdMatch), unique_cold_.size());
      unique_cold_[b] = (unique_cold_[b] == 0) ? static_cast<int32_t>(end) : -1;
    }
    if (prompt.size() < kMatch + 3) return;
    ends_.assign(cap, 0);
    for (size_t end = kMatch; end + 3 <= prompt.size(); ++end)
      ends_[bucket(prompt.subspan(end - kMatch, kMatch), ends_.size())] = static_cast<int32_t>(end);
  }

  int propose(std::span<const int32_t> prompt, std::span<const int32_t> history,
              int remaining, kps::keel::solospec::VellumTreePlan& plan,
              int max_width = kps::keel::solospec::kMaxTreeNodes) const {
    int end = 0;
    const int count = find_match_and_count(
        prompt, history, remaining, max_width,
        static_cast<int>(kps::keel::solospec::kMaxTreeNodes), end);
    if (count < 3) return 0;
    plan = {};
    plan.base_pos = static_cast<int32_t>(history.size()) - 1;
    plan.n_nodes = count + 1;
    plan.token_ids[0] = history.back();
    plan.parent_idx[0] = -1;
    for (int i = 1; i <= count; ++i) {
      plan.token_ids[i] = prompt[end + i - 1];
      plan.parent_idx[i] = i - 1;
    }
    if (!plan.rebuild_metadata() || !plan.validate()) return 0;
    last_end_ = end;
    return count;
  }

  // Propose a strictly linear causal chain [history.back(), drafted_0, ..., drafted_{count-1}]
  // up to max_width (capped at kMaxLinearWidth) without tree bitmask limits.
  int propose_linear(std::span<const int32_t> prompt, std::span<const int32_t> history,
                     int remaining, std::vector<int32_t>& out_tokens,
                     int max_width = kMaxLinearWidth) const {
    out_tokens.clear();
    int end = 0;
    const int count = find_match_and_count(prompt, history, remaining, max_width, kMaxLinearWidth, end);
    if (count < 3) return 0;
    out_tokens.resize(static_cast<size_t>(count + 1));
    out_tokens[0] = history.back();
    for (int i = 1; i <= count; ++i) out_tokens[static_cast<size_t>(i)] = prompt[end + i - 1];
    last_end_ = end;
    return count;
  }

  void settle(int accepted, int proposed, int generated,
              int max_width = kps::keel::solospec::kMaxTreeNodes) {
    const int cap_width = std::clamp(max_width, 4, kMaxLinearWidth);
    const int max_lvl = max_level_for(cap_width);
    const bool full_accept = (proposed > 0 && accepted == proposed);
    if (full_accept) {
      cursor_ = last_end_ + accepted + 1;
      anchor_end_ = cursor_;
    } else {
      cursor_ = 0;
    }
    if (accepted >= kStrongJumpAccept) {
      level_ = max_lvl;
      strong_streak_ = 0;
      if (!full_accept) {
        anchor_end_ = last_end_ + accepted;
        retry_at_ = generated + 1;
      }
    } else if (full_accept || (accepted >= kMinMatch && accepted * 2 >= proposed)) {
      ++strong_streak_;
      if (strong_streak_ >= kRampHits) {
        level_ = std::min(level_ + 1, max_lvl);
        strong_streak_ = 0;
      }
      if (!full_accept) {
        anchor_end_ = last_end_ + accepted;
        retry_at_ = generated + 1;
      }
    } else if (accepted > 0) {
      anchor_end_ = last_end_ + accepted;
      strong_streak_ = 0;
      level_ = std::max(0, level_ - 1);
      retry_at_ = generated + 1;
    } else {
      anchor_end_ = 0;
      strong_streak_ = 0;
      level_ = 0;
      retry_at_ = generated + kMatch;
    }
    width_ = std::min(kTileLadder[static_cast<size_t>(level_)], cap_width);
  }

 private:
  static int max_level_for(int cap_width) noexcept {
    int lvl = 0;
    for (int i = 1; i < static_cast<int>(kTileLadder.size()); ++i) {
      if (kTileLadder[static_cast<size_t>(i)] <= cap_width) lvl = i;
    }
    return lvl;
  }

  int find_match_and_count(std::span<const int32_t> prompt, std::span<const int32_t> history,
                           int remaining, int max_width, int cap_limit, int& out_end) const {
    out_end = 0;
    if ((ends_.empty() && unique_cold_.empty()) || remaining < kMinMatch ||
        history.size() < prompt.size() + static_cast<size_t>(retry_at_)) return 0;
    const size_t generated = history.size() - prompt.size();
    int end = 0;

    // 1. Exact cursor continuation after a fully accepted verbatim span:
    // immune to repeated 8-grams or hash bucket collisions mid-copy.
    if (cursor_ >= kShortMatch && static_cast<size_t>(cursor_) < prompt.size() &&
        generated >= kShortMatch) {
      const auto tail4 = history.last(kShortMatch);
      if (std::equal(tail4.begin(), tail4.end(), prompt.begin() + (cursor_ - kShortMatch))) {
        end = cursor_;
      }
    }

    // 2. Global 8-gram exact match.
    if (end == 0 && !ends_.empty() && generated >= kMatch) {
      const auto tail8 = history.last(kMatch);
      const int e8 = ends_[bucket(tail8, ends_.size())];
      if (e8 >= kMatch && static_cast<size_t>(e8) < prompt.size() &&
          std::equal(tail8.begin(), tail8.end(), prompt.begin() + (e8 - kMatch))) {
        end = e8;
      }
    }

    // 3. Local-window 4-gram re-sync right after an in-place edit.
    if (end == 0 && anchor_end_ >= kShortMatch && generated >= kShortMatch) {
      const auto tail4 = history.last(kShortMatch);
      const size_t lo = static_cast<size_t>(std::max(kShortMatch, anchor_end_ - 8));
      const size_t hi = std::min(prompt.size() - 3,
                                 static_cast<size_t>(anchor_end_) + static_cast<size_t>(kLocalScan));
      for (size_t e = lo; e <= hi; ++e) {
        if (std::equal(tail4.begin(), tail4.end(), prompt.begin() + (e - kShortMatch))) {
          end = static_cast<int>(e);
          break;
        }
      }
    }

    // 4. Globally unique 6-gram anchor for fast cold-start lock-on without prose false positives.
    if (end == 0 && !unique_cold_.empty() && generated >= kColdMatch) {
      const auto tail6 = history.last(kColdMatch);
      const int e6 = unique_cold_[bucket(tail6, unique_cold_.size())];
      if (e6 >= kColdMatch && static_cast<size_t>(e6) < prompt.size() &&
          std::equal(tail6.begin(), tail6.end(), prompt.begin() + (e6 - kColdMatch))) {
        end = e6;
      }
    }

    if (end <= 0) return 0;
    if (min_words_ > kShortMatch) {
      const int most = static_cast<int>(std::min<size_t>({static_cast<size_t>(min_words_), generated, static_cast<size_t>(end)}));
      int words = 0;
      while (words < most && history[history.size() - static_cast<size_t>(words) - 1u] == prompt[static_cast<size_t>(end - words - 1)]) ++words;
      if (words < min_words_) return 0;
    }
    const int cap_width = std::clamp(max_width, 1, cap_limit);
    const int eff_width = std::min(width_, cap_width);
    const int count = std::min({eff_width - 1, remaining, static_cast<int>(prompt.size()) - end});
    if (count < kMinMatch) return 0;
    out_end = end;
    return count;
  }
  static size_t bucket(std::span<const int32_t> ids, size_t cap) {
    uint64_t h = 14695981039346656037ULL;
    for (auto id : ids) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
    return (h ^ (h >> 32)) & (cap - 1);
  }
  std::vector<int32_t> ends_;
  std::vector<int32_t> unique_cold_;
  int level_{0};
  int strong_streak_{0};
  int width_{kTileLadder[0]};
  int retry_at_{kColdMatch};
  int cursor_{0};
  int anchor_end_{0};
  mutable int last_end_{0};
  int min_words_{kMinMatch};
};

}  // namespace kps::serve
