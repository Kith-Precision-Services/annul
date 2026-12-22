// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// How much of a prompt a kept page already holds, for engines whose recurrent
// state cannot step back a token: the page is either continued from its live end
// or restored at its prompt-end checkpoint.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kps::serve {

struct PageMatch {
  size_t len{0};
  bool use_ckpt{false};
};

// `ckpt_has_logits`: the logits at the checkpoint were kept, so a prompt that ends
// exactly there (the same request sent again) needs no token run to be sampled.
inline PageMatch match_page(std::span<const int32_t> prompt,
                            std::span<const int32_t> live,
                            std::span<const int32_t> ckpt,
                            bool ckpt_has_logits) {
  const auto leads = [&](std::span<const int32_t> page) {
    return std::equal(page.begin(), page.end(), prompt.begin());
  };
  PageMatch m{};
  if (!live.empty() && live.size() < prompt.size() && leads(live)) m.len = live.size();
  const bool ckpt_fits =
      ckpt.size() < prompt.size() || (ckpt.size() == prompt.size() && ckpt_has_logits);
  if (ckpt.size() > m.len && ckpt_fits && leads(ckpt)) {
    m.len = ckpt.size();
    m.use_ckpt = true;
  }
  return m;
}

}  // namespace kps::serve
