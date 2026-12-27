// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

#include <cctype>
#include <string>
#include <string_view>

namespace kps::keel {

// True when the module symbol `have` is the kernel `want`, and never a longer-named relative of it.
// Accepts the plain name, the name with a dotted suffix (".kd"), and the Itanium-mangled form that
// kernels declared inside a namespace carry (_ZN3kps...19k_hearth_argmax_f32E...), where the length
// prefix pins the whole name.
[[nodiscard]] inline bool kernel_name_is(std::string_view have, std::string_view want) {
  if (want.empty()) return false;
  if (have.substr(0, want.size()) == want) return have.size() == want.size() || have[want.size()] == '.';
  if (have.substr(0, 2) != "_Z") return false;
  const std::string pinned = std::to_string(want.size()) + std::string(want);
  for (size_t at = have.find(pinned, 2); at != std::string_view::npos; at = have.find(pinned, at + 1)) {
    if (std::isdigit(static_cast<unsigned char>(have[at - 1])) == 0) return true;
  }
  return false;
}

}  // namespace kps::keel
