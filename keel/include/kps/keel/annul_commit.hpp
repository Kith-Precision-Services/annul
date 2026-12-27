// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

#include <algorithm>
#include <iostream>
#include <string_view>

namespace kps::keel {

// The commit this program was built from, see cmake/AnnulCommit.cmake. "unknown" when it was built without git.
[[nodiscard]] std::string_view annul_commit() noexcept;

// For the first line of a serve's main. Says the commit on stderr at every start. Asked for --version, it says it on
// stdout instead and returns true: there is nothing else to do.
[[nodiscard]] inline bool said_version(int argc, char** argv, std::string_view program) {
  const bool asked = std::any_of(argv + std::min(argc, 1), argv + argc, [](const char* a) { return std::string_view(a) == "--version"; });
  (asked ? std::cout : std::cerr) << program << " commit " << annul_commit() << std::endl;
  return asked;
}

}  // namespace kps::keel
