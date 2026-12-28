// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// For tests of the box's one memory rule: a made-up box whose idle pages take what the serves' notes say. A note changes
// once its page is freed, so what is left on such a box is always what its serves really hold.
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace kps::keel::box_test {

inline uint64_t idle_bytes(const std::string& board) {
  uint64_t sum = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(board, ec)) {
    if (e.path().extension() == ".new") continue;
    std::ifstream f(e.path());
    for (std::string line; std::getline(f, line);) {
      long long at = 0;
      unsigned long long bytes = 0;
      if (std::sscanf(line.c_str(), "walk %lld %llu", &at, &bytes) == 2) sum += bytes;
    }
  }
  return sum;
}

}  // namespace kps::keel::box_test
