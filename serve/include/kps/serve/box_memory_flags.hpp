// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The two flags every serve takes for the box's one memory rule (keel/box_memory.hpp), and what a start is about to take.
#pragma once

#include "kps/keel/box_memory.hpp"

#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>

namespace kps::serve {

inline constexpr const char* kBoxMemoryHelp =
    "  --box-memory <off|auto|DIR> For several serves on one machine: when it runs short of memory, the idle conversation\n"
    "                         whose time runs out first goes, whichever of them holds it (default: off, each looks only\n"
    "                         at its own). auto: this user's serves, over a directory in /dev/shm. DIR: all serves that\n"
    "                         name it, in containers too if they share it. The notes there say how much each serve\n"
    "                         keeps and until when, never what. A long conversation goes like a short one: by its time\n"
    "                         alone. All go by one floor: the highest --min-free-ram-mib given, else a sixteenth of the\n"
    "                         memory, 2 to 8 GiB\n"
    "  --box-memory-group <NAME> For a DIR that serves of several users share: the group that may write in it\n";

[[nodiscard]] inline bool is_box_memory_flag(std::string_view arg) noexcept { return arg == "--box-memory" || arg == "--box-memory-group"; }

inline void take_box_memory_flag(std::string_view arg, std::string value, keel::BoxMemory::Options& o) {
  (arg == "--box-memory" ? o.board : o.group) = std::move(value);
}

[[nodiscard]] inline uint64_t file_bytes(std::initializer_list<std::string> files) {
  uint64_t sum = 0;
  for (const auto& f : files) {
    std::error_code ec;
    if (const auto n = f.empty() ? 0u : std::filesystem::file_size(f, ec); !ec) sum += n;
  }
  return sum;
}

}  // namespace kps::serve
