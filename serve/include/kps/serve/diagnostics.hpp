// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace kps::serve::diagnostics {
enum class Mode { Quiet, Verbose };
inline Mode parse_mode(std::string_view value) {
    if (value.empty() || value == "quiet") return Mode::Quiet;
    if (value == "verbose") return Mode::Verbose;
    throw std::invalid_argument("ANNUL_DIAGNOSTICS must be quiet or verbose");
}
inline bool parse_witness(std::string_view value, Mode mode) {
    if (value.empty()) return mode == Mode::Verbose;
    if (value == "on") return true;
    if (value == "off") return false;
    throw std::invalid_argument("ANNUL_WITNESS must be off or on");
}
inline std::string_view environment(const char * name) {
    const char * value = std::getenv(name);
    return value ? std::string_view(value) : std::string_view{};
}
// Startup-selected immutable logging policy; never a model/owner/sampling switch.
inline Mode mode() {
    static const Mode selected = parse_mode(environment("ANNUL_DIAGNOSTICS"));
    return selected;
}
inline bool verbose() { return mode() == Mode::Verbose; }
inline bool witness() {
    static const bool selected = parse_witness(environment("ANNUL_WITNESS"), mode());
    return selected;
}
inline void validate() { (void)mode(); (void)witness(); }
} // namespace kps::serve::diagnostics
