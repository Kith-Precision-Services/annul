// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace kps::serve::borrowed {

struct WidePrefixRun {
    int slot;
    int first;
    std::size_t offset;
    std::size_t rows;
};

inline constexpr int wide_pair_cold_end=40960;
inline constexpr int wide_pair_return_end=65536;
// First controlled paired prefill shape only. No sorting, implicit padding,
// wrap, or splicing multiple fragments from one owner.
[[nodiscard]] constexpr std::optional<std::array<WidePrefixRun,2>> wide_pair_runs(
    std::span<const int> slots,std::span<const int> positions,int max_slots,
    bool return_pairing=false) {
    constexpr int rows=2048, align=128;
    const int boundary=return_pairing ? wide_pair_return_end : wide_pair_cold_end;
    if (slots.size()!=2*rows || positions.size()!=slots.size() || max_slots<2)
        return std::nullopt;
    std::array<WidePrefixRun,2> out{};
    for (std::size_t i=0;i<out.size();++i) {
        const auto offset=i*rows;
        const auto slot=slots[offset], first=positions[offset];
        if (slot<0 || slot>=max_slots || first<0 || first%align || first>boundary-rows)
            return std::nullopt;
        for (int j=0;j<rows;++j)
            if (slots[offset+j]!=slot || positions[offset+j]!=first+j)
                return std::nullopt;
        out[i]={slot,first,offset,rows};
    }
    if (out[0].slot==out[1].slot) return std::nullopt;
    return out;
}

} // namespace kps::serve::borrowed
