// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace kps::serve::borrowed {

inline constexpr int wide_mixed_max_decode_owners = 8;
inline constexpr int wide_mixed_max_decode_rows = 4;  // per decode owner (1..4: plain or DSpark width-1..3)
inline constexpr int wide_mixed_max_prefill_owners = 8;
inline constexpr int wide_mixed_min_prefill_rows = 128;
inline constexpr int wide_mixed_max_prefill_rows = 2048;       // per prefill owner & total prefill when decode_owners >= 1
inline constexpr int wide_mixed_max_pure_prefill_rows = 8192;  // total prefill rows when decode_owners == 0 (K_p >= 2)
inline constexpr int wide_mixed_prefill_align = 128;

struct WideMixedPrefillRun {
    int slot{};
    int first{};
    int offset{};
    int rows{};
};

// Checked decode-first mixed or pure multi-prefill GPU execution frame:
//   Mode A (decode_owners in 1..8, prefill_owners in 1..8):
//     rows [0, decode_rows)                        -> K_d distinct decode/verify owners, uniform L in 1..4, want_logits=1
//     rows [decode_rows, decode_rows+prefill_rows) -> K_p distinct aligned prefill owners (128..2048 each, sum <= 2048), want_logits=0
//   Mode B (decode_owners == 0, prefill_owners in 2..8):
//     rows [0, prefill_rows)                       -> K_p distinct aligned prefill owners (128..2048 each, sum <= 8192), want_logits=0
// No sorting, padding, wrap, or duplicate slot across decode or prefill owners.
struct WideMixedFrame {
    int decode_slot{};
    int decode_first{};
    int decode_rows{};
    int decode_owners{};
    int decode_rows_per_owner{};
    std::array<int, wide_mixed_max_decode_owners> decode_slots{};
    std::array<int, wide_mixed_max_decode_owners> decode_firsts{};
    int prefill_slot{};
    int prefill_first{};
    int prefill_rows{};
    int prefill_owners{};
    std::array<WideMixedPrefillRun, wide_mixed_max_prefill_owners> prefill_runs{};
};

// Checked pure multi-owner DSpark verify frame (no prefill):
//   rows [0, decode_owners * decode_rows_per_owner) -> K distinct owners (K in 2..8),
//                                                      uniform L in 2..4 contiguous rows, all want_logits=1
struct WideMultiDecodeFrame {
    int decode_owners{};
    int decode_rows_per_owner{};
    int decode_rows{};
    std::array<int, wide_mixed_max_decode_owners> decode_slots{};
    std::array<int, wide_mixed_max_decode_owners> decode_firsts{};
};

[[nodiscard]] constexpr std::optional<WideMixedFrame> wide_mixed_frame(
    std::span<const int> slots,
    std::span<const int> positions,
    std::span<const std::uint8_t> want_logits,
    int max_slots) {
    if (max_slots < 2 || slots.size() != positions.size() || slots.size() != want_logits.size())
        return std::nullopt;
    const auto total = slots.size();
    const int max_decode_total = wide_mixed_max_decode_owners * wide_mixed_max_decode_rows;
    if (total < static_cast<std::size_t>(1 + wide_mixed_min_prefill_rows) ||
        total > static_cast<std::size_t>(std::max(max_decode_total + wide_mixed_max_prefill_rows,
                                                  wide_mixed_max_pure_prefill_rows)))
        return std::nullopt;

    // Parse K_d contiguous decode groups (want_logits == 1), all with uniform L in 1..4 (K_d may be 0 for pure multi-prefill)
    std::array<int, wide_mixed_max_decode_owners> dslots{};
    std::array<int, wide_mixed_max_decode_owners> dfirsts{};
    int owners = 0;
    int per_owner = 0;
    std::size_t cursor = 0;

    while (cursor < total && want_logits[cursor] != 0) {
        if (owners >= wide_mixed_max_decode_owners) return std::nullopt;
        const int s = slots[cursor];
        const int f = positions[cursor];
        if (s < 0 || s >= max_slots || f < 0) return std::nullopt;
        for (int prev = 0; prev < owners; ++prev) {
            if (dslots[prev] == s) return std::nullopt;
        }
        int len = 0;
        while (cursor + static_cast<std::size_t>(len) < total &&
               want_logits[cursor + static_cast<std::size_t>(len)] != 0 &&
               slots[cursor + static_cast<std::size_t>(len)] == s) {
            if (len >= wide_mixed_max_decode_rows) return std::nullopt;
            if (positions[cursor + static_cast<std::size_t>(len)] != f + len) return std::nullopt;
            ++len;
        }
        if (len <= 0) return std::nullopt;
        if (owners == 0) per_owner = len;
        else if (len != per_owner) return std::nullopt;
        dslots[owners] = s;
        dfirsts[owners] = f;
        ++owners;
        cursor += static_cast<std::size_t>(len);
    }

    if (cursor >= total) return std::nullopt;
    const std::size_t decode_rows = cursor;
    const std::size_t prefill_rows_total = total - decode_rows;
    const std::size_t prefill_total_cap = owners == 0
        ? static_cast<std::size_t>(wide_mixed_max_pure_prefill_rows)
        : static_cast<std::size_t>(wide_mixed_max_prefill_rows);
    if (prefill_rows_total < static_cast<std::size_t>(wide_mixed_min_prefill_rows) ||
        prefill_rows_total > prefill_total_cap ||
        (prefill_rows_total % static_cast<std::size_t>(wide_mixed_prefill_align)) != 0)
        return std::nullopt;

    // Parse K_p contiguous 128-aligned prefill spans (want_logits == 0), all distinct from decode & prior prefill slots
    std::array<WideMixedPrefillRun, wide_mixed_max_prefill_owners> pruns{};
    int powners = 0;
    while (cursor < total) {
        if (powners >= wide_mixed_max_prefill_owners) return std::nullopt;
        if (want_logits[cursor] != 0) return std::nullopt;
        const int s = slots[cursor];
        const int f = positions[cursor];
        if (s < 0 || s >= max_slots || f < 0 || (f % wide_mixed_prefill_align) != 0)
            return std::nullopt;
        for (int i = 0; i < owners; ++i) {
            if (dslots[i] == s) return std::nullopt;
        }
        for (int prev = 0; prev < powners; ++prev) {
            if (pruns[prev].slot == s) return std::nullopt;
        }
        int len = 0;
        while (cursor + static_cast<std::size_t>(len) < total &&
               slots[cursor + static_cast<std::size_t>(len)] == s) {
            if (want_logits[cursor + static_cast<std::size_t>(len)] != 0) return std::nullopt;
            if (len >= wide_mixed_max_prefill_rows) return std::nullopt;
            if (positions[cursor + static_cast<std::size_t>(len)] != f + len) return std::nullopt;
            ++len;
        }
        if (len < wide_mixed_min_prefill_rows || len > wide_mixed_max_prefill_rows ||
            (len % wide_mixed_prefill_align) != 0)
            return std::nullopt;
        pruns[powners] = {s, f, static_cast<int>(cursor), len};
        ++powners;
        cursor += static_cast<std::size_t>(len);
    }

    if (powners < 1) return std::nullopt;
    if (owners == 0 && powners < 2) return std::nullopt;

    return WideMixedFrame{
        owners > 0 ? dslots[0] : 0,
        owners > 0 ? dfirsts[0] : 0,
        static_cast<int>(decode_rows),
        owners,
        per_owner,
        dslots,
        dfirsts,
        pruns[0].slot,
        pruns[0].first,
        static_cast<int>(prefill_rows_total),
        powners,
        pruns,
    };
}

[[nodiscard]] constexpr std::optional<WideMixedFrame> wide_multi_prefill_frame(
    std::span<const int> slots,
    std::span<const int> positions,
    std::span<const std::uint8_t> want_logits,
    int max_slots) {
    const auto plan = wide_mixed_frame(slots, positions, want_logits, max_slots);
    if (!plan || plan->decode_owners != 0 || plan->prefill_owners < 2) return std::nullopt;
    return plan;
}

[[nodiscard]] constexpr std::optional<WideMultiDecodeFrame> wide_multi_decode_frame(
    std::span<const int> slots,
    std::span<const int> positions,
    std::span<const std::uint8_t> want_logits,
    int max_slots) {
    if (max_slots < 2 || slots.size() != positions.size() || slots.size() != want_logits.size())
        return std::nullopt;
    const auto total = slots.size();
    if (total < 4 || total > static_cast<std::size_t>(wide_mixed_max_decode_owners * wide_mixed_max_decode_rows))
        return std::nullopt;

    std::array<int, wide_mixed_max_decode_owners> dslots{};
    std::array<int, wide_mixed_max_decode_owners> dfirsts{};
    int owners = 0;
    int per_owner = 0;
    std::size_t cursor = 0;

    while (cursor < total) {
        if (owners >= wide_mixed_max_decode_owners) return std::nullopt;
        const int s = slots[cursor];
        const int f = positions[cursor];
        if (s < 0 || s >= max_slots || f < 0 || !want_logits[cursor]) return std::nullopt;
        for (int prev = 0; prev < owners; ++prev) {
            if (dslots[prev] == s) return std::nullopt;
        }
        int len = 0;
        while (cursor + static_cast<std::size_t>(len) < total &&
               slots[cursor + static_cast<std::size_t>(len)] == s) {
            if (len >= wide_mixed_max_decode_rows) return std::nullopt;
            if (positions[cursor + static_cast<std::size_t>(len)] != f + len ||
                !want_logits[cursor + static_cast<std::size_t>(len)])
                return std::nullopt;
            ++len;
        }
        if (len < 2) return std::nullopt;
        if (owners == 0) per_owner = len;
        else if (len != per_owner) return std::nullopt;
        dslots[owners] = s;
        dfirsts[owners] = f;
        ++owners;
        cursor += static_cast<std::size_t>(len);
    }

    if (owners < 2) return std::nullopt;
    return WideMultiDecodeFrame{
        owners,
        per_owner,
        static_cast<int>(total),
        dslots,
        dfirsts,
    };
}

}  // namespace kps::serve::borrowed
