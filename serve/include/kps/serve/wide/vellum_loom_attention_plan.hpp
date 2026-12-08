// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace kps::serve::borrowed::vellum_loom {

inline constexpr std::uint32_t full_visit_alignment=128;
inline constexpr std::uint32_t full_visit_low_begin=2048;
inline constexpr std::uint32_t full_visit_high_begin=65536;
inline constexpr std::uint32_t full_visit_end=131072;

// Partition only real prompt rows; the caller still owns the final logits row
// and any earlier seal edge. Keep the existing cap and short suffix unchanged.
[[nodiscard]] constexpr std::size_t returned_full_prefill_rows(
    std::size_t offset, std::size_t edge, std::size_t cap,
    std::size_t min_return_batch=2048) {
    if (edge<=offset || !cap) return 0;
    const auto available=edge-offset;
    const auto stock=available<cap ? available : cap;
    if (stock<min_return_batch || offset<full_visit_low_begin ||
        offset>=full_visit_end) return stock;
    if (const auto residue=offset%full_visit_alignment; residue) {
        const auto peel=full_visit_alignment-residue;
        return available-peel>=min_return_batch ? peel : stock;
    }
    const auto band_end=offset<full_visit_high_begin ? full_visit_high_begin : full_visit_end;
    const auto band_rows=band_end-offset;
    const auto in_band=stock<band_rows ? stock : band_rows;
    return in_band-(in_band%full_visit_alignment);
}

// Keel-side plan for the pinned Inkling Loom prefill attention subgraph. This
// does not turn donor scratch pointers into Annul device addresses. Dispatch
// can only consume it after the host establishes the producer/consumer ABI.
enum class AttentionStep {
    token_info,
    swa_fork_copy,
    fallback_list,
    init_live_output,
    far_clear,
    far_low,
    far_high,
    far_split_first,
    far_split_continue,
    near_merge,
    partial,
    fallback_split,
    fallback_merge,
    swa,
    swa_partial,
    swa_fallback_split,
};

[[nodiscard]] constexpr std::string_view attention_symbol(AttentionStep step) {
    switch (step) {
    case AttentionStep::token_info: return "g_token_info";
    case AttentionStep::swa_fork_copy: return "g_ink_swa_fork_copy_all";
    case AttentionStep::fallback_list: return "g_attention_fallback_list_prefill";
    case AttentionStep::init_live_output: return "g_ink_att16_init_live_lv";
    case AttentionStep::far_clear: return "g_ink_far_zero";
    case AttentionStep::far_low: return "g_ink_attention_flash2_far_lo";
    case AttentionStep::far_high: return "g_ink_attention_flash2_far";
    case AttentionStep::far_split_first: return "g_ink_attention_flash2_far_sfirst";
    case AttentionStep::far_split_continue: return "g_ink_attention_flash2_far_scont";
    case AttentionStep::near_merge: return "g_ink_attention_flash2_ts2";
    case AttentionStep::partial: return "g_ink_attention_flash2_partial";
    case AttentionStep::fallback_split: return "g16_ink_attn_split_listed";
    case AttentionStep::fallback_merge: return "g16_ink_attn_combine_listed";
    case AttentionStep::swa: return "g_ink_attention_flash2_swa";
    case AttentionStep::swa_partial: return "g_ink_attention_flash2_partial_swa";
    case AttentionStep::swa_fallback_split: return "g16_ink_attn_split_listed_swa";
    }
    return {};
}

enum class AttentionLayer { full, sliding };

struct AttentionDispatch {
    AttentionStep step{};
    // A range of 64-token blocks, only for split far dispatches.
    std::uint32_t first_block{}, last_block{};
    friend constexpr bool operator==(AttentionDispatch, AttentionDispatch) = default;
};

struct AttentionPlan {
    // Shared preparation is once per padded batch, not once per model layer.
    std::array<AttentionStep, 4> batch_setup{
        AttentionStep::token_info, AttentionStep::swa_fork_copy,
        AttentionStep::fallback_list, AttentionStep::init_live_output
    };
    std::array<AttentionDispatch, 10> layer{};
    std::size_t used{};

    constexpr void add(AttentionStep step, std::uint32_t first = 0, std::uint32_t last = 0) {
        layer.at(used++) = {step, first, last};
    }
};

struct AttentionShape {
    std::uint32_t padded_tokens{}, context_capacity{};
    std::uint16_t q_heads{}, kv_heads{}, head_dim{}, window{};
    // Caller proof: one private FP16 arena plus the donor page/tile views.
    bool donor_layout_verified{};
};

[[nodiscard]] constexpr std::optional<AttentionPlan> make_attention_plan(
    AttentionShape shape, AttentionLayer kind) {
    constexpr std::uint32_t tile=16, gemm_min=128, max_prefill=8192;
    constexpr std::uint32_t max_context=1048576;
    if (!shape.donor_layout_verified || shape.q_heads!=24 || shape.kv_heads!=8 ||
        shape.head_dim!=128 || shape.window!=1024 || shape.context_capacity>max_context ||
        shape.padded_tokens<gemm_min || shape.padded_tokens>max_prefill ||
        shape.padded_tokens%tile || shape.padded_tokens>shape.context_capacity) {
        return std::nullopt;
    }

    AttentionPlan plan;
    if (kind==AttentionLayer::sliding) {
        plan.add(AttentionStep::swa);
        plan.add(AttentionStep::swa_partial);
        plan.add(AttentionStep::swa_fallback_split);
        plan.add(AttentionStep::fallback_merge);
        return plan;
    }

    // The near stage starts from the unnormalized far statistics. Clear them
    // before any far stage; the short and long roots guard disjoint positions.
    plan.add(AttentionStep::far_clear);
    plan.add(AttentionStep::far_low);
    constexpr std::uint32_t block_tokens=64, blocks_per_pass=4096;
    constexpr std::uint32_t far_tail_slack=1088;
    constexpr std::uint32_t first_split=block_tokens*blocks_per_pass+far_tail_slack;
    if (shape.context_capacity<first_split) {
        plan.add(AttentionStep::far_high);
    } else {
        plan.add(AttentionStep::far_split_first,0,blocks_per_pass);
        for (std::uint32_t start=blocks_per_pass;
             shape.context_capacity>=block_tokens*start+far_tail_slack;
             start+=blocks_per_pass) {
            plan.add(AttentionStep::far_split_continue,start,start+blocks_per_pass);
        }
    }
    plan.add(AttentionStep::near_merge);
    plan.add(AttentionStep::partial);
    plan.add(AttentionStep::fallback_split);
    plan.add(AttentionStep::fallback_merge);
    return plan;
}

// Shared scope gate for the first low-band full-attention dispatcher.
[[nodiscard]] constexpr bool complete_full_visit(AttentionShape shape, std::uint32_t first) {
    const auto t=shape.padded_tokens;
    return make_attention_plan(shape,AttentionLayer::full).has_value() &&
           t%full_visit_alignment==0 && first>=full_visit_low_begin &&
           first%full_visit_alignment==0 && first<full_visit_high_begin &&
           t<=full_visit_high_begin-first && first<=shape.context_capacity-t;
}

// First high-band witness deliberately stops below the split-far region.
[[nodiscard]] constexpr bool complete_high_full_visit(AttentionShape shape,std::uint32_t first) {
    const auto t=shape.padded_tokens;
    return make_attention_plan(shape,AttentionLayer::full).has_value() &&
           t%full_visit_alignment==0 && first>=full_visit_high_begin &&
           first%full_visit_alignment==0 && first<full_visit_end &&
           t<=full_visit_end-first && first<=shape.context_capacity-t;
}

} // namespace kps::serve::borrowed::vellum_loom
