// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include "mini_wide_session.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace kps::serve { class VellumHopVerifier; }
namespace kps::serve::borrowed {
inline constexpr char mini_wide_tool_description[] = "Read a file by relative path";
inline constexpr char mini_wide_tool_schema[] =
    R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false})";
enum class MiniWideToolChoice { none, required, automatic, named };
struct MiniWideToolInput {
    std::string messages_json;
    std::string tools_json;
    MiniWideToolChoice tool_choice{MiniWideToolChoice::none};
    std::function<bool(const std::string&, const std::string&)> accepts_arguments;
    std::function<bool(std::string_view)> emit_text{};
    float temperature{.85f}, top_p{1.f}, min_p{.05f};
    int top_k{}, draw_limit{512};
    std::uint32_t seed{17};
    std::string reasoning_effort{};
    std::string model_identity{};
    bool stream{true};
    std::string named_tool{};
};
struct MiniWideToolResult {
    std::string arguments;
    std::size_t prompt_tokens;
    int sampled_tokens;
    double prefill_seconds;
    double tool_seconds;
    std::size_t cached_tokens{};
    std::string tool_name;
    std::string text{};
    std::string finish_reason{"tool_calls"};
};

using MiniWideToolRun = std::function<MiniWideToolResult(
    MiniWideToolInput, std::uint64_t, WideCachePlacement, const std::function<bool()>&, const std::function<bool()>&)>;

// Bounded loopback witness. Not a runtime provider or a serving profile.
int serve_mini_wide_tool_lab(unsigned port, unsigned lanes, unsigned request_limit, MiniWideToolRun run,
                             std::string_view capability = {},
                             std::shared_ptr<VellumHopVerifier> signed_scope = {},
                             std::string_view managed_model = {}, int draw_budget = 512,
                             std::string_view bind_host = "127.0.0.1");
}
