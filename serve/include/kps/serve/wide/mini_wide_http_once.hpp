// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
//
// What annul_vellum_peer's HTTP side and its turns hand each other.
#pragma once

#include "mini_wide_session.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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
    std::optional<double> numeric_reasoning_effort{};
    std::string model_identity{};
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

// What /props, /slots and /tokenize say of the model behind the lanes.
struct WideSeatProps {
    int32_t n_ctx{0};
    std::string model_path;
    std::string chat_template;
    std::string chat_template_sha256;
    bool speculative{false};
    std::function<std::vector<int32_t>(std::string_view, bool)> tokenize;
};

// Beside the turn's input and result, on the thread that runs it.
struct WideTurnExtras {
    bool ignore_eos{false};
    bool raw_completion{false};
    std::string raw_prompt;
    std::string reasoning_content;
    std::function<bool(std::string_view)> emit_reasoning{};
    uint64_t draft_n{0};
    uint64_t draft_n_accepted{0};
    double decode_seconds{0.0};
};
inline WideTurnExtras& wide_turn_extras() noexcept {
    static thread_local WideTurnExtras extras;
    return extras;
}
inline void record_wide_turn_timings(uint64_t draft_n, uint64_t draft_n_accepted, double decode_seconds,
                                     std::string_view reasoning_content = {}) {
    auto& extras = wide_turn_extras();
    extras.draft_n = draft_n;
    extras.draft_n_accepted = draft_n_accepted;
    extras.decode_seconds = decode_seconds;
    extras.reasoning_content = reasoning_content;
}

// A failed turn whose status and words may go to the caller.
struct WideHttpStatusError : std::runtime_error {
    int http_status;
    WideHttpStatusError(int status, const std::string& msg) : std::runtime_error(msg), http_status(status) {}
};

// Serves until SIGINT or SIGTERM: one turn a lane, no queue. `signed_scope` may be empty.
int serve_mini_wide_http(unsigned port, unsigned lanes, MiniWideToolRun run,
                         std::shared_ptr<VellumHopVerifier> signed_scope, std::string_view model, int draw_budget,
                         WideSeatProps props, std::string_view bind_host = "127.0.0.1");
}
