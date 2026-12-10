// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve — OpenAI-shaped types (Leaf 6). Edge only.
#pragma once
#include "kps/serve/response_headers.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kps::serve {

struct ChatToolCall {std::string id,name,arguments;};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content,tool_call_id,tool_name;
  std::vector<ChatToolCall> tool_calls;
};

struct ChatRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  std::uint32_t max_tokens{0};  // 0 = unset
  // Native Airy v5 is deterministic argmax only.  Presence travels separately
  // so a request cannot silently look like a temp-0 request when it was not.
  double temperature{0.0};
  bool temperature_specified{false};
  bool stream{false};
  bool ignore_eos{false};
  bool ok{false};               // parse succeeded
  std::string parse_error;      // set when !ok
  std::string unsupported_constraint; // recognized intent, not silently ignored
  std::string reasoning_effort; // empty/null = kept default; explicit low/medium/high
  // V15 Annul-owned sampling; carried to NativeCohortRequest (temperature <= 0 = exact argmax)
  double top_p{1.0};
  std::int32_t top_k{0};
  std::uint64_t seed{0};
  bool seeded{false};
};

// Decision produced by Keel/Shadow (or a test double). Not HTTP.
struct PlanDecision {
  bool admitted{false};
  std::string plan_id;
  std::uint64_t generation{0};
  std::string refusal_code;
  std::string refusal_message;
  std::string whose_floor;  // set on policy refuse
  std::string lifecycle;    // "admitted" | "refused" | ...
};

struct ChatPathResult {
  int http_status{200};  // 200 success, 400 parse, 409/503 refuse (use 409 for plan refuse)
  std::string body;      // JSON text
  bool is_error{false};
  // Non-null only for a true producer-backed SSE response. The HTTP edge
  // owns socket framing; this object owns progress/cancellation lifetime.
  struct Stream {
    virtual ~Stream() = default;
    virtual bool next(std::string* sse_event) = 0;
    virtual void cancel() = 0;
  };
  std::shared_ptr<Stream> stream;
  ResponseHeaders response_headers{};
};

}  // namespace kps::serve
