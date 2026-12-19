// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unified Single-Process Vellum / Inkwell / Nano Serving Engine:
//   - Direct in-process scheduler owning VellumHipBackend (Catalyst-AQL, Catalyst-CUDA,
//     Catalyst-Metal, HIP, or synthetic CPU backend) with zero inter-process IPC,
//     zero /dev/shm logit copies, zero FifoMutex, and zero coalescing sleeps.
//   - Batched multi-owner DSpark speculative drafting (`dspark_draft_many`) with
//     uniform-row VellumMixedFrame verification, inline NativeVellumSampler +
//     NativeToolGrammarOwner (ToolGrammarFamily::Inkling) enforcement, and exact
//     snapshot / commit_slot KV & ShortConv accounting.
//   - Fair continuous-batching scheduler combining active decode/verify lanes with
//     128-aligned mixed prefill piggybacking and anti-starvation pure-prefill frames.
//   - Scope-fenced LRU prefix cache using save_seal_checkpoint + rollback_slot.
//   - Full OpenAI-compatible HTTP/1.1 + SSE API wired onto HttpEdge:
//     /health, /props, /slots, /v1/models, /v1/chat/completions, /v1/completions,
//     /slots/evict, /cache/reclaim, /tokenize, /apply-template.

#pragma once

#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/native_tool_grammar.hpp"
#include "kps/keel/native_vellum_sampler.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_decode_attn_moe_opt.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_solospec.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/idle_reclaim.hpp"
#include "kps/serve/slot_eviction.hpp"
#include "kps/serve/vellum_parser.hpp"
#include "kps/serve/vellum_prompt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::serve {

namespace vellum_json {

inline std::string_view trim_ws(std::string_view s) noexcept {
  return detail::trim_ascii_ws(s);
}

inline std::string quote(std::string_view s) {
  return detail::json_quote_utf8(s);
}

inline bool validate_json_object(std::string_view raw) {
  raw = trim_ws(raw);
  if (raw.size() < 2 || raw.front() != '{' || raw.back() != '}') return false;
  kps::keel::NativeJsonObjectState syntax;
  return syntax.advance(raw) && syntax.accepting();
}

inline std::string parse_string(std::string_view raw, std::string_view field) {
  raw = trim_ws(raw);
  if (raw.size() < 2 || raw.front() != '"') {
    throw std::invalid_argument("field '" + std::string(field) + "' must be a JSON string");
  }
  return kps::keel::native_json_wire::string(raw);
}

inline bool parse_bool(std::string_view raw, std::string_view field) {
  raw = trim_ws(raw);
  if (raw == "true") return true;
  if (raw == "false") return false;
  throw std::invalid_argument("field '" + std::string(field) + "' must be a boolean");
}

inline double parse_number(std::string_view raw, std::string_view field) {
  raw = trim_ws(raw);
  if (raw.empty()) {
    throw std::invalid_argument("field '" + std::string(field) + "' must be a number");
  }
  std::string tmp(raw);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end == nullptr || *end != '\0' || !std::isfinite(v)) {
    throw std::invalid_argument("field '" + std::string(field) + "' must be a finite number");
  }
  return v;
}

inline int64_t parse_int64(std::string_view raw, std::string_view field) {
  raw = trim_ws(raw);
  if (raw.empty()) {
    throw std::invalid_argument("field '" + std::string(field) + "' must be an integer");
  }
  std::string tmp(raw);
  char* end = nullptr;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') {
    const double d = parse_number(raw, field);
    if (std::floor(d) != d || d < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
        d > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument("field '" + std::string(field) + "' must be an integer");
    }
    return static_cast<int64_t>(d);
  }
  return static_cast<int64_t>(v);
}

}  // namespace vellum_json

enum class VellumToolChoiceMode : uint8_t {
  Auto = 0,
  Required = 1,
  Named = 2,
  None = 3,
};

struct VellumToolChoice {
  VellumToolChoiceMode mode{VellumToolChoiceMode::Auto};
  std::string named_function;
};

struct VellumChatRequest {
  bool ok{false};
  std::string error;

  std::string model;
  bool raw_completion{false};
  std::string raw_prompt;
  std::string messages_json;
  std::string tools_json;
  VellumPromptInput prompt_input;
  VellumToolChoice tool_choice{};

  bool stream{false};
  int32_t max_tokens{0};
  float temperature{1.0f};
  float top_p{1.0f};
  int32_t top_k{0};
  float min_p{0.0f};
  kps::keel::VellumDry dry;
  bool seeded{false};
  uint64_t seed{0};
  std::vector<std::string> stop;
  bool ignore_eos{false};
  bool cache_prompt{true};
  int32_t id_slot{-1};
  std::string scope_key;
  bool parallel_tool_calls{false};
};

inline void set_sampler_defaults(VellumChatRequest& req, float dry_default, bool ink_house) {
  if (ink_house) {
    req.temperature = 0.85f;
    req.min_p = 0.05f;
  }
  req.dry.multiplier = dry_default;
  if (req.dry.enabled()) {
    req.dry.allowed = 4;
    req.dry.last_n = 2048;
  }
}

template <class Fields>
inline void parse_vellum_dry(const Fields& fields, kps::keel::VellumDry& d) {
  auto present = [&](const char* k) { return fields.count(k) && fields.at(k) != "null"; };
  auto number = [&](const char* k, float& out, double lo, double hi) {
    if (!present(k)) return;
    const double v = vellum_json::parse_number(fields.at(k), k);
    if (v < lo || v > hi) throw std::invalid_argument(std::string(k) + " out of range");
    out = static_cast<float>(v);
  };
  auto length = [&](const char* k, int32_t& out, int32_t lo) {
    if (!present(k)) return;
    const auto v = vellum_json::parse_int64(fields.at(k), k);
    if (v < lo || v > INT32_MAX) throw std::invalid_argument(std::string(k) + " out of range");
    out = static_cast<int32_t>(v);
  };
  number("dry_multiplier", d.multiplier, 0, 1e6);
  number("dry_base", d.base, 1, 1e6);
  length("dry_allowed_length", d.allowed, 1);
  length("dry_penalty_last_n", d.last_n, -1);
  if (present("dry_sequence_breakers")) {
    const auto raw = vellum_json::trim_ws(fields.at("dry_sequence_breakers"));
    if (raw.empty() || raw.front() != '[') throw std::invalid_argument("dry_sequence_breakers must be an array");
    d.breakers.clear();
    size_t bytes = 0;
    for (auto item : kps::keel::native_json_wire::array(raw)) {
      auto s = vellum_json::parse_string(item, "dry_sequence_breakers[]");
      bytes += s.size();
      if (s.empty() || bytes > 1024) throw std::invalid_argument("invalid DRY breaker size");
      d.breakers.push_back(std::move(s));
    }
  }
}

inline VellumChatRequest parse_vellum_chat_request(std::string_view json_body,
                                                   std::string_view default_model_identity = {},
                                                   float dry_default = 0, bool ink_house = false) {
  VellumChatRequest req;
  set_sampler_defaults(req, dry_default, ink_house);
  const std::string_view trimmed = vellum_json::trim_ws(json_body);
  if (!vellum_json::validate_json_object(trimmed)) {
    req.error = "request body must be a valid JSON object";
    return req;
  }

  try {
    const auto fields = kps::keel::native_json_wire::object(trimmed);
    parse_vellum_dry(fields, req.dry);

    if (fields.count("model") && fields.at("model") != "null") {
      req.model = vellum_json::parse_string(fields.at("model"), "model");
    }
    if (!fields.count("messages") || fields.at("messages") == "null") {
      req.error = "missing required 'messages' array";
      return req;
    }
    const std::string_view messages_raw = vellum_json::trim_ws(fields.at("messages"));
    if (messages_raw.empty() || messages_raw.front() != '[') {
      req.error = "'messages' must be a JSON array";
      return req;
    }
    req.messages_json.assign(messages_raw.data(), messages_raw.size());

    if (fields.count("tools") && fields.at("tools") != "null") {
      const std::string_view tools_raw = vellum_json::trim_ws(fields.at("tools"));
      if (tools_raw.empty() || tools_raw.front() != '[') {
        req.error = "'tools' must be a JSON array";
        return req;
      }
      req.tools_json.assign(tools_raw.data(), tools_raw.size());
    }

    VellumPromptOptions prompt_opts;
    prompt_opts.model_identity.assign(default_model_identity.data(), default_model_identity.size());

    if (fields.count("chat_template_kwargs") && fields.at("chat_template_kwargs") != "null") {
      const std::string_view kw_raw = vellum_json::trim_ws(fields.at("chat_template_kwargs"));
      if (!vellum_json::validate_json_object(kw_raw)) {
        req.error = "'chat_template_kwargs' must be a JSON object";
        return req;
      }
      const auto kw = kps::keel::native_json_wire::object(kw_raw);
      if (kw.count("model_identity") && kw.at("model_identity") != "null") {
        prompt_opts.model_identity =
            vellum_json::parse_string(kw.at("model_identity"), "chat_template_kwargs.model_identity");
      }
      if (kw.count("enable_thinking") && kw.at("enable_thinking") != "null") {
        if (!vellum_json::parse_bool(kw.at("enable_thinking"), "chat_template_kwargs.enable_thinking")) {
          prompt_opts.reasoning_effort = "none";
        }
      }
      if (kw.count("reasoning_effort") && kw.at("reasoning_effort") != "null") {
        const auto ev = vellum_json::trim_ws(kw.at("reasoning_effort"));
        if (!ev.empty() && ev.front() == '"') {
          prompt_opts.reasoning_effort = vellum_json::parse_string(ev, "chat_template_kwargs.reasoning_effort");
        } else {
          prompt_opts.reasoning_effort.clear();
          prompt_opts.numeric_reasoning_effort =
              vellum_json::parse_number(ev, "chat_template_kwargs.reasoning_effort");
        }
      }
    }

    if (fields.count("model_identity") && fields.at("model_identity") != "null") {
      prompt_opts.model_identity = vellum_json::parse_string(fields.at("model_identity"), "model_identity");
    }
    if (fields.count("reasoning_effort") && fields.at("reasoning_effort") != "null") {
      const auto ev = vellum_json::trim_ws(fields.at("reasoning_effort"));
      if (!ev.empty() && ev.front() == '"') {
        prompt_opts.reasoning_effort = vellum_json::parse_string(ev, "reasoning_effort");
        prompt_opts.numeric_reasoning_effort.reset();
      } else {
        prompt_opts.reasoning_effort.clear();
        prompt_opts.numeric_reasoning_effort = vellum_json::parse_number(ev, "reasoning_effort");
      }
    }

    req.prompt_input = parse_vellum_oaicompat_input(req.messages_json, req.tools_json, std::move(prompt_opts));
    if (req.prompt_input.messages.empty()) {
      req.error = "'messages' array must not be empty";
      return req;
    }

    // Parse tool_choice.
    if (fields.count("tool_choice") && fields.at("tool_choice") != "null") {
      const std::string_view tc_raw = vellum_json::trim_ws(fields.at("tool_choice"));
      if (!tc_raw.empty() && tc_raw.front() == '"') {
        const std::string mode = vellum_json::parse_string(tc_raw, "tool_choice");
        if (mode == "auto") req.tool_choice.mode = VellumToolChoiceMode::Auto;
        else if (mode == "required") req.tool_choice.mode = VellumToolChoiceMode::Required;
        else if (mode == "none") req.tool_choice.mode = VellumToolChoiceMode::None;
        else {
          req.error = "unsupported tool_choice string: " + mode;
          return req;
        }
      } else if (!tc_raw.empty() && tc_raw.front() == '{') {
        const auto tcf = kps::keel::native_json_wire::object(tc_raw);
        if (!tcf.count("function") || tcf.at("function") == "null") {
          req.error = "object tool_choice requires 'function'";
          return req;
        }
        const auto fn = kps::keel::native_json_wire::object(vellum_json::trim_ws(tcf.at("function")));
        if (!fn.count("name") || fn.at("name") == "null") {
          req.error = "object tool_choice function requires 'name'";
          return req;
        }
        req.tool_choice.mode = VellumToolChoiceMode::Named;
        req.tool_choice.named_function = vellum_json::parse_string(fn.at("name"), "tool_choice.function.name");
      } else {
        req.error = "invalid tool_choice JSON shape";
        return req;
      }
    } else if (req.prompt_input.tools.empty()) {
      req.tool_choice.mode = VellumToolChoiceMode::None;
    }

    if (req.tool_choice.mode == VellumToolChoiceMode::Required && req.prompt_input.tools.empty()) {
      req.error = "tool_choice='required' requires at least one tool in 'tools'";
      return req;
    }
    if (req.tool_choice.mode == VellumToolChoiceMode::Named) {
      bool found = false;
      for (const auto& t : req.prompt_input.tools) {
        if (t.name == req.tool_choice.named_function) {
          found = true;
          break;
        }
      }
      if (!found) {
        req.error = "named tool_choice '" + req.tool_choice.named_function + "' not found in 'tools'";
        return req;
      }
    }

    if (fields.count("stream") && fields.at("stream") != "null") {
      req.stream = vellum_json::parse_bool(fields.at("stream"), "stream");
    }
    if (fields.count("parallel_tool_calls") && fields.at("parallel_tool_calls") != "null") {
      req.parallel_tool_calls = vellum_json::parse_bool(fields.at("parallel_tool_calls"), "parallel_tool_calls");
    }
    if (fields.count("max_tokens") && fields.at("max_tokens") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("max_tokens"), "max_tokens");
      if (v < 1 || v > 1048576) {
        req.error = "max_tokens out of range [1, 1048576]";
        return req;
      }
      req.max_tokens = static_cast<int32_t>(v);
    } else if (fields.count("max_completion_tokens") && fields.at("max_completion_tokens") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("max_completion_tokens"), "max_completion_tokens");
      if (v < 1 || v > 1048576) {
        req.error = "max_completion_tokens out of range [1, 1048576]";
        return req;
      }
      req.max_tokens = static_cast<int32_t>(v);
    } else if (fields.count("n_predict") && fields.at("n_predict") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("n_predict"), "n_predict");
      if (v > 0 && v <= 1048576) req.max_tokens = static_cast<int32_t>(v);
    }

    if (fields.count("temperature") && fields.at("temperature") != "null") {
      const double v = vellum_json::parse_number(fields.at("temperature"), "temperature");
      if (v < 0.0 || v > 100.0) {
        req.error = "temperature out of range [0, 100]";
        return req;
      }
      req.temperature = static_cast<float>(v);
    }
    if (fields.count("top_p") && fields.at("top_p") != "null") {
      const double v = vellum_json::parse_number(fields.at("top_p"), "top_p");
      if (v <= 0.0 || v > 1.0) {
        req.error = "top_p out of range (0, 1]";
        return req;
      }
      req.top_p = static_cast<float>(v);
    }
    if (fields.count("top_k") && fields.at("top_k") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("top_k"), "top_k");
      if (v < 0 || v > 1000000) {
        req.error = "top_k out of range";
        return req;
      }
      req.top_k = static_cast<int32_t>(v);
    }
    if (fields.count("min_p") && fields.at("min_p") != "null") {
      const double v = vellum_json::parse_number(fields.at("min_p"), "min_p");
      if (v < 0.0 || v > 1.0) {
        req.error = "min_p out of range [0, 1]";
        return req;
      }
      req.min_p = static_cast<float>(v);
    }
    if (fields.count("seed") && fields.at("seed") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("seed"), "seed");
      req.seeded = true;
      req.seed = static_cast<uint64_t>(v);
    }
    if (fields.count("ignore_eos") && fields.at("ignore_eos") != "null") {
      req.ignore_eos = vellum_json::parse_bool(fields.at("ignore_eos"), "ignore_eos");
    }
    if (fields.count("cache_prompt") && fields.at("cache_prompt") != "null") {
      req.cache_prompt = vellum_json::parse_bool(fields.at("cache_prompt"), "cache_prompt");
    }
    if (fields.count("id_slot") && fields.at("id_slot") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("id_slot"), "id_slot");
      if (v < -1 || v >= kps::keel::kVellumMaxSlots) {
        req.error = "id_slot out of range";
        return req;
      }
      req.id_slot = static_cast<int32_t>(v);
    }
    if (fields.count("scope_key") && fields.at("scope_key") != "null") {
      req.scope_key = vellum_json::parse_string(fields.at("scope_key"), "scope_key");
    }
    if (fields.count("stop") && fields.at("stop") != "null") {
      const std::string_view sv = vellum_json::trim_ws(fields.at("stop"));
      if (!sv.empty() && sv.front() == '"') {
        std::string s = vellum_json::parse_string(sv, "stop");
        if (!s.empty()) req.stop.push_back(std::move(s));
      } else if (!sv.empty() && sv.front() == '[') {
        for (const auto item : kps::keel::native_json_wire::array(sv)) {
          std::string s = vellum_json::parse_string(item, "stop[]");
          if (!s.empty()) req.stop.push_back(std::move(s));
        }
      } else {
        req.error = "'stop' must be a string or array of strings";
        return req;
      }
    }
  } catch (const std::exception& ex) {
    req.error = ex.what();
    return req;
  }

  req.ok = true;
  return req;
}

inline VellumChatRequest parse_vellum_completion_request(std::string_view json_body, float dry_default = 0,
                                                         bool ink_house = false) {
  VellumChatRequest req;
  set_sampler_defaults(req, dry_default, ink_house);
  req.raw_completion = true;
  req.tool_choice.mode = VellumToolChoiceMode::None;
  const std::string_view trimmed = vellum_json::trim_ws(json_body);
  if (!vellum_json::validate_json_object(trimmed)) {
    req.error = "request body must be a valid JSON object";
    return req;
  }

  try {
    const auto fields = kps::keel::native_json_wire::object(trimmed);
    parse_vellum_dry(fields, req.dry);
    if (fields.count("model") && fields.at("model") != "null") {
      req.model = vellum_json::parse_string(fields.at("model"), "model");
    }
    if (!fields.count("prompt") || fields.at("prompt") == "null") {
      req.error = "missing required 'prompt' string";
      return req;
    }
    req.raw_prompt = vellum_json::parse_string(fields.at("prompt"), "prompt");
    if (req.raw_prompt.empty()) {
      req.error = "'prompt' must not be empty";
      return req;
    }
    if (fields.count("stream") && fields.at("stream") != "null") {
      req.stream = vellum_json::parse_bool(fields.at("stream"), "stream");
    }
    if (fields.count("max_tokens") && fields.at("max_tokens") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("max_tokens"), "max_tokens");
      if (v < 1 || v > 1048576) {
        req.error = "max_tokens out of range [1, 1048576]";
        return req;
      }
      req.max_tokens = static_cast<int32_t>(v);
    } else if (fields.count("n_predict") && fields.at("n_predict") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("n_predict"), "n_predict");
      if (v > 0 && v <= 1048576) req.max_tokens = static_cast<int32_t>(v);
    }
    if (fields.count("temperature") && fields.at("temperature") != "null") {
      req.temperature = static_cast<float>(vellum_json::parse_number(fields.at("temperature"), "temperature"));
    }
    if (fields.count("top_p") && fields.at("top_p") != "null") {
      req.top_p = static_cast<float>(vellum_json::parse_number(fields.at("top_p"), "top_p"));
    }
    if (fields.count("top_k") && fields.at("top_k") != "null") {
      req.top_k = static_cast<int32_t>(vellum_json::parse_int64(fields.at("top_k"), "top_k"));
    }
    if (fields.count("min_p") && fields.at("min_p") != "null") {
      req.min_p = static_cast<float>(vellum_json::parse_number(fields.at("min_p"), "min_p"));
    }
    if (fields.count("seed") && fields.at("seed") != "null") {
      req.seeded = true;
      req.seed = static_cast<uint64_t>(vellum_json::parse_int64(fields.at("seed"), "seed"));
    }
    if (fields.count("ignore_eos") && fields.at("ignore_eos") != "null") {
      req.ignore_eos = vellum_json::parse_bool(fields.at("ignore_eos"), "ignore_eos");
    }
    if (fields.count("cache_prompt") && fields.at("cache_prompt") != "null") {
      req.cache_prompt = vellum_json::parse_bool(fields.at("cache_prompt"), "cache_prompt");
    }
    if (fields.count("id_slot") && fields.at("id_slot") != "null") {
      const int64_t v = vellum_json::parse_int64(fields.at("id_slot"), "id_slot");
      if (v < -1 || v >= kps::keel::kVellumMaxSlots) {
        req.error = "id_slot out of range";
        return req;
      }
      req.id_slot = static_cast<int32_t>(v);
    }
    if (fields.count("scope_key") && fields.at("scope_key") != "null") {
      req.scope_key = vellum_json::parse_string(fields.at("scope_key"), "scope_key");
    }
    if (fields.count("stop") && fields.at("stop") != "null") {
      const std::string_view sv = vellum_json::trim_ws(fields.at("stop"));
      if (!sv.empty() && sv.front() == '"') {
        std::string s = vellum_json::parse_string(sv, "stop");
        if (!s.empty()) req.stop.push_back(std::move(s));
      } else if (!sv.empty() && sv.front() == '[') {
        for (const auto item : kps::keel::native_json_wire::array(sv)) {
          std::string s = vellum_json::parse_string(item, "stop[]");
          if (!s.empty()) req.stop.push_back(std::move(s));
        }
      }
    }
  } catch (const std::exception& ex) {
    req.error = ex.what();
    return req;
  }

  req.ok = true;
  return req;
}

// Index only this request's immutable prompt. Every candidate match is verified
// against prompt tokens, so a hash collision never produces a false match, and
// no generated suffix can seed its own feedback.
class InkwellPromptIndex {
 public:
  static constexpr int kMatch = 8;
  static constexpr int kColdMatch = 6;
  static constexpr int kShortMatch = 4;
  static constexpr int kLocalScan = 96;

  void reset(std::span<const int32_t> prompt) {
    ends_.clear();
    unique_cold_.clear();
    width_ = 4;
    retry_at_ = kColdMatch;
    cursor_ = 0;
    anchor_end_ = 0;
    last_end_ = 0;
    if (prompt.size() < kColdMatch + 3) return;
    size_t cap = 64;
    while (cap < prompt.size() * 2 && cap < (1u << 18)) cap *= 2;
    unique_cold_.assign(cap, 0);
    for (size_t end = kColdMatch; end + 3 <= prompt.size(); ++end) {
      const size_t b = bucket(prompt.subspan(end - kColdMatch, kColdMatch), unique_cold_.size());
      unique_cold_[b] = (unique_cold_[b] == 0) ? static_cast<int32_t>(end) : -1;
    }
    if (prompt.size() < kMatch + 3) return;
    ends_.assign(cap, 0);
    for (size_t end = kMatch; end + 3 <= prompt.size(); ++end)
      ends_[bucket(prompt.subspan(end - kMatch, kMatch), ends_.size())] = static_cast<int32_t>(end);
  }

  int propose(std::span<const int32_t> prompt, std::span<const int32_t> history,
              int remaining, kps::keel::solospec::VellumTreePlan& plan) const {
    if ((ends_.empty() && unique_cold_.empty()) || remaining < 3 ||
        history.size() < prompt.size() + static_cast<size_t>(retry_at_)) return 0;
    const size_t generated = history.size() - prompt.size();
    int end = 0;
    bool strong_match = false;

    // 1. Exact cursor continuation after a fully accepted verbatim span:
    // immune to repeated 8-grams or hash bucket collisions mid-copy.
    if (cursor_ >= kShortMatch && static_cast<size_t>(cursor_) < prompt.size() &&
        generated >= kShortMatch) {
      const auto tail4 = history.last(kShortMatch);
      if (std::equal(tail4.begin(), tail4.end(), prompt.begin() + (cursor_ - kShortMatch))) {
        end = cursor_;
        strong_match = true;
      }
    }

    // 2. Global 8-gram exact match.
    if (end == 0 && !ends_.empty() && generated >= kMatch) {
      const auto tail8 = history.last(kMatch);
      const int e8 = ends_[bucket(tail8, ends_.size())];
      if (e8 >= kMatch && static_cast<size_t>(e8) < prompt.size() &&
          std::equal(tail8.begin(), tail8.end(), prompt.begin() + (e8 - kMatch))) {
        end = e8;
        strong_match = true;
      }
    }

    // 3. Local-window 4-gram re-sync right after an in-place edit.
    if (end == 0 && anchor_end_ >= kShortMatch && generated >= kShortMatch) {
      const auto tail4 = history.last(kShortMatch);
      const size_t lo = static_cast<size_t>(std::max(kShortMatch, anchor_end_ - 8));
      const size_t hi = std::min(prompt.size() - 3,
                                 static_cast<size_t>(anchor_end_) + static_cast<size_t>(kLocalScan));
      for (size_t e = lo; e <= hi; ++e) {
        if (std::equal(tail4.begin(), tail4.end(), prompt.begin() + (e - kShortMatch))) {
          end = static_cast<int>(e);
          break;
        }
      }
    }

    // 4. Globally unique 6-gram anchor for fast cold-start lock-on without prose false positives.
    if (end == 0 && !unique_cold_.empty() && generated >= kColdMatch) {
      const auto tail6 = history.last(kColdMatch);
      const int e6 = unique_cold_[bucket(tail6, unique_cold_.size())];
      if (e6 >= kColdMatch && static_cast<size_t>(e6) < prompt.size() &&
          std::equal(tail6.begin(), tail6.end(), prompt.begin() + (e6 - kColdMatch))) {
        end = e6;
      }
    }

    if (end <= 0) return 0;
    const int eff_width = strong_match ? std::max(width_, 8) : width_;
    const int count = std::min({eff_width - 1, remaining, static_cast<int>(prompt.size()) - end});
    if (count < 3) return 0;
    plan = {};
    plan.base_pos = static_cast<int32_t>(history.size()) - 1;
    plan.n_nodes = count + 1;
    plan.token_ids[0] = history.back();
    plan.parent_idx[0] = -1;
    for (int i = 1; i <= count; ++i) {
      plan.token_ids[i] = prompt[end + i - 1];
      plan.parent_idx[i] = i - 1;
    }
    if (!plan.rebuild_metadata() || !plan.validate()) return 0;
    last_end_ = end;
    return count;
  }

  void settle(int accepted, int proposed, int generated) {
    if (accepted == proposed) {
      width_ = std::min(std::max(width_, 8) * 2, kps::keel::kVellumMaxDecodeRowsPerOwner);
      cursor_ = last_end_ + accepted + 1;
      anchor_end_ = cursor_;
    } else {
      cursor_ = 0;
      if (accepted >= 3) {
        anchor_end_ = last_end_ + accepted;
        width_ = std::max(8, width_ / 2);
        retry_at_ = generated + 1;
      } else if (accepted > 0) {
        anchor_end_ = last_end_ + accepted;
        width_ = 4;
        retry_at_ = generated + 1;
      } else {
        anchor_end_ = 0;
        width_ = 4;
        retry_at_ = generated + kMatch;
      }
    }
  }

 private:
  static size_t bucket(std::span<const int32_t> ids, size_t cap) {
    uint64_t h = 14695981039346656037ULL;
    for (auto id : ids) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
    return (h ^ (h >> 32)) & (cap - 1);
  }
  std::vector<int32_t> ends_;
  std::vector<int32_t> unique_cold_;
  int width_{4};
  int retry_at_{kColdMatch};
  int cursor_{0};
  int anchor_end_{0};
  mutable int last_end_{0};
};

struct VellumServerConfig {
  bool ink_prompt_reuse{false};
  std::string model_alias{"vellum-v1"};
  std::string model_path{};
  std::string serve_id{"vellum-serve"};
  std::string default_model_identity{};
  uint64_t serve_generation{1};
  int32_t max_slots{8};
  int32_t max_ctx_per_slot{1048576};
  int32_t default_max_tokens{4096};
  int32_t prefill_chunk_size{1024};
  int32_t mixed_prefill_budget{1024};
  int32_t slot_idle_ttl_s{1800};
  int32_t min_free_ram_mib{8192};
  int32_t draft_max{2};
  bool enable_dspark{true};
  bool enable_solospec{false};
  int32_t solospec_block{16};
  int32_t solospec_verify_nodes{12};
  int32_t solospec_mask_token_id{0};
  int32_t solospec_carry_top_k{8};
  int32_t solospec_max_batch{32};
  bool solospec_tree_mode{true};
  bool calibrated_tree{false};
  bool adaptive_b4{false};
  const kps::keel::solospec::SoloSpecLiteTreeHead* solospec_litetree{nullptr};
  bool enable_tool_grammar{true};
  float dry_default{0};
  bool ink_house{false};
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::TQ4};
  int64_t kv_pool_tokens{0};
};

class VellumServer {
 public:
  [[nodiscard]] static int32_t adaptive_solospec_max_k() noexcept {
    static const int32_t kMaxK = []() {
      const char* v = std::getenv("ANNUL_SOLOSPEC_ADAPTIVE_MAX_K");
      return (v != nullptr && v[0] != '\0') ? std::max(1, std::atoi(v)) : 4;
    }();
    return kMaxK;
  }

  VellumServer(kps::keel::VellumHipBackend& backend,
               const kps::keel::TokenizerTable& tokenizer,
               VellumServerConfig cfg = {})
      : backend_(backend),
        tokenizer_(tokenizer),
        cfg_(normalize_server_config(std::move(cfg))),
        created_epoch_(unix_now_seconds()) {
    const auto& arch = backend_.arch();
    backend_logit_vocab_ = std::max<int32_t>(1, arch.vocab_size);
    vocab_unpadded_ = (arch.vocab_unpadded > 0 && arch.vocab_unpadded <= backend_logit_vocab_)
                          ? arch.vocab_unpadded
                          : backend_logit_vocab_;
    if (!tokenizer_.tokens.empty() &&
        static_cast<int32_t>(tokenizer_.tokens.size()) < vocab_unpadded_) {
      vocab_unpadded_ = static_cast<int32_t>(tokenizer_.tokens.size());
    }

    auto find_sp = [&](std::string_view lit) -> std::optional<uint32_t> {
      const auto it = tokenizer_.piece_to_id.find(std::string(lit));
      if (it == tokenizer_.piece_to_id.end()) return std::nullopt;
      if (it->second >= static_cast<uint64_t>(vocab_unpadded_)) return std::nullopt;
      return static_cast<uint32_t>(it->second);
    };
    tok_content_thinking_ = find_sp("<|content_thinking|>");
    tok_content_text_ = find_sp("<|content_text|>");
    tok_end_message_ = find_sp("<|end_message|>");
    tok_end_sampling_ = find_sp("<|content_model_end_sampling|>");

    if (cfg_.enable_tool_grammar && tokenizer_.loaded && !tokenizer_.tokens.empty()) {
      tool_vocab_ = kps::keel::NativeToolGrammarVocab::build(
          tokenizer_,
          kps::keel::ToolGrammarFamily::Inkling,
          static_cast<std::size_t>(vocab_unpadded_));
    }

    // Precompute EOG token table for ignore_eos masking (excluding <|end_message|>).
    for (int32_t v = 0; v < vocab_unpadded_; ++v) {
      if (is_eog_token(v)) {
        all_eog_ids_.push_back(v);
      }
    }

    slots_.reserve(static_cast<std::size_t>(cfg_.max_slots));
    snapshots_.resize(static_cast<std::size_t>(cfg_.max_slots));
    for (int32_t i = 0; i < cfg_.max_slots; ++i) {
      const uint64_t init_scope = alloc_scope_id();
      slots_.push_back(std::make_unique<SlotRuntime>(i, init_scope));
      snapshots_[static_cast<std::size_t>(i)].id = i;
      snapshots_[static_cast<std::size_t>(i)].n_ctx = cfg_.max_ctx_per_slot;
      snapshots_[static_cast<std::size_t>(i)].scope_id = init_scope;
    }
  }

  ~VellumServer() { stop(); }

  VellumServer(const VellumServer&) = delete;
  VellumServer& operator=(const VellumServer&) = delete;

  bool start(std::string& err) {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (running_.load(std::memory_order_acquire)) return true;

    for (auto& sp : slots_) {
      if (!backend_.alloc_slot(sp->id, cfg_.max_ctx_per_slot, sp->scope_id, err)) {
        for (int32_t j = 0; j < sp->id; ++j) backend_.free_slot(j);
        return false;
      }
    }

    stop_requested_.store(false, std::memory_order_release);
    fatal_fault_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    publish_snapshots();
    scheduler_thread_ = std::thread([this] { scheduler_loop(); });
    return true;
  }

  void stop() {
    std::thread to_join;
    {
      std::lock_guard<std::mutex> lock(lifecycle_mu_);
      if (!running_.load(std::memory_order_acquire)) return;
      stop_requested_.store(true, std::memory_order_release);
      wake_scheduler();
      to_join = std::move(scheduler_thread_);
      running_.store(false, std::memory_order_release);
    }
    if (to_join.joinable()) to_join.join();
    for (auto& sp : slots_) {
      backend_.free_slot(sp->id);
    }
  }

  [[nodiscard]] bool is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
  }

  [[nodiscard]] const VellumServerConfig& config() const noexcept { return cfg_; }

  void bind_http_edge(HttpEdge& edge) {
    edge.set_chat_request_handler([this](HttpRequest&& req) {
      return handle_chat_request(std::move(req));
    });
    edge.set_completion_request_handler([this](HttpRequest&& req) {
      return handle_completion_request(std::move(req));
    });
    edge.set_model_utility_handler([this](HttpRequest&& req) {
      return handle_utility_request(std::move(req));
    });
    edge.set_models_handler([this]() { return models_json(); });
    edge.set_slots_handler([this]() { return slots_json(); });
    edge.set_props_handler([this]() { return props_json(); });
    const char* spec_mode =
        (cfg_.enable_solospec && backend_.solospec_ready())
            ? "solospec"
            : (cfg_.enable_dspark && backend_.dspark_ready() ? "dspark" : "plain");
    edge.set_health_note("vellum:" + cfg_.model_alias + ":" + spec_mode);
  }

  ChatPathResult handle_chat_request(HttpRequest&& http_req) {
    if (!running_.load(std::memory_order_acquire) || fatal_fault_.load(std::memory_order_acquire)) {
      return error_result(503, "VellumServer is unavailable", "service_unavailable");
    }

    auto parsed = parse_vellum_chat_request(http_req.body_view(), cfg_.default_model_identity, cfg_.dry_default, cfg_.ink_house);
    if (!parsed.ok) {
      return error_result(400, parsed.error, "invalid_request_error");
    }
    if (parsed.id_slot >= cfg_.max_slots) {
      return error_result(400, "id_slot exceeds configured max_slots", "invalid_request_error");
    }

    std::string prompt_text;
    try {
      prompt_text = render_vellum_prompt(parsed.prompt_input);
    } catch (const std::exception& ex) {
      return error_result(400, std::string("failed to render Vellum prompt: ") + ex.what(),
                          "invalid_request_error");
    }

    return admit_encoded_request(std::move(http_req), std::move(parsed), prompt_text);
  }

  ChatPathResult handle_completion_request(HttpRequest&& http_req) {
    if (!running_.load(std::memory_order_acquire) || fatal_fault_.load(std::memory_order_acquire)) {
      return error_result(503, "VellumServer is unavailable", "service_unavailable");
    }

    auto parsed = parse_vellum_completion_request(http_req.body_view(), cfg_.dry_default, cfg_.ink_house);
    if (!parsed.ok) {
      return error_result(400, parsed.error, "invalid_request_error");
    }
    if (parsed.id_slot >= cfg_.max_slots) {
      return error_result(400, "id_slot exceeds configured max_slots", "invalid_request_error");
    }

    const std::string prompt_text = parsed.raw_prompt;
    return admit_encoded_request(std::move(http_req), std::move(parsed), prompt_text);
  }

  ChatPathResult handle_chat_json(std::string_view json_body,
                                  std::string scope_key = {},
                                  std::function<bool()> transport_cancelled = {}) {
    HttpRequest req;
    req.method = "POST";
    req.target = "/v1/chat/completions";
    req.body.assign(json_body.data(), json_body.size());
    req.request_id = next_local_req_id_.fetch_add(1);
    req.vellum_hop_envelope = std::move(scope_key);
    req.transport_cancelled = std::move(transport_cancelled);
    req.ok = true;
    return handle_chat_request(std::move(req));
  }

  [[nodiscard]] std::string health_json() const {
    int32_t idle = 0;
    int32_t active = 0;
    int32_t cached = 0;
    uint64_t resident_pages = 0;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      for (const auto& s : snapshots_) {
        if (s.is_processing) ++active;
        else {
          ++idle;
          if (s.n_past > 0) ++cached;
        }
        resident_pages += s.kv_pages_resident;
      }
    }
    std::size_t queued = 0;
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      queued = pending_queue_.size();
    }
    const uint64_t proposed = total_draft_proposed_.load(std::memory_order_relaxed);
    const uint64_t accepted = total_draft_accepted_.load(std::memory_order_relaxed);
    const double rate =
        proposed > 0 ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
    char rate_buf[32];
    std::snprintf(rate_buf, sizeof(rate_buf), "%.4f", rate);

    const bool faulted = fatal_fault_.load(std::memory_order_acquire);
    const uint64_t payload_rsv = backend_.global_payload_reserved_bytes();
    const uint64_t payload_bk = backend_.global_payload_backed_bytes();
    const uint64_t scale_rsv = backend_.global_scale_reserved_bytes();
    const uint64_t scale_bk = backend_.global_scale_backed_bytes();
    const uint64_t mem_avail = read_host_mem_available_bytes();
    std::string out;
    out.reserve(768);
    out += "{\"status\":";
    out += faulted ? "\"error\"" : "\"ok\"";
    out += ",\"model\":";
    out += vellum_json::quote(cfg_.model_alias);
    out += ",\"serve_id\":";
    out += vellum_json::quote(cfg_.serve_id);
    out += ",\"serve_generation\":" + std::to_string(cfg_.serve_generation);
    out += ",\"elastic_kv\":";
    out += backend_.elastic_global_kv_active() ? "true" : "false";
    out += ",\"slots_total\":" + std::to_string(cfg_.max_slots);
    out += ",\"slots_idle\":" + std::to_string(idle);
    out += ",\"slots_cached\":" + std::to_string(cached);
    out += ",\"slots_active\":" + std::to_string(active);
    out += ",\"slots_queued\":" + std::to_string(queued);
    out += ",\"slot_idle_ttl_s\":" + std::to_string(cfg_.slot_idle_ttl_s);
    out += ",\"min_free_ram_mib\":" + std::to_string(cfg_.min_free_ram_mib);
    out += ",\"kv_pages_resident\":" + std::to_string(resident_pages);
    out += ",\"global_kv_quant\":";
    out += vellum_json::quote(kps::keel::tq_kv::kv_quant_mode_name(cfg_.kv_quant));
    out += ",\"kv_pool_tokens\":" + std::to_string(cfg_.kv_pool_tokens);
    if (payload_rsv) {
      out += ",\"global_payload_reserved_bytes\":" + std::to_string(payload_rsv);
      out += ",\"global_payload_backed_bytes\":" + std::to_string(payload_bk);
      out += ",\"kv_reserved_bytes\":" + std::to_string(payload_rsv + scale_rsv);
      out += ",\"kv_resident_bytes\":" + std::to_string(payload_bk + scale_bk);
    }
    out += ",\"mem_available_bytes\":" + std::to_string(mem_avail);
    out += ",\"pressure_evictions\":" +
           std::to_string(pressure_evictions_.load(std::memory_order_relaxed));
    out += ",\"dspark_ready\":";
    out += (cfg_.enable_dspark && backend_.dspark_ready()) ? "true" : "false";
    out += ",\"solospec_ready\":";
    out += (cfg_.enable_solospec && backend_.solospec_ready()) ? "true" : "false";
    out += ",\"solospec_block\":" + std::to_string(cfg_.solospec_block);
    out += ",\"solospec_verify\":" + std::to_string(cfg_.solospec_verify_nodes);
    out += ",\"draft_max\":" + std::to_string(cfg_.draft_max);
    out += ",\"draft_proposed\":" + std::to_string(proposed);
    out += ",\"draft_accepted\":" + std::to_string(accepted);
    out += ",\"draft_accept_rate\":";
    out += rate_buf;
    out += "}";
    return out;
  }

  [[nodiscard]] std::string props_json() const {
    const std::string health = health_json();
    std::string out;
    out.reserve(health.size() + 384);
    out.append(health.data(), health.size() - 1);
    out += ",\"total_slots\":" + std::to_string(cfg_.max_slots);
    out += ",\"model_path\":";
    out += vellum_json::quote(cfg_.model_path.empty() ? cfg_.model_alias : cfg_.model_path);
    out += ",\"default_generation_settings\":{\"n_ctx\":" + std::to_string(cfg_.max_ctx_per_slot);
    VellumChatRequest defaults;
    set_sampler_defaults(defaults, cfg_.dry_default, cfg_.ink_house);
    out += ",\"params\":{\"n_predict\":-1,\"temperature\":" + std::to_string(defaults.temperature);
    out += ",\"top_p\":1.0,\"top_k\":0,\"min_p\":" + std::to_string(defaults.min_p);
    out += ",\"dry_multiplier\":" + std::to_string(defaults.dry.multiplier);
    out += ",\"dry_allowed_length\":" + std::to_string(defaults.dry.allowed);
    out += ",\"dry_penalty_last_n\":" + std::to_string(defaults.dry.last_n) + "}}";
    out += ",\"modalities\":{\"vision\":false,\"video\":false,\"audio\":false}";
    out += ",\"tool_grammar_enabled\":";
    out += cfg_.enable_tool_grammar ? "true" : "false";
    out += ",\"tool_grammar_mask_fires\":" +
           std::to_string(total_tool_grammar_mask_fires_.load(std::memory_order_relaxed));
    out += "}";
    return out;
  }

  [[nodiscard]] std::string models_json() const {
    return "{\"object\":\"list\",\"data\":[{\"id\":" + vellum_json::quote(cfg_.model_alias) +
           ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_) +
           ",\"owned_by\":\"kps-annul\"}]}";
  }

  [[nodiscard]] std::string slots_json() const {
    std::vector<SlotSnapshot> snap;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      snap = snapshots_;
    }
    std::string out = "[";
    out.reserve(snap.size() * 256 + 16);
    for (std::size_t i = 0; i < snap.size(); ++i) {
      if (i != 0) out.push_back(',');
      const auto& s = snap[i];
      out += "{\"id\":" + std::to_string(s.id);
      out += ",\"state\":";
      out += vellum_json::quote(s.state);
      out += ",\"is_processing\":";
      out += s.is_processing ? "true" : "false";
      out += ",\"n_ctx\":" + std::to_string(s.n_ctx);
      out += ",\"n_past\":" + std::to_string(s.n_past);
      out += ",\"scope_id\":" + std::to_string(s.scope_id);
      out += ",\"kv_pages_resident\":" + std::to_string(s.kv_pages_resident);
      out += ",\"prompt_tokens\":" + std::to_string(s.prompt_tokens);
      out += ",\"generated_tokens\":" + std::to_string(s.generated_tokens);
      out += ",\"draft_accepted\":" + std::to_string(s.draft_accepted);
      out += ",\"draft_proposed\":" + std::to_string(s.draft_proposed);
      out += ",\"request_id\":" + std::to_string(s.request_id);
      out += ",\"lease_generation\":" + std::to_string(s.lease_generation);
      out += ",\"task_id\":" + std::to_string(s.task_id);
      out += "}";
    }
    out.push_back(']');
    return out;
  }

  HttpRouteResponse handle_slot_evict(std::string_view body) {
    SlotEvictionPin pin;
    try {
      pin = parse_slot_eviction(body);
    } catch (const std::exception& ex) {
      return HttpRouteResponse{400, format_error_json(ex.what(), "invalid_eviction_pin"), "application/json"};
    }

    if (pin.slot_id < 0 || pin.slot_id >= cfg_.max_slots) {
      return HttpRouteResponse{404, format_error_json("slot_id out of range", "slot_not_found"), "application/json"};
    }

    std::shared_ptr<LaneTask> target_task;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      const auto& s = snapshots_[static_cast<std::size_t>(pin.slot_id)];
      if (!s.is_processing ||
          !pin.matches(cfg_.serve_id, cfg_.serve_generation, s.request_id,
                       s.lease_generation, s.id, s.task_id)) {
        return HttpRouteResponse{
            409,
            format_error_json("slot eviction owner pin does not match active slot lease", "eviction_pin_mismatch"),
            "application/json"};
      }
      target_task = s.active_task.lock();
    }

    if (target_task) {
      target_task->evicted.store(true, std::memory_order_release);
      target_task->cancelled.store(true, std::memory_order_release);
      wake_scheduler();
      return HttpRouteResponse{
          200,
          "{\"evicted\":true,\"slot_id\":" + std::to_string(pin.slot_id) +
              ",\"request_id\":" + std::to_string(pin.request_id) + "}",
          "application/json"};
    }
    return HttpRouteResponse{
        409,
        format_error_json("slot already released before eviction", "slot_idle"),
        "application/json"};
  }

  HttpRouteResponse handle_utility_request(HttpRequest&& req) {
    if (req.target == "/slots/evict") {
      return handle_slot_evict(req.body_view());
    }
    if (req.target == "/cache/reclaim") {
      reclaim_idle_caches_.store(true, std::memory_order_release);
      wake_scheduler();
      return HttpRouteResponse{200, "{\"reclaim_requested\":true}", "application/json"};
    }
    if (req.target == "/tokenize") {
      try {
        const auto trimmed = vellum_json::trim_ws(req.body_view());
        if (!vellum_json::validate_json_object(trimmed)) {
          return HttpRouteResponse{400, format_error_json("JSON object required", "bad_request"), "application/json"};
        }
        const auto fields = kps::keel::native_json_wire::object(trimmed);
        if (!fields.count("content")) {
          return HttpRouteResponse{400, format_error_json("missing 'content'", "bad_request"), "application/json"};
        }
        const std::string content = vellum_json::parse_string(fields.at("content"), "content");
        bool parse_special = false;
        if (fields.count("parse_special")) {
          parse_special = vellum_json::parse_bool(fields.at("parse_special"), "parse_special");
        }
        const auto ids = kps::keel::tokenize(tokenizer_, content, /*add_special=*/false, parse_special);
        std::string out = "{\"tokens\":[";
        for (std::size_t i = 0; i < ids.size(); ++i) {
          if (i != 0) out.push_back(',');
          out += std::to_string(ids[i]);
        }
        out += "]}";
        return HttpRouteResponse{200, std::move(out), "application/json"};
      } catch (const std::exception& ex) {
        return HttpRouteResponse{400, format_error_json(ex.what(), "bad_request"), "application/json"};
      }
    }
    if (req.target == "/apply-template") {
      const auto parsed = parse_vellum_chat_request(req.body_view(), cfg_.default_model_identity);
      if (!parsed.ok) {
        return HttpRouteResponse{400, format_error_json(parsed.error, "bad_request"), "application/json"};
      }
      try {
        const std::string prompt = render_vellum_prompt(parsed.prompt_input);
        return HttpRouteResponse{200, "{\"prompt\":" + vellum_json::quote(prompt) + "}", "application/json"};
      } catch (const std::exception& ex) {
        return HttpRouteResponse{400, format_error_json(ex.what(), "bad_request"), "application/json"};
      }
    }
    return HttpRouteResponse{404, format_error_json("unknown utility route", "not_found"), "application/json"};
  }

 private:
  struct EmittedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
  };

  struct LaneTask {
    uint64_t request_id{0};
    int32_t task_id{0};
    uint64_t created_epoch{0};
    std::string completion_id;
    std::string model_name;
    std::string scope_key;
    VellumChatRequest req;
    std::vector<int32_t> prompt_tokens;
    std::function<bool()> transport_cancelled;

    std::atomic<bool> cancelled{false};
    std::atomic<bool> evicted{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> sse_events;
    bool finished{false};
    bool ok{false};
    int http_status{200};
    std::string error_message;

    std::string content;
    std::string reasoning_content;
    std::vector<EmittedToolCall> tool_calls;
    std::string finish_reason{"stop"};
    int32_t prompt_tokens_count{0};
    int32_t cached_tokens_count{0};
    int32_t completion_tokens_count{0};
    InkwellPromptIndex prompt_index;
    uint64_t reuse_proposed{0}, reuse_accepted{0};
    uint64_t draft_proposed{0};
    uint64_t draft_accepted{0};
    double prompt_ms{0.0};
    double predicted_ms{0.0};

    [[nodiscard]] bool is_cancelled() const {
      if (cancelled.load(std::memory_order_acquire)) return true;
      if (transport_cancelled && transport_cancelled()) return true;
      return false;
    }

    void push_sse(std::string evt) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        sse_events.push_back(std::move(evt));
      }
      cv.notify_one();
    }

    void finish_success(std::string final_sse = {}) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        if (!final_sse.empty()) sse_events.push_back(std::move(final_sse));
        ok = true;
        http_status = 200;
        finished = true;
      }
      cv.notify_all();
    }

    void finish_error(int status, std::string msg, std::string error_sse = {}) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        if (!error_sse.empty()) sse_events.push_back(std::move(error_sse));
        ok = false;
        http_status = status;
        error_message = std::move(msg);
        finished = true;
      }
      cv.notify_all();
    }
  };

  class VellumSseStream final : public ChatPathResult::Stream {
   public:
    VellumSseStream(std::shared_ptr<LaneTask> task, std::function<void()> wake_fn)
        : task_(std::move(task)), wake_fn_(std::move(wake_fn)) {}

    ~VellumSseStream() override { cancel(); }

    bool next(std::string* sse_event) override {
      if (!sse_event || done_) return false;
      std::unique_lock<std::mutex> lock(task_->mu);
      while (task_->sse_events.empty() && !task_->finished) {
        if (task_->is_cancelled()) {
          task_->cancelled.store(true, std::memory_order_release);
          lock.unlock();
          if (wake_fn_) wake_fn_();
          done_ = true;
          return false;
        }
        task_->cv.wait_for(lock, std::chrono::milliseconds(200), [&] {
          return !task_->sse_events.empty() || task_->finished;
        });
      }
      if (!task_->sse_events.empty()) {
        *sse_event = std::move(task_->sse_events.front());
        task_->sse_events.pop_front();
        return true;
      }
      done_ = true;
      return false;
    }

    void cancel() override {
      if (task_) {
        task_->cancelled.store(true, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lock(task_->mu);
          task_->cv.notify_all();
        }
        if (wake_fn_) wake_fn_();
      }
      done_ = true;
    }

   private:
    std::shared_ptr<LaneTask> task_;
    std::function<void()> wake_fn_;
    bool done_{false};
  };

  enum class SlotPhase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };

  struct SlotRuntime {
    kps::keel::solospec::B4VerifyCosts b4_costs{};
    int32_t id{0};
    uint64_t scope_id{0};
    uint64_t lease_generation{0};
    SlotPhase phase{SlotPhase::Idle};

    // Scope-fenced LRU prefix cache custody (valid when phase == Idle).
    std::string cached_scope_key;
    std::vector<int32_t> cached_tokens;
    int32_t cached_sealed_len{0};
    uint64_t last_used_seq{0};
    std::chrono::steady_clock::time_point last_used_at{};

    // Active execution state.
    std::shared_ptr<LaneTask> task;
    int32_t prefill_pos{0};
    int32_t kv_len{0};
    int32_t prompt_len{0};
    int32_t cached_prefix_len{0};
    bool sealed{false};
    int32_t sealed_len{0};
    int32_t generated_tokens{0};
    int32_t max_new_tokens{0};
    int32_t pending_input_token{-1};
    bool snapshot_active{false};
    int32_t snapshot_base_pos{0};
    bool dspark_taps_stale{false};
    std::vector<int32_t> history;
    std::unique_ptr<kps::keel::NativeToolGrammarOwner> tool_constraint;
    std::unique_ptr<kps::keel::NativeVellumSampler> sampler;
    VellumStreamParser parser;
    std::string raw_text;
    std::size_t raw_published{0};

    // Per-step frame scratch (kept alive across forward_mixed_frame).
    std::vector<int32_t> span_tokens;
    std::vector<int32_t> draft_buf;
    int32_t step_n_draft{0};
    bool step_is_solospec{false};
    bool step_is_tree{false};
    kps::keel::solospec::VellumTreePlan step_tree{};
    kps::keel::decode_opt::SoloSpecTreeScratch tree_scratch{};
    kps::keel::solospec::SoloSpecCarryState carry_state{};
    bool mask_eog_active{false};

    uint64_t draft_proposed{0};
    uint64_t draft_accepted{0};
    std::mt19937_64 draft_rng{0x764c4d4452414654ULL};
    std::chrono::steady_clock::time_point t_start{};
    std::chrono::steady_clock::time_point t_prefill_done{};
    bool sse_role_emitted{false};
    std::size_t stop_holdback_bytes{0};
    int32_t streamed_tool_index{0};
    std::vector<EmittedToolCall> emitted_tools;

    SlotRuntime(int32_t slot_id, uint64_t init_scope) : id(slot_id), scope_id(init_scope) {}
  };

  struct SlotSnapshot {
    int32_t id{0};
    std::string state{"idle"};
    bool is_processing{false};
    int32_t n_ctx{0};
    int32_t n_past{0};
    uint64_t scope_id{0};
    uint32_t kv_pages_resident{0};
    int32_t prompt_tokens{0};
    int32_t generated_tokens{0};
    uint64_t draft_accepted{0};
    uint64_t draft_proposed{0};
    uint64_t request_id{0};
    uint64_t lease_generation{0};
    int32_t task_id{0};
    std::weak_ptr<LaneTask> active_task;
  };

  [[nodiscard]] static bool is_unrecoverable_kfd_fault(std::string_view err) noexcept {
    return err.find("KFD runtime previously faulted") != std::string_view::npos ||
           err.find("KFD signal wait timeout") != std::string_view::npos ||
           err.find("KFD WAIT_EVENTS timeout") != std::string_view::npos ||
           err.find("AMDKFD_IOC_") != std::string_view::npos ||
           err.find("AQL ring backpressure timeout") != std::string_view::npos ||
           err.find("Null AQL completion signal") != std::string_view::npos ||
           err.find("KfdRuntime") != std::string_view::npos ||
           err.find("kfd_faulted") != std::string_view::npos;
  }

  static VellumServerConfig normalize_server_config(VellumServerConfig c) {
    if (c.max_slots < 1) c.max_slots = 1;
    if (c.max_slots > kps::keel::kVellumMaxSlots) c.max_slots = kps::keel::kVellumMaxSlots;
    if (c.max_ctx_per_slot < 16) c.max_ctx_per_slot = 16;
    if (c.default_max_tokens < 1) c.default_max_tokens = 256;
    if (c.prefill_chunk_size < 1) c.prefill_chunk_size = 1024;
    if (c.prefill_chunk_size > kps::keel::kVellumMaxPurePrefillRows) {
      c.prefill_chunk_size = kps::keel::kVellumMaxPurePrefillRows;
    }
    if (c.mixed_prefill_budget < kps::keel::kVellumPrefillAlign) {
      c.mixed_prefill_budget = kps::keel::kVellumPrefillAlign;
    }
    if (c.mixed_prefill_budget > kps::keel::kVellumMaxMixedPrefillRows) {
      c.mixed_prefill_budget = kps::keel::kVellumMaxMixedPrefillRows;
    }
    if (c.draft_max < 0) c.draft_max = 0;
    if (c.draft_max > kps::keel::kVellumMaxDecodeRowsPerOwner - 1) {
      c.draft_max = kps::keel::kVellumMaxDecodeRowsPerOwner - 1;
    }
    if (c.model_alias.empty()) c.model_alias = "vellum-v1";
    if (c.serve_id.empty()) c.serve_id = c.model_alias;
    return c;
  }

  static uint64_t unix_now_seconds() noexcept {
    const auto now = std::chrono::system_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count());
  }

  static std::string format_error_json(std::string_view message, std::string_view code) {
    return "{\"error\":{\"message\":" + vellum_json::quote(message) +
           ",\"type\":\"invalid_request_error\",\"code\":" + vellum_json::quote(code) + "}}";
  }

  static ChatPathResult error_result(int status, std::string_view message, std::string_view code) {
    return ChatPathResult{status, format_error_json(message, code), true, nullptr, {}};
  }

  static std::string sse_chat_chunk(const LaneTask& task,
                                    std::string_view delta_json,
                                    std::string_view finish_reason_json,
                                    std::string_view usage_extra = {}) {
    std::string out;
    out.reserve(256 + delta_json.size() + usage_extra.size());
    out += "data: {\"id\":";
    out += vellum_json::quote(task.completion_id);
    out += ",\"object\":\"chat.completion.chunk\",\"created\":";
    out += std::to_string(task.created_epoch);
    out += ",\"model\":";
    out += vellum_json::quote(task.model_name);
    out += ",\"choices\":[{\"index\":0,\"delta\":";
    out += delta_json;
    out += ",\"finish_reason\":";
    out += finish_reason_json;
    out += "}]";
    out += usage_extra;
    out += "}\n\n";
    return out;
  }

  static std::string sse_completion_chunk(const LaneTask& task,
                                          std::string_view text_delta,
                                          std::string_view finish_reason_json,
                                          std::string_view usage_extra = {}) {
    std::string out;
    out.reserve(256 + text_delta.size() + usage_extra.size());
    out += "data: {\"id\":";
    out += vellum_json::quote(task.completion_id);
    out += ",\"object\":\"text_completion\",\"created\":";
    out += std::to_string(task.created_epoch);
    out += ",\"model\":";
    out += vellum_json::quote(task.model_name);
    out += ",\"choices\":[{\"index\":0,\"text\":";
    out += vellum_json::quote(text_delta);
    out += ",\"finish_reason\":";
    out += finish_reason_json;
    out += "}]";
    out += usage_extra;
    out += "}\n\n";
    return out;
  }

  static std::string format_completion_json(const LaneTask& task) {
    const double accept_rate =
        task.draft_proposed > 0
            ? static_cast<double>(task.draft_accepted) / static_cast<double>(task.draft_proposed)
            : 0.0;
    char timing_buf[192];
    std::snprintf(timing_buf, sizeof(timing_buf),
                  "\"prompt_ms\":%.3f,\"predicted_ms\":%.3f,\"draft_accept_rate\":%.4f",
                  task.prompt_ms, task.predicted_ms, accept_rate);

    std::string out;
    out.reserve(512 + task.content.size() + task.reasoning_content.size());
    out += "{\"id\":";
    out += vellum_json::quote(task.completion_id);
    if (task.req.raw_completion) {
      out += ",\"object\":\"text_completion\",\"created\":";
      out += std::to_string(task.created_epoch);
      out += ",\"model\":";
      out += vellum_json::quote(task.model_name);
      out += ",\"choices\":[{\"index\":0,\"text\":";
      out += vellum_json::quote(task.content);
      out += ",\"finish_reason\":";
      out += vellum_json::quote(task.finish_reason);
      out += "}]";
    } else {
      out += ",\"object\":\"chat.completion\",\"created\":";
      out += std::to_string(task.created_epoch);
      out += ",\"model\":";
      out += vellum_json::quote(task.model_name);
      out += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
      if (!task.tool_calls.empty() && task.content.empty()) {
        out += "null";
      } else {
        out += vellum_json::quote(task.content);
      }
      if (!task.reasoning_content.empty()) {
        out += ",\"reasoning_content\":";
        out += vellum_json::quote(task.reasoning_content);
      }
      if (!task.tool_calls.empty()) {
        out += ",\"tool_calls\":[";
        for (std::size_t i = 0; i < task.tool_calls.size(); ++i) {
          if (i != 0) out.push_back(',');
          const auto& tc = task.tool_calls[i];
          out += "{\"id\":";
          out += vellum_json::quote(tc.id);
          out += ",\"type\":\"function\",\"function\":{\"name\":";
          out += vellum_json::quote(tc.name);
          out += ",\"arguments\":";
          out += vellum_json::quote(tc.arguments_json);
          out += "}}";
        }
        out += "]";
      }
      out += "},\"finish_reason\":";
      out += vellum_json::quote(task.finish_reason);
      out += "}]";
    }
    out += ",\"usage\":{\"prompt_tokens\":";
    out += std::to_string(task.prompt_tokens_count);
    out += ",\"completion_tokens\":";
    out += std::to_string(task.completion_tokens_count);
    out += ",\"total_tokens\":";
    out += std::to_string(task.prompt_tokens_count + task.completion_tokens_count);
    out += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    out += std::to_string(task.cached_tokens_count);
    out += "}},\"timings\":{\"prompt_n\":";
    out += std::to_string(task.prompt_tokens_count - task.cached_tokens_count);
    out += ",\"cache_n\":";
    out += std::to_string(task.cached_tokens_count);
    out += ",\"predicted_n\":";
    out += std::to_string(task.completion_tokens_count);
    out += ",\"draft_proposed\":";
    out += std::to_string(task.draft_proposed);
    out += ",\"draft_accepted\":";
    out += std::to_string(task.draft_accepted);
    out += ",\"reuse_proposed\":" + std::to_string(task.reuse_proposed);
    out += ",\"reuse_accepted\":" + std::to_string(task.reuse_accepted);
    out += ",";
    out += timing_buf;
    out += "}}";
    return out;
  }

  ChatPathResult admit_encoded_request(HttpRequest&& http_req,
                                       VellumChatRequest&& parsed,
                                       std::string_view prompt_text) {
    const auto raw_ids =
        kps::keel::tokenize(tokenizer_, prompt_text, /*add_special=*/false, /*parse_special=*/true);
    if (raw_ids.empty()) {
      return error_result(400, "rendered prompt tokenized to zero tokens", "invalid_request_error");
    }
    if (static_cast<int32_t>(raw_ids.size()) >= cfg_.max_ctx_per_slot) {
      return error_result(400, "prompt length exceeds max_ctx_per_slot", "context_length_exceeded");
    }
    std::vector<int32_t> prompt_tokens;
    prompt_tokens.reserve(raw_ids.size());
    for (const auto id : raw_ids) {
      if (id >= static_cast<uint64_t>(vocab_unpadded_)) {
        return error_result(400, "tokenized prompt ID out of vocabulary bounds", "invalid_request_error");
      }
      prompt_tokens.push_back(static_cast<int32_t>(id));
    }

    auto task = std::make_shared<LaneTask>();
    task->request_id = http_req.request_id != 0 ? http_req.request_id : next_local_req_id_.fetch_add(1);
    task->task_id = static_cast<int32_t>(next_task_id_.fetch_add(1) & 0x7FFFFFFFu);
    if (task->task_id == 0) task->task_id = 1;
    task->created_epoch = unix_now_seconds();
    task->completion_id = (parsed.raw_completion ? "cmpl-vellum-" : "chatcmpl-vellum-") +
                          std::to_string(task->request_id);
    task->model_name = parsed.model.empty() ? cfg_.model_alias : parsed.model;
    task->scope_key = !http_req.vellum_hop_envelope.empty()
                          ? http_req.vellum_hop_envelope
                          : parsed.scope_key;
    task->req = std::move(parsed);
    task->prompt_tokens = std::move(prompt_tokens);
    task->transport_cancelled = std::move(http_req.transport_cancelled);

    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      if (stop_requested_.load(std::memory_order_acquire) ||
          fatal_fault_.load(std::memory_order_acquire)) {
        return error_result(503, "VellumServer is shutting down", "service_unavailable");
      }
      pending_queue_.push_back(task);
      sched_cv_.notify_one();
    }

    if (task->req.stream) {
      ChatPathResult out;
      out.http_status = 200;
      out.is_error = false;
      out.stream = std::make_shared<VellumSseStream>(task, [this] { wake_scheduler(); });
      return out;
    }

    {
      std::unique_lock<std::mutex> lock(task->mu);
      while (!task->finished) {
        task->cv.wait_for(lock, std::chrono::milliseconds(50), [&] { return task->finished; });
        if (!task->finished && task->transport_cancelled && task->transport_cancelled()) {
          task->cancelled.store(true, std::memory_order_release);
          lock.unlock();
          wake_scheduler();
          lock.lock();
        }
      }
    }

    if (task->cancelled.load(std::memory_order_acquire) && !task->ok) {
      return error_result(499, "request cancelled", "request_cancelled");
    }
    if (!task->ok) {
      return error_result(task->http_status, task->error_message, "server_error");
    }
    return ChatPathResult{200, format_completion_json(*task), false, nullptr, {}};
  }

  uint64_t alloc_scope_id() noexcept {
    return next_scope_id_.fetch_add(1, std::memory_order_relaxed);
  }

  void wake_scheduler() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    sched_cv_.notify_one();
  }

  [[nodiscard]] bool is_eog_token(int32_t tok) const noexcept {
    if (tok < 0 || tok >= vocab_unpadded_) return false;
    // Never treat Inkling's mid-turn <|end_message|> separator as EOG.
    if (tok_end_message_ && static_cast<uint32_t>(tok) == *tok_end_message_) return false;
    if (tok_end_sampling_ && static_cast<uint32_t>(tok) == *tok_end_sampling_) return true;
    const auto& arch = backend_.arch();
    if (arch.eos_token_id > 0 && tok == arch.eos_token_id) return true;
    if (tokenizer_.loaded && kps::keel::is_eog(tokenizer_, static_cast<uint64_t>(tok))) return true;
    return false;
  }

  [[nodiscard]] int32_t swa_guard_tokens() const noexcept {
    const auto& arch = backend_.arch();
    return (arch.swa_ring > arch.swa_window) ? (arch.swa_ring - arch.swa_window) : 1024;
  }

  [[nodiscard]] int32_t safe_prefill_chunk() const noexcept {
    const int32_t guard = std::max(swa_guard_tokens(), backend_.solo_prefill_workspace_rows());
    return std::max<int32_t>(1, std::min<int32_t>(cfg_.prefill_chunk_size, guard));
  }

  static int32_t common_prefix_len(std::span<const int32_t> a,
                                   std::span<const int32_t> b) noexcept {
    const std::size_t lim = std::min(a.size(), b.size());
    std::size_t n = 0;
    while (n < lim && a[n] == b[n]) ++n;
    return static_cast<int32_t>(n);
  }

  // Estimate reusable prefix length on an idle slot without mutating backend state.
  [[nodiscard]] int32_t reusable_prefix_for(const SlotRuntime& s, const LaneTask& task) const noexcept {
    if (!task.req.cache_prompt || s.cached_scope_key != task.scope_key || s.cached_tokens.empty()) {
      return 0;
    }
    const int32_t cached_len = static_cast<int32_t>(s.cached_tokens.size());
    const int32_t lcp = std::min<int32_t>(
        common_prefix_len(s.cached_tokens, task.prompt_tokens),
        static_cast<int32_t>(task.prompt_tokens.size()) - 1);
    if (lcp <= 0) return 0;

    // 1. Exact full continuation (zero rollback needed).
    if (lcp == cached_len) return lcp;

    // 2. The recurrent seal needs either the original ring or its exact saved window.
    const int32_t guard = swa_guard_tokens();
    if (s.cached_sealed_len > 0 && lcp >= s.cached_sealed_len &&
        (cached_len - s.cached_sealed_len <= guard ||
         backend_.has_sealed_window(s.id, s.cached_sealed_len))) {
      return s.cached_sealed_len;
    }

    // 3. Non-looped Inkwell tail-ring rollback within SWA guard.
    if (!backend_.arch().is_looped && cached_len - lcp <= guard) {
      return lcp;
    }
    return 0;
  }

  int32_t pick_idle_slot(const LaneTask& task, int32_t& out_prefix_match) const {
    out_prefix_match = 0;
    if (task.req.id_slot >= 0) {
      const auto& s = *slots_[static_cast<std::size_t>(task.req.id_slot)];
      if (s.phase != SlotPhase::Idle) return -1;
      out_prefix_match = reusable_prefix_for(s, task);
      return s.id;
    }

    int32_t best_prefix_slot = -1;
    int32_t best_prefix = 0;
    uint64_t best_prefix_lru = 0;

    int32_t empty_slot = -1;
    int32_t lru_slot = -1;
    uint64_t oldest_lru = std::numeric_limits<uint64_t>::max();

    for (const auto& sp : slots_) {
      const auto& s = *sp;
      if (s.phase != SlotPhase::Idle) continue;
      const int32_t lcp = reusable_prefix_for(s, task);
      if (lcp > best_prefix ||
          (lcp > 0 && lcp == best_prefix && s.last_used_seq > best_prefix_lru)) {
        best_prefix = lcp;
        best_prefix_slot = s.id;
        best_prefix_lru = s.last_used_seq;
      }
      if (s.cached_tokens.empty() && empty_slot < 0) {
        empty_slot = s.id;
      }
      if (s.last_used_seq < oldest_lru) {
        oldest_lru = s.last_used_seq;
        lru_slot = s.id;
      }
    }

    if (best_prefix_slot >= 0) {
      out_prefix_match = best_prefix;
      return best_prefix_slot;
    }
    if (empty_slot >= 0) return empty_slot;
    return lru_slot;
  }

  SlotRuntime* find_oldest_evictable_idle_slot() noexcept {
    SlotRuntime* victim = nullptr;
    for (auto& sp : slots_) {
      auto& s = *sp;
      if (s.phase != SlotPhase::Idle) continue;
      const auto st = backend_.slot_state(s.id);
      // Do NOT treat fixed pre-allocated SWA pages (kv_pages_resident) on a zero-length
      // empty slot as evictable, or a non-OOM forward error could spin forever.
      if (s.cached_tokens.empty() && st.seq_len == 0) continue;
      if (!victim || s.last_used_seq < victim->last_used_seq) {
        victim = &s;
      }
    }
    return victim;
  }

  bool reset_idle_slot_with_fence(SlotRuntime& s, std::string& err) {
    const uint64_t new_scope = alloc_scope_id();
    if (!backend_.reset_slot(s.id, new_scope, err)) return false;
    s.scope_id = new_scope;
    s.cached_scope_key.clear();
    s.cached_tokens.clear();
    s.cached_sealed_len = 0;
    s.last_used_seq = 0;
    s.last_used_at = {};
    s.kv_len = 0;
    return true;
  }

  std::unique_ptr<kps::keel::NativeToolGrammarOwner> make_tool_constraint(
      const VellumChatRequest& req) const {
    if (!cfg_.enable_tool_grammar || req.raw_completion || !tool_vocab_) return nullptr;
    const bool tools_allowed = req.tool_choice.mode == VellumToolChoiceMode::Auto ||
                               req.tool_choice.mode == VellumToolChoiceMode::Required ||
                               req.tool_choice.mode == VellumToolChoiceMode::Named;
    if (!tools_allowed && req.tool_choice.mode != VellumToolChoiceMode::None) return nullptr;
    if (req.prompt_input.tools.empty() && req.tool_choice.mode != VellumToolChoiceMode::None) {
      return nullptr;
    }

    kps::keel::ToolChoicePolicy policy = kps::keel::ToolChoicePolicy::None;
    switch (req.tool_choice.mode) {
      case VellumToolChoiceMode::Auto: policy = kps::keel::ToolChoicePolicy::Auto; break;
      case VellumToolChoiceMode::Required: policy = kps::keel::ToolChoicePolicy::Required; break;
      case VellumToolChoiceMode::Named: policy = kps::keel::ToolChoicePolicy::Named; break;
      case VellumToolChoiceMode::None: policy = kps::keel::ToolChoicePolicy::None; break;
    }

    std::vector<kps::keel::ToolGrammarSpec> specs;
    if (tools_allowed) {
      specs.reserve(req.prompt_input.tools.size());
      for (const auto& t : req.prompt_input.tools) {
        if (req.tool_choice.mode == VellumToolChoiceMode::Named &&
            t.name != req.tool_choice.named_function) {
          continue;
        }
        kps::keel::ToolGrammarSpec sp;
        sp.name = t.name;
        sp.schema_json = t.parameters_json.empty() ? std::string("{}") : t.parameters_json;
        specs.push_back(std::move(sp));
      }
    }

    auto compiled = tool_grammar_cache_.get_or_compile(
        kps::keel::ToolGrammarFamily::Inkling,
        policy,
        req.tool_choice.named_function,
        specs);
    return std::make_unique<kps::keel::NativeToolGrammarOwner>(tool_vocab_, std::move(compiled));
  }

  std::unique_ptr<kps::keel::NativeVellumSampler> make_sampler(
      const VellumChatRequest& req,
      kps::keel::NativeToolConstraint* tool_constraint) const {
    kps::keel::VellumSamplerParams p;
    p.temperature = req.temperature;
    p.top_k = req.top_k;
    p.top_p = req.top_p;
    p.min_p = req.min_p;
    p.dry = req.dry;
    if (p.dry.enabled()) p.piece = [this](uint32_t id) {
      return kps::keel::token_to_piece(tokenizer_, id, /*special=*/true);
    };
    p.seed = req.seeded ? req.seed : 0x5EED12345678ULL;
    p.grammar_first = true;
    p.min_p_before_temp = true;

    const bool effort_none =
        !req.raw_completion &&
        (req.prompt_input.options.reasoning_effort == "none" ||
         (req.prompt_input.options.reasoning_effort.empty() &&
          req.prompt_input.options.numeric_reasoning_effort.has_value() &&
          *req.prompt_input.options.numeric_reasoning_effort == 0.0));
    if (effort_none && tok_content_thinking_ && tok_end_message_) {
      const bool tools_allowed = req.tool_choice.mode == VellumToolChoiceMode::Auto ||
                                 req.tool_choice.mode == VellumToolChoiceMode::Required ||
                                 req.tool_choice.mode == VellumToolChoiceMode::Named;
      p.reasoning_budget_tokens = 0;
      p.reasoning_single_use = true;
      p.reasoning_start_tokens = {*tok_content_thinking_};
      p.reasoning_end_tokens = {*tok_end_message_};
      p.reasoning_forced_tokens = {*tok_end_message_};
      if (!tools_allowed && tok_content_text_) {
        p.reasoning_forced_tokens.push_back(*tok_content_text_);
      }
      p.forbid_thinking_reentry = (req.tool_choice.mode == VellumToolChoiceMode::Auto);
    }

    return std::make_unique<kps::keel::NativeVellumSampler>(
        static_cast<std::size_t>(vocab_unpadded_), std::move(p), tool_constraint);
  }

  bool admit_task_to_slot(SlotRuntime& s, std::shared_ptr<LaneTask> task, int32_t prefix_match) {
    std::string err;
    const int32_t cached_len = static_cast<int32_t>(s.cached_tokens.size());
    bool reused_seal = false;
    if (prefix_match > 0) {
      const auto st = backend_.slot_state(s.id);
      if (st.seq_len != cached_len) {
        // Backend evicted this parked slot under KV pool pressure; cold-start cleanly.
        prefix_match = 0;
      } else if (prefix_match < cached_len) {
        if (!backend_.rollback_slot(s.id, prefix_match, err)) {
          if (is_unrecoverable_kfd_fault(err)) {
            fatal_fault_.store(true, std::memory_order_release);
            task->finish_error(503, "backend rollback_slot KFD fault: " + err);
            return false;
          }
          prefix_match = 0;
        } else {
          reused_seal = (prefix_match == s.cached_sealed_len);
        }
      }
    }

    if (prefix_match == 0) {
      if (!reset_idle_slot_with_fence(s, err)) {
        if (is_unrecoverable_kfd_fault(err)) fatal_fault_.store(true, std::memory_order_release);
        task->finish_error(503, "backend reset_slot failed: " + err);
        return false;
      }
    } else {
      // Transition cleanly out of parked state.
      s.cached_tokens.clear();
      s.cached_scope_key.clear();
      s.cached_sealed_len = 0;
    }

    const int32_t prompt_len = static_cast<int32_t>(task->prompt_tokens.size());
    const int32_t ctx_room = std::max<int32_t>(1, cfg_.max_ctx_per_slot - prompt_len);
    const int32_t requested_max = task->req.max_tokens > 0 ? task->req.max_tokens : cfg_.default_max_tokens;

    s.task = std::move(task);
    s.lease_generation = next_lease_gen_.fetch_add(1, std::memory_order_relaxed);
    s.phase = SlotPhase::Prefill;
    s.prompt_len = prompt_len;
    s.cached_prefix_len = prefix_match;
    s.prefill_pos = prefix_match;
    s.kv_len = prefix_match;
    s.sealed = reused_seal && (prefix_match == prompt_len - 1);
    s.sealed_len = s.sealed ? prefix_match : 0;
    s.generated_tokens = 0;
    s.max_new_tokens = std::min(requested_max, ctx_room);
    s.pending_input_token = -1;
    s.snapshot_active = false;
    s.snapshot_base_pos = 0;
    s.dspark_taps_stale = false;
    s.history = s.task->prompt_tokens;
    if (cfg_.ink_prompt_reuse && !cfg_.enable_dspark)
      s.task->prompt_index.reset(s.task->prompt_tokens);

    s.sampler.reset();
    s.tool_constraint = make_tool_constraint(s.task->req);
    s.sampler = make_sampler(s.task->req, s.tool_constraint.get());
    const auto& dry = s.task->req.dry;
    if (dry.enabled()) {
      const int32_t start = dry.last_n < 0 ? 0 : std::max(0, prompt_len - dry.last_n);
      for (int32_t i = start; i < prompt_len; ++i) {
        (void)s.sampler->accept(static_cast<uint32_t>(s.task->prompt_tokens[i]), false);
      }
    }

    const bool tools_allowed = !s.task->req.raw_completion &&
                               (s.task->req.tool_choice.mode == VellumToolChoiceMode::Auto ||
                                s.task->req.tool_choice.mode == VellumToolChoiceMode::Required ||
                                s.task->req.tool_choice.mode == VellumToolChoiceMode::Named);
    const bool tool_required = !s.task->req.raw_completion &&
                               (s.task->req.tool_choice.mode == VellumToolChoiceMode::Required ||
                                s.task->req.tool_choice.mode == VellumToolChoiceMode::Named);

    VellumParseOptions parse_opts;
    parse_opts.extract_reasoning = true;
    parse_opts.tools_allowed = tools_allowed;
    parse_opts.tool_required = tool_required;
    parse_opts.parallel_tool_calls = s.task->req.parallel_tool_calls;
    if (tools_allowed) {
      for (const auto& t : s.task->req.prompt_input.tools) {
        if (s.task->req.tool_choice.mode == VellumToolChoiceMode::Named &&
            t.name != s.task->req.tool_choice.named_function) {
          continue;
        }
        parse_opts.allowed_tools.insert(t.name);
      }
    }
    s.parser = VellumStreamParser(std::move(parse_opts));
    s.raw_text.clear();
    s.raw_published = 0;
    s.emitted_tools.clear();
    s.mask_eog_active = s.task->req.ignore_eos && !tool_required && !all_eog_ids_.empty();

    s.draft_proposed = 0;
    s.draft_accepted = 0;
    s.step_is_solospec = false;
    s.step_is_tree = false;
    s.carry_state.clear();
    s.draft_rng.seed(s.task->request_id ^ 0x764c4d4452414654ULL);
    s.b4_costs = {};
    s.t_start = std::chrono::steady_clock::now();
    s.t_prefill_done = s.t_start;
    s.sse_role_emitted = false;
    s.streamed_tool_index = 0;

    s.stop_holdback_bytes = 0;
    for (const auto& st : s.task->req.stop) {
      if (st.size() > 1 && st.size() - 1 > s.stop_holdback_bytes) {
        s.stop_holdback_bytes = st.size() - 1;
      }
    }
    return true;
  }

  void flush_sse_deltas(SlotRuntime& s, bool is_final_flush) {
    if (!s.task || !s.task->req.stream) return;

    if (s.task->req.raw_completion) {
      const std::size_t safe = kps::keel::native_json_wire::utf8_complete_prefix(s.raw_text);
      const std::size_t hold = is_final_flush ? 0 : s.stop_holdback_bytes;
      const std::size_t limit = (safe > hold) ? (safe - hold) : 0;
      if (limit > s.raw_published) {
        const std::string delta = s.raw_text.substr(s.raw_published, limit - s.raw_published);
        s.raw_published = limit;
        s.task->push_sse(sse_completion_chunk(*s.task, delta, "null"));
      }
      return;
    }

    const std::string r_delta = s.parser.take_reasoning_delta();
    if (!r_delta.empty()) {
      s.task->push_sse(sse_chat_chunk(*s.task, "{\"reasoning_content\":" + vellum_json::quote(r_delta) + "}", "null"));
    }
    const std::string c_delta = s.parser.take_content_delta(is_final_flush ? 0 : s.stop_holdback_bytes);
    if (!c_delta.empty()) {
      s.task->push_sse(sse_chat_chunk(*s.task, "{\"content\":" + vellum_json::quote(c_delta) + "}", "null"));
    }
    const auto new_tools = s.parser.take_new_tool_calls();
    for (const auto& tc : new_tools) {
      const int32_t idx = s.streamed_tool_index++;
      const std::string call_id =
          "call_" + std::to_string(s.task->request_id) + "_" + std::to_string(idx);
      s.emitted_tools.push_back(EmittedToolCall{call_id, tc.name, tc.arguments_json});
      std::string delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                          ",\"id\":" + vellum_json::quote(call_id) +
                          ",\"type\":\"function\",\"function\":{\"name\":" + vellum_json::quote(tc.name) +
                          ",\"arguments\":" + vellum_json::quote(tc.arguments_json) + "}}]}";
      s.task->push_sse(sse_chat_chunk(*s.task, delta, "null"));
    }
  }

  bool on_generated_token(SlotRuntime& s, int32_t tok, std::string& finish_reason_out) {
    s.history.push_back(tok);
    ++s.generated_tokens;

    const bool eog = is_eog_token(tok);
    const bool is_end_msg = tok_end_message_ && static_cast<uint32_t>(tok) == *tok_end_message_;
    const bool stopping = !s.task->req.ignore_eos && eog;

    if (s.task->req.raw_completion) {
      if (!stopping) {
        const std::string piece =
            kps::keel::token_to_piece(tokenizer_, static_cast<uint64_t>(tok), /*special=*/false);
        s.raw_text += piece;
      }
      bool stop_seq_hit = false;
      if (!s.task->req.stop.empty() && !s.raw_text.empty()) {
        for (const auto& st : s.task->req.stop) {
          if (!st.empty() && s.raw_text.size() >= st.size() &&
              s.raw_text.compare(s.raw_text.size() - st.size(), st.size(), st) == 0) {
            s.raw_text.resize(s.raw_text.size() - st.size());
            if (s.raw_published > s.raw_text.size()) s.raw_published = s.raw_text.size();
            stop_seq_hit = true;
            break;
          }
        }
      }
      flush_sse_deltas(s, /*is_final_flush=*/false);
      if (stop_seq_hit || stopping) {
        finish_reason_out = "stop";
        return false;
      }
      if (s.generated_tokens >= s.max_new_tokens) {
        finish_reason_out = "length";
        return false;
      }
      return true;
    }

    const std::string piece =
        kps::keel::token_to_piece(tokenizer_, static_cast<uint64_t>(tok), /*special=*/true);
    if (!piece.empty() && !s.parser.feed(piece)) {
      // Parser detected protocol/malformed tool error; let finish surface cleanly.
      flush_sse_deltas(s, /*is_final_flush=*/false);
      finish_reason_out = "stop";
      return false;
    }

    // Stop-sequence check against accumulated visible content.
    bool stop_seq_hit = false;
    if (!s.task->req.stop.empty() && !s.parser.content().empty()) {
      const auto& content = s.parser.content();
      for (const auto& st : s.task->req.stop) {
        if (!st.empty() && content.size() >= st.size() &&
            content.compare(content.size() - st.size(), st.size(), st) == 0) {
          s.parser.trim_content_tail(st.size());
          stop_seq_hit = true;
          break;
        }
      }
    }

    flush_sse_deltas(s, /*is_final_flush=*/false);

    if (stop_seq_hit) {
      finish_reason_out = !s.parser.tool_calls().empty() ? "tool_calls" : "stop";
      return false;
    }

    // In Inkling tool mode, stop immediately once a tool call closes cleanly on <|end_message|>
    // (when parallel_tool_calls is disabled), avoiding unnecessary trailing tokens.
    if (!s.task->req.parallel_tool_calls && (is_end_msg || stopping) &&
        !s.parser.tool_calls().empty()) {
      finish_reason_out = "tool_calls";
      return false;
    }

    if (stopping || (!s.task->req.ignore_eos && s.parser.ended())) {
      finish_reason_out = !s.parser.tool_calls().empty() ? "tool_calls" : "stop";
      return false;
    }

    if (s.generated_tokens >= s.max_new_tokens) {
      finish_reason_out = !s.parser.tool_calls().empty() ? "tool_calls" : "length";
      return false;
    }
    return true;
  }

  void complete_slot(SlotRuntime& s, std::string finish_reason, bool retain_cache) {
    if (!s.task->req.raw_completion) {
      (void)s.parser.finish(/*is_partial=*/(finish_reason == "length"));
      // Collect any tool calls finalized during finish() (e.g. non-streaming mode).
      const auto trailing_tools = s.parser.take_new_tool_calls();
      for (const auto& tc : trailing_tools) {
        const int32_t idx = s.streamed_tool_index++;
        const std::string call_id =
            "call_" + std::to_string(s.task->request_id) + "_" + std::to_string(idx);
        s.emitted_tools.push_back(EmittedToolCall{call_id, tc.name, tc.arguments_json});
        if (s.task->req.stream) {
          std::string delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                              ",\"id\":" + vellum_json::quote(call_id) +
                              ",\"type\":\"function\",\"function\":{\"name\":" + vellum_json::quote(tc.name) +
                              ",\"arguments\":" + vellum_json::quote(tc.arguments_json) + "}}]}";
          s.task->push_sse(sse_chat_chunk(*s.task, delta, "null"));
        }
      }
    }
    flush_sse_deltas(s, /*is_final_flush=*/true);

    if (!s.emitted_tools.empty() && finish_reason == "stop") {
      finish_reason = "tool_calls";
    }

    const auto now = std::chrono::steady_clock::now();
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(s.t_prefill_done - s.t_start).count();
    const double predicted_ms =
        std::chrono::duration<double, std::milli>(now - s.t_prefill_done).count();

    auto task = std::move(s.task);
    if (task->req.raw_completion) {
      task->content = s.raw_text;
    } else {
      task->content = s.parser.content();
      task->reasoning_content = s.parser.reasoning_content();
      task->tool_calls = std::move(s.emitted_tools);
    }
    task->finish_reason = std::move(finish_reason);
    task->prompt_tokens_count = s.prompt_len;
    task->cached_tokens_count = s.cached_prefix_len;
    task->completion_tokens_count = s.generated_tokens;
    task->draft_proposed = s.draft_proposed;
    task->draft_accepted = s.draft_accepted;
    task->prompt_ms = prompt_ms;
    task->predicted_ms = predicted_ms;

    std::string final_sse;
    if (task->req.stream) {
      const std::string usage =
          ",\"usage\":{\"prompt_tokens\":" + std::to_string(task->prompt_tokens_count) +
          ",\"completion_tokens\":" + std::to_string(task->completion_tokens_count) +
          ",\"total_tokens\":" + std::to_string(task->prompt_tokens_count + task->completion_tokens_count) +
          ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(task->cached_tokens_count) + "}}";
      final_sse = (task->req.raw_completion
                       ? sse_completion_chunk(*task, "", vellum_json::quote(task->finish_reason), usage)
                       : sse_chat_chunk(*task, "{}", vellum_json::quote(task->finish_reason), usage)) +
                  "data: [DONE]\n\n";
    }
    task->finish_success(std::move(final_sse));

    if (s.tool_constraint) {
      const uint64_t fires = s.tool_constraint->mask_fire_count();
      const bool released = s.tool_constraint->is_released();
      if (fires > 0) {
        total_tool_grammar_mask_fires_.fetch_add(fires, std::memory_order_relaxed);
      }
      if (fires > 0 || released) {
        const std::string diag =
            (released || fires >= 16) ? s.tool_constraint->diagnostic_state() : std::string();
        std::fprintf(stderr,
                     "annul_vellum_serve: [tool-grammar] req=%llu mask_fires=%llu released=%d reason=%s%s%s\n",
                     static_cast<unsigned long long>(task->request_id),
                     static_cast<unsigned long long>(fires),
                     released ? 1 : 0,
                     released ? s.tool_constraint->release_reason() : "none",
                     diag.empty() ? "" : " ",
                     diag.c_str());
      }
    }

    retire_slot(s, task.get(), retain_cache);
  }

  void retire_slot(SlotRuntime& s, const LaneTask* task, bool retain_cache) {
    // Prefix cache custody: retain KV-resident tokens [0..kv_len) plus sealed checkpoint
    // under the owner's scope_key if cache_prompt was enabled.
    if (retain_cache && cfg_.slot_idle_ttl_s != 0 && task &&
        !task->evicted.load(std::memory_order_acquire) &&
        task->req.cache_prompt && s.kv_len > 0 &&
        s.kv_len <= static_cast<int32_t>(s.history.size())) {
      s.cached_scope_key = task->scope_key;
      s.cached_tokens.assign(s.history.begin(), s.history.begin() + s.kv_len);
      s.cached_sealed_len = s.sealed ? s.sealed_len : 0;
      s.last_used_seq = ++lru_clock_;
      s.last_used_at = std::chrono::steady_clock::now();
    } else {
      std::string err;
      (void)reset_idle_slot_with_fence(s, err);
    }

    s.phase = SlotPhase::Idle;
    s.sampler.reset();
    s.tool_constraint.reset();
    s.history.clear();
    s.raw_text.clear();
    s.emitted_tools.clear();
    s.pending_input_token = -1;
    s.snapshot_active = false;
    s.sealed = false;
    s.sealed_len = 0;
    s.kv_len = static_cast<int32_t>(s.cached_tokens.size());
  }

  void abort_slot(SlotRuntime& s, int status, std::string reason, bool is_cancel) {
    auto task = std::move(s.task);
    if (task) {
      std::string err_sse;
      if (task->req.stream && !is_cancel) {
        err_sse = "data: " + format_error_json(reason, "stream_error") + "\n\ndata: [DONE]\n\n";
      }
      task->finish_error(status, std::move(reason), std::move(err_sse));
    }
    bool settled = false;
    if (is_cancel && !s.snapshot_active) {
      const auto state = backend_.slot_state(s.id);
      settled = state.allocated && !state.has_snapshot &&
                state.scope_id == s.scope_id && state.seq_len == s.kv_len;
    }
    retire_slot(s, task.get(), settled);
  }

  void publish_snapshots() {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      const auto& s = *slots_[i];
      const auto bs = backend_.slot_state(s.id);
      auto& out = snapshots_[i];
      out.id = s.id;
      out.is_processing = (s.phase != SlotPhase::Idle);
      out.state = (s.phase == SlotPhase::Idle) ? "idle"
                  : (s.phase == SlotPhase::Prefill) ? "prefill"
                                                    : "decode";
      out.n_ctx = bs.max_ctx > 0 ? bs.max_ctx : cfg_.max_ctx_per_slot;
      out.n_past = bs.seq_len;
      out.scope_id = s.scope_id;
      out.kv_pages_resident = bs.kv_pages_resident;
      out.prompt_tokens =
          (s.phase != SlotPhase::Idle) ? s.prompt_len : static_cast<int32_t>(s.cached_tokens.size());
      out.generated_tokens = (s.phase != SlotPhase::Idle) ? s.generated_tokens : 0;
      out.draft_proposed = s.draft_proposed;
      out.draft_accepted = s.draft_accepted;
      out.request_id = (s.phase != SlotPhase::Idle && s.task) ? s.task->request_id : 0;
      out.lease_generation = (s.phase != SlotPhase::Idle) ? s.lease_generation : 0;
      out.task_id = (s.phase != SlotPhase::Idle && s.task) ? s.task->task_id : 0;
      out.active_task = (s.phase != SlotPhase::Idle) ? s.task : std::shared_ptr<LaneTask>{};
    }
  }

  // Forward a VellumMixedFrame into preallocated logits_scratch_ / argmax_scratch_,
  // evicting idle parked slots if the global KV pool needs headroom.
  bool try_forward_with_eviction(const kps::keel::VellumMixedFrame& frame,
                                 bool capture_dspark_taps,
                                 bool skip_logits_d2h,
                                 bool& argmax_ready_out,
                                 std::string& err,
                                 int32_t carry_top_k_req = 0,
                                 bool* carry_topk_ready_out = nullptr) {
    const int32_t logit_rows = frame.total_logit_rows();
    const std::size_t need_floats =
        static_cast<std::size_t>(logit_rows) * static_cast<std::size_t>(backend_logit_vocab_);
    if (logits_scratch_.size() < need_floats) {
      logits_scratch_.resize(need_floats);
    }
    if (argmax_scratch_.size() < static_cast<std::size_t>(logit_rows)) {
      argmax_scratch_.resize(static_cast<std::size_t>(logit_rows));
    }

    kps::keel::VellumForwardOutput fout{};
    fout.capture_dspark_taps = capture_dspark_taps;
    fout.logits = std::span<float>(logits_scratch_.data(), need_floats);
    fout.argmax_ids = std::span<int32_t>(argmax_scratch_.data(), static_cast<std::size_t>(logit_rows));
    fout.skip_logits_d2h = skip_logits_d2h;
    const int32_t eff_ck =
        std::clamp(carry_top_k_req, 0, kps::keel::kVellumMaxSoloSpecCarryK);
    if (eff_ck > 0 && logit_rows > 0) {
      const std::size_t need_ck =
          static_cast<std::size_t>(logit_rows) * static_cast<std::size_t>(eff_ck);
      if (carry_tok_scratch_.size() < need_ck) carry_tok_scratch_.resize(need_ck);
      if (carry_lp_scratch_.size() < need_ck) carry_lp_scratch_.resize(need_ck);
      fout.carry_top_k_req = eff_ck;
      fout.carry_tok_ids = std::span<int32_t>(carry_tok_scratch_.data(), need_ck);
      fout.carry_logprobs = std::span<float>(carry_lp_scratch_.data(), need_ck);
    }
    argmax_ready_out = false;
    if (carry_topk_ready_out) *carry_topk_ready_out = false;

    std::size_t evictions = 0;
    while (true) {
      if (backend_.forward_mixed_frame(frame, fout, err)) {
        argmax_ready_out = fout.argmax_ready;
        if (carry_topk_ready_out) *carry_topk_ready_out = fout.carry_topk_ready;
        return true;
      }
      if (is_unrecoverable_kfd_fault(err)) {
        fatal_fault_.store(true, std::memory_order_release);
        return false;
      }
      if (evictions >= slots_.size()) return false;
      SlotRuntime* victim = find_oldest_evictable_idle_slot();
      if (!victim) return false;
      std::string reset_err;
      if (!reset_idle_slot_with_fence(*victim, reset_err)) {
        if (is_unrecoverable_kfd_fault(reset_err)) {
          fatal_fault_.store(true, std::memory_order_release);
        }
        return false;
      }
      ++evictions;
    }
  }

  [[nodiscard]] const float* prepare_row_logits(const SlotRuntime& s, const float* raw_row) {
    if (!s.mask_eog_active) return raw_row;
    masked_logits_scratch_.assign(raw_row, raw_row + vocab_unpadded_);
    for (int32_t eid : all_eog_ids_) {
      masked_logits_scratch_[static_cast<std::size_t>(eid)] =
          -std::numeric_limits<float>::infinity();
    }
    return masked_logits_scratch_.data();
  }

  // Returns how many non-final prefill tokens remain before the final prompt token
  // (or before the seal checkpoint at prompt_len - 1).
  [[nodiscard]] static int32_t prefill_non_final_rem(const SlotRuntime& s) noexcept {
    if (s.prompt_len <= 1) return 0;
    return std::max<int32_t>(0, (s.prompt_len - 1) - s.prefill_pos);
  }

  // Whether a prefill slot requires a pure-prefill frame (cannot ride a 128-aligned mixed chunk).
  [[nodiscard]] static bool needs_pure_prefill(const SlotRuntime& s) noexcept {
    return prefill_non_final_rem(s) < kps::keel::kVellumPrefillAlign;
  }

  void scheduler_loop() {
    const bool step_prof = []() {
      const char* v = std::getenv("ANNUL_VELLUM_SERVE_PROF");
      return v != nullptr && v[0] == '1';
    }();
    const int32_t max_safe_chunk = safe_prefill_chunk();
    const int32_t aligned_safe_chunk =
        std::max<int32_t>(kps::keel::kVellumPrefillAlign,
                          (max_safe_chunk / kps::keel::kVellumPrefillAlign) *
                              kps::keel::kVellumPrefillAlign);
    const int32_t mixed_budget_cap =
        std::min<int32_t>(cfg_.mixed_prefill_budget, kps::keel::kVellumMaxMixedPrefillRows);

    while (true) {
      // 1. Handle explicit idle cache reclaim requests + TTL / RAM-pressure eviction.
      if (reclaim_idle_caches_.exchange(false, std::memory_order_acq_rel)) {
        for (auto& sp : slots_) {
          if (sp->phase == SlotPhase::Idle && !sp->cached_tokens.empty()) {
            std::string err;
            (void)reset_idle_slot_with_fence(*sp, err);
          }
        }
      } else if (cfg_.slot_idle_ttl_s > 0 || cfg_.min_free_ram_mib > 0) {
        const auto rr = run_idle_reclaim(
            slots_,
            cfg_.slot_idle_ttl_s,
            cfg_.min_free_ram_mib,
            std::chrono::steady_clock::now(),
            [](const SlotRuntime& s) { return s.phase == SlotPhase::Idle && !s.cached_tokens.empty(); },
            [](const SlotRuntime& s) { return s.last_used_at; },
            [](const SlotRuntime& s) { return s.last_used_seq; },
            [this](SlotRuntime& s) {
              std::string err;
              return reset_idle_slot_with_fence(s, err);
            });
        if (rr.pressure_evictions > 0) {
          pressure_evictions_.fetch_add(rr.pressure_evictions, std::memory_order_relaxed);
        }
      }

      // 2. Abort any cancelled active slots immediately.
      int32_t active_count = 0;
      for (auto& sp : slots_) {
        if (sp->phase != SlotPhase::Idle) {
          if (sp->task->is_cancelled()) {
            abort_slot(*sp, 499, "request cancelled", /*is_cancel=*/true);
          } else {
            ++active_count;
          }
        }
      }

      // 3. Admit queued tasks into idle slots.
      {
        std::unique_lock<std::mutex> lock(queue_mu_);
        for (auto it = pending_queue_.begin(); it != pending_queue_.end();) {
          if ((*it)->is_cancelled()) {
            (*it)->finish_error(499, "request cancelled");
            it = pending_queue_.erase(it);
          } else {
            ++it;
          }
        }

        if (stop_requested_.load(std::memory_order_acquire) ||
            fatal_fault_.load(std::memory_order_acquire)) {
          const std::string msg = fatal_fault_.load(std::memory_order_acquire)
                                      ? "VellumServer backend faulted"
                                      : "VellumServer shutting down";
          while (!pending_queue_.empty()) {
            auto t = std::move(pending_queue_.front());
            pending_queue_.pop_front();
            t->finish_error(503, msg);
          }
          lock.unlock();
          for (auto& sp : slots_) {
            if (sp->phase != SlotPhase::Idle) {
              abort_slot(*sp, 503, msg, /*is_cancel=*/false);
            }
          }
          publish_snapshots();
          return;
        }

        while (true) {
          int32_t chosen_slot = -1;
          int32_t chosen_prefix = 0;
          std::shared_ptr<LaneTask> chosen_task;
          for (auto it = pending_queue_.begin(); it != pending_queue_.end(); ++it) {
            int32_t prefix_match = 0;
            const int32_t slot_id = pick_idle_slot(**it, prefix_match);
            if (slot_id < 0) {
              if ((*it)->req.id_slot >= 0) continue;
              break;
            }
            chosen_slot = slot_id;
            chosen_prefix = prefix_match;
            chosen_task = std::move(*it);
            pending_queue_.erase(it);
            break;
          }
          if (!chosen_task) break;
          lock.unlock();
          if (admit_task_to_slot(*slots_[static_cast<std::size_t>(chosen_slot)],
                                 std::move(chosen_task), chosen_prefix)) {
            ++active_count;
          }
          lock.lock();
        }

        if (active_count == 0) {
          publish_snapshots();
          bool has_cached = false;
          for (const auto& sp : slots_) {
            if (sp->phase == SlotPhase::Idle && !sp->cached_tokens.empty()) {
              has_cached = true;
              break;
            }
          }
          auto wake_pred = [&] {
            return stop_requested_.load(std::memory_order_acquire) ||
                   fatal_fault_.load(std::memory_order_acquire) ||
                   !pending_queue_.empty() ||
                   reclaim_idle_caches_.load(std::memory_order_acquire);
          };
          if (has_cached && (cfg_.slot_idle_ttl_s > 0 || cfg_.min_free_ram_mib > 0)) {
            sched_cv_.wait_for(lock, std::chrono::seconds(1), wake_pred);
          } else {
            sched_cv_.wait(lock, wake_pred);
          }
          continue;
        }
      }

      // 4. Decide whether to schedule a pure-prefill frame (no decode owners, OR fair
      //    anti-starvation yield for short prompts / <128 prefill tails) or a decode/mixed frame.
      int32_t n_decode_ready = 0;
      int32_t n_pure_prefill_waiting = 0;
      for (const auto& sp : slots_) {
        if (sp->phase == SlotPhase::Decode) {
          ++n_decode_ready;
        } else if (sp->phase == SlotPhase::Prefill && needs_pure_prefill(*sp)) {
          ++n_pure_prefill_waiting;
        }
      }
      const bool any_pure_prefill_waiting = (n_pure_prefill_waiting > 0);

      // Burst short/tail arrivals (>= 4 waiting) drain in one prefill wave so all owners join
      // decode together without baking throwaway intermediate graphs; small trickles (1..3) pace
      // behind >= 1 decode step to prevent continuous-prefill decoder starvation.
      const bool run_pure_prefill =
          (n_decode_ready == 0) ||
          (any_pure_prefill_waiting &&
           (decode_steps_since_pure_prefill_ >= 1 || n_pure_prefill_waiting >= 4));

      const bool adaptive_b4 = cfg_.adaptive_b4 && cfg_.enable_solospec &&
                               active_count == 1 && n_decode_ready == 1 &&
                               cfg_.solospec_tree_mode && cfg_.solospec_block >= 2 &&
                               cfg_.solospec_verify_nodes >= 2 &&
                               cfg_.solospec_verify_nodes <= kps::keel::solospec::B4VerifyCosts::kMaxAdaptiveN;
      const auto t_step0 = (step_prof || adaptive_b4) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      bool measure_b4 = false;
      double b4_draft_ms = 0.0;
      const auto elapsed_step = [&] {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_step0).count();
      };
      double dspark_ms = 0.0;
      bool reuse_step = false;
      double snap_ms = 0.0;
      double fwd_ms = 0.0;
      double sample_ms = 0.0;
      double commit_ms = 0.0;
      int32_t step_acc_total = 0;

      kps::keel::VellumMixedFrame frame{};
      std::array<SlotRuntime*, kps::keel::kVellumMaxDecodeOwners> decode_slots{};
      std::array<SlotRuntime*, kps::keel::kVellumMaxPrefillOwners> prefill_slots{};
      const int32_t n_slots = static_cast<int32_t>(slots_.size());

      if (run_pure_prefill) {
        decode_steps_since_pure_prefill_ = 0;
        auto chunk_limit = active_count == 1 ? max_safe_chunk : std::min(max_safe_chunk, swa_guard_tokens());
#if defined(ANNUL_HAS_CATALYST_METAL) || defined(ANNUL_HAS_CATALYST_AQL)
        if (active_count > 1 && !backend_.arch().is_looped)
          chunk_limit = std::min(chunk_limit, kps::keel::kVellumMaxMixedPrefillRows);
        if (active_count > 1 && n_decode_ready == 0) {
          const auto share = kps::keel::inkwell_group_rows(
              backend_.solo_prefill_workspace_rows(), active_count, swa_guard_tokens());
          if (share > 0) chunk_limit = std::min(chunk_limit, share);
        }
#endif
        // When decoders are ready, pure-prefill only services <128 short/tail slots
        // (long >=128 prefill slots ride mixed frames), allowing up to 16 short tails (<2048 rows)
        // to finish TTFT together without stalling behind long prompts or intermediate decodes.
        const int32_t fair_pure_cap =
            (n_decode_ready > 0)
                ? std::max<int32_t>(kps::keel::kVellumMaxMixedPrefillRows, mixed_budget_cap * 2)
                : kps::keel::kVellumMaxPurePrefillRows;
        int32_t prefill_budget_rem = fair_pure_cap;
        for (int32_t offset = 0; offset < n_slots && prefill_budget_rem > 0; ++offset) {
          if (frame.prefill_owners >= kps::keel::kVellumMaxPrefillOwners) break;
          const int32_t idx = (prefill_rr_cursor_ + offset) % n_slots;
          auto& s = *slots_[static_cast<std::size_t>(idx)];
          if (s.phase != SlotPhase::Prefill) continue;
          if (n_decode_ready > 0 && !needs_pure_prefill(s)) continue;

          const int32_t remaining = s.prompt_len - s.prefill_pos;
          if (remaining <= 0) continue;

          int32_t chunk = 0;
          bool emit_last = false;
          if (s.task->req.cache_prompt && s.prompt_len > 1 && !s.sealed) {
            const int32_t to_seal = (s.prompt_len - 1) - s.prefill_pos;
            if (to_seal > 0) {
              // Advance up to prompt_len - 1 so we can save a seal checkpoint before final token.
              chunk = std::min<int32_t>(to_seal, std::min<int32_t>(chunk_limit, prefill_budget_rem));
              emit_last = false;
            } else {
              // At prompt_len - 1: save seal checkpoint right before forwarding final prompt token.
              std::string seal_err;
              if (!backend_.save_seal_checkpoint(s.id, s.prefill_pos, seal_err)) {
                if (is_unrecoverable_kfd_fault(seal_err)) {
                  fatal_fault_.store(true, std::memory_order_release);
                  abort_slot(s, 503, "backend save_seal_checkpoint fault: " + seal_err, false);
                  continue;
                }
                // Non-fatal seal failure: continue without caching this slot.
                s.sealed = false;
                s.sealed_len = 0;
              } else {
                s.sealed = true;
                s.sealed_len = s.prefill_pos;
              }
              chunk = 1;
              emit_last = true;
            }
          } else {
            chunk = std::min<int32_t>(remaining, std::min<int32_t>(chunk_limit, prefill_budget_rem));
            emit_last = (s.prefill_pos + chunk == s.prompt_len);
          }

          if (chunk <= 0) continue;
          auto& span = frame.prefill[static_cast<std::size_t>(frame.prefill_owners)];
          span.slot = s.id;
          span.first_pos = s.prefill_pos;
          span.n_rows = chunk;
          span.tokens = std::span<const int32_t>(
              s.task->prompt_tokens.data() + s.prefill_pos, static_cast<std::size_t>(chunk));
          span.emit_last_logit = emit_last;
          prefill_slots[static_cast<std::size_t>(frame.prefill_owners)] = &s;
          ++frame.prefill_owners;
          prefill_budget_rem -= chunk;
        }
        if (n_slots > 0) prefill_rr_cursor_ = (prefill_rr_cursor_ + 1) % n_slots;
      } else {
        if (any_pure_prefill_waiting) ++decode_steps_since_pure_prefill_;

        // Collect active decode slots.
        int32_t K = 0;
        for (auto& sp : slots_) {
          if (sp->phase != SlotPhase::Decode) continue;
          if (K >= kps::keel::kVellumMaxDecodeOwners) break;
          decode_slots[static_cast<std::size_t>(K++)] = sp.get();
        }

        // Attempt batched multi-owner speculative proposals (SoloSpec or DSpark).
        int32_t uniform_n_draft = 0;
        bool step_used_solospec = false;
        // A resident adapter is a fallback, not a reason to discard a
        // verified prompt match. Never mix learned and copy trees in a frame.
        const bool group = K >= 2 && K <= 4 && active_count == K &&
                           backend_.solo_prefill_workspace_rows() > 0;
        if ((K == 1 || group) && cfg_.ink_prompt_reuse && !cfg_.enable_dspark) {
          // A miss contributes just its own pending token. The maximum
          // controls snapshot admission, never another owner's span.
          int width = 0;
          for (int i = 0; i < K; ++i) {
            auto& s = *decode_slots[i];
            const int room = std::min(cfg_.max_ctx_per_slot - s.kv_len - 1,
                                      s.max_new_tokens - s.generated_tokens - 1);
            const int offered = s.sampler->reasoning_fsm().forced_token() ? 0 : s.task->prompt_index.propose(
                s.task->prompt_tokens, s.history, room, s.step_tree);
            width = std::max(width, offered);
            if (!offered && group) {
              auto& plan = s.step_tree;
              plan = {};
              plan.n_nodes = 1;
              plan.base_pos = s.kv_len;
              plan.token_ids[0] = s.pending_input_token;
              plan.parent_idx[0] = -1;
              if (!plan.rebuild_metadata() || !plan.validate()) {
                width = 0;
                break;
              }
            }
          }
          if (width > 0) {
            uniform_n_draft = width;
            reuse_step = step_used_solospec = true;
            for (int i = 0; i < K; ++i) {
              auto& s = *decode_slots[i];
              s.step_is_solospec = s.step_is_tree = true;
            }
          }
        }
        const bool solospec_enabled =
            (!reuse_step && K > 0 && cfg_.enable_solospec && backend_.solospec_ready() &&
             (!adaptive_b4 || decode_slots[0]->b4_costs.permit()));
        if (solospec_enabled) {
          // Adaptive batch-width narrowing so C=1 gets full speed and C=4..16/24 stays optimal.
          // Note: --solospec-adaptive-b4 intentionally selects greedy decode (B=0, N=0) for
          // K > adaptive_solospec_max_k() (default 4; override via ANNUL_SOLOSPEC_ADAPTIVE_MAX_K).
          int32_t target_block = cfg_.solospec_block;
          int32_t target_verify = cfg_.solospec_verify_nodes;
          if (K > cfg_.solospec_max_batch ||
              (cfg_.adaptive_b4 && K > adaptive_solospec_max_k())) {
            target_block = 0;
            target_verify = 0;
          } else if (K == 1) {
            // Full configured width (e.g. B=8..16, N=6..12).
          } else if (K <= 4) {
            target_block = std::min(target_block, 8);
            target_verify = std::min(target_verify, 6);
          } else if (K <= 8) {
            target_block = std::min(target_block, 6);
            target_verify = std::min(target_verify, 4);
          } else if (K <= 16) {
            target_block = std::min(target_block, 4);
            target_verify = std::min(target_verify, 3);
          } else if (K <= 32) {
            target_block = std::min(target_block, 4);
            target_verify = std::min(target_verify, 3);
          } else {
            target_block = 0;
            target_verify = 0;
          }
          target_block = std::min(target_block, kps::keel::kVellumMaxSoloSpecBlock);
          target_verify = std::min(target_verify, kps::keel::kVellumMaxDecodeRowsPerOwner);
          target_verify = std::min(target_verify, target_block);

          bool eligible = (target_block >= 2 && target_verify >= 2);
          int32_t max_rem_ctx = target_block;
          for (int32_t i = 0; i < K && eligible; ++i) {
            auto& s = *decode_slots[static_cast<std::size_t>(i)];
            const bool forced = s.sampler && s.sampler->reasoning_fsm().forced_token().has_value();
            const int32_t rem_ctx = cfg_.max_ctx_per_slot - s.kv_len - 1;
            if (forced || rem_ctx < 2) {
              eligible = false;
              break;
            }
            max_rem_ctx = std::min(max_rem_ctx, rem_ctx);
          }
          if (eligible && max_rem_ctx >= 2) {
            const int32_t eff_block = std::min(target_block, max_rem_ctx);
            const int32_t eff_verify = std::min(target_verify, eff_block);
            kps::keel::VellumSoloSpecBatchRequest sreq{};
            sreq.count = K;
            sreq.return_final_hidden = (cfg_.solospec_litetree != nullptr && cfg_.solospec_litetree->loaded);
            const int32_t k_ret =
                cfg_.solospec_tree_mode ? kps::keel::kVellumMaxSoloSpecTopK : 1;
            for (int32_t i = 0; i < K; ++i) {
              auto& s = *decode_slots[static_cast<std::size_t>(i)];
              auto& oreq = sreq.owners[static_cast<std::size_t>(i)];
              oreq.slot = s.id;
              oreq.anchor_token = s.pending_input_token;
              oreq.anchor_pos = s.kv_len;
              oreq.block_size = eff_block;
              oreq.mask_token_id = cfg_.solospec_mask_token_id;
              oreq.top_k_return = k_ret;
              const int32_t max_carry_rows = std::min<int32_t>(
                  eff_block - 1, s.carry_state.valid_len);
              oreq.carry_rows = max_carry_rows;
              oreq.carry_k = std::min<int32_t>(cfg_.solospec_carry_top_k, kps::keel::kVellumMaxSoloSpecCarryK);
              for (int32_t cr = 0; cr < max_carry_rows; ++cr) {
                const auto& cslot = s.carry_state.slots[static_cast<std::size_t>(cr)];
                for (int32_t ck = 0; ck < oreq.carry_k; ++ck) {
                  const std::size_t dst_i =
                      static_cast<std::size_t>(cr) * kps::keel::kVellumMaxSoloSpecCarryK +
                      static_cast<std::size_t>(ck);
                  if (ck < cslot.count) {
                    oreq.carry_token_ids[dst_i] = cslot.entries[static_cast<std::size_t>(ck)].token_id;
                    oreq.carry_probs[dst_i] = cslot.entries[static_cast<std::size_t>(ck)].prob;
                  } else {
                    oreq.carry_token_ids[dst_i] = cfg_.solospec_mask_token_id;
                    oreq.carry_probs[dst_i] = 0.0f;
                  }
                }
              }
            }
            kps::keel::VellumSoloSpecBatchResult sres{};
            std::string derr;
            const auto t_ds0 = (step_prof || adaptive_b4) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool ss_ok = backend_.solospec_draft_many(sreq, sres, derr);
            if (step_prof || adaptive_b4) {
              const double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
              if (step_prof) dspark_ms = dm;
              if (adaptive_b4) b4_draft_ms = dm;
            }
            if (!ss_ok && is_unrecoverable_kfd_fault(derr)) {
              fatal_fault_.store(true, std::memory_order_release);
              for (int32_t i = 0; i < K; ++i) {
                abort_slot(*decode_slots[static_cast<std::size_t>(i)], 503,
                           "backend solospec KFD fault: " + derr, false);
              }
              publish_snapshots();
              continue;
            }
            if (ss_ok && sres.count == K) {
              bool all_ok = true;
              const int32_t n_depths = eff_block - 1;
              for (int32_t i = 0; i < K && all_ok; ++i) {
                auto& s = *decode_slots[static_cast<std::size_t>(i)];
                const auto& ores = sres.owners[static_cast<std::size_t>(i)];
                if (!ores.valid || ores.block_size < 2) {
                  all_ok = false;
                  break;
                }
                if (cfg_.solospec_tree_mode) {
                  std::vector<kps::keel::solospec::DraftDepthCandidates> dcands(static_cast<std::size_t>(n_depths));
                  for (int32_t d = 0; d < n_depths; ++d) {
                    dcands[static_cast<std::size_t>(d)].token_ids.reserve(static_cast<std::size_t>(ores.top_k));
                    dcands[static_cast<std::size_t>(d)].log_probs.reserve(static_cast<std::size_t>(ores.top_k));
                    for (int32_t k = 0; k < ores.top_k; ++k) {
                      const std::size_t idx =
                          static_cast<std::size_t>(d) * static_cast<std::size_t>(ores.top_k) +
                          static_cast<std::size_t>(k);
                      const int32_t tid = ores.cand_tokens[idx];
                      if (tid >= 0 && tid < vocab_unpadded_) {
                        dcands[static_cast<std::size_t>(d)].token_ids.push_back(tid);
                        dcands[static_cast<std::size_t>(d)].log_probs.push_back(ores.cand_logprobs[idx]);
                      }
                    }
                  }
                  kps::keel::solospec::VellumTreePlan plan{};
                  const int32_t hidden_d = backend_.arch().hidden;
                  const float* owner_h = nullptr;
                  if (cfg_.solospec_litetree != nullptr && cfg_.solospec_litetree->loaded &&
                      hidden_d > 0 &&
                      sres.final_hidden.size() >=
                          static_cast<std::size_t>(K) * static_cast<std::size_t>(eff_block) *
                              static_cast<std::size_t>(hidden_d)) {
                    owner_h = sres.final_hidden.data() +
                              static_cast<std::size_t>(i) * static_cast<std::size_t>(eff_block) *
                                  static_cast<std::size_t>(hidden_d);
                  }
                  kps::keel::solospec::TokenEmbedLookup emb_lookup{};
                  if (cfg_.solospec_litetree != nullptr && cfg_.solospec_litetree->loaded) {
                    emb_lookup.ctx = &backend_;
                    emb_lookup.read_row = [](const void* ctx, int32_t tok, float* dst,
                                             int32_t dim) noexcept -> bool {
                      const auto* bk = static_cast<const kps::keel::VellumHipBackend*>(ctx);
                      return bk && bk->read_token_embedding_f32(
                                       tok, std::span<float>(dst, static_cast<std::size_t>(dim)));
                    };
                  }
                  kps::keel::solospec::GumbelHedgeParams hedge{};
                  if (s.task && s.task->req.temperature > 0.0f) {
                    hedge.preserve_draft_mass = cfg_.calibrated_tree && !backend_.arch().is_looped;
                    if (!hedge.preserve_draft_mass) {
                      const float inv_t = 1.0f / std::max(0.05f, s.task->req.temperature);
                      for (auto& dc : dcands) {
                        if (dc.log_probs.empty()) continue;
                        double max_v = -1e300;
                        for (float lp : dc.log_probs) {
                          const double v = static_cast<double>(lp) * static_cast<double>(inv_t);
                          if (v > max_v) max_v = v;
                        }
                        double sum_e = 0.0;
                        for (float lp : dc.log_probs) {
                          sum_e += std::exp(static_cast<double>(lp) * static_cast<double>(inv_t) - max_v);
                        }
                        const double log_z = max_v + std::log(std::max(sum_e, 1e-300));
                        for (float& lp : dc.log_probs) {
                          lp = static_cast<float>(static_cast<double>(lp) * static_cast<double>(inv_t) - log_z);
                        }
                      }
                    }
                    hedge.enabled = true;
                    hedge.temperature = s.task->req.temperature;
                    hedge.hedge_weight = 0.35f;
                    hedge.seed = (s.task->request_id * 0x9e3779b97f4a7c15ull) ^
                                 (static_cast<uint64_t>(s.kv_len) * 0xd6e8feb86659fd93ull);
                  }
                  measure_b4 = adaptive_b4 && K == 1 && eff_verify >= 2 &&
                               eff_verify <= kps::keel::solospec::B4VerifyCosts::kMaxAdaptiveN;
                  if (!kps::keel::decode_opt::build_verify_tree_fast(
                          s.pending_input_token, s.kv_len, eff_verify, dcands, plan, s.tree_scratch,
                          cfg_.solospec_litetree, nullptr, vocab_unpadded_,
                          owner_h, hidden_d, hedge, emb_lookup, measure_b4 ? &s.b4_costs : nullptr) ||
                      (measure_b4 ? (plan.n_nodes < 1 || plan.n_nodes > eff_verify) : plan.n_nodes != eff_verify)) {
                    all_ok = false;
                    break;
                  }
                  if (measure_b4 && plan.n_nodes == 1) {
                    // Post-draft sunk-cost pricing chose N=1: skip speculative verify and run ordinary decode.
                    all_ok = false;
                    break;
                  }
                  s.step_tree = plan;
                  s.step_is_tree = true;
                  s.step_is_solospec = true;
                } else {
                  // Linear chain verification (N = eff_verify nodes: pending + eff_verify - 1 draft tokens).
                  s.step_tree = kps::keel::solospec::VellumTreePlan{};
                  s.step_tree.base_pos = s.kv_len;
                  s.step_tree.n_nodes = eff_verify;
                  s.step_tree.token_ids[0] = s.pending_input_token;
                  s.step_tree.parent_idx[0] = -1;
                  for (int32_t r = 1; r < eff_verify; ++r) {
                    const int32_t dt = ores.top1_tokens[static_cast<std::size_t>(r - 1)];
                    if (dt < 0 || dt >= vocab_unpadded_) {
                      all_ok = false;
                      break;
                    }
                    s.step_tree.token_ids[static_cast<std::size_t>(r)] = dt;
                    s.step_tree.parent_idx[static_cast<std::size_t>(r)] = r - 1;
                  }
                  if (!all_ok || !s.step_tree.rebuild_metadata()) {
                    all_ok = false;
                    break;
                  }
                  s.step_is_tree = false;
                  s.step_is_solospec = true;
                }
              }
              if (all_ok) {
                uniform_n_draft = measure_b4 ? decode_slots[0]->step_tree.n_nodes - 1 : eff_verify - 1;
                step_used_solospec = true;
              }
            }
          }
        }

        const int32_t max_draft_cap =
            std::min<int32_t>(cfg_.draft_max, kps::keel::kVellumMaxDecodeRowsPerOwner - 1);
        if (!step_used_solospec && b4_draft_ms == 0.0 && K > 0 && cfg_.enable_dspark && backend_.dspark_ready() && max_draft_cap >= 1) {
          int32_t cohort_max_draft = max_draft_cap;
          bool eligible = true;
          for (int32_t i = 0; i < K; ++i) {
            auto& s = *decode_slots[static_cast<std::size_t>(i)];
            const bool forced = s.sampler && s.sampler->reasoning_fsm().forced_token().has_value();
            const int32_t rem_ctx = cfg_.max_ctx_per_slot - s.kv_len - 1;
            if (s.dspark_taps_stale || forced || rem_ctx < 1) {
              eligible = false;
              break;
            }
            cohort_max_draft = std::min<int32_t>(cohort_max_draft, rem_ctx);
          }

          if (eligible && cohort_max_draft >= 1) {
            kps::keel::VellumDSparkBatchRequest breq{};
            breq.count = K;
            for (int32_t i = 0; i < K; ++i) {
              auto& s = *decode_slots[static_cast<std::size_t>(i)];
              auto& oreq = breq.owners[static_cast<std::size_t>(i)];
              oreq.slot = s.id;
              oreq.anchor_token = s.pending_input_token;
              oreq.anchor_pos = s.kv_len;
              oreq.max_draft = cohort_max_draft;
              oreq.draw.greedy = true;
              oreq.draw.temperature = 0.0f;
              for (auto& u : oreq.draw.uniforms) {
                u = std::generate_canonical<double, 53>(s.draft_rng);
              }
            }

            kps::keel::VellumDSparkBatchResult bres{};
            std::string derr;
            const auto t_ds0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool dspark_ok = backend_.dspark_draft_many(breq, bres, derr);
            if (step_prof) {
              dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
            }
            if (!dspark_ok && is_unrecoverable_kfd_fault(derr)) {
              fatal_fault_.store(true, std::memory_order_release);
              for (int32_t i = 0; i < K; ++i) {
                abort_slot(*decode_slots[static_cast<std::size_t>(i)], 503,
                           "backend dspark KFD fault: " + derr, false);
              }
              publish_snapshots();
              continue;
            }
            if (dspark_ok && bres.count == K) {
              bool all_valid = true;
              int32_t min_drafted = cohort_max_draft;
              for (int32_t i = 0; i < K; ++i) {
                const auto& ores = bres.owners[static_cast<std::size_t>(i)];
                if (!ores.valid || ores.n_drafted < 1 || ores.n_drafted > cohort_max_draft) {
                  all_valid = false;
                  break;
                }
                for (int32_t r = 0; r < ores.n_drafted; ++r) {
                  const int32_t dt = ores.tokens[static_cast<std::size_t>(r)];
                  if (dt < 0 || dt >= vocab_unpadded_) {
                    all_valid = false;
                    break;
                  }
                }
                if (!all_valid) break;
                min_drafted = std::min<int32_t>(min_drafted, ores.n_drafted);
              }
              if (all_valid && min_drafted >= 1) {
                uniform_n_draft = min_drafted;
                for (int32_t i = 0; i < K; ++i) {
                  auto& s = *decode_slots[static_cast<std::size_t>(i)];
                  const auto& ores = bres.owners[static_cast<std::size_t>(i)];
                  s.draft_buf.assign(ores.tokens.begin(), ores.tokens.begin() + uniform_n_draft);
                }
              }
            }
          }
        }

        // Snapshot slots if speculative verify is active.
        bool snapshot_ok = true;
        int32_t snapshotted_count = 0;
        std::string snap_err;
        if (uniform_n_draft > 0) {
          const auto t_sn0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          for (int32_t i = 0; i < K; ++i) {
            auto& s = *decode_slots[static_cast<std::size_t>(i)];
            if (!backend_.snapshot_slot(s.id, snap_err)) {
              snapshot_ok = false;
              break;
            }
            s.snapshot_active = true;
            s.snapshot_base_pos = s.kv_len;
            ++snapshotted_count;
          }
          if (step_prof) {
            snap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sn0).count();
          }
          if (!snapshot_ok) {
            for (int32_t j = 0; j < snapshotted_count; ++j) {
              auto& s = *decode_slots[static_cast<std::size_t>(j)];
              std::string rb_err;
              (void)backend_.rollback_slot(s.id, s.snapshot_base_pos, rb_err);
              s.snapshot_active = false;
            }
            if (is_unrecoverable_kfd_fault(snap_err)) {
              fatal_fault_.store(true, std::memory_order_release);
              for (int32_t i = 0; i < K; ++i) {
                abort_slot(*decode_slots[static_cast<std::size_t>(i)], 503,
                           "backend snapshot_slot KFD fault: " + snap_err, false);
              }
              publish_snapshots();
              continue;
            }
            uniform_n_draft = 0;
          }
        }

        frame.decode_owners = K;
        for (int32_t i = 0; i < K; ++i) {
          auto& s = *decode_slots[static_cast<std::size_t>(i)];
          s.step_n_draft = uniform_n_draft;
          auto& span = frame.decode[static_cast<std::size_t>(i)];
          span = kps::keel::VellumDecodeSpan{};
          span.slot = s.id;
          span.first_pos = s.kv_len;
          s.span_tokens.clear();
          if (step_used_solospec && uniform_n_draft > 0) {
            const int32_t n_nodes = s.step_tree.n_nodes;
            if (reuse_step) s.step_n_draft = n_nodes - 1;
            s.span_tokens.reserve(static_cast<std::size_t>(n_nodes));
            for (int32_t u = 0; u < n_nodes; ++u) {
              s.span_tokens.push_back(s.step_tree.token_ids[static_cast<std::size_t>(u)]);
              span.tree_parent[static_cast<std::size_t>(u)] =
                  static_cast<int8_t>(s.step_tree.parent_idx[static_cast<std::size_t>(u)]);
              span.tree_pos[static_cast<std::size_t>(u)] = s.step_tree.logical_pos[static_cast<std::size_t>(u)];
              span.tree_ancestry[static_cast<std::size_t>(u)] = s.step_tree.ancestry_mask[static_cast<std::size_t>(u)];
            }
            span.n_rows = n_nodes;
            span.tokens = s.span_tokens;
            span.speculative_verify = true;
            span.is_tree = s.step_is_tree;
            span.prompt_reuse = reuse_step;
          } else {
            s.step_is_solospec = false;
            s.step_is_tree = false;
            s.span_tokens.reserve(static_cast<std::size_t>(1 + uniform_n_draft));
            s.span_tokens.push_back(s.pending_input_token);
            for (int32_t r = 0; r < uniform_n_draft; ++r) {
              s.span_tokens.push_back(s.draft_buf[static_cast<std::size_t>(r)]);
            }
            span.n_rows = 1 + uniform_n_draft;
            span.tokens = s.span_tokens;
            span.speculative_verify = (uniform_n_draft > 0);
            span.is_tree = false;
          }
        }

        // Piggyback 128-aligned prefill chunks into the same GPU dispatch (bounded so decode stays snappy).
        // Non-lease mixed prefill MUST clamp per-slot slice <= swa_guard_tokens() so SWA KV ring is never corrupted!
        const int32_t non_lease_safe_chunk =
            std::max<int32_t>(kps::keel::kVellumPrefillAlign,
                              (std::min<int32_t>(aligned_safe_chunk, swa_guard_tokens()) /
                               kps::keel::kVellumPrefillAlign) *
                                  kps::keel::kVellumPrefillAlign);
        int32_t mixed_rem =
            (K >= 16) ? std::min<int32_t>(mixed_budget_cap, kps::keel::kVellumPrefillAlign * 2)
                      : mixed_budget_cap;
        for (int32_t offset = 0; offset < n_slots && mixed_rem >= kps::keel::kVellumPrefillAlign; ++offset) {
          if (frame.prefill_owners >= kps::keel::kVellumMaxPrefillOwners) break;
          const int32_t idx = (prefill_rr_cursor_ + offset) % n_slots;
          auto& s = *slots_[static_cast<std::size_t>(idx)];
          if (s.phase != SlotPhase::Prefill) continue;
          const int32_t non_final = prefill_non_final_rem(s);
          if (non_final < kps::keel::kVellumPrefillAlign) continue;
          const int32_t raw_slice = std::min<int32_t>(non_final, std::min<int32_t>(non_lease_safe_chunk, mixed_rem));
          const int32_t slice = (raw_slice / kps::keel::kVellumPrefillAlign) * kps::keel::kVellumPrefillAlign;
          if (slice < kps::keel::kVellumPrefillAlign) continue;

          auto& span = frame.prefill[static_cast<std::size_t>(frame.prefill_owners)];
          span.slot = s.id;
          span.first_pos = s.prefill_pos;
          span.n_rows = slice;
          span.tokens = std::span<const int32_t>(
              s.task->prompt_tokens.data() + s.prefill_pos, static_cast<std::size_t>(slice));
          span.emit_last_logit = false;
          prefill_slots[static_cast<std::size_t>(frame.prefill_owners)] = &s;
          ++frame.prefill_owners;
          mixed_rem -= slice;
        }
        if (frame.prefill_owners > 0 && n_slots > 0) {
          prefill_rr_cursor_ = (prefill_rr_cursor_ + 1) % n_slots;
        }
      }

      if (frame.decode_owners == 0 && frame.prefill_owners == 0) {
        continue;
      }

      // 5. Publish snapshots & emit initial SSE assistant role before dispatching GPU frame.
      publish_snapshots();
      for (int32_t i = 0; i < frame.prefill_owners; ++i) {
        auto& s = *prefill_slots[static_cast<std::size_t>(i)];
        if (s.task && s.task->req.stream && !s.task->req.raw_completion && !s.sse_role_emitted) {
          s.sse_role_emitted = true;
          s.task->push_sse(sse_chat_chunk(*s.task, "{\"role\":\"assistant\"}", "null"));
        }
      }

      const bool capture_taps = cfg_.enable_dspark && backend_.dspark_ready();
      bool all_logit_owners_greedy = (frame.total_logit_rows() > 0);
      for (int32_t i = 0; i < frame.decode_owners && all_logit_owners_greedy; ++i) {
        if (decode_slots[static_cast<std::size_t>(i)]->task->req.temperature > 0.0f) {
          all_logit_owners_greedy = false;
        }
      }
      for (int32_t i = 0; i < frame.prefill_owners && all_logit_owners_greedy; ++i) {
        if (frame.prefill[static_cast<std::size_t>(i)].emit_last_logit &&
            prefill_slots[static_cast<std::size_t>(i)]->task->req.temperature > 0.0f) {
          all_logit_owners_greedy = false;
        }
      }
      bool argmax_ready = false;
      bool carry_topk_ready = false;
      bool any_step_solospec = false;
      for (int32_t i = 0; i < frame.decode_owners; ++i) {
        if (decode_slots[static_cast<std::size_t>(i)]->step_is_solospec) {
          any_step_solospec = true;
          break;
        }
      }
      const int32_t verify_carry_k =
          (!reuse_step && any_step_solospec && cfg_.solospec_carry_top_k > 0)
              ? std::min(cfg_.solospec_carry_top_k, kps::keel::kVellumMaxSoloSpecCarryK)
              : 0;
      std::string fwd_err;
      const auto t_fw0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      measure_b4 = measure_b4 && any_step_solospec && frame.prefill_owners == 0;
      bool fwd_ok = try_forward_with_eviction(
          frame, capture_taps, all_logit_owners_greedy, argmax_ready, fwd_err,
          verify_carry_k, &carry_topk_ready);
      if (!fwd_ok && frame.decode_owners > 0 && frame.prefill_owners > 0 &&
          !fatal_fault_.load(std::memory_order_acquire)) {
        // Retry decode-only if piggybacked mixed prefill pushed past KV pool headroom.
        frame.prefill_owners = 0;
        fwd_ok = try_forward_with_eviction(
            frame, capture_taps, all_logit_owners_greedy, argmax_ready, fwd_err,
            verify_carry_k, &carry_topk_ready);
      }
      if (step_prof) {
        fwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fw0).count();
      }
      const bool logits_skipped = all_logit_owners_greedy && argmax_ready;
      auto sample_row_greedy_or_full = [&](SlotRuntime& s, std::size_t row_idx) -> int32_t {
        if (argmax_ready && s.task->req.temperature <= 0.0f && !s.task->req.dry.enabled()) {
          if (const auto forced = s.sampler->reasoning_fsm().forced_token()) {
            return static_cast<int32_t>(*forced);
          }
          const int32_t cand = argmax_scratch_[row_idx];
          const auto forbidden = s.sampler->reasoning_fsm().forbidden_token();
          const bool eog_blocked =
              s.mask_eog_active &&
              std::find(all_eog_ids_.begin(), all_eog_ids_.end(), cand) != all_eog_ids_.end();
          if (cand >= 0 && cand < vocab_unpadded_ && !eog_blocked &&
              !(forbidden && static_cast<int32_t>(*forbidden) == cand) &&
              s.sampler->is_token_allowed_by_constraint(static_cast<uint32_t>(cand))) {
            return cand;
          }
        }
        const float* raw_row = nullptr;
        if (logits_skipped) {
          if (row_fallback_scratch_.size() < static_cast<std::size_t>(backend_logit_vocab_)) {
            row_fallback_scratch_.resize(static_cast<std::size_t>(backend_logit_vocab_));
          }
          std::string rerr;
          if (!backend_.read_logits_row(static_cast<int32_t>(row_idx), row_fallback_scratch_, rerr)) {
            throw std::runtime_error("read_logits_row fallback failed: " + rerr);
          }
          raw_row = row_fallback_scratch_.data();
        } else {
          raw_row = logits_scratch_.data() + row_idx * static_cast<std::size_t>(backend_logit_vocab_);
        }
        const float* row_logits = prepare_row_logits(s, raw_row);
        return static_cast<int32_t>(
            s.sampler->sample_logits(row_logits, static_cast<std::size_t>(vocab_unpadded_)));
      };

      if (!fwd_ok) {
        const std::string msg = "backend forward_mixed_frame failed: " + fwd_err;
        for (int32_t i = 0; i < frame.decode_owners; ++i) {
          abort_slot(*decode_slots[static_cast<std::size_t>(i)], 503, msg, false);
        }
        for (int32_t i = 0; i < frame.prefill_owners; ++i) {
          abort_slot(*prefill_slots[static_cast<std::size_t>(i)], 503, msg, false);
        }
        publish_snapshots();
        continue;
      }

      // 6. Process decode / speculative verify owners in frame order.
      std::size_t logit_row = 0;
      struct DeferredCommit {
        SlotRuntime* slot = nullptr;
        bool cancelled = false;
        int32_t keep_count = 1;
        int32_t commit_trace_idx = -1;
        int32_t path_len = 0;
        std::array<int8_t, kps::keel::kVellumMaxDecodeRowsPerOwner> path_nodes{};
        bool finished = false;
        std::string finish_reason;
      };
      std::vector<DeferredCommit> deferred_commits;
      deferred_commits.reserve(static_cast<std::size_t>(frame.decode_owners));
      for (int32_t i = 0; i < frame.decode_owners; ++i) {
        auto& s = *decode_slots[static_cast<std::size_t>(i)];
        const auto& span = frame.decode[static_cast<std::size_t>(i)];
        const std::size_t owner_base_row = logit_row;
        logit_row += static_cast<std::size_t>(span.n_rows);

        if (s.task->is_cancelled()) {
          if (s.snapshot_active) {
            // Only row zero (the previously sampled input) belongs to the
            // caller. Settle it with the other owners, never a draft child.
            DeferredCommit dc{};
            dc.slot = &s;
            dc.cancelled = true;
            if (s.step_is_tree) {
              dc.path_len = 1;
              dc.commit_trace_idx = 1;
            }
            deferred_commits.push_back(std::move(dc));
          } else {
            ++s.kv_len;
            abort_slot(s, 499, "request cancelled", true);
          }
          continue;
        }

        if (s.snapshot_active) {
          int32_t n_accepted = 0;
          int32_t keep_count = 1;
          int32_t commit_trace_idx = -1;
          int32_t path_len = 0;
          std::array<int8_t, kps::keel::kVellumMaxDecodeRowsPerOwner> path_nodes{};
          bool finished = false;
          std::string finish_reason;
          bool sampler_failed = false;
          std::string sampler_err;

          const auto t_sm0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          try {
            if (s.step_is_solospec) {
              // Exact lossless tree/chain verification preserving NativeVellumSampler + tool grammar.
              int32_t cur_node = 0;
              path_nodes[0] = 0;
              path_len = 1;
              while (true) {
                const std::size_t row_idx = owner_base_row + static_cast<std::size_t>(cur_node);
                const int32_t sampled_tok = sample_row_greedy_or_full(s, row_idx);
                (void)s.sampler->accept(static_cast<uint32_t>(sampled_tok), /*apply_constraints=*/true);
                const bool cont = on_generated_token(s, sampled_tok, finish_reason);
                keep_count = path_len;
                commit_trace_idx = 1 + cur_node;
                if (!cont) {
                  finished = true;
                  break;
                }
                const int32_t child = s.step_tree.find_child_by_token(cur_node, sampled_tok);
                if (child >= 0 && path_len < kps::keel::kVellumMaxDecodeRowsPerOwner) {
                  ++n_accepted;
                  cur_node = child;
                  path_nodes[static_cast<std::size_t>(path_len++)] = static_cast<int8_t>(child);
                  continue;
                }
                break;
              }
              // Update top-K soft-embedding prediction carry from rejected suffix chain beyond cur_node.
              s.carry_state.clear();
              if (!reuse_step && !finished && cfg_.solospec_carry_top_k > 0) {
                const int32_t ck = std::min(cfg_.solospec_carry_top_k, kps::keel::kVellumMaxSoloSpecCarryK);
                int32_t walk = cur_node;
                int32_t cpos = 0;
                while (s.step_tree.child_count[static_cast<std::size_t>(walk)] > 0 &&
                       cpos < kps::keel::kVellumMaxSoloSpecBlock - 1) {
                  const int32_t nxt = s.step_tree.children[static_cast<std::size_t>(walk)][0];
                  const std::size_t ridx = owner_base_row + static_cast<std::size_t>(nxt);
                  auto& cslot = s.carry_state.slots[static_cast<std::size_t>(cpos)];
                  if (carry_topk_ready && verify_carry_k > 0) {
                    const std::size_t base_ck = ridx * static_cast<std::size_t>(verify_carry_k);
                    const int32_t take = std::min(ck, verify_carry_k);
                    if (base_ck + static_cast<std::size_t>(take) <= carry_tok_scratch_.size()) {
                      double max_lp = -1e300;
                      int32_t valid_n = 0;
                      for (int32_t m = 0; m < take; ++m) {
                        const int32_t tid = carry_tok_scratch_[base_ck + static_cast<std::size_t>(m)];
                        if (tid < 0 || tid >= vocab_unpadded_) continue;
                        const double lp = static_cast<double>(carry_lp_scratch_[base_ck + static_cast<std::size_t>(m)]);
                        if (lp > max_lp) max_lp = lp;
                        cslot.entries[static_cast<std::size_t>(valid_n++)] = {tid, static_cast<float>(lp)};
                      }
                      if (valid_n > 0) {
                        double sum_p = 0.0;
                        for (int32_t m = 0; m < valid_n; ++m) {
                          const double p = std::exp(static_cast<double>(cslot.entries[static_cast<std::size_t>(m)].prob) - max_lp);
                          cslot.entries[static_cast<std::size_t>(m)].prob = static_cast<float>(p);
                          sum_p += p;
                        }
                        if (sum_p > 0.0) {
                          for (int32_t m = 0; m < valid_n; ++m) {
                            cslot.entries[static_cast<std::size_t>(m)].prob =
                                static_cast<float>(static_cast<double>(cslot.entries[static_cast<std::size_t>(m)].prob) / sum_p);
                          }
                        }
                        cslot.count = valid_n;
                        ++cpos;
                      } else {
                        break;
                      }
                    } else {
                      break;
                    }
                  } else if (logits_skipped) {
                    // Never poison carry with hard top-1 wrong-branch tokens when GPU top-K is absent.
                    break;
                  } else {
                    const float* raw_row =
                        logits_scratch_.data() + ridx * static_cast<std::size_t>(backend_logit_vocab_);
                    std::array<int32_t, kps::keel::kVellumMaxSoloSpecCarryK> top_id{};
                    std::array<float, kps::keel::kVellumMaxSoloSpecCarryK> top_v{};
                    top_v.fill(-1e30f);
                    for (int32_t v = 0; v < vocab_unpadded_; ++v) {
                      const float lv = raw_row[v];
                      if (lv <= top_v[static_cast<std::size_t>(ck - 1)]) continue;
                      int32_t pos_ins = ck - 1;
                      while (pos_ins > 0 && lv > top_v[static_cast<std::size_t>(pos_ins - 1)]) {
                        top_v[static_cast<std::size_t>(pos_ins)] = top_v[static_cast<std::size_t>(pos_ins - 1)];
                        top_id[static_cast<std::size_t>(pos_ins)] = top_id[static_cast<std::size_t>(pos_ins - 1)];
                        --pos_ins;
                      }
                      top_v[static_cast<std::size_t>(pos_ins)] = lv;
                      top_id[static_cast<std::size_t>(pos_ins)] = v;
                    }
                    cslot.count = ck;
                    const double max_l = static_cast<double>(top_v[0]);
                    double sum_p = 0.0;
                    for (int32_t m = 0; m < ck; ++m) {
                      const double p = std::exp(static_cast<double>(top_v[static_cast<std::size_t>(m)]) - max_l);
                      cslot.entries[static_cast<std::size_t>(m)] = {top_id[static_cast<std::size_t>(m)], static_cast<float>(p)};
                      sum_p += p;
                    }
                    if (sum_p > 0.0) {
                      for (int32_t m = 0; m < ck; ++m) {
                        cslot.entries[static_cast<std::size_t>(m)].prob =
                            static_cast<float>(static_cast<double>(cslot.entries[static_cast<std::size_t>(m)].prob) / sum_p);
                      }
                    }
                    ++cpos;
                  }
                  walk = nxt;
                }
                s.carry_state.valid_len = cpos;
              }
            } else {
              for (int32_t r = 0; r <= s.step_n_draft; ++r) {
                const std::size_t row_idx = owner_base_row + static_cast<std::size_t>(r);
                int32_t sampled_tok = 0;
                bool matched = false;
                if (r < s.step_n_draft) {
                  const int32_t draft_tok = s.draft_buf[static_cast<std::size_t>(r)];
                  const bool draft_masked =
                      s.mask_eog_active &&
                      std::find(all_eog_ids_.begin(), all_eog_ids_.end(), draft_tok) != all_eog_ids_.end();
                  if (s.task->req.temperature > 0.0f && !draft_masked) {
                    const float* raw_row =
                        logits_scratch_.data() + row_idx * static_cast<std::size_t>(backend_logit_vocab_);
                    const float* row_logits = prepare_row_logits(s, raw_row);
                    single_proposal_q_[0] = kps::keel::VellumProposalEntry{
                        static_cast<uint32_t>(draft_tok), 1.0f};
                    const auto vr = s.sampler->verify_draft(
                        row_logits, static_cast<std::size_t>(vocab_unpadded_),
                        static_cast<uint32_t>(draft_tok), single_proposal_q_);
                    sampled_tok = static_cast<int32_t>(vr.token);
                    matched = vr.accepted;
                  } else {
                    sampled_tok = sample_row_greedy_or_full(s, row_idx);
                    matched = (!draft_masked && sampled_tok == draft_tok);
                  }
                } else {
                  sampled_tok = sample_row_greedy_or_full(s, row_idx);
                  matched = false;
                }

                (void)s.sampler->accept(static_cast<uint32_t>(sampled_tok), /*apply_constraints=*/true);
                const bool cont = on_generated_token(s, sampled_tok, finish_reason);
                keep_count = 1 + r;
                if (!cont) {
                  finished = true;
                  break;
                }
                if (r < s.step_n_draft && matched) {
                  ++n_accepted;
                  continue;
                }
                break;
              }
            }
          } catch (const std::exception& ex) {
            sampler_failed = true;
            sampler_err = ex.what();
          }
          if (step_prof) {
            sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm0).count();
            step_acc_total += n_accepted;
          }

          if (reuse_step && s.step_n_draft > 0) {
            s.task->reuse_proposed += s.step_n_draft;
            s.task->reuse_accepted += n_accepted;
            s.task->prompt_index.settle(n_accepted, s.step_n_draft, s.generated_tokens);
          }
          s.draft_proposed += static_cast<uint64_t>(s.step_n_draft);
          s.draft_accepted += static_cast<uint64_t>(n_accepted);
          total_draft_proposed_.fetch_add(static_cast<uint64_t>(s.step_n_draft), std::memory_order_relaxed);
          total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_accepted), std::memory_order_relaxed);

          if (sampler_failed) {
            abort_slot(s, 500, "decode verify sampler exception: " + sampler_err, false);
            continue;
          }
          DeferredCommit dc{};
          dc.slot = &s;
          dc.keep_count = keep_count;
          dc.commit_trace_idx = s.step_is_tree ? commit_trace_idx : -1;
          dc.path_len = s.step_is_tree ? path_len : 0;
          dc.path_nodes = path_nodes;
          dc.finished = finished;
          dc.finish_reason = std::move(finish_reason);
          deferred_commits.push_back(std::move(dc));
        } else {
          // Plain 1-row decode step (kv_mgr_ already advanced seq_len by 1).
          s.kv_len += 1;
          s.dspark_taps_stale = !capture_taps;
          const auto t_sm0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          int32_t tok = 0;
          try {
            tok = sample_row_greedy_or_full(s, owner_base_row);
            (void)s.sampler->accept(static_cast<uint32_t>(tok), /*apply_constraints=*/true);
          } catch (const std::exception& ex) {
            abort_slot(s, 500, std::string("decode sampler exception: ") + ex.what(), false);
            continue;
          }
          if (step_prof) {
            sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm0).count();
          }

          std::string finish_reason;
          const bool cont = on_generated_token(s, tok, finish_reason);
          if (adaptive_b4 && !s.step_is_solospec && frame.prefill_owners == 0) {
            const double step_ms = elapsed_step();
            if (b4_draft_ms > 0.0) {
              s.b4_costs.settle_split(1, 1, b4_draft_ms, std::max(0.001, step_ms - b4_draft_ms));
            } else {
              s.b4_costs.settle_split(1, 1, 0.0, step_ms);
            }
            s.carry_state.clear();
          }
          if (!cont) {
            complete_slot(s, std::move(finish_reason), /*retain_cache=*/true);
          } else {
            s.pending_input_token = tok;
          }
        }
      }

      if (!deferred_commits.empty()) {
        std::vector<kps::keel::VellumSlotCommit> batch_commits;
        batch_commits.reserve(deferred_commits.size());
        for (const auto& dc : deferred_commits) {
          kps::keel::VellumSlotCommit vc{};
          vc.slot = dc.slot->id;
          vc.accepted_tokens = dc.keep_count;
          vc.commit_trace_idx = dc.commit_trace_idx;
          vc.path_len = dc.path_len;
          vc.path_nodes = dc.path_nodes;
          batch_commits.push_back(vc);
        }
        std::string commit_err;
        const auto t_cm0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool batch_ok = backend_.commit_slots_many(batch_commits, commit_err);
        if (step_prof) {
          commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cm0).count();
        }
        if (batch_ok) {
          for (auto& dc : deferred_commits) {
            auto& s = *dc.slot;
            s.kv_len = s.snapshot_base_pos + dc.keep_count;
            if (measure_b4 && !dc.cancelled && !dc.finished) {
              const double step_ms = elapsed_step();
              s.b4_costs.settle_split(
                  s.step_tree.n_nodes, dc.keep_count, b4_draft_ms,
                  std::max(0.001, step_ms - b4_draft_ms));
            }
            s.snapshot_active = false;
            s.dspark_taps_stale = !capture_taps;
            if (dc.cancelled) {
              abort_slot(s, 499, "request cancelled", true);
            } else if (dc.finished) {
              complete_slot(s, std::move(dc.finish_reason), /*retain_cache=*/true);
            } else {
              s.pending_input_token = s.history.back();
            }
          }
        } else {
          if (is_unrecoverable_kfd_fault(commit_err)) {
            fatal_fault_.store(true, std::memory_order_release);
          }
          for (auto& dc : deferred_commits) {
            abort_slot(*dc.slot, 503, "backend commit_slots_many failed: " + commit_err, false);
          }
        }
      }

      // 7. Process prefill owners in frame order.
      for (int32_t i = 0; i < frame.prefill_owners; ++i) {
        auto& s = *prefill_slots[static_cast<std::size_t>(i)];
        const auto& span = frame.prefill[static_cast<std::size_t>(i)];
        std::size_t prefill_logit_row = 0;
        if (span.emit_last_logit) {
          prefill_logit_row = logit_row++;
        }

        s.prefill_pos += span.n_rows;
        s.kv_len = s.prefill_pos;
        s.dspark_taps_stale = !capture_taps;
        if (s.task->is_cancelled()) {
          abort_slot(s, 499, "request cancelled", true);
          continue;
        }

        if (span.emit_last_logit) {
          s.t_prefill_done = std::chrono::steady_clock::now();
          int32_t first_tok = 0;
          try {
            first_tok = sample_row_greedy_or_full(s, prefill_logit_row);
            (void)s.sampler->accept(static_cast<uint32_t>(first_tok), /*apply_constraints=*/true);
          } catch (const std::exception& ex) {
            abort_slot(s, 500, std::string("prefill sampler exception: ") + ex.what(), false);
            continue;
          }

          std::string finish_reason;
          const bool keep_going = on_generated_token(s, first_tok, finish_reason);
          if (!keep_going) {
            complete_slot(s, std::move(finish_reason), /*retain_cache=*/true);
          } else {
            s.pending_input_token = first_tok;
            s.phase = SlotPhase::Decode;
          }
        }
      }

      if (step_prof) {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_step0).count();
        std::fprintf(stderr,
                     "VELLUM_STEP dec=%d pref=%d rows=%d dspark=%.2fms snap=%.2fms fwd=%.2fms sample=%.2fms commit=%.2fms tot=%.2fms acc=%d\n",
                     frame.decode_owners, frame.prefill_owners, frame.total_decode_rows() + frame.total_prefill_rows(),
                     dspark_ms, snap_ms, fwd_ms, sample_ms, commit_ms, total_ms, step_acc_total);
      }
      publish_snapshots();
    }
  }

  kps::keel::VellumHipBackend& backend_;
  const kps::keel::TokenizerTable& tokenizer_;
  VellumServerConfig cfg_;
  int32_t backend_logit_vocab_{1};
  int32_t vocab_unpadded_{1};
  std::optional<uint32_t> tok_content_thinking_;
  std::optional<uint32_t> tok_content_text_;
  std::optional<uint32_t> tok_end_message_;
  std::optional<uint32_t> tok_end_sampling_;
  std::vector<int32_t> all_eog_ids_;
  std::shared_ptr<const kps::keel::NativeToolGrammarVocab> tool_vocab_;
  mutable kps::keel::NativeToolGrammarCache tool_grammar_cache_;
  std::atomic<uint64_t> total_tool_grammar_mask_fires_{0};
  std::atomic<uint64_t> total_draft_proposed_{0};
  std::atomic<uint64_t> total_draft_accepted_{0};
  uint64_t created_epoch_{0};

  std::mutex lifecycle_mu_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> fatal_fault_{false};
  std::atomic<bool> reclaim_idle_caches_{false};
  std::atomic<uint64_t> pressure_evictions_{0};
  std::thread scheduler_thread_;

  mutable std::mutex queue_mu_;
  std::condition_variable sched_cv_;
  std::deque<std::shared_ptr<LaneTask>> pending_queue_;

  std::vector<std::unique_ptr<SlotRuntime>> slots_;
  mutable std::mutex snapshot_mu_;
  std::vector<SlotSnapshot> snapshots_;

  std::vector<float> logits_scratch_;
  std::vector<float> masked_logits_scratch_;
  std::vector<float> row_fallback_scratch_;
  std::vector<int32_t> argmax_scratch_;
  std::vector<int32_t> carry_tok_scratch_;
  std::vector<float> carry_lp_scratch_;
  std::vector<kps::keel::VellumProposalEntry> single_proposal_q_{1};

  int32_t prefill_rr_cursor_{0};
  int32_t decode_steps_since_pure_prefill_{0};
  uint64_t lru_clock_{0};
  std::atomic<uint64_t> next_scope_id_{1};
  std::atomic<uint64_t> next_lease_gen_{1};
  std::atomic<uint64_t> next_local_req_id_{1};
  std::atomic<int32_t> next_task_id_{1};
};

}  // namespace kps::serve
