// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Native deterministic prompt renderer for Vellum (Inkling 2) wire protocol.
// Replaces Jinja template interpretation for vellum-mini-caller-identity.jinja
// with zero third-party template or JSON library dependencies.
#pragma once

#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/serve/rendered_prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve {

struct VellumContentPart {
  // Supported types: "" / "text" / "input_text", "image" / "input_image" / "image_url".
  // Audio types and unknown types are refused explicitly.
  std::string type;
  std::string text;
};

struct VellumToolCall {
  std::string id;
  std::string name;
  // Canonical JSON object string (e.g. "{\"path\":\"example.txt\"}").
  // Empty string defaults to "{}". Non-object JSON is refused.
  std::string arguments_json;
};

struct VellumMessage {
  std::string role;               // "system" | "developer" | "user" | "assistant" | "tool"
  std::string name;               // optional speaker/tool name
  std::string tool_call_id;       // for role == "tool"
  std::string reasoning_content;  // optional for role == "assistant"
  std::string content;            // used when has_string_content == true
  bool has_string_content{true};  // false when content is null or multipart array
  std::vector<VellumContentPart> content_parts;
  std::vector<VellumToolCall> tool_calls;
};

struct VellumToolSpec {
  std::string type{"function"};
  std::string name;
  std::string description;
  // Valid JSON object string for parameters schema (empty defaults to "{}").
  std::string parameters_json{"{}"};
};

struct VellumPromptOptions {
  std::string model_identity;
  // String effort ("none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max") or
  // empty to use numeric_reasoning_effort (default 0.9 when both absent).
  std::string reasoning_effort;
  std::optional<double> numeric_reasoning_effort;
};

struct VellumPromptInput {
  std::vector<VellumMessage> messages;
  std::vector<VellumToolSpec> tools;
  VellumPromptOptions options;
};

namespace detail {

inline constexpr std::string_view kTokMessageUser = "<|message_user|>";
inline constexpr std::string_view kTokMessageModel = "<|message_model|>";
inline constexpr std::string_view kTokMessageSystem = "<|message_system|>";
inline constexpr std::string_view kTokMessageTool = "<|message_tool|>";
inline constexpr std::string_view kTokContentText = "<|content_text|>";
inline constexpr std::string_view kTokContentImage = "<|content_image|>";
inline constexpr std::string_view kTokImagePlaceholder = "<|unused_200054|>";
inline constexpr std::string_view kTokContentThinking = "<|content_thinking|>";
inline constexpr std::string_view kTokContentXml = "<|content_xml|>";
inline constexpr std::string_view kTokInvokeToolJson = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kTokEndMessage = "<|end_message|>";
inline constexpr std::string_view kTokEndSampling = "<|content_model_end_sampling|>";

inline std::string_view trim_ascii_ws(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

inline std::string json_quote_utf8(std::string_view text) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[(c >> 4) & 0x0F]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

inline void validate_json_value(std::string_view raw) {
  kps::keel::NativeJsonObjectState syntax;
  std::string wrapped;
  wrapped.reserve(raw.size() + 8);
  wrapped += "{\"v\":";
  wrapped += raw;
  wrapped += '}';
  if (!syntax.advance(wrapped) || !syntax.accepting()) {
    throw std::invalid_argument("invalid JSON value in Vellum prompt input");
  }
}

inline std::vector<std::pair<std::string, std::string_view>> parse_json_object_ordered(std::string_view s) {
  using namespace kps::keel::native_json_wire;
  while (!s.empty() && space(s.front())) s.remove_prefix(1);
  while (!s.empty() && space(s.back())) s.remove_suffix(1);
  if (s.size() < 2 || s.front() != '{' || s.back() != '}') {
    throw std::invalid_argument("JSON object required");
  }
  std::vector<std::pair<std::string, std::string_view>> fields;
  std::size_t p = 1;
  while (true) {
    skip(s, p);
    if (p >= s.size() - 1) break;
    const auto begin = p;
    if (s[p] != '"') throw std::invalid_argument("JSON object key must be a string");
    bool escaped = false;
    ++p;
    for (; p < s.size(); ++p) {
      char c = s[p];
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        ++p;
        break;
      }
    }
    auto key = string(s.substr(begin, p - begin));
    skip(s, p);
    if (p >= s.size() || s[p++] != ':') throw std::invalid_argument("JSON field lacks colon");
    skip(s, p);
    const auto finish = end(s, p);
    const auto val = s.substr(p, finish - p);
    // Keep last occurrence on duplicate keys (matches Python/Jinja dict semantics)
    // while preserving insertion order for non-duplicates.
    bool updated = false;
    for (auto& kv : fields) {
      if (kv.first == key) {
        kv.second = val;
        updated = true;
        break;
      }
    }
    if (!updated) fields.emplace_back(std::move(key), val);
    p = finish;
    skip(s, p);
    if (p < s.size() && s[p] == ',') {
      ++p;
    } else {
      break;
    }
  }
  return fields;
}

inline void serialize_compact_json_impl(std::string_view raw, bool sort_keys, std::string& out, unsigned depth) {
  using namespace kps::keel::native_json_wire;
  if (depth >= 64) throw std::invalid_argument("JSON nesting depth exceeded");
  while (!raw.empty() && space(raw.front())) raw.remove_prefix(1);
  while (!raw.empty() && space(raw.back())) raw.remove_suffix(1);
  if (raw.empty()) throw std::invalid_argument("empty JSON value");

  const char lead = raw.front();
  if (lead == '{') {
    auto fields = parse_json_object_ordered(raw);
    if (sort_keys) {
      std::sort(fields.begin(), fields.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    out.push_back('{');
    for (std::size_t i = 0; i < fields.size(); ++i) {
      if (i != 0) out.push_back(',');
      out += json_quote_utf8(fields[i].first);
      out.push_back(':');
      serialize_compact_json_impl(fields[i].second, sort_keys, out, depth + 1);
    }
    out.push_back('}');
    return;
  }
  if (lead == '[') {
    const auto items = array(raw);
    out.push_back('[');
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (i != 0) out.push_back(',');
      serialize_compact_json_impl(items[i], sort_keys, out, depth + 1);
    }
    out.push_back(']');
    return;
  }
  if (lead == '"') {
    out += json_quote_utf8(string(raw));
    return;
  }
  // true, false, null, or JSON number — already validated by NativeJsonObjectState.
  out.append(raw.data(), raw.size());
}

inline std::string canonicalize_compact_json(std::string_view raw, bool sort_keys) {
  validate_json_value(raw);
  std::string out;
  out.reserve(raw.size());
  serialize_compact_json_impl(raw, sort_keys, out, 0);
  return out;
}

inline std::string_view role_token_for(std::string_view role) {
  if (role == "user") return kTokMessageUser;
  if (role == "assistant") return kTokMessageModel;
  if (role == "system" || role == "developer") return kTokMessageSystem;
  if (role == "tool") return kTokMessageTool;
  throw std::invalid_argument("Unknown message role: " + std::string(role));
}

inline std::string format_effort_number(double num) {
  if (!std::isfinite(num) || num < 0.0 || num > 0.99) {
    throw std::invalid_argument("reasoning_effort must be in [0.0, 0.99]");
  }
  if (num == 0.0) return "0";
  // Exact canonical spellings for the named map levels to match Jinja/Python float repr.
  if (num == 0.1) return "0.1";
  if (num == 0.2) return "0.2";
  if (num == 0.7) return "0.7";
  if (num == 0.9) return "0.9";
  if (num == 0.99) return "0.99";
  char buf[32];
  const int n = std::snprintf(buf, sizeof(buf), "%.15g", num);
  if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
    throw std::invalid_argument("failed to format reasoning_effort");
  }
  return std::string(buf, static_cast<std::size_t>(n));
}

inline std::string resolve_effort_text(const VellumPromptOptions& opts) {
  if (!opts.reasoning_effort.empty()) {
    const auto key = trim_ascii_ws(opts.reasoning_effort);
    if (key == "none") return "0";
    if (key == "minimal") return "0.1";
    if (key == "low") return "0.2";
    if (key == "medium") return "0.7";
    if (key == "high") return "0.9";
    if (key == "xhigh" || key == "max") return "0.99";
    throw std::invalid_argument("Unknown reasoning_effort: " + opts.reasoning_effort);
  }
  const double num = opts.numeric_reasoning_effort.value_or(0.9);
  return format_effort_number(num);
}

inline void append_thinking_effort(RenderedPrompt& out, const std::string& effort_text) {
  out.tmpl(kTokMessageSystem);
  out.tmpl(kTokContentText);
  out.tmpl("Thinking effort level: ");
  out.tmpl(effort_text);
  out.tmpl(kTokEndMessage);
}

}  // namespace detail

// Render a Vellum (Inkling 2) prompt byte-for-byte identically to
// vellum-mini-caller-identity.jinja without any Jinja runtime dependency.
inline RenderedPrompt render_vellum_prompt(const VellumPromptInput& input) {
  using namespace detail;

  const std::string effort_text = resolve_effort_text(input.options);
  RenderedPrompt out;

  // 1. Optional caller-supplied model identity system block.
  if (!input.options.model_identity.empty()) {
    out.tmpl(kTokMessageSystem);
    out.tmpl(kTokContentText);
    out.content(input.options.model_identity);
    out.tmpl(kTokEndMessage);
  }

  // 2. Optional sorted-key tool declarations block.
  if (!input.tools.empty()) {
    out.tmpl(kTokMessageSystem);
    out.tmpl("tool_declare");
    out.tmpl(kTokContentXml);
    out.tmpl("[");
    for (std::size_t i = 0; i < input.tools.size(); ++i) {
      const auto& tool = input.tools[i];
      if (tool.name.empty()) {
        throw std::invalid_argument("tool declaration name must not be empty");
      }
      const std::string_view params_raw =
          tool.parameters_json.empty() ? std::string_view("{}") : std::string_view(tool.parameters_json);
      const std::string params_canonical = canonicalize_compact_json(params_raw, /*sort_keys=*/true);
      if (params_canonical.empty() || params_canonical.front() != '{') {
        throw std::invalid_argument("tool parameters schema must be a JSON object");
      }
      const std::string_view type_str =
          tool.type.empty() ? std::string_view("function") : std::string_view(tool.type);
      if (i != 0) out.tmpl(",");
      // Keys in exact sorted order: description, name, parameters, type.
      out.tmpl("{\"description\":");
      out.content(json_quote_utf8(tool.description));
      out.tmpl(",\"name\":");
      out.content(json_quote_utf8(tool.name));
      out.tmpl(",\"parameters\":");
      out.content(params_canonical);
      out.tmpl(",\"type\":");
      out.content(json_quote_utf8(type_str));
      out.tmpl("}");
    }
    out.tmpl("]");
    out.tmpl(kTokEndMessage);
  }

  // 3. Conversation messages, injecting thinking effort before first non-system turn.
  bool effort_emitted = false;
  for (const auto& message : input.messages) {
    const std::string_view base_role_tok = role_token_for(message.role);
    if (!effort_emitted && message.role != "system" && message.role != "developer") {
      append_thinking_effort(out, effort_text);
      effort_emitted = true;
    }

    std::string speaker;
    if (message.role == "tool") {
      if (!message.name.empty()) {
        speaker += message.name;
      } else if (!message.tool_call_id.empty()) {
        for (const auto& prev : input.messages) {
          if (prev.role == "assistant" && !prev.tool_calls.empty()) {
            for (const auto& tc : prev.tool_calls) {
              if (!tc.id.empty() && tc.id == message.tool_call_id && !tc.name.empty()) {
                speaker += tc.name;
              }
            }
          }
        }
      }
    } else if (message.role == "assistant" && !message.name.empty()) {
      speaker += message.name;
    }
    const auto open = [&](std::string_view kind) { out.tmpl(base_role_tok).content(speaker).tmpl(kind); };

    // 3a. Assistant reasoning block.
    if (message.role == "assistant" && !message.reasoning_content.empty()) {
      open(kTokContentThinking);
      out.content(message.reasoning_content);
      out.tmpl(kTokEndMessage);
    }

    // 3b. Message content (string or multipart array).
    const bool suppress_empty_assistant_content =
        message.role == "assistant" && (!message.tool_calls.empty() || !message.reasoning_content.empty());
    if (message.has_string_content && (!message.content.empty() || !suppress_empty_assistant_content)) {
      open(kTokContentText);
      out.content(message.content);
      out.tmpl(kTokEndMessage);
    } else if (!message.content_parts.empty()) {
      for (const auto& part : message.content_parts) {
        if (part.type.empty() || part.type == "text" || part.type == "input_text") {
          open(kTokContentText);
          out.content(part.text);
          out.tmpl(kTokEndMessage);
        } else if (part.type == "image" || part.type == "input_image" || part.type == "image_url") {
          if (message.role != "user" && message.role != "tool") {
            throw std::invalid_argument("Image content is only supported for user and tool messages");
          }
          open(kTokContentImage);
          out.tmpl(kTokImagePlaceholder);
          out.tmpl(kTokEndMessage);
        } else if (part.type == "audio" || part.type == "input_audio" || part.type == "audio_url") {
          throw std::invalid_argument("Inkling 2 does not accept audio input");
        } else {
          throw std::invalid_argument("Unsupported content part type: " + part.type);
        }
      }
    }

    // 3c. Assistant tool calls (top-level args keys sorted case-sensitively;
    // nested object values keep their wire key order).
    if (message.role == "assistant" && !message.tool_calls.empty()) {
      for (const auto& tc : message.tool_calls) {
        if (tc.name.empty()) {
          throw std::invalid_argument("tool call function name must be a non-empty string");
        }
        if (!message.name.empty() && message.name != tc.name) {
          throw std::invalid_argument("assistant name " + message.name +
                                      " does not match its tool call " + tc.name);
        }
        const std::string_view args_raw =
            tc.arguments_json.empty() ? std::string_view("{}") : std::string_view(tc.arguments_json);
        validate_json_value(args_raw);
        auto trimmed_args = trim_ascii_ws(args_raw);
        if (trimmed_args.empty() || trimmed_args.front() != '{') {
          throw std::invalid_argument("tool call arguments must be a JSON object");
        }
        auto arg_fields = parse_json_object_ordered(trimmed_args);
        std::sort(arg_fields.begin(), arg_fields.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::string args;
        for (std::size_t i = 0; i < arg_fields.size(); ++i) {
          if (i != 0) args.push_back(',');
          args += json_quote_utf8(arg_fields[i].first);
          args.push_back(':');
          serialize_compact_json_impl(arg_fields[i].second, /*sort_keys=*/false, args, 0);
        }
        out.tmpl(kTokMessageModel).content(tc.name).tmpl(kTokInvokeToolJson);
        out.tmpl("{\"name\":").content(json_quote_utf8(tc.name)).tmpl(",\"args\":{");
        out.content(args);
        out.tmpl("}}").tmpl(kTokEndMessage);
      }
    }

    // 3d. End-of-sampling marker terminates every assistant turn in history.
    if (message.role == "assistant") {
      out.tmpl(kTokEndSampling);
    }
  }

  // 4. Emit thinking effort at tail if no non-system message appeared.
  if (!effort_emitted) {
    append_thinking_effort(out, effort_text);
  }

  return out;
}

// Parse OpenAI-compatible JSON arrays for messages and tools directly without
// third-party JSON dependencies, then render the Vellum prompt.
inline VellumPromptInput parse_vellum_oaicompat_input(std::string_view messages_json,
                                                      std::string_view tools_json,
                                                      VellumPromptOptions options = {}) {
  using namespace kps::keel::native_json_wire;
  using namespace detail;

  VellumPromptInput out;
  out.options = std::move(options);

  if (!messages_json.empty()) {
    validate_json_value(messages_json);
    const auto trimmed = trim_ascii_ws(messages_json);
    const auto msg_views = array(trimmed);
    out.messages.reserve(msg_views.size());
    for (const auto mv : msg_views) {
      const auto fields = object(mv);
      if (!fields.count("role")) throw std::invalid_argument("message missing role");
      VellumMessage m;
      m.role = string(fields.at("role"));
      if (fields.count("name") && fields.at("name") != "null") {
        m.name = string(fields.at("name"));
      }
      if (fields.count("tool_call_id") && fields.at("tool_call_id") != "null") {
        m.tool_call_id = string(fields.at("tool_call_id"));
      }
      if (fields.count("reasoning_content") && fields.at("reasoning_content") != "null") {
        m.reasoning_content = string(fields.at("reasoning_content"));
      }
      if (!fields.count("content") || fields.at("content") == "null") {
        m.has_string_content = false;
      } else {
        const auto cv = trim_ascii_ws(fields.at("content"));
        if (!cv.empty() && cv.front() == '"') {
          m.has_string_content = true;
          m.content = string(cv);
        } else if (!cv.empty() && cv.front() == '[') {
          m.has_string_content = false;
          for (const auto pv : array(cv)) {
            const auto ptrim = trim_ascii_ws(pv);
            VellumContentPart part;
            if (!ptrim.empty() && ptrim.front() == '"') {
              part.type = "text";
              part.text = string(ptrim);
            } else {
              const auto pf = object(ptrim);
              if (pf.count("type") && pf.at("type") != "null") part.type = string(pf.at("type"));
              if (pf.count("text") && pf.at("text") != "null") part.text = string(pf.at("text"));
            }
            m.content_parts.push_back(std::move(part));
          }
        } else {
          throw std::invalid_argument("unsupported message content JSON shape");
        }
      }
      if (fields.count("tool_calls") && fields.at("tool_calls") != "null") {
        const auto tc_views = array(trim_ascii_ws(fields.at("tool_calls")));
        m.tool_calls.reserve(tc_views.size());
        for (const auto tcv : tc_views) {
          const auto tcf = object(tcv);
          if (!tcf.count("function")) throw std::invalid_argument("tool_call missing function");
          const auto fn = object(tcf.at("function"));
          if (!fn.count("name")) throw std::invalid_argument("tool_call function missing name");
          VellumToolCall tc;
          if (tcf.count("id") && tcf.at("id") != "null") tc.id = string(tcf.at("id"));
          tc.name = string(fn.at("name"));
          if (fn.count("arguments") && fn.at("arguments") != "null") {
            const auto av = trim_ascii_ws(fn.at("arguments"));
            if (!av.empty() && av.front() == '"') {
              // OpenAI wire format encodes arguments as a JSON string containing an object.
              tc.arguments_json = string(av);
            } else if (!av.empty() && av.front() == '{') {
              tc.arguments_json.assign(av.data(), av.size());
            } else {
              throw std::invalid_argument("tool_call arguments must be a JSON string or object");
            }
          } else {
            tc.arguments_json = "{}";
          }
          m.tool_calls.push_back(std::move(tc));
        }
      }
      out.messages.push_back(std::move(m));
    }
  }

  if (!tools_json.empty()) {
    validate_json_value(tools_json);
    const auto trimmed = trim_ascii_ws(tools_json);
    const auto tool_views = array(trimmed);
    out.tools.reserve(tool_views.size());
    for (const auto tv : tool_views) {
      const auto tf = object(tv);
      VellumToolSpec spec;
      spec.type = (tf.count("type") && tf.at("type") != "null") ? string(tf.at("type")) : "function";
      const auto fn = tf.count("function") ? object(tf.at("function")) : tf;
      if (!fn.count("name")) throw std::invalid_argument("tool declaration missing name");
      spec.name = string(fn.at("name"));
      if (fn.count("description") && fn.at("description") != "null") {
        spec.description = string(fn.at("description"));
      }
      if (fn.count("parameters") && fn.at("parameters") != "null") {
        const auto pv = trim_ascii_ws(fn.at("parameters"));
        spec.parameters_json.assign(pv.data(), pv.size());
      } else {
        spec.parameters_json = "{}";
      }
      out.tools.push_back(std::move(spec));
    }
  }

  return out;
}

inline RenderedPrompt render_vellum_oaicompat_prompt(std::string_view messages_json,
                                                     std::string_view tools_json,
                                                     VellumPromptOptions options = {}) {
  return render_vellum_prompt(parse_vellum_oaicompat_input(messages_json, tools_json, std::move(options)));
}

}  // namespace kps::serve
