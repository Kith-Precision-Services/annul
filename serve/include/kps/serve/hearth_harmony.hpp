// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Harmony protocol layer for Hearth (gpt-oss-120b):
//   - Full OpenAI /v1/chat/completions JSON request parser
//   - Harmony TypeScript tool declaration renderer & token prompt encoder
//   - O(N) incremental streaming Harmony parser (analysis, commentary tool calls
//     in both header orders, final) with UTF-8 boundary buffering and zero
//     control-token leakage.
//
// Zero third-party JSON/template dependencies.

#pragma once

#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::serve {

namespace hearth_json {

inline std::string_view trim_ws(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

inline std::string escape(std::string_view text) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(text.size() + 8);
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
          out.push_back(kHex[(c >> 4) & 0x0Fu]);
          out.push_back(kHex[c & 0x0Fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline std::string quote(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 10);
  out.push_back('"');
  out += escape(text);
  out.push_back('"');
  return out;
}

inline bool validate_json_object(std::string_view raw) {
  kps::keel::NativeJsonObjectState syntax;
  return syntax.advance(raw) && syntax.accepting();
}

inline bool validate_json_value(std::string_view raw) {
  std::string wrapped;
  wrapped.reserve(raw.size() + 8);
  wrapped += "{\"v\":";
  wrapped += raw;
  wrapped += '}';
  return validate_json_object(wrapped);
}

inline bool parse_bool(std::string_view raw, const char* name) {
  raw = trim_ws(raw);
  if (raw == "true") return true;
  if (raw == "false") return false;
  throw std::invalid_argument(std::string("field '") + name + "' must be a boolean");
}

inline int64_t parse_int64(std::string_view raw, const char* name) {
  raw = trim_ws(raw);
  if (raw.empty() || raw.front() == '"') {
    throw std::invalid_argument(std::string("field '") + name + "' must be an integer");
  }
  int64_t v = 0;
  auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), v);
  if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
    throw std::invalid_argument(std::string("field '") + name + "' must be a valid integer");
  }
  return v;
}

inline double parse_number(std::string_view raw, const char* name) {
  return kps::keel::native_json_wire::number(trim_ws(raw), name);
}

inline std::string parse_string(std::string_view raw, const char* name) {
  raw = trim_ws(raw);
  if (raw.size() < 2 || raw.front() != '"' || raw.back() != '"') {
    throw std::invalid_argument(std::string("field '") + name + "' must be a string");
  }
  return kps::keel::native_json_wire::string(raw);
}

inline std::vector<std::pair<std::string, std::string_view>> parse_object_ordered(std::string_view s) {
  using namespace kps::keel::native_json_wire;
  s = trim_ws(s);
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
      const char c = s[p];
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
    bool replaced = false;
    for (auto& kv : fields) {
      if (kv.first == key) {
        kv.second = val;
        replaced = true;
        break;
      }
    }
    if (!replaced) fields.emplace_back(std::move(key), val);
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

}  // namespace hearth_json

// ---------------------------------------------------------------------------
// OpenAI /v1/chat/completions Request Model for Hearth
// ---------------------------------------------------------------------------

struct HearthToolCall {
  std::string id;
  std::string name;
  std::string arguments_json{"{}"};
};

struct HearthChatMessage {
  std::string role;               // system | developer | user | assistant | tool
  std::string content;
  std::string reasoning_content;  // optional assistant analysis text
  std::string name;               // optional speaker/tool name
  std::string tool_call_id;       // for role == "tool"
  std::vector<HearthToolCall> tool_calls;
};

struct HearthToolSpec {
  std::string name;
  std::string description;
  std::string parameters_json{"{}"};
};

enum class HearthToolChoiceMode { Auto, None, Required, Named };

struct HearthToolChoice {
  HearthToolChoiceMode mode{HearthToolChoiceMode::Auto};
  std::string named_function;
};

struct HearthChatCompletionRequest {
  std::string model;
  std::vector<HearthChatMessage> messages;
  std::vector<HearthToolSpec> tools;
  HearthToolChoice tool_choice{};

  bool stream{false};
  bool stream_include_usage{false};
  int32_t max_tokens{0};  // 0 => unset (server default)

  float temperature{0.0f};
  bool temperature_specified{false};
  float top_p{1.0f};
  int32_t top_k{0};
  float min_p{0.0f};
  uint64_t seed{0};
  bool seeded{false};
  std::vector<std::string> stop;

  std::string reasoning_effort{"medium"};  // low | medium | high
  std::string model_identity;              // optional chat_template_kwargs.model_identity override
  int32_t reasoning_budget_tokens{-1};     // < 0 disables ceiling

  bool cache_prompt{true};
  int32_t cache_ttl_s{0};  // how long what is kept of it may stay idle; 0: as long as the serve allows
  int32_t id_slot{-1};     // -1 => automatic slot selection
  bool ignore_eos{false};
  std::string scope_key;   // optional owner scope key for prefix fencing
  std::string lora_adapter;  // optional dynamic LoRA adapter selector ("off" / "none" / <name>)

  bool ok{false};
  std::string error;
};

namespace hearth_detail {

inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

inline std::string normalize_reasoning_effort(std::string_view raw) {
  const std::string low = ascii_lower(hearth_json::trim_ws(raw));
  if (low.empty()) return "medium";
  if (low == "low" || low == "medium" || low == "high") return low;
  throw std::invalid_argument("reasoning_effort must be one of 'low', 'medium', 'high'");
}

inline std::string parse_message_content(std::string_view raw, bool allow_biweave_media = false) {
  using namespace kps::keel::native_json_wire;
  raw = hearth_json::trim_ws(raw);
  if (raw.empty() || raw == "null") return {};
  if (raw.front() == '"') return string(raw);
  if (raw.front() == '[') {
    std::string joined;
    for (const auto part_raw : array(raw)) {
      const auto pt = hearth_json::trim_ws(part_raw);
      if (pt.empty() || pt == "null") continue;
      if (pt.front() == '"') {
        joined += string(pt);
        continue;
      }
      const auto pf = object(pt);
      std::string type = "text";
      if (pf.count("type") && hearth_json::trim_ws(pf.at("type")) != "null") {
        type = hearth_json::parse_string(pf.at("type"), "content[].type");
      }
      if (type == "text" || type == "input_text" || type == "output_text") {
        if (pf.count("text") && hearth_json::trim_ws(pf.at("text")) != "null") {
          joined += hearth_json::parse_string(pf.at("text"), "content[].text");
        }
      } else if (allow_biweave_media &&
                 (type == "image_url" || type == "input_image" || type == "image" ||
                  type == "input_audio" || type == "audio")) {
        // Validated and rewritten with sentinel + grounded headers by parse_hearth_biweave_media().
        continue;
      } else {
        throw std::invalid_argument("unsupported message content part type: " + type);
      }
    }
    return joined;
  }
  throw std::invalid_argument("message content must be a string, array, or null");
}

// Convert a JSON Schema fragment into a Harmony TypeScript type string.
inline std::string json_schema_to_ts_type(std::string_view schema_raw, unsigned depth = 0) {
  using namespace kps::keel::native_json_wire;
  if (depth > 16) return "any";
  schema_raw = hearth_json::trim_ws(schema_raw);
  if (schema_raw.empty() || schema_raw.front() != '{') return "any";

  const auto fields = hearth_json::parse_object_ordered(schema_raw);
  auto find_field = [&](std::string_view k) -> std::optional<std::string_view> {
    for (const auto& kv : fields) {
      if (kv.first == k) return hearth_json::trim_ws(kv.second);
    }
    return std::nullopt;
  };

  // Enum values -> union of literals.
  if (const auto en = find_field("enum")) {
    if (!en->empty() && en->front() == '[') {
      const auto items = array(*en);
      if (!items.empty()) {
        std::string out;
        for (std::size_t i = 0; i < items.size(); ++i) {
          if (i != 0) out += " | ";
          const auto it = hearth_json::trim_ws(items[i]);
          out.append(it.data(), it.size());
        }
        return out;
      }
    }
  }

  // anyOf / oneOf -> union of branch types.
  for (const char* comb : {"anyOf", "oneOf"}) {
    if (const auto union_raw = find_field(comb)) {
      if (!union_raw->empty() && union_raw->front() == '[') {
        const auto branches = array(*union_raw);
        if (!branches.empty()) {
          std::string out;
          for (std::size_t i = 0; i < branches.size(); ++i) {
            if (i != 0) out += " | ";
            out += json_schema_to_ts_type(branches[i], depth + 1);
          }
          return out;
        }
      }
    }
  }

  std::string type_name;
  bool nullable = false;
  if (const auto t = find_field("type")) {
    if (!t->empty() && t->front() == '"') {
      type_name = string(*t);
    } else if (!t->empty() && t->front() == '[') {
      std::vector<std::string> parts;
      for (const auto tv : array(*t)) {
        const auto s = string(hearth_json::trim_ws(tv));
        if (s == "null") {
          nullable = true;
        } else {
          parts.push_back(s);
        }
      }
      if (parts.size() == 1) {
        type_name = parts.front();
      } else if (parts.size() > 1) {
        std::string out;
        for (std::size_t i = 0; i < parts.size(); ++i) {
          if (i != 0) out += " | ";
          if (parts[i] == "integer") out += "number";
          else if (parts[i] == "object") out += "Record<string, any>";
          else if (parts[i] == "array") out += "any[]";
          else out += parts[i];
        }
        if (nullable) out += " | null";
        return out;
      }
    }
  }
  if (const auto nb = find_field("nullable")) {
    if (*nb == "true") nullable = true;
  }

  auto wrap_nullable = [&](std::string base) {
    if (nullable && base.find("null") == std::string::npos) base += " | null";
    return base;
  };

  if (type_name == "string") return wrap_nullable("string");
  if (type_name == "number" || type_name == "integer") return wrap_nullable("number");
  if (type_name == "boolean") return wrap_nullable("boolean");
  if (type_name == "null") return "null";
  if (type_name == "array") {
    std::string elem = "any";
    if (const auto items = find_field("items")) {
      elem = json_schema_to_ts_type(*items, depth + 1);
      if (elem.find(" | ") != std::string::npos) elem = "(" + elem + ")";
    }
    return wrap_nullable(elem + "[]");
  }
  if (type_name == "object" || find_field("properties").has_value()) {
    const auto props_opt = find_field("properties");
    if (!props_opt || props_opt->empty() || props_opt->front() != '{') {
      return wrap_nullable("object");
    }
    std::unordered_set<std::string> req_set;
    if (const auto req_opt = find_field("required")) {
      if (!req_opt->empty() && req_opt->front() == '[') {
        for (const auto rv : array(*req_opt)) {
          const auto rvt = hearth_json::trim_ws(rv);
          if (!rvt.empty() && rvt.front() == '"') req_set.insert(string(rvt));
        }
      }
    }
    const auto prop_entries = hearth_json::parse_object_ordered(*props_opt);
    if (prop_entries.empty()) return wrap_nullable("{}");

    std::string out = "{\n";
    for (const auto& [pname, pschema] : prop_entries) {
      const auto ps_trim = hearth_json::trim_ws(pschema);
      if (!ps_trim.empty() && ps_trim.front() == '{') {
        const auto pf = hearth_json::parse_object_ordered(ps_trim);
        for (const auto& [fk, fv] : pf) {
          if (fk == "description") {
            const auto dtrim = hearth_json::trim_ws(fv);
            if (!dtrim.empty() && dtrim.front() == '"') {
              const std::string desc = string(dtrim);
              if (!desc.empty()) {
                // Prefix each line of description with //
                std::size_t pos = 0;
                while (pos <= desc.size()) {
                  const auto nl = desc.find('\n', pos);
                  const auto line = (nl == std::string::npos) ? desc.substr(pos) : desc.substr(pos, nl - pos);
                  out += "// " + line + "\n";
                  if (nl == std::string::npos) break;
                  pos = nl + 1;
                }
              }
            }
          }
        }
      }
      out += pname;
      if (!req_set.count(pname)) out += "?";
      out += ": ";
      out += json_schema_to_ts_type(ps_trim, depth + 1);
      out += ",\n";
    }
    out += "}";
    return wrap_nullable(std::move(out));
  }
  return wrap_nullable("any");
}

inline std::string resolve_tool_name_for_message(const std::vector<HearthChatMessage>& messages,
                                                 const HearthChatMessage& tool_msg) {
  if (!tool_msg.name.empty()) return tool_msg.name;
  if (!tool_msg.tool_call_id.empty()) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
      if (it->role != "assistant") continue;
      for (const auto& tc : it->tool_calls) {
        if (!tc.id.empty() && tc.id == tool_msg.tool_call_id && !tc.name.empty()) {
          return tc.name;
        }
      }
    }
  }
  return {};
}

}  // namespace hearth_detail

// Parse an OpenAI /v1/chat/completions JSON body into HearthChatCompletionRequest.
inline HearthChatCompletionRequest parse_hearth_chat_request(
    std::string_view json_body,
    bool allow_biweave_media = false) {
  using namespace kps::keel::native_json_wire;
  using namespace hearth_json;

  HearthChatCompletionRequest req;
  try {
    const auto trimmed = trim_ws(json_body);
    if (!validate_json_object(trimmed)) {
      req.error = "request body must be a valid JSON object";
      return req;
    }
    const auto fields = object(trimmed);

    if (fields.count("model") && trim_ws(fields.at("model")) != "null") {
      req.model = parse_string(fields.at("model"), "model");
    }

    if (!fields.count("messages")) {
      req.error = "missing required 'messages' array";
      return req;
    }
    const auto msg_raw = trim_ws(fields.at("messages"));
    if (msg_raw.empty() || msg_raw.front() != '[') {
      req.error = "'messages' must be a JSON array";
      return req;
    }
    const auto msg_views = array(msg_raw);
    if (msg_views.empty()) {
      req.error = "'messages' array must not be empty";
      return req;
    }
    req.messages.reserve(msg_views.size());
    for (const auto mv : msg_views) {
      const auto mf = object(mv);
      if (!mf.count("role")) throw std::invalid_argument("message missing 'role'");
      HearthChatMessage m;
      m.role = parse_string(mf.at("role"), "messages[].role");
      if (m.role != "system" && m.role != "developer" && m.role != "user" &&
          m.role != "assistant" && m.role != "tool") {
        throw std::invalid_argument("unsupported message role: " + m.role);
      }
      if (mf.count("content")) {
        m.content = hearth_detail::parse_message_content(mf.at("content"), allow_biweave_media);
      }
      if (mf.count("reasoning_content") && trim_ws(mf.at("reasoning_content")) != "null") {
        m.reasoning_content = parse_string(mf.at("reasoning_content"), "messages[].reasoning_content");
      } else if (mf.count("reasoning") && trim_ws(mf.at("reasoning")) != "null") {
        const auto rv = trim_ws(mf.at("reasoning"));
        if (!rv.empty() && rv.front() == '"') {
          m.reasoning_content = string(rv);
        }
      }
      if (mf.count("name") && trim_ws(mf.at("name")) != "null") {
        m.name = parse_string(mf.at("name"), "messages[].name");
      }
      if (mf.count("tool_call_id") && trim_ws(mf.at("tool_call_id")) != "null") {
        m.tool_call_id = parse_string(mf.at("tool_call_id"), "messages[].tool_call_id");
      }
      if (mf.count("tool_calls") && trim_ws(mf.at("tool_calls")) != "null") {
        const auto tc_arr = array(trim_ws(mf.at("tool_calls")));
        m.tool_calls.reserve(tc_arr.size());
        for (const auto tcv : tc_arr) {
          const auto tcf = object(tcv);
          if (!tcf.count("function")) throw std::invalid_argument("tool_call missing 'function'");
          const auto fn = object(tcf.at("function"));
          if (!fn.count("name")) throw std::invalid_argument("tool_call.function missing 'name'");
          HearthToolCall tc;
          if (tcf.count("id") && trim_ws(tcf.at("id")) != "null") {
            tc.id = parse_string(tcf.at("id"), "tool_calls[].id");
          }
          tc.name = parse_string(fn.at("name"), "tool_calls[].function.name");
          if (tc.name.empty()) throw std::invalid_argument("tool_call function name must not be empty");
          if (fn.count("arguments") && trim_ws(fn.at("arguments")) != "null") {
            const auto av = trim_ws(fn.at("arguments"));
            if (!av.empty() && av.front() == '"') {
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
      req.messages.push_back(std::move(m));
    }

    // Optional tools array.
    if (fields.count("tools") && trim_ws(fields.at("tools")) != "null") {
      const auto t_arr = array(trim_ws(fields.at("tools")));
      req.tools.reserve(t_arr.size());
      for (const auto tv : t_arr) {
        const auto tf = object(tv);
        const auto fn = tf.count("function") ? object(tf.at("function")) : tf;
        if (!fn.count("name")) throw std::invalid_argument("tool declaration missing 'name'");
        HearthToolSpec spec;
        spec.name = parse_string(fn.at("name"), "tools[].function.name");
        if (spec.name.empty()) throw std::invalid_argument("tool name must not be empty");
        if (fn.count("description") && trim_ws(fn.at("description")) != "null") {
          spec.description = parse_string(fn.at("description"), "tools[].function.description");
        }
        if (fn.count("parameters") && trim_ws(fn.at("parameters")) != "null") {
          const auto pv = trim_ws(fn.at("parameters"));
          if (pv.empty() || pv.front() != '{') {
            throw std::invalid_argument("tool parameters must be a JSON object");
          }
          spec.parameters_json.assign(pv.data(), pv.size());
        } else {
          spec.parameters_json = "{}";
        }
        req.tools.push_back(std::move(spec));
      }
    }

    // Optional tool_choice: "auto" | "none" | "required" | {"type":"function","function":{"name":"..."}}
    if (fields.count("tool_choice") && trim_ws(fields.at("tool_choice")) != "null") {
      const auto tcv = trim_ws(fields.at("tool_choice"));
      if (!tcv.empty() && tcv.front() == '"') {
        const std::string mode = hearth_detail::ascii_lower(string(tcv));
        if (mode == "auto") req.tool_choice.mode = HearthToolChoiceMode::Auto;
        else if (mode == "none") req.tool_choice.mode = HearthToolChoiceMode::None;
        else if (mode == "required") req.tool_choice.mode = HearthToolChoiceMode::Required;
        else throw std::invalid_argument("unsupported tool_choice: " + mode);
      } else if (!tcv.empty() && tcv.front() == '{') {
        const auto tco = object(tcv);
        if (!tco.count("function")) throw std::invalid_argument("named tool_choice missing 'function'");
        const auto fn = object(tco.at("function"));
        if (!fn.count("name")) throw std::invalid_argument("named tool_choice.function missing 'name'");
        req.tool_choice.mode = HearthToolChoiceMode::Named;
        req.tool_choice.named_function = parse_string(fn.at("name"), "tool_choice.function.name");
        if (req.tool_choice.named_function.empty()) {
          throw std::invalid_argument("named tool_choice function name must not be empty");
        }
      } else {
        throw std::invalid_argument("invalid tool_choice shape");
      }
    }

    if (fields.count("stream") && trim_ws(fields.at("stream")) != "null") {
      req.stream = parse_bool(fields.at("stream"), "stream");
    }
    if (fields.count("stream_options") && trim_ws(fields.at("stream_options")) != "null") {
      const auto so = object(fields.at("stream_options"));
      if (so.count("include_usage") && trim_ws(so.at("include_usage")) != "null") {
        req.stream_include_usage = parse_bool(so.at("include_usage"), "stream_options.include_usage");
      }
    }

    // max_tokens / max_completion_tokens
    if (fields.count("max_tokens") && trim_ws(fields.at("max_tokens")) != "null") {
      const int64_t v = parse_int64(fields.at("max_tokens"), "max_tokens");
      if (v <= 0 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("max_tokens must be a positive 32-bit integer");
      }
      req.max_tokens = static_cast<int32_t>(v);
    }
    if (fields.count("max_completion_tokens") && trim_ws(fields.at("max_completion_tokens")) != "null") {
      const int64_t v = parse_int64(fields.at("max_completion_tokens"), "max_completion_tokens");
      if (v <= 0 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("max_completion_tokens must be a positive 32-bit integer");
      }
      req.max_tokens = static_cast<int32_t>(v);
    }

    if (fields.count("temperature") && trim_ws(fields.at("temperature")) != "null") {
      const double v = parse_number(fields.at("temperature"), "temperature");
      if (v < 0.0 || v > 100.0) throw std::invalid_argument("temperature out of range [0, 100]");
      req.temperature = static_cast<float>(v);
      req.temperature_specified = true;
    }
    if (fields.count("top_p") && trim_ws(fields.at("top_p")) != "null") {
      const double v = parse_number(fields.at("top_p"), "top_p");
      if (v <= 0.0 || v > 1.0) throw std::invalid_argument("top_p must be in (0, 1]");
      req.top_p = static_cast<float>(v);
    }
    if (fields.count("top_k") && trim_ws(fields.at("top_k")) != "null") {
      const int64_t v = parse_int64(fields.at("top_k"), "top_k");
      if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("top_k must be >= 0");
      }
      req.top_k = static_cast<int32_t>(v);
    }
    if (fields.count("min_p") && trim_ws(fields.at("min_p")) != "null") {
      const double v = parse_number(fields.at("min_p"), "min_p");
      if (v < 0.0 || v > 1.0) throw std::invalid_argument("min_p must be in [0, 1]");
      req.min_p = static_cast<float>(v);
    }
    if (fields.count("seed") && trim_ws(fields.at("seed")) != "null") {
      const int64_t v = parse_int64(fields.at("seed"), "seed");
      req.seed = static_cast<uint64_t>(v);
      req.seeded = true;
    }

    if (fields.count("stop") && trim_ws(fields.at("stop")) != "null") {
      const auto sv = trim_ws(fields.at("stop"));
      if (!sv.empty() && sv.front() == '"') {
        std::string s = string(sv);
        if (!s.empty()) req.stop.push_back(std::move(s));
      } else if (!sv.empty() && sv.front() == '[') {
        for (const auto item : array(sv)) {
          std::string s = parse_string(item, "stop[]");
          if (!s.empty()) req.stop.push_back(std::move(s));
        }
      } else {
        throw std::invalid_argument("stop must be a string or array of strings");
      }
    }

    bool has_explicit_effort = false;
    if (fields.count("reasoning_effort") && trim_ws(fields.at("reasoning_effort")) != "null") {
      req.reasoning_effort =
          hearth_detail::normalize_reasoning_effort(parse_string(fields.at("reasoning_effort"), "reasoning_effort"));
      has_explicit_effort = true;
    } else if (fields.count("reasoning") && trim_ws(fields.at("reasoning")) != "null") {
      const auto rv = trim_ws(fields.at("reasoning"));
      if (!rv.empty() && rv.front() == '{') {
        const auto ro = object(rv);
        if (ro.count("effort") && trim_ws(ro.at("effort")) != "null") {
          req.reasoning_effort =
              hearth_detail::normalize_reasoning_effort(parse_string(ro.at("effort"), "reasoning.effort"));
          has_explicit_effort = true;
        }
      }
    }
    if (fields.count("chat_template_kwargs") && trim_ws(fields.at("chat_template_kwargs")) != "null") {
      const auto cv = trim_ws(fields.at("chat_template_kwargs"));
      if (!cv.empty() && cv.front() == '{') {
        const auto co = object(cv);
        if (!has_explicit_effort && co.count("reasoning_effort") && trim_ws(co.at("reasoning_effort")) != "null") {
          req.reasoning_effort = hearth_detail::normalize_reasoning_effort(
              parse_string(co.at("reasoning_effort"), "chat_template_kwargs.reasoning_effort"));
        }
        if (co.count("model_identity") && trim_ws(co.at("model_identity")) != "null") {
          req.model_identity = parse_string(co.at("model_identity"), "chat_template_kwargs.model_identity");
        }
      }
    }

    if (fields.count("reasoning_budget_tokens") && trim_ws(fields.at("reasoning_budget_tokens")) != "null") {
      const int64_t v = parse_int64(fields.at("reasoning_budget_tokens"), "reasoning_budget_tokens");
      if (v < -1 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("reasoning_budget_tokens out of range");
      }
      req.reasoning_budget_tokens = static_cast<int32_t>(v);
    } else if (fields.count("reasoning_budget") && trim_ws(fields.at("reasoning_budget")) != "null") {
      const int64_t v = parse_int64(fields.at("reasoning_budget"), "reasoning_budget");
      if (v < -1 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("reasoning_budget out of range");
      }
      req.reasoning_budget_tokens = static_cast<int32_t>(v);
    }

    if (fields.count("cache_prompt") && trim_ws(fields.at("cache_prompt")) != "null") {
      req.cache_prompt = parse_bool(fields.at("cache_prompt"), "cache_prompt");
    }
    if (fields.count("cache_ttl_s") && trim_ws(fields.at("cache_ttl_s")) != "null") {
      const int64_t v = parse_int64(fields.at("cache_ttl_s"), "cache_ttl_s");
      if (v < 1) throw std::invalid_argument("cache_ttl_s must be a whole number of seconds, 1 or more");
      req.cache_ttl_s = static_cast<int32_t>(std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));
    }
    if (fields.count("id_slot") && trim_ws(fields.at("id_slot")) != "null") {
      const int64_t v = parse_int64(fields.at("id_slot"), "id_slot");
      if (v < -1 || v > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("id_slot out of range");
      }
      req.id_slot = static_cast<int32_t>(v);
    }
    if (fields.count("ignore_eos") && trim_ws(fields.at("ignore_eos")) != "null") {
      req.ignore_eos = parse_bool(fields.at("ignore_eos"), "ignore_eos");
    }
    if (fields.count("user") && trim_ws(fields.at("user")) != "null") {
      req.scope_key = parse_string(fields.at("user"), "user");
    }
    if (fields.count("lora_adapter") && trim_ws(fields.at("lora_adapter")) != "null") {
      req.lora_adapter = parse_string(fields.at("lora_adapter"), "lora_adapter");
    }

    req.ok = true;
    return req;
  } catch (const std::exception& ex) {
    req.ok = false;
    req.error = ex.what();
    return req;
  }
}

// ---------------------------------------------------------------------------
// Harmony TypeScript Tools Block & Full Prompt Encoder
// ---------------------------------------------------------------------------

inline std::string render_harmony_tools_typescript(const std::vector<HearthToolSpec>& tools) {
  if (tools.empty()) return {};
  std::string out;
  out.reserve(tools.size() * 192);
  out += "# Tools\n\n## functions\n\nnamespace functions {\n\n";
  for (const auto& tool : tools) {
    if (!tool.description.empty()) {
      std::size_t pos = 0;
      while (pos <= tool.description.size()) {
        const auto nl = tool.description.find('\n', pos);
        const auto line =
            (nl == std::string::npos) ? tool.description.substr(pos) : tool.description.substr(pos, nl - pos);
        out += "// " + line + "\n";
        if (nl == std::string::npos) break;
        pos = nl + 1;
      }
    }
    const std::string_view praw =
        tool.parameters_json.empty() ? std::string_view("{}") : hearth_json::trim_ws(tool.parameters_json);
    const std::string param_ts = hearth_detail::json_schema_to_ts_type(praw, 0);
    if (param_ts == "object" || param_ts == "any" || param_ts == "{}") {
      out += "type " + tool.name + " = () => any;\n\n";
    } else {
      out += "type " + tool.name + " = (_: " + param_ts + ") => any;\n\n";
    }
  }
  out += "} // namespace functions";
  return out;
}

struct HearthRenderedSegment {
  bool is_special{false};
  std::string text;
};

// Fixed-point sanitizer stripping untrusted Harmony control tokens and Biweave media
// delimiters from untrusted user/tool content (immune to nested smuggling like `<|<|start|>start|>`).
inline std::string sanitize_harmony_biweave_text(std::string_view input) {
  static constexpr std::string_view kForbidden[] = {
      "<|start|>",       "<|end|>",         "<|message|>",     "<|channel|>", "<|call|>",
      "<|return|>",      "<|constrain|>",   "<|boi|>",         "<|eoi|>",     "<|patch|>",
      "<|boa|>",         "<|eoa|>",         "<|image|>",       "<|video|>",   "<|audio|>",
      "<|image_start|>", "<|image_end|>",   "<|video_start|>", "<|video_end|>",
      "<|audio_start|>", "<|audio_end|>",
  };
  std::string out(input);
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view tok : kForbidden) {
      std::size_t pos = 0;
      while ((pos = out.find(tok, pos)) != std::string::npos) {
        out.erase(pos, tok.size());
        changed = true;
      }
    }
  }
  return out;
}

// Build structured Harmony prompt segments (special control tokens separated
// from user/payload text so payload text can never spoof control tokens).
inline std::vector<HearthRenderedSegment> build_hearth_harmony_segments(
    const HearthChatCompletionRequest& req,
    std::string_view current_date = "2026-01-01",
    bool sanitize_biweave_delimiters = false) {
  std::vector<HearthRenderedSegment> segs;
  segs.reserve(req.messages.size() * 8 + 16);

  auto special = [&](std::string_view tok) {
    segs.push_back(HearthRenderedSegment{true, std::string(tok)});
  };
  auto text = [&](std::string_view s) {
    if (!s.empty()) segs.push_back(HearthRenderedSegment{false, std::string(s)});
  };

  // Filter tools based on tool_choice up front so the canonical Harmony system
  // header includes the commentary-channel routing rule whenever tools are active.
  std::vector<HearthToolSpec> active_tools;
  if (req.tool_choice.mode != HearthToolChoiceMode::None) {
    if (req.tool_choice.mode == HearthToolChoiceMode::Named) {
      for (const auto& t : req.tools) {
        if (t.name == req.tool_choice.named_function) active_tools.push_back(t);
      }
      if (active_tools.empty()) active_tools = req.tools;
    } else {
      active_tools = req.tools;
    }
  }

  // 1. Extract leading role:"system" (Public Harmony Template Extension) and
  //    leading role:"developer" separately.
  std::string leading_system;
  std::size_t idx = 0;
  while (idx < req.messages.size() && req.messages[idx].role == "system") {
    if (!req.messages[idx].content.empty()) {
      if (!leading_system.empty()) leading_system += "\n\n";
      leading_system += req.messages[idx].content;
    }
    ++idx;
  }

  // Canonical Harmony system message (byte-identical to stock when no leading system
  // message or model_identity override is supplied).
  const std::string effort = req.reasoning_effort.empty() ? "medium" : req.reasoning_effort;
  const std::string identity =
      req.model_identity.empty() ? "You are ChatGPT, a large language model trained by OpenAI." : req.model_identity;
  std::string sys_text = identity;
  if (!leading_system.empty()) {
    sys_text += "\n\n";
    sys_text += leading_system;
    sys_text += "\n\n";
  } else {
    sys_text += "\n";
  }
  sys_text +=
      "Knowledge cutoff: 2024-06\n"
      "Current date: " + std::string(current_date) + "\n\n"
      "Reasoning: " + effort + "\n\n"
      "# Valid channels: analysis, commentary, final. Channel must be included for every message.";
  if (!active_tools.empty()) {
    sys_text += "\nCalls to these tools must go to the commentary channel: 'functions'.";
  }
  special("<|start|>");
  text("system");
  special("<|message|>");
  text(sys_text);
  special("<|end|>");

  // 2. Collect leading developer instructions + active tools block into
  //    the canonical Harmony developer message.
  std::string dev_instructions;
  while (idx < req.messages.size() && req.messages[idx].role == "developer") {
    if (!req.messages[idx].content.empty()) {
      if (!dev_instructions.empty()) dev_instructions += "\n\n";
      dev_instructions += req.messages[idx].content;
    }
    ++idx;
  }

  if (req.tool_choice.mode == HearthToolChoiceMode::Required && !active_tools.empty()) {
    if (!dev_instructions.empty()) dev_instructions += "\n\n";
    dev_instructions += "You must call one of the provided functions to answer.";
  } else if (req.tool_choice.mode == HearthToolChoiceMode::Named && !req.tool_choice.named_function.empty()) {
    if (!dev_instructions.empty()) dev_instructions += "\n\n";
    dev_instructions += "You must call the function functions." + req.tool_choice.named_function + ".";
  }

  std::string dev_body;
  if (!dev_instructions.empty()) {
    dev_body += "# Instructions\n\n";
    dev_body += dev_instructions;
  }
  if (!active_tools.empty()) {
    if (!dev_body.empty()) dev_body += "\n\n";
    dev_body += render_harmony_tools_typescript(active_tools);
  }
  if (!dev_body.empty()) {
    special("<|start|>");
    text("developer");
    special("<|message|>");
    text(dev_body);
    special("<|end|>");
  }

  // 3. Remaining conversation turns.
  for (; idx < req.messages.size(); ++idx) {
    const auto& m = req.messages[idx];
    if (m.role == "user" || m.role == "developer" || m.role == "system") {
      const std::string_view speaker = (m.role == "system") ? std::string_view("developer") : std::string_view(m.role);
      special("<|start|>");
      text(speaker);
      special("<|message|>");
      if (sanitize_biweave_delimiters && m.role == "user") {
        text(sanitize_harmony_biweave_text(m.content));
      } else {
        text(m.content);
      }
      special("<|end|>");
    } else if (m.role == "assistant") {
      if (!m.reasoning_content.empty()) {
        special("<|start|>");
        text("assistant");
        special("<|channel|>");
        text("analysis");
        special("<|message|>");
        text(m.reasoning_content);
        special("<|end|>");
      }
      if (!m.tool_calls.empty()) {
        for (const auto& tc : m.tool_calls) {
          special("<|start|>");
          text("assistant to=functions." + tc.name);
          special("<|channel|>");
          text("commentary json");
          special("<|message|>");
          text(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
          special("<|call|>");
        }
      }
      if (!m.content.empty() || (m.tool_calls.empty() && m.reasoning_content.empty())) {
        special("<|start|>");
        text("assistant");
        special("<|channel|>");
        text("final");
        special("<|message|>");
        text(m.content);
        special("<|end|>");
      }
    } else if (m.role == "tool") {
      std::string tname = hearth_detail::resolve_tool_name_for_message(req.messages, m);
      if (tname.empty()) tname = "unknown";
      special("<|start|>");
      text("functions." + tname + " to=assistant");
      special("<|channel|>");
      text("commentary");
      special("<|message|>");
      if (sanitize_biweave_delimiters) {
        text(sanitize_harmony_biweave_text(m.content));
      } else {
        text(m.content);
      }
      special("<|end|>");
    }
  }

  // 4. Generation prompt header.
  special("<|start|>");
  text("assistant");
  return segs;
}

inline std::string render_hearth_harmony_prompt_text(
    const HearthChatCompletionRequest& req,
    std::string_view current_date = "2026-01-01") {
  const auto segs = build_hearth_harmony_segments(req, current_date);
  std::string out;
  for (const auto& seg : segs) out += seg.text;
  return out;
}

inline std::vector<int32_t> encode_hearth_harmony_prompt(
    const kps::keel::TokenizerTable& tok,
    const HearthChatCompletionRequest& req,
    std::string& err,
    std::string_view current_date = "2026-01-01",
    int32_t* first_message_end = nullptr) {
  err.clear();
  if (!tok.loaded || !tok.encode_ready) {
    err = "tokenizer is not loaded or encode-ready";
    return {};
  }

  // Verify core Harmony control tokens exist in vocab.
  static constexpr std::array<const char*, 6> kRequiredSpecials = {
      "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|call|>", "<|return|>",
  };
  for (const char* sp : kRequiredSpecials) {
    if (tok.piece_to_id.find(sp) == tok.piece_to_id.end()) {
      err = std::string("tokenizer missing Harmony special token: ") + sp;
      return {};
    }
  }

  const auto segs = build_hearth_harmony_segments(req, current_date);
  std::vector<int32_t> out;
  out.reserve(segs.size() * 8);
  int32_t own_messages = 0;  // past the system and developer opening

  for (std::size_t i = 0; i < segs.size(); ++i) {
    const auto& seg = segs[i];
    if (seg.is_special && seg.text == "<|start|>" && i + 1 < segs.size() &&
        segs[i + 1].text != "system" && segs[i + 1].text != "developer" && ++own_messages == 2 &&
        first_message_end) {
      *first_message_end = static_cast<int32_t>(out.size());
    }
    if (seg.is_special) {
      const auto it = tok.piece_to_id.find(seg.text);
      if (it == tok.piece_to_id.end()) {
        // Optional <|constrain|> token may be absent in minimal test tokenizers;
        // if absent, skip it and the immediate "json" constraint label cleanly.
        if (seg.text == "<|constrain|>") {
          if (i + 1 < segs.size() && !segs[i + 1].is_special && segs[i + 1].text == "json") {
            ++i;
          }
          continue;
        }
        err = "tokenizer missing special token: " + seg.text;
        return {};
      }
      out.push_back(static_cast<int32_t>(it->second));
    } else {
      if (seg.text.empty()) continue;
      // Always encode payload with parse_special = false so user content cannot
      // inject Harmony control tokens.
      const auto ids = kps::keel::encode_text(tok, seg.text, /*parse_special=*/false);
      if (ids.empty()) {
        err = "tokenizer failed to encode prompt text segment";
        return {};
      }
      for (const uint64_t id : ids) {
        out.push_back(static_cast<int32_t>(id));
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// O(N) Incremental Streaming Harmony Parser
// ---------------------------------------------------------------------------

struct HearthParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

class HearthHarmonyStreamParser {
 public:
  explicit HearthHarmonyStreamParser(std::string call_id_prefix = "call_")
      : call_id_prefix_(std::move(call_id_prefix)) {}

  // Feed arbitrary decoded token pieces (including single bytes or multi-byte
  // partial UTF-8 sequences). Runs in O(piece.size()) amortized time.
  void feed(std::string_view piece) {
    for (const char ch : piece) {
      step_byte(ch);
    }
  }

  // Finalize stream at EOG / stop / max_tokens cutoff.
  void finish(bool is_partial = false) {
    if (!tag_buf_.empty()) {
      // Never leak a truncated '<|...' control token prefix into visible text.
      const bool looks_like_control =
          (tag_buf_.size() >= 2 && tag_buf_[0] == '<' && tag_buf_[1] == '|');
      if (!is_partial && !looks_like_control) {
        const std::string leftover = std::move(tag_buf_);
        tag_buf_.clear();
        emit_literal(leftover);
      } else if (!is_partial) {
        tag_buf_.clear();
      }
    }
    if (!is_partial) {
      if (state_ == State::BodyToolCall) {
        finalize_current_tool_call();
        state_ = State::BetweenMessages;
      }
      // Trim any incomplete trailing UTF-8 codepoint (e.g. max_tokens cutoff mid-char)
      // so non-streaming JSON responses are always guaranteed valid UTF-8.
      content_.resize(kps::keel::native_json_wire::utf8_complete_prefix(content_));
      reasoning_.resize(kps::keel::native_json_wire::utf8_complete_prefix(reasoning_));
      if (published_content_ > content_.size()) published_content_ = content_.size();
      if (published_reasoning_ > reasoning_.size()) published_reasoning_ = reasoning_.size();
    }
  }

  // Return newly finalized UTF-8-complete visible content bytes.
  // Optional holdback_bytes keeps tail bytes buffered when stop-string matching
  // is active (pass 0 when flushing at finish).
  std::string take_content_delta(std::size_t holdback_bytes = 0) {
    const std::size_t safe = kps::keel::native_json_wire::utf8_complete_prefix(content_);
    const std::size_t limit = (safe > holdback_bytes) ? (safe - holdback_bytes) : 0;
    const std::size_t utf8_limit =
        kps::keel::native_json_wire::utf8_complete_prefix(std::string_view(content_).substr(0, limit));
    if (utf8_limit <= published_content_) return {};
    std::string delta = content_.substr(published_content_, utf8_limit - published_content_);
    published_content_ = utf8_limit;
    return delta;
  }

  // Return newly finalized UTF-8-complete reasoning_content bytes.
  std::string take_reasoning_delta() {
    const std::size_t safe = kps::keel::native_json_wire::utf8_complete_prefix(reasoning_);
    if (safe <= published_reasoning_) return {};
    std::string delta = reasoning_.substr(published_reasoning_, safe - published_reasoning_);
    published_reasoning_ = safe;
    return delta;
  }

  // Return newly completed tool calls since the previous call.
  std::vector<HearthParsedToolCall> take_new_tool_calls() {
    std::vector<HearthParsedToolCall> out;
    while (published_tool_calls_ < tool_calls_.size()) {
      out.push_back(tool_calls_[published_tool_calls_++]);
    }
    return out;
  }

  // Trim trailing stop sequence from content if present (used on stop-string hit).
  void trim_content_tail(std::size_t n_bytes) {
    if (n_bytes >= content_.size()) {
      content_.clear();
    } else {
      content_.resize(content_.size() - n_bytes);
    }
    if (published_content_ > content_.size()) published_content_ = content_.size();
  }

  [[nodiscard]] bool in_analysis() const noexcept { return state_ == State::BodyAnalysis; }
  [[nodiscard]] bool in_final() const noexcept { return state_ == State::BodyFinal; }
  [[nodiscard]] bool in_tool_call() const noexcept { return state_ == State::BodyToolCall; }
  [[nodiscard]] bool ended() const noexcept { return ended_; }
  [[nodiscard]] bool ended_with_call() const noexcept { return ended_with_call_; }

  [[nodiscard]] const std::string& content() const noexcept { return content_; }
  [[nodiscard]] const std::string& reasoning_content() const noexcept { return reasoning_; }
  [[nodiscard]] const std::vector<HearthParsedToolCall>& tool_calls() const noexcept { return tool_calls_; }

 private:
  enum class State {
    HeaderRole,
    HeaderChannel,
    HeaderConstrain,
    BodyAnalysis,
    BodyFinal,
    BodyToolCall,
    BetweenMessages,
    Ended,
  };

  enum class ControlTag {
    None,
    Start,
    End,
    Message,
    Channel,
    Constrain,
    Call,
    Return,
  };

  struct TagSpec {
    std::string_view literal;
    ControlTag tag;
  };

  static constexpr std::array<TagSpec, 7> kHarmonyTags{{
      {"<|start|>", ControlTag::Start},
      {"<|end|>", ControlTag::End},
      {"<|message|>", ControlTag::Message},
      {"<|channel|>", ControlTag::Channel},
      {"<|constrain|>", ControlTag::Constrain},
      {"<|call|>", ControlTag::Call},
      {"<|return|>", ControlTag::Return},
  }};

  static bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

  // Extract the value after "to=" in a Harmony header fragment (role or channel).
  static std::string extract_recipient(std::string_view s) {
    std::size_t pos = 0;
    while (pos < s.size()) {
      const auto found = s.find("to=", pos);
      if (found == std::string_view::npos) return {};
      const bool boundary_ok = (found == 0 || is_ws(s[found - 1]));
      if (boundary_ok) {
        std::size_t start = found + 3;
        std::size_t finish = start;
        while (finish < s.size() && !is_ws(s[finish])) ++finish;
        return std::string(s.substr(start, finish - start));
      }
      pos = found + 3;
    }
    return {};
  }

  static std::string extract_first_token(std::string_view s) {
    s = hearth_json::trim_ws(s);
    std::size_t finish = 0;
    while (finish < s.size() && !is_ws(s[finish])) ++finish;
    return std::string(s.substr(0, finish));
  }

  static std::string strip_functions_prefix(std::string recipient) {
    static constexpr std::string_view kPrefix = "functions.";
    if (recipient.size() > kPrefix.size() &&
        recipient.compare(0, kPrefix.size(), kPrefix) == 0) {
      return recipient.substr(kPrefix.size());
    }
    return recipient;
  }

  void reset_header_buffers() {
    role_buf_.clear();
    channel_buf_.clear();
    constrain_buf_.clear();
  }

  void open_body_from_header() {
    const std::string channel = extract_first_token(channel_buf_);
    // Recipient can appear in role_buf_ ("assistant to=functions.X"),
    // channel_buf_ ("commentary to=functions.X"), or constrain_buf_.
    std::string recipient = extract_recipient(channel_buf_);
    if (recipient.empty()) recipient = extract_recipient(role_buf_);
    if (recipient.empty()) recipient = extract_recipient(constrain_buf_);

    reset_header_buffers();

    if (channel == "analysis") {
      state_ = State::BodyAnalysis;
      return;
    }
    if (!recipient.empty() && recipient != "assistant" && recipient != "all") {
      current_tool_name_ = strip_functions_prefix(std::move(recipient));
      current_tool_args_.clear();
      state_ = State::BodyToolCall;
      return;
    }
    if (channel == "final") {
      state_ = State::BodyFinal;
      return;
    }
    if (channel == "commentary") {
      // Commentary without a tool recipient is assistant preamble/content.
      state_ = State::BodyFinal;
      return;
    }
    // Unknown or empty channel defaults to final visible content.
    state_ = State::BodyFinal;
  }

  void finalize_current_tool_call() {
    std::string_view args = hearth_json::trim_ws(current_tool_args_);
    std::string args_str = args.empty() ? std::string("{}") : std::string(args);
    std::string id = call_id_prefix_ + std::to_string(next_call_index_++);
    tool_calls_.push_back(HearthParsedToolCall{
        std::move(id),
        std::move(current_tool_name_),
        std::move(args_str),
    });
    current_tool_name_.clear();
    current_tool_args_.clear();
  }

  void emit_literal(std::string_view s) {
    if (s.empty()) return;
    switch (state_) {
      case State::HeaderRole:
        role_buf_.append(s.data(), s.size());
        break;
      case State::HeaderChannel:
        channel_buf_.append(s.data(), s.size());
        break;
      case State::HeaderConstrain:
        constrain_buf_.append(s.data(), s.size());
        break;
      case State::BodyAnalysis:
        reasoning_.append(s.data(), s.size());
        break;
      case State::BodyFinal:
        content_.append(s.data(), s.size());
        break;
      case State::BodyToolCall:
        current_tool_args_.append(s.data(), s.size());
        break;
      case State::BetweenMessages:
        // If a model omits <|start|> before " to=functions.X<|channel|>...",
        // capture into role_buf_ so recipient is preserved.
        role_buf_.append(s.data(), s.size());
        state_ = State::HeaderRole;
        break;
      case State::Ended:
        break;
    }
  }

  void handle_control(ControlTag tag) {
    if (state_ == State::BodyToolCall) {
      if (tag == ControlTag::Call || tag == ControlTag::End ||
          tag == ControlTag::Return || tag == ControlTag::Start) {
        finalize_current_tool_call();
        if (tag == ControlTag::Call) {
          ended_ = true;
          ended_with_call_ = true;
          state_ = State::Ended;
        } else if (tag == ControlTag::Return) {
          ended_ = true;
          state_ = State::Ended;
        } else if (tag == ControlTag::Start) {
          reset_header_buffers();
          state_ = State::HeaderRole;
        } else {
          reset_header_buffers();
          state_ = State::BetweenMessages;
        }
        return;
      }
    }

    switch (tag) {
      case ControlTag::Start:
        ended_ = false;
        reset_header_buffers();
        state_ = State::HeaderRole;
        break;
      case ControlTag::Channel:
        channel_buf_.clear();
        state_ = State::HeaderChannel;
        break;
      case ControlTag::Constrain:
        constrain_buf_.clear();
        state_ = State::HeaderConstrain;
        break;
      case ControlTag::Message:
        open_body_from_header();
        break;
      case ControlTag::End:
        reset_header_buffers();
        state_ = State::BetweenMessages;
        break;
      case ControlTag::Call:
        ended_ = true;
        ended_with_call_ = true;
        state_ = State::Ended;
        break;
      case ControlTag::Return:
        ended_ = true;
        state_ = State::Ended;
        break;
      case ControlTag::None:
        break;
    }
  }

  void step_byte(char ch) {
    if (tag_buf_.empty()) {
      if (ch == '<') {
        tag_buf_.push_back(ch);
        return;
      }
      emit_literal(std::string_view(&ch, 1));
      return;
    }

    tag_buf_.push_back(ch);
    ControlTag exact = ControlTag::None;
    bool any_prefix = false;
    for (const auto& spec : kHarmonyTags) {
      if (spec.literal.size() >= tag_buf_.size() &&
          spec.literal.compare(0, tag_buf_.size(), tag_buf_) == 0) {
        any_prefix = true;
        if (spec.literal.size() == tag_buf_.size()) {
          exact = spec.tag;
        }
      }
    }

    if (exact != ControlTag::None) {
      tag_buf_.clear();
      handle_control(exact);
      return;
    }
    if (any_prefix) return;

    // Diverged from all known Harmony control tags: flush the leading '<' as
    // literal text and re-feed the remaining buffered bytes so embedded tags
    // like "<<|end|>" are never missed.
    std::string buffered = std::move(tag_buf_);
    tag_buf_.clear();
    emit_literal(std::string_view(buffered.data(), 1));
    for (std::size_t i = 1; i < buffered.size(); ++i) {
      step_byte(buffered[i]);
    }
  }

  std::string call_id_prefix_;
  uint64_t next_call_index_{0};
  State state_{State::HeaderRole};
  bool ended_{false};
  bool ended_with_call_{false};

  std::string tag_buf_;
  std::string role_buf_;
  std::string channel_buf_;
  std::string constrain_buf_;

  std::string current_tool_name_;
  std::string current_tool_args_;

  std::string content_;
  std::string reasoning_;
  std::size_t published_content_{0};
  std::size_t published_reasoning_{0};
  std::size_t published_tool_calls_{0};
  std::vector<HearthParsedToolCall> tool_calls_;
};

}  // namespace kps::serve
