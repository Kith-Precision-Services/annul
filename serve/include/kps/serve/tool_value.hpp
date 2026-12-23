// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A mind that writes a call's values bare, as Muse does between her parameter tags, says `true` and "true" the same
// way. Only the tool's own schema knows which was meant, so it is asked: a value is read as JSON when it parses whole
// and the schema takes what it parses to. Everything else is the text it is.
#pragma once

#include "kps/keel/native_tool_schema.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <optional>
#include <string>
#include <string_view>

namespace kps::serve {
namespace tool_value_detail {

namespace wire = kps::keel::native_json_wire;
constexpr unsigned kMaxDepth = 32;  // a $ref may name itself

// The JSON value `text` is, trimmed; nullopt when it is not exactly one. `["a"], "more": "b"` parses inside an object
// and is still not one value, so the fields are counted.
inline std::optional<std::string> one_json_value(std::string_view text) {
  const std::string document = "{\"v\":" + std::string(text) + "}";
  kps::keel::NativeJsonObjectState syntax;
  if (!syntax.advance(document) || !syntax.accepting()) return std::nullopt;
  const auto fields = wire::object(document);
  if (fields.size() != 1) return std::nullopt;
  return std::string(fields.at("v"));
}

inline std::optional<std::string_view> field(std::string_view object, const std::string& name) {
  if (object.empty() || object.front() != '{') return std::nullopt;
  const auto fields = wire::object(object);
  const auto it = fields.find(name);
  return it == fields.end() ? std::nullopt : std::optional(it->second);
}

// `#/$defs/Color` inside `root`.
inline std::optional<std::string_view> local_ref(std::string_view root, std::string_view ref) {
  if (ref.empty() || ref.front() != '#') return std::nullopt;
  ref.remove_prefix(1);
  std::optional<std::string_view> at = root;
  while (at && !ref.empty()) {
    ref.remove_prefix(1);  // its slash
    const auto slash = std::min(ref.find('/'), ref.size());
    std::string key(ref.substr(0, slash));
    for (const auto& [code, plain] : {std::pair{"~1", "/"}, std::pair{"~0", "~"}}) {
      for (std::size_t p = 0; (p = key.find(code, p)) != std::string::npos; ++p) key.replace(p, 2, plain);
    }
    at = field(*at, key);
    ref.remove_prefix(slash);
  }
  return at;
}

inline bool is_type(const std::string& type, std::string_view value) {
  const char c = value.front();
  if (type == "object") return c == '{';
  if (type == "array") return c == '[';
  if (type == "string") return c == '"';
  if (type == "boolean") return c == 't' || c == 'f';
  if (type == "null") return c == 'n';
  if (type != "number" && type != "integer") return true;  // a word JSON Schema does not know bars nothing
  if (c != '-' && (c < '0' || c > '9')) return false;
  const double number = wire::number(value, "tool value");
  return type == "number" || std::floor(number) == number;
}

// Whether `schema` takes `value`, by its type and its listed values, through $ref, nullable and every union. How long a
// text is or which fields an object holds is the tool's to say.
inline bool takes(std::string_view schema, std::string_view root, std::string_view value, unsigned depth = 0) {
  if (schema.empty() || schema.front() != '{' || depth > kMaxDepth) return schema != "false";
  const auto keys = wire::object(schema);
  const auto key = [&](const char* name) {
    const auto it = keys.find(name);
    return it == keys.end() ? std::string_view{} : it->second;
  };
  const auto branch = [&](std::string_view s) { return takes(s, root, value, depth + 1); };
  if (value == "null" && key("nullable") == "true") return true;
  if (const auto ref = key("$ref"); !ref.empty()) {
    const auto target = local_ref(root, wire::string(ref));
    if (target && !branch(*target)) return false;
  }
  if (const auto type = key("type"); !type.empty()) {
    const auto types = type.front() == '[' ? wire::array(type) : std::vector<std::string_view>{type};
    if (std::none_of(types.begin(), types.end(), [&](auto t) { return is_type(wire::string(t), value); })) return false;
  }
  for (const char* any : {"anyOf", "oneOf"}) {
    if (key(any).empty()) continue;
    const auto branches = wire::array(key(any));
    if (std::none_of(branches.begin(), branches.end(), branch)) return false;
  }
  if (const auto all = key("allOf"); !all.empty()) {
    const auto branches = wire::array(all);
    if (!std::all_of(branches.begin(), branches.end(), branch)) return false;
  }
  const auto same = [&](std::string_view listed) {
    if (listed == value) return true;
    const auto literal = kps::keel::native_canonical_scalar_literal(listed);
    return !literal.empty() && literal == kps::keel::native_canonical_scalar_literal(value);
  };
  if (const auto only = key("const"); !only.empty() && !same(only)) return false;
  if (const auto listed = key("enum"); !listed.empty()) {
    const auto values = wire::array(listed);
    if (std::none_of(values.begin(), values.end(), same)) return false;
  }
  return true;
}

inline bool says_what_it_takes(std::string_view schema) {
  if (schema.empty() || schema.front() != '{') return false;
  const auto keys = wire::object(schema);
  for (const char* k : {"type", "enum", "const", "$ref", "anyOf", "oneOf", "allOf"}) {
    if (keys.count(k)) return true;
  }
  return false;
}

// What `parameters` says of one of its fields; empty when it says nothing.
inline std::string_view schema_of(std::string_view parameters, const std::string& name) {
  if (const auto properties = field(parameters, "properties")) {
    if (const auto own = field(*properties, name)) return *own;
  }
  return field(parameters, "additionalProperties").value_or(std::string_view{});
}

}  // namespace tool_value_detail

// The JSON `text` stands for in the field `name` of a tool with these `parameters`; nullopt when it is text, for the
// caller to quote. A text in quotation marks keeps them where the schema speaks of the field at all.
inline std::optional<std::string> tool_value_as_json(std::string_view parameters, const std::string& name,
                                                     std::string_view text) {
  using namespace tool_value_detail;
  try {
    const auto value = one_json_value(text);
    if (!value) return std::nullopt;
    const auto schema = schema_of(parameters, name);
    if (!says_what_it_takes(schema)) return value;
    if (value->front() != '"' && takes(schema, parameters, *value)) return value;
  } catch (const std::exception&) {
    // a number past any double, or a schema that is not JSON: the text is what she wrote
  }
  return std::nullopt;
}

}  // namespace kps::serve
