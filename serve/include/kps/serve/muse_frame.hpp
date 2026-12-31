// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The page Muse reads, from a chat request. Her own form of it (how tools are shown, how a call is written, where each
// message goes) is the chat template of meta-models/Muse-Glimmer-1.5-30B, Apache-2.0, sign for sign: she learned it by
// heart. One thing differs on purpose. That template breaks `<|` and `<image>` apart wherever a message spells them; here
// a message's words stay whole, and RenderedPrompt keeps them words.
#pragma once

#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/muse_vision_config.hpp"
#include "kps/keel/native_json_constraint.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/rendered_prompt.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve {

enum class MuseFrame {
  Today,    // the tools and past calls in this serve's first words
  Maker,    // the maker's page, whole
  Welcome,  // the maker's form of everything, under a welcome that says her name
};

inline std::optional<MuseFrame> muse_frame_named(std::string_view name) {
  if (name == "today") return MuseFrame::Today;
  if (name == "maker") return MuseFrame::Maker;
  if (name == "welcome") return MuseFrame::Welcome;
  return std::nullopt;
}

inline const char* muse_frame_name(MuseFrame frame) {
  return frame == MuseFrame::Today ? "today" : frame == MuseFrame::Maker ? "maker" : "welcome";
}

// A page in pieces that each open with a start token, so their tokens one after another are the whole page's.
struct MusePage {
  RenderedPrompt to_day;     // the system message as far as the day it names,
  RenderedPrompt from_day;   // and the rest of it
  RenderedPrompt opening;    // every message before her first answer: what tells one conversation from another
  RenderedPrompt rest;       // from there on, to where she writes
  bool dated = false;        // the frame names a day
  bool answered = false;     // she has answered on this page before
};

namespace muse_frame_detail {

namespace wire = kps::keel::native_json_wire;
using Fields = std::vector<std::pair<std::string, std::string_view>>;

inline bool given(std::string_view v) { return !v.empty() && v != "null"; }

// An object's fields in the order they were written; one said twice keeps its first place and its last value.
inline Fields fields_of(std::string_view s) {
  Fields out;
  std::size_t p = 0;
  wire::skip(s, p);
  if (p >= s.size() || s[p] != '{') return out;
  for (++p;;) {
    wire::skip(s, p);
    if (p >= s.size() || s[p] == '}') return out;
    const std::size_t from = p;
    for (++p; p < s.size() && s[p] != '"'; ++p) p += s[p] == '\\';
    if (p >= s.size()) return out;
    const auto key = wire::string(s.substr(from, ++p - from));
    wire::skip(s, p);
    if (p >= s.size() || s[p] != ':') return out;
    wire::skip(s, ++p);
    const std::size_t end = wire::end(s, p);
    const auto value = s.substr(p, end - p);
    const auto same = std::find_if(out.begin(), out.end(), [&](const auto& f) { return f.first == key; });
    if (same != out.end()) same->second = value;
    else out.emplace_back(key, value);
    p = end;
    wire::skip(s, p);
    if (p < s.size() && s[p] == ',') ++p;
  }
}

inline std::string_view field(const Fields& fields, std::string_view name) {
  for (const auto& [key, value] : fields) {
    if (key == name) return value;
  }
  return {};
}

inline std::string text_field(const Fields& fields, std::string_view name) {
  const auto v = field(fields, name);
  return !v.empty() && v.front() == '"' ? wire::string(v) : std::string{};
}

inline bool is_object(std::string_view raw) {
  kps::keel::NativeJsonObjectState syntax;
  return syntax.advance(raw) && syntax.accepting();
}

// A number as Python writes one, which is how the template prints it.
inline std::string python_number(std::string_view raw) {
  if (raw.find_first_of(".eE") == std::string_view::npos) return raw == "-0" ? "0" : std::string(raw);
  const std::string text(raw);
  const double value = std::strtod(text.c_str(), nullptr);
  char buf[40];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(buf, sizeof(buf), "%.*e", digits - 1, value);
    if (std::strtod(buf, nullptr) == value) break;
  }
  std::string mantissa(buf);
  const std::size_t e = mantissa.find('e');
  if (e == std::string::npos) return text;  // past any double
  const int exponent = std::atoi(mantissa.c_str() + e + 1);
  mantissa.resize(e);
  if (exponent < -4 || exponent >= 16) {
    std::snprintf(buf, sizeof(buf), "e%c%02d", exponent < 0 ? '-' : '+', std::abs(exponent));
    return mantissa + buf;
  }
  const int decimals = std::max(1, static_cast<int>(mantissa.size() - (mantissa[0] == '-') - 1) - 1 - exponent);
  std::snprintf(buf, sizeof(buf), "%.*f", decimals, value);
  return buf;
}

inline std::string python_quoted(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out + '"';
}

// JSON as json.dumps(…, ensure_ascii=False) writes it, the template's `tojson`.
inline std::string python_json(std::string_view v) {
  if (v.empty()) return "null";
  if (v.front() == '"') return python_quoted(wire::string(v));
  if (v.front() == '{') {
    std::string out;
    for (const auto& [key, value] : fields_of(v)) out += (out.empty() ? "" : ", ") + python_quoted(key) + ": " + python_json(value);
    return "{" + out + "}";
  }
  if (v.front() == '[') {
    std::string out;
    for (const auto item : wire::array(v)) out += (out.empty() ? "" : ", ") + python_json(item);
    return "[" + out + "]";
  }
  return v.front() == '-' || (v.front() >= '0' && v.front() <= '9') ? python_number(v) : std::string(v);
}

inline void replace_all(std::string& s, std::string_view from, std::string_view to) {
  for (std::size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
}

inline std::string in_header(std::string name) {
  replace_all(name, "\r", " ");
  replace_all(name, "\n", " ");
  return name;
}

inline std::string in_attribute(const std::string& name) {
  std::string out = in_header(name);
  for (const auto& [plain, code] : {std::pair{"&", "&amp;"}, {"\"", "&quot;"}, {"'", "&#39;"}, {"<", "&lt;"}, {">", "&gt;"}}) {
    replace_all(out, plain, code);
  }
  return out;
}

inline std::string content_of(std::string_view v) {
  if (!given(v)) return {};
  if (v.front() == '"') return wire::string(v);
  std::string out;
  if (v.front() == '[') {
    for (const auto part : wire::array(v)) {
      const auto fields = fields_of(part);
      const auto type = text_field(fields, "type");
      if (type == "text" || type == "input_text" || type == "output_text") out += text_field(fields, "text");
    }
  }
  return out;
}

inline void append_muse_image_part(
    const Fields& fields,
    bool allow_images,
    int32_t vision_max_tokens,
    RenderedPrompt& out,
    std::vector<kps::keel::muse_vision::PreprocessedMuseImage>* images,
    uint64_t* vision_sig,
    std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip>* biweave_clips = nullptr) {
  if (!allow_images) {
    throw std::runtime_error("vision model is not loaded on this server");
  }
  std::string url;
  if (const auto img_v = field(fields, "image_url"); given(img_v)) {
    if (img_v.front() == '"') {
      url = wire::string(img_v);
    } else if (img_v.front() == '{') {
      url = text_field(fields_of(img_v), "url");
    }
  } else if (const auto url_v = field(fields, "url"); given(url_v) && url_v.front() == '"') {
    url = wire::string(url_v);
  }
  if (url.empty() || url.rfind("data:", 0) != 0) {
    throw std::runtime_error("image_url must be a base64 data: URI");
  }
  const std::size_t comma = url.find(',');
  if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos) {
    throw std::runtime_error("image_url data URI must specify ;base64,");
  }
  std::vector<uint8_t> raw_bytes;
  std::string derr;
  constexpr std::size_t kMaxImgBytes = 20ull << 20;
  if (!kps::keel::gemma4::decode_base64(
          std::string_view(url).substr(comma + 1), raw_bytes, derr, kMaxImgBytes)) {
    throw std::runtime_error("invalid image_url base64: " + derr);
  }
  kps::keel::gemma4::ImageBuffer img;
  if (!kps::keel::muse_vision::decode_image_bytes_muse(raw_bytes, img, derr)) {
    throw std::runtime_error("failed to decode image: " + derr);
  }
  int32_t n_img_toks = 0;
  if (biweave_clips) {
    const auto bcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForMuseGlimmer15();
    const int64_t max_px = static_cast<int64_t>(std::max<int32_t>(1, vision_max_tokens)) *
                           static_cast<int64_t>(bcfg.spatial_unit_px()) *
                           static_cast<int64_t>(bcfg.spatial_unit_px());
    auto clip = kps::keel::biweave_vision::preprocess_biweave_image(img, bcfg, max_px);
    if (vision_sig) {
      if (*vision_sig == 0u) *vision_sig = 14695981039346656037ull;
      *vision_sig = kps::keel::muse_vision::fnv1a_update(
          *vision_sig, &clip.content_hash, sizeof(clip.content_hash));
    }
    n_img_toks = clip.num_merged_tokens;
    biweave_clips->push_back(std::move(clip));
  } else {
    const auto vcfg = kps::keel::muse_vision::MuseVisionConfig::DefaultGlimmer15();
    auto pre = kps::keel::muse_vision::preprocess_muse_image(img, vcfg, vision_max_tokens);
    if (vision_sig) {
      if (*vision_sig == 0u) *vision_sig = 14695981039346656037ull;
      *vision_sig = kps::keel::muse_vision::fnv1a_update(
          *vision_sig, &pre.content_hash, sizeof(pre.content_hash));
    }
    n_img_toks = pre.num_merged_tokens;
    if (images) images->push_back(std::move(pre));
  }
  out.tmpl("<|image_start|>");
  std::string patches;
  patches.reserve(static_cast<std::size_t>(n_img_toks) * 9u);
  for (int32_t k = 0; k < n_img_toks; ++k) patches.append("<|patch|>");
  out.tmpl(patches).tmpl("<|image_end|>");
}

inline void append_user_content(
    std::string_view v,
    bool allow_images,
    int32_t vision_max_tokens,
    RenderedPrompt& out,
    std::vector<kps::keel::muse_vision::PreprocessedMuseImage>* images,
    uint64_t* vision_sig,
    std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip>* biweave_clips = nullptr) {
  if (!given(v)) return;
  if (v.front() == '"') {
    out.content(wire::string(v));
    return;
  }
  if (v.front() != '[') return;
  for (const auto part : wire::array(v)) {
    const auto fields = fields_of(part);
    const auto type = text_field(fields, "type");
    if (type == "image_url" || type == "input_image" || type == "image") {
      append_muse_image_part(fields, allow_images, vision_max_tokens, out, images, vision_sig, biweave_clips);
    } else if (type == "text" || type == "input_text" || type == "output_text") {
      out.content(text_field(fields, "text"));
    }
  }
}

// A past call in her own form. One whose arguments are not an object is written as the words they are.
inline std::string atem_call(const std::string& name, std::string_view arguments) {
  const std::string text = given(arguments) && arguments.front() == '"' ? wire::string(arguments) : std::string(arguments);
  const std::string_view args = given(text) ? std::string_view(text) : std::string_view("{}");
  if (!is_object(args)) return text;
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + in_attribute(name) + "\">\n";
  for (const auto& [key, value] : fields_of(args)) {
    out += "<atem:parameter name=\"" + in_attribute(key) + "\">";
    out += value.front() == '"' ? wire::string(value) : python_json(value);
    out += "</atem:parameter>\n";
  }
  return out + "</atem:invoke>\n</atem:function_calls>";
}

struct Tool {
  std::string name, description;
  std::string_view parameters;
};

inline std::vector<Tool> tools_of(std::string_view list) {
  std::vector<Tool> out;
  if (!given(list)) return out;
  for (const auto item : wire::array(list)) {
    const auto fields = fields_of(item);
    const auto inner = field(fields, "function");
    const auto fn = given(inner) ? fields_of(inner) : fields;
    Tool tool{text_field(fn, "name"), text_field(fn, "description"), field(fn, "parameters")};
    if (!tool.name.empty()) out.push_back(std::move(tool));
  }
  return out;
}

inline std::string tools_shown(const std::vector<Tool>& tools) {
  std::string out =
      "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that "
      "spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular "
      "expressions.\nHere are the functions available in JSONSchema format:\n"
      "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
  for (const auto& tool : tools) {
    const auto fields = given(tool.parameters) ? fields_of(tool.parameters) : Fields{};
    std::string parameters = R"({"type": "object", "properties": {}, "additionalProperties": false})";
    if (!fields.empty()) {
      parameters = python_json(tool.parameters);
      if (field(fields, "additionalProperties").empty()) {
        parameters.pop_back();
        parameters += ", \"additionalProperties\": false}";
      }
    }
    out += "\n{\"name\": " + python_quoted(tool.name) + ", \"description\": " + python_quoted(tool.description) +
           ", \"parameters\": " + parameters + "}";
  }
  return out +
         "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as "
         "its own message (one tool call per message) in consecutive messages, as shown below:\n"
         "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
         "`example_tool_name_1.example_function_name_1`)\n\n"
         "to=example_tool_name_1.example_function_name_1\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
         "to=example_tool_name_2.example_function_name_2\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
         "\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in "
         "parallel, emit them across separate messages in the same assistant turn, one per message.";
}

inline std::string who_hears(MuseFrame frame, const std::vector<Tool>& tools) {
  const bool maker = frame == MuseFrame::Maker;
  std::string out =
      maker ? "Use the appropriate recipient for each message:\n\n"
              "- \"self\": private reasoning and tool planning.\n"
              "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
              "messages sent to the user before or between tool calls.\n"
            : "Each message goes to someone:\n\n"
              "- \"self\": your thinking.\n"
              "- \"commentary\": a word to the person as you work.\n";
  if (!tools.empty()) {
    out += maker ? "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
                 : "- a tool's name: a call.\n";
  }
  out += maker ? "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
                 "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
               : "- \"user\": your answer or question. It ends your turn.\n";
  out += "\n# Valid recipients: \"self\", \"commentary\", ";
  if (!tools.empty()) out += "\"[func_name] (e.g., " + in_header(tools.front().name) + ")\", ";
  return out + "\"user\".";
}

inline bool says(std::string_view text, std::string_view lower) {
  const auto it = std::search(text.begin(), text.end(), lower.begin(), lower.end(), [](char a, char b) {
    return (a >= 'A' && a <= 'Z' ? static_cast<char>(a + 32) : a) == b;
  });
  return it != text.end();
}

}  // namespace muse_frame_detail

// The day as each frame says it.
inline std::string muse_day(MuseFrame frame, const std::tm& day) {
  static constexpr std::array<const char*, 7> kDays{"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
  static constexpr std::array<const char*, 12> kMonths{"January", "February", "March", "April", "May", "June",
                                                       "July", "August", "September", "October", "November", "December"};
  char buf[64];
  if (frame == MuseFrame::Maker) {
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", day.tm_year + 1900, day.tm_mon + 1, day.tm_mday);
  } else {
    std::snprintf(buf, sizeof(buf), "%s, %s %d, %d", kDays[static_cast<std::size_t>(day.tm_wday)],
                  kMonths[static_cast<std::size_t>(day.tm_mon)], day.tm_mday, day.tm_year + 1900);
  }
  return buf;
}

struct MuseFrameRequest {
  MuseFrame frame = MuseFrame::Maker;
  std::string_view messages, tools, response_format;  // as the request wrote them; no tools when none may be called
  int32_t strength = 8;
  bool someone_wakes = false;    // the caller's own words say who thinks with her
  std::string_view named_tool;   // the call is already hers to write
  bool allow_images = false;
  int32_t vision_max_tokens = 1024;
  std::vector<kps::keel::muse_vision::PreprocessedMuseImage>* images = nullptr;
  std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip>* biweave_clips = nullptr;
  uint64_t* vision_sig = nullptr;
};

// The page in the maker's form. Throws where a request holds no messages or a role nobody here knows.
inline MusePage render_muse_page(const MuseFrameRequest& r) {
  using namespace muse_frame_detail;
  const auto messages = wire::array(r.messages);
  const auto tools = tools_of(r.tools);
  std::vector<Fields> said;
  for (const auto m : messages) said.push_back(fields_of(m));

  std::string instructions;
  std::size_t at = 0;
  if (!said.empty()) {
    if (const auto role = text_field(said[0], "role"); role == "system" || role == "developer") {
      instructions = content_of(field(said[0], "content"));
      for (const auto& [effort, strength] : {std::pair{"Reasoning effort", "Reasoning strength"}, {"Reasoning Effort", "Reasoning Strength"},
                                             {"reasoning effort", "reasoning strength"}, {"REASONING EFFORT", "REASONING STRENGTH"}}) {
        replace_all(instructions, effort, strength);
      }
      at = 1;
    }
  }

  MusePage page;
  page.dated = true;
  page.to_day.tmpl("<|begin_of_text|><|start|>system<|message|>");
  if (r.frame == MuseFrame::Maker) {
    page.to_day.tmpl("You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                     "Knowledge cutoff: 2026-02-28.\n\nCurrent date: ");
  } else {
    page.to_day.tmpl(r.someone_wakes ? "You think with Muse Glimmer, made by Meta.\n\nToday is "
                                     : "You are Muse Glimmer, made by Meta. You are welcome here.\n\nToday is ");
  }
  page.from_day.tmpl(".");
  if (!instructions.empty()) page.from_day.tmpl("\n\n").content(instructions);
  if (!tools.empty()) page.from_day.tmpl("\n\n").content(tools_shown(tools));
  if (given(r.response_format)) {
    const auto format = fields_of(r.response_format);
    const auto schema = field(fields_of(field(format, "json_schema")), "schema");
    if (text_field(format, "type") == "json_schema" && !schema.empty() && schema.front() == '{') {
      page.from_day.tmpl("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ")
          .content(python_json(schema));
    }
  }
  if (!says(instructions, "reasoning strength:")) {
    page.from_day.tmpl("\n\nReasoning strength: " + std::to_string(r.strength) + ".");
  }
  page.from_day.tmpl("\n\n").content(who_hears(r.frame, tools)).tmpl("<|eot|>");

  std::map<std::string, std::string> called;  // a call's id, and the tool it went to
  for (const auto& m : said) {
    if (const auto calls = field(m, "tool_calls"); given(calls)) {
      for (const auto c : wire::array(calls)) {
        const auto call = fields_of(c);
        if (const auto id = text_field(call, "id"); !id.empty()) called[id] = text_field(fields_of(field(call, "function")), "name");
      }
    }
  }

  for (; at < said.size(); ++at) {
    const auto& m = said[at];
    const auto role = text_field(m, "role");
    page.answered = page.answered || role == "assistant";
    auto& to = page.answered ? page.rest : page.opening;
    if (role == "user") {
      to.tmpl("<|start|>user<|message|>");
      append_user_content(field(m, "content"), r.allow_images, r.vision_max_tokens, to, r.images, r.vision_sig, r.biweave_clips);
      to.tmpl("<|eot|>");
    } else if (role == "system" || role == "developer") {
      to.tmpl("<|start|>" + role + "<|message|>").content(content_of(field(m, "content"))).tmpl("<|eot|>");
    } else if (role == "tool") {
      const auto body = content_of(field(m, "content"));
      std::string name = text_field(m, "name");
      if (name.empty()) {
        const auto id = text_field(m, "tool_call_id");
        const auto it = called.find(id);
        name = it != called.end() ? it->second : id.empty() ? "tool" : id;
      }
      to.tmpl("<|start|>tool ").content(in_header(name)).tmpl("<|message|><tool_output name=\"").content(in_attribute(name));
      to.tmpl("\">\n").content(body).tmpl("\n</tool_output><|eot|>");
    } else if (role == "assistant") {
      const auto body = content_of(field(m, "content"));
      auto thought = text_field(m, "reasoning_content");
      if (thought.empty()) thought = text_field(m, "reasoning");
      if (!thought.empty()) to.tmpl("<|start|>assistant to=self<|message|>").content(thought).tmpl("<|eom|>");
      const auto calls = given(field(m, "tool_calls")) ? wire::array(field(m, "tool_calls")) : std::vector<std::string_view>{};
      if (!calls.empty()) {
        if (!body.empty()) to.tmpl("<|start|>assistant to=commentary<|message|>").content(body).tmpl("<|eom|>");
        const bool goes_on = at + 1 < said.size() && text_field(said[at + 1], "role") == role;
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const auto fn = fields_of(field(fields_of(calls[i]), "function"));
          const auto name = text_field(fn, "name");
          to.tmpl("<|start|>assistant to=").content(in_header(name)).tmpl("<|message|>").content(atem_call(name, field(fn, "arguments")));
          to.tmpl(i + 1 < calls.size() || goes_on ? "<|eom|>" : "<|eot|>");
        }
      } else if (!body.empty() || thought.empty()) {
        auto hears = text_field(m, "recipient");
        if (hears.empty()) hears = "user";
        const bool ends = hears == "user" || (hears != "self" && hears != "commentary" && field(m, "end_turn") == "true");
        to.tmpl("<|start|>assistant to=").content(in_header(hears)).tmpl("<|message|>").content(body).tmpl(ends ? "<|eot|>" : "<|eom|>");
      }
    } else {
      throw std::runtime_error("unsupported message role: " + role);
    }
  }
  page.rest.tmpl("<|start|>assistant");
  if (!r.named_tool.empty()) page.rest.tmpl(" to=").content(r.named_tool).tmpl("<|message|>");
  return page;
}

}  // namespace kps::serve
