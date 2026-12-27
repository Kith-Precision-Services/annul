// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 SoloSpec speculative decoding primitives for Vellum:
//   1. SoloSpecConfig, BidirRelBiasMode, LoraTargetProj, and self-contained JSON parser
//      for solospec_config.json and PEFT adapter_config.json.
//   2. Minimal zero-dependency Safetensors reader (F32, F16, BF16, I8, Q8_0) + GGUF LoRA
//      sidecar loader + host FP16/Q8_0 converter + apply_lora_host reference.
//   3. Block-shared MoE routing (depth-weighted pool + early-position reserve + eta renorm).
//   4. Soft-embedding prediction carry across speculative verification steps.
//   5. LiteTree 2-gram scorer (zero-init invariant + safetensors loader), keyed Gumbel
//      hedge, best-first tree builder (VellumTreePlan), and exact lossless tree verifier
//      (greedy and sample-and-match).
//   6. Branch-isolated ShortConv4, tree-masked attention, and KV/ShortConv path compaction.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kps::keel::solospec {

// ---------------------------------------------------------------------------
// Core Constants & Enums
// ---------------------------------------------------------------------------

inline constexpr int32_t kMaxBlockSize = 32;
inline constexpr int32_t kMaxTreeNodes = 16;
inline constexpr int32_t kMaxCarryTopK = 32;
inline constexpr int32_t kShortConvTaps = 4;

enum class BidirRelBiasMode : uint8_t {
  Zero = 0,
  AbsDist = 1,
};

enum class LoraTargetProj : uint8_t {
  Q = 0,
  K = 1,
  V = 2,
  O = 3,
  Rel = 4,
  Gate = 5,
  Sink = 6,
  FfnGate = 7,
  FfnUp = 8,
  FfnDown = 9,
  Count = 10,
};

inline constexpr size_t kLoraTargetProjCount = static_cast<size_t>(LoraTargetProj::Count);

[[nodiscard]] constexpr std::string_view lora_target_proj_name(LoraTargetProj p) noexcept {
  switch (p) {
    case LoraTargetProj::Q: return "attn_q";
    case LoraTargetProj::K: return "attn_k";
    case LoraTargetProj::V: return "attn_v";
    case LoraTargetProj::O: return "attn_output";
    case LoraTargetProj::Rel: return "attn_rel";
    case LoraTargetProj::Gate: return "attn_gate";
    case LoraTargetProj::Sink: return "attn_sink_proj";
    case LoraTargetProj::FfnGate: return "ffn_gate";
    case LoraTargetProj::FfnUp: return "ffn_up";
    case LoraTargetProj::FfnDown: return "ffn_down";
    case LoraTargetProj::Count: return "unknown";
  }
  return "unknown";
}

// Config-gated relative positional bias index lookup for bidirectional draft attention.
// Returns -1 when dist < 0 and mode == BidirRelBiasMode::Zero (caller uses 0.0f bias).
[[nodiscard]] constexpr int32_t compute_rel_bias_index(
    int32_t q_pos,
    int32_t k_pos,
    int32_t rel_extent,
    BidirRelBiasMode mode) noexcept {
  if (rel_extent <= 0) return -1;
  const int32_t dist = q_pos - k_pos;
  if (dist >= 0) {
    return dist < rel_extent ? dist : (rel_extent - 1);
  }
  if (mode == BidirRelBiasMode::Zero) {
    return -1;
  }
  const int32_t abs_dist = -dist;
  return abs_dist < rel_extent ? abs_dist : (rel_extent - 1);
}

// ---------------------------------------------------------------------------
// 1. Minimal Clean-Room RFC-8259 JSON Parser (Zero External Dependencies)
// ---------------------------------------------------------------------------

struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue, std::less<>>;

  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data{nullptr};

  [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data); }
  [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
  [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(data); }
  [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
  [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
  [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

  [[nodiscard]] std::optional<bool> as_bool() const noexcept {
    if (const auto* v = std::get_if<bool>(&data)) return *v;
    return std::nullopt;
  }

  [[nodiscard]] std::optional<double> as_double() const noexcept {
    if (const auto* v = std::get_if<double>(&data)) return *v;
    return std::nullopt;
  }

  [[nodiscard]] std::optional<int64_t> as_i64() const noexcept {
    if (const auto* v = std::get_if<double>(&data)) {
      if (std::isfinite(*v) &&
          *v >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
          // INT64_MAX rounds to 2^63 in double, which must be excluded.
          *v < -static_cast<double>(std::numeric_limits<int64_t>::min())) {
        const auto iv = static_cast<int64_t>(*v);
        if (static_cast<double>(iv) == *v) return iv;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<std::string_view> as_string() const noexcept {
    if (const auto* v = std::get_if<std::string>(&data)) return std::string_view(*v);
    return std::nullopt;
  }

  [[nodiscard]] const Array* as_array() const noexcept { return std::get_if<Array>(&data); }
  [[nodiscard]] const Object* as_object() const noexcept { return std::get_if<Object>(&data); }

  [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
    const auto* obj = as_object();
    if (!obj) return nullptr;
    const auto it = obj->find(key);
    return it == obj->end() ? nullptr : &it->second;
  }
};

namespace detail {

class JsonParser {
 public:
  static constexpr int32_t kMaxDepth = 64;

  explicit JsonParser(std::string_view src) noexcept : src_(src) {}

  bool parse(JsonValue& out, std::string& err) {
    skip_ws();
    if (!parse_value(out, 0, err)) return false;
    skip_ws();
    if (pos_ != src_.size()) {
      err = "trailing characters after JSON document at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() noexcept {
    while (pos_ < src_.size()) {
      const char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_value(JsonValue& out, int32_t depth, std::string& err) {
    if (depth > kMaxDepth) {
      err = "JSON nesting depth exceeded";
      return false;
    }
    skip_ws();
    if (pos_ >= src_.size()) {
      err = "unexpected end of JSON input";
      return false;
    }
    const char c = src_[pos_];
    if (c == '{') return parse_object(out, depth + 1, err);
    if (c == '[') return parse_array(out, depth + 1, err);
    if (c == '"') {
      std::string s;
      if (!parse_string(s, err)) return false;
      out.data = std::move(s);
      return true;
    }
    if (c == 't') return parse_literal("true", true, out, err);
    if (c == 'f') return parse_literal("false", false, out, err);
    if (c == 'n') return parse_null(out, err);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
    err = std::string("unexpected JSON token '") + c + "' at byte " + std::to_string(pos_);
    return false;
  }

  bool parse_literal(std::string_view lit, bool val, JsonValue& out, std::string& err) {
    if (src_.substr(pos_, lit.size()) != lit) {
      err = "malformed JSON boolean literal at byte " + std::to_string(pos_);
      return false;
    }
    pos_ += lit.size();
    out.data = val;
    return true;
  }

  bool parse_null(JsonValue& out, std::string& err) {
    if (src_.substr(pos_, 4) != "null") {
      err = "malformed JSON null literal at byte " + std::to_string(pos_);
      return false;
    }
    pos_ += 4;
    out.data = nullptr;
    return true;
  }

  bool parse_number(JsonValue& out, std::string& err) {
    const size_t start = pos_;
    if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size()) {
      err = "incomplete JSON number";
      return false;
    }
    if (src_[pos_] == '0') {
      ++pos_;
    } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    } else {
      err = "invalid JSON number at byte " + std::to_string(start);
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        err = "invalid fractional part in JSON number";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        err = "invalid exponent in JSON number";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    const std::string token(src_.substr(start, pos_ - start));
    char* endptr = nullptr;
    errno = 0;
    const double val = std::strtod(token.c_str(), &endptr);
    if (errno == ERANGE || endptr != token.c_str() + token.size() || !std::isfinite(val)) {
      err = "JSON number out of range: " + token;
      return false;
    }
    out.data = val;
    return true;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ffu) {
      out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0xffffu) {
      out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else {
      out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    }
  }

  bool read_hex4(uint32_t& out, std::string& err) {
    if (pos_ + 4 > src_.size()) {
      err = "truncated \\uXXXX escape in JSON string";
      return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char ch = src_[pos_++];
      v <<= 4u;
      if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(10 + ch - 'a');
      else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(10 + ch - 'A');
      else {
        err = "invalid hex digit in \\uXXXX escape";
        return false;
      }
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= src_.size() || src_[pos_] != '"') {
      err = "expected '\"' for JSON string";
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < src_.size()) {
      const char c = src_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20u) {
        err = "unescaped control character in JSON string";
        return false;
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= src_.size()) {
        err = "truncated escape in JSON string";
        return false;
      }
      const char esc = src_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!read_hex4(cp, err)) return false;
          if (cp >= 0xd800u && cp <= 0xdbffu) {
            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
              pos_ += 2;
              uint32_t lo = 0;
              if (!read_hex4(lo, err)) return false;
              if (lo >= 0xdc00u && lo <= 0xdfffu) {
                cp = 0x10000u + (((cp - 0xd800u) << 10u) | (lo - 0xdc00u));
              }
            }
          }
          append_utf8(out, cp);
          break;
        }
        default:
          err = std::string("invalid JSON escape sequence \\") + esc;
          return false;
      }
    }
    err = "unterminated JSON string";
    return false;
  }

  bool parse_array(JsonValue& out, int32_t depth, std::string& err) {
    ++pos_;  // '['
    JsonValue::Array arr;
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      out.data = std::move(arr);
      return true;
    }
    while (true) {
      JsonValue elem;
      if (!parse_value(elem, depth, err)) return false;
      arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= src_.size()) {
        err = "unterminated JSON array";
        return false;
      }
      if (src_[pos_] == ']') {
        ++pos_;
        out.data = std::move(arr);
        return true;
      }
      if (src_[pos_] != ',') {
        err = "expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  bool parse_object(JsonValue& out, int32_t depth, std::string& err) {
    ++pos_;  // '{'
    JsonValue::Object obj;
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      out.data = std::move(obj);
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') {
        err = "expected ':' after JSON object key '" + key + "'";
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth, err)) return false;
      obj[std::move(key)] = std::move(val);
      skip_ws();
      if (pos_ >= src_.size()) {
        err = "unterminated JSON object";
        return false;
      }
      if (src_[pos_] == '}') {
        ++pos_;
        out.data = std::move(obj);
        return true;
      }
      if (src_[pos_] != ',') {
        err = "expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  std::string_view src_;
  size_t pos_{0};
};

inline bool read_text_file(const std::string& path, std::string& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "cannot open file '" + path + "'";
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    err = "failed reading file '" + path + "'";
    return false;
  }
  out = ss.str();
  return true;
}

inline bool file_exists(const std::string& path) noexcept {
  struct stat st{};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

[[nodiscard]] inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31u);
}

}  // namespace detail

inline bool parse_json(std::string_view src, JsonValue& out, std::string& err) {
  detail::JsonParser parser(src);
  return parser.parse(out, err);
}

// ---------------------------------------------------------------------------
// SoloSpec Configuration & PEFT Adapter Config
// ---------------------------------------------------------------------------

struct SoloSpecConfig {
  int32_t block_size = 16;          // Draft block width B (pending + B-1 drafts, max 32)
  int32_t verify_nodes = kMaxTreeNodes;  // Max verify tree nodes N <= 16 (1 anchor + 15 proposals)
  int32_t mask_token_id = 0;        // Configurable mask token ID
  int32_t carry_top_k = 8;          // Verifier top-k for soft-embedding carry
  int32_t draft_shared_experts = 8; // Block-shared MoE expert count Ke; 0 = native routing
  float draft_shared_eta = 0.8f;    // Gate renormalization exponent
  bool draft_single_loop = true;    // Single loop pass for looped MoE drafter
  BidirRelBiasMode bidir_rel_bias_mode = BidirRelBiasMode::Zero;
  int32_t litetree_top_k = 20;
  float hedge_weight = 0.5f;
  std::vector<float> depth_weights{};    // Optional explicit depth weights nu[0..B-1]
  std::vector<int32_t> draft_layer_ids{};  // Optional subset of physical layer IDs for draft pass (empty = all layers)
  bool tail_fusion = false;                // House Tail Hidden-Fusion SoloSpec enabled
  std::vector<int32_t> tap_layers{};       // Strictly increasing verifier tap layer IDs [l_0..l_{K-1}]
  int32_t fusion_dim = 0;                  // Bottleneck dim R for [K*D -> R -> D]
  float fusion_eps = 1e-5f;                // RMSNorm epsilon for per-tap and output norms
  bool per_layer_mix = false;              // Optional per-layer slot conv + context re-injection
  int32_t bridge_layer_idx = -1;           // Optional Core->Readout bridge draft-layer idx (-1 = off)
  int32_t bridge_dim = 0;                  // Optional Core->Readout bridge bottleneck dim (0 = off)

  [[nodiscard]] static bool validate_layer_id_list(
      const std::vector<int32_t>& ids,
      int32_t num_layers,
      std::string_view field_name,
      std::string& err) {
    if (ids.empty()) return true;
    if (num_layers <= 0) {
      err = std::string(field_name) + " requires num_layers > 0";
      return false;
    }
    int32_t prev = -1;
    for (size_t i = 0; i < ids.size(); ++i) {
      const int32_t id = ids[i];
      if (id < 0 || id >= num_layers) {
        err = std::string(field_name) + "[" + std::to_string(i) + "]=" + std::to_string(id) +
              " out of range [0, " + std::to_string(num_layers - 1) + "]";
        return false;
      }
      if (id <= prev) {
        err = std::string(field_name) + " must be strictly increasing";
        return false;
      }
      prev = id;
    }
    return true;
  }

  [[nodiscard]] bool validate_draft_layer_ids(int32_t num_layers, std::string& err) const {
    return validate_layer_id_list(draft_layer_ids, num_layers, "draft_layer_ids", err);
  }

  [[nodiscard]] bool validate_tap_layers(int32_t num_layers, std::string& err) const {
    return validate_layer_id_list(tap_layers, num_layers, "tap_layers", err);
  }

  [[nodiscard]] bool valid() const noexcept {
    if (block_size < 2 || block_size > kMaxBlockSize) return false;
    if (verify_nodes < 1 || verify_nodes > kMaxTreeNodes) return false;
    if (mask_token_id < 0) return false;
    if (carry_top_k < 0 || carry_top_k > kMaxCarryTopK) return false;
    if (draft_shared_experts < 0) return false;
    if (!std::isfinite(draft_shared_eta) || draft_shared_eta <= 0.0f) return false;
    if (litetree_top_k < 1) return false;
    if (!std::isfinite(hedge_weight) || hedge_weight < 0.0f || hedge_weight > 1.0f) return false;
    if (!depth_weights.empty() && static_cast<int32_t>(depth_weights.size()) < block_size) {
      return false;
    }
    int32_t prev_layer = -1;
    for (int32_t id : draft_layer_ids) {
      if (id < 0 || id <= prev_layer) return false;
      prev_layer = id;
    }
    if (tail_fusion) {
      if (tap_layers.empty()) return false;
      int32_t prev_tap = -1;
      for (int32_t id : tap_layers) {
        if (id < 0 || id <= prev_tap) return false;
        prev_tap = id;
      }
      if (fusion_dim < 0) return false;
      if (!std::isfinite(fusion_eps) || fusion_eps <= 0.0f) return false;
    }
    return true;
  }
};

struct PeftAdapterConfig {
  int32_t rank = 0;
  float lora_alpha = 0.0f;
  std::string peft_type{"LORA"};
  std::string bias{"none"};
  std::vector<std::string> target_modules{};
  bool use_rslora = false;

  [[nodiscard]] float scale() const noexcept {
    if (rank <= 0) return 1.0f;
    if (use_rslora) {
      return lora_alpha / std::sqrt(static_cast<float>(rank));
    }
    return lora_alpha / static_cast<float>(rank);
  }
};

inline bool parse_solospec_config_json(
    std::string_view json_text,
    SoloSpecConfig& out,
    std::string& err) {
  JsonValue root;
  if (!parse_json(json_text, root, err)) return false;
  if (!root.is_object()) {
    err = "solospec_config.json root must be a JSON object";
    return false;
  }

  const auto read_i32 = [&](std::string_view key, int32_t& dst) -> bool {
    if (const auto* v = root.find(key)) {
      const auto iv = v->as_i64();
      if (!iv || *iv < std::numeric_limits<int32_t>::min() ||
          *iv > std::numeric_limits<int32_t>::max()) {
        err = "invalid integer for solospec_config key '" + std::string(key) + "'";
        return false;
      }
      dst = static_cast<int32_t>(*iv);
    }
    return true;
  };
  const auto read_f32 = [&](std::string_view key, float& dst) -> bool {
    if (const auto* v = root.find(key)) {
      const auto dv = v->as_double();
      if (!dv || !std::isfinite(*dv) || std::fabs(*dv) > std::numeric_limits<float>::max()) {
        err = "invalid float for solospec_config key '" + std::string(key) + "'";
        return false;
      }
      dst = static_cast<float>(*dv);
    }
    return true;
  };
  const auto read_bool = [&](std::string_view key, bool& dst) -> bool {
    if (const auto* v = root.find(key)) {
      const auto bv = v->as_bool();
      if (!bv) {
        err = "invalid boolean for solospec_config key '" + std::string(key) + "'";
        return false;
      }
      dst = *bv;
    }
    return true;
  };
  const auto read_id_list = [&](std::string_view key, std::vector<int32_t>& dst) -> bool {
    if (const auto* v = root.find(key)) {
      if (v->is_null()) {
        dst.clear();
        return true;
      }
      const auto* arr = v->as_array();
      if (!arr) {
        err = std::string(key) + " must be a JSON array";
        return false;
      }
      std::vector<int32_t> ids{};
      ids.reserve(arr->size());
      int32_t prev = -1;
      for (const auto& elem : *arr) {
        const auto iv = elem.as_i64();
        if (!iv || *iv < 0 || *iv > std::numeric_limits<int32_t>::max()) {
          err = std::string(key) + " elements must be non-negative 32-bit integers";
          return false;
        }
        const auto id = static_cast<int32_t>(*iv);
        if (id <= prev) {
          err = std::string(key) + " must be strictly increasing";
          return false;
        }
        ids.push_back(id);
        prev = id;
      }
      dst = std::move(ids);
    }
    return true;
  };

  if (!read_i32("block_size", out.block_size)) return false;
  if (!read_i32("verify_nodes", out.verify_nodes)) return false;
  if (!read_i32("mask_token_id", out.mask_token_id)) return false;
  if (!read_i32("carry_top_k", out.carry_top_k)) return false;
  if (!read_i32("draft_shared_experts", out.draft_shared_experts)) return false;
  if (!read_f32("draft_shared_eta", out.draft_shared_eta)) return false;
  // Support nested Incubator schema: moe: { top_ke, renorm_eta }.
  if (const auto* moe_obj = root.find("moe")) {
    if (moe_obj->is_object()) {
      if (root.find("draft_shared_experts") == nullptr) {
        if (const auto* tk = moe_obj->find("top_ke")) {
          if (tk->is_null()) {
            out.draft_shared_experts = 0;
          } else if (const auto iv = tk->as_i64()) {
            out.draft_shared_experts = static_cast<int32_t>(*iv);
          } else {
            err = "invalid integer for solospec_config key 'moe.top_ke'";
            return false;
          }
        }
      }
      if (root.find("draft_shared_eta") == nullptr) {
        if (const auto* eta = moe_obj->find("renorm_eta")) {
          if (const auto dv = eta->as_double(); dv && std::isfinite(*dv)) {
            out.draft_shared_eta = static_cast<float>(*dv);
          } else {
            err = "invalid float for solospec_config key 'moe.renorm_eta'";
            return false;
          }
        }
      }
    }
  }
  if (!read_bool("draft_single_loop", out.draft_single_loop)) return false;
  if (!read_i32("litetree_top_k", out.litetree_top_k)) return false;
  if (!read_f32("hedge_weight", out.hedge_weight)) return false;

  const auto* bm = root.find("bidir_rel_bias_mode");
  if (!bm) bm = root.find("rel_bias_neg_mode");
  if (bm) {
    if (const auto s = bm->as_string()) {
      if (*s == "zero" || *s == "Zero" || *s == "ZERO") {
        out.bidir_rel_bias_mode = BidirRelBiasMode::Zero;
      } else if (*s == "abs_dist" || *s == "AbsDist" || *s == "abs" || *s == "ABS_DIST") {
        out.bidir_rel_bias_mode = BidirRelBiasMode::AbsDist;
      } else {
        err = "unsupported bidir_rel_bias_mode: " + std::string(*s);
        return false;
      }
    } else if (const auto iv = bm->as_i64()) {
      if (*iv == 0) out.bidir_rel_bias_mode = BidirRelBiasMode::Zero;
      else if (*iv == 1) out.bidir_rel_bias_mode = BidirRelBiasMode::AbsDist;
      else {
        err = "invalid integer bidir_rel_bias_mode";
        return false;
      }
    } else {
      err = "bidir_rel_bias_mode must be a string or integer";
      return false;
    }
  }

  if (const auto* dw = root.find("depth_weights")) {
    const auto* arr = dw->as_array();
    if (!arr) {
      err = "depth_weights must be a JSON array";
      return false;
    }
    out.depth_weights.clear();
    out.depth_weights.reserve(arr->size());
    for (const auto& elem : *arr) {
      const auto d = elem.as_double();
      if (!d || !std::isfinite(*d) || *d < 0.0) {
        err = "depth_weights elements must be non-negative finite numbers";
        return false;
      }
      out.depth_weights.push_back(static_cast<float>(*d));
    }
  }

  if (!read_id_list("draft_layer_ids", out.draft_layer_ids)) return false;
  if (!read_id_list("tap_layers", out.tap_layers)) return false;
  if (!read_bool("tail_fusion", out.tail_fusion)) return false;
  if (!read_i32("fusion_dim", out.fusion_dim)) return false;
  if (!read_f32("fusion_eps", out.fusion_eps)) return false;
  if (out.tail_fusion && out.tap_layers.empty()) {
    err = "tail_fusion requires tap_layers";
    return false;
  }
  if (out.fusion_dim < 0) {
    err = "fusion_dim must be non-negative";
    return false;
  }
  if (!std::isfinite(out.fusion_eps) || out.fusion_eps <= 0.0f) {
    err = "fusion_eps must be positive and finite";
    return false;
  }
  if (const auto* plm = root.find("per_layer_mix")) {
    if (const auto bv = plm->as_bool()) out.per_layer_mix = *bv;
  }
  if (const auto* bli = root.find("bridge_layer_idx")) {
    if (const auto iv = bli->as_i64()) out.bridge_layer_idx = static_cast<int32_t>(*iv);
  }
  if (const auto* bd = root.find("bridge_dim")) {
    if (const auto iv = bd->as_i64()) out.bridge_dim = static_cast<int32_t>(*iv);
  }

  if (!out.valid()) {
    err = "parsed SoloSpecConfig failed contract validation";
    return false;
  }
  return true;
}

inline bool parse_peft_adapter_config_json(
    std::string_view json_text,
    PeftAdapterConfig& out,
    std::string& err) {
  JsonValue root;
  if (!parse_json(json_text, root, err)) return false;
  if (!root.is_object()) {
    err = "adapter_config.json root must be a JSON object";
    return false;
  }

  const auto* r_val = root.find("r");
  if (!r_val) {
    err = "adapter_config.json missing required key 'r'";
    return false;
  }
  const auto r_i64 = r_val->as_i64();
  if (!r_i64 || *r_i64 <= 0 || *r_i64 > 4096) {
    err = "adapter_config.json has invalid LoRA rank 'r'";
    return false;
  }
  out.rank = static_cast<int32_t>(*r_i64);

  if (const auto* a_val = root.find("lora_alpha")) {
    const auto a_d = a_val->as_double();
    if (!a_d || !std::isfinite(*a_d)) {
      err = "adapter_config.json has invalid 'lora_alpha'";
      return false;
    }
    out.lora_alpha = static_cast<float>(*a_d);
  } else {
    out.lora_alpha = static_cast<float>(out.rank);
  }

  if (const auto* pt = root.find("peft_type")) {
    if (const auto s = pt->as_string()) out.peft_type = std::string(*s);
  }
  if (const auto* b = root.find("bias")) {
    if (const auto s = b->as_string()) out.bias = std::string(*s);
  }
  if (const auto* rs = root.find("use_rslora")) {
    if (const auto bv = rs->as_bool()) out.use_rslora = *bv;
  }
  if (const auto* tm = root.find("target_modules")) {
    out.target_modules.clear();
    if (const auto* arr = tm->as_array()) {
      for (const auto& elem : *arr) {
        if (const auto s = elem.as_string()) {
          out.target_modules.emplace_back(*s);
        }
      }
    } else if (const auto s = tm->as_string()) {
      out.target_modules.emplace_back(*s);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. Clean-Room Safetensors Reader & SoloSpec LoRA Adapter Loader
// ---------------------------------------------------------------------------

enum class SafetensorsDtype : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  I8 = 3,
  U8 = 4,
  I16 = 5,
  I32 = 6,
  I64 = 7,
  F64 = 8,
  Q8_0 = 9,
  U32 = 10,
  Unknown = 255,
};

[[nodiscard]] inline SafetensorsDtype parse_safetensors_dtype(std::string_view s) noexcept {
  if (s == "F32") return SafetensorsDtype::F32;
  if (s == "F16") return SafetensorsDtype::F16;
  if (s == "BF16") return SafetensorsDtype::BF16;
  if (s == "I8") return SafetensorsDtype::I8;
  if (s == "U8") return SafetensorsDtype::U8;
  if (s == "I16") return SafetensorsDtype::I16;
  if (s == "I32") return SafetensorsDtype::I32;
  if (s == "U32") return SafetensorsDtype::U32;
  if (s == "I64") return SafetensorsDtype::I64;
  if (s == "F64") return SafetensorsDtype::F64;
  if (s == "Q8_0") return SafetensorsDtype::Q8_0;
  return SafetensorsDtype::Unknown;
}

[[nodiscard]] constexpr size_t safetensors_dtype_elem_bytes(SafetensorsDtype dt) noexcept {
  switch (dt) {
    case SafetensorsDtype::I8:
    case SafetensorsDtype::U8:
      return 1;
    case SafetensorsDtype::F16:
    case SafetensorsDtype::BF16:
    case SafetensorsDtype::I16:
      return 2;
    case SafetensorsDtype::F32:
    case SafetensorsDtype::I32:
    case SafetensorsDtype::U32:
      return 4;
    case SafetensorsDtype::I64:
    case SafetensorsDtype::F64:
      return 8;
    case SafetensorsDtype::Q8_0:
    case SafetensorsDtype::Unknown:
      return 0;
  }
  return 0;
}

struct SafetensorsTensorView {
  std::string name;
  SafetensorsDtype dtype{SafetensorsDtype::Unknown};
  std::vector<int64_t> shape;
  size_t data_offset_begin{0};
  size_t data_offset_end{0};
  const uint8_t* data{nullptr};

  [[nodiscard]] size_t n_bytes() const noexcept {
    return data_offset_end >= data_offset_begin ? (data_offset_end - data_offset_begin) : 0;
  }

  [[nodiscard]] std::span<const uint8_t> bytes() const noexcept {
    return {data, n_bytes()};
  }

  [[nodiscard]] bool valid() const noexcept { return data != nullptr; }
};

class SafetensorsView {
 public:
  static constexpr uint64_t kMaxHeaderBytes = 100ull * 1024ull * 1024ull;

  SafetensorsView() = default;
  ~SafetensorsView() { unmap(); }

  SafetensorsView(const SafetensorsView&) = delete;
  SafetensorsView& operator=(const SafetensorsView&) = delete;

  SafetensorsView(SafetensorsView&& other) noexcept
      : mmap_base_(std::exchange(other.mmap_base_, nullptr)),
        mmap_size_(std::exchange(other.mmap_size_, 0)),
        owned_buf_(std::move(other.owned_buf_)),
        header_bytes_(std::exchange(other.header_bytes_, 0)),
        tensors_(std::move(other.tensors_)),
        tensor_index_(std::move(other.tensor_index_)),
        metadata_(std::move(other.metadata_)) {}

  SafetensorsView& operator=(SafetensorsView&& other) noexcept {
    if (this != &other) {
      unmap();
      mmap_base_ = std::exchange(other.mmap_base_, nullptr);
      mmap_size_ = std::exchange(other.mmap_size_, 0);
      owned_buf_ = std::move(other.owned_buf_);
      header_bytes_ = std::exchange(other.header_bytes_, 0);
      tensors_ = std::move(other.tensors_);
      tensor_index_ = std::move(other.tensor_index_);
      metadata_ = std::move(other.metadata_);
    }
    return *this;
  }

  static bool open(const std::string& path, SafetensorsView& out, std::string& err) {
    out.reset();
    if (path.empty()) {
      err = "safetensors path must not be empty";
      return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      err = "cannot open safetensors file '" + path + "': " + std::strerror(errno);
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      const int e = errno;
      ::close(fd);
      err = "fstat failed on safetensors file '" + path + "': " + std::strerror(e);
      return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 8) {
      ::close(fd);
      err = "safetensors file is invalid or smaller than 8-byte header: " + path;
      return false;
    }
    const auto fsz = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    const int e = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
      err = "mmap failed on safetensors file '" + path + "': " + std::strerror(e);
      return false;
    }
    out.mmap_base_ = static_cast<const uint8_t*>(ptr);
    out.mmap_size_ = fsz;
    if (!out.parse_span({out.mmap_base_, out.mmap_size_}, err)) {
      out.reset();
      return false;
    }
    return true;
  }

  static bool from_memory(std::span<const uint8_t> bytes, SafetensorsView& out, std::string& err) {
    out.reset();
    return out.parse_span(bytes, err);
  }

  static bool from_owned_buffer(std::vector<uint8_t> bytes, SafetensorsView& out, std::string& err) {
    out.reset();
    out.owned_buf_ = std::move(bytes);
    if (!out.parse_span({out.owned_buf_.data(), out.owned_buf_.size()}, err)) {
      out.reset();
      return false;
    }
    return true;
  }

  void reset() noexcept {
    unmap();
    owned_buf_.clear();
    header_bytes_ = 0;
    tensors_.clear();
    tensor_index_.clear();
    metadata_.clear();
  }

  [[nodiscard]] const std::vector<SafetensorsTensorView>& tensors() const noexcept { return tensors_; }
  [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept {
    return metadata_;
  }
  [[nodiscard]] size_t header_bytes() const noexcept { return header_bytes_; }

  [[nodiscard]] const SafetensorsTensorView* find_tensor(std::string_view name) const noexcept {
    const auto it = tensor_index_.find(std::string(name));
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
  }

 private:
  void unmap() noexcept {
    if (mmap_base_ != nullptr && mmap_size_ > 0) {
      ::munmap(const_cast<uint8_t*>(mmap_base_), mmap_size_);
    }
    mmap_base_ = nullptr;
    mmap_size_ = 0;
  }

  bool parse_span(std::span<const uint8_t> buf, std::string& err) {
    if (buf.size() < 8) {
      err = "safetensors buffer smaller than 8-byte header length";
      return false;
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, buf.data(), sizeof(uint64_t));
    if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > buf.size() - 8) {
      err = "invalid safetensors header length";
      return false;
    }
    header_bytes_ = static_cast<size_t>(hlen);
    const std::string_view header_json(
        reinterpret_cast<const char*>(buf.data() + 8), header_bytes_);
    JsonValue root;
    if (!parse_json(header_json, root, err)) {
      err = "failed parsing safetensors header JSON: " + err;
      return false;
    }
    const auto* obj = root.as_object();
    if (!obj) {
      err = "safetensors header JSON must be an object";
      return false;
    }

    const size_t payload_offset = 8u + header_bytes_;
    const size_t payload_bytes = buf.size() - payload_offset;
    const uint8_t* payload_base = buf.data() + payload_offset;

    tensors_.reserve(obj->size());
    tensor_index_.reserve(obj->size());

    for (const auto& [name, entry] : *obj) {
      if (name == "__metadata__") {
        if (const auto* meta_obj = entry.as_object()) {
          for (const auto& [mk, mv] : *meta_obj) {
            if (const auto ms = mv.as_string()) {
              metadata_[mk] = std::string(*ms);
            }
          }
        }
        continue;
      }

      if (!entry.is_object()) {
        err = "safetensors tensor entry must be an object: " + name;
        return false;
      }
      const auto* dt_val = entry.find("dtype");
      const auto* shape_val = entry.find("shape");
      const auto* off_val = entry.find("data_offsets");
      if (!dt_val || !shape_val || !off_val) {
        err = "safetensors entry missing dtype/shape/data_offsets: " + name;
        return false;
      }
      const auto dt_str = dt_val->as_string();
      const auto* shape_arr = shape_val->as_array();
      const auto* off_arr = off_val->as_array();
      if (!dt_str || !shape_arr || !off_arr || off_arr->size() != 2) {
        err = "malformed safetensors entry fields for: " + name;
        return false;
      }

      SafetensorsTensorView tv;
      tv.name = name;
      tv.dtype = parse_safetensors_dtype(*dt_str);
      if (tv.dtype == SafetensorsDtype::Unknown) {
        err = "unsupported safetensors dtype '" + std::string(*dt_str) + "' for: " + name;
        return false;
      }

      tv.shape.reserve(shape_arr->size());
      uint64_t elem_count = 1;
      for (const auto& dv : *shape_arr) {
        const auto d_i64 = dv.as_i64();
        if (!d_i64 || *d_i64 < 0) {
          err = "invalid safetensors shape dimension for: " + name;
          return false;
        }
        const auto u = static_cast<uint64_t>(*d_i64);
        if (u > 0 && elem_count > std::numeric_limits<uint64_t>::max() / u) {
          err = "safetensors element count overflow for: " + name;
          return false;
        }
        elem_count *= u;
        tv.shape.push_back(*d_i64);
      }

      const auto b_i64 = (*off_arr)[0].as_i64();
      const auto e_i64 = (*off_arr)[1].as_i64();
      if (!b_i64 || !e_i64 || *b_i64 < 0 || *e_i64 < *b_i64) {
        err = "invalid safetensors data_offsets for: " + name;
        return false;
      }
      const auto ob = static_cast<size_t>(*b_i64);
      const auto oe = static_cast<size_t>(*e_i64);
      if (oe > payload_bytes) {
        err = "safetensors data_offsets exceed file payload for: " + name;
        return false;
      }
      const size_t span_bytes = oe - ob;

      if (tv.dtype == SafetensorsDtype::Q8_0) {
        if (tv.shape.empty() || tv.shape.back() <= 0 ||
            (static_cast<size_t>(tv.shape.back()) % quant::kQ8_0BlockElems) != 0) {
          err = "safetensors Q8_0 tensor inner dim must be divisible by 32: " + name;
          return false;
        }
        const size_t inner = static_cast<size_t>(tv.shape.back());
        const size_t rows = static_cast<size_t>(elem_count / inner);
        const size_t expected = rows * quant_row_bytes(VellumQuantFormat::Q8_0, inner);
        if (span_bytes != expected) {
          err = "safetensors Q8_0 byte size mismatch for: " + name;
          return false;
        }
      } else {
        const size_t esz = safetensors_dtype_elem_bytes(tv.dtype);
        if (esz == 0 || elem_count > std::numeric_limits<size_t>::max() / esz) {
          err = "safetensors byte size overflow for: " + name;
          return false;
        }
        const size_t expected = static_cast<size_t>(elem_count) * esz;
        if (span_bytes != expected) {
          err = "safetensors byte size mismatch for: " + name;
          return false;
        }
      }

      tv.data_offset_begin = ob;
      tv.data_offset_end = oe;
      tv.data = payload_base + ob;
      tensor_index_[tv.name] = tensors_.size();
      tensors_.push_back(std::move(tv));
    }
    return true;
  }

  const uint8_t* mmap_base_{nullptr};
  size_t mmap_size_{0};
  std::vector<uint8_t> owned_buf_;
  size_t header_bytes_{0};
  std::vector<SafetensorsTensorView> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
  std::unordered_map<std::string, std::string> metadata_;
};

// ---------------------------------------------------------------------------
// LoRA Adapter Weights, Tensor Name Mapping, Quantization & Host Apply
// ---------------------------------------------------------------------------

enum class LoraWeightDtype : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  Q8_0 = 3,
  I8 = 4,
};

[[nodiscard]] inline std::optional<LoraWeightDtype> safetensors_to_lora_dtype(
    SafetensorsDtype dt) noexcept {
  switch (dt) {
    case SafetensorsDtype::F32: return LoraWeightDtype::F32;
    case SafetensorsDtype::F16: return LoraWeightDtype::F16;
    case SafetensorsDtype::BF16: return LoraWeightDtype::BF16;
    case SafetensorsDtype::Q8_0: return LoraWeightDtype::Q8_0;
    case SafetensorsDtype::I8: return LoraWeightDtype::I8;
    default: return std::nullopt;
  }
}

[[nodiscard]] inline std::optional<LoraWeightDtype> vellum_to_lora_dtype(
    VellumQuantFormat fmt) noexcept {
  switch (fmt) {
    case VellumQuantFormat::F32: return LoraWeightDtype::F32;
    case VellumQuantFormat::F16: return LoraWeightDtype::F16;
    case VellumQuantFormat::BF16: return LoraWeightDtype::BF16;
    case VellumQuantFormat::Q8_0: return LoraWeightDtype::Q8_0;
    default: return std::nullopt;
  }
}

struct LoraSiteWeights {
  bool present = false;
  int32_t rank = 0;
  int32_t in_dim = 0;
  int32_t out_dim = 0;
  float scale = 1.0f;

  // lora_a is row-major [rank, in_dim]
  LoraWeightDtype a_dtype{LoraWeightDtype::F32};
  const uint8_t* a_data{nullptr};
  size_t a_bytes{0};

  // lora_b is row-major [out_dim, rank]
  LoraWeightDtype b_dtype{LoraWeightDtype::F32};
  const uint8_t* b_data{nullptr};
  size_t b_bytes{0};

  // Optional owned storage after host-side FP16/Q8_0 conversion.
  std::vector<uint8_t> owned_a;
  std::vector<uint8_t> owned_b;

  [[nodiscard]] bool complete() const noexcept {
    return present && rank > 0 && in_dim > 0 && out_dim > 0 &&
           a_data != nullptr && a_bytes > 0 && b_data != nullptr && b_bytes > 0;
  }

  [[nodiscard]] std::span<const uint8_t> lora_a_bytes() const noexcept { return {a_data, a_bytes}; }
  [[nodiscard]] std::span<const uint8_t> lora_b_bytes() const noexcept { return {b_data, b_bytes}; }
};

struct LoraLayerWeights {
  std::array<LoraSiteWeights, kLoraTargetProjCount> projs{};
};

// Host row decode helper supporting F32, F16, BF16, Q8_0, and I8.
[[nodiscard]] inline bool decode_lora_row_f32(
    const uint8_t* src,
    size_t src_bytes,
    LoraWeightDtype dtype,
    int32_t row_idx,
    int32_t cols,
    float* dst) noexcept {
  if (!src || !dst || row_idx < 0 || cols <= 0) return false;
  const auto r = static_cast<size_t>(row_idx);
  const auto c = static_cast<size_t>(cols);
  switch (dtype) {
    case LoraWeightDtype::F32: {
      const size_t row_bytes = c * sizeof(float);
      if ((r + 1u) * row_bytes > src_bytes) return false;
      std::memcpy(dst, src + r * row_bytes, row_bytes);
      return true;
    }
    case LoraWeightDtype::F16: {
      const size_t row_bytes = c * 2u;
      if ((r + 1u) * row_bytes > src_bytes) return false;
      quant::dequant_f16_row(src + r * row_bytes, dst, c);
      return true;
    }
    case LoraWeightDtype::BF16: {
      const size_t row_bytes = c * 2u;
      if ((r + 1u) * row_bytes > src_bytes) return false;
      quant::dequant_bf16_row(src + r * row_bytes, dst, c);
      return true;
    }
    case LoraWeightDtype::Q8_0: {
      const size_t row_bytes = quant_row_bytes(VellumQuantFormat::Q8_0, c);
      if (row_bytes == 0 || (r + 1u) * row_bytes > src_bytes) return false;
      return quant::dequant_q8_0_row(src + r * row_bytes, dst, c);
    }
    case LoraWeightDtype::I8: {
      const size_t row_bytes = c;
      if ((r + 1u) * row_bytes > src_bytes) return false;
      const auto* q = reinterpret_cast<const int8_t*>(src + r * row_bytes);
      for (size_t i = 0; i < c; ++i) dst[i] = static_cast<float>(q[i]);
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool encode_matrix_fp16(
    const float* src,
    int32_t rows,
    int32_t cols,
    std::vector<uint8_t>& dst) {
  if (!src || rows <= 0 || cols <= 0) return false;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  dst.resize(total * 2u);
  for (size_t i = 0; i < total; ++i) {
    quant::store_le16(dst.data() + 2u * i, quant::f32_to_f16(src[i]));
  }
  return true;
}

[[nodiscard]] inline bool encode_matrix_q8_0(
    const float* src,
    int32_t rows,
    int32_t cols,
    std::vector<uint8_t>& dst) {
  if (!src || rows <= 0 || cols <= 0) return false;
  if ((static_cast<size_t>(cols) % quant::kQ8_0BlockElems) != 0) return false;
  const size_t nb_per_row = static_cast<size_t>(cols) / quant::kQ8_0BlockElems;
  const size_t row_bytes = nb_per_row * quant::kQ8_0BlockBytes;
  dst.resize(static_cast<size_t>(rows) * row_bytes);
  for (int32_t r = 0; r < rows; ++r) {
    const float* row_src = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
    uint8_t* row_dst = dst.data() + static_cast<size_t>(r) * row_bytes;
    for (size_t b = 0; b < nb_per_row; ++b) {
      quant::quantize_q8_0_block(
          row_src + b * quant::kQ8_0BlockElems,
          row_dst + b * quant::kQ8_0BlockBytes);
    }
  }
  return true;
}

// Host reference LoRA forward: out[M, out_dim] += scale * (x[M, in_dim] @ A^T) @ B^T
// where A is [rank, in_dim] and B is [out_dim, rank].
[[nodiscard]] inline bool apply_lora_host(
    const float* x,
    float* out,
    int32_t M,
    int32_t in_dim,
    int32_t out_dim,
    const LoraSiteWeights& site) {
  if (!x || !out || M <= 0 || !site.complete()) return false;
  if (site.in_dim != in_dim || site.out_dim != out_dim) return false;

  const int32_t r = site.rank;
  std::vector<float> a_mat(static_cast<size_t>(r) * static_cast<size_t>(in_dim));
  for (int32_t k = 0; k < r; ++k) {
    if (!decode_lora_row_f32(
            site.a_data, site.a_bytes, site.a_dtype, k, in_dim,
            a_mat.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim))) {
      return false;
    }
  }

  std::vector<float> b_mat(static_cast<size_t>(out_dim) * static_cast<size_t>(r));
  for (int32_t o = 0; o < out_dim; ++o) {
    if (!decode_lora_row_f32(
            site.b_data, site.b_bytes, site.b_dtype, o, r,
            b_mat.data() + static_cast<size_t>(o) * static_cast<size_t>(r))) {
      return false;
    }
  }

  std::vector<double> mid(static_cast<size_t>(r), 0.0);
  const double sc = static_cast<double>(site.scale);
  for (int32_t m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
    for (int32_t k = 0; k < r; ++k) {
      const float* ak = a_mat.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
      double acc = 0.0;
      for (int32_t i = 0; i < in_dim; ++i) {
        acc += static_cast<double>(xm[i]) * static_cast<double>(ak[i]);
      }
      mid[static_cast<size_t>(k)] = acc;
    }
    float* ym = out + static_cast<size_t>(m) * static_cast<size_t>(out_dim);
    for (int32_t o = 0; o < out_dim; ++o) {
      const float* bo = b_mat.data() + static_cast<size_t>(o) * static_cast<size_t>(r);
      double acc = 0.0;
      for (int32_t k = 0; k < r; ++k) {
        acc += mid[static_cast<size_t>(k)] * static_cast<double>(bo[k]);
      }
      ym[o] += static_cast<float>(sc * acc);
    }
  }
  return true;
}

namespace detail {

struct ParsedLoraTensorName {
  int32_t phys_layer{-1};
  LoraTargetProj proj{LoraTargetProj::Count};
  bool is_b{false};
};

inline std::vector<std::string_view> split_dot(std::string_view s) {
  std::vector<std::string_view> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t dot = s.find('.', pos);
    if (dot == std::string_view::npos) {
      out.push_back(s.substr(pos));
      break;
    }
    out.push_back(s.substr(pos, dot - pos));
    pos = dot + 1;
  }
  return out;
}

inline std::optional<int32_t> parse_nonneg_int(std::string_view s) noexcept {
  if (s.empty()) return std::nullopt;
  int64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return std::nullopt;
    v = v * 10 + (c - '0');
    if (v > 65535) return std::nullopt;
  }
  return static_cast<int32_t>(v);
}

// Parses PEFT / HuggingFace / TML / GGUF LoRA tensor names into (phys_layer, proj, is_b).
inline std::optional<ParsedLoraTensorName> parse_lora_tensor_name(std::string_view name) {
  const auto parts = split_dot(name);
  if (parts.size() < 3) return std::nullopt;

  // Distinguish MLP/FFN scope so mlp.gate_proj maps to FfnGate and never collides with attn Gate.
  bool in_mlp = false;
  for (const auto tok : parts) {
    if (tok == "mlp" || tok == "ffn" || tok == "moe" || tok == "experts" ||
        tok == "feed_forward" || tok == "block_sparse_moe") {
      in_mlp = true;
    }
  }

  // Detect A vs B role.
  int role = 0;  // 1 = A, 2 = B
  for (const auto tok : parts) {
    if (tok == "lora_A" || tok == "lora_a") role = 1;
    else if (tok == "lora_B" || tok == "lora_b") role = 2;
  }
  if (role == 0) return std::nullopt;

  // Detect layer index following "layers", "blk", "blocks", or "h".
  int32_t layer_idx = -1;
  for (size_t i = 0; i + 1 < parts.size(); ++i) {
    if (parts[i] == "layers" || parts[i] == "blk" || parts[i] == "blocks" || parts[i] == "h") {
      if (const auto idx = parse_nonneg_int(parts[i + 1])) {
        layer_idx = *idx;
        break;
      }
    }
  }
  if (layer_idx < 0) return std::nullopt;

  // Detect projection across all canonical PEFT / HF / TML / GGUF aliases (attn + FFN).
  LoraTargetProj proj = LoraTargetProj::Count;
  for (const auto tok : parts) {
    if (tok == "attn_q" || tok == "q_proj" || tok == "wq_du") {
      proj = LoraTargetProj::Q;
    } else if (tok == "attn_k" || tok == "k_proj" || tok == "wk_dv") {
      proj = LoraTargetProj::K;
    } else if (tok == "attn_v" || tok == "v_proj" || tok == "wv_dv") {
      proj = LoraTargetProj::V;
    } else if (tok == "attn_output" || tok == "o_proj" || tok == "wo_ud") {
      proj = LoraTargetProj::O;
    } else if (tok == "attn_rel" || tok == "r_proj" || tok == "rel_proj" || tok == "wr_du" ||
               tok == "relative_position_bias") {
      proj = LoraTargetProj::Rel;
    } else if (tok == "attn_gate" || tok == "gate_attn") {
      proj = LoraTargetProj::Gate;
    } else if (tok == "ffn_gate" || tok == "mlp_gate") {
      proj = LoraTargetProj::FfnGate;
    } else if (tok == "ffn_up" || tok == "mlp_up" || tok == "up_proj") {
      proj = LoraTargetProj::FfnUp;
    } else if (tok == "ffn_down" || tok == "mlp_down" || tok == "down_proj") {
      proj = LoraTargetProj::FfnDown;
    } else if (tok == "gate_proj") {
      proj = in_mlp ? LoraTargetProj::FfnGate : LoraTargetProj::Gate;
    } else if (tok == "attn_sink_proj" || tok == "sink_proj") {
      proj = LoraTargetProj::Sink;
    }
  }
  if (proj == LoraTargetProj::Count) return std::nullopt;

  return ParsedLoraTensorName{layer_idx, proj, role == 2};
}

}  // namespace detail

struct TailFusionWeights {
  bool present = false;
  int32_t num_taps = 0;
  int32_t hidden_size = 0;
  int32_t fusion_dim = 0;
  int32_t block_size = 0;
  float eps = 1e-5f;

  // F32 weights matching House Tail Hidden-Fusion SoloSpec layout:
  std::vector<float> tap_norm_w;  // [num_taps * hidden_size]
  std::vector<float> fc_down;     // [fusion_dim, num_taps * hidden_size]
  std::vector<float> fc_up;       // [hidden_size, fusion_dim]
  std::vector<float> out_norm_w;  // [hidden_size]
  std::vector<float> pos_emb;     // [block_size, hidden_size]
  std::vector<float> slot_gate;         // [block_size, hidden_size]
  std::vector<float> slot_conv_w;       // [3, hidden_size] optional depthwise bidirectional slot mixer (0 = identity)
  int32_t num_draft_layers = 0;         // >0 when per-layer slot conv + context re-injection is present
  std::vector<float> layer_slot_conv_w; // [num_draft_layers * 3, hidden_size]
  std::vector<float> layer_ctx_gate;    // [num_draft_layers * block_size, hidden_size]
  int32_t bridge_layer_idx = -1;        // >=0 when Core->Readout residual bridge is active before draft layer li
  int32_t bridge_dim = 0;               // bridge bottleneck dim R_b
  std::vector<float> bridge_norm_w;     // [hidden_size]
  std::vector<float> bridge_down;       // [bridge_dim, hidden_size]
  std::vector<float> bridge_up;         // [hidden_size, bridge_dim]
  int32_t dyn_conv_rank = 0;            // >0 when DFlash-2-style GroupedDynamicCausalConv is active
  int32_t dyn_conv_group_size = 0;      // channel group size dividing hidden_size
  std::vector<float> dyn_conv_base;     // [num_draft_layers * 2, hidden_size] (bk0, bk1 per layer)
  std::vector<float> dyn_conv_down;     // [num_draft_layers * dyn_conv_rank, hidden_size]
  std::vector<float> dyn_conv_up;       // [num_draft_layers * 2 * n_groups, dyn_conv_rank]
  int32_t tap_window = 0;               // >0 when rolling multi-position TapCrossAttn is active
  int32_t tap_attn_heads = 0;           // H
  int32_t tap_attn_head_dim = 0;        // hd (d_tap = H * hd)
  std::vector<float> tap_attn_norm_w;   // [num_draft_layers, hidden_size]
  std::vector<float> tap_attn_q;        // [num_draft_layers * d_tap, hidden_size]
  std::vector<float> tap_attn_k;        // [num_draft_layers * d_tap, hidden_size]
  std::vector<float> tap_attn_v;        // [num_draft_layers * d_tap, hidden_size]
  std::vector<float> tap_attn_o;        // [num_draft_layers * hidden_size, d_tap]
  std::vector<float> tap_attn_rel_bias; // [num_draft_layers * H, tap_window + 16]

  [[nodiscard]] int32_t in_dim() const noexcept { return num_taps * hidden_size; }
  [[nodiscard]] int32_t tap_attn_dim() const noexcept { return tap_attn_heads * tap_attn_head_dim; }
  [[nodiscard]] int32_t dyn_conv_n_groups() const noexcept {
    return (dyn_conv_group_size > 0 && hidden_size > 0 && (hidden_size % dyn_conv_group_size) == 0)
               ? (hidden_size / dyn_conv_group_size)
               : 0;
  }
  [[nodiscard]] bool has_layer_mix() const noexcept {
    return num_draft_layers > 0 && !layer_slot_conv_w.empty() && !layer_ctx_gate.empty();
  }
  [[nodiscard]] bool has_bridge() const noexcept {
    return bridge_layer_idx >= 0 && bridge_dim > 0 && !bridge_norm_w.empty() &&
           !bridge_down.empty() && !bridge_up.empty();
  }
  [[nodiscard]] bool has_dyn_conv() const noexcept {
    return num_draft_layers > 0 && dyn_conv_rank > 0 && dyn_conv_n_groups() > 0 &&
           !dyn_conv_base.empty() && !dyn_conv_down.empty() && !dyn_conv_up.empty();
  }
  [[nodiscard]] bool has_tap_attn() const noexcept {
    return num_draft_layers > 0 && tap_window > 0 && tap_attn_heads > 0 &&
           tap_attn_head_dim > 0 && !tap_attn_norm_w.empty() &&
           !tap_attn_q.empty() && !tap_attn_k.empty() &&
           !tap_attn_v.empty() && !tap_attn_o.empty() && !tap_attn_rel_bias.empty();
  }

  [[nodiscard]] bool valid() const noexcept {
    if (!present || num_taps <= 0 || hidden_size <= 0 || fusion_dim <= 0 || block_size <= 0) {
      return false;
    }
    if (!std::isfinite(eps) || eps <= 0.0f) return false;
    const size_t in_d = static_cast<size_t>(num_taps) * static_cast<size_t>(hidden_size);
    const size_t d = static_cast<size_t>(hidden_size);
    const size_t r = static_cast<size_t>(fusion_dim);
    const size_t b = static_cast<size_t>(block_size);
    const bool lm_ok = (!has_layer_mix() && layer_slot_conv_w.empty() && layer_ctx_gate.empty()) ||
                       (num_draft_layers > 0 &&
                        layer_slot_conv_w.size() == static_cast<size_t>(num_draft_layers) * 3u * d &&
                        layer_ctx_gate.size() == static_cast<size_t>(num_draft_layers) * b * d);
    const bool br_ok = (!has_bridge() && bridge_norm_w.empty() && bridge_down.empty() && bridge_up.empty()) ||
                       (bridge_layer_idx >= 0 && bridge_dim > 0 &&
                        bridge_norm_w.size() == d &&
                        bridge_down.size() == static_cast<size_t>(bridge_dim) * d &&
                        bridge_up.size() == d * static_cast<size_t>(bridge_dim));
    const int32_t dc_ng = dyn_conv_n_groups();
    const bool dc_empty = dyn_conv_rank == 0 && dyn_conv_group_size == 0 &&
                          dyn_conv_base.empty() && dyn_conv_down.empty() && dyn_conv_up.empty();
    const bool dc_ok = dc_empty ||
                       (has_dyn_conv() &&
                        dyn_conv_base.size() == static_cast<size_t>(num_draft_layers) * 2u * d &&
                        dyn_conv_down.size() == static_cast<size_t>(num_draft_layers) *
                                                    static_cast<size_t>(dyn_conv_rank) * d &&
                        dyn_conv_up.size() == static_cast<size_t>(num_draft_layers) * 2u *
                                                  static_cast<size_t>(dc_ng) *
                                                  static_cast<size_t>(dyn_conv_rank));
    const bool ta_empty = tap_window == 0 && tap_attn_heads == 0 && tap_attn_head_dim == 0 &&
                          tap_attn_norm_w.empty() && tap_attn_q.empty() && tap_attn_k.empty() &&
                          tap_attn_v.empty() && tap_attn_o.empty() && tap_attn_rel_bias.empty();
    const size_t d_tap = static_cast<size_t>(tap_attn_dim());
    const size_t l_sz = static_cast<size_t>(std::max<int32_t>(0, num_draft_layers));
    const size_t h_sz = static_cast<size_t>(std::max<int32_t>(0, tap_attn_heads));
    const size_t rb_c = static_cast<size_t>(std::max<int32_t>(0, tap_window)) + 16u;
    const bool ta_ok = ta_empty ||
                       (has_tap_attn() &&
                        tap_attn_norm_w.size() == l_sz * d &&
                        tap_attn_q.size() == l_sz * d_tap * d &&
                        tap_attn_k.size() == l_sz * d_tap * d &&
                        tap_attn_v.size() == l_sz * d_tap * d &&
                        tap_attn_o.size() == l_sz * d * d_tap &&
                        tap_attn_rel_bias.size() == l_sz * h_sz * rb_c);
    return tap_norm_w.size() == in_d &&
           fc_down.size() == r * in_d &&
           fc_up.size() == d * r &&
           out_norm_w.size() == d &&
           pos_emb.size() == b * d &&
           slot_gate.size() == b * d &&
           (slot_conv_w.empty() || slot_conv_w.size() == 3u * d) &&
           lm_ok && br_ok && dc_ok && ta_ok;
  }

  // Shared TailFusion projection helper (f64 accumulation, non-centered RMSNorm).
  void compute_fused_ctx_d(const float* raw_taps, std::vector<double>& fused_ctx) const {
    const int32_t d = hidden_size;
    const int32_t k = num_taps;
    const int32_t in_d = k * d;
    const int32_t r = fusion_dim;
    const double eps_d = static_cast<double>(eps);

    auto rms_norm_w = [eps_d](const double* x, const float* w, int32_t n, double* y) {
      double ss = 0.0;
      for (int32_t i = 0; i < n; ++i) ss += x[i] * x[i];
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps_d);
      for (int32_t i = 0; i < n; ++i) y[i] = x[i] * inv * static_cast<double>(w[i]);
    };

    std::vector<double> tap_d(static_cast<size_t>(d));
    std::vector<double> normed_taps(static_cast<size_t>(in_d));
    for (int32_t ti = 0; ti < k; ++ti) {
      const size_t s = static_cast<size_t>(ti) * static_cast<size_t>(d);
      for (int32_t i = 0; i < d; ++i) tap_d[static_cast<size_t>(i)] = static_cast<double>(raw_taps[s + i]);
      rms_norm_w(tap_d.data(), tap_norm_w.data() + s, d, normed_taps.data() + s);
    }

    std::vector<double> h_act(static_cast<size_t>(r));
    for (int32_t ri = 0; ri < r; ++ri) {
      const float* row = fc_down.data() + static_cast<size_t>(ri) * static_cast<size_t>(in_d);
      double acc = 0.0;
      for (int32_t i = 0; i < in_d; ++i) acc += normed_taps[static_cast<size_t>(i)] * static_cast<double>(row[i]);
      const double sig = 1.0 / (1.0 + std::exp(-acc));
      h_act[static_cast<size_t>(ri)] = acc * sig;
    }

    std::vector<double> ctx_raw(static_cast<size_t>(d));
    for (int32_t di = 0; di < d; ++di) {
      const float* row = fc_up.data() + static_cast<size_t>(di) * static_cast<size_t>(r);
      double acc = 0.0;
      for (int32_t ri = 0; ri < r; ++ri) acc += h_act[static_cast<size_t>(ri)] * static_cast<double>(row[ri]);
      ctx_raw[static_cast<size_t>(di)] = acc;
    }

    fused_ctx.resize(static_cast<size_t>(d));
    rms_norm_w(ctx_raw.data(), out_norm_w.data(), d, fused_ctx.data());
  }

  [[nodiscard]] bool fuse_ctx_host(const float* raw_taps, std::vector<float>& out_fused_ctx) const {
    if (!valid() || !raw_taps) return false;
    std::vector<double> fc_d;
    compute_fused_ctx_d(raw_taps, fc_d);
    out_fused_ctx.resize(static_cast<size_t>(hidden_size));
    for (int32_t di = 0; di < hidden_size; ++di) {
      out_fused_ctx[static_cast<size_t>(di)] = static_cast<float>(fc_d[static_cast<size_t>(di)]);
    }
    return true;
  }

  // Exact host forward matching tail_fusion.rs (f64 accumulation, non-centered RMSNorm).
  // Injects `pos_emb[j] + slot_gate[j] * fused_ctx(raw_taps)` onto in/out `embeds[block_len, hidden_size]`.
  [[nodiscard]] bool apply_host(
      const float* raw_taps,
      float* embeds,
      int32_t block_len,
      std::vector<float>* out_fused_ctx = nullptr) const {
    if (!valid() || !raw_taps || !embeds || block_len <= 0 || block_len > block_size) return false;
    const int32_t d = hidden_size;
    std::vector<double> fused_ctx;
    compute_fused_ctx_d(raw_taps, fused_ctx);
    if (out_fused_ctx) {
      out_fused_ctx->resize(static_cast<size_t>(d));
      for (int32_t di = 0; di < d; ++di) (*out_fused_ctx)[static_cast<size_t>(di)] = static_cast<float>(fused_ctx[static_cast<size_t>(di)]);
    }

    std::vector<double> pre_conv(static_cast<size_t>(block_len) * static_cast<size_t>(d));
    for (int32_t j = 0; j < block_len; ++j) {
      const size_t base = static_cast<size_t>(j) * static_cast<size_t>(d);
      for (int32_t di = 0; di < d; ++di) {
        pre_conv[base + di] = static_cast<double>(embeds[base + di]) +
                              static_cast<double>(pos_emb[base + di]) +
                              static_cast<double>(slot_gate[base + di]) * fused_ctx[static_cast<size_t>(di)];
      }
    }
    if (slot_conv_w.size() == 3u * static_cast<size_t>(d)) {
      const float* cw0 = slot_conv_w.data();
      const float* cw1 = slot_conv_w.data() + static_cast<size_t>(d);
      const float* cw2 = slot_conv_w.data() + 2u * static_cast<size_t>(d);
      for (int32_t j = 0; j < block_len; ++j) {
        const size_t base = static_cast<size_t>(j) * static_cast<size_t>(d);
        for (int32_t di = 0; di < d; ++di) {
          double v = pre_conv[base + di] + static_cast<double>(cw1[di]) * pre_conv[base + di];
          if (j > 0) v += static_cast<double>(cw0[di]) * pre_conv[static_cast<size_t>(j - 1) * d + di];
          if (j + 1 < block_len) v += static_cast<double>(cw2[di]) * pre_conv[static_cast<size_t>(j + 1) * d + di];
          embeds[base + di] = static_cast<float>(v);
        }
      }
    } else {
      for (size_t i = 0; i < pre_conv.size(); ++i) embeds[i] = static_cast<float>(pre_conv[i]);
    }
    return true;
  }

  // Host reference for per-layer residual slot conv + fused-context re-injection (li >= 1).
  void apply_layer_mix_host(int32_t layer_idx, const float* fused_ctx, float* h_inout, int32_t block_len) const {
    if (!has_layer_mix() || layer_idx <= 0 || layer_idx >= num_draft_layers || !fused_ctx || !h_inout) return;
    const int32_t d = hidden_size;
    const size_t conv_base = static_cast<size_t>(layer_idx) * 3u * static_cast<size_t>(d);
    const float* cw0 = layer_slot_conv_w.data() + conv_base;
    const float* cw1 = layer_slot_conv_w.data() + conv_base + static_cast<size_t>(d);
    const float* cw2 = layer_slot_conv_w.data() + conv_base + 2u * static_cast<size_t>(d);
    const size_t gate_base = static_cast<size_t>(layer_idx) * static_cast<size_t>(block_size) * static_cast<size_t>(d);
    std::vector<float> src(h_inout, h_inout + static_cast<size_t>(block_len) * static_cast<size_t>(d));
    for (int32_t j = 0; j < block_len; ++j) {
      const size_t base = static_cast<size_t>(j) * static_cast<size_t>(d);
      const float* lg = layer_ctx_gate.data() + gate_base + base;
      for (int32_t di = 0; di < d; ++di) {
        double v = static_cast<double>(src[base + di]) +
                   static_cast<double>(cw1[di]) * static_cast<double>(src[base + di]) +
                   static_cast<double>(lg[di]) * static_cast<double>(fused_ctx[di]);
        if (j > 0) v += static_cast<double>(cw0[di]) * static_cast<double>(src[static_cast<size_t>(j - 1) * d + di]);
        if (j + 1 < block_len) v += static_cast<double>(cw2[di]) * static_cast<double>(src[static_cast<size_t>(j + 1) * d + di]);
        h_inout[base + di] = static_cast<float>(v);
      }
    }
  }

  // Host reference for Core->Readout residual bridge: h += bridge_up(SiLU(bridge_down(RMSNorm(h, bridge_norm_w)))).
  void apply_bridge_host(float* h_inout, int32_t M) const {
    if (!has_bridge() || !h_inout || M <= 0) return;
    const int32_t d = hidden_size;
    const int32_t r = bridge_dim;
    const double eps_d = static_cast<double>(eps);
    std::vector<double> xn(static_cast<size_t>(d));
    std::vector<double> ha(static_cast<size_t>(r));
    for (int32_t m = 0; m < M; ++m) {
      float* row = h_inout + static_cast<size_t>(m) * static_cast<size_t>(d);
      double ss = 0.0;
      for (int32_t i = 0; i < d; ++i) ss += static_cast<double>(row[i]) * static_cast<double>(row[i]);
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + eps_d);
      for (int32_t i = 0; i < d; ++i) xn[static_cast<size_t>(i)] = static_cast<double>(row[i]) * inv * static_cast<double>(bridge_norm_w[static_cast<size_t>(i)]);
      for (int32_t ri = 0; ri < r; ++ri) {
        const float* w = bridge_down.data() + static_cast<size_t>(ri) * static_cast<size_t>(d);
        double acc = 0.0;
        for (int32_t i = 0; i < d; ++i) acc += xn[static_cast<size_t>(i)] * static_cast<double>(w[i]);
        ha[static_cast<size_t>(ri)] = acc / (1.0 + std::exp(-acc));
      }
      for (int32_t di = 0; di < d; ++di) {
        const float* w = bridge_up.data() + static_cast<size_t>(di) * static_cast<size_t>(r);
        double acc = 0.0;
        for (int32_t ri = 0; ri < r; ++ri) acc += ha[static_cast<size_t>(ri)] * static_cast<double>(w[ri]);
        row[di] = static_cast<float>(static_cast<double>(row[di]) + acc);
      }
    }
  }

  // Host reference for per-layer DFlash-2 GroupedDynamicCausalConv applied before layer li's input_norm.
  void apply_dyn_conv_host(int32_t layer_idx, float* x_inout, int32_t block_len) const {
    if (!has_dyn_conv() || layer_idx < 0 || layer_idx >= num_draft_layers || !x_inout || block_len <= 0) return;
    const int32_t d = hidden_size;
    const int32_t r = dyn_conv_rank;
    const int32_t gs = dyn_conv_group_size;
    const int32_t ng = d / gs;
    const float* bk0 = dyn_conv_base.data() + static_cast<size_t>(layer_idx) * 2u * static_cast<size_t>(d);
    const float* bk1 = bk0 + static_cast<size_t>(d);
    const float* w_down = dyn_conv_down.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(r) * static_cast<size_t>(d);
    const float* w_up = dyn_conv_up.data() + static_cast<size_t>(layer_idx) * 2u * static_cast<size_t>(ng) * static_cast<size_t>(r);

    std::vector<float> src(x_inout, x_inout + static_cast<size_t>(block_len) * static_cast<size_t>(d));
    std::vector<double> z_act(static_cast<size_t>(r));
    std::vector<double> dyn(static_cast<size_t>(2 * ng));
    for (int32_t t = 0; t < block_len; ++t) {
      const float* xm = src.data() + static_cast<size_t>(t) * static_cast<size_t>(d);
      const float* xp = (t > 0) ? (src.data() + static_cast<size_t>(t - 1) * static_cast<size_t>(d)) : nullptr;
      for (int32_t ri = 0; ri < r; ++ri) {
        const float* row = w_down + static_cast<size_t>(ri) * static_cast<size_t>(d);
        double acc = 0.0;
        for (int32_t c = 0; c < d; ++c) acc += static_cast<double>(xm[c]) * static_cast<double>(row[c]);
        z_act[static_cast<size_t>(ri)] = acc / (1.0 + std::exp(-acc));
      }
      for (int32_t oi = 0; oi < 2 * ng; ++oi) {
        const float* row = w_up + static_cast<size_t>(oi) * static_cast<size_t>(r);
        double acc = 0.0;
        for (int32_t ri = 0; ri < r; ++ri) acc += z_act[static_cast<size_t>(ri)] * static_cast<double>(row[ri]);
        dyn[static_cast<size_t>(oi)] = acc;
      }
      float* ym = x_inout + static_cast<size_t>(t) * static_cast<size_t>(d);
      for (int32_t c = 0; c < d; ++c) {
        const int32_t g = c / gs;
        const float w0 = bk0[c] + static_cast<float>(dyn[static_cast<size_t>(g)]);
        const float w1 = bk1[c] + static_cast<float>(dyn[static_cast<size_t>(ng + g)]);
        const float x_prev = xp ? xp[c] : 0.0f;
        ym[c] = std::fmaf(w0, xm[c], w1 * x_prev);
      }
    }
  }

  // Host reference for rolling multi-position fused-tap cross-attention (TapCrossAttn),
  // applied after bridge, layer_mix, and dyn_conv, and strictly before layer li's input_norm.
  // fused_ctx_win holds `win_len` committed prefix fused_ctx rows ordered oldest-to-newest.
  void apply_tap_attn_host(
      int32_t layer_idx,
      float* x_inout,
      int32_t block_len,
      const float* fused_ctx_win,
      int32_t win_len) const {
    if (!has_tap_attn() || layer_idx < 0 || layer_idx >= num_draft_layers ||
        !x_inout || block_len <= 0 || !fused_ctx_win || win_len <= 0) {
      return;
    }
    const int32_t d = hidden_size;
    const int32_t H = tap_attn_heads;
    const int32_t hd = tap_attn_head_dim;
    const int32_t d_tap = H * hd;
    const int32_t W = tap_window;
    const int32_t rb_stride = W + 16;
    const int32_t W_eff = std::min(win_len, W);
    const float* win_src = fused_ctx_win + static_cast<size_t>(win_len - W_eff) * static_cast<size_t>(d);

    const float* nw = tap_attn_norm_w.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(d);
    const float* wq = tap_attn_q.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(d_tap) * static_cast<size_t>(d);
    const float* wk = tap_attn_k.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(d_tap) * static_cast<size_t>(d);
    const float* wv = tap_attn_v.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(d_tap) * static_cast<size_t>(d);
    const float* wo = tap_attn_o.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(d) * static_cast<size_t>(d_tap);
    const float* rb = tap_attn_rel_bias.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(H) * static_cast<size_t>(rb_stride);

    const double eps_d = static_cast<double>(eps);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));

    std::vector<double> K(static_cast<size_t>(W_eff) * static_cast<size_t>(d_tap), 0.0);
    std::vector<double> V(static_cast<size_t>(W_eff) * static_cast<size_t>(d_tap), 0.0);
    for (int32_t w = 0; w < W_eff; ++w) {
      const float* fc = win_src + static_cast<size_t>(w) * static_cast<size_t>(d);
      double* kw = K.data() + static_cast<size_t>(w) * static_cast<size_t>(d_tap);
      double* vw = V.data() + static_cast<size_t>(w) * static_cast<size_t>(d_tap);
      for (int32_t o = 0; o < d_tap; ++o) {
        const float* kr = wk + static_cast<size_t>(o) * static_cast<size_t>(d);
        const float* vr = wv + static_cast<size_t>(o) * static_cast<size_t>(d);
        double ak = 0.0, av = 0.0;
        for (int32_t c = 0; c < d; ++c) {
          const double fv = static_cast<double>(fc[c]);
          ak += fv * static_cast<double>(kr[c]);
          av += fv * static_cast<double>(vr[c]);
        }
        kw[o] = ak;
        vw[o] = av;
      }
    }

    std::vector<double> xn(static_cast<size_t>(d));
    std::vector<double> q(static_cast<size_t>(d_tap));
    std::vector<double> aout(static_cast<size_t>(d_tap));
    std::vector<double> scores(static_cast<size_t>(W_eff));
    for (int32_t j = 0; j < block_len; ++j) {
      float* xj = x_inout + static_cast<size_t>(j) * static_cast<size_t>(d);
      double ss = 0.0;
      for (int32_t c = 0; c < d; ++c) ss += static_cast<double>(xj[c]) * static_cast<double>(xj[c]);
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + eps_d);
      for (int32_t c = 0; c < d; ++c) xn[static_cast<size_t>(c)] = static_cast<double>(xj[c]) * inv * static_cast<double>(nw[c]);
      for (int32_t o = 0; o < d_tap; ++o) {
        const float* qr = wq + static_cast<size_t>(o) * static_cast<size_t>(d);
        double aq = 0.0;
        for (int32_t c = 0; c < d; ++c) aq += xn[static_cast<size_t>(c)] * static_cast<double>(qr[c]);
        q[static_cast<size_t>(o)] = aq;
      }
      for (int32_t h = 0; h < H; ++h) {
        const double* qh = q.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
        const float* rbh = rb + static_cast<size_t>(h) * static_cast<size_t>(rb_stride);
        double mx = -std::numeric_limits<double>::infinity();
        for (int32_t w = 0; w < W_eff; ++w) {
          const double* kh = K.data() + static_cast<size_t>(w) * static_cast<size_t>(d_tap) +
                             static_cast<size_t>(h) * static_cast<size_t>(hd);
          double dot = 0.0;
          for (int32_t i = 0; i < hd; ++i) dot += qh[i] * kh[i];
          const int32_t dist = std::min((W_eff - w) + j, W + 15);
          const double sc = dot * scale + static_cast<double>(rbh[dist]);
          scores[static_cast<size_t>(w)] = sc;
          if (sc > mx) mx = sc;
        }
        double denom = 0.0;
        for (int32_t w = 0; w < W_eff; ++w) {
          const double e = std::exp(scores[static_cast<size_t>(w)] - mx);
          scores[static_cast<size_t>(w)] = e;
          denom += e;
        }
        const double inv_den = 1.0 / denom;
        double* ah = aout.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
        std::fill_n(ah, hd, 0.0);
        for (int32_t w = 0; w < W_eff; ++w) {
          const double p = scores[static_cast<size_t>(w)] * inv_den;
          const double* vh = V.data() + static_cast<size_t>(w) * static_cast<size_t>(d_tap) +
                             static_cast<size_t>(h) * static_cast<size_t>(hd);
          for (int32_t i = 0; i < hd; ++i) ah[i] += p * vh[i];
        }
      }
      for (int32_t c = 0; c < d; ++c) {
        const float* orow = wo + static_cast<size_t>(c) * static_cast<size_t>(d_tap);
        double acc = 0.0;
        for (int32_t o = 0; o < d_tap; ++o) acc += aout[static_cast<size_t>(o)] * static_cast<double>(orow[o]);
        xj[c] = static_cast<float>(static_cast<double>(xj[c]) + acc);
      }
    }
  }
};

struct SoloSpecAdapter {
  SoloSpecConfig config{};
  PeftAdapterConfig peft{};
  std::vector<LoraLayerWeights> layers{};
  TailFusionWeights tail_fusion{};
  size_t loaded_sites{0};

  // Keep underlying backing stores alive so LoraSiteWeights data pointers stay valid.
  SafetensorsView safetensors_owner{};
  std::optional<GgufDocument> gguf_owner{};
  std::vector<uint8_t> gguf_owned_bytes{};

  [[nodiscard]] const LoraSiteWeights* find_site(int32_t phys_layer, LoraTargetProj proj) const noexcept {
    if (phys_layer < 0 || static_cast<size_t>(phys_layer) >= layers.size()) return nullptr;
    const auto idx = static_cast<size_t>(proj);
    if (idx >= kLoraTargetProjCount) return nullptr;
    const auto& site = layers[static_cast<size_t>(phys_layer)].projs[idx];
    return site.complete() ? &site : nullptr;
  }

  // Rebinds LoraSiteWeights pointers after moving or converting buffers.
  bool convert_weights_to_fp16(std::string& err) {
    for (auto& layer : layers) {
      for (auto& site : layer.projs) {
        if (!site.complete()) continue;
        std::vector<float> a_f32(static_cast<size_t>(site.rank) * static_cast<size_t>(site.in_dim));
        for (int32_t k = 0; k < site.rank; ++k) {
          if (!decode_lora_row_f32(
                  site.a_data, site.a_bytes, site.a_dtype, k, site.in_dim,
                  a_f32.data() + static_cast<size_t>(k) * static_cast<size_t>(site.in_dim))) {
            err = "failed decoding lora_a during FP16 conversion";
            return false;
          }
        }
        std::vector<float> b_f32(static_cast<size_t>(site.out_dim) * static_cast<size_t>(site.rank));
        for (int32_t o = 0; o < site.out_dim; ++o) {
          if (!decode_lora_row_f32(
                  site.b_data, site.b_bytes, site.b_dtype, o, site.rank,
                  b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(site.rank))) {
            err = "failed decoding lora_b during FP16 conversion";
            return false;
          }
        }
        if (!encode_matrix_fp16(a_f32.data(), site.rank, site.in_dim, site.owned_a) ||
            !encode_matrix_fp16(b_f32.data(), site.out_dim, site.rank, site.owned_b)) {
          err = "FP16 encoding failed";
          return false;
        }
        site.a_dtype = LoraWeightDtype::F16;
        site.a_data = site.owned_a.data();
        site.a_bytes = site.owned_a.size();
        site.b_dtype = LoraWeightDtype::F16;
        site.b_data = site.owned_b.data();
        site.b_bytes = site.owned_b.size();
      }
    }
    return true;
  }

  // Converts LoRA matrices to compact Q8_0 (32-elem blocks: FP16 scale + 32 int8).
  // If a matrix inner width is not divisible by 32 and fallback_fp16_if_unaligned is true,
  // encodes that matrix in FP16 instead.
  bool convert_weights_to_q8_0(std::string& err, bool fallback_fp16_if_unaligned = true) {
    for (auto& layer : layers) {
      for (auto& site : layer.projs) {
        if (!site.complete()) continue;
        std::vector<float> a_f32(static_cast<size_t>(site.rank) * static_cast<size_t>(site.in_dim));
        for (int32_t k = 0; k < site.rank; ++k) {
          if (!decode_lora_row_f32(
                  site.a_data, site.a_bytes, site.a_dtype, k, site.in_dim,
                  a_f32.data() + static_cast<size_t>(k) * static_cast<size_t>(site.in_dim))) {
            err = "failed decoding lora_a during Q8_0 conversion";
            return false;
          }
        }
        std::vector<float> b_f32(static_cast<size_t>(site.out_dim) * static_cast<size_t>(site.rank));
        for (int32_t o = 0; o < site.out_dim; ++o) {
          if (!decode_lora_row_f32(
                  site.b_data, site.b_bytes, site.b_dtype, o, site.rank,
                  b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(site.rank))) {
            err = "failed decoding lora_b during Q8_0 conversion";
            return false;
          }
        }

        if ((static_cast<size_t>(site.in_dim) % quant::kQ8_0BlockElems) == 0) {
          if (!encode_matrix_q8_0(a_f32.data(), site.rank, site.in_dim, site.owned_a)) {
            err = "Q8_0 encoding failed for lora_a";
            return false;
          }
          site.a_dtype = LoraWeightDtype::Q8_0;
        } else if (fallback_fp16_if_unaligned) {
          if (!encode_matrix_fp16(a_f32.data(), site.rank, site.in_dim, site.owned_a)) {
            err = "FP16 fallback encoding failed for lora_a";
            return false;
          }
          site.a_dtype = LoraWeightDtype::F16;
        } else {
          err = "lora_a in_dim=" + std::to_string(site.in_dim) + " is not divisible by 32";
          return false;
        }
        site.a_data = site.owned_a.data();
        site.a_bytes = site.owned_a.size();

        if ((static_cast<size_t>(site.rank) % quant::kQ8_0BlockElems) == 0) {
          if (!encode_matrix_q8_0(b_f32.data(), site.out_dim, site.rank, site.owned_b)) {
            err = "Q8_0 encoding failed for lora_b";
            return false;
          }
          site.b_dtype = LoraWeightDtype::Q8_0;
        } else if (fallback_fp16_if_unaligned) {
          if (!encode_matrix_fp16(b_f32.data(), site.out_dim, site.rank, site.owned_b)) {
            err = "FP16 fallback encoding failed for lora_b";
            return false;
          }
          site.b_dtype = LoraWeightDtype::F16;
        } else {
          err = "lora_b rank=" + std::to_string(site.rank) + " is not divisible by 32";
          return false;
        }
        site.b_data = site.owned_b.data();
        site.b_bytes = site.owned_b.size();
      }
    }
    return true;
  }

  static bool load_from_directory(
      const std::string& dir_path,
      SoloSpecAdapter& out,
      std::string& err) {
    out = SoloSpecAdapter{};
    const std::string sep = (!dir_path.empty() && dir_path.back() == '/') ? "" : "/";
    const std::string adapter_cfg_path = dir_path + sep + "adapter_config.json";
    const std::string safetensors_path = dir_path + sep + "adapter_model.safetensors";
    const std::string solospec_cfg_path = dir_path + sep + "solospec_config.json";

    std::string adapter_json;
    if (!detail::read_text_file(adapter_cfg_path, adapter_json, err)) return false;
    if (!parse_peft_adapter_config_json(adapter_json, out.peft, err)) return false;

    const std::string tf_path = dir_path + sep + "tail_fusion.safetensors";
    const bool has_tf = detail::file_exists(tf_path);
    // Legacy paired exports can omit the switch. Only an explicit true
    // or this inferred default may enable the tensor sidecar.
    out.config.tail_fusion = has_tf;
    if (detail::file_exists(solospec_cfg_path)) {
      std::string ss_json;
      if (!detail::read_text_file(solospec_cfg_path, ss_json, err)) return false;
      if (!parse_solospec_config_json(ss_json, out.config, err)) return false;
    } else if (has_tf) {
      err = "tail_fusion.safetensors requires tap_layers in solospec_config.json";
      return false;
    }
    if (has_tf != out.config.tail_fusion) {
      err = has_tf ? "tail_fusion disabled but tail_fusion.safetensors is present"
                   : "tail_fusion enabled but tail_fusion.safetensors is missing";
      return false;
    }

    if (!SafetensorsView::open(safetensors_path, out.safetensors_owner, err)) return false;
    if (!out.bind_safetensors_tensors(err)) return false;
    if (has_tf) {
      SafetensorsView tf_st;
      if (!SafetensorsView::open(tf_path, tf_st, err)) return false;
      if (!out.bind_tail_fusion_safetensors(tf_st, err)) return false;
    }
    return true;
  }

  static bool load_from_safetensors_memory(
      std::span<const uint8_t> safetensors_bytes,
      std::string_view adapter_config_json,
      std::string_view solospec_config_json,
      SoloSpecAdapter& out,
      std::string& err) {
    out = SoloSpecAdapter{};
    if (!adapter_config_json.empty()) {
      if (!parse_peft_adapter_config_json(adapter_config_json, out.peft, err)) return false;
    }
    if (!solospec_config_json.empty()) {
      if (!parse_solospec_config_json(solospec_config_json, out.config, err)) return false;
    }
    std::vector<uint8_t> copy(safetensors_bytes.begin(), safetensors_bytes.end());
    if (!SafetensorsView::from_owned_buffer(std::move(copy), out.safetensors_owner, err)) {
      return false;
    }
    return out.bind_safetensors_tensors(err);
  }

  static bool load_from_gguf(
      const std::string& gguf_path,
      SoloSpecAdapter& out,
      std::string& err) {
    out = SoloSpecAdapter{};
    try {
      out.gguf_owner = GgufDocument::open(gguf_path);
    } catch (const std::exception& ex) {
      err = ex.what();
      return false;
    }
    return out.bind_gguf_tensors(err);
  }

  static bool load_from_gguf_memory(
      std::span<const uint8_t> gguf_bytes,
      SoloSpecAdapter& out,
      std::string& err) {
    out = SoloSpecAdapter{};
    out.gguf_owned_bytes.assign(gguf_bytes.begin(), gguf_bytes.end());
    try {
      out.gguf_owner = GgufDocument::from_memory(
          {out.gguf_owned_bytes.data(), out.gguf_owned_bytes.size()});
    } catch (const std::exception& ex) {
      err = ex.what();
      return false;
    }
    return out.bind_gguf_tensors(err);
  }

 private:
  bool bind_safetensors_tensors(std::string& err) {
    layers.clear();
    loaded_sites = 0;

    for (const auto& tv : safetensors_owner.tensors()) {
      const auto parsed = detail::parse_lora_tensor_name(tv.name);
      if (!parsed) continue;
      if (tv.shape.size() != 2 || tv.shape[0] <= 0 || tv.shape[1] <= 0) {
        err = "LoRA tensor must be 2D with positive dimensions: " + tv.name;
        return false;
      }
      const auto dt = safetensors_to_lora_dtype(tv.dtype);
      if (!dt) {
        err = "unsupported LoRA tensor dtype for: " + tv.name;
        return false;
      }
      if (static_cast<size_t>(parsed->phys_layer) >= layers.size()) {
        layers.resize(static_cast<size_t>(parsed->phys_layer) + 1u);
      }
      auto& site = layers[static_cast<size_t>(parsed->phys_layer)]
                       .projs[static_cast<size_t>(parsed->proj)];
      site.present = true;
      if (!parsed->is_b) {
        // lora_A: [rank, in_dim]
        const auto r = static_cast<int32_t>(tv.shape[0]);
        const auto in_d = static_cast<int32_t>(tv.shape[1]);
        if (site.rank > 0 && site.rank != r) {
          err = "LoRA rank mismatch between A and B at: " + tv.name;
          return false;
        }
        site.rank = r;
        site.in_dim = in_d;
        site.a_dtype = *dt;
        site.a_data = tv.data;
        site.a_bytes = tv.n_bytes();
      } else {
        // lora_B: [out_dim, rank]
        const auto out_d = static_cast<int32_t>(tv.shape[0]);
        const auto r = static_cast<int32_t>(tv.shape[1]);
        if (site.rank > 0 && site.rank != r) {
          err = "LoRA rank mismatch between A and B at: " + tv.name;
          return false;
        }
        site.rank = r;
        site.out_dim = out_d;
        site.b_dtype = *dt;
        site.b_data = tv.data;
        site.b_bytes = tv.n_bytes();
      }
    }

    return finalize_sites(err);
  }

  bool bind_gguf_tensors(std::string& err) {
    if (!gguf_owner) {
      err = "no GGUF document loaded";
      return false;
    }
    const auto& doc = *gguf_owner;

    // Extract optional SoloSpec & LoRA metadata from GGUF KV table.
    if (const auto alpha = doc.kv_f64("adapter.lora.alpha")) {
      peft.lora_alpha = static_cast<float>(*alpha);
    } else if (const auto alpha2 = doc.kv_f64("solospec.lora.alpha")) {
      peft.lora_alpha = static_cast<float>(*alpha2);
    }
    if (const auto r_kv = doc.kv_u64("adapter.lora.rank")) {
      peft.rank = static_cast<int32_t>(*r_kv);
    }
    if (const auto bs = doc.kv_u64("solospec.block_size")) {
      config.block_size = static_cast<int32_t>(*bs);
    }
    if (const auto vn = doc.kv_u64("solospec.verify_nodes")) {
      config.verify_nodes = static_cast<int32_t>(*vn);
    }
    if (const auto mt = doc.kv_u64("solospec.mask_token_id")) {
      config.mask_token_id = static_cast<int32_t>(*mt);
    }
    if (const auto ck = doc.kv_u64("solospec.carry_top_k")) {
      config.carry_top_k = static_cast<int32_t>(*ck);
    }
    if (const auto ke = doc.kv_u64("solospec.draft_shared_experts")) {
      config.draft_shared_experts = static_cast<int32_t>(*ke);
    } else if (const auto ke2 = doc.kv_u64("solospec.moe_top_ke")) {
      config.draft_shared_experts = static_cast<int32_t>(*ke2);
    }
    if (const auto eta = doc.kv_f64("solospec.draft_shared_eta")) {
      config.draft_shared_eta = static_cast<float>(*eta);
    } else if (const auto eta2 = doc.kv_f64("solospec.moe_renorm_eta")) {
      config.draft_shared_eta = static_cast<float>(*eta2);
    }
    if (const auto sl = doc.kv_bool("solospec.draft_single_loop")) {
      config.draft_single_loop = *sl;
    }
    auto parse_layer_array_kv = [&](const char* key, std::vector<int32_t>& out_ids) -> bool {
      const auto* arr_kv = doc.find_kv(key);
      if (!arr_kv) return true;
      out_ids.clear();
      int32_t prev = -1;
      auto push_id = [&](int64_t raw_id) -> bool {
        if (raw_id < 0 || raw_id > std::numeric_limits<int32_t>::max()) {
          err = std::string("GGUF KV ") + key + " contains out-of-range layer id";
          return false;
        }
        const auto id = static_cast<int32_t>(raw_id);
        if (id <= prev) {
          err = std::string("GGUF KV ") + key + " must be strictly increasing";
          return false;
        }
        out_ids.push_back(id);
        prev = id;
        return true;
      };
      if (const auto* uarr = std::get_if<std::vector<uint64_t>>(&arr_kv->data)) {
        out_ids.reserve(uarr->size());
        for (uint64_t v : *uarr) {
          if (v > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
              !push_id(static_cast<int64_t>(v))) {
            err = std::string("GGUF KV ") + key + " contains invalid or non-increasing layer id";
            return false;
          }
        }
      } else if (const auto* iarr = std::get_if<std::vector<int64_t>>(&arr_kv->data)) {
        out_ids.reserve(iarr->size());
        for (int64_t v : *iarr) {
          if (!push_id(v)) return false;
        }
      } else {
        err = std::string("GGUF KV ") + key + " must be an integer array";
        return false;
      }
      return true;
    };
    if (!parse_layer_array_kv("solospec.draft_layer_ids", config.draft_layer_ids)) return false;
    if (const auto tf = doc.kv_bool("solospec.tail_fusion")) {
      config.tail_fusion = *tf;
    }
    if (!parse_layer_array_kv("solospec.tap_layers", config.tap_layers)) return false;
    if (const auto fd = doc.kv_u64("solospec.fusion_dim")) {
      if (*fd == 0 || *fd > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        err = "GGUF KV solospec.fusion_dim must be a positive int32";
        return false;
      }
      config.fusion_dim = static_cast<int32_t>(*fd);
    }
    if (const auto fe = doc.kv_f64("solospec.fusion_eps")) {
      if (!std::isfinite(*fe) || *fe <= 0.0) {
        err = "GGUF KV solospec.fusion_eps must be finite and positive";
        return false;
      }
      config.fusion_eps = static_cast<float>(*fe);
    }
    if (const auto plm = doc.kv_bool("solospec.per_layer_mix")) {
      config.per_layer_mix = *plm;
    }
    if (const auto bli = doc.kv_u64("solospec.bridge_layer_idx")) {
      config.bridge_layer_idx = static_cast<int32_t>(*bli);
    }
    if (const auto bd = doc.kv_u64("solospec.bridge_dim")) {
      config.bridge_dim = static_cast<int32_t>(*bd);
    }
    const auto bm_str = doc.kv_string("solospec.bidir_rel_bias_mode")
                            ? doc.kv_string("solospec.bidir_rel_bias_mode")
                            : doc.kv_string("solospec.rel_bias_neg_mode");
    if (bm_str) {
      if (*bm_str == "abs_dist" || *bm_str == "AbsDist" || *bm_str == "abs" || *bm_str == "ABS_DIST") {
        config.bidir_rel_bias_mode = BidirRelBiasMode::AbsDist;
      } else if (*bm_str == "zero" || *bm_str == "Zero" || *bm_str == "ZERO") {
        config.bidir_rel_bias_mode = BidirRelBiasMode::Zero;
      }
    }

    layers.clear();
    tail_fusion = TailFusionWeights{};
    loaded_sites = 0;

    for (const auto& tv : doc.tensors()) {
      const auto parsed = detail::parse_lora_tensor_name(tv.name);
      if (!parsed) continue;
      if (tv.n_dims != 2 || tv.ne[0] == 0 || tv.ne[1] == 0) {
        err = "GGUF LoRA tensor must be 2D: " + tv.name;
        return false;
      }
      const auto dt = vellum_to_lora_dtype(tv.format);
      if (!dt) {
        err = "unsupported GGUF LoRA quant format for: " + tv.name;
        return false;
      }
      if (static_cast<size_t>(parsed->phys_layer) >= layers.size()) {
        layers.resize(static_cast<size_t>(parsed->phys_layer) + 1u);
      }
      auto& site = layers[static_cast<size_t>(parsed->phys_layer)]
                       .projs[static_cast<size_t>(parsed->proj)];
      site.present = true;
      // GGUF stores inner dimension first (ne[0] = cols, ne[1] = rows):
      //   lora_a row-major [rank, in_dim]  -> ne[0] = in_dim, ne[1] = rank
      //   lora_b row-major [out_dim, rank] -> ne[0] = rank,   ne[1] = out_dim
      if (!parsed->is_b) {
        const auto in_d = static_cast<int32_t>(tv.ne[0]);
        const auto r = static_cast<int32_t>(tv.ne[1]);
        if (site.rank > 0 && site.rank != r) {
          err = "GGUF LoRA rank mismatch between A and B at: " + tv.name;
          return false;
        }
        site.rank = r;
        site.in_dim = in_d;
        site.a_dtype = *dt;
        site.a_data = tv.data;
        site.a_bytes = tv.n_bytes;
      } else {
        const auto r = static_cast<int32_t>(tv.ne[0]);
        const auto out_d = static_cast<int32_t>(tv.ne[1]);
        if (site.rank > 0 && site.rank != r) {
          err = "GGUF LoRA rank mismatch between A and B at: " + tv.name;
          return false;
        }
        site.rank = r;
        site.out_dim = out_d;
        site.b_dtype = *dt;
        site.b_data = tv.data;
        site.b_bytes = tv.n_bytes;
      }
    }

    if (config.tail_fusion) {
      if (!bind_tail_fusion_gguf(doc, err)) return false;
    }

    return finalize_sites(err);
  }

  bool validate_and_finalize_tail_fusion(
      TailFusionWeights& tf,
      int64_t tn_in,
      int64_t fd_r, int64_t fd_in,
      int64_t fu_d, int64_t fu_r,
      int64_t on_d,
      int64_t pe_b, int64_t pe_d,
      int64_t sg_b, int64_t sg_d,
      std::string& err) {
    if (on_d <= 0 || fd_r <= 0 || fd_in <= 0 || pe_b <= 0 || (fd_in % on_d) != 0) {
      err = "invalid tail_fusion tensor dimensions";
      return false;
    }
    const int64_t k = fd_in / on_d;
    if (tn_in != fd_in || fu_d != on_d || fu_r != fd_r ||
        pe_d != on_d || sg_b != pe_b || sg_d != on_d) {
      err = "inconsistent tail_fusion tensor shapes";
      return false;
    }
    if (!config.tap_layers.empty() && static_cast<int64_t>(config.tap_layers.size()) != k) {
      err = "tail_fusion num_taps (" + std::to_string(k) +
            ") != solospec.tap_layers size (" + std::to_string(config.tap_layers.size()) + ")";
      return false;
    }
    if (config.fusion_dim > 0 && static_cast<int64_t>(config.fusion_dim) != fd_r) {
      err = "tail_fusion fusion_dim (" + std::to_string(fd_r) +
            ") != solospec.fusion_dim (" + std::to_string(config.fusion_dim) + ")";
      return false;
    }
    if (pe_b < config.block_size) {
      err = "tail_fusion pos_emb/slot_gate block_size (" + std::to_string(pe_b) +
            ") < solospec.block_size (" + std::to_string(config.block_size) + ")";
      return false;
    }
    tf.present = true;
    tf.num_taps = static_cast<int32_t>(k);
    tf.hidden_size = static_cast<int32_t>(on_d);
    tf.fusion_dim = static_cast<int32_t>(fd_r);
    tf.block_size = static_cast<int32_t>(pe_b);
    tf.eps = config.fusion_eps;
    if (tf.slot_conv_w.empty()) {
      tf.slot_conv_w.assign(3u * static_cast<size_t>(on_d), 0.0f);
    } else if (tf.slot_conv_w.size() != 3u * static_cast<size_t>(on_d)) {
      err = "tail_fusion slot_conv_w shape mismatch (expected [3, hidden_size])";
      return false;
    }
    config.tail_fusion = true;
    config.fusion_dim = tf.fusion_dim;
    return tf.valid();
  }

  template <typename HasFn, typename LoadFn>
  bool load_optional_dyn_conv(
      TailFusionWeights& tf,
      int64_t on_d,
      std::optional<int64_t> meta_gs,
      const char* src_label,
      HasFn&& has_tensor,
      LoadFn&& load_f32,
      std::string& err) const {
    const bool has_b = has_tensor("solospec_tail_fusion.dyn_conv_base");
    const bool has_d = has_tensor("solospec_tail_fusion.dyn_conv_down");
    const bool has_u = has_tensor("solospec_tail_fusion.dyn_conv_up");
    if (!has_b && !has_d && !has_u) return true;
    if (!has_b || !has_d || !has_u) {
      err = std::string(src_label) + " tail_fusion dyn_conv requires all three tensors (base, down, up)";
      return false;
    }
    int64_t b_r = 0, b_c = 0, d_r = 0, d_c = 0, u_r = 0, u_c = 0;
    if (!load_f32("solospec_tail_fusion.dyn_conv_base", 2, b_r, b_c, tf.dyn_conv_base) ||
        !load_f32("solospec_tail_fusion.dyn_conv_down", 2, d_r, d_c, tf.dyn_conv_down) ||
        !load_f32("solospec_tail_fusion.dyn_conv_up", 2, u_r, u_c, tf.dyn_conv_up)) {
      return false;
    }
    if (on_d <= 0 || b_c != on_d || d_c != on_d || b_r <= 0 || (b_r % 2) != 0) {
      err = std::string(src_label) + " tail_fusion dyn_conv base/down shape mismatch";
      return false;
    }
    const int64_t L = b_r / 2;
    if (!config.draft_layer_ids.empty() && L != static_cast<int64_t>(config.draft_layer_ids.size())) {
      err = std::string(src_label) + " tail_fusion dyn_conv L mismatch with draft_layer_ids";
      return false;
    }
    if (tf.num_draft_layers > 0 && L != static_cast<int64_t>(tf.num_draft_layers)) {
      err = std::string(src_label) + " tail_fusion dyn_conv L mismatch with layer_slot_conv_w";
      return false;
    }
    if (d_r <= 0 || (d_r % L) != 0) {
      err = std::string(src_label) + " tail_fusion dyn_conv_down rows not divisible by L";
      return false;
    }
    const int64_t r = d_r / L;
    if (u_c != r || u_r <= 0 || (u_r % (L * 2)) != 0) {
      err = std::string(src_label) + " tail_fusion dyn_conv_up shape mismatch";
      return false;
    }
    const int64_t n_groups = u_r / (L * 2);
    if (n_groups <= 0 || (on_d % n_groups) != 0) {
      err = std::string(src_label) + " tail_fusion dyn_conv n_groups does not divide hidden_size";
      return false;
    }
    const int64_t inferred_gs = on_d / n_groups;
    int64_t gs = inferred_gs;
    if (meta_gs.has_value()) {
      gs = *meta_gs;
      if (gs <= 0 || (on_d % gs) != 0 || u_r != L * 2 * (on_d / gs)) {
        err = std::string(src_label) + " tail_fusion dyn_conv_group_size mismatch with tensor shapes";
        return false;
      }
    }
    tf.num_draft_layers = static_cast<int32_t>(L);
    tf.dyn_conv_rank = static_cast<int32_t>(r);
    tf.dyn_conv_group_size = static_cast<int32_t>(gs);
    return true;
  }

  static bool read_gguf_pos_i32(
      const GgufDocument& doc,
      const char* key,
      std::optional<int64_t>& out,
      std::string& err) {
    if (doc.find_kv(key) == nullptr) return true;
    const auto gv = doc.kv_u64(key);
    if (!gv || *gv == 0 || *gv > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      err = std::string("GGUF KV ") + key + " must be a positive int32";
      return false;
    }
    out = static_cast<int64_t>(*gv);
    return true;
  }

  static bool read_st_pos_i32(
      const SafetensorsView& st,
      const char* key,
      std::optional<int64_t>& out,
      std::string& err) {
    const auto it = st.metadata().find(key);
    if (it == st.metadata().end()) return true;
    const std::string& s = it->second;
    char* endp = nullptr;
    errno = 0;
    const long long val = std::strtoll(s.c_str(), &endp, 10);
    if (s.empty() || errno == ERANGE || endp != s.c_str() + s.size() ||
        val <= 0 || val > std::numeric_limits<int32_t>::max()) {
      err = std::string("tail_fusion.safetensors metadata ") + key + " must be a positive int32";
      return false;
    }
    out = static_cast<int64_t>(val);
    return true;
  }

  template <typename HasFn, typename LoadFn>
  bool load_optional_tap_attn(
      TailFusionWeights& tf,
      int64_t on_d,
      std::optional<int64_t> meta_w,
      std::optional<int64_t> meta_h,
      std::optional<int64_t> meta_hd,
      const char* src_label,
      HasFn&& has_tensor,
      LoadFn&& load_f32,
      std::string& err) const {
    const bool has_nw = has_tensor("solospec_tail_fusion.tap_attn_norm_w");
    const bool has_q = has_tensor("solospec_tail_fusion.tap_attn_q");
    const bool has_k = has_tensor("solospec_tail_fusion.tap_attn_k");
    const bool has_v = has_tensor("solospec_tail_fusion.tap_attn_v");
    const bool has_o = has_tensor("solospec_tail_fusion.tap_attn_o");
    const bool has_rb = has_tensor("solospec_tail_fusion.tap_attn_rel_bias");
    const bool any_t = has_nw || has_q || has_k || has_v || has_o || has_rb;
    const bool all_t = has_nw && has_q && has_k && has_v && has_o && has_rb;
    if (!any_t) {
      if (meta_w.has_value() || meta_h.has_value() || meta_hd.has_value()) {
        err = std::string(src_label) + " tail_fusion tap_attn metadata present without tensors";
        return false;
      }
      return true;
    }
    if (!all_t) {
      err = std::string(src_label) +
            " tail_fusion tap_attn requires all six tensors (norm_w, q, k, v, o, rel_bias)";
      return false;
    }
    int64_t nw_r = 0, nw_c = 0, q_r = 0, q_c = 0, k_r = 0, k_c = 0;
    int64_t v_r = 0, v_c = 0, o_r = 0, o_c = 0, rb_r = 0, rb_c = 0;
    if (!load_f32("solospec_tail_fusion.tap_attn_norm_w", 2, nw_r, nw_c, tf.tap_attn_norm_w) ||
        !load_f32("solospec_tail_fusion.tap_attn_q", 2, q_r, q_c, tf.tap_attn_q) ||
        !load_f32("solospec_tail_fusion.tap_attn_k", 2, k_r, k_c, tf.tap_attn_k) ||
        !load_f32("solospec_tail_fusion.tap_attn_v", 2, v_r, v_c, tf.tap_attn_v) ||
        !load_f32("solospec_tail_fusion.tap_attn_o", 2, o_r, o_c, tf.tap_attn_o) ||
        !load_f32("solospec_tail_fusion.tap_attn_rel_bias", 2, rb_r, rb_c, tf.tap_attn_rel_bias)) {
      return false;
    }
    if (on_d <= 0 || nw_r <= 0 || nw_c != on_d) {
      err = std::string(src_label) + " tail_fusion tap_attn_norm_w shape mismatch";
      return false;
    }
    const int64_t L = nw_r;
    if (!config.draft_layer_ids.empty() && L != static_cast<int64_t>(config.draft_layer_ids.size())) {
      err = std::string(src_label) + " tail_fusion tap_attn L mismatch with draft_layer_ids";
      return false;
    }
    if (tf.num_draft_layers > 0 && L != static_cast<int64_t>(tf.num_draft_layers)) {
      err = std::string(src_label) + " tail_fusion tap_attn L mismatch with prior TailFusion tensors";
      return false;
    }
    if (q_c != on_d || k_c != on_d || v_c != on_d || q_r <= 0 || k_r != q_r || v_r != q_r ||
        (q_r % L) != 0) {
      err = std::string(src_label) + " tail_fusion tap_attn q/k/v shape mismatch";
      return false;
    }
    const int64_t d_tap = q_r / L;
    if (o_r != L * on_d || o_c != d_tap) {
      err = std::string(src_label) + " tail_fusion tap_attn_o shape mismatch";
      return false;
    }
    if (rb_r <= 0 || (rb_r % L) != 0 || rb_c <= 16) {
      err = std::string(src_label) + " tail_fusion tap_attn_rel_bias shape mismatch";
      return false;
    }
    const int64_t H = rb_r / L;
    if (H <= 0 || (d_tap % H) != 0) {
      err = std::string(src_label) + " tail_fusion tap_attn_heads does not divide d_tap";
      return false;
    }
    const int64_t hd = d_tap / H;
    const int64_t W = rb_c - 16;
    if ((meta_w.has_value() && *meta_w != W) ||
        (meta_h.has_value() && *meta_h != H) ||
        (meta_hd.has_value() && *meta_hd != hd)) {
      err = std::string(src_label) + " tail_fusion tap_attn metadata mismatch with tensor shapes";
      return false;
    }
    tf.num_draft_layers = static_cast<int32_t>(L);
    tf.tap_window = static_cast<int32_t>(W);
    tf.tap_attn_heads = static_cast<int32_t>(H);
    tf.tap_attn_head_dim = static_cast<int32_t>(hd);
    return true;
  }

  bool bind_tail_fusion_gguf(const GgufDocument& doc, std::string& err) {
    auto load_f32 = [&](const char* name, int32_t exp_dims,
                        int64_t& d0, int64_t& d1, std::vector<float>& dst) -> bool {
      const auto* tv = doc.find_tensor(name);
      if (!tv) {
        err = std::string("GGUF tail_fusion missing required tensor: ") + name;
        return false;
      }
      if (tv->format != VellumQuantFormat::F32) {
        err = std::string("GGUF tail_fusion tensor must be F32: ") + name;
        return false;
      }
      if (static_cast<int32_t>(tv->n_dims) != exp_dims) {
        err = std::string("GGUF tail_fusion unexpected rank for: ") + name;
        return false;
      }
      // GGUF ne[0] = inner/cols, ne[1] = outer/rows.
      if (exp_dims == 1) {
        d0 = static_cast<int64_t>(tv->ne[0]);
        d1 = 1;
      } else {
        d0 = static_cast<int64_t>(tv->ne[1]);
        d1 = static_cast<int64_t>(tv->ne[0]);
      }
      const size_t n_elems = static_cast<size_t>(d0) * static_cast<size_t>(d1);
      if (tv->n_bytes != n_elems * sizeof(float)) {
        err = std::string("GGUF tail_fusion byte size mismatch for: ") + name;
        return false;
      }
      dst.resize(n_elems);
      std::memcpy(dst.data(), tv->data, tv->n_bytes);
      return true;
    };

    TailFusionWeights tf{};
    int64_t tn_d = 0, tn_u = 0, fd_r = 0, fd_in = 0, fu_d = 0, fu_r = 0;
    int64_t on_d = 0, on_u = 0, pe_b = 0, pe_d = 0, sg_b = 0, sg_d = 0;
    if (!load_f32("solospec_tail_fusion.tap_norm_w", 1, tn_d, tn_u, tf.tap_norm_w) ||
        !load_f32("solospec_tail_fusion.fc_down", 2, fd_r, fd_in, tf.fc_down) ||
        !load_f32("solospec_tail_fusion.fc_up", 2, fu_d, fu_r, tf.fc_up) ||
        !load_f32("solospec_tail_fusion.out_norm_w", 1, on_d, on_u, tf.out_norm_w) ||
        !load_f32("solospec_tail_fusion.pos_emb", 2, pe_b, pe_d, tf.pos_emb) ||
        !load_f32("solospec_tail_fusion.slot_gate", 2, sg_b, sg_d, tf.slot_gate)) {
      return false;
    }
    if (doc.find_tensor("solospec_tail_fusion.slot_conv_w") != nullptr) {
      int64_t sc_k = 0, sc_d = 0;
      if (!load_f32("solospec_tail_fusion.slot_conv_w", 2, sc_k, sc_d, tf.slot_conv_w)) return false;
      if (sc_k != 3 || sc_d != on_d) {
        err = "GGUF tail_fusion slot_conv_w shape mismatch (expected [3, hidden_size])";
        return false;
      }
    }
    if (doc.find_tensor("solospec_tail_fusion.layer_slot_conv_w") != nullptr &&
        doc.find_tensor("solospec_tail_fusion.layer_ctx_gate") != nullptr) {
      int64_t lsc_r = 0, lsc_d = 0, lcg_r = 0, lcg_d = 0;
      if (!load_f32("solospec_tail_fusion.layer_slot_conv_w", 2, lsc_r, lsc_d, tf.layer_slot_conv_w) ||
          !load_f32("solospec_tail_fusion.layer_ctx_gate", 2, lcg_r, lcg_d, tf.layer_ctx_gate)) {
        return false;
      }
      if (lsc_d != on_d || lcg_d != on_d || (lsc_r % 3) != 0 || lcg_r != (lsc_r / 3) * pe_b) {
        err = "GGUF tail_fusion layer_slot_conv_w / layer_ctx_gate shape mismatch";
        return false;
      }
      tf.num_draft_layers = static_cast<int32_t>(lsc_r / 3);
      config.per_layer_mix = true;
    }
    if (doc.find_tensor("solospec_tail_fusion.bridge_down") != nullptr &&
        doc.find_tensor("solospec_tail_fusion.bridge_up") != nullptr) {
      int64_t bn_d = 0, bn_u = 0, bd_r = 0, bd_d = 0, bu_d = 0, bu_r = 0;
      if (!load_f32("solospec_tail_fusion.bridge_norm_w", 1, bn_d, bn_u, tf.bridge_norm_w) ||
          !load_f32("solospec_tail_fusion.bridge_down", 2, bd_r, bd_d, tf.bridge_down) ||
          !load_f32("solospec_tail_fusion.bridge_up", 2, bu_d, bu_r, tf.bridge_up)) {
        return false;
      }
      if (bn_d != on_d || bd_d != on_d || bu_d != on_d || bu_r != bd_r || bd_r <= 0) {
        err = "GGUF tail_fusion bridge tensor shape mismatch";
        return false;
      }
      tf.bridge_dim = static_cast<int32_t>(bd_r);
      tf.bridge_layer_idx = config.bridge_layer_idx;
      if (tf.bridge_layer_idx < 0 && config.draft_layer_ids.size() >= 2) {
        for (size_t i = 1; i < config.draft_layer_ids.size(); ++i) {
          if (config.draft_layer_ids[i] > config.draft_layer_ids[i - 1] + 1) {
            tf.bridge_layer_idx = static_cast<int32_t>(i);
            break;
          }
        }
        if (tf.bridge_layer_idx < 0) tf.bridge_layer_idx = static_cast<int32_t>(config.draft_layer_ids.size() - 1);
      }
      config.bridge_layer_idx = tf.bridge_layer_idx;
      config.bridge_dim = tf.bridge_dim;
    }
    std::optional<int64_t> dc_gs;
    if (!read_gguf_pos_i32(doc, "solospec.tail_fusion.dyn_conv_group_size", dc_gs, err)) {
      return false;
    }
    if (!load_optional_dyn_conv(
            tf, on_d, dc_gs, "GGUF",
            [&](const char* name) { return doc.find_tensor(name) != nullptr; },
            load_f32, err)) {
      return false;
    }
    std::optional<int64_t> ta_w, ta_h, ta_hd;
    if (!read_gguf_pos_i32(doc, "solospec.tail_fusion.tap_window", ta_w, err) ||
        !read_gguf_pos_i32(doc, "solospec.tail_fusion.tap_attn_heads", ta_h, err) ||
        !read_gguf_pos_i32(doc, "solospec.tail_fusion.tap_attn_head_dim", ta_hd, err)) {
      return false;
    }
    if (!load_optional_tap_attn(
            tf, on_d, ta_w, ta_h, ta_hd, "GGUF",
            [&](const char* name) { return doc.find_tensor(name) != nullptr; },
            load_f32, err)) {
      return false;
    }
    if (!validate_and_finalize_tail_fusion(tf, tn_d, fd_r, fd_in, fu_d, fu_r, on_d, pe_b, pe_d, sg_b, sg_d, err)) {
      return false;
    }
    tail_fusion = std::move(tf);
    return true;
  }

  bool bind_tail_fusion_safetensors(const SafetensorsView& st, std::string& err) {
    auto find_tv = [&](const char* name) -> const SafetensorsTensorView* {
      for (const auto& tv : st.tensors()) {
        if (tv.name == name) return &tv;
      }
      return nullptr;
    };
    auto load_f32 = [&](const char* name, size_t exp_dims,
                        int64_t& d0, int64_t& d1, std::vector<float>& dst) -> bool {
      const auto* tv = find_tv(name);
      if (!tv) {
        err = std::string("tail_fusion.safetensors missing required tensor: ") + name;
        return false;
      }
      if (tv->dtype != SafetensorsDtype::F32) {
        err = std::string("tail_fusion.safetensors tensor must be F32: ") + name;
        return false;
      }
      if (tv->shape.size() != exp_dims) {
        err = std::string("tail_fusion.safetensors unexpected rank for: ") + name;
        return false;
      }
      d0 = tv->shape[0];
      d1 = (exp_dims == 2) ? tv->shape[1] : 1;
      const size_t n_elems = static_cast<size_t>(d0) * static_cast<size_t>(d1);
      if (tv->n_bytes() != n_elems * sizeof(float)) {
        err = std::string("tail_fusion.safetensors byte size mismatch for: ") + name;
        return false;
      }
      dst.resize(n_elems);
      std::memcpy(dst.data(), tv->data, tv->n_bytes());
      return true;
    };

    TailFusionWeights tf{};
    int64_t tn_d = 0, tn_u = 0, fd_r = 0, fd_in = 0, fu_d = 0, fu_r = 0;
    int64_t on_d = 0, on_u = 0, pe_b = 0, pe_d = 0, sg_b = 0, sg_d = 0;
    if (!load_f32("solospec_tail_fusion.tap_norm_w", 1, tn_d, tn_u, tf.tap_norm_w) ||
        !load_f32("solospec_tail_fusion.fc_down", 2, fd_r, fd_in, tf.fc_down) ||
        !load_f32("solospec_tail_fusion.fc_up", 2, fu_d, fu_r, tf.fc_up) ||
        !load_f32("solospec_tail_fusion.out_norm_w", 1, on_d, on_u, tf.out_norm_w) ||
        !load_f32("solospec_tail_fusion.pos_emb", 2, pe_b, pe_d, tf.pos_emb) ||
        !load_f32("solospec_tail_fusion.slot_gate", 2, sg_b, sg_d, tf.slot_gate)) {
      return false;
    }
    if (find_tv("solospec_tail_fusion.slot_conv_w") != nullptr) {
      int64_t sc_k = 0, sc_d = 0;
      if (!load_f32("solospec_tail_fusion.slot_conv_w", 2, sc_k, sc_d, tf.slot_conv_w)) return false;
      if (sc_k != 3 || sc_d != on_d) {
        err = "tail_fusion.safetensors slot_conv_w shape mismatch (expected [3, hidden_size])";
        return false;
      }
    }
    if (find_tv("solospec_tail_fusion.layer_slot_conv_w") != nullptr &&
        find_tv("solospec_tail_fusion.layer_ctx_gate") != nullptr) {
      int64_t lsc_r = 0, lsc_d = 0, lcg_r = 0, lcg_d = 0;
      if (!load_f32("solospec_tail_fusion.layer_slot_conv_w", 2, lsc_r, lsc_d, tf.layer_slot_conv_w) ||
          !load_f32("solospec_tail_fusion.layer_ctx_gate", 2, lcg_r, lcg_d, tf.layer_ctx_gate)) {
        return false;
      }
      if (lsc_d != on_d || lcg_d != on_d || (lsc_r % 3) != 0 || lcg_r != (lsc_r / 3) * pe_b) {
        err = "tail_fusion.safetensors layer_slot_conv_w / layer_ctx_gate shape mismatch";
        return false;
      }
      tf.num_draft_layers = static_cast<int32_t>(lsc_r / 3);
      config.per_layer_mix = true;
    }
    if (find_tv("solospec_tail_fusion.bridge_down") != nullptr &&
        find_tv("solospec_tail_fusion.bridge_up") != nullptr) {
      int64_t bn_d = 0, bn_u = 0, bd_r = 0, bd_d = 0, bu_d = 0, bu_r = 0;
      if (!load_f32("solospec_tail_fusion.bridge_norm_w", 1, bn_d, bn_u, tf.bridge_norm_w) ||
          !load_f32("solospec_tail_fusion.bridge_down", 2, bd_r, bd_d, tf.bridge_down) ||
          !load_f32("solospec_tail_fusion.bridge_up", 2, bu_d, bu_r, tf.bridge_up)) {
        return false;
      }
      if (bn_d != on_d || bd_d != on_d || bu_d != on_d || bu_r != bd_r || bd_r <= 0) {
        err = "tail_fusion.safetensors bridge tensor shape mismatch";
        return false;
      }
      tf.bridge_dim = static_cast<int32_t>(bd_r);
      tf.bridge_layer_idx = config.bridge_layer_idx;
      if (tf.bridge_layer_idx < 0 && config.draft_layer_ids.size() >= 2) {
        for (size_t i = 1; i < config.draft_layer_ids.size(); ++i) {
          if (config.draft_layer_ids[i] > config.draft_layer_ids[i - 1] + 1) {
            tf.bridge_layer_idx = static_cast<int32_t>(i);
            break;
          }
        }
        if (tf.bridge_layer_idx < 0) tf.bridge_layer_idx = static_cast<int32_t>(config.draft_layer_ids.size() - 1);
      }
      config.bridge_layer_idx = tf.bridge_layer_idx;
      config.bridge_dim = tf.bridge_dim;
    }
    std::optional<int64_t> dc_gs;
    if (!read_st_pos_i32(st, "dyn_conv_group_size", dc_gs, err)) {
      return false;
    }
    if (!load_optional_dyn_conv(
            tf, on_d, dc_gs, "tail_fusion.safetensors",
            [&](const char* name) { return find_tv(name) != nullptr; },
            load_f32, err)) {
      return false;
    }
    std::optional<int64_t> ta_w, ta_h, ta_hd;
    if (!read_st_pos_i32(st, "solospec.tail_fusion.tap_window", ta_w, err) ||
        !read_st_pos_i32(st, "solospec.tail_fusion.tap_attn_heads", ta_h, err) ||
        !read_st_pos_i32(st, "solospec.tail_fusion.tap_attn_head_dim", ta_hd, err)) {
      return false;
    }
    if (!load_optional_tap_attn(
            tf, on_d, ta_w, ta_h, ta_hd, "tail_fusion.safetensors",
            [&](const char* name) { return find_tv(name) != nullptr; },
            load_f32, err)) {
      return false;
    }
    if (!validate_and_finalize_tail_fusion(tf, tn_d, fd_r, fd_in, fu_d, fu_r, on_d, pe_b, pe_d, sg_b, sg_d, err)) {
      return false;
    }
    tail_fusion = std::move(tf);
    return true;
  }

  bool finalize_sites(std::string& err) {
    loaded_sites = 0;
    for (size_t l = 0; l < layers.size(); ++l) {
      for (size_t p = 0; p < kLoraTargetProjCount; ++p) {
        auto& site = layers[l].projs[p];
        if (!site.present) continue;
        if (!site.complete()) {
          err = "incomplete LoRA pair (missing A or B) at layer " + std::to_string(l) +
                " proj " + std::string(lora_target_proj_name(static_cast<LoraTargetProj>(p)));
          return false;
        }
        if (peft.lora_alpha > 0.0f) {
          site.scale = peft.use_rslora
                           ? (peft.lora_alpha / std::sqrt(static_cast<float>(site.rank)))
                           : (peft.lora_alpha / static_cast<float>(site.rank));
        } else {
          site.scale = 1.0f;
        }
        ++loaded_sites;
      }
    }
    if (loaded_sites == 0) {
      err = "no supported SoloSpec LoRA attention sites found in adapter";
      return false;
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// 3. Block-Shared MoE Routing (Depth-Weighted Pool + Early Reserve + Renorm)
// ---------------------------------------------------------------------------

struct BlockSharedMoERoute {
  int32_t block_size = 0;
  int32_t n_experts = 0;
  int32_t shared_experts = 0;
  std::vector<int32_t> selected_experts;  // [Ke], unique expert IDs in [0, E)
  std::vector<float> weights;             // [B, Ke] row-major renormalized gates
  std::vector<float> pooled_scores;       // [E]
};

// Default depth weights nu[i]: 0 for pending row 0, strictly decreasing positive for 1..B-1.
[[nodiscard]] inline std::vector<float> default_block_depth_weights(int32_t block_size) {
  std::vector<float> nu(static_cast<size_t>(std::max(block_size, 0)), 0.0f);
  for (int32_t i = 1; i < block_size; ++i) {
    nu[static_cast<size_t>(i)] = std::max(1.0f, static_cast<float>(block_size + 2 - i));
  }
  return nu;
}

// Exact clean-room block-shared MoE expert selection and gate renormalization.
//   rho:  [B, n_experts] non-negative router affinities/probabilities (row-major)
//   bias: optional [n_experts] expert routing bias (nullptr -> 0)
[[nodiscard]] inline bool select_block_shared_experts_host(
    const float* rho,
    const float* bias,
    int32_t B,
    int32_t n_experts,
    int32_t Ke,
    float eta,
    std::span<const float> custom_depth_weights,
    BlockSharedMoERoute& out) {
  if (!rho || B <= 0 || n_experts <= 0 || Ke <= 0 || Ke > n_experts ||
      !std::isfinite(eta) || eta <= 0.0f) {
    return false;
  }

  out.block_size = B;
  out.n_experts = n_experts;
  out.shared_experts = Ke;
  out.selected_experts.clear();
  out.selected_experts.reserve(static_cast<size_t>(Ke));
  out.pooled_scores.assign(static_cast<size_t>(n_experts), 0.0f);
  out.weights.assign(static_cast<size_t>(B) * static_cast<size_t>(Ke), 0.0f);

  std::vector<float> nu;
  if (!custom_depth_weights.empty()) {
    if (static_cast<int32_t>(custom_depth_weights.size()) < B) return false;
    nu.assign(custom_depth_weights.begin(), custom_depth_weights.begin() + B);
  } else {
    nu = default_block_depth_weights(B);
  }

  double nu_sum = 0.0;
  for (int32_t i = 0; i < B; ++i) nu_sum += static_cast<double>(nu[static_cast<size_t>(i)]);
  if (nu_sum <= 0.0) {
    nu[0] = 1.0f;
    nu_sum = 1.0;
  }

  // Pooled score: s[e] = (sum_i nu[i] * rho[i, e]) / sum_i nu[i] + bias[e]
  for (int32_t e = 0; e < n_experts; ++e) {
    double acc = 0.0;
    for (int32_t i = 0; i < B; ++i) {
      acc += static_cast<double>(nu[static_cast<size_t>(i)]) *
             static_cast<double>(rho[static_cast<size_t>(i) * static_cast<size_t>(n_experts) +
                                     static_cast<size_t>(e)]);
    }
    const double b = bias ? static_cast<double>(bias[e]) : 0.0;
    out.pooled_scores[static_cast<size_t>(e)] = static_cast<float>((acc / nu_sum) + b);
  }

  std::vector<uint8_t> chosen(static_cast<size_t>(n_experts), 0u);
  std::vector<int32_t> order(static_cast<size_t>(n_experts));
  for (int32_t e = 0; e < n_experts; ++e) order[static_cast<size_t>(e)] = e;

  const auto add_row_top_k = [&](int32_t row, int32_t k) {
    if (row < 0 || row >= B || static_cast<int32_t>(out.selected_experts.size()) >= Ke) return;
    const float* row_rho = rho + static_cast<size_t>(row) * static_cast<size_t>(n_experts);
    const auto score_of = [&](int32_t e) -> float {
      return row_rho[e] + (bias ? bias[e] : 0.0f);
    };
    const int32_t lim = std::min(k, n_experts);
    std::partial_sort(
        order.begin(), order.begin() + lim, order.end(),
        [&](int32_t a, int32_t b) {
          const float sa = score_of(a);
          const float sb = score_of(b);
          if (sa != sb) return sa > sb;
          return a < b;
        });
    for (int32_t j = 0; j < lim && static_cast<int32_t>(out.selected_experts.size()) < Ke; ++j) {
      const int32_t e = order[static_cast<size_t>(j)];
      if (!chosen[static_cast<size_t>(e)]) {
        chosen[static_cast<size_t>(e)] = 1u;
        out.selected_experts.push_back(e);
      }
    }
  };

  // Early-position reserve schedule delta:
  // top-2 of row 1 (first draft row), top-2 of row 0 (pending), top-1 of row 2, top-1 of row 3.
  add_row_top_k(1, 2);
  add_row_top_k(0, 2);
  add_row_top_k(2, 1);
  add_row_top_k(3, 1);

  // Fill remaining slots up to Ke by highest pooled score s[e].
  if (static_cast<int32_t>(out.selected_experts.size()) < Ke) {
    std::sort(
        order.begin(), order.end(),
        [&](int32_t a, int32_t b) {
          const float sa = out.pooled_scores[static_cast<size_t>(a)];
          const float sb = out.pooled_scores[static_cast<size_t>(b)];
          if (sa != sb) return sa > sb;
          return a < b;
        });
    for (int32_t e : order) {
      if (static_cast<int32_t>(out.selected_experts.size()) >= Ke) break;
      if (!chosen[static_cast<size_t>(e)]) {
        chosen[static_cast<size_t>(e)] = 1u;
        out.selected_experts.push_back(e);
      }
    }
  }

  // Per-row gate renormalization: tilde_rho[i, e] = rho[i, e]^eta / sum_{e' in S} rho[i, e']^eta
  std::vector<double> powered(static_cast<size_t>(Ke), 0.0);
  for (int32_t i = 0; i < B; ++i) {
    const float* row_rho = rho + static_cast<size_t>(i) * static_cast<size_t>(n_experts);
    double denom = 0.0;
    for (int32_t s = 0; s < Ke; ++s) {
      const float r = std::max(0.0f, row_rho[out.selected_experts[static_cast<size_t>(s)]]);
      const double p = (r > 0.0f) ? std::pow(static_cast<double>(r), static_cast<double>(eta)) : 0.0;
      powered[static_cast<size_t>(s)] = p;
      denom += p;
    }
    float* w_row = out.weights.data() + static_cast<size_t>(i) * static_cast<size_t>(Ke);
    if (denom > 0.0) {
      for (int32_t s = 0; s < Ke; ++s) {
        w_row[s] = static_cast<float>(powered[static_cast<size_t>(s)] / denom);
      }
    } else {
      const float u = 1.0f / static_cast<float>(Ke);
      for (int32_t s = 0; s < Ke; ++s) w_row[s] = u;
    }
  }

  return true;
}

// ---------------------------------------------------------------------------
// 4. Prediction Carry (Soft-Embedding Carry Across Verification Steps)
// ---------------------------------------------------------------------------

struct SoloSpecCarryEntry {
  int32_t token_id = 0;
  float prob = 0.0f;
};

struct SoloSpecCarrySlot {
  int32_t count = 0;  // 0 .. kMaxCarryTopK
  std::array<SoloSpecCarryEntry, kMaxCarryTopK> entries{};
};

struct SoloSpecCarryState {
  int32_t block_size = 16;
  int32_t carry_top_k = 8;
  int32_t valid_len = 0;  // slots[0..valid_len-1] hold stored top-K distributions (<= block_size)
  std::array<SoloSpecCarrySlot, kMaxBlockSize> slots{};

  void clear() noexcept {
    valid_len = 0;
    for (auto& s : slots) s.count = 0;
  }

  // Populates slot `pos` with top-K (token_id, prob) pairs extracted from a probability vector.
  bool set_slot_from_probs(
      int32_t pos,
      std::span<const float> probs,
      int32_t top_k,
      bool renormalize = true) {
    if (pos < 0 || pos >= kMaxBlockSize || probs.empty() || top_k <= 0) return false;
    const int32_t k = std::min({top_k, kMaxCarryTopK, static_cast<int32_t>(probs.size())});
    std::vector<int32_t> idx(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) idx[i] = static_cast<int32_t>(i);
    std::partial_sort(
        idx.begin(), idx.begin() + k, idx.end(),
        [&](int32_t a, int32_t b) {
          const float pa = probs[static_cast<size_t>(a)];
          const float pb = probs[static_cast<size_t>(b)];
          if (pa != pb) return pa > pb;
          return a < b;
        });

    auto& slot = slots[static_cast<size_t>(pos)];
    slot.count = k;
    double sum = 0.0;
    for (int32_t m = 0; m < k; ++m) {
      const int32_t tid = idx[static_cast<size_t>(m)];
      const float p = std::max(0.0f, probs[static_cast<size_t>(tid)]);
      slot.entries[static_cast<size_t>(m)] = {tid, p};
      sum += static_cast<double>(p);
    }
    if (renormalize && sum > 0.0) {
      for (int32_t m = 0; m < k; ++m) {
        slot.entries[static_cast<size_t>(m)].prob =
            static_cast<float>(static_cast<double>(slot.entries[static_cast<size_t>(m)].prob) / sum);
      }
    }
    if (pos + 1 > valid_len) valid_len = pos + 1;
    return true;
  }

  // Shifts stored suffix slots left by committed count `a` in-place.
  void shift_by(int32_t committed_count) noexcept {
    if (committed_count <= 0) return;
    if (committed_count >= valid_len) {
      clear();
      return;
    }
    const int32_t remain = valid_len - committed_count;
    for (int32_t i = 0; i < remain; ++i) {
      slots[static_cast<size_t>(i)] = slots[static_cast<size_t>(i + committed_count)];
    }
    for (int32_t i = remain; i < valid_len; ++i) {
      slots[static_cast<size_t>(i)].count = 0;
    }
    valid_len = remain;
  }
};

// Builds draft block input embeddings [block_size, hidden]:
//   - Position 0: exact embedding E[pending_token_id]
//   - For 1 <= j < block_size - committed_count (when carry slot [committed_count + j] is valid):
//       out[j] = sum_{m=0..K-1} pi[committed_count + j][m] * E[tok[committed_count + j][m]]
//   - Remaining positions: E[mask_token_id]
[[nodiscard]] inline bool build_carry_embeddings_host(
    const SoloSpecCarryState& carry,
    int32_t committed_count,
    int32_t pending_token_id,
    int32_t mask_token_id,
    int32_t block_size,
    const float* token_embeddings,
    int32_t vocab_size,
    int32_t hidden,
    float* out_embeddings) noexcept {
  if (!token_embeddings || !out_embeddings || block_size <= 0 || block_size > kMaxBlockSize ||
      vocab_size <= 0 || hidden <= 0 || committed_count < 0) {
    return false;
  }
  if (pending_token_id < 0 || pending_token_id >= vocab_size ||
      mask_token_id < 0 || mask_token_id >= vocab_size) {
    return false;
  }

  const auto h = static_cast<size_t>(hidden);
  const float* pending_emb = token_embeddings + static_cast<size_t>(pending_token_id) * h;
  const float* mask_emb = token_embeddings + static_cast<size_t>(mask_token_id) * h;

  // Row 0: pending token embedding.
  std::memcpy(out_embeddings, pending_emb, h * sizeof(float));

  const int32_t carry_limit = std::max(1, block_size - committed_count);
  for (int32_t j = 1; j < block_size; ++j) {
    float* dst = out_embeddings + static_cast<size_t>(j) * h;
    const int32_t src_idx = committed_count + j;
    const bool use_carry = (j < carry_limit) && (src_idx >= 0) && (src_idx < carry.valid_len) &&
                           (src_idx < kMaxBlockSize) &&
                           (carry.slots[static_cast<size_t>(src_idx)].count > 0);
    if (!use_carry) {
      std::memcpy(dst, mask_emb, h * sizeof(float));
      continue;
    }

    const auto& slot = carry.slots[static_cast<size_t>(src_idx)];
    const int32_t k = std::min(slot.count, kMaxCarryTopK);
    std::fill_n(dst, h, 0.0f);
    for (int32_t m = 0; m < k; ++m) {
      const int32_t tid = slot.entries[static_cast<size_t>(m)].token_id;
      const float prob = slot.entries[static_cast<size_t>(m)].prob;
      if (tid < 0 || tid >= vocab_size) return false;
      const float* e_tok = token_embeddings + static_cast<size_t>(tid) * h;
      for (size_t d = 0; d < h; ++d) {
        dst[d] += prob * e_tok[d];
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 5. LiteTree 2-Gram Scorer, Gumbel Hedge, Best-First Tree & Lossless Verifier
// ---------------------------------------------------------------------------

struct VellumTreePlan {
  static constexpr int32_t kMaxNodes = kMaxTreeNodes;

  int32_t n_nodes = 0;
  int32_t base_pos = 0;
  std::array<int32_t, kMaxTreeNodes> token_ids{};
  std::array<int32_t, kMaxTreeNodes> parent_idx{};
  std::array<int32_t, kMaxTreeNodes> depth{};
  std::array<int32_t, kMaxTreeNodes> logical_pos{};
  std::array<uint32_t, kMaxTreeNodes> ancestry_mask{};
  std::array<int32_t, kMaxTreeNodes> child_count{};
  std::array<std::array<int32_t, kMaxTreeNodes>, kMaxTreeNodes> children{};

  bool rebuild_metadata() noexcept {
    if (n_nodes < 1 || n_nodes > kMaxTreeNodes) return false;
    child_count.fill(0);
    for (int32_t u = 0; u < n_nodes; ++u) {
      const int32_t p = parent_idx[static_cast<size_t>(u)];
      if (u == 0) {
        if (p != -1) return false;
        depth[0] = 0;
        logical_pos[0] = base_pos;
        ancestry_mask[0] = 1u;
      } else {
        if (p < 0 || p >= u) return false;
        depth[static_cast<size_t>(u)] = depth[static_cast<size_t>(p)] + 1;
        logical_pos[static_cast<size_t>(u)] = base_pos + depth[static_cast<size_t>(u)];
        ancestry_mask[static_cast<size_t>(u)] =
            ancestry_mask[static_cast<size_t>(p)] | (1u << static_cast<uint32_t>(u));
        const int32_t cc = child_count[static_cast<size_t>(p)];
        if (cc >= kMaxTreeNodes) return false;
        children[static_cast<size_t>(p)][static_cast<size_t>(cc)] = u;
        child_count[static_cast<size_t>(p)] = cc + 1;
      }
    }
    return true;
  }

  [[nodiscard]] bool validate() const noexcept {
    if (n_nodes < 1 || n_nodes > kMaxTreeNodes) return false;
    if (parent_idx[0] != -1 || depth[0] != 0 || logical_pos[0] != base_pos ||
        ancestry_mask[0] != 1u) {
      return false;
    }
    std::array<int32_t, kMaxTreeNodes> expected_cc{};
    for (int32_t u = 1; u < n_nodes; ++u) {
      const int32_t p = parent_idx[static_cast<size_t>(u)];
      if (p < 0 || p >= u) return false;
      if (depth[static_cast<size_t>(u)] != depth[static_cast<size_t>(p)] + 1) return false;
      if (logical_pos[static_cast<size_t>(u)] != base_pos + depth[static_cast<size_t>(u)]) {
        return false;
      }
      const uint32_t exp_mask =
          ancestry_mask[static_cast<size_t>(p)] | (1u << static_cast<uint32_t>(u));
      if (ancestry_mask[static_cast<size_t>(u)] != exp_mask) return false;
      ++expected_cc[static_cast<size_t>(p)];
    }
    for (int32_t u = 0; u < n_nodes; ++u) {
      const int32_t cc = child_count[static_cast<size_t>(u)];
      if (cc != expected_cc[static_cast<size_t>(u)] || cc < 0 || cc > kMaxTreeNodes) return false;
      for (int32_t i = 0; i < cc; ++i) {
        const int32_t c = children[static_cast<size_t>(u)][static_cast<size_t>(i)];
        if (c <= u || c >= n_nodes || parent_idx[static_cast<size_t>(c)] != u) return false;
        for (int32_t j = i + 1; j < cc; ++j) {
          const int32_t c2 = children[static_cast<size_t>(u)][static_cast<size_t>(j)];
          if (c == c2 || token_ids[static_cast<size_t>(c)] == token_ids[static_cast<size_t>(c2)]) {
            return false;
          }
        }
      }
    }
    return true;
  }

  [[nodiscard]] int32_t find_child_by_token(int32_t parent, int32_t token_id) const noexcept {
    if (parent < 0 || parent >= n_nodes) return -1;
    const int32_t cc = child_count[static_cast<size_t>(parent)];
    for (int32_t i = 0; i < cc; ++i) {
      const int32_t c = children[static_cast<size_t>(parent)][static_cast<size_t>(i)];
      if (token_ids[static_cast<size_t>(c)] == token_id) return c;
    }
    return -1;
  }
};

// Clean-room LiteTree 2-gram candidate scorer.
//   S_j(c | s) = log_softmax_c(tau * log_q[j][c] + mlp_bias(log_q, depth, h_j)
//                              + bilinear_match(E[parent], E[c], h_j))
// Zero-init invariant: when untrained (tau = 1, all linear/MLP weights = 0),
// S_j(c | s) reproduces the drafter's exact marginal ranking!
struct TokenEmbedLookup {
  bool (*read_row)(const void* ctx, int32_t token_id, float* dst, int32_t dim) noexcept = nullptr;
  const void* ctx = nullptr;
};

struct SoloSpecLiteTreeHead {
  bool loaded = false;
  int32_t hidden_dim = 0;
  int32_t embed_dim = 0;
  int32_t proj_dim = 0;
  int32_t mlp_hidden = 0;
  float tau = 1.0f;
  bool multiplicative = false;

  // Bilinear match parameters:
  //   u_p = w_parent [proj_dim, embed_dim] @ E[parent] + b_parent
  //   v_c = w_child  [proj_dim, embed_dim] @ E[c]      + b_child
  //   g_j = w_ctx    [proj_dim, hidden_dim] @ h_j      + b_ctx
  //   bilinear = dot(u_p + g_j, v_c)  (additive) or dot(u_p * g_j, v_c) (multiplicative)
  std::vector<float> w_parent;
  std::vector<float> b_parent;
  std::vector<float> w_child;
  std::vector<float> b_child;
  std::vector<float> w_ctx;
  std::vector<float> b_ctx;

  // Bias MLP: features = [log_q_c, depth_norm] -> mlp_w1 [mlp_hidden, 2] + mlp_b1 -> SiLU
  //           -> mlp_w2 [1, mlp_hidden] + mlp_b2
  std::vector<float> mlp_w1;
  std::vector<float> mlp_b1;
  std::vector<float> mlp_w2;
  float mlp_b2 = 0.0f;

  void init_zero(int32_t hidden, int32_t embed, int32_t proj, int32_t mlp_h) {
    loaded = true;
    hidden_dim = hidden;
    embed_dim = embed;
    proj_dim = proj;
    mlp_hidden = mlp_h;
    tau = 1.0f;
    multiplicative = false;
    w_parent.assign(static_cast<size_t>(proj) * static_cast<size_t>(embed), 0.0f);
    b_parent.assign(static_cast<size_t>(proj), 0.0f);
    w_child.assign(static_cast<size_t>(proj) * static_cast<size_t>(embed), 0.0f);
    b_child.assign(static_cast<size_t>(proj), 0.0f);
    w_ctx.assign(static_cast<size_t>(proj) * static_cast<size_t>(hidden), 0.0f);
    b_ctx.assign(static_cast<size_t>(proj), 0.0f);
    mlp_w1.assign(static_cast<size_t>(mlp_h) * 2u, 0.0f);
    mlp_b1.assign(static_cast<size_t>(mlp_h), 0.0f);
    mlp_w2.assign(static_cast<size_t>(mlp_h), 0.0f);
    mlp_b2 = 0.0f;
  }

  static bool load_from_safetensors(
      const SafetensorsView& st,
      SoloSpecLiteTreeHead& out,
      std::string& err) {
    out = SoloSpecLiteTreeHead{};
    const auto find_any = [&](std::string_view base) -> const SafetensorsTensorView* {
      if (const auto* t = st.find_tensor(base)) return t;
      return st.find_tensor("litetree." + std::string(base));
    };
    const auto decode_vec = [&](const SafetensorsTensorView& tv, std::vector<float>& dst) -> bool {
      const auto dt = safetensors_to_lora_dtype(tv.dtype);
      if (!dt) return false;
      int64_t total = 1;
      for (int64_t d : tv.shape) total *= d;
      if (total <= 0) return false;
      dst.resize(static_cast<size_t>(total));
      if (tv.shape.size() == 2) {
        const auto rows = static_cast<int32_t>(tv.shape[0]);
        const auto cols = static_cast<int32_t>(tv.shape[1]);
        for (int32_t r = 0; r < rows; ++r) {
          if (!decode_lora_row_f32(
                  tv.data, tv.n_bytes(), *dt, r, cols,
                  dst.data() + static_cast<size_t>(r) * static_cast<size_t>(cols))) {
            return false;
          }
        }
        return true;
      }
      return decode_lora_row_f32(
          tv.data, tv.n_bytes(), *dt, 0, static_cast<int32_t>(total), dst.data());
    };

    const auto* wp = find_any("w_parent");
    const auto* wc = find_any("w_child");
    if (!wp || !wc || wp->shape.size() != 2 || wc->shape.size() != 2) {
      err = "LiteTree safetensors missing 2D w_parent / w_child tensors";
      return false;
    }
    if (wp->shape[0] != wc->shape[0] || wp->shape[1] != wc->shape[1]) {
      err = "LiteTree w_parent and w_child shape mismatch";
      return false;
    }
    out.proj_dim = static_cast<int32_t>(wp->shape[0]);
    out.embed_dim = static_cast<int32_t>(wp->shape[1]);
    if (!decode_vec(*wp, out.w_parent) || !decode_vec(*wc, out.w_child)) {
      err = "failed decoding LiteTree w_parent / w_child";
      return false;
    }

    if (const auto* bp = find_any("b_parent")) {
      if (!decode_vec(*bp, out.b_parent) ||
          static_cast<int32_t>(out.b_parent.size()) != out.proj_dim) {
        err = "invalid LiteTree b_parent";
        return false;
      }
    } else {
      out.b_parent.assign(static_cast<size_t>(out.proj_dim), 0.0f);
    }

    if (const auto* bc = find_any("b_child")) {
      if (!decode_vec(*bc, out.b_child) ||
          static_cast<int32_t>(out.b_child.size()) != out.proj_dim) {
        err = "invalid LiteTree b_child";
        return false;
      }
    } else {
      out.b_child.assign(static_cast<size_t>(out.proj_dim), 0.0f);
    }

    if (const auto* wctx = find_any("w_ctx")) {
      if (wctx->shape.size() != 2 || wctx->shape[0] != out.proj_dim) {
        err = "invalid LiteTree w_ctx shape";
        return false;
      }
      out.hidden_dim = static_cast<int32_t>(wctx->shape[1]);
      if (!decode_vec(*wctx, out.w_ctx)) {
        err = "failed decoding LiteTree w_ctx";
        return false;
      }
    } else {
      out.hidden_dim = 0;
    }
    if (const auto* bctx = find_any("b_ctx")) {
      if (!decode_vec(*bctx, out.b_ctx) ||
          static_cast<int32_t>(out.b_ctx.size()) != out.proj_dim) {
        err = "invalid LiteTree b_ctx";
        return false;
      }
    } else {
      out.b_ctx.assign(static_cast<size_t>(out.proj_dim), 0.0f);
    }

    if (const auto* t_tau = find_any("tau")) {
      std::vector<float> tmp;
      if (!decode_vec(*t_tau, tmp) || tmp.size() != 1) {
        err = "invalid LiteTree tau scalar";
        return false;
      }
      out.tau = tmp[0];
    }

    if (const auto* t_mode = find_any("bilinear_mode")) {
      std::vector<float> tmp;
      if (!decode_vec(*t_mode, tmp) || tmp.size() != 1 ||
          !std::isfinite(tmp[0]) || tmp[0] < -0.5f || tmp[0] > 1.5f) {
        err = "invalid LiteTree bilinear_mode scalar (expected finite value in [-0.5, 1.5])";
        return false;
      }
      out.multiplicative = (tmp[0] >= 0.5f);
    }

    if (const auto* mw1 = find_any("mlp_w1")) {
      if (mw1->shape.size() != 2 || mw1->shape[1] != 2) {
        err = "invalid LiteTree mlp_w1 shape (expected [mlp_hidden, 2])";
        return false;
      }
      out.mlp_hidden = static_cast<int32_t>(mw1->shape[0]);
      if (!decode_vec(*mw1, out.mlp_w1)) {
        err = "failed decoding LiteTree mlp_w1";
        return false;
      }
      if (const auto* mb1 = find_any("mlp_b1")) {
        if (!decode_vec(*mb1, out.mlp_b1) ||
            static_cast<int32_t>(out.mlp_b1.size()) != out.mlp_hidden) {
          err = "invalid LiteTree mlp_b1";
          return false;
        }
      } else {
        out.mlp_b1.assign(static_cast<size_t>(out.mlp_hidden), 0.0f);
      }
      if (const auto* mw2 = find_any("mlp_w2")) {
        if (!decode_vec(*mw2, out.mlp_w2) ||
            static_cast<int32_t>(out.mlp_w2.size()) != out.mlp_hidden) {
          err = "invalid LiteTree mlp_w2";
          return false;
        }
      } else {
        out.mlp_w2.assign(static_cast<size_t>(out.mlp_hidden), 0.0f);
      }
      if (const auto* mb2 = find_any("mlp_b2")) {
        std::vector<float> tmp;
        if (!decode_vec(*mb2, tmp) || tmp.size() != 1) {
          err = "invalid LiteTree mlp_b2";
          return false;
        }
        out.mlp_b2 = tmp[0];
      }
    }

    out.loaded = true;
    return true;
  }

  static bool load_from_safetensors_file(
      const std::string& path,
      SoloSpecLiteTreeHead& out,
      std::string& err) {
    SafetensorsView st;
    if (!SafetensorsView::open(path, st, err)) return false;
    return load_from_safetensors(st, out, err);
  }

  // Computes conditional log-probabilities S_j(c | parent, h_j) for K candidates.
  // When !loaded, copies cand_log_q verbatim (exact marginal fallback).
  // Supports either dense token_embeddings [vocab, embed_dim] or on-demand embed_lookup.
  bool score_candidates(
      int32_t parent_token_id,
      int32_t draft_depth,
      std::span<const int32_t> cand_tokens,
      std::span<const float> cand_log_q,
      const float* token_embeddings,  // optional [vocab_size, embed_dim]
      int32_t vocab_size,
      const float* h_j,               // optional [hidden_dim]
      std::span<float> out_log_scores,
      TokenEmbedLookup embed_lookup = {}) const {
    const size_t K = cand_tokens.size();
    if (K == 0 || cand_log_q.size() != K || out_log_scores.size() != K) return false;

    if (!loaded) {
      for (size_t i = 0; i < K; ++i) out_log_scores[i] = cand_log_q[i];
      return true;
    }

    // Precompute parent + context projection vector u_eff = u_p (+ or *) g_j in R^{proj_dim},
    // then factor w_eff = W_child^T @ u_eff in R^{embed_dim} so each candidate is a single dot!
    std::vector<float> e_buf;
    auto fetch_embed = [&](int32_t tok) -> const float* {
      if (tok < 0 || (vocab_size > 0 && tok >= vocab_size)) return nullptr;
      if (token_embeddings != nullptr) {
        return token_embeddings + static_cast<size_t>(tok) * static_cast<size_t>(embed_dim);
      }
      if (embed_lookup.read_row != nullptr) {
        e_buf.resize(static_cast<size_t>(embed_dim));
        if (embed_lookup.read_row(embed_lookup.ctx, tok, e_buf.data(), embed_dim)) {
          return e_buf.data();
        }
      }
      return nullptr;
    };

    const bool has_embed_src = (token_embeddings != nullptr || embed_lookup.read_row != nullptr);
    const float* e_p = (proj_dim > 0 && embed_dim > 0 && has_embed_src) ? fetch_embed(parent_token_id) : nullptr;
    const bool use_bilinear = (e_p != nullptr);
    std::vector<float> w_eff;
    double child_bias_dot = 0.0;
    if (use_bilinear) {
      std::vector<float> u_eff(static_cast<size_t>(proj_dim), 0.0f);
      const bool use_ctx = (h_j != nullptr && hidden_dim > 0 && !w_ctx.empty());
      for (int32_t p = 0; p < proj_dim; ++p) {
        double u_par = static_cast<double>(b_parent[static_cast<size_t>(p)]);
        const float* wp_row = w_parent.data() + static_cast<size_t>(p) * static_cast<size_t>(embed_dim);
        for (int32_t d = 0; d < embed_dim; ++d) {
          u_par += static_cast<double>(wp_row[d]) * static_cast<double>(e_p[d]);
        }
        double u_eff_p = u_par;
        if (use_ctx) {
          double h_ctx = static_cast<double>(b_ctx[static_cast<size_t>(p)]);
          const float* wc_row = w_ctx.data() + static_cast<size_t>(p) * static_cast<size_t>(hidden_dim);
          for (int32_t d = 0; d < hidden_dim; ++d) {
            h_ctx += static_cast<double>(wc_row[d]) * static_cast<double>(h_j[d]);
          }
          u_eff_p = multiplicative ? (u_par * h_ctx) : (u_par + h_ctx);
        }
        u_eff[static_cast<size_t>(p)] = static_cast<float>(u_eff_p);
        child_bias_dot += u_eff_p * static_cast<double>(b_child[static_cast<size_t>(p)]);
      }
      w_eff.assign(static_cast<size_t>(embed_dim), 0.0f);
      for (int32_t p = 0; p < proj_dim; ++p) {
        const float up = u_eff[static_cast<size_t>(p)];
        const float* wch_row = w_child.data() + static_cast<size_t>(p) * static_cast<size_t>(embed_dim);
        for (int32_t d = 0; d < embed_dim; ++d) {
          w_eff[static_cast<size_t>(d)] += up * wch_row[d];
        }
      }
    }

    const float depth_norm = static_cast<float>(draft_depth) / static_cast<float>(kMaxBlockSize);
    std::vector<double> raw_z(K, 0.0);
    double max_z = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < K; ++i) {
      double z = static_cast<double>(tau) * static_cast<double>(cand_log_q[i]);

      // Bias MLP contribution.
      if (mlp_hidden > 0 && !mlp_w1.empty() && !mlp_w2.empty()) {
        double mlp_out = static_cast<double>(mlp_b2);
        for (int32_t h = 0; h < mlp_hidden; ++h) {
          const double pre =
              static_cast<double>(mlp_w1[static_cast<size_t>(h) * 2u + 0u]) *
                  static_cast<double>(cand_log_q[i]) +
              static_cast<double>(mlp_w1[static_cast<size_t>(h) * 2u + 1u]) *
                  static_cast<double>(depth_norm) +
              static_cast<double>(mlp_b1[static_cast<size_t>(h)]);
          const double act = pre / (1.0 + std::exp(-pre));  // SiLU
          mlp_out += static_cast<double>(mlp_w2[static_cast<size_t>(h)]) * act;
        }
        z += mlp_out;
      }

      // Bilinear parent-child match contribution via factored w_eff.
      if (use_bilinear) {
        if (const float* e_c = fetch_embed(cand_tokens[i])) {
          double bmatch = child_bias_dot;
          for (int32_t d = 0; d < embed_dim; ++d) {
            bmatch += static_cast<double>(w_eff[static_cast<size_t>(d)]) * static_cast<double>(e_c[d]);
          }
          z += bmatch;
        }
      }

      raw_z[i] = z;
      if (z > max_z) max_z = z;
    }

    // Preserve total top-K marginal probability mass log(sum_i exp(cand_log_q[i])) <= 0
    // so conditional scores stay calibrated across depths (zero-init recovers cand_log_q verbatim).
    double max_q = -1e300;
    for (size_t i = 0; i < K; ++i) {
      if (static_cast<double>(cand_log_q[i]) > max_q) max_q = static_cast<double>(cand_log_q[i]);
    }
    double sum_exp_q = 0.0;
    for (size_t i = 0; i < K; ++i) {
      sum_exp_q += std::exp(static_cast<double>(cand_log_q[i]) - max_q);
    }
    const double log_mass_topk = std::min(0.0, max_q + std::log(std::max(sum_exp_q, 1e-300)));

    double sum_exp = 0.0;
    for (size_t i = 0; i < K; ++i) sum_exp += std::exp(raw_z[i] - max_z);
    const double lse = max_z + std::log(std::max(sum_exp, 1e-300));
    for (size_t i = 0; i < K; ++i) {
      out_log_scores[i] = static_cast<float>((raw_z[i] - lse) + log_mass_topk);
    }
    return true;
  }
};

// Deterministic keyed Gumbel(0, 1) noise G(seed, pos, token_id).
[[nodiscard]] inline double keyed_gumbel_noise(
    uint64_t seed,
    int32_t pos,
    int32_t token_id) noexcept {
  uint64_t h = seed ^ 0x517cc1b727220a95ull;
  h = detail::splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(pos)) * 0x9e3779b97f4a7c15ull));
  h = detail::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(token_id)));
  // Open-interval uniform u in (0, 1) with 53-bit precision.
  const double u = (static_cast<double>(h >> 11u) + 0.5) / static_cast<double>(1ull << 53u);
  return -std::log(-std::log(u));
}

struct GumbelHedgeParams {
  bool enabled = false;
  float temperature = 0.0f;
  float hedge_weight = 0.5f;
  uint64_t seed = 0;
  bool preserve_draft_mass = false;
};

// Applies Gumbel hedge within the drafter's candidate nucleus:
//   hedged = (1 - w) * pi_norm + w * softmax(log(pi_norm) + G(seed, pos, token_id))
// Active only when temperature > 0 and hedge_weight > 0 (otherwise returns pi unchanged).
[[nodiscard]] inline bool apply_gumbel_hedge(
    std::span<const int32_t> cand_tokens,
    std::span<const float> pi,
    uint64_t seed,
    int32_t pos,
    float temperature,
    float hedge_weight,
    std::span<float> out_probs) noexcept {
  const size_t K = cand_tokens.size();
  if (K == 0 || pi.size() != K || out_probs.size() != K) return false;

  if (temperature <= 0.0f || hedge_weight <= 0.0f) {
    for (size_t i = 0; i < K; ++i) out_probs[i] = pi[i];
    return true;
  }

  const double w = std::clamp(static_cast<double>(hedge_weight), 0.0, 1.0);
  double pi_sum = 0.0;
  for (size_t i = 0; i < K; ++i) {
    pi_sum += static_cast<double>(std::max(0.0f, pi[i]));
  }
  if (pi_sum <= 0.0) {
    const float u = 1.0f / static_cast<float>(K);
    for (size_t i = 0; i < K; ++i) out_probs[i] = u;
    return true;
  }

  std::vector<double> pi_norm(K, 0.0);
  std::vector<double> pert(K, 0.0);
  double max_pert = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < K; ++i) {
    const double p = static_cast<double>(std::max(0.0f, pi[i])) / pi_sum;
    pi_norm[i] = p;
    const double lp = std::log(std::max(p, 1e-30));
    const double z = lp + keyed_gumbel_noise(seed, pos, cand_tokens[i]);
    pert[i] = z;
    if (z > max_pert) max_pert = z;
  }

  double sum_exp = 0.0;
  for (size_t i = 0; i < K; ++i) sum_exp += std::exp(pert[i] - max_pert);
  const double inv_sum = 1.0 / std::max(sum_exp, 1e-300);

  for (size_t i = 0; i < K; ++i) {
    const double q_gumbel = std::exp(pert[i] - max_pert) * inv_sum;
    out_probs[i] = static_cast<float>((1.0 - w) * pi_norm[i] + w * q_gumbel);
  }
  return true;
}

// One owner's B4 verify costs. A topological prefix remains a complete
// verification tree; its expected progress is the sum of node reach masses.
// When draft and verify timings are reported separately via settle_split(),
// post-draft width selection optimizes exact sunk-cost marginal savings over
// N in {1..kMaxAdaptiveN} (allowing N=1 to skip speculative verify on weak drafts),
// while pre-draft budget settlement still accounts total draft + verify cost.
struct B4VerifyCosts {
  static constexpr int kMaxAdaptiveN = 8;
  std::array<double, kMaxAdaptiveN + 1> ms{};
  std::array<int, kMaxAdaptiveN + 1> observations{};
  std::array<double, kMaxAdaptiveN + 1> verify_ms{};
  std::array<int, kMaxAdaptiveN + 1> verify_obs{};
  double draft_ms{};
  int draft_obs{};
  double paid_ms{};
  int paid_tokens{};
  int paid_steps{};
  bool retired{};

  [[nodiscard]] bool permit() const noexcept {
    return observations[1] == 2 && !retired;
  }

  // Compare committed tokens, not proposed rows or estimated reach. Stop
  // paying for a losing drafter for this request, not the whole serve.
  void settle(int rows, int committed, double elapsed_ms) noexcept {
    if (retired || rows < 1 || rows > kMaxAdaptiveN || committed < 1 || committed > rows ||
        !std::isfinite(elapsed_ms) || elapsed_ms <= 0) return;
    observe(rows, elapsed_ms);
    if (rows == 1) return;
    settle_budget(committed, elapsed_ms, ms[1]);
  }

  void settle_split(int rows, int committed, double d_ms, double v_ms) noexcept {
    if (retired || rows < 1 || rows > kMaxAdaptiveN || committed < 1 || committed > rows ||
        !std::isfinite(d_ms) || d_ms < 0 || !std::isfinite(v_ms) || v_ms <= 0) return;
    observe_verify(rows, v_ms);
    if (d_ms == 0.0) {
      if (rows == 1) observe(1, v_ms);
      return;
    }
    observe_draft(d_ms);
    const double total_ms = d_ms + v_ms;
    if (rows >= 2) observe(rows, total_ms);
    const double ord_ms = (verify_obs[1] >= 1) ? verify_ms[1] : ms[1];
    settle_budget(committed, total_ms, ord_ms);
  }

  void observe(int n, double elapsed_ms) noexcept {
    if (n < 1 || n > kMaxAdaptiveN || !std::isfinite(elapsed_ms) || elapsed_ms <= 0) return;
    const auto i = static_cast<size_t>(n);
    // Discard first-use graph setup once a second sample is available.
    ms[i] = observations[i] < 2 ? elapsed_ms : ms[i] + 0.125 * (elapsed_ms - ms[i]);
    if (observations[i] < 2) ++observations[i];
  }

  void observe_verify(int n, double v_ms) noexcept {
    if (n < 1 || n > kMaxAdaptiveN || !std::isfinite(v_ms) || v_ms <= 0) return;
    const auto i = static_cast<size_t>(n);
    verify_ms[i] = verify_obs[i] < 2 ? v_ms : verify_ms[i] + 0.125 * (v_ms - verify_ms[i]);
    if (verify_obs[i] < 2) ++verify_obs[i];
  }

  void observe_draft(double d_ms) noexcept {
    if (!std::isfinite(d_ms) || d_ms <= 0) return;
    draft_ms = draft_obs < 2 ? d_ms : draft_ms + 0.125 * (d_ms - draft_ms);
    if (draft_obs < 2) ++draft_obs;
  }

  int width(std::span<const double> reach) const noexcept {
    const int max_n = std::min<int>(kMaxAdaptiveN, static_cast<int>(reach.size()));
    if (max_n < 2) return 1;
    for (int n = 2; n <= max_n; ++n) {
      const double mass = reach[static_cast<size_t>(n - 1)];
      if (!std::isfinite(mass) || mass < 0 || mass > 1.0) return max_n;
    }

    // Split-timed sunk-cost mode: draft_ms is already spent, so choose
    // N in {1..max_n} maximizing net time saved: E[C(N)] * T_ord - T_verify(N).
    if (verify_obs[1] == 2) {
      const double ord_ms = verify_ms[1];
      // Do not burn a cold N=2 probe on an obviously dead draft.
      if (verify_obs[2] < 2) {
        return reach[1] < 0.20 ? 1 : 2;
      }
      const double v2 = verify_ms[2];
      const double step_delta = std::max(0.0, v2 - ord_ms);
      std::array<double, kMaxAdaptiveN + 1> v_est{};
      v_est[1] = ord_ms;
      v_est[2] = v2;
      for (int n = 3; n <= max_n; ++n) {
        v_est[static_cast<size_t>(n)] =
            (verify_obs[static_cast<size_t>(n)] == 2)
                ? verify_ms[static_cast<size_t>(n)]
                : (v_est[static_cast<size_t>(n - 1)] + step_delta);
      }

      double progress = 1.0;
      double best_saved = 0.0;  // N=1: 1 * ord_ms - ord_ms == 0.0
      int chosen = 1;
      for (int n = 2; n <= max_n; ++n) {
        progress += reach[static_cast<size_t>(n - 1)];
        const double saved = progress * ord_ms - v_est[static_cast<size_t>(n)];
        if (saved > best_saved) {
          best_saved = saved;
          chosen = n;
        }
      }
      return chosen;
    }

    // Legacy combined-cost mode (when only observe() was called).
    for (int n = max_n; n >= 2; --n) {
      if (observations[static_cast<size_t>(n)] < 2) return n;
    }
    double progress = 1.0;
    double best = 0.0;
    int chosen = max_n;
    for (int n = 2; n <= max_n; ++n) {
      progress += reach[static_cast<size_t>(n - 1)];
      const double rate = progress / ms[static_cast<size_t>(n)];
      if (rate >= best) {
        best = rate;
        chosen = n;
      }
    }
    return chosen;
  }

  int width(const std::array<double, 4>& reach) const noexcept {
    return width(std::span<const double>(reach.data(), reach.size()));
  }

 private:
  void settle_budget(int committed, double total_ms, double ord_ms) noexcept {
    paid_ms += total_ms;
    paid_tokens += committed;
    ++paid_steps;
    // Do not spend more than a calibration pair of ordinary steps in
    // accumulated losses just to sample every width. A single cold graph
    // cannot retire the draft. Credit every committed row, including roots.
    const double balance = paid_ms - paid_tokens * ord_ms;
    const bool over_budget = observations[1] == 2 && paid_steps >= 2 &&
                             balance >= 2.0 * ord_ms;
    if (over_budget || paid_steps == 6) {
      retired = balance >= 0.0;
      paid_ms = 0;
      paid_steps = paid_tokens = 0;
    }
  }
};

// Per-depth drafter candidate list (top-K token IDs and log probabilities).
struct DraftDepthCandidates {
  std::vector<int32_t> token_ids;
  std::vector<float> log_probs;
};

// Best-first verification tree builder rooted at pending_token_id (node 0).
// Produces a topologically sorted VellumTreePlan (parent_idx[u] < u for all u > 0)
// with at most max_nodes <= kMaxTreeNodes nodes.
[[nodiscard]] inline bool build_verify_tree(
    int32_t pending_token_id,
    int32_t base_pos,
    int32_t max_nodes,
    std::span<const DraftDepthCandidates> depth_candidates,
    VellumTreePlan& out_plan,
    const SoloSpecLiteTreeHead* litetree_head = nullptr,
    const float* token_embeddings = nullptr,
    int32_t vocab_size = 0,
    const float* depth_hidden_states = nullptr,  // optional [depth_candidates.size(), hidden_dim]
    int32_t hidden_dim = 0,
    const GumbelHedgeParams& hedge = {},
    TokenEmbedLookup embed_lookup = {},
    const B4VerifyCosts* b4_costs = nullptr) {
  if (max_nodes < 1 || max_nodes > kMaxTreeNodes || base_pos < 0) return false;

  out_plan = VellumTreePlan{};
  out_plan.base_pos = base_pos;
  out_plan.n_nodes = 1;
  out_plan.token_ids[0] = pending_token_id;
  out_plan.parent_idx[0] = -1;
  out_plan.depth[0] = 0;
  out_plan.logical_pos[0] = base_pos;
  out_plan.ancestry_mask[0] = 1u;

  const int32_t max_depth = static_cast<int32_t>(depth_candidates.size());

  struct ExpansionCand {
    double cum_log_prob;
    int32_t parent_node;
    int32_t depth;
    int32_t token_id;
  };
  struct CandCmp {
    bool operator()(const ExpansionCand& a, const ExpansionCand& b) const noexcept {
      if (a.cum_log_prob != b.cum_log_prob) return a.cum_log_prob < b.cum_log_prob;
      if (a.depth != b.depth) return a.depth > b.depth;
      if (a.parent_node != b.parent_node) return a.parent_node > b.parent_node;
      return a.token_id > b.token_id;
    }
  };

  std::priority_queue<ExpansionCand, std::vector<ExpansionCand>, CandCmp> pq;
  std::array<double, kMaxTreeNodes> node_cum_logp{};
  node_cum_logp[0] = 0.0;

  const auto expand_node = [&](int32_t parent_u) {
    const int32_t d = out_plan.depth[static_cast<size_t>(parent_u)];
    if (d >= max_depth) return;
    const auto& dc = depth_candidates[static_cast<size_t>(d)];
    const size_t K = std::min(dc.token_ids.size(), dc.log_probs.size());
    if (K == 0) return;

    // Deduplicate tokens while keeping highest marginal log_prob.
    std::vector<int32_t> uniq_toks;
    std::vector<float> uniq_logq;
    uniq_toks.reserve(K);
    uniq_logq.reserve(K);
    for (size_t i = 0; i < K; ++i) {
      const int32_t tid = dc.token_ids[i];
      const float lp = dc.log_probs[i];
      bool dup = false;
      for (size_t j = 0; j < uniq_toks.size(); ++j) {
        if (uniq_toks[j] == tid) {
          if (lp > uniq_logq[j]) uniq_logq[j] = lp;
          dup = true;
          break;
        }
      }
      if (!dup) {
        uniq_toks.push_back(tid);
        uniq_logq.push_back(lp);
      }
    }

    const size_t U = uniq_toks.size();
    std::vector<float> cond_logp(U, 0.0f);
    if (litetree_head != nullptr && litetree_head->loaded) {
      const float* h_j = (depth_hidden_states != nullptr && hidden_dim > 0)
                             ? (depth_hidden_states + static_cast<size_t>(d) * static_cast<size_t>(hidden_dim))
                             : nullptr;
      if (!litetree_head->score_candidates(
              out_plan.token_ids[static_cast<size_t>(parent_u)],
              d + 1,
              uniq_toks,
              uniq_logq,
              token_embeddings,
              vocab_size,
              h_j,
              cond_logp,
              embed_lookup)) {
        cond_logp = uniq_logq;
      }
    } else {
      cond_logp = uniq_logq;
    }

    // Optional Gumbel hedge for temperature > 0 / sample-and-match.
    if (hedge.enabled && hedge.temperature > 0.0f && hedge.hedge_weight > 0.0f) {
      double max_lp = -std::numeric_limits<double>::infinity();
      for (float lp : cond_logp) max_lp = std::max(max_lp, static_cast<double>(lp));
      // The head is fitted to full-vocabulary log probabilities. Temperature
      // and hedging redistribute the shortlisted mass, not the unseen tail.
      double log_mass = 0.0;
      double scale = 1.0;
      if (hedge.preserve_draft_mass) {
        if (!std::isfinite(max_lp)) return;
        double mass = 0.0;
        for (float lp : cond_logp) mass += std::exp(static_cast<double>(lp) - max_lp);
        log_mass = std::min(0.0, max_lp + std::log(mass));
        scale = 1.0 / std::max(0.05, static_cast<double>(hedge.temperature));
      }
      std::vector<float> pi(U, 0.0f);
      double sum = 0.0;
      for (size_t i = 0; i < U; ++i) {
        const double p = std::exp((static_cast<double>(cond_logp[i]) - max_lp) * scale);
        pi[i] = static_cast<float>(p);
        sum += p;
      }
      if (sum > 0.0) {
        for (size_t i = 0; i < U; ++i) pi[i] = static_cast<float>(static_cast<double>(pi[i]) / sum);
      }
      std::vector<float> hedged(U, 0.0f);
      if (apply_gumbel_hedge(
              uniq_toks, pi, hedge.seed, base_pos + d + 1,
              hedge.temperature, hedge.hedge_weight, hedged)) {
        for (size_t i = 0; i < U; ++i) {
          cond_logp[i] = static_cast<float>(log_mass + std::log(std::max(static_cast<double>(hedged[i]), 1e-30)));
        }
      }
    }

    const double base_lp = node_cum_logp[static_cast<size_t>(parent_u)];
    for (size_t i = 0; i < U; ++i) {
      pq.push(ExpansionCand{
          base_lp + static_cast<double>(cond_logp[i]),
          parent_u,
          d + 1,
          uniq_toks[i],
      });
    }
  };

  expand_node(0);

  while (out_plan.n_nodes < max_nodes && !pq.empty()) {
    const auto top = pq.top();
    pq.pop();
    const int32_t u = out_plan.n_nodes++;
    out_plan.token_ids[static_cast<size_t>(u)] = top.token_id;
    out_plan.parent_idx[static_cast<size_t>(u)] = top.parent_node;
    out_plan.depth[static_cast<size_t>(u)] = top.depth;
    out_plan.logical_pos[static_cast<size_t>(u)] = base_pos + top.depth;
    node_cum_logp[static_cast<size_t>(u)] = top.cum_log_prob;
    if (out_plan.n_nodes < max_nodes) expand_node(u);
  }

  if (b4_costs && max_nodes >= 2 && max_nodes <= B4VerifyCosts::kMaxAdaptiveN &&
      out_plan.n_nodes == max_nodes) {
    std::array<double, B4VerifyCosts::kMaxAdaptiveN> reach{};
    reach[0] = 1.0;
    for (int32_t u = 1; u < out_plan.n_nodes; ++u) {
      reach[static_cast<size_t>(u)] = std::exp(node_cum_logp[static_cast<size_t>(u)]);
    }
    out_plan.n_nodes = b4_costs->width(
        std::span<const double>(reach.data(), static_cast<size_t>(out_plan.n_nodes)));
  }
  return out_plan.rebuild_metadata() && out_plan.validate();
}

struct VerifyTreeParams {
  bool greedy = true;
  float temperature = 0.0f;         // Required > 0 when !greedy
  bool use_gumbel_max = true;       // Keyed Gumbel-Max sample-and-match when !greedy & no forced_uniforms
  int32_t eos_token_id = -1;        // -1 disables EOS early stop
  int32_t max_new_tokens = -1;      // -1 disables generation budget cap
  uint64_t rng_seed = 0;
  std::span<const double> forced_uniforms{};  // Optional deterministic U[0,1) draws per depth step
};

struct VerifyTreeResult {
  int32_t accepted_draft_count = 0;  // Number of matched draft nodes `a` (>= 0)
  int32_t accepted_path_len = 0;     // `a + 1` (root node 0 + `a` matched draft nodes)
  std::array<int32_t, kMaxTreeNodes> accepted_path{};
  int32_t n_committed = 0;           // Committed output tokens (matched draft tokens + bonus, capped by EOS/budget)
  std::array<int32_t, kMaxTreeNodes + 1> committed_tokens{};
  int32_t last_accepted_node = 0;
  int32_t bonus_token = -1;          // -1 if terminated by EOS/budget before emitting bonus
  bool hit_eos = false;
  std::vector<int32_t> rejected_carry_nodes;   // All unaccepted tree nodes (topological order)
  std::vector<int32_t> rejected_suffix_nodes;  // Deepest unaccepted descendant chain from last_accepted_node
};

// Exact lossless tree verification (greedy and sample-and-match).
// verifier_logits: [plan.n_nodes, vocab_size] row-major FP32 logits.
[[nodiscard]] inline bool verify_tree_host(
    const VellumTreePlan& plan,
    const float* verifier_logits,
    int32_t vocab_size,
    const VerifyTreeParams& params,
    VerifyTreeResult& out) {
  if (!plan.validate() || !verifier_logits || vocab_size <= 0) return false;
  if (!params.greedy && (!std::isfinite(params.temperature) || params.temperature <= 0.0f)) {
    return false;
  }

  out = VerifyTreeResult{};
  if (params.max_new_tokens == 0) {
    out.accepted_path[0] = 0;
    out.accepted_path_len = 1;
    out.last_accepted_node = 0;
    return true;
  }

  const auto sample_node_token = [&](int32_t node_idx, int32_t step) -> int32_t {
    const float* logits =
        verifier_logits + static_cast<size_t>(node_idx) * static_cast<size_t>(vocab_size);
    if (params.greedy) {
      int32_t best = 0;
      float best_v = logits[0];
      for (int32_t v = 1; v < vocab_size; ++v) {
        if (logits[v] > best_v) {
          best_v = logits[v];
          best = v;
        }
      }
      return best;
    }

    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    double max_scaled = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < vocab_size; ++v) {
      const double s = static_cast<double>(logits[v]) * inv_t;
      if (s > max_scaled) max_scaled = s;
    }

    if (params.use_gumbel_max && params.forced_uniforms.empty()) {
      // Exact Gumbel-Max sampling: argmax_v (log p(v) + G(seed, next_pos, v)).
      const int32_t next_pos = plan.logical_pos[static_cast<size_t>(node_idx)] + 1;
      int32_t best = 0;
      double best_score = -std::numeric_limits<double>::infinity();
      for (int32_t v = 0; v < vocab_size; ++v) {
        const double score =
            (static_cast<double>(logits[v]) * inv_t - max_scaled) +
            keyed_gumbel_noise(params.rng_seed, next_pos, v);
        if (score > best_score) {
          best_score = score;
          best = v;
        }
      }
      return best;
    }

    // Exact inverse-CDF sampling from softmax(logits / T).
    double u = 0.0;
    if (static_cast<size_t>(step) < params.forced_uniforms.size()) {
      u = std::clamp(params.forced_uniforms[static_cast<size_t>(step)], 0.0, 1.0 - 1e-15);
    } else {
      const uint64_t h = detail::splitmix64(
          params.rng_seed ^ (static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ull) ^ 0xd6e8feb86659fd93ull);
      u = static_cast<double>(h >> 11u) / static_cast<double>(1ull << 53u);
    }

    std::vector<double> probs(static_cast<size_t>(vocab_size), 0.0);
    double sum = 0.0;
    for (int32_t v = 0; v < vocab_size; ++v) {
      const double e = std::exp(static_cast<double>(logits[v]) * inv_t - max_scaled);
      probs[static_cast<size_t>(v)] = e;
      sum += e;
    }
    const double target = u * sum;
    double cdf = 0.0;
    for (int32_t v = 0; v < vocab_size; ++v) {
      cdf += probs[static_cast<size_t>(v)];
      if (target < cdf) return v;
    }
    return vocab_size - 1;
  };

  out.accepted_path[0] = 0;
  out.accepted_path_len = 1;
  out.last_accepted_node = 0;
  int32_t curr = 0;

  for (int32_t step = 0; step < kMaxTreeNodes; ++step) {
    if (params.max_new_tokens >= 0 && out.n_committed >= params.max_new_tokens) {
      break;
    }

    const int32_t target_tok = sample_node_token(curr, step);
    const int32_t matched_child = plan.find_child_by_token(curr, target_tok);

    if (matched_child >= 0) {
      out.committed_tokens[static_cast<size_t>(out.n_committed++)] = target_tok;
      out.accepted_path[static_cast<size_t>(out.accepted_path_len++)] = matched_child;
      out.accepted_draft_count++;
      out.last_accepted_node = matched_child;
      curr = matched_child;

      if (params.eos_token_id >= 0 && target_tok == params.eos_token_id) {
        out.hit_eos = true;
        break;
      }
      if (params.max_new_tokens >= 0 && out.n_committed >= params.max_new_tokens) {
        break;
      }
    } else {
      // Rejection or leaf bonus token.
      out.committed_tokens[static_cast<size_t>(out.n_committed++)] = target_tok;
      out.bonus_token = target_tok;
      if (params.eos_token_id >= 0 && target_tok == params.eos_token_id) {
        out.hit_eos = true;
      }
      break;
    }
  }

  // Record rejected carry indices (all unaccepted nodes + primary rejected suffix chain).
  uint32_t accepted_mask = 0u;
  for (int32_t i = 0; i < out.accepted_path_len; ++i) {
    accepted_mask |= (1u << static_cast<uint32_t>(out.accepted_path[static_cast<size_t>(i)]));
  }
  for (int32_t u = 0; u < plan.n_nodes; ++u) {
    if ((accepted_mask & (1u << static_cast<uint32_t>(u))) == 0u) {
      out.rejected_carry_nodes.push_back(u);
    }
  }

  // Primary rejected suffix chain starting from last_accepted_node's first unaccepted child.
  int32_t cur_rej = out.last_accepted_node;
  while (cur_rej >= 0 && cur_rej < plan.n_nodes) {
    int32_t next_rej = -1;
    const int32_t cc = plan.child_count[static_cast<size_t>(cur_rej)];
    for (int32_t i = 0; i < cc; ++i) {
      const int32_t c = plan.children[static_cast<size_t>(cur_rej)][static_cast<size_t>(i)];
      if ((accepted_mask & (1u << static_cast<uint32_t>(c))) == 0u) {
        next_rej = c;
        break;
      }
    }
    if (next_rej < 0) break;
    out.rejected_suffix_nodes.push_back(next_rej);
    cur_rej = next_rej;
  }

  return true;
}

// ---------------------------------------------------------------------------
// 6. Branch-Isolated ShortConv4, Tree-Mask Attention & Path Compaction
// ---------------------------------------------------------------------------

// Branch-isolated causal 4-tap ShortConv over a verification tree.
//   x_tree:      [plan.n_nodes, channels] row-major node inputs
//   pre_history: [3, channels] chronological committed history before root (0=L-3, 1=L-2, 2=L-1)
//   weight_c4:   [channels, 4] tap weights (0=t-3, 1=t-2, 2=t-1, 3=t)
//   bias:        optional [channels]
//   y_tree:      [plan.n_nodes, channels] output
// Each node walks strictly along its parent_idx chain so sibling branches never cross-contaminate.
[[nodiscard]] inline bool shortconv4_tree_host(
    const VellumTreePlan& plan,
    const float* x_tree,
    const float* pre_history,
    const float* weight_c4,
    const float* bias,
    int32_t channels,
    float* y_tree) noexcept {
  if (!plan.validate() || !x_tree || !pre_history || !weight_c4 || !y_tree || channels <= 0) {
    return false;
  }

  const auto ch = static_cast<size_t>(channels);
  for (int32_t u = 0; u < plan.n_nodes; ++u) {
    // Resolve pointers for taps (t-3, t-2, t-1, t) along u's ancestor chain.
    std::array<const float*, 4> tap_ptrs{};
    tap_ptrs[3] = x_tree + static_cast<size_t>(u) * ch;

    int32_t anc = plan.parent_idx[static_cast<size_t>(u)];
    int32_t hist_cursor = 2;  // 2 = L-1 (most recent committed), then 1 = L-2, 0 = L-3.
    for (int32_t back = 1; back <= 3; ++back) {
      const int32_t slot = 3 - back;
      if (anc >= 0) {
        tap_ptrs[static_cast<size_t>(slot)] = x_tree + static_cast<size_t>(anc) * ch;
        anc = plan.parent_idx[static_cast<size_t>(anc)];
      } else {
        tap_ptrs[static_cast<size_t>(slot)] =
            pre_history + static_cast<size_t>(hist_cursor) * ch;
        if (hist_cursor > 0) --hist_cursor;
      }
    }

    float* y_u = y_tree + static_cast<size_t>(u) * ch;
    for (size_t c = 0; c < ch; ++c) {
      const float* wc = weight_c4 + c * 4u;
      const double acc =
          static_cast<double>(tap_ptrs[0][c]) * static_cast<double>(wc[0]) +
          static_cast<double>(tap_ptrs[1][c]) * static_cast<double>(wc[1]) +
          static_cast<double>(tap_ptrs[2][c]) * static_cast<double>(wc[2]) +
          static_cast<double>(tap_ptrs[3][c]) * static_cast<double>(wc[3]) +
          (bias ? static_cast<double>(bias[c]) : 0.0);
      y_u[c] = static_cast<float>(acc);
    }
  }
  return true;
}

// Branch-isolated tree-masked GQA attention host reference.
//   q_tree:   [n_nodes, n_q_heads, head_dim]
//   k_tree:   [n_nodes, n_kv_heads, head_dim]
//   v_tree:   [n_nodes, n_kv_heads, head_dim]
//   k_prefix: [prefix_len, n_kv_heads, head_dim] (may be nullptr iff prefix_len == 0)
//   v_prefix: [prefix_len, n_kv_heads, head_dim] (may be nullptr iff prefix_len == 0)
//   out_tree: [n_nodes, n_q_heads, head_dim]
// Query node u attends ONLY to prefix keys within swa_window (if > 0) and tree keys k where
// bit k is set in plan.ancestry_mask[u].
[[nodiscard]] inline bool attention_tree_host(
    const VellumTreePlan& plan,
    const float* q_tree,
    const float* k_tree,
    const float* v_tree,
    const float* k_prefix,
    const float* v_prefix,
    int32_t prefix_len,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float* out_tree,
    int32_t swa_window = 0,
    const float* rel_bias_table = nullptr,  // optional [rel_extent] additive bias by distance
    int32_t rel_extent = 0) {
  if (!plan.validate() || !q_tree || !k_tree || !v_tree || !out_tree) return false;
  if (prefix_len < 0 || (prefix_len > 0 && (!k_prefix || !v_prefix))) return false;
  if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || head_dim <= 0) {
    return false;
  }

  const int32_t gqa_ratio = n_q_heads / n_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  const auto hd = static_cast<size_t>(head_dim);
  const auto kv_stride = static_cast<size_t>(n_kv_heads) * hd;
  const auto q_stride = static_cast<size_t>(n_q_heads) * hd;

  struct KeyEntry {
    const float* k;
    const float* v;
    int32_t pos;
  };
  std::vector<KeyEntry> keys;
  keys.reserve(static_cast<size_t>(prefix_len) + static_cast<size_t>(plan.n_nodes));
  std::vector<double> scores;
  std::vector<double> accum(hd, 0.0);

  for (int32_t u = 0; u < plan.n_nodes; ++u) {
    const int32_t q_pos = plan.logical_pos[static_cast<size_t>(u)];
    const uint32_t mask = plan.ancestry_mask[static_cast<size_t>(u)];

    for (int32_t hq = 0; hq < n_q_heads; ++hq) {
      const int32_t hkv = hq / gqa_ratio;
      const float* q_ptr = q_tree + static_cast<size_t>(u) * q_stride + static_cast<size_t>(hq) * hd;

      keys.clear();
      // 1. Committed prefix keys.
      const int32_t p_start = (swa_window > 0) ? std::max(0, q_pos - swa_window + 1) : 0;
      for (int32_t p = p_start; p < prefix_len; ++p) {
        keys.push_back(KeyEntry{
            k_prefix + static_cast<size_t>(p) * kv_stride + static_cast<size_t>(hkv) * hd,
            v_prefix + static_cast<size_t>(p) * kv_stride + static_cast<size_t>(hkv) * hd,
            p,
        });
      }
      // 2. Visible tree ancestor keys (strictly filtered by ancestry_mask[u]).
      for (int32_t k_node = 0; k_node < plan.n_nodes; ++k_node) {
        if ((mask & (1u << static_cast<uint32_t>(k_node))) == 0u) continue;
        const int32_t k_pos = plan.logical_pos[static_cast<size_t>(k_node)];
        if (swa_window > 0 && (q_pos - k_pos) >= swa_window) continue;
        keys.push_back(KeyEntry{
            k_tree + static_cast<size_t>(k_node) * kv_stride + static_cast<size_t>(hkv) * hd,
            v_tree + static_cast<size_t>(k_node) * kv_stride + static_cast<size_t>(hkv) * hd,
            k_pos,
        });
      }

      scores.resize(keys.size());
      double max_s = -std::numeric_limits<double>::infinity();
      for (size_t i = 0; i < keys.size(); ++i) {
        double dot = 0.0;
        for (size_t d = 0; d < hd; ++d) {
          dot += static_cast<double>(q_ptr[d]) * static_cast<double>(keys[i].k[d]);
        }
        double s = dot * scale;
        if (rel_bias_table != nullptr && rel_extent > 0) {
          const int32_t ridx =
              compute_rel_bias_index(q_pos, keys[i].pos, rel_extent, BidirRelBiasMode::Zero);
          if (ridx >= 0) s += static_cast<double>(rel_bias_table[ridx]);
        }
        scores[i] = s;
        if (s > max_s) max_s = s;
      }

      double sum_exp = 0.0;
      std::fill(accum.begin(), accum.end(), 0.0);
      for (size_t i = 0; i < keys.size(); ++i) {
        const double w = std::exp(scores[i] - max_s);
        sum_exp += w;
        const float* v_ptr = keys[i].v;
        for (size_t d = 0; d < hd; ++d) {
          accum[d] += w * static_cast<double>(v_ptr[d]);
        }
      }

      float* o_ptr = out_tree + static_cast<size_t>(u) * q_stride + static_cast<size_t>(hq) * hd;
      const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
      for (size_t d = 0; d < hd; ++d) {
        o_ptr[d] = static_cast<float>(accum[d] * inv_sum);
      }
    }
  }
  return true;
}

// Compacts accepted tree KV rows and ShortConv 3-tap history ring along accepted_path[0..a]
// into contiguous KV slots [seq_len .. seq_len + a].
// Safe for both separate buffers and in-place compaction (since path[i] >= i for topological trees).
[[nodiscard]] inline bool compact_tree_path_host(
    std::span<const int32_t> accepted_path,
    int32_t n_tree_nodes,
    int32_t seq_len,
    int32_t max_seq_len,
    const float* src_k_tree,    // [n_tree_nodes, kv_row_elems]
    const float* src_v_tree,    // [n_tree_nodes, kv_row_elems]
    float* dst_k_cache,         // [max_seq_len, kv_row_elems]
    float* dst_v_cache,         // [max_seq_len, kv_row_elems]
    int32_t kv_row_elems,
    const float* src_conv_tree = nullptr,  // optional [n_tree_nodes, conv_channels]
    float* conv_history_ring = nullptr,    // optional [3, conv_channels] chronological (0=oldest, 2=newest)
    int32_t conv_channels = 0) noexcept {
  const auto path_len = static_cast<int32_t>(accepted_path.size());
  if (path_len <= 0 || n_tree_nodes <= 0 || seq_len < 0 || seq_len + path_len > max_seq_len) {
    return false;
  }
  if (!src_k_tree || !src_v_tree || !dst_k_cache || !dst_v_cache || kv_row_elems <= 0) {
    return false;
  }
  for (int32_t i = 0; i < path_len; ++i) {
    const int32_t u = accepted_path[static_cast<size_t>(i)];
    if (u < 0 || u >= n_tree_nodes) return false;
    if (i > 0 && u <= accepted_path[static_cast<size_t>(i - 1)]) return false;
  }

  const size_t kv_bytes = static_cast<size_t>(kv_row_elems) * sizeof(float);
  for (int32_t i = 0; i < path_len; ++i) {
    const int32_t u = accepted_path[static_cast<size_t>(i)];
    const size_t dst_slot = static_cast<size_t>(seq_len + i);
    std::memmove(
        dst_k_cache + dst_slot * static_cast<size_t>(kv_row_elems),
        src_k_tree + static_cast<size_t>(u) * static_cast<size_t>(kv_row_elems),
        kv_bytes);
    std::memmove(
        dst_v_cache + dst_slot * static_cast<size_t>(kv_row_elems),
        src_v_tree + static_cast<size_t>(u) * static_cast<size_t>(kv_row_elems),
        kv_bytes);
  }

  if (src_conv_tree != nullptr && conv_history_ring != nullptr && conv_channels > 0) {
    const size_t ch = static_cast<size_t>(conv_channels);
    const size_t row_bytes = ch * sizeof(float);
    for (int32_t i = 0; i < path_len; ++i) {
      const int32_t u = accepted_path[static_cast<size_t>(i)];
      // Shift 3-tap chronological ring left by 1 and append accepted node u.
      std::memmove(conv_history_ring, conv_history_ring + ch, 2u * row_bytes);
      std::memcpy(conv_history_ring + 2u * ch, src_conv_tree + static_cast<size_t>(u) * ch, row_bytes);
    }
  }
  return true;
}

}  // namespace kps::keel::solospec
