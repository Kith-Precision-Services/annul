// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room JSON Wire Contract for Unified Bidirectional Encoder Serve.
// Defined once here and composed by both annul_encoder_serve and encoder_parity_test:
//   - POST /v1/embeddings : string or string-array "input", ordered index 0..N-1
//   - POST /v1/rerank     : "query", "documents" or "texts" (strings or {"text":...}),
//                           optional "top_n" (clamped/null-safe), optional "return_documents",
//                           descending stable-sorted raw logit "relevance_score".

#pragma once

#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/native_json_wire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::encoder::wire {

struct WireResponse {
  int http_status = 200;
  std::string body;
};

[[nodiscard]] inline std::string json_esc(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4u);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c >> 4u) & 0xFu]);
          out.push_back(kHex[c & 0xFu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

inline void append_float_json(std::string& out, float v) {
  if (!std::isfinite(v)) {
    out += "0";
    return;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(v));
  out += buf;
}

[[nodiscard]] inline WireResponse json_error(int status, std::string_view msg) {
  WireResponse r;
  r.http_status = status;
  r.body = "{\"error\":{\"message\":\"" + json_esc(msg) + "\"}}";
  return r;
}

[[nodiscard]] inline WireResponse handle_embeddings_json(
    EncoderEngine& engine,
    std::string_view model_id,
    std::string_view req_body) {
  try {
    const auto fields = kps::keel::native_json_wire::object(req_body);
    const auto it = fields.find("input");
    if (it == fields.end()) return json_error(400, "missing 'input' field");
    std::vector<std::string> inputs;
    std::string_view iv = it->second;
    if (!iv.empty() && iv.front() == '"') {
      inputs.push_back(kps::keel::native_json_wire::string(iv));
    } else if (!iv.empty() && iv.front() == '[') {
      for (const auto elem : kps::keel::native_json_wire::array(iv)) {
        inputs.push_back(kps::keel::native_json_wire::string(elem));
      }
    } else {
      return json_error(400, "'input' must be a string or string array");
    }
    if (inputs.empty()) return json_error(400, "'input' must not be empty");

    std::vector<std::vector<float>> vecs;
    int64_t total_tokens = 0;
    std::string run_err;
    if (!engine.encode_batch(inputs, vecs, total_tokens, run_err)) {
      return json_error(500, run_err);
    }

    std::string out = "{\"model\":\"" + json_esc(model_id) + "\",\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < vecs.size(); ++i) {
      if (i > 0) out += ",";
      out += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) + ",\"embedding\":[";
      const auto& vec = vecs[i];
      for (size_t j = 0; j < vec.size(); ++j) {
        if (j > 0) out += ",";
        append_float_json(out, vec[j]);
      }
      out += "]}";
    }
    out += "],\"usage\":{\"prompt_tokens\":" + std::to_string(total_tokens) +
           ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";

    return {200, std::move(out)};
  } catch (const std::exception& e) {
    return json_error(400, e.what());
  }
}

[[nodiscard]] inline WireResponse handle_rerank_json(
    EncoderEngine& engine,
    std::string_view model_id,
    std::string_view req_body) {
  try {
    const auto fields = kps::keel::native_json_wire::object(req_body);
    const auto qit = fields.find("query");
    if (qit == fields.end()) return json_error(400, "missing 'query' field");
    const std::string query = kps::keel::native_json_wire::string(qit->second);

    auto dit = fields.find("documents");
    if (dit == fields.end()) dit = fields.find("texts");
    if (dit == fields.end()) return json_error(400, "missing 'documents' or 'texts' array");

    std::vector<std::string> docs;
    for (const auto elem : kps::keel::native_json_wire::array(dit->second)) {
      if (!elem.empty() && elem.front() == '"') {
        docs.push_back(kps::keel::native_json_wire::string(elem));
      } else if (!elem.empty() && elem.front() == '{') {
        const auto obj = kps::keel::native_json_wire::object(elem);
        const auto tit = obj.find("text");
        if (tit == obj.end()) return json_error(400, "document object missing 'text' field");
        docs.push_back(kps::keel::native_json_wire::string(tit->second));
      } else {
        return json_error(400, "each document must be a string or {\"text\": \"...\"} object");
      }
    }
    if (docs.empty()) return json_error(400, "'documents' must not be empty");

    size_t top_n = docs.size();
    if (const auto tit = fields.find("top_n"); tit != fields.end() && tit->second != "null") {
      top_n = std::min(docs.size(),
                       static_cast<size_t>(kps::keel::native_json_wire::unsigned_integer(
                           tit->second, "top_n")));
    }

    bool return_documents = false;
    if (const auto rit = fields.find("return_documents");
        rit != fields.end() && rit->second != "null") {
      if (rit->second == "true") {
        return_documents = true;
      } else if (rit->second == "false") {
        return_documents = false;
      } else {
        return json_error(400, "'return_documents' must be a boolean");
      }
    }

    std::vector<float> logits;
    int64_t total_tokens = 0;
    std::string run_err;
    if (!engine.score_batch(query, docs, logits, total_tokens, run_err)) {
      return json_error(500, run_err);
    }

    struct Scored {
      size_t index;
      float score;
    };
    std::vector<Scored> scored;
    scored.reserve(docs.size());
    for (size_t i = 0; i < docs.size(); ++i) {
      scored.push_back({i, logits[i]});
    }
    std::stable_sort(scored.begin(), scored.end(),
                     [](const Scored& a, const Scored& b) { return a.score > b.score; });

    std::string out = "{\"model\":\"" + json_esc(model_id) +
                      "\",\"object\":\"list\",\"usage\":{\"prompt_tokens\":" +
                      std::to_string(total_tokens) + ",\"total_tokens\":" +
                      std::to_string(total_tokens) + "},\"results\":[";
    for (size_t i = 0; i < top_n; ++i) {
      if (i > 0) out += ",";
      out += "{\"index\":" + std::to_string(scored[i].index) + ",\"relevance_score\":";
      append_float_json(out, scored[i].score);
      if (return_documents) {
        out += ",\"document\":{\"text\":\"" + json_esc(docs[scored[i].index]) + "\"}";
      }
      out += "}";
    }
    out += "]}";

    return {200, std::move(out)};
  } catch (const std::exception& e) {
    return json_error(400, e.what());
  }
}

}  // namespace kps::keel::encoder::wire
