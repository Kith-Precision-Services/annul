// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unified Bidirectional Encoder Serving Binary.
// Serves OpenAI-compatible /v1/embeddings (dense CLS/mean + L2 or SPLADE MLM)
// and Jina/TEI-compatible /v1/rerank (/rerank) over HttpEdge using
// Catalyst-AQL (gfx1151) or exact FP32 CPU reference.

#include "kps/keel/encoder_engine.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/serve/http_edge.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};

void handle_signal(int) noexcept {
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

std::string json_esc(std::string_view s) {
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

void append_float_json(std::string& out, float v) {
  if (!std::isfinite(v)) {
    out += "0";
    return;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(v));
  out += buf;
}

kps::serve::ChatPathResult json_error(int status, std::string_view msg) {
  kps::serve::ChatPathResult r;
  r.http_status = status;
  r.body = "{\"error\":{\"message\":\"" + json_esc(msg) + "\"}}";
  return r;
}

struct CliOptions {
  std::string model_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8322};
  std::string alias;
  kps::keel::encoder::EncoderEngineOptions eng;
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <path-to-gguf> [options]\n"
      << "  --host <ip>                   Listen IPv4 (default: 127.0.0.1)\n"
      << "  --port <port>                 Listen port (default: 8322)\n"
      << "  --alias <name>                Served model ID (default: model path/name)\n"
      << "  --hsaco <path>                Compiled encoder_gfx1151.hsaco for Catalyst-AQL\n"
      << "  --device <auto|cpu|aql>       Execution backend (default: auto)\n"
      << "  --device-ordinal <N>          GPU ordinal (default: 0)\n"
      << "  --max-seq <N>                 Max sequence tokens (0 = model ctx, capped 8192)\n"
      << "  --pooling <auto|cls|mean|splade|rank>\n"
      << "  --normalize <auto|on|off>     L2-normalize dense embeddings\n"
      << "  --gelu <erf|tanh>             Override GELU approximation\n"
      << "  -h, --help                    Show help\n";
}

bool parse_i32(std::string_view s, int32_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  const long v = std::strtol(tmp.c_str(), &end, 10);
  if (!end || *end != '\0') return false;
  out = static_cast<int32_t>(v);
  return true;
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need = [&]() -> std::string_view {
      if (i + 1 >= argc) { err = "missing value for " + std::string(arg); return {}; }
      return std::string_view(argv[++i]);
    };
    if (arg == "-h" || arg == "--help") { opts.show_help = true; return true; }
    else if (arg == "--model") { opts.model_path = std::string(need()); }
    else if (arg == "--host") { opts.host = std::string(need()); }
    else if (arg == "--port") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0 || v > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(v);
    } else if (arg == "--alias") { opts.alias = std::string(need()); }
    else if (arg == "--hsaco") { opts.eng.hsaco_path = std::string(need()); }
    else if (arg == "--device") {
      const auto v = need();
      if (v == "auto") opts.eng.device = kps::keel::encoder::EncoderDeviceMode::Auto;
      else if (v == "cpu") opts.eng.device = kps::keel::encoder::EncoderDeviceMode::Cpu;
      else if (v == "aql") opts.eng.device = kps::keel::encoder::EncoderDeviceMode::Aql;
      else { err = "invalid --device: " + std::string(v); return false; }
    } else if (arg == "--device-ordinal") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) { err = "invalid --device-ordinal"; return false; }
      opts.eng.device_ordinal = static_cast<uint32_t>(v);
    } else if (arg == "--max-seq") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) { err = "invalid --max-seq"; return false; }
      opts.eng.max_seq = v;
    } else if (arg == "--pooling") {
      const auto v = need();
      if (v == "auto") opts.eng.pooling_override = -1;
      else if (v == "cls") opts.eng.pooling_override = 0;
      else if (v == "mean") opts.eng.pooling_override = 1;
      else if (v == "splade") opts.eng.pooling_override = 2;
      else if (v == "rank") opts.eng.pooling_override = 3;
      else { err = "invalid --pooling: " + std::string(v); return false; }
    } else if (arg == "--normalize") {
      const auto v = need();
      if (v == "auto") opts.eng.l2_norm_override = -1;
      else if (v == "on") opts.eng.l2_norm_override = 1;
      else if (v == "off") opts.eng.l2_norm_override = 0;
      else { err = "invalid --normalize: " + std::string(v); return false; }
    } else if (arg == "--gelu") {
      const auto v = need();
      if (v == "erf") opts.eng.gelu_tanh_override = 0;
      else if (v == "tanh") opts.eng.gelu_tanh_override = 1;
      else { err = "invalid --gelu: " + std::string(v); return false; }
    } else {
      err = "unknown option: " + std::string(arg);
      return false;
    }
    if (!err.empty()) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_encoder_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.model_path.empty()) {
    std::cerr << "annul_encoder_serve: --model <path> is required\n";
    print_usage(argv[0]);
    return 2;
  }

  kps::keel::encoder::EncoderEngine engine;
  if (!engine.load(opts.model_path, opts.eng, err)) {
    std::cerr << "annul_encoder_serve: load failed: " << err << "\n";
    return 1;
  }

  const std::string model_id = opts.alias.empty() ? opts.model_path : opts.alias;
  const auto& cfg = engine.config();
  const char* pool_str = kps::keel::encoder::EncoderEngine::pooling_name(cfg.pooling);

  kps::serve::HttpEdgeConfig edge_cfg;
  edge_cfg.host = opts.host;
  edge_cfg.port = opts.port;
  edge_cfg.workers = 8;
  edge_cfg.max_body_bytes = 32ull << 20;
  edge_cfg.backlog = 64;
  edge_cfg.keep_alive_idle_ms = 30000;

  kps::serve::HttpEdge edge(edge_cfg);

  edge.set_health_handler([&]() {
    return std::string("{\"status\":\"ok\",\"arch\":\"") + json_esc(cfg.arch_name) +
           "\",\"pooling\":\"" + pool_str + "\",\"device\":\"" + engine.device_name() +
           "\",\"max_seq\":" + std::to_string(engine.max_seq()) +
           ",\"output_dim\":" + std::to_string(cfg.output_dim()) + "}";
  });

  edge.set_models_handler([&]() {
    return std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + json_esc(model_id) +
           "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}";
  });

  edge.set_embeddings_request_handler([&](kps::serve::HttpRequest&& req) {
    try {
      const auto fields = kps::keel::native_json_wire::object(req.body_view());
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

      int64_t total_tokens = 0;
      std::string out = "{\"model\":\"" + json_esc(model_id) + "\",\"object\":\"list\",\"data\":[";
      std::vector<float> vec;
      for (size_t i = 0; i < inputs.size(); ++i) {
        int32_t ntok = 0;
        std::string run_err;
        if (!engine.encode_text(inputs[i], vec, ntok, run_err)) {
          return json_error(500, run_err);
        }
        total_tokens += ntok;
        if (i > 0) out += ",";
        out += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) + ",\"embedding\":[";
        for (size_t j = 0; j < vec.size(); ++j) {
          if (j > 0) out += ",";
          append_float_json(out, vec[j]);
        }
        out += "]}";
      }
      out += "],\"usage\":{\"prompt_tokens\":" + std::to_string(total_tokens) +
             ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";

      kps::serve::ChatPathResult r;
      r.http_status = 200;
      r.body = std::move(out);
      return r;
    } catch (const std::exception& e) {
      return json_error(400, e.what());
    }
  });

  edge.set_rerank_request_handler([&](kps::serve::HttpRequest&& req) {
    try {
      const auto fields = kps::keel::native_json_wire::object(req.body_view());
      const auto qit = fields.find("query");
      if (qit == fields.end()) return json_error(400, "missing 'query' field");
      const std::string query = kps::keel::native_json_wire::string(qit->second);

      auto dit = fields.find("documents");
      if (dit == fields.end()) dit = fields.find("texts");
      if (dit == fields.end()) return json_error(400, "missing 'documents' or 'texts' array");
      std::vector<std::string> docs;
      for (const auto elem : kps::keel::native_json_wire::array(dit->second)) {
        docs.push_back(kps::keel::native_json_wire::string(elem));
      }
      if (docs.empty()) return json_error(400, "'documents' must not be empty");

      size_t top_n = docs.size();
      if (const auto tit = fields.find("top_n"); tit != fields.end()) {
        top_n = std::min(docs.size(),
                         static_cast<size_t>(kps::keel::native_json_wire::unsigned_integer(
                             tit->second, "top_n")));
      }

      struct Scored {
        size_t index;
        float score;
      };
      std::vector<Scored> scored;
      scored.reserve(docs.size());
      int64_t total_tokens = 0;
      for (size_t i = 0; i < docs.size(); ++i) {
        float sc = 0.0f;
        int32_t ntok = 0;
        std::string run_err;
        if (!engine.score_pair(query, docs[i], sc, ntok, run_err)) {
          return json_error(500, run_err);
        }
        total_tokens += ntok;
        scored.push_back({i, sc});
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
        out += "}";
      }
      out += "]}";

      kps::serve::ChatPathResult r;
      r.http_status = 200;
      r.body = std::move(out);
      return r;
    } catch (const std::exception& e) {
      return json_error(400, e.what());
    }
  });

  if (!edge.start(&err)) {
    std::cerr << "annul_encoder_serve: bind failed: " << err << "\n";
    return 1;
  }
  g_active_edge.store(&edge, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::cerr << "annul_encoder_serve: listening on http://" << opts.host << ":" << edge.bound_port()
            << " arch=" << cfg.arch_name << " pooling=" << pool_str
            << " device=" << engine.device_name() << " max_seq=" << engine.max_seq() << "\n";

  edge.serve_forever();
  g_active_edge.store(nullptr, std::memory_order_release);
  engine.shutdown();
  return 0;
}
