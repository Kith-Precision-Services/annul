// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Catalyst-AQL Mistral 5 Nano / Flash ("NemoChonk") CLI & Server.
// Direct /dev/kfd user-mode AQL execution: zero llama.cpp, zero ggml, zero ROCm/HIP/HSA linkage.

#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/native_json_wire.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_stop_requested{false};

void on_signal(int) noexcept {
  g_stop_requested.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

struct CliOptions {
  std::string model_path;
  std::string hsaco_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8145};
  std::string alias{"mistral5-nano"};
  int32_t ctx{8192};
  int32_t max_batch{512};
  int32_t device_ordinal{0};
  int32_t mtp_depth{3};
  bool warm_mtp{true};
  bool elastic_kv{true};
  std::string prompt;
  std::vector<int32_t> tokens;
  int32_t max_tokens{64};
  int32_t dump_logits{0};
  bool bench{false};
  bool serve{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <gguf-path> [options]\n"
      << "Options:\n"
      << "  --model <path>         Path to NemoChonk MXFP4+MTP GGUF\n"
      << "  --hsaco <path>         Path to Catalyst-AQL nemochonk_gfx1151.hsaco\n"
      << "  --ctx <N>              Max context length (default: 8192)\n"
      << "  --max-batch <N>        Max prefill chunk rows (default: 512)\n"
      << "  --device <ordinal>     GPU device ordinal (default: 0)\n"
      << "  --mtp-depth <0..3>     Built-in MTP draft depth (default: 3; 0 disables)\n"
      << "  --no-warm-mtp          Skip warming MTP KV cache on prompt prefill\n"
      << "  --elastic-kv           Demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-kv        Eagerly allocate full --ctx KV cache up front\n"
      << "  --prompt <text>        Run greedy generation on prompt text\n"
      << "  --tokens <id,id,...>   Run greedy generation on exact token IDs\n"
      << "  --max-tokens <N>       Max tokens to generate (default: 64)\n"
      << "  --dump-logits <K>      Print top-K logits after prefill for parity verification\n"
      << "  --bench                Run pp512/pp2048/tg128 plain + MTP benchmark suite\n"
      << "  --serve                Start OpenAI-compatible HTTP server\n"
      << "  --host <ip>            Server listen IP (default: 127.0.0.1)\n"
      << "  --port <port>          Server listen port (default: 8145)\n"
      << "  --alias <name>         Served model alias (default: mistral5-nano)\n"
      << "  -h, --help             Show this message\n";
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_tokens_csv(std::string_view s, std::vector<int32_t>& out, std::string& err) {
  out.clear();
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    if (comma == std::string_view::npos) comma = s.size();
    const std::string_view part = s.substr(pos, comma - pos);
    int64_t v = 0;
    if (!parse_i64(part, v) || v < 0) {
      err = "invalid token id in --tokens: " + std::string(part);
      return false;
    }
    out.push_back(static_cast<int32_t>(v));
    pos = comma + 1;
  }
  return !out.empty();
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need_val = [&](std::string_view flag) -> std::string_view {
      if (i + 1 >= argc) {
        err = "missing value for " + std::string(flag);
        return {};
      }
      return std::string_view(argv[++i]);
    };
    if (arg == "-h" || arg == "--help") {
      opts.show_help = true;
      return true;
    } else if (arg == "--model") {
      opts.model_path = std::string(need_val(arg));
    } else if (arg == "--hsaco") {
      opts.hsaco_path = std::string(need_val(arg));
    } else if (arg == "--host") {
      opts.host = std::string(need_val(arg));
    } else if (arg == "--port") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 65535) {
        err = "invalid --port";
        return false;
      }
      opts.port = static_cast<uint16_t>(n);
    } else if (arg == "--alias") {
      opts.alias = std::string(need_val(arg));
    } else if (arg == "--ctx") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 1048576) {
        err = "invalid --ctx";
        return false;
      }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--max-batch") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 8192) {
        err = "invalid --max-batch";
        return false;
      }
      opts.max_batch = static_cast<int32_t>(n);
    } else if (arg == "--device") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0) {
        err = "invalid --device";
        return false;
      }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--mtp-depth") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 3) {
        err = "invalid --mtp-depth (0..3)";
        return false;
      }
      opts.mtp_depth = static_cast<int32_t>(n);
    } else if (arg == "--no-warm-mtp") {
      opts.warm_mtp = false;
    } else if (arg == "--elastic-kv") {
      opts.elastic_kv = true;
    } else if (arg == "--no-elastic-kv") {
      opts.elastic_kv = false;
    } else if (arg == "--prompt") {
      opts.prompt = std::string(need_val(arg));
    } else if (arg == "--tokens") {
      if (!parse_tokens_csv(need_val(arg), opts.tokens, err)) return false;
    } else if (arg == "--max-tokens") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 65536) {
        err = "invalid --max-tokens";
        return false;
      }
      opts.max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--dump-logits") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 100) {
        err = "invalid --dump-logits";
        return false;
      }
      opts.dump_logits = static_cast<int32_t>(n);
    } else if (arg == "--bench") {
      opts.bench = true;
    } else if (arg == "--serve") {
      opts.serve = true;
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
    if (!err.empty()) return false;
  }
  if (opts.model_path.empty()) {
    err = "--model is required";
    return false;
  }
  return true;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

void dump_top_logits(const std::vector<float>& logits, const kps::keel::TokenizerTable& tok, int32_t topk) {
  const int32_t V = static_cast<int32_t>(logits.size());
  const int32_t K = std::min(topk, V);
  std::vector<int32_t> idx(static_cast<size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                    [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
  std::cout << "[annul_nemochonk] top-" << K << " logits:\n";
  for (int32_t i = 0; i < K; ++i) {
    const int32_t id = idx[static_cast<size_t>(i)];
    std::string piece = tok.loaded ? kps::keel::token_to_piece(tok, static_cast<uint64_t>(id), true) : "";
    std::cout << "  #" << i << " id=" << id << " logit=" << std::fixed << std::setprecision(6)
              << logits[static_cast<size_t>(id)] << " piece=\"" << json_escape(piece) << "\"\n";
  }
}

int run_benchmark(kps::keel::NemoChonkAqlEngine& engine, const CliOptions& opts) {
  std::string err;
  std::cout << "\n=== Annul Catalyst-AQL NemoChonk Benchmark ===\n";
  std::cout << "arch: dim=" << engine.arch().dim << " blocks=" << engine.arch().n_blocks
            << " mtp=" << engine.arch().n_mtp_blocks
            << " experts=" << engine.arch().n_experts << "x" << engine.arch().top_k
            << " latent=" << engine.arch().moe_latent_dim << "\n\n";

  // 1. Prefill benchmarks: pp128, pp512, pp2048
  for (int32_t pp : {128, 512, 2048}) {
    if (pp + 16 > opts.ctx) continue;
    engine.reset_state();
    std::vector<int32_t> prompt(static_cast<size_t>(pp));
    for (int32_t i = 0; i < pp; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i % 4096);
    int32_t first_tok = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!engine.prefill(prompt, first_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::cerr << "prefill pp" << pp << " failed: " << err << "\n";
      return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const double tps = (ms > 0.0) ? (1000.0 * pp / ms) : 0.0;
    std::cout << "  pp" << std::setw(4) << pp << " : " << std::fixed << std::setprecision(2)
              << tps << " tok/s  (" << ms << " ms, next_tok=" << first_tok;
    if (engine.elastic_kv_enabled()) {
      std::cout << ", kv_res=" << (engine.elastic_kv_resident_bytes() / (1024.0 * 1024.0)) << " MiB";
    }
    std::cout << ")\n";
  }

  // 2. Decode benchmarks: tg64 / tg128 at mtp_depth = 0, 1, 2, 3
  const int32_t n_gen = std::min(128, std::max(16, opts.max_tokens));
  std::vector<int32_t> seed_prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> depths = {0};
  if (engine.has_mtp()) {
    depths = {0, 1, 2, 3};
  }
  for (int32_t d : depths) {
    engine.reset_state();
    int32_t cur_tok = 0;
    if (!engine.prefill(seed_prompt, cur_tok, nullptr, /*warm_mtp=*/(d > 0 && opts.warm_mtp), err)) {
      std::cerr << "prefill seed failed: " << err << "\n";
      return 1;
    }
    int32_t emitted_total = 0;
    int32_t proposed_total = 0;
    int32_t accepted_total = 0;
    int32_t steps = 0;
    std::vector<int32_t> emitted;
    kps::keel::NemoChonkStepStats st{};
    const auto t0 = std::chrono::steady_clock::now();
    while (emitted_total < n_gen) {
      if (!engine.decode_greedy_step(cur_tok, d, emitted, st, err)) {
        std::cerr << "decode failed at depth=" << d << ": " << err << "\n";
        return 1;
      }
      if (emitted.empty()) break;
      emitted_total += st.tokens_emitted;
      proposed_total += st.mtp_proposed;
      accepted_total += st.mtp_accepted;
      cur_tok = emitted.back();
      steps++;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const double tps = (ms > 0.0) ? (1000.0 * emitted_total / ms) : 0.0;
    const double acc_rate = (proposed_total > 0) ? (100.0 * accepted_total / proposed_total) : 0.0;
    const double tok_per_step = (steps > 0) ? (static_cast<double>(emitted_total) / steps) : 0.0;
    std::cout << "  tg" << std::setw(3) << emitted_total << " (mtp=" << d << ") : "
              << std::fixed << std::setprecision(2) << tps << " tok/s  ("
              << ms << " ms, " << steps << " steps, " << tok_per_step << " tok/step";
    if (d > 0) {
      std::cout << ", acc=" << accepted_total << "/" << proposed_total << " " << acc_rate << "%";
    }
    std::cout << ")\n";
  }
  if (engine.elastic_kv_enabled()) {
    const double peak_mib = engine.elastic_kv_resident_bytes() / (1024.0 * 1024.0);
    engine.reset_state();
    const double idle_mib = engine.elastic_kv_resident_bytes() / (1024.0 * 1024.0);
    const double rsv_mib = engine.elastic_kv_reserved_bytes() / (1024.0 * 1024.0);
    std::cout << "  elastic_kv : reserved=" << std::fixed << std::setprecision(1) << rsv_mib
              << " MiB  active=" << peak_mib << " MiB  after_reset=" << idle_mib << " MiB\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts{};
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "error: " << err << "\n";
    print_usage(argv[0]);
    return 1;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  kps::keel::TokenizerTable tok = kps::keel::load_tokenizer_from_gguf(opts.model_path);
  if (!tok.loaded) {
    std::cerr << "[annul_nemochonk] note: tokenizer not loaded (" << tok.note
              << "); raw --tokens / --bench modes still work.\n";
  }

  kps::keel::NemoChonkAqlEngine engine;
  kps::keel::NemoChonkInitOptions init_opts{};
  init_opts.device_ordinal = opts.device_ordinal;
  init_opts.max_ctx = opts.ctx;
  init_opts.max_batch = opts.max_batch;
  init_opts.elastic_kv = opts.elastic_kv;
  init_opts.hsaco_path = opts.hsaco_path;
  if (!engine.init(init_opts, err)) {
    std::cerr << "[annul_nemochonk] init failed: " << err << "\n";
    return 1;
  }
  if (!engine.load_model(opts.model_path, err)) {
    std::cerr << "[annul_nemochonk] load_model failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_load0)
                            .count();
  std::cerr << "[annul_nemochonk] loaded in " << std::fixed << std::setprecision(2) << load_s
            << "s (blocks=" << engine.arch().n_blocks << " mtp=" << engine.arch().n_mtp_blocks
            << " vocab=" << engine.arch().vocab_size << " ctx=" << opts.ctx;
  if (engine.elastic_kv_enabled()) {
    std::cerr << " elastic_kv=on reserved="
              << (engine.elastic_kv_reserved_bytes() / (1024.0 * 1024.0)) << "MiB resident="
              << (engine.elastic_kv_resident_bytes() / (1024.0 * 1024.0)) << "MiB";
  }
  std::cerr << ")\n";

  if (opts.bench) {
    return run_benchmark(engine, opts);
  }

  if (opts.serve) {
    std::mutex engine_mu;
    kps::serve::HttpEdgeConfig cfg{};
    cfg.host = opts.host;
    cfg.port = opts.port;
    cfg.workers = 2;
    kps::serve::HttpEdge edge(cfg);

    edge.set_health_handler([&]() {
      return std::string("{\"status\":\"ok\",\"model\":\"") + json_escape(opts.alias) +
             "\",\"backend\":\"catalyst-aql\",\"mtp\":" +
             (engine.has_mtp() ? "true" : "false") +
             ",\"elastic_kv\":" + (engine.elastic_kv_enabled() ? "true" : "false") +
             ",\"kv_reserved_bytes\":" + std::to_string(engine.elastic_kv_reserved_bytes()) +
             ",\"kv_resident_bytes\":" + std::to_string(engine.elastic_kv_resident_bytes()) + "}";
    });
    edge.set_models_handler([&]() {
      return std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + json_escape(opts.alias) +
             "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}";
    });
    edge.set_chat_handler([&](const std::string& json_body) -> kps::serve::ChatPathResult {
      kps::serve::ChatPathResult res{};
      std::string prompt_str;
      int32_t max_tok = opts.max_tokens;
      try {
        auto root = kps::serve::native_json_wire::object(json_body);
        if (auto it = root.find("max_tokens"); it != root.end() && it->second != "null") {
          max_tok = static_cast<int32_t>(
              kps::serve::native_json_wire::unsigned_integer(it->second, "max_tokens"));
        } else if (auto it2 = root.find("max_completion_tokens"); it2 != root.end() && it2->second != "null") {
          max_tok = static_cast<int32_t>(
              kps::serve::native_json_wire::unsigned_integer(it2->second, "max_completion_tokens"));
        }
        auto mit = root.find("messages");
        if (mit == root.end()) throw std::runtime_error("missing messages field");
        for (auto mview : kps::serve::native_json_wire::array(mit->second)) {
          auto mobj = kps::serve::native_json_wire::object(mview);
          std::string role = mobj.count("role") ? kps::serve::native_json_wire::string(mobj["role"]) : "";
          std::string content = (mobj.count("content") && mobj["content"] != "null")
                                    ? kps::serve::native_json_wire::string(mobj["content"])
                                    : "";
          if (role == "system") {
            prompt_str += "[SYSTEM_PROMPT]" + content + "[/SYSTEM_PROMPT]";
          } else if (role == "user") {
            prompt_str += "[INST]" + content + "[/INST]";
          } else if (role == "assistant") {
            prompt_str += content + "</s>";
          }
        }
      } catch (const std::exception& ex) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"" + json_escape(ex.what()) + "\"}}";
        return res;
      }
      if (!tok.loaded || !tok.encode_ready) {
        res.http_status = 500;
        res.body = "{\"error\":{\"message\":\"tokenizer not ready for text encoding\"}}";
        return res;
      }
      auto u64_toks = kps::keel::tokenize(tok, prompt_str, /*add_special=*/true, /*parse_special=*/true);
      if (u64_toks.empty()) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"empty tokenized prompt\"}}";
        return res;
      }
      std::vector<int32_t> ptoks;
      ptoks.reserve(u64_toks.size());
      for (auto id : u64_toks) ptoks.push_back(static_cast<int32_t>(id));

      std::vector<uint64_t> gen_ids;
      std::string gerr;
      {
        std::lock_guard<std::mutex> lk(engine_mu);
        struct ResetOnExit {
          kps::keel::NemoChonkAqlEngine& e;
          ~ResetOnExit() { e.reset_state(); }
        } reclaim_guard{engine};
        engine.reset_state();
        int32_t cur_tok = 0;
        const int32_t mtp_d = engine.has_mtp() ? opts.mtp_depth : 0;
        if (!engine.prefill(ptoks, cur_tok, nullptr, (mtp_d > 0 && opts.warm_mtp), gerr)) {
          res.http_status = 500;
          res.body = "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}";
          return res;
        }
        if (max_tok > 0 && !kps::keel::is_eog(tok, static_cast<uint64_t>(cur_tok))) {
          gen_ids.push_back(static_cast<uint64_t>(cur_tok));
          std::vector<int32_t> emitted;
          kps::keel::NemoChonkStepStats st{};
          while (static_cast<int32_t>(gen_ids.size()) < max_tok) {
            if (!engine.decode_greedy_step(cur_tok, mtp_d, emitted, st, gerr)) {
              res.http_status = 500;
              res.body = "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}";
              return res;
            }
            bool stop = false;
            for (int32_t tid : emitted) {
              if (kps::keel::is_eog(tok, static_cast<uint64_t>(tid))) {
                stop = true;
                break;
              }
              gen_ids.push_back(static_cast<uint64_t>(tid));
              if (static_cast<int32_t>(gen_ids.size()) >= max_tok) {
                stop = true;
                break;
              }
            }
            if (stop || emitted.empty()) break;
            cur_tok = emitted.back();
          }
        }
      }
      const std::string reply_text = kps::keel::detokenize_ids(tok, gen_ids);
      std::ostringstream oss;
      oss << "{\"id\":\"chatcmpl-nemochonk\",\"object\":\"chat.completion\",\"model\":\""
          << json_escape(opts.alias) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
          << "\"content\":\"" << json_escape(reply_text) << "\"},\"finish_reason\":\"stop\"}],"
          << "\"usage\":{\"prompt_tokens\":" << ptoks.size()
          << ",\"completion_tokens\":" << gen_ids.size()
          << ",\"total_tokens\":" << (ptoks.size() + gen_ids.size()) << "}}";
      res.http_status = 200;
      res.body = oss.str();
      return res;
    });

    g_active_edge.store(&edge, std::memory_order_release);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::cerr << "[annul_nemochonk] listening on http://" << opts.host << ":" << opts.port << "\n";
    std::string edge_err;
    if (!edge.start(&edge_err)) {
      std::cerr << "[annul_nemochonk] HttpEdge start failed: " << edge_err << "\n";
      return 1;
    }
    edge.serve_forever();
    g_active_edge.store(nullptr, std::memory_order_release);
    return 0;
  }

  // Direct CLI prompt / tokens run
  std::vector<int32_t> prompt_toks = opts.tokens;
  if (prompt_toks.empty()) {
    if (opts.prompt.empty()) {
      std::cerr << "error: specify --prompt, --tokens, --bench, or --serve\n";
      return 1;
    }
    if (!tok.loaded || !tok.encode_ready) {
      std::cerr << "error: tokenizer encode not ready; pass --tokens <csv> directly\n";
      return 1;
    }
    auto u64_toks = kps::keel::tokenize(tok, opts.prompt, /*add_special=*/true, /*parse_special=*/true);
    for (auto id : u64_toks) prompt_toks.push_back(static_cast<int32_t>(id));
  }

  std::vector<float> first_logits;
  int32_t cur_tok = 0;
  const int32_t mtp_d = engine.has_mtp() ? opts.mtp_depth : 0;
  const auto t_pp0 = std::chrono::steady_clock::now();
  if (!engine.prefill(prompt_toks, cur_tok, (opts.dump_logits > 0 ? &first_logits : nullptr),
                      (mtp_d > 0 && opts.warm_mtp), err)) {
    std::cerr << "[annul_nemochonk] prefill failed: " << err << "\n";
    return 1;
  }
  const double pp_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_pp0)
                           .count();
  std::cerr << "[annul_nemochonk] prefill " << prompt_toks.size() << " toks in "
            << std::fixed << std::setprecision(2) << pp_ms << " ms ("
            << (pp_ms > 0.0 ? 1000.0 * prompt_toks.size() / pp_ms : 0.0) << " tok/s)\n";

  if (opts.dump_logits > 0) {
    dump_top_logits(first_logits, tok, opts.dump_logits);
  }

  std::vector<int32_t> generated;
  if (opts.max_tokens > 0) {
    generated.push_back(cur_tok);
  }
  int32_t proposed = 0, accepted = 0, steps = 0;
  const auto t_tg0 = std::chrono::steady_clock::now();
  std::vector<int32_t> emitted;
  kps::keel::NemoChonkStepStats st{};
  while (static_cast<int32_t>(generated.size()) < opts.max_tokens) {
    if (tok.loaded && kps::keel::is_eog(tok, static_cast<uint64_t>(cur_tok))) break;
    if (!engine.decode_greedy_step(cur_tok, mtp_d, emitted, st, err)) {
      std::cerr << "[annul_nemochonk] decode failed: " << err << "\n";
      return 1;
    }
    proposed += st.mtp_proposed;
    accepted += st.mtp_accepted;
    steps++;
    bool hit_eog = false;
    for (int32_t tid : emitted) {
      generated.push_back(tid);
      if (tok.loaded && kps::keel::is_eog(tok, static_cast<uint64_t>(tid))) {
        hit_eog = true;
        break;
      }
      if (static_cast<int32_t>(generated.size()) >= opts.max_tokens) break;
    }
    if (hit_eog || emitted.empty()) break;
    cur_tok = emitted.back();
  }
  const double tg_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_tg0)
                           .count();

  std::cout << "[annul_nemochonk] generated token_ids (" << generated.size() << "):";
  for (int32_t id : generated) std::cout << " " << id;
  std::cout << "\n";
  if (tok.loaded) {
    std::vector<uint64_t> u64g;
    u64g.reserve(generated.size());
    for (int32_t id : generated) u64g.push_back(static_cast<uint64_t>(id));
    std::cout << kps::keel::detokenize_ids(tok, u64g) << "\n";
  }
  if (generated.size() > 1 && tg_ms > 0.0) {
    const int32_t dec_toks = static_cast<int32_t>(generated.size()) - 1;
    std::cerr << "[annul_nemochonk] decode " << dec_toks << " toks in " << std::fixed
              << std::setprecision(2) << tg_ms << " ms (" << (1000.0 * dec_toks / tg_ms)
              << " tok/s, steps=" << steps;
    if (mtp_d > 0 && proposed > 0) {
      std::cerr << ", mtp_acc=" << accepted << "/" << proposed << " ("
                << (100.0 * accepted / proposed) << "%)";
    }
    std::cerr << ")\n";
  }
  return 0;
}
