// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Catalyst-AQL Hearth (gpt-oss-120b) Serving Binary.
// Zero llama.cpp, zero ggml, zero Vulkan, zero ROCm/HIP host linkage.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/hearth_server.hpp"
#include "kps/serve/http_edge.hpp"

#if __has_include("kps/keel/hearth_aql_engine.hpp")
#include "kps/keel/hearth_aql_engine.hpp"
#define KPS_HAS_HEARTH_AQL_ENGINE 1
#else
#define KPS_HAS_HEARTH_AQL_ENGINE 0
#endif

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

#if KPS_HAS_HEARTH_AQL_ENGINE
std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_signal_stop{false};

void handle_shutdown_signal(int) noexcept {
  g_signal_stop.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}
#endif

struct CliOptions {
  std::string model_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8140};
  std::string alias{"hearth-v6"};
  int32_t slots{28};
  int32_t ctx{131072};
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::TQ4};
  int64_t kv_pool_tokens{0};
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv{true};
#else
  bool elastic_global_kv{false};
#endif
  int32_t slot_idle_ttl_s{kps::keel::kDefaultSlotIdleTtlS};
  int32_t slot_idle_default_s{0};
  int32_t min_free_ram_mib{8192};
  std::string hsaco_path;
  kps::serve::HearthSpeculativeMode speculative{kps::serve::HearthSpeculativeMode::NgramMapK};
  int32_t draft_max{8};
  int32_t prefill_chunk{2048};
  bool enable_aql_rings{true};
  bool enable_tool_grammar{kps::keel::tool_grammar_env_enabled()};
  int32_t device_ordinal{0};
  std::vector<kps::keel::HearthLoraSpec> lora_adapters{};
  std::vector<kps::keel::HearthDynamicLoraSpec> dynamic_loras{};
  std::string loop_sidecar_path;
  int32_t loop_passes{0};
  kps::serve::BiweaveHouseCliOptions biweave{};
  bool grounded_vision_facts{false};
  bool grounded_audio_facts{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <gguf-path> [options]\n"
      << "Options:\n"
      << "  --model <path>                 Path to Hearth GGUF (single or shard 1)\n"
      << "  --lora <path>[:scale]          LoRA GGUF merged at load time (repeatable; default scale 1.0)\n"
      << "  --dynamic-lora <name>:<path>[:scale] Named per-request dynamic LoRA (repeatable; scale 0 at rest)\n"
      << "  --loop-sidecar <path>          Optional gated loop-sidecar GGUF (Hearth v9 / Airy v3)\n"
      << "  --passes <N>                   Override loop pass count (0 = sidecar default, 1 = bare, >= 2 = gated)\n"
      << "  --host <ip>                    IPv4 listen address (default: 127.0.0.1)\n"
      << "  --port <port>                  TCP listen port (default: 8140)\n"
      << "  --alias <name>                 Served model ID alias (default: hearth-v6)\n"
      << "  --slots <N>                    Concurrent KV slots 1..64 (default: 28)\n"
      << "  --ctx <N>                      Max context tokens per slot (default: 131072)\n"
      << "  --kv-quant <tq4|tq8|fp16>      Global KV cache quantization (default: tq4)\n"
      << "  --elastic-global-kv            AQL: demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-global-kv         AQL: eagerly allocate full global KV pool up front\n"
      << "  --slot-idle-ttl-s <N>          Idle cached-slot TTL in seconds (default: "
      << kps::keel::kDefaultSlotIdleTtlS << "; 0 = keep nothing, never = no limit)\n"
      << "                                 A request may ask for less for its own page: \"cache_ttl_s\": <seconds>. A page\n"
      << "                                 with more time is never cut for it: it is read anew in another slot, and only\n"
      << "                                 when none is free does the page nearest its end make way.\n"
      << "  --slot-idle-default-s <N>      The time of a request that names none (default: all of --slot-idle-ttl-s). When\n"
      << "                                 memory is short, the page whose time ends first goes first\n"
      << "  --min-free-ram-mib <N>         Evict oldest idle cached slot below this MemAvailable MiB (default: 8192; 0 = off)\n"
      << "  --kv-pool-tokens <N>           Shared Global KV pool capacity (default: 0 = auto)\n"
      << "  --hsaco <path>                 Path to Catalyst HSACO kernel bundle\n"
      << "  --speculative <ngram-map-k|none> Speculative decoding mode (default: ngram-map-k)\n"
      << "  --draft-max <N>                Max draft tokens per lane (default: 8)\n"
      << "  --prefill-chunk <N>            Max prefill chunk rows per frame (default: 2048)\n"
      << "  --no-aql-rings                 Disable Catalyst AQL replay rings\n"
      << "  --no-tool-grammar              Disable grammar-enforced tool calling (lab probe; default: on)\n"
      << "  --device <ordinal>             GPU device ordinal (default: 0)\n";
  kps::serve::print_biweave_cli_usage(std::cerr, "Hearth H=2880", /*include_vision_max_tokens=*/true);
  std::cerr
      << "  --grounded-vision-facts        Emit Pass-2 VisualGeometryDeterminist grounded headers\n"
      << "  --grounded-audio-facts         Emit Pass-2 AcousticProsodyDeterminist grounded headers\n"
      << "  --version                      Say which commit this is, and stop\n"
      << "  -h, --help                     Show this message\n";
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  bool user_set_grounded_vis = false;
  bool user_set_grounded_aud = false;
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
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.model_path = std::string(v);
    } else if (arg == "--lora") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      kps::keel::HearthLoraSpec spec{};
      spec.path = std::string(v);
      spec.scale = 1.0f;
      const auto colon = v.rfind(':');
      if (colon != std::string_view::npos && colon > 0 && colon + 1 < v.size()) {
        std::string scale_str(v.substr(colon + 1));
        char* end = nullptr;
        const float parsed = std::strtof(scale_str.c_str(), &end);
        if (end != nullptr && *end == '\0' && std::isfinite(parsed)) {
          spec.path = std::string(v.substr(0, colon));
          spec.scale = parsed;
        }
      }
      if (spec.path.empty()) {
        err = "invalid --lora value: " + std::string(v);
        return false;
      }
      opts.lora_adapters.push_back(std::move(spec));
    } else if (arg == "--dynamic-lora") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const auto first_colon = v.find(':');
      if (first_colon == std::string_view::npos || first_colon == 0 || first_colon + 1 >= v.size()) {
        err = "invalid --dynamic-lora (expected <name>:<path>[:scale]): " + std::string(v);
        return false;
      }
      kps::keel::HearthDynamicLoraSpec dspec{};
      dspec.name = std::string(v.substr(0, first_colon));
      std::string name_low = dspec.name;
      for (char& c : name_low) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) {
          err = "invalid --dynamic-lora name (use [a-z0-9_-]): " + dspec.name;
          return false;
        }
      }
      if (name_low == "off" || name_low == "none") {
        err = "reserved --dynamic-lora name: " + dspec.name;
        return false;
      }
      dspec.name = name_low;
      for (const auto& existing : opts.dynamic_loras) {
        if (existing.name == dspec.name) {
          err = "duplicate --dynamic-lora name: " + dspec.name;
          return false;
        }
      }
      const std::string_view rest = v.substr(first_colon + 1);
      dspec.path = std::string(rest);
      dspec.scale = 1.0f;
      const auto last_colon = rest.rfind(':');
      if (last_colon != std::string_view::npos && last_colon > 0 && last_colon + 1 < rest.size()) {
        std::string scale_str(rest.substr(last_colon + 1));
        char* end = nullptr;
        const float parsed = std::strtof(scale_str.c_str(), &end);
        if (end != nullptr && *end == '\0' && std::isfinite(parsed)) {
          dspec.path = std::string(rest.substr(0, last_colon));
          dspec.scale = parsed;
        }
      }
      if (dspec.path.empty()) {
        err = "invalid --dynamic-lora path: " + std::string(v);
        return false;
      }
      if (static_cast<int32_t>(opts.dynamic_loras.size()) >= kps::keel::kHearthMaxDynamicLoras) {
        err = "too many --dynamic-lora adapters (max " +
              std::to_string(kps::keel::kHearthMaxDynamicLoras) + ")";
        return false;
      }
      opts.dynamic_loras.push_back(std::move(dspec));
    } else if (arg == "--loop-sidecar") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.loop_sidecar_path = std::string(v);
    } else if (arg == "--passes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 16) {
        err = "invalid --passes (expected 0..16): " + std::string(v);
        return false;
      }
      opts.loop_passes = static_cast<int32_t>(n);
    } else if (arg == "--host") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.host = std::string(v);
    } else if (arg == "--port") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 65535) {
        err = "invalid --port: " + std::string(v);
        return false;
      }
      opts.port = static_cast<uint16_t>(n);
    } else if (arg == "--alias") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.alias = std::string(v);
    } else if (arg == "--slots") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > kps::keel::kHearthMaxSlots) {
        err = "invalid --slots (expected 1..64): " + std::string(v);
        return false;
      }
      opts.slots = static_cast<int32_t>(n);
    } else if (arg == "--ctx") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 64 || n > 1048576) {
        err = "invalid --ctx: " + std::string(v);
        return false;
      }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--kv-quant") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v == "tq4") opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
      else if (v == "tq8") opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ8;
      else if (v == "fp16") opts.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
      else {
        err = "invalid --kv-quant (expected tq4|tq8|fp16): " + std::string(v);
        return false;
      }
    } else if (arg == "--elastic-global-kv") {
      opts.elastic_global_kv = true;
    } else if (arg == "--no-elastic-global-kv") {
      opts.elastic_global_kv = false;
    } else if (arg == "--slot-idle-ttl-s") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!kps::keel::parse_slot_idle_ttl(v, opts.slot_idle_ttl_s)) {
        err = "invalid --slot-idle-ttl-s: " + std::string(v) + " (seconds, 0 or never)";
        return false;
      }
    } else if (arg == "--slot-idle-default-s") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!kps::keel::parse_slot_idle_default(v, opts.slot_idle_default_s)) {
        err = "invalid --slot-idle-default-s: " + std::string(v) + " (seconds, 1 or more)";
        return false;
      }
    } else if (arg == "--min-free-ram-mib") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0) {
        err = "invalid --min-free-ram-mib: " + std::string(v);
        return false;
      }
      opts.min_free_ram_mib = static_cast<int32_t>(n);
    } else if (arg == "--kv-pool-tokens") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0) {
        err = "invalid --kv-pool-tokens: " + std::string(v);
        return false;
      }
      opts.kv_pool_tokens = n;
    } else if (arg == "--hsaco") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.hsaco_path = std::string(v);
    } else if (arg == "--speculative") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v == "ngram-map-k") opts.speculative = kps::serve::HearthSpeculativeMode::NgramMapK;
      else if (v == "none") opts.speculative = kps::serve::HearthSpeculativeMode::None;
      else {
        err = "invalid --speculative (expected ngram-map-k|none): " + std::string(v);
        return false;
      }
    } else if (arg == "--draft-max") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n >= kps::keel::kHearthMaxVerifyRowsPerOwner) {
        err = "invalid --draft-max (expected 0..15): " + std::string(v);
        return false;
      }
      opts.draft_max = static_cast<int32_t>(n);
    } else if (arg == "--prefill-chunk") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > kps::keel::kHearthMaxPurePrefillRows) {
        err = "invalid --prefill-chunk (expected 1..2048): " + std::string(v);
        return false;
      }
      opts.prefill_chunk = static_cast<int32_t>(n);
    } else if (arg == "--no-aql-rings") {
      opts.enable_aql_rings = false;
    } else if (arg == "--no-tool-grammar") {
      opts.enable_tool_grammar = false;
    } else if (arg == "--device") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 64) {
        err = "invalid --device: " + std::string(v);
        return false;
      }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--grounded-vision-facts" || arg == "--grounded-visual-facts") {
      opts.grounded_vision_facts = true;
      user_set_grounded_vis = true;
    } else if (arg == "--no-grounded-vision-facts" || arg == "--no-grounded-visual-facts") {
      opts.grounded_vision_facts = false;
      user_set_grounded_vis = true;
    } else if (arg == "--grounded-audio-facts") {
      opts.grounded_audio_facts = true;
      user_set_grounded_aud = true;
    } else if (arg == "--no-grounded-audio-facts") {
      opts.grounded_audio_facts = false;
      user_set_grounded_aud = true;
    } else if (kps::serve::try_parse_biweave_cli_arg(
                   argc, argv, i, opts.biweave, /*handle_vision_max_tokens=*/true, err)) {
      if (!err.empty()) return false;
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
  }
  if (!kps::serve::validate_biweave_cli_options(opts.biweave, err)) return false;
  if (opts.biweave.has_vision_paths() && !user_set_grounded_vis) opts.grounded_vision_facts = true;
  if (opts.biweave.has_audio_paths() && !user_set_grounded_aud) opts.grounded_audio_facts = true;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_hearth_serve")) return 0;
  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_hearth_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.model_path.empty()) {
    std::cerr << "annul_hearth_serve: --model <path> is required\n";
    print_usage(argv[0]);
    return 2;
  }

#if !KPS_HAS_HEARTH_AQL_ENGINE
  std::cerr << "annul_hearth_serve: built without kps/keel/hearth_aql_engine.hpp; "
               "Catalyst-AQL Hearth engine is unavailable in this build.\n";
  return 1;
#else
  auto engine = std::make_unique<kps::keel::HearthAqlEngine>();
  kps::keel::HearthAqlBackend* backend = engine.get();

  kps::keel::HearthInitOptions init_opts;
  init_opts.device_ordinal = opts.device_ordinal;
  init_opts.max_slots = opts.slots;
  init_opts.max_ctx_per_slot = opts.ctx;
  init_opts.total_global_kv_tokens = opts.kv_pool_tokens;
  init_opts.elastic_global_kv = opts.elastic_global_kv;
  init_opts.enable_aql_rings = opts.enable_aql_rings;
  init_opts.global_kv_quant = opts.kv_quant;
  init_opts.catalyst_hsaco_path = opts.hsaco_path;
  init_opts.lora_adapters = opts.lora_adapters;
  init_opts.dynamic_loras = opts.dynamic_loras;
  init_opts.loop_sidecar_path = opts.loop_sidecar_path;
  init_opts.loop_passes = opts.loop_passes;

  if (!backend->init(init_opts, err)) {
    std::cerr << "annul_hearth_serve: backend init failed: " << err << "\n";
    return 1;
  }

  std::cerr << "annul_hearth_serve: loading model " << opts.model_path << "...\n";
  if (!backend->load_model(opts.model_path, err)) {
    std::cerr << "annul_hearth_serve: model load failed: " << err << "\n";
    backend->shutdown();
    return 1;
  }

  // Opt-in Biweave Modality Bank (Qwen4 ViT + Qwen3-ASR AuT + AST AudioSet + Track-3 TTS hook).
  if (opts.biweave.has_vision_paths()) {
    if (!engine->load_biweave_vision_model(
            opts.biweave.vision_trunk_path, opts.biweave.vision_proj_path,
            opts.biweave.vision_max_tokens, err)) {
      std::cerr << "annul_hearth_serve: load_biweave_vision_model failed: " << err << "\n";
      backend->shutdown();
      return 1;
    }
  }
  if (opts.biweave.has_audio_paths()) {
    if (!engine->load_biweave_audio_model(
            opts.biweave.audio_trunk_path, opts.biweave.audio_proj_path, err)) {
      std::cerr << "annul_hearth_serve: load_biweave_audio_model failed: " << err << "\n";
      backend->shutdown();
      return 1;
    }
  }
  if (opts.biweave.has_ast_path()) {
    if (!engine->load_ast_audio_tagger(opts.biweave.ast_model_dir, err)) {
      std::cerr << "annul_hearth_serve: load_ast_audio_tagger failed: " << err << "\n";
      backend->shutdown();
      return 1;
    }
  }
  kps::keel::biweave_tts::BiweaveTtsSidecarClient tts_client;
  if (!kps::serve::configure_biweave_tts_client(opts.biweave, tts_client, err)) {
    std::cerr << "annul_hearth_serve: Track-3 TTS sidecar config failed: " << err << "\n";
    backend->shutdown();
    return 1;
  }

  const auto tokenizer = kps::keel::load_tokenizer_from_gguf(opts.model_path);
  if (!tokenizer.loaded || !tokenizer.encode_ready) {
    std::cerr << "annul_hearth_serve: tokenizer load failed: " << tokenizer.note << "\n";
    backend->shutdown();
    return 1;
  }

  kps::serve::HearthServerConfig srv_cfg;
  srv_cfg.model_alias = opts.alias;
  srv_cfg.model_path = opts.model_path;
  srv_cfg.serve_id = opts.alias;
  srv_cfg.max_slots = opts.slots;
  srv_cfg.max_ctx_per_slot = opts.ctx;
  srv_cfg.prefill_chunk_size = opts.prefill_chunk;
  srv_cfg.slot_idle_ttl_s = opts.slot_idle_ttl_s;
  srv_cfg.slot_idle_default_s = opts.slot_idle_default_s;
  srv_cfg.min_free_ram_mib = opts.min_free_ram_mib;
  srv_cfg.speculative_mode = opts.speculative;
  srv_cfg.draft_max = opts.draft_max;
  srv_cfg.enable_tool_grammar = opts.enable_tool_grammar;
  srv_cfg.lora_adapters = opts.lora_adapters;
  srv_cfg.dynamic_loras = opts.dynamic_loras;
  srv_cfg.biweave = kps::serve::make_biweave_health_status(
      engine->modality_bank(), tts_client.is_configured(), opts.biweave.tts_backend);
  srv_cfg.biweave_tts_client = tts_client.is_configured() ? &tts_client : nullptr;
  srv_cfg.biweave_modality_bank = &engine->modality_bank();
  srv_cfg.biweave_vision_max_tokens = opts.biweave.vision_max_tokens;
  srv_cfg.grounded_vision_facts = opts.grounded_vision_facts;
  srv_cfg.grounded_audio_facts = opts.grounded_audio_facts;

  kps::serve::HearthServer server(*backend, tokenizer, srv_cfg);
  if (!server.start(err)) {
    std::cerr << "annul_hearth_serve: HearthServer start failed: " << err << "\n";
    backend->shutdown();
    return 1;
  }

  kps::serve::HttpEdgeConfig edge_cfg;
  edge_cfg.host = opts.host;
  edge_cfg.port = opts.port;
  edge_cfg.workers = static_cast<uint64_t>(std::max<int32_t>(64, opts.slots * 2));
  edge_cfg.max_body_bytes = 16ull * 1024ull * 1024ull;
  edge_cfg.backlog = 128;
  edge_cfg.read_timeout_ms = 60000;
  edge_cfg.keep_alive_idle_ms = 30000;

  kps::serve::HttpEdge edge(edge_cfg);
  server.bind_http_edge(edge);

  if (!edge.start(&err)) {
    std::cerr << "annul_hearth_serve: HttpEdge bind failed: " << err << "\n";
    server.stop();
    backend->shutdown();
    return 1;
  }

  g_active_edge.store(&edge, std::memory_order_release);
  std::signal(SIGINT, handle_shutdown_signal);
  std::signal(SIGTERM, handle_shutdown_signal);

  const auto kv = backend->kv_pool_stats();
  std::cerr << "annul_hearth_serve: listening on http://" << opts.host << ":" << edge.bound_port()
            << " model=" << opts.alias
            << " slots=" << opts.slots
            << " ctx=" << opts.ctx
            << " kv_quant=" << kps::keel::tq_kv::kv_quant_mode_name(kv.global_kv_quant)
            << " kv_pool_tokens=" << kv.total_token_capacity
            << " elastic_kv=" << (kv.elastic_global_kv ? "on" : "off")
            << " slot_idle_ttl_s=" << opts.slot_idle_ttl_s
            << " min_free_ram_mib=" << opts.min_free_ram_mib
            << " speculative=" << kps::serve::hearth_speculative_mode_name(opts.speculative)
            << " tool_grammar=" << (opts.enable_tool_grammar ? "on" : "off")
            << " draft_max=" << opts.draft_max
            << " loras=" << opts.lora_adapters.size()
            << " dynamic_loras=" << opts.dynamic_loras.size()
            << " biweave_vision_ready=" << (srv_cfg.biweave.vision_ready ? 1 : 0)
            << " biweave_audio_ready=" << (srv_cfg.biweave.audio_ready ? 1 : 0)
            << " ast_ready=" << (srv_cfg.biweave.ast_audio_tagger_ready ? 1 : 0)
            << " biweave_tts_ready=" << (srv_cfg.biweave.tts_ready ? 1 : 0)
            << "\n";

  edge.serve_forever();

  g_active_edge.store(nullptr, std::memory_order_release);
  server.stop();
  backend->shutdown();
  std::cerr << "annul_hearth_serve: shutdown complete.\n";
  return 0;
#endif
}
