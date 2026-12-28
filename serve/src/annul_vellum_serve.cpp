// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unified Single-Process Vellum / Inkwell / Nano Serving Binary.
// Works directly over VellumHipEngine across Catalyst-AQL (Strix Halo /dev/kfd),
// Catalyst-CUDA (RTX 3090 libcuda.so.1), Catalyst-Metal, and HIP.
// Zero llama.cpp, zero ggml, zero two-process IPC, zero /dev/shm logit copies.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/vellum_server.hpp"

#if __has_include("kps/keel/vellum_hip_engine.hpp")
#include "kps/keel/vellum_hip_engine.hpp"
#define KPS_HAS_VELLUM_HIP_ENGINE 1
#else
#define KPS_HAS_VELLUM_HIP_ENGINE 0
#endif

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

namespace {

#if KPS_HAS_VELLUM_HIP_ENGINE
std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_signal_stop{false};

void handle_shutdown_signal(int) noexcept {
  g_signal_stop.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}
#endif

bool parse_kv_quant(std::string_view v, kps::keel::tq_kv::VellumKvQuantMode& out) {
  if (v == "tq4" || v == "TQ4" || v == "turboquant4") {
    out = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
    return true;
  }
  if (v == "tq8" || v == "TQ8" || v == "turboquant8") {
    out = kps::keel::tq_kv::VellumKvQuantMode::TQ8;
    return true;
  }
  if (v == "fp16" || v == "FP16" || v == "f16") {
    out = kps::keel::tq_kv::VellumKvQuantMode::FP16;
    return true;
  }
  return false;
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

struct CliOptions {
  std::string model_path;
  std::string dspark_path;
  std::string solospec_adapter_path;
  std::string solospec_litetree_path;
  int32_t solospec_block{0};
  int32_t solospec_verify{0};
  int32_t solospec_max_batch{32};
  int32_t solospec_tree_override{-1};  // -1 = auto (tree if litetree or N<=8, else chain), 0 = chain, 1 = tree
  std::string hsaco_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8104};
  std::string alias{"vellum-v1"};
  std::string serve_id;
  std::string model_identity;
  int32_t slots{8};
  int32_t ctx{1048576};
  int32_t default_max_tokens{4096};
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::TQ4};
  bool kv_quant_set{false};
  int64_t kv_pool_tokens{0};
#if defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_CUDA_KV_VMM) || defined(ANNUL_HAS_CATALYST_METAL)
  bool elastic_global_kv{true};
#else
  bool elastic_global_kv{false};
#endif
  int32_t slot_idle_ttl_s{kps::keel::kDefaultSlotIdleTtlS};
  int32_t slot_idle_default_s{0};
  int32_t min_free_ram_mib{8192};
  bool kv_pool_set{false};
  int32_t draft_max{2};
  int32_t prefill_chunk{1024};
  int32_t swa_ring{0};
  int32_t mixed_prefill_budget{1024};
  bool enable_graphs{true};
  bool enable_tool_grammar{kps::keel::tool_grammar_env_enabled()};
  bool dry{false};
  bool ink_house{false};
  bool calibrated_tree{false};
  bool ink_prompt_reuse{false};
  bool adaptive_b4{false};
  int32_t device_ordinal{0};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <gguf-path> [options]\n"
      << "Options:\n"
      << "  --model <path>                 Path to Vellum/Inkwell/Nano GGUF\n"
      << "  --dspark <path|off>            Path to DSpark drafter GGUF (default: off)\n"
      << "  --solospec-adapter <path>      Path to SoloSpec LoRA adapter dir or GGUF sidecar\n"
      << "  --solospec-litetree <path>     Optional path to SoloSpec LiteTree head safetensors\n"
      << "  --solospec-block <N>           SoloSpec draft block width 2..16 (default: 0 = adapter config)\n"
      << "  --solospec-verify <N>          SoloSpec verify tree/chain width 2..16 (default: 0 = adapter config)\n"
      << "  --solospec-max-batch <K>       Max concurrent decode lanes using SoloSpec (default: 32)\n"
      << "  --solospec-chain               Force linear chain verify\n"
      << "  --solospec-tree                Force best-first tree verify\n"
      << "  --ink-tree-mass                Preserve Inkwell shortlist mass in sampled trees\n"
      << "  --ink-prompt-reuse             Verify matched Inkwell prompt spans before neural drafting\n"
      << "  --solospec-adaptive-b4         Inkwell solo B4/N4: measure plain decode, adapt width, retire losing drafts\n"
      << "  --hsaco <path>                 Path to Catalyst HSACO (AQL) or CUBIN (CUDA) bundle\n"
      << "  --cubin <path>                 Alias for --hsaco (Catalyst-CUDA SM86 CUBIN)\n"
      << "  --host <ip>                    IPv4 listen address (default: 127.0.0.1)\n"
      << "  --port <port>                  TCP listen port (default: 8104)\n"
      << "  --alias <name>                 Served model ID alias (default: vellum-v1)\n"
      << "  --serve-id <id>                Serve instance ID for /health & /slots/evict (default: alias)\n"
      << "  --model-identity <text>        Optional default caller identity prefix\n"
      << "  --slots <N>                    Concurrent KV slots 1..64 (default: 8)\n"
      << "  --ctx <N>                      Max context tokens per slot (default: 1048576)\n"
      << "  --default-max-tokens <N>       Default max_tokens when omitted by caller (default: 4096)\n"
      << "  --kv-quant <tq4|tq8|fp16>      Global KV cache quantization (default: tq4)\n"
      << "  --elastic-global-kv            AQL, Metal or CUDA VMM: demand-backed global KV (default: on)\n"
      << "  --no-elastic-global-kv         Eagerly allocate full global KV pool up front\n"
      << "  --slot-idle-ttl-s <N>          Idle cached-slot TTL in seconds (default: "
      << kps::keel::kDefaultSlotIdleTtlS << "; 0 = keep nothing, never = no limit)\n"
      << "                                 A request may ask for less for its own page: \"cache_ttl_s\": <seconds>. A page\n"
      << "                                 with more time is never cut for it: it is read anew in another slot, and only\n"
      << "                                 when none is free does the page nearest its end make way.\n"
      << "  --slot-idle-default-s <N>      The time of a request that names none (default: all of --slot-idle-ttl-s). When\n"
      << "                                 memory is short, the page whose time ends first goes first\n"
      << "  --min-free-ram-mib <N>         Evict oldest idle cached slot below this MemAvailable MiB (default: 8192; 0 = off)\n"
      << "  --kv-pool-tokens <N>           Shared Global KV pool capacity (default: 0 = auto)\n"
      << "  --draft-max <N>                Max DSpark draft tokens per lane 0..3 (default: 2)\n"
      << "  --prefill-chunk <N>            Max prefill chunk rows per slot (default: 1024)\n"
      << "  --swa-ring <N>                 SWA KV ring capacity per slot (default: 0 = auto)\n"
      << "  --mixed-prefill-budget <N>     Max piggybacked prefill rows in mixed frames (default: 1024)\n"
      << "  --no-graphs                    Disable GPU graph/ring replay\n"
      << "  --dry                          DRY 0.8, allowed 4, last 2048 (request 0 disables)\n"
      << "  --ink-house                    Default temperature 0.85 and min_p 0.05 when omitted\n"
      << "  --no-tool-grammar              Disable Inkling tool-call grammar enforcement (default: on)\n"
      << "  --device <ordinal>             GPU device ordinal (default: 0)\n"
      << "  --version                      Say which commit this is, and stop\n"
      << "  -h, --help                     Show this message\n";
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
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.model_path = std::string(v);
    } else if (arg == "--dspark") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.dspark_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--solospec-adapter") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.solospec_adapter_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--solospec-litetree") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.solospec_litetree_path = std::string(v);
    } else if (arg == "--solospec-block") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 2 || n > kps::keel::kVellumMaxSoloSpecBlock) {
        err = "invalid --solospec-block: " + std::string(v);
        return false;
      }
      opts.solospec_block = static_cast<int32_t>(n);
    } else if (arg == "--solospec-verify") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 2 || n > kps::keel::kVellumMaxDecodeRowsPerOwner) {
        err = "invalid --solospec-verify: " + std::string(v);
        return false;
      }
      opts.solospec_verify = static_cast<int32_t>(n);
    } else if (arg == "--solospec-max-batch") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 64) {
        err = "invalid --solospec-max-batch: " + std::string(v);
        return false;
      }
      opts.solospec_max_batch = static_cast<int32_t>(n);
    } else if (arg == "--solospec-chain") {
      opts.solospec_tree_override = 0;
    } else if (arg == "--solospec-tree") {
      opts.solospec_tree_override = 1;
    } else if (arg == "--ink-tree-mass") {
      opts.calibrated_tree = true;
    } else if (arg == "--ink-prompt-reuse") {
      opts.ink_prompt_reuse = true;
    } else if (arg == "--solospec-adaptive-b4") {
      opts.adaptive_b4 = true;
    } else if (arg == "--hsaco" || arg == "--cubin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.hsaco_path = std::string(v);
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
    } else if (arg == "--serve-id") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.serve_id = std::string(v);
    } else if (arg == "--model-identity") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.model_identity = std::string(v);
    } else if (arg == "--slots") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > kps::keel::kVellumMaxSlots) {
        err = "invalid --slots (expected 1..64): " + std::string(v);
        return false;
      }
      opts.slots = static_cast<int32_t>(n);
    } else if (arg == "--ctx") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 64 || n > 1048576) {
        err = "invalid --ctx (expected 64..1048576): " + std::string(v);
        return false;
      }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--default-max-tokens") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 1048576) {
        err = "invalid --default-max-tokens: " + std::string(v);
        return false;
      }
      opts.default_max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--kv-quant") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!parse_kv_quant(v, opts.kv_quant)) {
        err = "invalid --kv-quant (expected tq4|tq8|fp16): " + std::string(v);
        return false;
      }
      opts.kv_quant_set = true;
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
      opts.kv_pool_set = true;
    } else if (arg == "--draft-max") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n >= kps::keel::kVellumMaxDecodeRowsPerOwner) {
        err = "invalid --draft-max (expected 0..3): " + std::string(v);
        return false;
      }
      opts.draft_max = static_cast<int32_t>(n);
    } else if (arg == "--prefill-chunk") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > kps::keel::kVellumMaxPurePrefillRows) {
        err = "invalid --prefill-chunk: " + std::string(v);
        return false;
      }
      opts.prefill_chunk = static_cast<int32_t>(n);
    } else if (arg == "--swa-ring") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 65536 || (n > 0 && (n % 64) != 0)) {
        err = "invalid --swa-ring (expected 0 or multiple of 64 up to 65536): " + std::string(v);
        return false;
      }
      opts.swa_ring = static_cast<int32_t>(n);
    } else if (arg == "--mixed-prefill-budget") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < kps::keel::kVellumPrefillAlign ||
          n > kps::keel::kVellumMaxMixedPrefillRows) {
        err = "invalid --mixed-prefill-budget (expected 128..2048): " + std::string(v);
        return false;
      }
      opts.mixed_prefill_budget = static_cast<int32_t>(n);
    } else if (arg == "--no-graphs") {
      opts.enable_graphs = false;
    } else if (arg == "--ink-house") {
      opts.ink_house = true;
    } else if (arg == "--dry") {
      opts.dry = true;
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
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
  }

  // Respect standard Annul environment fallbacks when CLI flags are omitted.
  if (!opts.kv_quant_set) {
    if (const char* kq = std::getenv("ANNUL_KV_QUANT"); kq && *kq) {
      if (!parse_kv_quant(kq, opts.kv_quant)) {
        err = "invalid ANNUL_KV_QUANT: " + std::string(kq);
        return false;
      }
    }
  }
  if (!opts.kv_pool_set) {
    if (const char* kp = std::getenv("ANNUL_TOTAL_GLOB_KV_TOKENS"); kp && *kp) {
      int64_t n = 0;
      if (!parse_i64(kp, n) || n < 0) {
        err = "invalid ANNUL_TOTAL_GLOB_KV_TOKENS: " + std::string(kp);
        return false;
      }
      opts.kv_pool_tokens = n;
    }
  }
  if (opts.hsaco_path.empty()) {
#if defined(ANNUL_HAS_CATALYST_CUDA)
    if (const char* cb = std::getenv("ANNUL_CATALYST_CUBIN"); cb && *cb) {
      opts.hsaco_path = cb;
    }
#else
    if (const char* hs = std::getenv("ANNUL_CATALYST_HSACO"); hs && *hs) {
      opts.hsaco_path = hs;
    }
#endif
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_vellum_serve")) return 0;
  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_vellum_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.model_path.empty()) {
    std::cerr << "annul_vellum_serve: --model <path> is required\n";
    print_usage(argv[0]);
    return 2;
  }

#if !KPS_HAS_VELLUM_HIP_ENGINE
  std::cerr << "annul_vellum_serve: built without kps/keel/vellum_hip_engine.hpp; "
               "VellumHipEngine is unavailable in this build.\n";
  return 1;
#else
  std::unique_ptr<kps::keel::VellumHipBackend> backend =
      std::make_unique<kps::keel::VellumHipEngine>();

  const bool use_solospec = !opts.solospec_adapter_path.empty();
  const bool use_dspark = !use_solospec && !opts.dspark_path.empty() && opts.draft_max > 0;

  kps::keel::VellumHipInitOptions init_opts{};
  init_opts.device_ordinal = opts.device_ordinal;
  init_opts.max_slots = opts.slots;
  init_opts.max_ctx_per_slot = opts.ctx;
  init_opts.total_global_kv_tokens = opts.kv_pool_tokens;
  init_opts.elastic_global_kv = opts.elastic_global_kv;
  if (opts.kv_pool_tokens > 0 &&
      opts.kv_pool_tokens <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    init_opts.kv_pool_tokens = static_cast<uint32_t>(opts.kv_pool_tokens);
  }
  init_opts.global_kv_quant = opts.kv_quant;
  init_opts.enable_hip_graphs = opts.enable_graphs;
  init_opts.enable_dspark = use_dspark;
#if defined(ANNUL_HAS_CATALYST_METAL) || defined(ANNUL_HAS_CATALYST_AQL)
  init_opts.ink_prefill_rows = opts.prefill_chunk;
#endif
  init_opts.catalyst_hsaco_path = opts.hsaco_path;
  if (opts.swa_ring > 0) {
    init_opts.swa_ring_tokens = opts.swa_ring;
  } else if (opts.prefill_chunk > 1024) {
    // Auto-scale SWA ring to the smallest power of 2 >= 1024 + prefill_chunk so
    // safe_prefill_chunk() does not silently clamp larger prefill chunks to 1024
    // while keeping power-of-2 bitmask indexing in attention/KV kernels.
    int32_t ring = 2048;
    const int32_t need = 1024 + opts.prefill_chunk;
    while (ring < need && ring < 32768) ring <<= 1;
    init_opts.swa_ring_tokens = ring;
  } else {
    init_opts.swa_ring_tokens = 0;
  }

  if (!backend->init(init_opts, err)) {
    std::cerr << "annul_vellum_serve: backend init failed: " << err << "\n";
    return 1;
  }

  std::cerr << "annul_vellum_serve: loading model " << opts.model_path << "...\n";
  if (!backend->load_model(opts.model_path, err)) {
    std::cerr << "annul_vellum_serve: model load failed: " << err << "\n";
    backend->shutdown();
    return 1;
  }

  if (use_solospec) {
    std::cerr << "annul_vellum_serve: loading SoloSpec adapter " << opts.solospec_adapter_path << "...\n";
    if (!backend->load_solospec(opts.solospec_adapter_path, opts.solospec_litetree_path, err)) {
      std::cerr << "annul_vellum_serve: SoloSpec load failed: " << err << "\n";
      backend->shutdown();
      return 1;
    }
  } else if (use_dspark) {
    std::cerr << "annul_vellum_serve: loading DSpark drafter " << opts.dspark_path << "...\n";
    if (!backend->load_dspark(opts.dspark_path, err)) {
      std::cerr << "annul_vellum_serve: DSpark load failed: " << err << "\n";
      backend->shutdown();
      return 1;
    }
  }

  const auto tokenizer = kps::keel::load_tokenizer_from_gguf(opts.model_path);
  if (!tokenizer.loaded || !tokenizer.encode_ready) {
    std::cerr << "annul_vellum_serve: tokenizer load failed: " << tokenizer.note << "\n";
    backend->shutdown();
    return 1;
  }

  kps::serve::VellumServerConfig srv_cfg;
  srv_cfg.model_alias = opts.alias;
  srv_cfg.model_path = opts.model_path;
  srv_cfg.serve_id = opts.serve_id.empty() ? opts.alias : opts.serve_id;
  srv_cfg.default_model_identity = opts.model_identity;
  srv_cfg.max_slots = opts.slots;
  srv_cfg.max_ctx_per_slot = opts.ctx;
  srv_cfg.default_max_tokens = opts.default_max_tokens;
  srv_cfg.prefill_chunk_size = opts.prefill_chunk;
  srv_cfg.mixed_prefill_budget = opts.mixed_prefill_budget;
  srv_cfg.slot_idle_ttl_s = opts.slot_idle_ttl_s;
  srv_cfg.slot_idle_default_s = opts.slot_idle_default_s;
  srv_cfg.min_free_ram_mib = opts.min_free_ram_mib;
  srv_cfg.draft_max = use_dspark ? opts.draft_max : 0;
  srv_cfg.enable_dspark = use_dspark;
  srv_cfg.enable_solospec = use_solospec;
  if (use_solospec) {
    auto* eng = dynamic_cast<kps::keel::VellumHipEngine*>(backend.get());
    const auto ss_cfg = eng ? eng->solospec_config() : kps::keel::solospec::SoloSpecConfig{};
    srv_cfg.solospec_block = opts.solospec_block > 0 ? opts.solospec_block : ss_cfg.block_size;
    srv_cfg.solospec_verify_nodes = opts.solospec_verify > 0 ? opts.solospec_verify : ss_cfg.verify_nodes;
    srv_cfg.solospec_mask_token_id = ss_cfg.mask_token_id;
    srv_cfg.solospec_carry_top_k = ss_cfg.carry_top_k;
    srv_cfg.solospec_max_batch = opts.solospec_max_batch;
    srv_cfg.solospec_litetree = eng ? eng->solospec_litetree() : nullptr;
    if (opts.solospec_tree_override >= 0) {
      srv_cfg.solospec_tree_mode = (opts.solospec_tree_override != 0);
    } else {
      // Without a LiteTree head, narrow trees (N<=8) benefit from branching while wide blocks
      // (N>8) avoid shallow marginal splits by using linear chain verification.
      srv_cfg.solospec_tree_mode = (srv_cfg.solospec_litetree != nullptr) || (srv_cfg.solospec_verify_nodes <= 8);
    }
  }
  srv_cfg.enable_tool_grammar = opts.enable_tool_grammar;
  srv_cfg.dry_default = opts.dry ? 0.8f : 0.0f;
  srv_cfg.ink_house = opts.ink_house;
  srv_cfg.calibrated_tree = opts.calibrated_tree;
  srv_cfg.ink_prompt_reuse = opts.ink_prompt_reuse;
  srv_cfg.adaptive_b4 = opts.adaptive_b4;
  srv_cfg.kv_quant = opts.kv_quant;
  srv_cfg.kv_pool_tokens = opts.kv_pool_tokens;

  if (use_solospec) {
    auto* eng = dynamic_cast<kps::keel::VellumHipEngine*>(backend.get());
    const auto ss_cfg = eng ? eng->solospec_config() : kps::keel::solospec::SoloSpecConfig{};
    std::cerr << "annul_vellum_serve: SoloSpec ready (merged="
              << ((eng && eng->solospec_merged()) ? "on" : "off")
              << " litetree="
              << ((eng && eng->solospec_litetree() != nullptr) ? "on" : "off")
              << " mode=" << (srv_cfg.solospec_tree_mode ? "tree" : "chain")
              << " B=" << srv_cfg.solospec_block
              << " N=" << srv_cfg.solospec_verify_nodes
              << " carry_k=" << srv_cfg.solospec_carry_top_k
              << " max_batch=" << opts.solospec_max_batch;
    if (srv_cfg.adaptive_b4) {
      std::cerr << " adaptive_b4_greedy_k>"
                << kps::serve::VellumServer::adaptive_solospec_max_k();
    }
    if (!ss_cfg.draft_layer_ids.empty()) {
      std::cerr << " draft_layers=" << ss_cfg.draft_layer_ids.size()
                << "/" << (eng ? eng->arch().n_phys_layers : 0);
    }
    std::cerr << ")\n";
  }

  kps::serve::VellumServer server(*backend, tokenizer, srv_cfg);
  if (!server.start(err)) {
    std::cerr << "annul_vellum_serve: VellumServer start failed: " << err << "\n";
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
    std::cerr << "annul_vellum_serve: HttpEdge bind failed: " << err << "\n";
    server.stop();
    backend->shutdown();
    return 1;
  }

  g_active_edge.store(&edge, std::memory_order_release);
  std::signal(SIGINT, handle_shutdown_signal);
  std::signal(SIGTERM, handle_shutdown_signal);

  std::cerr << "annul_vellum_serve: listening on http://" << opts.host << ":" << edge.bound_port()
            << " model=" << opts.alias
            << " serve_id=" << srv_cfg.serve_id
            << " slots=" << opts.slots
            << " ctx=" << opts.ctx
            << " kv_quant=" << kps::keel::tq_kv::kv_quant_mode_name(opts.kv_quant)
            << " kv_pool_tokens=" << opts.kv_pool_tokens
            << " elastic_kv=" << (backend->elastic_global_kv_active() ? "on" : "off")
            << " slot_idle_ttl_s=" << opts.slot_idle_ttl_s
            << " min_free_ram_mib=" << opts.min_free_ram_mib
            << " dspark=" << (backend->dspark_ready() ? "on" : "off")
            << " solospec=" << (backend->solospec_ready() ? "on" : "off")
            << " draft_max=" << srv_cfg.draft_max
            << " tool_grammar=" << (opts.enable_tool_grammar ? "on" : "off")
            << " dry_default=" << srv_cfg.dry_default
            << "\n";

  edge.serve_forever();

  g_active_edge.store(nullptr, std::memory_order_release);
  server.stop();
  backend->shutdown();
  std::cerr << "annul_vellum_serve: shutdown complete.\n";
  return 0;
#endif
}
