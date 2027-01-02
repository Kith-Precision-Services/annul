// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Catalyst-AQL Mistral 5 Nano / Flash ("NemoChonk") CLI & Server.
// Direct /dev/kfd user-mode AQL execution: zero llama.cpp, zero ggml, zero ROCm/HIP/HSA linkage.
// Supports elastic demand-backed multi-concurrency up to 1M context, continuous batched decode,
// chunked prefill interleaving, exact full-prefix multi-turn KV/GDP reuse, idle TTL reclaim to
// 0.0 MiB, native Mistral 5 thinking/tool-call template & SSE streaming, and exact sampling.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/pixtral_vision_config.hpp"
#include "kps/keel/prefill_width.hpp"
#include "kps/keel/slot_idle_ttl.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/keel/vellum_decode_attn_moe_opt.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/cpu_draft_stack.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/idle_reclaim.hpp"
#include "kps/serve/inkwell_prompt_index.hpp"
#include "kps/serve/tetractys_media_determinists.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/ngram_map_pool.hpp"
#include "kps/serve/suffix_automaton.hpp"
#include "kps/serve/page_match.hpp"
#include "kps/serve/read_share_ledger.hpp"
#include "kps/serve/thinking_answer_room.hpp"
#include "kps/serve/tool_name_trie.hpp"
#include "kps/serve/rendered_prompt.hpp"

#include <charconv>
#include <limits>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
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

bool parse_kv_quant(std::string_view v, kps::keel::tq_kv::VellumKvQuantMode& out) {
  std::string low;
  low.reserve(v.size());
  for (unsigned char c : v) low.push_back(static_cast<char>(std::tolower(c)));
  if (low == "tq4" || low == "turboquant4") {
    out = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
    return true;
  }
  if (low == "fp16" || low == "f16") {
    out = kps::keel::tq_kv::VellumKvQuantMode::FP16;
    return true;
  }
  return false;
}

struct CliOptions {
  std::string model_path;
  std::string vision_model_path;
  int32_t vision_max_tokens{1024};
  bool grounded_vision_facts{false};
  bool grounded_audio_facts{false};
  kps::serve::BiweaveHouseCliOptions biweave{};
  std::string hsaco_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8145};
  std::string alias{"mistral5-nano"};
  int32_t ctx{8192};
  int32_t max_batch{kps::keel::kDefaultMaxBatch};
  bool max_batch_set{false};
  int32_t prefill_chunk{kps::keel::kDefaultMaxBatch};
  bool prefill_chunk_set{false};
  int32_t slots{8};
  int32_t slot_idle_ttl_s{kps::keel::kDefaultSlotIdleTtlS};
  int32_t slot_idle_default_s{0};  // the time of a call that names none, 0: all of slot_idle_ttl_s
  int32_t min_free_ram_mib{8192};
  int32_t device_ordinal{0};
  int32_t mtp_depth{3};
  int32_t mtp_batch_depth{-1};  // -1 = auto (min(mtp_depth,1) for B>=2; 0..3 explicit override)
  double mtp_conf_stop{0.0};    // 0 = off; >0 = stop solo MTP rollout after d>=1 if max_q < threshold
  int32_t warm_mtp_max_tokens{32};
  bool warm_mtp{true};
  bool elastic_kv{true};
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::TQ4};
  bool kv_quant_set{false};
  std::string kv_blendq{"off"};
  std::string solospec_adapter_path;
  std::string solospec_litetree_path;
  std::string mtp_lora_path;
  std::string mtp_override_path;
  std::string mtp_draft_vocab_path;
  std::string dflash_draft_dir;
  int32_t dflash_block_size{0};  // 0 = config.json block_size; 2..16 explicit override
  bool dflash_block_auto{false};
  int32_t dflash_max_batch{0};   // max concurrent slots for batched DFlash-2 (0 = single-slot only)
  int32_t dflash_batch_block{5}; // verify block size W for multi-slot DFlash-2 (2..8, default 5 = 4 drafts/slot)
  static constexpr int32_t kDFlashTreeNodesAuto = -1;
  int32_t dflash_tree_nodes{0};  // 0 = linear chain; -1 (auto) = adaptive; 2..32 = fixed CandidateSelector tree
  double dflash_tree_sigma{1.0}; // coupled-Gumbel / lattice edge score temperature scale (0.1..10.0)
  double dflash_tree_min_prob{0.0}; // optional marginal path probability floor (0 = hardware roofline only)
  [[nodiscard]] bool dflash_tree_auto() const noexcept { return dflash_tree_nodes == kDFlashTreeNodesAuto; }
  [[nodiscard]] bool dflash_tree_enabled() const noexcept {
    return dflash_tree_nodes == kDFlashTreeNodesAuto || dflash_tree_nodes >= 2;
  }
  kps::keel::MuseLmHeadShortlistMode lm_head_shortlist_mode{kps::keel::MuseLmHeadShortlistMode::Auto};
  int32_t lm_head_shortlist_k{kps::keel::kLmHeadDefaultShortlistK};
  int32_t solospec_block{0};
  int32_t solospec_verify{0};
  int32_t solospec_max_batch{32};
  int32_t solospec_spine_cap{0};  // 0=unbounded, 1..15=max tree depth
  int32_t solospec_tree_override{-1};  // -1 = auto, 0 = chain, 1 = tree
  bool ink_prompt_reuse{true};
  bool ngram_map_k{true};
  bool sam_enabled{true};
  bool global_sam{false};
  int32_t cpu_draft_max_verify{kps::keel::NemoChonkAqlEngine::kMaxVerifyW};
  bool adaptive_b4{false};
  double min_slot_tps{10.0};
  double read_floor_tps{-1.0};  // -1 = follow --min-slot-tps (or 10.0 when 0); 0 = unthrottled reads
  kps::serve::ReadOrder warm_read_order{kps::serve::ReadOrder::turns};
  int32_t prefill_layer_groups{8};
  int32_t thinking_answer_room{0};
  int32_t max_active_decode{0};
  std::string prompt;
  std::vector<int32_t> tokens;
  int32_t max_tokens{8192};
  int32_t dump_logits{0};
  bool bench{false};
  bool serve{false};
  bool self_test{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <gguf-path> [options]\n"
      << "Options:\n"
      << "  --model <path>            Path to NemoChonk MXFP4+MTP GGUF\n"
      << "  --vision-model <path>     Optional Pixtral BF16 vision safetensors (or dir)\n"
      << "  --vision-max-tokens <N>   Max merged image tokens per image (64..4096, default: 1024)\n";
  kps::serve::print_biweave_cli_usage(
      std::cerr, "Mistral/Nano (dynamic arch.dim)", /*include_vision_max_tokens=*/false);
  std::cerr
      << "  --grounded-vision-facts   Emit Pass-2 VisualGeometryDeterminist grounded headers\n"
      << "  --grounded-audio-facts    Emit Pass-2 AudioSignalDeterminist grounded headers\n"
      << "  --hsaco <path>            Path to Catalyst-AQL .hsaco or Catalyst-CUDA .cubin\n"
      << "  --cubin <path>            Alias for --hsaco (Catalyst-CUDA .cubin module)\n"
      << "  --ctx <N>                 Max context length per slot (default: 8192; up to 1048576)\n"
      << "  --max-batch <N>           Max prefill chunk rows in engine (default: 512, auto 2048 on >=40 GiB AQL)\n"
      << "  --prefill-chunk <N>       Interleaved prefill chunk rows (default: follows --max-batch)\n"
      << "  --slots <1..64>           Concurrent elastic family slots (default: 8)\n"
      << "  --slot-idle-ttl-s <N>     Idle seconds before reclaiming KV+GDP to 0 MiB (default: "
      << kps::keel::kDefaultSlotIdleTtlS << "; 0=keep nothing, never=no limit)\n"
      << "                            A request may ask for less for its own page: \"cache_ttl_s\": <seconds>. A page with\n"
      << "                            more time is never cut for it: it is read anew in another slot, and only when none\n"
      << "                            is free does the page nearest its end make way.\n"
      << "  --slot-idle-default-s <N> The time of a request that names none (default: all of --slot-idle-ttl-s). When memory\n"
      << "                            is short, the page whose time ends first goes first\n"
      << "  --min-free-ram-mib <N>    Early-evict oldest cached slot below this MemAvailable MiB (default: 8192)\n"
      << "  --device <ordinal>        GPU device ordinal (default: 0)\n"
      << "  --kv-quant <tq4|fp16>     KV cache quantization mode (default: tq4)\n"
      << "  --kv-blendq <spec>        Mixed-precision KV & indexer protection: off|idx-f16|mtp-f16|edges|early|balanced|attn:<list> (default: off)\n"
      << "  --mtp-depth <0..4>        Built-in MTP draft depth for single-slot (default: 3; 0 disables)\n"
      << "  --mtp-batch-depth <-1..3> Batched MTP draft depth (-1=auto, 0..3 explicit override)\n"
      << "  --mtp-draft-vocab <path|off> Optional hot-vocab d2t LUT (.safetensors I32[V_d] or raw u32/i32[V_d], V_d % 128 == 0)\n"
      << "  --dflash-draft <dir|off>  Optional 5-layer pure-SWA DFlash-2 drafter dir (config.json + model.safetensors)\n"
      << "  --dflash-block <auto|2..16> Optional DFlash-2 draft block size override or adaptive mode (default: 0 = config.json block_size)\n"
      << "  --dflash-max-batch <0..64>  Max concurrent slots for batched DFlash-2 (default: 0 = single-slot only)\n"
      << "  --dflash-batch-block <2..8> Verify block size W for multi-slot DFlash-2 (default: 5 = 4 drafts/slot)\n"
      << "  --dflash-tree-nodes <auto|0|2..32> Optional DFlash-2 CandidateSelector branching tree budget (default: 0 = linear chain; auto = hardware-aware adaptive pruning)\n"
      << "  --dflash-tree-sigma <0.1..10> Softens DFlash-2 tree coupled-Gumbel edges (default: 1.0; >1 = wider tree)\n"
      << "  --dflash-tree-min-prob <0..1> Optional marginal path probability floor for DFlash-2 tree pruning (default: 0.0 = roofline auto)\n"
      << "  --mtp-conf-stop <0..1>    Solo MTP confidence early-stop threshold after depth>=1 (default: 0.0 off)\n"
      << "  --mtp-override <path|off> Optional blk.N MTP weight override safetensors (blk_mtp_override_v1, 0 ms overhead)\n"
      << "  --mtp-lora <path|off>     Optional blk.N MTP LoRA adapter dir or GGUF sidecar\n"
      << "  --lm-head-shortlist <auto|1b2b|2b|off>  2-bit split bit-plane lm_head shortlist mode (default: auto)\n"
      << "  --lm-head-shortlist-k <N> Shortlist stage-2 exact-gather candidate count (default: 1024)\n"
      << "  --warm-mtp-tokens <N>     Max trailing prompt tokens warmed into MTP KV (default: 32)\n"
      << "  --no-warm-mtp             Skip warming MTP KV cache on prompt prefill\n"
      << "  --solospec-adapter <path|off>  Path to SoloSpec LoRA adapter dir or GGUF sidecar\n"
      << "  --solospec-litetree <path>     Optional path to SoloSpec LiteTree head safetensors (alias: --mtp-litetree)\n"
      << "  --solospec-block <2..16>       SoloSpec draft block width (default: 0 = adapter config)\n"
      << "  --solospec-verify <2..16>      SoloSpec verify tree/chain width (default: 0 = adapter config)\n"
      << "  --solospec-max-batch <1..64>   Max concurrent decode lanes using SoloSpec (default: 32)\n"
      << "  --solospec-spine-cap <N>       Tree depth cap 0..15 (0=unbounded; alias: --tree-spine-depth)\n"
      << "  --solospec-chain               Force linear chain verification\n"
      << "  --solospec-tree                Force best-first tree verification\n"
      << "  --ink-prompt-reuse             Verify matched prompt spans before neural drafting (default: on)\n"
      << "  --no-ink-prompt-reuse          Disable prompt-span speculative reuse\n"
      << "  --no-ngram-map-k               Disable rolling session & cross-session CPU n-gram drafting\n"
      << "  --sam / --no-sam               Enable/disable online per-slot Suffix Automaton (SAM) drafting (default: on)\n"
      << "  --global-sam                   Enable owner-scoped cross-session Global SAM drafting (default: off)\n"
      << "  --solospec-adaptive-b4         Measure plain decode, adapt width, retire losing drafts\n"
      << "  --min-slot-tps <float>         Minimum per-caller decode tok/s floor (default: 10.0; 0=off)\n"
      << "  --read-floor-tps <float>       Writer tok/s floor protected during interleaved reads (default: follows --min-slot-tps; 0=off)\n"
      << "  --warm-reads <turns|arrival|shortest>  Prefill scheduling order across waiting callers (default: turns)\n"
      << "  --prefill-layer-groups <1..64> Layer-group yield slices per prefill chunk (default: 8 = 5 blocks/slice on 40L Nano)\n"
      << "  --thinking-answer-room <N>     Reserve min(N, max_tokens/2) tokens after [/THINK] so answers finish (default: 0=off)\n"
      << "  --max-active-decode <N>        Hard cap on concurrent active slots (default: 0 = dynamic via --min-slot-tps)\n"
      << "  --elastic-kv              Demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-kv           Eagerly allocate full --ctx KV cache up front\n"
      << "  --prompt <text>           Run greedy generation on prompt text\n"
      << "  --tokens <id,id,...>      Run greedy generation on exact token IDs\n"
      << "  --max-tokens <N>          Max tokens to generate (default: 8192)\n"
      << "  --dump-logits <K>         Print top-K logits after prefill for parity verification\n"
      << "  --bench                   Run pp128/pp512/pp2048/pp5120/pp32k + tg128 + multi-slot benchmark\n"
      << "  --serve                   Start OpenAI-compatible HTTP server\n"
      << "  --self-test               Run deterministic #66777 accounting, SoloSpec, and CLI self-tests\n"
      << "  --host <ip>               Server listen IP (default: 127.0.0.1)\n"
      << "  --port <port>             Server listen port (default: 8145)\n"
      << "  --alias <name>            Served model alias (default: mistral5-nano)\n"
      << "  --version                 Say which commit this is, and stop\n"
      << "  -h, --help                Show this message\n";
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_f64(std::string_view s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtod(tmp.c_str(), &end);
  return end != nullptr && *end == '\0' && std::isfinite(out);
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
  err.clear();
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
      opts.model_path = std::string(need_val(arg));
    } else if (arg == "--vision-model") {
      opts.vision_model_path = std::string(need_val(arg));
    } else if (arg == "--vision-max-tokens") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 4096) {
        err = "invalid --vision-max-tokens (expected 64..4096)";
        return false;
      }
      opts.vision_max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--hsaco" || arg == "--cubin") {
      opts.hsaco_path = std::string(need_val(arg));
    } else if (arg == "--host") {
      opts.host = std::string(need_val(arg));
    } else if (arg == "--port") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(n);
    } else if (arg == "--alias") {
      opts.alias = std::string(need_val(arg));
    } else if (arg == "--ctx") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 64 || n > 1048576) { err = "invalid --ctx"; return false; }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--max-batch") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 8192) { err = "invalid --max-batch"; return false; }
      opts.max_batch = static_cast<int32_t>(n);
      opts.max_batch_set = true;
    } else if (arg == "--prefill-chunk") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 16 || n > 8192) { err = "invalid --prefill-chunk"; return false; }
      opts.prefill_chunk = static_cast<int32_t>(n);
      opts.prefill_chunk_set = true;
    } else if (arg == "--slots") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 64) { err = "invalid --slots (1..64)"; return false; }
      opts.slots = static_cast<int32_t>(n);
    } else if (arg == "--slot-idle-ttl-s") {
      if (!kps::keel::parse_slot_idle_ttl(need_val(arg), opts.slot_idle_ttl_s)) { err = "invalid --slot-idle-ttl-s (seconds, 0 or never)"; return false; }
    } else if (arg == "--slot-idle-default-s") {
      if (!kps::keel::parse_slot_idle_default(need_val(arg), opts.slot_idle_default_s)) { err = "invalid --slot-idle-default-s (seconds, 1 or more)"; return false; }
    } else if (arg == "--min-free-ram-mib") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 1048576) { err = "invalid --min-free-ram-mib"; return false; }
      opts.min_free_ram_mib = static_cast<int32_t>(n);
    } else if (arg == "--device") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --device"; return false; }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--kv-quant") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!parse_kv_quant(v, opts.kv_quant)) {
        err = "invalid --kv-quant (expected tq4|fp16): " + std::string(v);
        return false;
      }
      opts.kv_quant_set = true;
    } else if (arg == "--kv-blendq") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      bool dummy_idx = false;
      std::vector<uint8_t> dummy_hi;
      if (!kps::keel::NemoChonkAqlEngine::parse_kv_blendq_spec(v, -1, dummy_idx, dummy_hi, err)) {
        return false;
      }
      opts.kv_blendq = std::string(v);
    } else if (arg == "--mtp-depth") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 4) { err = "invalid --mtp-depth (0..4)"; return false; }
      opts.mtp_depth = static_cast<int32_t>(n);
    } else if (arg == "--mtp-batch-depth") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < -1 || n > 3) { err = "invalid --mtp-batch-depth (-1..3)"; return false; }
      opts.mtp_batch_depth = static_cast<int32_t>(n);
    } else if (arg == "--mtp-draft-vocab") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.mtp_draft_vocab_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--dflash-draft") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.dflash_draft_dir = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--dflash-block") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v == "auto") {
        opts.dflash_block_auto = true;
        opts.dflash_block_size = 0;
      } else {
        int64_t n = 0;
        if (!parse_i64(v, n) || n < 2 || n > kps::keel::NemoChonkAqlEngine::kMaxVerifyW) {
          err = "invalid --dflash-block (expected auto or 2..16)";
          return false;
        }
        opts.dflash_block_auto = false;
        opts.dflash_block_size = static_cast<int32_t>(n);
      }
    } else if (arg == "--dflash-max-batch") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 64) {
        err = "invalid --dflash-max-batch (expected 0..64)";
        return false;
      }
      opts.dflash_max_batch = static_cast<int32_t>(n);
    } else if (arg == "--dflash-batch-block") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 2 || n > kps::keel::NemoChonkAqlEngine::kMaxBatchedVerifyW) {
        err = "invalid --dflash-batch-block (expected 2.." +
              std::to_string(kps::keel::NemoChonkAqlEngine::kMaxBatchedVerifyW) + ")";
        return false;
      }
      opts.dflash_batch_block = static_cast<int32_t>(n);
    } else if (arg == "--dflash-tree-nodes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v == "auto") {
        opts.dflash_tree_nodes = CliOptions::kDFlashTreeNodesAuto;
      } else {
        int64_t n = 0;
        if (!parse_i64(v, n) || n < 0 || n == 1 ||
            n > kps::keel::NemoChonkAqlEngine::kMaxTreeNodes) {
          err = "invalid --dflash-tree-nodes (expected auto, 0, or 2..32)";
          return false;
        }
        opts.dflash_tree_nodes = static_cast<int32_t>(n);
      }
    } else if (arg == "--dflash-tree-sigma") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || !(f >= 0.1 && f <= 10.0)) {
        err = "invalid --dflash-tree-sigma (expected 0.1..10.0)";
        return false;
      }
      opts.dflash_tree_sigma = f;
    } else if (arg == "--dflash-tree-min-prob") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || !(f >= 0.0 && f < 1.0)) {
        err = "invalid --dflash-tree-min-prob (expected 0.0 <= p < 1.0)";
        return false;
      }
      opts.dflash_tree_min_prob = f;
    } else if (arg == "--mtp-conf-stop") {
      double f = 0.0;
      if (!parse_f64(need_val(arg), f) || f < 0.0 || f > 1.0) {
        err = "invalid --mtp-conf-stop (0.0..1.0)";
        return false;
      }
      opts.mtp_conf_stop = f;
    } else if (arg == "--warm-mtp-tokens") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 4096) { err = "invalid --warm-mtp-tokens"; return false; }
      opts.warm_mtp_max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--no-warm-mtp") {
      opts.warm_mtp = false;
    } else if (arg == "--mtp-override") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.mtp_override_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--mtp-lora") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.mtp_lora_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--lm-head-shortlist") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (v == "auto") {
        opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Auto;
      } else if (v == "1b2b") {
        opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::OneTwoBit;
      } else if (v == "2b") {
        opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::TwoBit;
      } else if (v == "off") {
        opts.lm_head_shortlist_mode = kps::keel::MuseLmHeadShortlistMode::Off;
      } else {
        err = "invalid --lm-head-shortlist (auto|1b2b|2b|off)";
        return false;
      }
    } else if (arg == "--lm-head-shortlist-k") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 32 || n > 16384) {
        err = "invalid --lm-head-shortlist-k (32..16384)";
        return false;
      }
      opts.lm_head_shortlist_k = static_cast<int32_t>(n);
    } else if (arg == "--solospec-adapter") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.solospec_adapter_path = (v == "off") ? std::string() : std::string(v);
    } else if (arg == "--solospec-litetree" || arg == "--mtp-litetree") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.solospec_litetree_path = std::string(v);
    } else if (arg == "--solospec-spine-cap" || arg == "--tree-spine-depth") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 15) {
        err = "invalid --solospec-spine-cap (0..15)";
        return false;
      }
      opts.solospec_spine_cap = static_cast<int32_t>(n);
    } else if (arg == "--solospec-block") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 2 || n > 16) {
        err = "invalid --solospec-block (expected 2..16): " + std::string(v);
        return false;
      }
      opts.solospec_block = static_cast<int32_t>(n);
    } else if (arg == "--solospec-verify") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 2 || n > 16) {
        err = "invalid --solospec-verify (expected 2..16): " + std::string(v);
        return false;
      }
      opts.solospec_verify = static_cast<int32_t>(n);
    } else if (arg == "--solospec-max-batch") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 64) {
        err = "invalid --solospec-max-batch (expected 1..64): " + std::string(v);
        return false;
      }
      opts.solospec_max_batch = static_cast<int32_t>(n);
    } else if (arg == "--solospec-chain") {
      opts.solospec_tree_override = 0;
    } else if (arg == "--solospec-tree") {
      opts.solospec_tree_override = 1;
    } else if (arg == "--ink-prompt-reuse") {
      opts.ink_prompt_reuse = true;
    } else if (arg == "--no-ink-prompt-reuse") {
      opts.ink_prompt_reuse = false;
    } else if (arg == "--no-ngram-map-k") {
      opts.ngram_map_k = false;
    } else if (arg == "--sam") {
      opts.sam_enabled = true;
    } else if (arg == "--no-sam") {
      opts.sam_enabled = false;
    } else if (arg == "--global-sam") {
      opts.global_sam = true;
    } else if (arg == "--solospec-adaptive-b4") {
      opts.adaptive_b4 = true;
    } else if (arg == "--min-slot-tps") {
      double d = 0.0;
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!parse_f64(v, d) || d < 0.0 || d > 10000.0) {
        err = "invalid --min-slot-tps (expected >= 0): " + std::string(v);
        return false;
      }
      opts.min_slot_tps = d;
    } else if (arg == "--read-floor-tps") {
      double d = 0.0;
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!parse_f64(v, d) || d < -1.0 || d > 10000.0) {
        err = "invalid --read-floor-tps (expected >= 0, or -1 for auto): " + std::string(v);
        return false;
      }
      opts.read_floor_tps = d;
    } else if (arg == "--warm-reads") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!kps::serve::parse_read_order(v, opts.warm_read_order)) {
        err = "invalid --warm-reads (expected turns, arrival, or shortest): " + std::string(v);
        return false;
      }
    } else if (arg == "--warm-reads-by-arrival") {
      opts.warm_read_order = kps::serve::ReadOrder::arrival;
    } else if (arg == "--prefill-layer-groups") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 64) {
        err = "invalid --prefill-layer-groups (expected 1..64): " + std::string(v);
        return false;
      }
      opts.prefill_layer_groups = static_cast<int32_t>(n);
    } else if (arg == "--thinking-answer-room") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 65536) {
        err = "invalid --thinking-answer-room (expected 0..65536): " + std::string(v);
        return false;
      }
      opts.thinking_answer_room = static_cast<int32_t>(n);
    } else if (arg == "--max-active-decode") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 64) {
        err = "invalid --max-active-decode (expected 0..64): " + std::string(v);
        return false;
      }
      opts.max_active_decode = static_cast<int32_t>(n);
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
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 65536) { err = "invalid --max-tokens"; return false; }
      opts.max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--dump-logits") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 100) { err = "invalid --dump-logits"; return false; }
      opts.dump_logits = static_cast<int32_t>(n);
    } else if (arg == "--bench") {
      opts.bench = true;
    } else if (arg == "--serve") {
      opts.serve = true;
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
    } else if (arg == "--self-test") {
      opts.self_test = true;
    } else if (kps::serve::try_parse_biweave_cli_arg(
                   argc, argv, i, opts.biweave, /*handle_vision_max_tokens=*/false, err)) {
      if (!err.empty()) return false;
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
    if (!err.empty()) return false;
  }
  opts.biweave.vision_max_tokens = opts.vision_max_tokens;
  if (!kps::serve::validate_biweave_cli_options(opts.biweave, err)) return false;
  if (opts.biweave.has_vision_paths() && !user_set_grounded_vis) opts.grounded_vision_facts = true;
  if (opts.biweave.has_audio_paths() && !user_set_grounded_aud) opts.grounded_audio_facts = true;
  if (!opts.kv_quant_set) {
    if (const char* kq = std::getenv("ANNUL_KV_QUANT"); kq && *kq) {
      if (!parse_kv_quant(kq, opts.kv_quant)) {
        err = "invalid ANNUL_KV_QUANT (expected tq4|fp16): " + std::string(kq);
        return false;
      }
    }
  }
  if (!opts.self_test && opts.model_path.empty()) {
    err = "--model is required";
    return false;
  }
  // The prefill width is settled against the engine's own bite after init(), by the one rule in
  // prefill_width.hpp -- not here, where max_batch has not yet been read on this host.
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

std::string trim_ws(std::string_view sv) {
  while (!sv.empty() && kps::serve::native_json_wire::space(sv.front())) sv.remove_prefix(1);
  while (!sv.empty() && kps::serve::native_json_wire::space(sv.back())) sv.remove_suffix(1);
  return std::string(sv);
}

bool parse_json_bool(std::string_view raw, const char* name) {
  if (raw == "true") return true;
  if (raw == "false") return false;
  throw std::runtime_error(std::string("invalid boolean ") + name);
}

int64_t unix_now_s() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

size_t host_mem_available_bytes() {
  const uint64_t avail = kps::serve::read_host_mem_available_bytes();
  return avail > 0 ? static_cast<size_t>(avail) : std::numeric_limits<size_t>::max();
}

bool is_oom_error(std::string_view err) {
  auto has = [&](std::string_view s) { return err.find(s) != std::string_view::npos; };
  return has("ENOMEM") || has("Out of memory") || has("out of memory") ||
         has("Cannot allocate") || has("alloc") || has("backing") ||
         has("ENOSPC") || has("KFD") || has("mmap") ||
         has("newBufferWithLength") || has("returned nil") || has("maxBufferLength");
}

using kps::serve::ToolChoiceMode;

struct SamplingParams {
  int32_t max_tokens{8192};
  double temperature{1.0};
  double top_p{1.0};
  double min_p{0.005};
  int32_t top_k{0};
  uint64_t seed{0};
  bool seeded{false};
  bool stream{false};
  bool include_usage{false};
  std::string reasoning_effort{"high"};
  bool thinking_disabled{false};
  bool starts_in_think{false};
  int32_t thinking_answer_room{-1};  // -1 = use server --thinking-answer-room; 0 = off; >0 = reserved post-[/THINK] tokens
  ToolChoiceMode tool_choice{ToolChoiceMode::Auto};
  std::string forced_tool_name;
  std::vector<std::string> offered_tool_names;
  std::vector<std::string> stop;
  std::string scope_key;    // whose call it is; what is kept of it meets only calls of the same owner. Empty: the shared one
  bool cache_prompt{true};  // false: nothing kept is read for it, and nothing of it is kept
  int32_t cache_ttl_s{0};   // how long what is kept of it may stay idle; 0: as long as the serve allows

  bool tool_name_trie_active() const noexcept {
    return tool_choice != ToolChoiceMode::None && !offered_tool_names.empty();
  }
  bool needs_tool_enforcement() const noexcept {
    return tool_choice != ToolChoiceMode::Auto || !offered_tool_names.empty();
  }
};

struct SparseProbEntry {
  int32_t id{0};
  double p{0.0};
};

// Single source of truth for filtered, normalized sampling probabilities (reused by
// sample_logits_host and exact lossless speculative rejection sampling).
inline void build_filtered_probs(
    const SamplingParams& sp,
    std::span<const float> logits,
    std::vector<SparseProbEntry>& out_probs,
    int32_t& out_best_idx) {
  out_probs.clear();
  const int32_t V = static_cast<int32_t>(logits.size());
  if (V <= 0) {
    out_best_idx = 0;
    return;
  }
  int32_t best_idx = 0;
  double max_l = static_cast<double>(logits[0]);
  for (int32_t i = 1; i < V; ++i) {
    const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
    if (li > max_l) {
      max_l = li;
      best_idx = i;
    }
  }
  out_best_idx = best_idx;
  if (sp.temperature <= 0.0 || sp.min_p >= 1.0 || !std::isfinite(max_l)) {
    out_probs.push_back(SparseProbEntry{best_idx, 1.0});
    return;
  }
  const double inv_t = 1.0 / sp.temperature;
  std::vector<int32_t> cand;
  if (sp.min_p > 0.0) {
    const double logit_floor = max_l + sp.temperature * std::log(sp.min_p) - 1e-6;
    for (int32_t i = 0; i < V; ++i) {
      const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
      if (std::isfinite(li) && li >= logit_floor && std::exp((li - max_l) * inv_t) >= sp.min_p) {
        cand.push_back(i);
      }
    }
    if (cand.empty()) {
      out_probs.push_back(SparseProbEntry{best_idx, 1.0});
      return;
    }
  } else {
    cand.reserve(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
      if (std::isfinite(logits[static_cast<size_t>(i)])) cand.push_back(i);
    }
    if (cand.empty()) {
      out_probs.push_back(SparseProbEntry{best_idx, 1.0});
      return;
    }
  }
  auto cmp_desc = [&](int32_t a, int32_t b) {
    return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
  };
  if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < cand.size()) {
    std::partial_sort(cand.begin(), cand.begin() + sp.top_k, cand.end(), cmp_desc);
    cand.resize(static_cast<size_t>(sp.top_k));
  } else if (sp.top_p > 0.0 && sp.top_p < 1.0 && cand.size() > 1) {
    std::sort(cand.begin(), cand.end(), cmp_desc);
  }
  if (cand.size() == 1) {
    out_probs.push_back(SparseProbEntry{cand[0], 1.0});
    return;
  }
  out_probs.resize(cand.size());
  double sum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) {
    const double p = std::exp((static_cast<double>(logits[static_cast<size_t>(cand[i])]) - max_l) * inv_t);
    out_probs[i] = SparseProbEntry{cand[i], p};
    sum += p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    out_probs.assign(1, SparseProbEntry{best_idx, 1.0});
    return;
  }
  size_t keep = cand.size();
  if (sp.top_p > 0.0 && sp.top_p < 1.0) {
    double cum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += out_probs[i].p / sum;
      if (cum >= sp.top_p) {
        keep = i + 1;
        break;
      }
    }
    out_probs.resize(keep);
    sum = 0.0;
    for (const auto& e : out_probs) sum += e.p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    out_probs.assign(1, SparseProbEntry{best_idx, 1.0});
    return;
  }
  const double inv_sum = 1.0 / sum;
  for (auto& e : out_probs) e.p *= inv_sum;
}

// Strict float32 superset min_p logit delta: rounds downward via nextafterf(-inf)
// so GPU extraction never drops a boundary token even at extreme temperatures.
inline float compute_safe_minp_delta(double temp, double min_p) noexcept {
  const double d = temp * std::log(min_p) - 1e-4;
  const float f = static_cast<float>(d);
  if (!std::isfinite(f)) return f;
  return std::nextafterf(f, -std::numeric_limits<float>::infinity());
}

// Builds exact same filtered probs from GPU-extracted sparse min_p candidates (falls back to full row on overflow).
inline void remap_sparse_probs_d2t(
    std::vector<SparseProbEntry>& probs,
    int32_t& best_idx,
    const std::vector<int32_t>& d2t) {
  auto map_one = [&](int32_t raw_id) -> int32_t {
    if (raw_id < 0 || static_cast<size_t>(raw_id) >= d2t.size()) return d2t[0];
    return d2t[static_cast<size_t>(raw_id)];
  };
  best_idx = map_one(best_idx);
  for (auto& e : probs) e.id = map_one(e.id);
}

inline void build_filtered_probs_from_candidates(
    const SamplingParams& sp,
    std::span<const int32_t> ids,
    std::span<const float> logits,
    int32_t vocab_size,
    std::vector<SparseProbEntry>& out_probs,
    int32_t& out_best_idx) {
  out_probs.clear();
  out_best_idx = 0;
  const size_t n = std::min(ids.size(), logits.size());
  if (n == 0) {
    out_probs.push_back(SparseProbEntry{0, 1.0});
    return;
  }
  double max_l = -std::numeric_limits<double>::infinity();
  int32_t best_id = ids[0];
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] < 0 || ids[i] >= vocab_size || !std::isfinite(logits[i])) continue;
    const double v = static_cast<double>(logits[i]);
    if (v > max_l) {
      max_l = v;
      best_id = ids[i];
    }
  }
  out_best_idx = best_id;
  if (sp.temperature <= 0.0 || !std::isfinite(max_l)) {
    out_probs.push_back(SparseProbEntry{best_id, 1.0});
    return;
  }
  const double inv_t = 1.0 / sp.temperature;
  const bool use_minp = (sp.min_p > 0.0 && sp.min_p < 1.0);
  const double logit_floor = use_minp ? (max_l + sp.temperature * std::log(sp.min_p) - 1e-6)
                                      : -std::numeric_limits<double>::infinity();
  std::vector<size_t> order;
  order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] < 0 || ids[i] >= vocab_size || !std::isfinite(logits[i])) continue;
    const double v = static_cast<double>(logits[i]);
    if (use_minp && (v < logit_floor || std::exp((v - max_l) * inv_t) < sp.min_p)) continue;
    order.push_back(i);
  }
  if (order.empty()) {
    out_probs.push_back(SparseProbEntry{best_id, 1.0});
    return;
  }
  auto cmp_desc = [&](size_t a, size_t b) { return logits[a] > logits[b]; };
  if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < order.size()) {
    std::partial_sort(order.begin(), order.begin() + sp.top_k, order.end(), cmp_desc);
    order.resize(static_cast<size_t>(sp.top_k));
  } else if (sp.top_p > 0.0 && sp.top_p < 1.0 && order.size() > 1) {
    std::sort(order.begin(), order.end(), cmp_desc);
  }
  out_probs.resize(order.size());
  double sum = 0.0;
  for (size_t i = 0; i < order.size(); ++i) {
    const size_t oi = order[i];
    const double p = std::exp((static_cast<double>(logits[oi]) - max_l) * inv_t);
    out_probs[i] = SparseProbEntry{ids[oi], p};
    sum += p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    out_probs.assign(1, SparseProbEntry{best_id, 1.0});
    return;
  }
  if (sp.top_p > 0.0 && sp.top_p < 1.0) {
    double cum = 0.0;
    size_t keep = order.size();
    for (size_t i = 0; i < order.size(); ++i) {
      cum += out_probs[i].p / sum;
      if (cum >= sp.top_p) {
        keep = i + 1;
        break;
      }
    }
    out_probs.resize(keep);
    sum = 0.0;
    for (const auto& e : out_probs) sum += e.p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    out_probs.assign(1, SparseProbEntry{best_id, 1.0});
    return;
  }
  const double inv_sum = 1.0 / sum;
  for (auto& e : out_probs) e.p *= inv_sum;
}

inline void build_filtered_probs_from_minp(
    const SamplingParams& sp,
    const kps::keel::NemoChonkAqlEngine::MinpRowData& row,
    int32_t vocab_size,
    std::vector<SparseProbEntry>& out_probs,
    int32_t& out_best_idx,
    const std::vector<int32_t>* d2t = nullptr) {
  if (row.overflow != 0 && row.raw_full_row != nullptr) {
    const int32_t eff_v = (row.vocab_size > 0) ? row.vocab_size : vocab_size;
    build_filtered_probs(sp, std::span<const float>(row.raw_full_row, static_cast<size_t>(eff_v)),
                         out_probs, out_best_idx);
    if (row.is_draft_vocab && d2t != nullptr && !d2t->empty()) {
      remap_sparse_probs_d2t(out_probs, out_best_idx, *d2t);
    }
    return;
  }
  out_probs.clear();
  out_best_idx = row.best_id;
  do {
    const double max_l = static_cast<double>(row.max_logit);
    if (sp.temperature <= 0.0 || sp.min_p >= 1.0 || !std::isfinite(max_l) || row.count <= 0) {
      out_probs.push_back(SparseProbEntry{row.best_id, 1.0});
      break;
    }
    const double inv_t = 1.0 / sp.temperature;
    const double logit_floor = max_l + sp.temperature * std::log(sp.min_p) - 1e-6;
    std::vector<SparseProbEntry> cand;
    cand.reserve(static_cast<size_t>(row.count));
    std::vector<float> cand_logits;
    cand_logits.reserve(static_cast<size_t>(row.count));
    for (int32_t i = 0; i < row.count; ++i) {
      const double li = static_cast<double>(row.logits[static_cast<size_t>(i)]);
      if (std::isfinite(li) && li >= logit_floor && std::exp((li - max_l) * inv_t) >= sp.min_p) {
        cand.push_back(SparseProbEntry{row.ids[static_cast<size_t>(i)], 0.0});
        cand_logits.push_back(row.logits[static_cast<size_t>(i)]);
      }
    }
    if (cand.empty()) {
      out_probs.push_back(SparseProbEntry{row.best_id, 1.0});
      break;
    }
    std::vector<size_t> order(cand.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    auto cmp_desc = [&](size_t a, size_t b) { return cand_logits[a] > cand_logits[b]; };
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < order.size()) {
      std::partial_sort(order.begin(), order.begin() + sp.top_k, order.end(), cmp_desc);
      order.resize(static_cast<size_t>(sp.top_k));
    } else if (sp.top_p > 0.0 && sp.top_p < 1.0 && order.size() > 1) {
      std::sort(order.begin(), order.end(), cmp_desc);
    }
    if (order.size() == 1) {
      out_probs.push_back(SparseProbEntry{cand[order[0]].id, 1.0});
      break;
    }
    out_probs.resize(order.size());
    double sum = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
      const size_t oi = order[i];
      const double p = std::exp((static_cast<double>(cand_logits[oi]) - max_l) * inv_t);
      out_probs[i] = SparseProbEntry{cand[oi].id, p};
      sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
      out_probs.assign(1, SparseProbEntry{row.best_id, 1.0});
      break;
    }
    if (sp.top_p > 0.0 && sp.top_p < 1.0) {
      double cum = 0.0;
      size_t keep = order.size();
      for (size_t i = 0; i < order.size(); ++i) {
        cum += out_probs[i].p / sum;
        if (cum >= sp.top_p) {
          keep = i + 1;
          break;
        }
      }
      out_probs.resize(keep);
      sum = 0.0;
      for (const auto& e : out_probs) sum += e.p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
      out_probs.assign(1, SparseProbEntry{row.best_id, 1.0});
      break;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& e : out_probs) e.p *= inv_sum;
  } while (false);
  if (row.is_draft_vocab && d2t != nullptr && !d2t->empty()) {
    remap_sparse_probs_d2t(out_probs, out_best_idx, *d2t);
  }
}

inline int32_t sample_from_sparse_probs(
    const std::vector<SparseProbEntry>& probs, int32_t best_idx, std::mt19937_64& rng) {
  if (probs.empty()) return best_idx;
  if (probs.size() == 1) return probs[0].id;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  for (const auto& e : probs) {
    r -= e.p;
    if (r <= 0.0) return e.id;
  }
  return probs.back().id;
}

// Exact lossless Coupled Gumbel-Max sampling over a filtered sparse target distribution
// (0.0000 KLD vs plain sampling from `probs`, coupled via shared keyed Gumbel field G).
inline int32_t sample_coupled_gumbel_from_sparse_probs(
    const std::vector<SparseProbEntry>& probs,
    int32_t best_idx,
    uint64_t gumbel_seed,
    int32_t next_pos) noexcept {
  if (probs.empty()) return best_idx;
  if (probs.size() == 1u) return probs[0].id;
  double best_z = -std::numeric_limits<double>::infinity();
  int32_t best_id = probs[0].id;
  bool have = false;
  for (const auto& e : probs) {
    if (!(e.p > 0.0) || !std::isfinite(e.p)) continue;
    const double z = std::log(e.p) +
                     kps::keel::muse_tree::muse_keyed_gumbel_noise_f64(gumbel_seed, next_pos, e.id);
    if (!have || z > best_z || (z == best_z && e.id < best_id)) {
      best_z = z;
      best_id = e.id;
      have = true;
    }
  }
  return have ? best_id : best_idx;
}

// Mathematically lossless speculative rejection sampling (Leviathan/Chen 2023):
// accepts x ~ q with min(1, p(x)/q(x)), otherwise resamples from norm(max(0, p - q)).
inline bool spec_verify_probs_exact(
    const SamplingParams& sp,
    const std::vector<SparseProbEntry>& p_probs,
    int32_t best_idx,
    int32_t draft_tok,
    const std::vector<SparseProbEntry>& q_probs,
    std::mt19937_64& rng,
    int32_t& out_tok,
    std::vector<SparseProbEntry>& scratch_diff) {
  if (sp.temperature <= 0.0 || sp.min_p >= 1.0) {
    out_tok = best_idx;
    return draft_tok == best_idx;
  }
  auto lookup_prob = [](const std::vector<SparseProbEntry>& vec, int32_t id) -> double {
    for (const auto& e : vec) {
      if (e.id == id) return e.p;
    }
    return 0.0;
  };
  const double p_x = lookup_prob(p_probs, draft_tok);
  const double q_x = lookup_prob(q_probs, draft_tok);
  if (q_x <= 0.0) {
    if (p_x > 0.0) {
      out_tok = draft_tok;
      return true;
    }
  } else if (p_x >= q_x) {
    out_tok = draft_tok;
    return true;
  } else if (p_x > 0.0) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (u(rng) * q_x < p_x) {
      out_tok = draft_tok;
      return true;
    }
  }
  scratch_diff.clear();
  scratch_diff.reserve(p_probs.size());
  double diff_sum = 0.0;
  if (p_probs.size() * q_probs.size() > 1024u) {
    std::vector<SparseProbEntry> q_sorted = q_probs;
    std::sort(q_sorted.begin(), q_sorted.end(),
              [](const SparseProbEntry& a, const SparseProbEntry& b) { return a.id < b.id; });
    for (const auto& pe : p_probs) {
      auto it = std::lower_bound(q_sorted.begin(), q_sorted.end(), pe.id,
                                 [](const SparseProbEntry& a, int32_t id) { return a.id < id; });
      const double qv = (it != q_sorted.end() && it->id == pe.id) ? it->p : 0.0;
      const double rv = pe.p - qv;
      if (rv > 0.0) {
        scratch_diff.push_back(SparseProbEntry{pe.id, rv});
        diff_sum += rv;
      }
    }
  } else {
    for (const auto& pe : p_probs) {
      const double rv = pe.p - lookup_prob(q_probs, pe.id);
      if (rv > 0.0) {
        scratch_diff.push_back(SparseProbEntry{pe.id, rv});
        diff_sum += rv;
      }
    }
  }
  if (diff_sum <= 0.0 || scratch_diff.empty()) {
    out_tok = sample_from_sparse_probs(p_probs, best_idx, rng);
    return false;
  }
  const double inv_sum = 1.0 / diff_sum;
  for (auto& e : scratch_diff) e.p *= inv_sum;
  out_tok = sample_from_sparse_probs(scratch_diff, best_idx, rng);
  return false;
}

inline bool spec_verify_step_exact(
    const SamplingParams& sp,
    std::span<const float> target_logits,
    int32_t draft_tok,
    const std::vector<SparseProbEntry>& q_probs,
    std::mt19937_64& rng,
    int32_t& out_tok,
    std::vector<SparseProbEntry>& scratch_p,
    std::vector<SparseProbEntry>& scratch_diff) {
  int32_t best_idx = 0;
  build_filtered_probs(sp, target_logits, scratch_p, best_idx);
  return spec_verify_probs_exact(sp, scratch_p, best_idx, draft_tok, q_probs, rng, out_tok, scratch_diff);
}

int32_t sample_logits_host(const std::vector<float>& logits, const SamplingParams& sp, std::mt19937_64& rng) {
  std::vector<SparseProbEntry> probs;
  int32_t best_idx = 0;
  build_filtered_probs(sp, logits, probs, best_idx);
  return sample_from_sparse_probs(probs, best_idx, rng);
}

struct BiweaveMediaSpan {
  bool is_audio{false};
  int32_t token_count{0};
};

struct BiweaveMistralMediaPayload {
  std::vector<kps::keel::biweave_vision::PreprocessedBiweaveClip> clips;
  std::vector<std::vector<float>> audio_chunks;
  std::vector<BiweaveMediaSpan> spans;

  [[nodiscard]] bool empty() const noexcept { return clips.empty() && audio_chunks.empty(); }
  void clear() noexcept {
    clips.clear();
    audio_chunks.clear();
    spans.clear();
  }
};

// Fixed-point untrusted delimiter sanitizer for NemoChonk Biweave multimodal prompts:
// prevents untrusted user text from forging media placeholder tokens or Biweave tags.
[[nodiscard]] inline std::string sanitize_nemochonk_biweave_text(std::string_view input) {
  static constexpr std::string_view kForbidden[] = {
      "[IMG]",         "[IMG_BREAK]", "[IMG_END]",
      "[AUDIO]",       "[BEGIN_AUDIO]",
      "<|boi|>",       "<|eoi|>",     "<|boa|>",   "<|eoa|>",
      "<|image|>",     "<|video|>",   "<|audio|>",
      "<|audio_start|>", "<|audio_end|>",
  };
  std::string cur(input);
  for (int pass = 0; pass < 8; ++pass) {
    bool changed = false;
    for (const auto tok : kForbidden) {
      size_t pos = 0;
      while ((pos = cur.find(tok, pos)) != std::string::npos) {
        cur.erase(pos, tok.size());
        changed = true;
      }
    }
    if (!changed) break;
  }
  return cur;
}

// Clean-room renderer matching Mistral 5 Nano's GGUF chat_template.
bool render_mistral5_request(
    std::string_view json_body,
    int32_t default_max_tokens,
    kps::serve::RenderedPrompt& out_prompt,
    SamplingParams& out_sp,
    std::string& out_err,
    bool vision_enabled = false,
    int32_t vision_max_tokens = 1024,
    std::vector<kps::keel::pixtral_vision::PreprocessedPixtralImage>* out_images = nullptr,
    bool biweave_vision_enabled = false,
    bool biweave_audio_enabled = false,
    BiweaveMistralMediaPayload* out_biweave = nullptr,
    bool grounded_vision_facts = false,
    bool grounded_audio_facts = false,
    const kps::keel::biweave::BiweaveModalityBank* biweave_bank = nullptr) {
  namespace jw = kps::serve::native_json_wire;
  out_prompt.clear();
  out_sp = SamplingParams{};
  out_sp.max_tokens = default_max_tokens;
  if (out_images) out_images->clear();
  if (out_biweave) out_biweave->clear();
  try {
    auto root = jw::object(json_body);
    if (auto it = root.find("max_tokens"); it != root.end() && it->second != "null") {
      out_sp.max_tokens = static_cast<int32_t>(std::min<uint64_t>(1048576ull, jw::unsigned_integer(it->second, "max_tokens")));
    } else if (auto it2 = root.find("max_completion_tokens"); it2 != root.end() && it2->second != "null") {
      out_sp.max_tokens = static_cast<int32_t>(std::min<uint64_t>(1048576ull, jw::unsigned_integer(it2->second, "max_completion_tokens")));
    }
    if (auto it = root.find("temperature"); it != root.end() && it->second != "null") {
      out_sp.temperature = std::max(0.0, jw::number(it->second, "temperature"));
    }
    if (auto it = root.find("top_p"); it != root.end() && it->second != "null") {
      out_sp.top_p = std::clamp(jw::number(it->second, "top_p"), 0.0, 1.0);
    }
    if (auto it = root.find("min_p"); it != root.end() && it->second != "null") {
      const double mp = jw::number(it->second, "min_p");
      if (mp < 0.0 || mp > 1.0) throw std::runtime_error("min_p must be in [0, 1]");
      out_sp.min_p = mp;
    }
    if (auto it = root.find("top_k"); it != root.end() && it->second != "null") {
      out_sp.top_k = static_cast<int32_t>(jw::unsigned_integer(it->second, "top_k"));
    }
    if (auto it = root.find("seed"); it != root.end() && it->second != "null") {
      out_sp.seed = jw::unsigned_integer(it->second, "seed");
      out_sp.seeded = true;
    }
    if (auto it = root.find("stream"); it != root.end() && it->second != "null") {
      out_sp.stream = parse_json_bool(it->second, "stream");
    }
    if (auto it = root.find("cache_prompt"); it != root.end() && it->second != "null") {
      out_sp.cache_prompt = parse_json_bool(it->second, "cache_prompt");
    }
    if (auto it = root.find("cache_ttl_s"); it != root.end() && it->second != "null") {
      int64_t seconds = 0;
      const char* end = it->second.data() + it->second.size();
      const auto read = std::from_chars(it->second.data(), end, seconds);
      if (read.ec != std::errc{} || read.ptr != end || seconds < 1) {
        throw std::runtime_error("cache_ttl_s must be a whole number of seconds, 1 or more");
      }
      out_sp.cache_ttl_s = static_cast<int32_t>(std::min<int64_t>(seconds, std::numeric_limits<int32_t>::max()));
    }
    if (auto it = root.find("scope_key"); it != root.end() && it->second != "null") {
      if (!it->second.starts_with('"')) throw std::runtime_error("scope_key must be a string");
      out_sp.scope_key = jw::string(it->second);
    }
    if (auto it = root.find("stream_options"); it != root.end() && it->second != "null") {
      auto so = jw::object(it->second);
      if (auto u = so.find("include_usage"); u != so.end() && u->second != "null") {
        out_sp.include_usage = parse_json_bool(u->second, "include_usage");
      }
    }
    if (auto it = root.find("stop"); it != root.end() && it->second != "null") {
      if (it->second.front() == '"') {
        std::string s = jw::string(it->second);
        if (!s.empty()) out_sp.stop.push_back(std::move(s));
      } else if (it->second.front() == '[') {
        for (auto sv : jw::array(it->second)) {
          std::string s = jw::string(sv);
          if (!s.empty()) out_sp.stop.push_back(std::move(s));
        }
      }
    }

    // Reasoning effort & thinking switches (root or chat_template_kwargs)
    auto normalize_effort = [](std::string eff) -> std::string {
      if (eff == "medium") eff = "high";
      if (eff == "none" || eff == "off" || eff == "minimal") eff = "low";
      if (eff != "low" && eff != "high" && eff != "max") {
        throw std::runtime_error("reasoning_effort must be low, high, or max");
      }
      return eff;
    };
    bool explicit_effort = false;
    if (auto it = root.find("reasoning_effort"); it != root.end() && it->second != "null") {
      out_sp.reasoning_effort = normalize_effort(jw::string(it->second));
      explicit_effort = true;
    }
    if (!explicit_effort) {
      if (auto ct = root.find("chat_template_kwargs"); ct != root.end() && ct->second != "null") {
        auto cto = jw::object(ct->second);
        if (auto re = cto.find("reasoning_effort"); re != cto.end() && re->second != "null") {
          out_sp.reasoning_effort = normalize_effort(jw::string(re->second));
          explicit_effort = true;
        } else if (auto et = cto.find("enable_thinking"); et != cto.end() && et->second != "null") {
          if (!parse_json_bool(et->second, "enable_thinking")) {
            out_sp.reasoning_effort = "low";
            out_sp.thinking_disabled = true;
            explicit_effort = true;
          }
        }
      }
    }
    if (!explicit_effort) {
      if (auto it = root.find("enable_thinking"); it != root.end() && it->second != "null") {
        if (!parse_json_bool(it->second, "enable_thinking")) {
          out_sp.reasoning_effort = "low";
          out_sp.thinking_disabled = true;
        }
      } else if (auto th = root.find("thinking"); th != root.end() && th->second != "null") {
        auto tho = jw::object(th->second);
        if (auto tt = tho.find("type"); tt != tho.end() && tt->second != "null") {
          if (jw::string(tt->second) == "disabled") {
            out_sp.reasoning_effort = "low";
            out_sp.thinking_disabled = true;
          }
        }
      }
    }
    auto parse_answer_room_field = [](std::string_view raw) -> int32_t {
      int64_t n = 0;
      const char* end = raw.data() + raw.size();
      const auto rd = std::from_chars(raw.data(), end, n);
      if (rd.ec != std::errc{} || rd.ptr != end || n < 0 || n > 65536) {
        throw std::runtime_error("thinking_answer_room must be an integer in 0..65536");
      }
      return static_cast<int32_t>(n);
    };
    if (auto it = root.find("thinking_answer_room"); it != root.end() && it->second != "null") {
      out_sp.thinking_answer_room = parse_answer_room_field(it->second);
    } else if (auto ct = root.find("chat_template_kwargs"); ct != root.end() && ct->second != "null") {
      auto cto = jw::object(ct->second);
      if (auto tr = cto.find("thinking_answer_room"); tr != cto.end() && tr->second != "null") {
        out_sp.thinking_answer_room = parse_answer_room_field(tr->second);
      }
    }

    // Parse and validate OpenAI tool_choice
    if (auto tcit = root.find("tool_choice"); tcit != root.end() && tcit->second != "null") {
      if (tcit->second.empty()) {
        throw std::runtime_error("invalid tool_choice");
      } else if (tcit->second.front() == '"') {
        const std::string mode = jw::string(tcit->second);
        if (mode == "auto") {
          out_sp.tool_choice = ToolChoiceMode::Auto;
        } else if (mode == "none") {
          out_sp.tool_choice = ToolChoiceMode::None;
        } else if (mode == "required") {
          out_sp.tool_choice = ToolChoiceMode::Required;
        } else {
          throw std::runtime_error("tool_choice must be auto, none, required, or a named function object");
        }
      } else if (tcit->second.front() == '{') {
        auto tcobj = jw::object(tcit->second);
        if (auto ty = tcobj.find("type"); ty != tcobj.end() && ty->second != "null") {
          if (jw::string(ty->second) != "function") {
            throw std::runtime_error("tool_choice.type must be 'function'");
          }
        }
        auto fn_it = tcobj.find("function");
        if (fn_it == tcobj.end() || fn_it->second == "null" || fn_it->second.empty() ||
            fn_it->second.front() != '{') {
          throw std::runtime_error("tool_choice object missing function object");
        }
        auto fno = jw::object(fn_it->second);
        auto nm = fno.find("name");
        if (nm == fno.end() || nm->second == "null" || nm->second.empty() || nm->second.front() != '"') {
          throw std::runtime_error("tool_choice object missing function.name");
        }
        std::string fname = jw::string(nm->second);
        if (fname.empty()) {
          throw std::runtime_error("tool_choice function.name must be non-empty");
        }
        out_sp.tool_choice = ToolChoiceMode::Named;
        out_sp.forced_tool_name = std::move(fname);
      } else {
        throw std::runtime_error("tool_choice must be auto, none, required, or a named function object");
      }
    }

    // Optional JSON schema in response_format
    std::string json_schema_raw;
    if (auto rf = root.find("response_format"); rf != root.end() && rf->second != "null") {
      auto rfo = jw::object(rf->second);
      if (auto js = rfo.find("json_schema"); js != rfo.end() && js->second != "null") {
        auto jso = jw::object(js->second);
        if (auto sc = jso.find("schema"); sc != jso.end() && sc->second != "null") {
          json_schema_raw = trim_ws(sc->second);
        } else {
          json_schema_raw = trim_ws(js->second);
        }
      }
    }

    // Build [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS] block once
    kps::serve::RenderedPrompt tools_block;
    std::vector<std::string> tool_names;
    bool had_tools_field = false;
    if (auto tit = root.find("tools"); tit != root.end() && tit->second != "null") {
      auto tarr = jw::array(tit->second);
      if (!tarr.empty()) {
        had_tools_field = true;
        std::string entries;
        for (size_t i = 0; i < tarr.size(); ++i) {
          auto tobj = jw::object(tarr[i]);
          auto fn_it = tobj.find("function");
          if (fn_it == tobj.end() || fn_it->second == "null") continue;
          auto fn = jw::object(fn_it->second);
          std::string name = (fn.count("name") && fn["name"] != "null") ? jw::string(fn["name"]) : "";
          if (name.empty()) continue;
          std::string desc = (fn.count("description") && fn["description"] != "null")
                                 ? jw::string(fn["description"])
                                 : "";
          std::string params = (fn.count("parameters") && fn["parameters"] != "null")
                                   ? trim_ws(fn["parameters"])
                                   : "{}";
          if (!entries.empty()) entries += ", ";
          entries += "{\"type\": \"function\", \"function\": {\"name\": \"" + json_escape(name) +
                     "\", \"description\": \"" + json_escape(desc) +
                     "\", \"parameters\": " + params + "}}";
          tool_names.push_back(std::move(name));
        }
        if (!entries.empty() && out_sp.tool_choice != ToolChoiceMode::None) {
          tools_block.tmpl("[AVAILABLE_TOOLS][").content(entries).tmpl("][/AVAILABLE_TOOLS]");
        }
      }
    }
    if (out_sp.tool_choice == ToolChoiceMode::Required && tool_names.empty()) {
      throw std::runtime_error("tool_choice 'required' requires non-empty tools");
    }
    if (out_sp.tool_choice == ToolChoiceMode::Named) {
      if (tool_names.empty()) {
        throw std::runtime_error("named tool_choice requires non-empty tools");
      }
      if (std::find(tool_names.begin(), tool_names.end(), out_sp.forced_tool_name) == tool_names.end()) {
        throw std::runtime_error("tool_choice function.name not found in tools: " + out_sp.forced_tool_name);
      }
    }
    if (out_sp.tool_choice != ToolChoiceMode::None) {
      for (const auto& name : tool_names) {
        if (std::find(out_sp.offered_tool_names.begin(), out_sp.offered_tool_names.end(), name) ==
            out_sp.offered_tool_names.end()) {
          out_sp.offered_tool_names.push_back(name);
        }
      }
    }
    kps::serve::RenderedPrompt tool_choice_sys;
    if (out_sp.tool_choice == ToolChoiceMode::None && had_tools_field) {
      tool_choice_sys.tmpl("[SYSTEM_PROMPT]Do not call any tools; reply directly to the user.[/SYSTEM_PROMPT]");
    } else if (out_sp.tool_choice == ToolChoiceMode::Required) {
      tool_choice_sys.tmpl("[SYSTEM_PROMPT]You MUST call at least one of the available tools in your response.[/SYSTEM_PROMPT]");
    } else if (out_sp.tool_choice == ToolChoiceMode::Named) {
      tool_choice_sys.tmpl("[SYSTEM_PROMPT]You MUST call the tool \"").content(out_sp.forced_tool_name);
      tool_choice_sys.tmpl("\" in your response.[/SYSTEM_PROMPT]");
    }

    kps::serve::RenderedPrompt settings_block;
    settings_block.tmpl("[MODEL_SETTINGS]{");
    if (!json_schema_raw.empty()) {
      settings_block.tmpl("\"json_schema\": ").content(json_schema_raw).tmpl(", ");
    }
    settings_block.tmpl("\"reasoning_effort\": \"" + out_sp.reasoning_effort + "\"}[/MODEL_SETTINGS]");

    // An open turn the caller hands over to be continued (`prefix`) carries its thinking marks in its
    // text; everywhere else a mark in the text is text.
    auto continued = [](kps::serve::RenderedPrompt& out, std::string_view s) {
      constexpr std::string_view kMarks[] = {"[THINK]", "[/THINK]"};
      while (!s.empty()) {
        const size_t at = std::min(s.find(kMarks[0]), s.find(kMarks[1]));
        out.content(s.substr(0, at));
        if (at == std::string_view::npos) break;
        const std::string_view mark = s.substr(at).starts_with(kMarks[0]) ? kMarks[0] : kMarks[1];
        out.tmpl(mark);
        s.remove_prefix(at + mark.size());
      }
    };

    auto extract_content = [&](std::string_view raw, const std::string& role, bool& had_text,
                               bool prefix = false) -> kps::serve::RenderedPrompt {
      kps::serve::RenderedPrompt out;
      if (raw.empty() || raw == "null") return out;
      std::string sep = had_text ? "\n\n" : "";
      if (raw.front() == '"') {
        std::string s = jw::string(raw);
        if (!s.empty()) {
          out.tmpl(sep);
          if (prefix && role == "assistant") {
            continued(out, s);
          } else {
            out.content(s);
          }
          had_text = true;
        }
        return out;
      }
      if (raw.front() == '[') {
        for (auto part_raw : jw::array(raw)) {
          auto p = jw::object(part_raw);
          std::string ptype = p.count("type") ? jw::string(p["type"]) : "text";
          if (ptype == "text" && p.count("text") && p["text"] != "null") {
            std::string t = jw::string(p["text"]);
            if (!t.empty()) {
              if ((biweave_vision_enabled || biweave_audio_enabled) &&
                  (role == "user" || role == "tool")) {
                t = sanitize_nemochonk_biweave_text(t);
              }
              if (!t.empty()) {
                out.tmpl(sep).content(t);
                sep.clear();
                had_text = true;
              }
            }
          } else if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
            if (role != "user" && role != "tool") {
              throw std::runtime_error("Unsupported content for " + role);
            }
            const bool use_pixtral = (vision_enabled && out_images != nullptr);
            const bool use_biweave_vis =
                (!use_pixtral && biweave_vision_enabled && out_biweave != nullptr);
            if (!use_pixtral && !use_biweave_vis) {
              throw std::runtime_error("vision model is not loaded on this server");
            }
            std::string url;
            if (auto it = p.find("image_url"); it != p.end() && it->second != "null") {
              if (!it->second.empty() && it->second.front() == '"') {
                url = jw::string(it->second);
              } else if (!it->second.empty() && it->second.front() == '{') {
                auto uobj = jw::object(it->second);
                if (auto uit = uobj.find("url"); uit != uobj.end() && uit->second != "null") {
                  url = jw::string(uit->second);
                }
              }
            } else if (auto uit = p.find("url"); uit != p.end() && uit->second != "null") {
              url = jw::string(uit->second);
            }
            std::vector<uint8_t> raw_bytes;
            std::string derr;
            if (!kps::keel::pixtral_vision::parse_pixtral_data_uri(url, raw_bytes, derr)) {
              throw std::runtime_error(derr);
            }
            kps::keel::gemma4::ImageBuffer img;
            if (!kps::keel::muse_vision::decode_image_bytes_muse(raw_bytes, img, derr)) {
              throw std::runtime_error("failed to decode image: " + derr);
            }
            if (use_pixtral) {
              const auto vcfg = kps::keel::pixtral_vision::PixtralVisionConfig::DefaultNemoChonkNano();
              auto pre = kps::keel::pixtral_vision::preprocess_pixtral_image(img, vcfg, vision_max_tokens);
              const std::string markers =
                  kps::keel::pixtral_vision::build_pixtral_image_token_markers(pre.merged_h, pre.merged_w);
              out_images->push_back(std::move(pre));
              out.tmpl(sep).tmpl(markers);
            } else {
              const auto vcfg = kps::keel::biweave_vision::BiweaveQwen4VisionConfig::ForNemoChonkNano();
              const int64_t max_px =
                  static_cast<int64_t>(std::max<int32_t>(1, vision_max_tokens)) *
                  static_cast<int64_t>(vcfg.spatial_unit_px()) *
                  static_cast<int64_t>(vcfg.spatial_unit_px());
              auto clip = kps::keel::biweave_vision::preprocess_biweave_image(img, vcfg, max_px);
              if (grounded_vision_facts) {
                const uint32_t idx1 = static_cast<uint32_t>(out_biweave->clips.size() + 1u);
                const std::array<uint8_t, 32> zero_sha{};
                const auto vfacts = kps::serve::tetractys::VisualGeometryDeterminist::analyze(
                    img, clip, idx1, idx1, zero_sha, vcfg.patch_size,
                    static_cast<uint32_t>(std::max<int32_t>(64, vision_max_tokens)));
                out.tmpl(sep).content(
                    kps::serve::tetractys::VisualGeometryDeterminist::format_grounded_header(vfacts) + "\n");
                sep.clear();
              }
              std::string markers;
              markers.reserve(static_cast<size_t>(clip.num_merged_tokens) * 5u + 10u);
              for (int32_t k = 0; k < clip.num_merged_tokens; ++k) markers += "[IMG]";
              markers += "[IMG_END]";
              out_biweave->spans.push_back(BiweaveMediaSpan{false, clip.num_merged_tokens});
              out_biweave->clips.push_back(std::move(clip));
              out.tmpl(sep).tmpl(markers);
            }
            sep.clear();
            had_text = false;
          } else if (ptype == "input_audio" || ptype == "audio") {
            if (role != "user" && role != "tool") {
              throw std::runtime_error("Unsupported content for " + role);
            }
            if (!biweave_audio_enabled || out_biweave == nullptr) {
              throw std::runtime_error("Biweave audio model is not loaded on this server");
            }
            std::string b64_data;
            if (auto it = p.find("input_audio"); it != p.end() && it->second != "null") {
              auto aobj = jw::object(it->second);
              if (auto dit = aobj.find("data"); dit != aobj.end() && dit->second != "null") {
                b64_data = jw::string(dit->second);
              }
            } else if (auto dit = p.find("data"); dit != p.end() && dit->second != "null") {
              b64_data = jw::string(dit->second);
            }
            if (b64_data.empty()) {
              throw std::runtime_error("input_audio requires non-empty base64 data");
            }
            std::vector<uint8_t> wav_bytes;
            std::string derr;
            if (!kps::keel::gemma4::decode_base64(b64_data, wav_bytes, derr)) {
              throw std::runtime_error("failed to decode input_audio base64: " + derr);
            }
            kps::keel::gemma4::AudioBuffer wav{};
            int wav_status = 400;
            if (!kps::keel::gemma4::decode_wav(wav_bytes, wav, wav_status, derr)) {
              throw std::runtime_error("failed to decode input_audio WAV: " + derr);
            }
            const std::vector<float> pcm_16k =
                (wav.sample_rate == kps::keel::gemma4::kAudioSampleRate)
                    ? std::move(wav.mono_f32)
                    : kps::keel::gemma4::detail::resample_lanczos3(
                          wav.mono_f32, wav.sample_rate, kps::keel::gemma4::kAudioSampleRate);
            const auto chunks = kps::keel::biweave_vision::rechunk_biweave_audio_pcm_8s(
                pcm_16k, /*start_ms=*/0, /*chunk_seconds=*/8.0);
            if (chunks.empty()) {
              throw std::runtime_error("input_audio produced zero audio tokens");
            }
            const uint32_t total_ch = static_cast<uint32_t>(chunks.size());
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
              const auto& ch = chunks[ci];
              if (grounded_audio_facts) {
                const auto sha = kps::keel::gemma4::compute_pcm_f32_content_sha256(
                    ch.mono_f32, kps::keel::gemma4::kAudioSampleRate);
                kps::keel::ast::AstTagResult ast_res;
                const kps::keel::ast::AstTagResult* ast_ptr = nullptr;
                if (biweave_bank != nullptr && biweave_bank->has_ast_tagger()) {
                  bool pure_speech_only = true;
                  std::string ast_err;
                  if (biweave_bank->tag_audio_pcm_cached(
                          ch.mono_f32, kps::keel::gemma4::kAudioSampleRate, sha,
                          ast_res, pure_speech_only, ast_err)) {
                    ast_ptr = &ast_res;
                  }
                }
                const auto afacts = kps::serve::tetractys::AcousticProsodyDeterminist::analyze(
                    ch.mono_f32, static_cast<int32_t>(kps::keel::gemma4::kAudioSampleRate),
                    ch.num_audio_tokens, sha, ast_ptr);
                out.tmpl(sep).content(
                    kps::serve::tetractys::AcousticProsodyDeterminist::format_grounded_audio_header(
                        static_cast<uint32_t>(ci + 1u), total_ch, ch.start_ms, ch.end_ms, afacts) +
                    "\n");
                sep.clear();
              }
              std::string markers = "[BEGIN_AUDIO]";
              markers.reserve(13u + static_cast<size_t>(ch.num_audio_tokens) * 7u);
              for (int32_t k = 0; k < ch.num_audio_tokens; ++k) markers += "[AUDIO]";
              out_biweave->spans.push_back(BiweaveMediaSpan{true, ch.num_audio_tokens});
              out_biweave->audio_chunks.push_back(ch.mono_f32);
              out.tmpl(sep).tmpl(markers);
              sep.clear();
            }
            had_text = false;
          } else if (ptype == "thinking" && role == "assistant" && p.count("thinking") && p["thinking"] != "null") {
            out.tmpl("[THINK]").content(jw::string(p["thinking"]));
            bool closed = true;
            if (auto cit = p.find("closed"); cit != p.end() && cit->second != "null") {
              closed = parse_json_bool(cit->second, "closed");
            }
            if (closed) out.tmpl("[/THINK]");
            sep.clear();
            had_text = false;
          }
        }
      }
      return out;
    };

    auto mit = root.find("messages");
    if (mit == root.end()) throw std::runtime_error("missing messages field");
    struct ParsedMsg {
      std::string role;
      std::string_view content_raw;
      std::string reasoning_content;
      std::string tool_call_id;
      bool prefix{false};
      std::vector<std::tuple<std::string, std::string, std::string>> tool_calls;  // id, name, args_json
    };
    std::vector<ParsedMsg> msgs;
    for (auto mview : jw::array(mit->second)) {
      auto mobj = jw::object(mview);
      ParsedMsg pm{};
      pm.role = mobj.count("role") ? jw::string(mobj["role"]) : "";
      if (auto cit = mobj.find("content"); cit != mobj.end()) pm.content_raw = cit->second;
      if (auto rit = mobj.find("reasoning_content"); rit != mobj.end() && rit->second != "null") {
        pm.reasoning_content = jw::string(rit->second);
      }
      if (auto tid = mobj.find("tool_call_id"); tid != mobj.end() && tid->second != "null") {
        pm.tool_call_id = jw::string(tid->second);
      }
      if (auto pf = mobj.find("prefix"); pf != mobj.end() && pf->second != "null") {
        pm.prefix = parse_json_bool(pf->second, "prefix");
      }
      if (auto tc = mobj.find("tool_calls"); tc != mobj.end() && tc->second != "null") {
        for (auto tcv : jw::array(tc->second)) {
          auto tco = jw::object(tcv);
          std::string id = (tco.count("id") && tco["id"] != "null") ? jw::string(tco["id"]) : "";
          std::string fn_name, fn_args = "{}";
          if (auto fn_it = tco.find("function"); fn_it != tco.end() && fn_it->second != "null") {
            auto fno = jw::object(fn_it->second);
            if (fno.count("name")) fn_name = jw::string(fno["name"]);
            if (fno.count("arguments") && fno["arguments"] != "null") {
              fn_args = (fno["arguments"].front() == '"')
                            ? jw::string(fno["arguments"])
                            : trim_ws(fno["arguments"]);
            }
          }
          pm.tool_calls.emplace_back(std::move(id), std::move(fn_name), std::move(fn_args));
        }
      }
      msgs.push_back(std::move(pm));
    }

    bool first_user = true;
    bool had_text = false;
    size_t last_assistant_start = std::string::npos;
    out_sp.starts_in_think = false;
    std::vector<std::tuple<std::string, std::string, std::string>> pending_calls;
    std::vector<std::pair<std::string, kps::serve::RenderedPrompt>> pending_results;  // tool_call_id, content

    for (size_t i = 0; i < msgs.size(); ++i) {
      const auto& m = msgs[i];
      const bool first = (i == 0) || (msgs[i - 1].role != m.role);
      const bool last = (i + 1 == msgs.size()) || (msgs[i + 1].role != m.role);
      if (first || m.role == "system" || m.role == "developer") had_text = false;
      if (m.role == "system" || m.role == "developer") {
        out_prompt.tmpl("[SYSTEM_PROMPT]").append(extract_content(m.content_raw, m.role, had_text));
        out_prompt.tmpl("[/SYSTEM_PROMPT]");
      } else if (m.role == "user") {
        if (first_user) {
          first_user = false;
          out_prompt.append(tool_choice_sys).append(tools_block).append(settings_block);
        }
        if (first) out_prompt.tmpl("[INST]");
        out_prompt.append(extract_content(m.content_raw, m.role, had_text));
        if (last) out_prompt.tmpl("[/INST]");
      } else if (m.role == "assistant") {
        if (first) last_assistant_start = out_prompt.size();
        if (!m.reasoning_content.empty()) {
          out_prompt.tmpl("[THINK]").content(m.reasoning_content).tmpl("[/THINK]");
          had_text = false;
        }
        out_prompt.append(extract_content(m.content_raw, m.role, had_text, m.prefix));
        if (first) pending_calls.clear();
        for (const auto& c : m.tool_calls) pending_calls.push_back(c);
        if (last) {
          for (const auto& [cid, cname, cargs] : pending_calls) {
            out_prompt.tmpl("[TOOL_CALLS]").content(cname).tmpl("[ARGS]").content(cargs.empty() ? "{}" : cargs);
          }
          if (!m.prefix) out_prompt.tmpl("</s>");
        }
      } else if (m.role == "tool") {
        bool local_text = false;
        pending_results.emplace_back(m.tool_call_id, extract_content(m.content_raw, m.role, local_text));
        if (last) {
          std::vector<std::string> matched_ids;
          for (const auto& [cid, cname, cargs] : pending_calls) {
            (void)cname;
            (void)cargs;
            if (cid.empty()) continue;
            matched_ids.push_back(cid);
            for (const auto& [rid, rtxt] : pending_results) {
              if (rid == cid) out_prompt.tmpl("[TOOL_RESULTS]").append(rtxt).tmpl("[/TOOL_RESULTS]");
            }
          }
          for (const auto& [rid, rtxt] : pending_results) {
            const bool matched = !rid.empty() &&
                                 std::find(matched_ids.begin(), matched_ids.end(), rid) != matched_ids.end();
            if (!matched) out_prompt.tmpl("[TOOL_RESULTS]").append(rtxt).tmpl("[/TOOL_RESULTS]");
          }
          pending_results.clear();
          pending_calls.clear();
        }
      } else {
        throw std::runtime_error("unsupported message role: " + m.role);
      }
    }
    if (!msgs.empty() && msgs.back().role == "assistant" && msgs.back().prefix &&
        last_assistant_start != std::string::npos && last_assistant_start <= out_prompt.size()) {
      const size_t open_pos = out_prompt.rfind_tmpl("[THINK]", last_assistant_start);
      if (open_pos != std::string::npos) {
        const size_t close_pos = out_prompt.rfind_tmpl("[/THINK]", last_assistant_start);
        const size_t tc_pos = out_prompt.rfind_tmpl("[TOOL_CALLS]", last_assistant_start);
        const bool closed_after = (close_pos != std::string::npos && close_pos > open_pos);
        const bool tc_after = (tc_pos != std::string::npos && tc_pos > open_pos);
        if (!closed_after && !tc_after) {
          out_sp.starts_in_think = true;
        }
      }
    }
    return true;
  } catch (const std::exception& ex) {
    out_err = ex.what();
    return false;
  }
}

struct ParsedToolCall {
  int32_t index{0};
  std::string id;
  std::string name;
  std::string arguments;
};

struct ParseDelta {
  std::string content;
  std::string reasoning;
  struct TcDelta {
    int32_t index{0};
    std::string id;
    std::string name;
    std::string arguments;
    bool is_start{false};
  };
  std::vector<TcDelta> tool_deltas;
  bool hit_stop{false};
};

// Incremental stateful wire parser for Mistral 5 Nano markers:
//   [THINK]...[/THINK]  -> reasoning_content
//   [TOOL_CALLS]<name>[ARGS]<json>  -> tool_calls
class NanoStreamParser {
 public:
  explicit NanoStreamParser(std::vector<std::string> stop_strings, std::string call_id_prefix)
      : stops_(std::move(stop_strings)), id_prefix_(std::move(call_id_prefix)) {}

  ParseDelta feed(std::string_view chunk) {
    buf_.append(chunk);
    return drain(false);
  }

  ParseDelta finish() {
    return drain(true);
  }

  bool saw_tool_call() const noexcept { return !calls_.empty(); }
  bool is_in_think() const noexcept { return state_ == State::InThink; }
  void set_initial_in_think(bool v) noexcept { state_ = v ? State::InThink : State::Normal; }
  const std::string& full_content() const noexcept { return full_content_; }
  const std::string& full_reasoning() const noexcept { return full_reasoning_; }
  const std::vector<ParsedToolCall>& tool_calls() const noexcept { return calls_; }

 private:
  static constexpr std::string_view kThinkOpen = "[THINK]";
  static constexpr std::string_view kThinkClose = "[/THINK]";
  static constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
  static constexpr std::string_view kArgs = "[ARGS]";

  static size_t longest_prefix_suffix(std::string_view s, std::string_view marker) {
    const size_t max_len = std::min(s.size(), marker.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
      if (s.compare(s.size() - len, len, marker.data(), len) == 0) return len;
    }
    return 0;
  }

  size_t holdback_for(std::string_view s, std::initializer_list<std::string_view> markers) const {
    size_t hold = 0;
    for (auto mk : markers) hold = std::max(hold, longest_prefix_suffix(s, mk));
    for (const auto& st : stops_) {
      if (st.size() > 1) hold = std::max(hold, longest_prefix_suffix(s, st));
    }
    return hold;
  }

  size_t earliest_stop(std::string_view s) const {
    size_t best = std::string_view::npos;
    for (const auto& st : stops_) {
      if (st.empty()) continue;
      size_t p = s.find(st);
      if (p != std::string_view::npos && p < best) best = p;
    }
    return best;
  }

  void emit_content(std::string_view s, ParseDelta& d) {
    if (s.empty()) return;
    d.content.append(s);
    full_content_.append(s);
  }
  void emit_reasoning(std::string_view s, ParseDelta& d) {
    if (s.empty()) return;
    d.reasoning.append(s);
    full_reasoning_.append(s);
  }
  void emit_tc_args(std::string_view s, ParseDelta& d) {
    if (s.empty() || calls_.empty()) return;
    auto& c = calls_.back();
    c.arguments.append(s);
    ParseDelta::TcDelta td{};
    td.index = c.index;
    td.arguments.assign(s);
    d.tool_deltas.push_back(std::move(td));
  }

  ParseDelta drain(bool eof) {
    ParseDelta d{};
    while (!buf_.empty() && !stopped_) {
      std::string_view view(buf_);
      const size_t stop_at = earliest_stop(view);
      if (state_ == State::Normal) {
        const size_t t_open = view.find(kThinkOpen);
        const size_t tc_open = view.find(kToolCalls);
        size_t next_mk = std::min(t_open, tc_open);
        if (stop_at < next_mk) {
          emit_content(view.substr(0, stop_at), d);
          buf_.clear();
          d.hit_stop = true;
          stopped_ = true;
          break;
        }
        if (next_mk != std::string_view::npos) {
          emit_content(view.substr(0, next_mk), d);
          if (next_mk == t_open) {
            buf_.erase(0, next_mk + kThinkOpen.size());
            state_ = State::InThink;
          } else {
            buf_.erase(0, next_mk + kToolCalls.size());
            state_ = State::InToolName;
          }
          continue;
        }
        if (eof) {
          emit_content(view, d);
          buf_.clear();
          break;
        }
        const size_t valid_utf8 = kps::serve::native_json_wire::utf8_complete_prefix(view);
        const size_t hold = std::max(buf_.size() - valid_utf8, holdback_for(view, {kThinkOpen, kToolCalls}));
        const size_t emit_n = (buf_.size() > hold) ? (buf_.size() - hold) : 0;
        if (emit_n == 0) break;
        emit_content(view.substr(0, emit_n), d);
        buf_.erase(0, emit_n);
      } else if (state_ == State::InThink) {
        const size_t t_close = view.find(kThinkClose);
        if (stop_at < t_close) {
          emit_reasoning(view.substr(0, stop_at), d);
          buf_.clear();
          d.hit_stop = true;
          stopped_ = true;
          break;
        }
        if (t_close != std::string_view::npos) {
          emit_reasoning(view.substr(0, t_close), d);
          buf_.erase(0, t_close + kThinkClose.size());
          state_ = State::Normal;
          continue;
        }
        if (eof) {
          emit_reasoning(view, d);
          buf_.clear();
          break;
        }
        const size_t valid_utf8 = kps::serve::native_json_wire::utf8_complete_prefix(view);
        const size_t hold = std::max(buf_.size() - valid_utf8, holdback_for(view, {kThinkClose}));
        const size_t emit_n = (buf_.size() > hold) ? (buf_.size() - hold) : 0;
        if (emit_n == 0) break;
        emit_reasoning(view.substr(0, emit_n), d);
        buf_.erase(0, emit_n);
      } else if (state_ == State::InToolName) {
        const size_t args_pos = view.find(kArgs);
        if (args_pos != std::string_view::npos) {
          std::string name = trim_ws(view.substr(0, args_pos));
          const int32_t idx = static_cast<int32_t>(calls_.size());
          ParsedToolCall call{idx, id_prefix_ + "_" + std::to_string(idx), std::move(name), ""};
          ParseDelta::TcDelta td{};
          td.index = call.index;
          td.id = call.id;
          td.name = call.name;
          td.is_start = true;
          calls_.push_back(std::move(call));
          d.tool_deltas.push_back(std::move(td));
          buf_.erase(0, args_pos + kArgs.size());
          state_ = State::InToolArgs;
          continue;
        }
        if (eof) {
          // Incomplete tool call without [ARGS]: emit verbatim rather than dropping text
          emit_content(std::string(kToolCalls) + buf_, d);
          buf_.clear();
          state_ = State::Normal;
        }
        break;
      } else {  // InToolArgs
        const size_t tc_next = view.find(kToolCalls);
        if (stop_at < tc_next) {
          emit_tc_args(view.substr(0, stop_at), d);
          buf_.clear();
          d.hit_stop = true;
          stopped_ = true;
          break;
        }
        if (tc_next != std::string_view::npos) {
          emit_tc_args(view.substr(0, tc_next), d);
          buf_.erase(0, tc_next + kToolCalls.size());
          state_ = State::InToolName;
          continue;
        }
        if (eof) {
          emit_tc_args(view, d);
          buf_.clear();
          break;
        }
        const size_t valid_utf8 = kps::serve::native_json_wire::utf8_complete_prefix(view);
        const size_t hold = std::max(buf_.size() - valid_utf8, holdback_for(view, {kToolCalls}));
        const size_t emit_n = (buf_.size() > hold) ? (buf_.size() - hold) : 0;
        if (emit_n == 0) break;
        emit_tc_args(view.substr(0, emit_n), d);
        buf_.erase(0, emit_n);
      }
    }
    return d;
  }

  enum class State { Normal, InThink, InToolName, InToolArgs };
  State state_{State::Normal};
  bool stopped_{false};
  std::vector<std::string> stops_;
  std::string id_prefix_;
  std::string buf_;
  std::string full_content_;
  std::string full_reasoning_;
  std::vector<ParsedToolCall> calls_;
};

std::string build_sse_chunk(
    const std::string& req_id,
    int64_t created,
    const std::string& model,
    const std::string& delta_json,
    const char* finish_reason,
    const std::string* usage_json = nullptr,
    const std::string* timings_json = nullptr) {
  std::ostringstream oss;
  oss << "data: {\"id\":\"" << json_escape(req_id)
      << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
      << ",\"model\":\"" << json_escape(model)
      << "\",\"choices\":[{\"index\":0,\"delta\":" << delta_json
      << ",\"finish_reason\":";
  if (finish_reason) {
    oss << "\"" << finish_reason << "\"";
  } else {
    oss << "null";
  }
  oss << "}]";
  if (usage_json) oss << ",\"usage\":" << *usage_json;
  if (timings_json) oss << ",\"timings\":" << *timings_json;
  oss << "}\n\n";
  return oss.str();
}

std::string build_usage_json(
    size_t prompt_toks,
    size_t cached_toks,
    size_t comp_toks,
    size_t reasoning_toks) {
  const size_t clamped_reasoning = std::min(reasoning_toks, comp_toks);
  std::ostringstream oss;
  oss << "{\"prompt_tokens\":" << prompt_toks
      << ",\"completion_tokens\":" << comp_toks
      << ",\"total_tokens\":" << (prompt_toks + comp_toks)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_toks << "}"
      << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << clamped_reasoning << "}}";
  return oss.str();
}

std::string build_timings_json(
    size_t prompt_toks,
    size_t cached_toks,
    size_t comp_toks,
    double prompt_ms,
    double predicted_ms,
    bool spec_active = false,
    uint64_t draft_proposed = 0,
    uint64_t draft_accepted = 0,
    uint64_t reuse_proposed = 0,
    uint64_t reuse_accepted = 0,
    uint64_t decode_steps = 0,
    double draft_ms = 0.0,
    double verify_ms = 0.0) {
  const size_t prompt_n = (prompt_toks >= cached_toks) ? (prompt_toks - cached_toks) : 0;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(3)
      << "{\"prompt_n\":" << prompt_n
      << ",\"cache_n\":" << cached_toks
      << ",\"predicted_n\":" << comp_toks
      << ",\"prompt_ms\":" << prompt_ms
      << ",\"predicted_ms\":" << predicted_ms;
  if (spec_active || draft_proposed > 0 || reuse_proposed > 0) {
    oss << ",\"draft_proposed\":" << draft_proposed
        << ",\"draft_accepted\":" << draft_accepted
        << ",\"reuse_proposed\":" << reuse_proposed
        << ",\"reuse_accepted\":" << reuse_accepted;
  }
  if (decode_steps > 0) {
    oss << ",\"decode_steps\":" << decode_steps
        << ",\"draft_ms\":" << draft_ms
        << ",\"verify_ms\":" << verify_ms;
  }
  oss << "}";
  return oss.str();
}

inline void classify_reasoning_token(
    int32_t tid,
    int32_t think_open_id,
    int32_t think_close_id,
    bool was_in_think,
    bool now_in_think,
    bool& io_in_think,
    size_t& io_reasoning_tokens) noexcept {
  if ((think_open_id >= 0 && tid == think_open_id) || (!was_in_think && now_in_think)) {
    io_in_think = true;
    ++io_reasoning_tokens;
  } else if ((think_close_id >= 0 && tid == think_close_id) || (was_in_think && !now_in_think)) {
    // Stray [/THINK] outside [THINK] is emitted to content, not reasoning.
    if (was_in_think) ++io_reasoning_tokens;
    io_in_think = false;
  } else if (was_in_think || io_in_think) {
    ++io_reasoning_tokens;
  }
}

struct NanoRequest {
  uint64_t seq{0};
  std::string id;
  int64_t created{0};
  std::vector<int32_t> prompt_tokens;
  std::chrono::steady_clock::time_point came_at{};  // on the clock pages age by
  std::vector<kps::keel::pixtral_vision::PreprocessedPixtralImage> images;
  BiweaveMistralMediaPayload biweave_media;
  std::vector<float> vision_embeds;
  std::vector<int32_t> vision_rows;
  bool vision_encoded{false};
  SamplingParams sp;
  std::function<bool()> transport_cancelled;

  [[nodiscard]] bool has_pixtral_vision() const noexcept { return !images.empty(); }
  [[nodiscard]] bool has_biweave_media() const noexcept { return !biweave_media.empty(); }
  [[nodiscard]] bool has_vision() const noexcept { return has_pixtral_vision() || has_biweave_media(); }

  std::atomic<bool> cancelled{false};
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> sse_queue;
  bool done{false};
  bool failed{false};
  int http_status{500};
  std::string error;
  std::string finish_reason{"stop"};
  size_t cached_tokens{0};
  size_t generated_tokens{0};
  size_t generated_reasoning_tokens{0};
  double prompt_ms{0.0};
  double predicted_ms{0.0};  // from its first word to its latest or its end, others' turns included
  std::chrono::steady_clock::time_point first_word_at{};
  uint64_t draft_proposed{0};
  uint64_t draft_accepted{0};
  uint64_t reuse_proposed{0};
  uint64_t reuse_accepted{0};
  uint64_t decode_steps{0};
  double draft_ms{0.0};
  double verify_ms{0.0};
  bool speculative_active{false};
  std::string final_content;
  std::string final_reasoning;
  std::vector<ParsedToolCall> final_tool_calls;

  void count_word() {
    if (generated_tokens++ == 0) first_word_at = std::chrono::steady_clock::now();
    wrote_until_now();
  }
  void wrote_until_now() {
    if (generated_tokens == 0) return;
    predicted_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_word_at).count();
  }
  void push_sse(std::string evt) {
    std::lock_guard<std::mutex> lk(mu);
    sse_queue.push_back(std::move(evt));
    cv.notify_one();
  }
  void mark_done(std::string fr) {
    std::lock_guard<std::mutex> lk(mu);
    finish_reason = std::move(fr);
    done = true;
    cv.notify_all();
  }
  void mark_error(std::string e, int status = 500) {
    std::lock_guard<std::mutex> lk(mu);
    error = std::move(e);
    http_status = status;
    failed = true;
    done = true;
    cv.notify_all();
  }
};

class NanoSseStream : public kps::serve::ChatPathResult::Stream {
 public:
  explicit NanoSseStream(std::shared_ptr<NanoRequest> req, std::function<void()> wake_fn = {})
      : req_(std::move(req)), wake_fn_(std::move(wake_fn)) {}

  ~NanoSseStream() override { cancel(); }

  bool next(std::string* sse_event) override {
    if (!sse_event || done_ || !req_) return false;
    std::unique_lock<std::mutex> lk(req_->mu);
    if (req_->cancelled.load(std::memory_order_acquire)) {
      done_ = true;
      return false;
    }
    while (req_->sse_queue.empty() && !req_->done) {
      if (req_->cancelled.load(std::memory_order_acquire) ||
          (req_->transport_cancelled && req_->transport_cancelled())) {
        req_->cancelled.store(true, std::memory_order_release);
        lk.unlock();
        if (wake_fn_) wake_fn_();
        done_ = true;
        return false;
      }
      req_->cv.wait_for(lk, std::chrono::milliseconds(200), [&]() {
        return !req_->sse_queue.empty() || req_->done ||
               req_->cancelled.load(std::memory_order_acquire);
      });
    }
    if (!req_->sse_queue.empty()) {
      *sse_event = std::move(req_->sse_queue.front());
      req_->sse_queue.pop_front();
      return true;
    }
    done_ = true;
    return false;
  }

  void cancel() override {
    if (req_) {
      req_->cancelled.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(req_->mu);
      }
      req_->cv.notify_all();
      if (wake_fn_) wake_fn_();
    }
  }

 private:
  std::shared_ptr<NanoRequest> req_;
  std::function<void()> wake_fn_;
  bool done_{false};
};

inline bool wait_nano_request_until_done_or_cancelled(
    const std::shared_ptr<NanoRequest>& req,
    const std::function<void()>& wake_fn = {}) {
  std::unique_lock<std::mutex> lk(req->mu);
  while (!req->done) {
    if (req->cancelled.load(std::memory_order_acquire) ||
        (req->transport_cancelled && req->transport_cancelled())) {
      req->cancelled.store(true, std::memory_order_release);
      lk.unlock();
      if (wake_fn) wake_fn();
      return false;
    }
    req->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return req->done; });
  }
  return !req->cancelled.load(std::memory_order_acquire);
}

// Shared prompt-lookup n-gram drafter (defined once in kps/serve/inkwell_prompt_index.hpp).
using InkwellPromptIndex = kps::serve::InkwellPromptIndex;

struct NanoSpecialTokens {
  int32_t think_open{-1};
  int32_t think_close{-1};
  int32_t tool_calls{-1};
  int32_t args{-1};
};

enum class TcState {
  Unconstrained,
  AutoWatch,
  InThinkAuto,
  AwaitStart,
  InThink,
  ForceToolCalls,
  InToolName,
  InToolArgs
};

struct ToolChoiceNodeState {
  TcState tc_state{TcState::Unconstrained};
  int32_t tc_trie_node{0};
  bool missing_args{true};
};

inline void mask_only_allowed_set(std::span<float> logits, std::initializer_list<int32_t> keep_ids) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    bool keep = false;
    for (int32_t k : keep_ids) {
      if (k >= 0 && id == k) {
        keep = true;
        break;
      }
    }
    if (!keep) logits[i] = neg_inf;
  }
}

inline void apply_tc_mask_to_logits(
    ToolChoiceMode mode,
    const NanoSpecialTokens& sp_toks,
    const kps::serve::ToolNameTrie& trie,
    const std::unordered_set<uint64_t>& eog_ids,
    const ToolChoiceNodeState& st,
    std::span<float> logits) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  auto mask_eog = [&]() {
    for (uint64_t eog : eog_ids) {
      if (eog < logits.size()) logits[static_cast<size_t>(eog)] = neg_inf;
    }
  };
  auto mask_tok = [&](int32_t tid) {
    if (tid >= 0 && static_cast<size_t>(tid) < logits.size()) {
      logits[static_cast<size_t>(tid)] = neg_inf;
    }
  };

  if (mode == ToolChoiceMode::None) {
    mask_tok(sp_toks.tool_calls);
    return;
  }
  switch (st.tc_state) {
    case TcState::Unconstrained:
    case TcState::AutoWatch:
    case TcState::InThinkAuto:
      break;
    case TcState::AwaitStart:
      mask_only_allowed_set(logits, {sp_toks.think_open, sp_toks.tool_calls});
      break;
    case TcState::InThink:
      mask_eog();
      mask_tok(sp_toks.tool_calls);
      break;
    case TcState::ForceToolCalls:
      mask_only_allowed_set(logits, {sp_toks.tool_calls});
      break;
    case TcState::InToolName:
      if (!trie.mask_logits(st.tc_trie_node, logits)) {
        mask_only_allowed_set(logits, {sp_toks.args});
      }
      break;
    case TcState::InToolArgs:
      if (mode == ToolChoiceMode::Named || st.missing_args) mask_tok(sp_toks.tool_calls);
      if (st.missing_args) mask_eog();
      break;
  }
}

inline ToolChoiceNodeState advance_tc_node_state(
    ToolChoiceMode mode,
    const NanoSpecialTokens& sp_toks,
    const kps::serve::ToolNameTrie& trie,
    ToolChoiceNodeState st,
    int32_t tid) {
  if (mode == ToolChoiceMode::None) return st;
  switch (st.tc_state) {
    case TcState::Unconstrained:
      break;
    case TcState::AutoWatch:
      if (tid == sp_toks.think_open && sp_toks.think_close >= 0) {
        st.tc_state = TcState::InThinkAuto;
      } else if (tid == sp_toks.tool_calls) {
        st.tc_state = TcState::InToolName;
        st.tc_trie_node = 0;
        st.missing_args = true;
      }
      break;
    case TcState::InThinkAuto:
      if (tid == sp_toks.think_close) st.tc_state = TcState::AutoWatch;
      break;
    case TcState::AwaitStart:
      if (tid == sp_toks.think_open) {
        st.tc_state = TcState::InThink;
      } else {
        st.tc_state = TcState::InToolName;
        st.tc_trie_node = 0;
        st.missing_args = true;
      }
      break;
    case TcState::InThink:
      if (tid == sp_toks.think_close) st.tc_state = TcState::ForceToolCalls;
      break;
    case TcState::ForceToolCalls:
      st.tc_state = TcState::InToolName;
      st.tc_trie_node = 0;
      st.missing_args = true;
      break;
    case TcState::InToolName: {
      if (tid == sp_toks.args) {
        st.tc_state = TcState::InToolArgs;
        st.tc_trie_node = 0;
        st.missing_args = true;
      } else {
        const int32_t next = trie.step(st.tc_trie_node, tid);
        if (next < 0 || trie.is_terminal(next)) {
          st.tc_state = TcState::InToolArgs;
          st.tc_trie_node = 0;
          st.missing_args = true;
        } else {
          st.tc_trie_node = next;
        }
      }
      break;
    }
    case TcState::InToolArgs:
      if (tid == sp_toks.tool_calls) {
        st.tc_state = TcState::InToolName;
        st.tc_trie_node = 0;
        st.missing_args = true;
      } else if (tid != sp_toks.args) {
        st.missing_args = false;
      }
      break;
  }
  return st;
}

inline void filter_logits_for_verify(const SamplingParams& sp, std::span<float> logits) {
  const int32_t V = static_cast<int32_t>(logits.size());
  if (V <= 0 || sp.temperature <= 0.0 || sp.min_p >= 1.0) return;
  if (sp.min_p <= 0.0 && sp.top_k <= 0 && (sp.top_p <= 0.0 || sp.top_p >= 1.0)) return;

  int32_t best_idx = -1;
  double max_l = -std::numeric_limits<double>::infinity();
  for (int32_t i = 0; i < V; ++i) {
    const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
    if (std::isfinite(li) && li > max_l) {
      max_l = li;
      best_idx = i;
    }
  }
  if (best_idx < 0 || !std::isfinite(max_l)) return;

  const double inv_t = 1.0 / sp.temperature;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<int32_t> cand;
  if (sp.min_p > 0.0) {
    const double logit_floor = max_l + sp.temperature * std::log(sp.min_p) - 1e-6;
    for (int32_t i = 0; i < V; ++i) {
      const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
      if (std::isfinite(li) && li >= logit_floor && std::exp((li - max_l) * inv_t) >= sp.min_p) {
        cand.push_back(i);
      } else {
        logits[static_cast<size_t>(i)] = neg_inf;
      }
    }
    if (cand.empty()) {
      logits[static_cast<size_t>(best_idx)] = static_cast<float>(max_l);
      return;
    }
  } else {
    const double logit_floor = (sp.top_p > 0.0 && sp.top_p < 1.0)
                                   ? (max_l - 24.0 * sp.temperature)
                                   : -std::numeric_limits<double>::infinity();
    cand.reserve(std::min<size_t>(static_cast<size_t>(V), 4096u));
    for (int32_t i = 0; i < V; ++i) {
      const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
      if (std::isfinite(li) && li >= logit_floor) {
        cand.push_back(i);
      } else {
        logits[static_cast<size_t>(i)] = neg_inf;
      }
    }
    if (cand.empty()) {
      logits[static_cast<size_t>(best_idx)] = static_cast<float>(max_l);
      return;
    }
  }

  auto cmp_desc = [&](int32_t a, int32_t b) {
    return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
  };
  if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < cand.size()) {
    std::partial_sort(cand.begin(), cand.begin() + sp.top_k, cand.end(), cmp_desc);
    for (size_t i = static_cast<size_t>(sp.top_k); i < cand.size(); ++i) {
      logits[static_cast<size_t>(cand[i])] = neg_inf;
    }
    cand.resize(static_cast<size_t>(sp.top_k));
  } else if (sp.top_p > 0.0 && sp.top_p < 1.0 && cand.size() > 1) {
    std::sort(cand.begin(), cand.end(), cmp_desc);
  }

  if (sp.top_p > 0.0 && sp.top_p < 1.0 && cand.size() > 1) {
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
      const double p = std::exp((static_cast<double>(logits[static_cast<size_t>(cand[i])]) - max_l) * inv_t);
      probs[i] = p;
      sum += p;
    }
    if (sum > 0.0 && std::isfinite(sum)) {
      size_t keep = cand.size();
      double cum = 0.0;
      for (size_t i = 0; i < cand.size(); ++i) {
        cum += probs[i] / sum;
        if (cum >= sp.top_p) {
          keep = i + 1;
          break;
        }
      }
      for (size_t i = keep; i < cand.size(); ++i) {
        logits[static_cast<size_t>(cand[i])] = neg_inf;
      }
    }
  }
}

inline bool build_solospec_input_embeds(
    const kps::keel::NemoChonkAqlEngine& engine,
    int32_t block_size,
    int32_t pending_tok,
    int32_t mask_token_id,
    const kps::keel::solospec::SoloSpecCarryState& carry,
    std::vector<float>& out_embeds,
    std::string& err) {
  const int32_t D = engine.arch().dim;
  const int32_t V = engine.arch().vocab_size;
  if (D <= 0 || V <= 0 || block_size < 2) {
    err = "invalid geometry for build_solospec_input_embeds";
    return false;
  }
  const int32_t safe_mask = std::clamp(mask_token_id, 0, V - 1);
  out_embeds.assign(static_cast<size_t>(block_size) * static_cast<size_t>(D), 0.0f);
  if (!engine.lookup_token_embedding(
          pending_tok, std::span<float>(out_embeds.data(), static_cast<size_t>(D)), err)) {
    return false;
  }
  std::vector<float> mask_emb(static_cast<size_t>(D), 0.0f);
  bool have_mask = false;
  std::vector<float> tmp_emb(static_cast<size_t>(D), 0.0f);

  for (int32_t r = 1; r < block_size; ++r) {
    float* dst = out_embeds.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
    const int32_t c_idx = r - 1;
    if (c_idx < carry.valid_len && carry.slots[static_cast<size_t>(c_idx)].count > 0) {
      const auto& cslot = carry.slots[static_cast<size_t>(c_idx)];
      std::fill_n(dst, static_cast<size_t>(D), 0.0f);
      bool used_any = false;
      for (int32_t m = 0; m < cslot.count; ++m) {
        const int32_t tid = cslot.entries[static_cast<size_t>(m)].token_id;
        const float prob = cslot.entries[static_cast<size_t>(m)].prob;
        if (tid < 0 || tid >= V || prob <= 0.0f) continue;
        if (!engine.lookup_token_embedding(tid, tmp_emb, err)) return false;
        for (int32_t d = 0; d < D; ++d) {
          dst[d] += prob * tmp_emb[static_cast<size_t>(d)];
        }
        used_any = true;
      }
      if (used_any) continue;
    }
    if (!have_mask) {
      if (!engine.lookup_token_embedding(safe_mask, mask_emb, err)) return false;
      have_mask = true;
    }
    std::memcpy(dst, mask_emb.data(), static_cast<size_t>(D) * sizeof(float));
  }
  return true;
}

inline void extract_draft_candidates_from_logits(
    const std::vector<float>& block_logits,
    int32_t block_size,
    int32_t vocab_size,
    int32_t top_k,
    std::vector<kps::keel::solospec::DraftDepthCandidates>& out_cands) {
  const int32_t n_depths = std::max(0, block_size - 1);
  const int32_t K = std::clamp(top_k, 1, std::min<int32_t>(vocab_size, 16));
  out_cands.assign(static_cast<size_t>(n_depths), {});
  std::vector<int32_t> top_ids(static_cast<size_t>(K));
  std::vector<float> top_vals(static_cast<size_t>(K));

  for (int32_t d = 0; d < n_depths; ++d) {
    const float* row = block_logits.data() + static_cast<size_t>(d) * static_cast<size_t>(vocab_size);
    float max_l = -std::numeric_limits<float>::infinity();
    std::fill(top_vals.begin(), top_vals.end(), -std::numeric_limits<float>::infinity());
    std::fill(top_ids.begin(), top_ids.end(), 0);
    for (int32_t v = 0; v < vocab_size; ++v) {
      const float lv = row[v];
      if (!std::isfinite(lv)) continue;
      if (lv > max_l) max_l = lv;
      if (lv <= top_vals[static_cast<size_t>(K - 1)]) continue;
      int32_t pos = K - 1;
      while (pos > 0 && lv > top_vals[static_cast<size_t>(pos - 1)]) {
        top_vals[static_cast<size_t>(pos)] = top_vals[static_cast<size_t>(pos - 1)];
        top_ids[static_cast<size_t>(pos)] = top_ids[static_cast<size_t>(pos - 1)];
        --pos;
      }
      top_vals[static_cast<size_t>(pos)] = lv;
      top_ids[static_cast<size_t>(pos)] = v;
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_l)) {
      const float cutoff = max_l - 24.0f;
      for (int32_t v = 0; v < vocab_size; ++v) {
        const float lv = row[v];
        if (lv >= cutoff) sum_exp += std::exp(static_cast<double>(lv - max_l));
      }
    }
    const double log_z = std::isfinite(max_l)
                             ? (static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-30)))
                             : 0.0;
    auto& dc = out_cands[static_cast<size_t>(d)];
    dc.token_ids.reserve(static_cast<size_t>(K));
    dc.log_probs.reserve(static_cast<size_t>(K));
    for (int32_t k = 0; k < K; ++k) {
      if (!std::isfinite(top_vals[static_cast<size_t>(k)])) break;
      dc.token_ids.push_back(top_ids[static_cast<size_t>(k)]);
      dc.log_probs.push_back(static_cast<float>(static_cast<double>(top_vals[static_cast<size_t>(k)]) - log_z));
    }
  }
}

inline void scale_draft_candidates_temperature(
    std::vector<kps::keel::solospec::DraftDepthCandidates>& dcands,
    double temperature,
    bool preserve_draft_mass) {
  if (preserve_draft_mass || temperature <= 0.0 || std::abs(temperature - 1.0) <= 1e-6) return;
  const double inv_t = 1.0 / std::max(0.05, temperature);
  for (auto& dc : dcands) {
    if (dc.log_probs.empty()) continue;
    double max_v = -std::numeric_limits<double>::infinity();
    for (float lp : dc.log_probs) {
      const double v = static_cast<double>(lp) * inv_t;
      if (v > max_v) max_v = v;
    }
    if (!std::isfinite(max_v)) continue;
    double sum_e = 0.0;
    for (float lp : dc.log_probs) {
      sum_e += std::exp(static_cast<double>(lp) * inv_t - max_v);
    }
    const double log_z = max_v + std::log(std::max(sum_e, 1e-300));
    for (float& lp : dc.log_probs) {
      lp = static_cast<float>(static_cast<double>(lp) * inv_t - log_z);
    }
  }
}

inline bool should_wait_b4_plain_for_fallback(
    bool adaptive_b4,
    bool allow_solospec,
    const kps::keel::solospec::B4VerifyCosts& b4,
    double b4_draft_ms) noexcept {
  return adaptive_b4 && allow_solospec && (!b4.retired || b4_draft_ms > 0.0);
}

inline bool should_use_single_slot_spec(int32_t batch_k) noexcept {
  return batch_k == 1;
}

inline bool tc_state_needs_masking(ToolChoiceMode mode, TcState tc) noexcept {
  if (mode == ToolChoiceMode::None) return true;
  return !(tc == TcState::Unconstrained ||
           tc == TcState::AutoWatch ||
           tc == TcState::InThinkAuto);
}

inline bool is_tc_token_allowed(
    ToolChoiceMode mode,
    const NanoSpecialTokens& sp_toks,
    const kps::serve::ToolNameTrie& trie,
    const std::unordered_set<uint64_t>& eog_ids,
    const ToolChoiceNodeState& st,
    int32_t tid) noexcept {
  if (tid < 0) return false;
  auto is_eog_tok = [&](int32_t t) { return eog_ids.count(static_cast<uint64_t>(t)) != 0; };
  if (mode == ToolChoiceMode::None) {
    return tid != sp_toks.tool_calls;
  }
  switch (st.tc_state) {
    case TcState::Unconstrained:
    case TcState::AutoWatch:
    case TcState::InThinkAuto:
      return true;
    case TcState::AwaitStart:
      return tid == sp_toks.think_open || tid == sp_toks.tool_calls;
    case TcState::InThink:
      return !is_eog_tok(tid) && tid != sp_toks.tool_calls;
    case TcState::ForceToolCalls:
      return tid == sp_toks.tool_calls;
    case TcState::InToolName:
      if (trie.is_token_allowed(st.tc_trie_node, tid)) return true;
      return trie.empty() && tid == sp_toks.args;
    case TcState::InToolArgs:
      if ((mode == ToolChoiceMode::Named || st.missing_args) && tid == sp_toks.tool_calls) {
        return false;
      }
      if (st.missing_args && is_eog_tok(tid)) return false;
      return true;
  }
  return true;
}

// Tier 0 zero-GPU-cost deterministic grammar-forced draft proposal for tool calls.
inline int32_t propose_tc_forced_chain(
    ToolChoiceMode mode,
    const NanoSpecialTokens& sp_toks,
    const kps::serve::ToolNameTrie& trie,
    const ToolChoiceNodeState& st,
    int32_t max_len,
    std::vector<int32_t>& out_drafts) {
  out_drafts.clear();
  if (mode == ToolChoiceMode::None || max_len <= 0) return 0;
  if (st.tc_state == TcState::ForceToolCalls && sp_toks.tool_calls >= 0) {
    out_drafts.push_back(sp_toks.tool_calls);
    if (max_len > 1 && !trie.empty()) {
      trie.forced_chain(0, out_drafts, max_len - 1);
    }
    return static_cast<int32_t>(out_drafts.size());
  }
  if (st.tc_state == TcState::InToolName && !trie.empty()) {
    trie.forced_chain(st.tc_trie_node, out_drafts, max_len);
    return static_cast<int32_t>(out_drafts.size());
  }
  return 0;
}

// Keep the longest draft prefix legal under the active tool_choice FSM.
inline void filter_tc_draft_prefix(
    ToolChoiceMode mode,
    const NanoSpecialTokens& sp_toks,
    const kps::serve::ToolNameTrie& trie,
    const std::unordered_set<uint64_t>& eog_ids,
    ToolChoiceNodeState cur_st,
    std::vector<int32_t>& draft_toks) {
  size_t keep = 0;
  for (; keep < draft_toks.size(); ++keep) {
    const int32_t tid = draft_toks[keep];
    if (!is_tc_token_allowed(mode, sp_toks, trie, eog_ids, cur_st, tid)) break;
    cur_st = advance_tc_node_state(mode, sp_toks, trie, cur_st, tid);
  }
  draft_toks.resize(keep);
}

inline bool should_bypass_spec_for_tc(TcState tc) noexcept {
  return tc == TcState::AwaitStart ||
         tc == TcState::ForceToolCalls ||
         tc == TcState::InToolName;
}

using kps::serve::effective_thinking_answer_room;

inline bool can_admit_active(
    int32_t active_now,
    int32_t slots_cap,
    int32_t max_active_decode,
    double min_slot_tps,
    double ema_batched_slot_tps,
    double ema_batched_k) noexcept {
  if (active_now >= slots_cap) return false;
  if (max_active_decode > 0 && active_now >= max_active_decode) return false;
  if (min_slot_tps > 0.0 && active_now >= 2 &&
      ema_batched_slot_tps > 0.0 && ema_batched_k > 0.0) {
    const double proj_tps =
        (static_cast<double>(active_now + 1) <= ema_batched_k)
            ? ema_batched_slot_tps
            : ema_batched_slot_tps * (ema_batched_k / static_cast<double>(active_now + 1));
    if (ema_batched_slot_tps < min_slot_tps || proj_tps < min_slot_tps) {
      return false;
    }
  }
  return true;
}

inline void update_carry_state_from_verify(
    kps::keel::solospec::SoloSpecCarryState& carry,
    int32_t block_size,
    int32_t carry_top_k,
    const std::vector<int32_t>& rejected_suffix_nodes,
    const std::vector<std::vector<float>>& verifier_logits,
    int32_t vocab_size) {
  carry.clear();
  if (carry_top_k <= 0 || rejected_suffix_nodes.empty() || block_size < 2) return;
  const int32_t ck = std::min<int32_t>(carry_top_k, kps::keel::solospec::kMaxCarryTopK);
  const int32_t lim = std::min<int32_t>(
      static_cast<int32_t>(rejected_suffix_nodes.size()), block_size - 1);
  std::array<int32_t, kps::keel::solospec::kMaxCarryTopK> top_id{};
  std::array<float, kps::keel::solospec::kMaxCarryTopK> top_v{};

  int32_t cpos = 0;
  for (int32_t i = 0; i < lim; ++i) {
    const int32_t rnode = rejected_suffix_nodes[static_cast<size_t>(i)];
    if (rnode < 0 || static_cast<size_t>(rnode) >= verifier_logits.size()) break;
    const auto& row = verifier_logits[static_cast<size_t>(rnode)];
    const int32_t V = std::min<int32_t>(vocab_size, static_cast<int32_t>(row.size()));
    if (V <= 0) break;
    top_v.fill(-std::numeric_limits<float>::infinity());
    top_id.fill(0);
    for (int32_t v = 0; v < V; ++v) {
      const float lv = row[static_cast<size_t>(v)];
      if (!std::isfinite(lv) || lv <= top_v[static_cast<size_t>(ck - 1)]) continue;
      int32_t ins = ck - 1;
      while (ins > 0 && lv > top_v[static_cast<size_t>(ins - 1)]) {
        top_v[static_cast<size_t>(ins)] = top_v[static_cast<size_t>(ins - 1)];
        top_id[static_cast<size_t>(ins)] = top_id[static_cast<size_t>(ins - 1)];
        --ins;
      }
      top_v[static_cast<size_t>(ins)] = lv;
      top_id[static_cast<size_t>(ins)] = v;
    }
    if (!std::isfinite(top_v[0])) break;
    auto& slot = carry.slots[static_cast<size_t>(cpos)];
    const double max_l = static_cast<double>(top_v[0]);
    double sum_p = 0.0;
    int32_t valid_n = 0;
    for (int32_t m = 0; m < ck; ++m) {
      if (!std::isfinite(top_v[static_cast<size_t>(m)])) break;
      const double p = std::exp(static_cast<double>(top_v[static_cast<size_t>(m)]) - max_l);
      slot.entries[static_cast<size_t>(valid_n++)] = {top_id[static_cast<size_t>(m)], static_cast<float>(p)};
      sum_p += p;
    }
    if (valid_n == 0 || sum_p <= 0.0) break;
    for (int32_t m = 0; m < valid_n; ++m) {
      slot.entries[static_cast<size_t>(m)].prob =
          static_cast<float>(static_cast<double>(slot.entries[static_cast<size_t>(m)].prob) / sum_p);
    }
    slot.count = valid_n;
    ++cpos;
  }
  carry.valid_len = cpos;
}

// Continuous multi-slot scheduler owning NemoChonkAqlEngine exclusively!
class NanoScheduler {
 public:
  NanoScheduler(kps::keel::NemoChonkAqlEngine& engine,
                const kps::keel::TokenizerTable& tok,
                const CliOptions& opts,
                const kps::keel::biweave_tts::BiweaveTtsSidecarClient* tts_client = nullptr)
      : engine_(engine), tok_(tok), opts_(opts), tts_client_(tts_client) {
    special_.think_open = find_special_id(tok_, "[THINK]");
    special_.think_close = find_special_id(tok_, "[/THINK]");
    special_.tool_calls = find_special_id(tok_, "[TOOL_CALLS]");
    special_.args = find_special_id(tok_, "[ARGS]");
    if (opts_.ngram_map_k) {
      ngram_pool_ = std::make_unique<kps::serve::NgramMapPool>();
    }
    if (opts_.global_sam) {
      global_sam_pool_ = std::make_unique<kps::serve::GlobalSamPool>();
    }
    slots_.resize(static_cast<size_t>(engine_.max_slots()));
    worker_ = std::thread([this]() { run_loop(); });
  }

  bool supports_tool_choice_mode(const SamplingParams& sp, std::string& err) const {
    if (!sp.needs_tool_enforcement()) return true;
    if (special_.tool_calls < 0) {
      err = "tokenizer missing [TOOL_CALLS] special token required for tool_choice enforcement";
      return false;
    }
    if (sp.tool_name_trie_active() && special_.args < 0) {
      err = "tokenizer missing [ARGS] special token required for tool name constraint enforcement";
      return false;
    }
    return true;
  }

  ~NanoScheduler() { stop(); }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void wake() { cv_.notify_all(); }

  // The clock pages age by. For tests: how far it is put forward.
  std::chrono::steady_clock::time_point clock_now() const noexcept { return std::chrono::steady_clock::now() + std::chrono::seconds(ahead_s_.load()); }
  void put_clock_forward_for_test(int32_t seconds) noexcept { ahead_s_.fetch_add(seconds); }

  std::shared_ptr<NanoRequest> submit(
      std::vector<int32_t> prompt_tokens,
      SamplingParams sp,
      std::function<bool()> transport_cancelled,
      std::vector<kps::keel::pixtral_vision::PreprocessedPixtralImage> images = {},
      BiweaveMistralMediaPayload biweave_media = {}) {
    auto req = std::make_shared<NanoRequest>();
    const uint64_t seq = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    req->seq = seq;
    req->id = "chatcmpl-nc-" + std::to_string(seq);
    req->created = unix_now_s();
    req->prompt_tokens = std::move(prompt_tokens);
    req->images = std::move(images);
    req->biweave_media = std::move(biweave_media);
    req->sp = std::move(sp);
    req->sp.cache_ttl_s = kps::keel::named_or_default_s(req->sp.cache_ttl_s, opts_.slot_idle_default_s);
    req->transport_cancelled = std::move(transport_cancelled);
    req->came_at = clock_now();
    {
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(req);
    }
    cv_.notify_one();
    return req;
  }

  int32_t eff_solospec_block(int32_t batch_k = 1) const noexcept {
    int32_t b = (opts_.solospec_block > 0)
                    ? opts_.solospec_block
                    : (engine_.has_solospec_adapter() ? engine_.solospec_config().block_size : 16);
    if (batch_k > 1) {
      if (batch_k <= 4) b = std::min(b, 8);
      else if (batch_k <= 8) b = std::min(b, 6);
      else if (batch_k <= 32) b = std::min(b, 4);
    }
    return std::clamp(b, 2, 16);
  }

  int32_t eff_solospec_verify(int32_t batch_k = 1) const noexcept {
    const int32_t b = eff_solospec_block(batch_k);
    int32_t v = (opts_.solospec_verify > 0)
                    ? opts_.solospec_verify
                    : (engine_.has_solospec_adapter() ? engine_.solospec_config().verify_nodes : 12);
    if (batch_k > 1) {
      if (batch_k <= 4) v = std::min(v, 6);
      else if (batch_k <= 8) v = std::min(v, 4);
      else if (batch_k <= 32) v = std::min(v, 3);
    }
    return std::clamp(v, 2, std::min(b, kps::keel::solospec::kMaxTreeNodes));
  }

  bool use_solospec_tree(int32_t eff_verify) const noexcept {
    if (opts_.solospec_tree_override >= 0) return opts_.solospec_tree_override != 0;
    return engine_.has_solospec_litetree() || eff_verify <= 8;
  }

  std::string dflash2_tree_nodes_json_value() const {
    if (!engine_.has_dflash2_selector() || !opts_.dflash_tree_enabled()) return "0";
    if (opts_.dflash_tree_auto()) return "\"auto\"";
    return std::to_string(opts_.dflash_tree_nodes);
  }

  std::string health_json() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model\":\"" << json_escape(opts_.alias)
        << "\",\"backend\":\"" << engine_.backend_name() << "\""
        << ",\"kv_quant\":\"" << engine_.kv_quant_name() << "\""
        << ",\"kv_blendq\":\"" << json_escape(engine_.kv_blendq_summary()) << "\""
        << ",\"kv_blendq_attn_fp16\":" << engine_.n_trunk_dsa_f16_layers()
        << ",\"kv_blendq_attn_tq4\":" << engine_.n_trunk_dsa_tq4_layers()
        << ",\"idx_k_quant\":\"" << engine_.idx_k_quant_name() << "\""
        << ",\"mtp_kv_quant\":\"" << engine_.mtp_kv_quant_name() << "\""
        << ",\"supports_vision\":" << ((engine_.has_vision() || engine_.has_biweave_vision()) ? "true" : "false")
        << ",\"supports_audio\":" << (engine_.has_biweave_audio() ? "true" : "false")
        << ",\"vision_enabled\":" << ((engine_.has_vision() || engine_.has_biweave_vision()) ? "true" : "false")
        << ",\"vision_weights_bytes\":" << engine_.vision_weights_bytes()
        << ",\"vision_max_image_tokens\":" << engine_.vision_max_image_tokens()
        << ",\"mtp\":" << (engine_.has_mtp() ? "true" : "false")
        << ",\"mtp_depth\":" << (engine_.has_mtp() ? opts_.mtp_depth : 0)
        << ",\"mtp_batch_depth\":" << opts_.mtp_batch_depth
        << ",\"mtp_conf_stop\":" << opts_.mtp_conf_stop
        << ",\"mtp_draft_vocab\":" << (engine_.mtp_draft_vocab_active() ? "true" : "false")
        << ",\"mtp_draft_vocab_size\":" << (engine_.mtp_draft_vocab_active() ? engine_.mtp_draft_vocab_size() : 0)
        << ",\"dflash2_loaded\":" << (engine_.has_dflash2() ? "true" : "false")
        << ",\"dflash2_selector\":" << (engine_.has_dflash2_selector() ? "true" : "false")
        << ",\"dflash2_block_size\":" << (engine_.has_dflash2() ? effective_dflash2_block() : 0)
        << ",\"dflash2_tree_nodes\":" << dflash2_tree_nodes_json_value()
        << ",\"dflash2_tree_auto\":" << ((engine_.has_dflash2_selector() && opts_.dflash_tree_auto()) ? "true" : "false")
        << ",\"dflash2_tree_sigma\":" << opts_.dflash_tree_sigma
        << ",\"dflash2_tree_min_prob\":" << opts_.dflash_tree_min_prob
        << ",\"dflash2_tree_steps\":" << snap_.df_tree_steps
        << ",\"dflash2_tree_last_nodes\":" << snap_.df_tree_last_nodes
        << ",\"max_batch\":" << opts_.max_batch
        << ",\"mtp_override\":" << (engine_.has_mtp_override() ? "true" : "false")
        << ",\"mtp_override_q8\":" << (engine_.mtp_override_is_q8() ? "true" : "false")
        << ",\"mtp_lora\":" << (engine_.has_mtp_lora() ? "true" : "false")
        << ",\"solospec\":" << (engine_.has_solospec_adapter() ? "true" : "false")
        << ",\"solospec_litetree\":" << (engine_.has_solospec_litetree() ? "true" : "false")
        << ",\"solospec_spine_cap\":" << opts_.solospec_spine_cap
        << ",\"solospec_block\":" << (engine_.has_solospec_adapter() ? eff_solospec_block(1) : 0)
        << ",\"solospec_verify\":" << (engine_.has_solospec_adapter() ? eff_solospec_verify(1) : 0)
        << ",\"solospec_max_batch\":" << opts_.solospec_max_batch
        << ",\"ink_prompt_reuse\":" << (opts_.ink_prompt_reuse ? "true" : "false")
        << ",\"solospec_adaptive_b4\":" << (opts_.adaptive_b4 ? "true" : "false")
        << ",\"draft_proposed\":" << snap_.draft_proposed
        << ",\"draft_accepted\":" << snap_.draft_accepted
        << ",\"reuse_proposed\":" << snap_.reuse_proposed
        << ",\"reuse_accepted\":" << snap_.reuse_accepted
        << ",\"elastic_kv\":" << (engine_.elastic_kv_enabled() ? "true" : "false")
        << ",\"max_ctx\":" << opts_.ctx
        << ",\"max_slots\":" << snap_.max_slots
        << ",\"slots_active\":" << snap_.slots_active
        << ",\"slots_cached\":" << snap_.slots_cached
        << ",\"slots_idle\":" << snap_.slots_idle
        << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
        << ",\"slot_idle_default_s\":" << kps::keel::page_time_s(opts_.slot_idle_default_s, opts_.slot_idle_ttl_s)
        << ",\"prefill_chunk\":" << opts_.prefill_chunk
        << ",\"prefill_layer_groups\":" << opts_.prefill_layer_groups
        << ",\"warm_reads\":\"" << kps::serve::read_order_name(opts_.warm_read_order) << "\""
        << ",\"thinking_answer_room\":" << opts_.thinking_answer_room
        << ",\"kv_reserved_bytes\":" << snap_.kv_reserved
        << ",\"kv_resident_bytes\":" << snap_.kv_resident
        << ",\"gdp_resident_bytes\":" << snap_.gdp_resident
        << ",\"checkpoint_bytes\":" << snap_.checkpoint_bytes
        << ",\"prefill_streams_bytes\":" << snap_.prefill_streams_bytes
        << ",\"idx_scores_bytes\":" << snap_.idx_scores
        << ",\"mem_available_bytes\":" << snap_.mem_available
        << ",\"total_requests\":" << snap_.total_requests
        << ",\"cache_hits\":" << snap_.cache_hits
        << ",\"partial_cache_hits\":" << snap_.partial_cache_hits
        << ",\"pressure_evictions\":" << snap_.pressure_evictions
        << std::fixed << std::setprecision(2)
        << ",\"min_slot_tps\":" << opts_.min_slot_tps
        << ",\"read_floor_tps\":" << kps::serve::resolve_effective_read_floor_tps(opts_.read_floor_tps, opts_.min_slot_tps)
        << ",\"read_share\":" << snap_.read_share
        << ",\"read_credit_ms\":" << snap_.read_credit_ms
        << ",\"write_tps\":" << snap_.write_tps
        << ",\"max_active_decode\":" << opts_.max_active_decode
        << ",\"dflash2_tree_avg_nodes\":" << snap_.df_tree_avg_nodes
        << ",\"active_slot_tps\":" << snap_.active_slot_tps;
    std::string out = oss.str();
    const auto bw_status = kps::serve::make_biweave_health_status(
        engine_.modality_bank(),
        tts_client_ != nullptr && tts_client_->is_configured(),
        opts_.biweave.tts_backend);
    kps::keel::biweave::append_biweave_health_json_fields(out, bw_status);
    out += "}";
    return out;
  }

  std::string slots_json() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < snap_.slots.size(); ++i) {
      if (i > 0) oss << ",";
      const auto& s = snap_.slots[i];
      oss << "{\"id\":" << s.id
          << ",\"is_processing\":" << (s.busy ? "true" : "false")
          << ",\"n_ctx\":" << opts_.ctx
          << ",\"state\":\"" << s.state << "\""
          << ",\"pos\":" << s.pos
          << ",\"cached_tokens\":" << s.cached_tokens
          << ",\"kv_resident_bytes\":" << s.kv_resident
          << ",\"kv_reserved_bytes\":" << s.kv_reserved
          << ",\"gdp_resident_bytes\":" << s.gdp_resident
          << ",\"checkpoint_bytes\":" << s.checkpoint_bytes
          << ",\"ckpt_pos\":" << s.ckpt_pos
          << ",\"idle_s\":" << std::fixed << std::setprecision(1) << s.idle_s
          << ",\"cache_hits\":" << s.cache_hits
          << ",\"total_requests\":" << s.total_requests
          << ",\"dflash_tree_nodes\":" << s.df_tree_last_nodes
          << ",\"dflash_tree_avg_nodes\":" << std::fixed << std::setprecision(2) << s.df_tree_avg_nodes << "}";
    }
    oss << "]";
    return oss.str();
  }

  std::string props_json() const {
    std::ostringstream oss;
    oss << "{\"model_alias\":\"" << json_escape(opts_.alias)
        << "\",\"total_slots\":" << engine_.max_slots()
        << ",\"kv_quant\":\"" << engine_.kv_quant_name() << "\""
        << ",\"kv_blendq\":\"" << json_escape(engine_.kv_blendq_summary()) << "\""
        << ",\"kv_blendq_attn_fp16\":" << engine_.n_trunk_dsa_f16_layers()
        << ",\"kv_blendq_attn_tq4\":" << engine_.n_trunk_dsa_tq4_layers()
        << ",\"idx_k_quant\":\"" << engine_.idx_k_quant_name() << "\""
        << ",\"mtp_kv_quant\":\"" << engine_.mtp_kv_quant_name() << "\""
        << ",\"solospec\":" << (engine_.has_solospec_adapter() ? "true" : "false")
        << ",\"solospec_block\":" << (engine_.has_solospec_adapter() ? eff_solospec_block(1) : 0)
        << ",\"solospec_verify\":" << (engine_.has_solospec_adapter() ? eff_solospec_verify(1) : 0)
        << ",\"ink_prompt_reuse\":" << (opts_.ink_prompt_reuse ? "true" : "false")
        << ",\"default_generation_settings\":{\"n_ctx\":" << opts_.ctx
        << ",\"n_predict\":" << opts_.max_tokens
        << ",\"temperature\":1.0,\"top_p\":1.0,\"min_p\":0.005,\"top_k\":0}"
        << ",\"honoured_params\":[\"temperature\",\"top_p\",\"min_p\",\"top_k\",\"seed\","
           "\"max_tokens\",\"max_completion_tokens\",\"stop\",\"stream\","
           "\"stream_options.include_usage\",\"reasoning_effort\","
           "\"chat_template_kwargs.reasoning_effort\",\"enable_thinking\","
           "\"chat_template_kwargs.enable_thinking\",\"thinking\","
           "\"thinking_answer_room\",\"chat_template_kwargs.thinking_answer_room\","
           "\"tools\",\"tool_choice\",\"response_format\"]"
        << ",\"reasoning_efforts\":[\"low\",\"high\",\"max\"]"
        << ",\"supports_tools\":true,\"supports_stream\":true,\"supports_sampling\":true"
        << ",\"supports_vision\":" << ((engine_.has_vision() || engine_.has_biweave_vision()) ? "true" : "false")
        << ",\"supports_audio\":" << (engine_.has_biweave_audio() ? "true" : "false")
        << ",\"mtp_with_sampling\":" << (engine_.has_mtp() ? "true" : "false")
        << ",\"mtp_override\":" << (engine_.has_mtp_override() ? "true" : "false")
        << ",\"mtp_override_q8\":" << (engine_.mtp_override_is_q8() ? "true" : "false")
        << ",\"mtp_lora\":" << (engine_.has_mtp_lora() ? "true" : "false")
        << ",\"mtp_batched\":" << (engine_.supports_batched_mtp() ? "true" : "false")
        << ",\"mtp_batch_depth\":" << opts_.mtp_batch_depth
        << ",\"mtp_conf_stop\":" << opts_.mtp_conf_stop
        << ",\"mtp_draft_vocab\":" << (engine_.mtp_draft_vocab_active() ? "true" : "false")
        << ",\"mtp_draft_vocab_size\":" << (engine_.mtp_draft_vocab_active() ? engine_.mtp_draft_vocab_size() : 0)
        << ",\"dflash2_loaded\":" << (engine_.has_dflash2() ? "true" : "false")
        << ",\"dflash2_selector\":" << (engine_.has_dflash2_selector() ? "true" : "false")
        << ",\"dflash2_block_size\":" << (engine_.has_dflash2() ? effective_dflash2_block() : 0)
        << ",\"dflash2_tree_nodes\":" << dflash2_tree_nodes_json_value()
        << ",\"dflash2_tree_auto\":" << ((engine_.has_dflash2_selector() && opts_.dflash_tree_auto()) ? "true" : "false")
        << ",\"dflash2_tree_sigma\":" << opts_.dflash_tree_sigma
        << ",\"dflash2_tree_min_prob\":" << opts_.dflash_tree_min_prob
        << ",\"max_batch\":" << opts_.max_batch
        << ",\"solospec_spine_cap\":" << opts_.solospec_spine_cap
        << ",\"solospec_with_sampling\":true"
        << ",\"elastic_kv\":" << (engine_.elastic_kv_enabled() ? "true" : "false") << "}";
    return oss.str();
  }

  std::string models_json() const {
    const bool vis = engine_.has_vision() || engine_.has_biweave_vision();
    const bool aud = engine_.has_biweave_audio();
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(opts_.alias)
        << "\",\"object\":\"model\",\"owned_by\":\"annul\",\"max_model_len\":" << opts_.ctx
        << ",\"modalities\":{\"vision\":" << (vis ? "true" : "false")
        << ",\"video\":" << (engine_.has_biweave_vision() ? "true" : "false")
        << ",\"audio\":" << (aud ? "true" : "false") << "}}]}";
    return oss.str();
  }

 private:
  static int32_t find_special_id(const kps::keel::TokenizerTable& tok, std::string_view piece) {
    if (!tok.loaded) return -1;
    if (auto it = tok.piece_to_id.find(std::string(piece)); it != tok.piece_to_id.end()) {
      return static_cast<int32_t>(it->second);
    }
    return -1;
  }

  enum class SlotPhase { Idle, Cached, Prefill, Decode };

  struct SlotRuntime {
    SlotPhase phase{SlotPhase::Idle};
    bool has_vision{false};
    std::string owner;  // the scope_key of the call whose page this is
    int32_t ttl_s{0};   // and how long that call lets it stay idle, 0 for as long as the serve allows
    std::vector<int32_t> cached_tokens;
    std::vector<int32_t> ckpt_tokens;
    std::vector<float> ckpt_logits;
    int32_t ckpt_first_tok{0};
    std::chrono::steady_clock::time_point last_active{std::chrono::steady_clock::now()};
    uint64_t cache_hits{0};
    uint64_t total_requests{0};

    std::shared_ptr<NanoRequest> req;
    std::unique_ptr<NanoStreamParser> parser;
    std::mt19937_64 rng;
    std::mt19937_64 draft_rng;
    uint64_t req_seq{0};
    size_t prefill_off{0};
    size_t prefill_initial_new{0};
    size_t active_chunk_len{0};
    int32_t chunk_block_cur{0};
    int32_t prefill_base_mtp_pos{0};
    int32_t next_tok{0};
    bool role_sent{false};
    bool in_think{false};
    std::vector<int32_t> history;

    TcState tc_state{TcState::Unconstrained};
    kps::serve::ToolNameTrie tc_trie;
    int32_t tc_trie_node{0};

    InkwellPromptIndex prompt_index;
    kps::serve::SlotNgramTable local_ngram;
    kps::serve::NgramSessionState ngram_state;
    kps::serve::SuffixAutomaton local_sam;
    int32_t draft_hit_streak{0};
    bool post_think_burst{false};
    double df_al_ema{3.0};
    int32_t df_tree_last_nodes{0};
    uint64_t df_tree_steps{0};
    uint64_t df_tree_nodes_sum{0};
    kps::keel::solospec::SoloSpecCarryState carry_state;
    kps::keel::decode_opt::SoloSpecTreeScratch tree_scratch;
    kps::keel::solospec::B4VerifyCosts b4_costs;
  };

  struct SlotSnap {
    int32_t id{0};
    bool busy{false};
    const char* state{"idle"};
    int32_t pos{0};
    size_t cached_tokens{0};
    size_t kv_resident{0};
    size_t kv_reserved{0};
    size_t gdp_resident{0};
    size_t checkpoint_bytes{0};
    size_t ckpt_pos{0};
    double idle_s{0.0};
    uint64_t cache_hits{0};
    uint64_t total_requests{0};
    int32_t df_tree_last_nodes{0};
    double df_tree_avg_nodes{0.0};
  };
  struct Snapshot {
    int32_t max_slots{0};
    int32_t slots_active{0};
    int32_t slots_cached{0};
    int32_t slots_idle{0};
    size_t kv_reserved{0};
    size_t kv_resident{0};
    size_t gdp_resident{0};
    size_t checkpoint_bytes{0};
    size_t prefill_streams_bytes{0};
    size_t idx_scores{0};
    size_t mem_available{0};
    uint64_t total_requests{0};
    uint64_t cache_hits{0};
    uint64_t partial_cache_hits{0};
    uint64_t pressure_evictions{0};
    uint64_t draft_proposed{0};
    uint64_t draft_accepted{0};
    uint64_t reuse_proposed{0};
    uint64_t reuse_accepted{0};
    uint64_t df_tree_steps{0};
    int32_t df_tree_last_nodes{0};
    double df_tree_avg_nodes{0.0};
    double active_slot_tps{0.0};
    double read_share{0.0};
    double read_credit_ms{0.0};
    double write_tps{0.0};
    std::vector<SlotSnap> slots;
  };

  void refresh_snapshot() {
    const auto now = clock_now();
    Snapshot sn{};
    sn.max_slots = engine_.max_slots();
    sn.idx_scores = engine_.idx_scores_bytes();
    sn.kv_reserved = engine_.total_kv_reserved_bytes();
    sn.kv_resident = engine_.total_kv_resident_bytes();
    sn.gdp_resident = engine_.total_gdp_resident_bytes();
    sn.checkpoint_bytes = engine_.total_checkpoint_bytes();
    sn.prefill_streams_bytes = engine_.total_prefill_streams_bytes();
    sn.mem_available = host_mem_available_bytes();
    sn.partial_cache_hits = partial_cache_hits_;
    sn.pressure_evictions = pressure_evictions_;
    sn.draft_proposed = total_draft_proposed_.load(std::memory_order_relaxed);
    sn.draft_accepted = total_draft_accepted_.load(std::memory_order_relaxed);
    sn.reuse_proposed = total_reuse_proposed_.load(std::memory_order_relaxed);
    sn.reuse_accepted = total_reuse_accepted_.load(std::memory_order_relaxed);
    sn.df_tree_steps = total_df_tree_steps_.load(std::memory_order_relaxed);
    sn.df_tree_last_nodes = last_df_tree_nodes_.load(std::memory_order_relaxed);
    const uint64_t df_nodes_sum = total_df_tree_nodes_sum_.load(std::memory_order_relaxed);
    sn.df_tree_avg_nodes = (sn.df_tree_steps > 0)
                               ? (static_cast<double>(df_nodes_sum) / static_cast<double>(sn.df_tree_steps))
                               : 0.0;
    sn.active_slot_tps = ema_batched_slot_tps_;
    const double eff_floor =
        kps::serve::resolve_effective_read_floor_tps(opts_.read_floor_tps, opts_.min_slot_tps);
    sn.read_share = read_ledger_.share(eff_floor);
    sn.read_credit_ms = read_ledger_.credit_ms;
    sn.write_tps = read_ledger_.write_tps;
    sn.slots.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& s = slots_[i];
      SlotSnap ss{};
      ss.id = static_cast<int32_t>(i);
      ss.busy = (s.phase == SlotPhase::Prefill || s.phase == SlotPhase::Decode);
      ss.state = (s.phase == SlotPhase::Idle) ? "idle"
                 : (s.phase == SlotPhase::Cached) ? "cached"
                 : (s.phase == SlotPhase::Prefill) ? "prefill" : "decode";
      ss.pos = engine_.slot_pos(ss.id);
      ss.cached_tokens = s.cached_tokens.size();
      ss.kv_resident = engine_.slot_kv_resident_bytes(ss.id);
      ss.kv_reserved = engine_.slot_kv_reserved_bytes(ss.id);
      ss.gdp_resident = engine_.slot_gdp_resident_bytes(ss.id);
      ss.checkpoint_bytes = engine_.slot_checkpoint_bytes(ss.id);
      ss.ckpt_pos = s.ckpt_tokens.size();
      ss.idle_s = ss.busy ? 0.0 : std::chrono::duration<double>(now - s.last_active).count();
      ss.cache_hits = s.cache_hits;
      ss.total_requests = s.total_requests;
      ss.df_tree_last_nodes = s.df_tree_last_nodes;
      ss.df_tree_avg_nodes = (s.df_tree_steps > 0)
                                 ? (static_cast<double>(s.df_tree_nodes_sum) / static_cast<double>(s.df_tree_steps))
                                 : 0.0;
      sn.total_requests += s.total_requests;
      sn.cache_hits += s.cache_hits;
      if (ss.busy) ++sn.slots_active;
      else if (s.phase == SlotPhase::Cached) ++sn.slots_cached;
      else ++sn.slots_idle;
      sn.slots.push_back(ss);
    }
    std::lock_guard<std::mutex> lk(stats_mu_);
    snap_ = std::move(sn);
  }

  static bool is_req_cancelled(const std::shared_ptr<NanoRequest>& r) {
    if (!r) return true;
    if (r->cancelled.load(std::memory_order_acquire)) return true;
    if (r->transport_cancelled && r->transport_cancelled()) {
      r->cancelled.store(true, std::memory_order_release);
      return true;
    }
    return false;
  }

  void emit_delta_sse(SlotRuntime& s, const ParseDelta& pd) {
    if (!s.req || !s.req->sp.stream) return;
    if (!s.role_sent) {
      s.role_sent = true;
      s.req->push_sse(build_sse_chunk(s.req->id, s.req->created, opts_.alias,
                                      "{\"role\":\"assistant\",\"content\":\"\"}", nullptr));
    }
    if (!pd.reasoning.empty()) {
      s.req->push_sse(build_sse_chunk(
          s.req->id, s.req->created, opts_.alias,
          "{\"reasoning_content\":\"" + json_escape(pd.reasoning) + "\"}", nullptr));
    }
    if (!pd.content.empty()) {
      s.req->push_sse(build_sse_chunk(
          s.req->id, s.req->created, opts_.alias,
          "{\"content\":\"" + json_escape(pd.content) + "\"}", nullptr));
    }
    for (const auto& td : pd.tool_deltas) {
      std::ostringstream dss;
      dss << "{\"tool_calls\":[{\"index\":" << td.index;
      if (td.is_start) {
        dss << ",\"id\":\"" << json_escape(td.id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
            << json_escape(td.name) << "\",\"arguments\":\"" << json_escape(td.arguments) << "\"}";
      } else {
        dss << ",\"function\":{\"arguments\":\"" << json_escape(td.arguments) << "\"}";
      }
      dss << "}]}";
      s.req->push_sse(build_sse_chunk(s.req->id, s.req->created, opts_.alias, dss.str(), nullptr));
    }
  }

  std::chrono::steady_clock::time_point idle_since(const SlotRuntime& s) const noexcept {
    return kps::keel::idle_since(s.last_active, s.ttl_s, opts_.slot_idle_ttl_s);
  }

  // Let a slot's page go: its KV and state, and all that was kept to continue it or send it again.
  void forget_page(int32_t sid) {
    auto& s = slots_[static_cast<size_t>(sid)];
    engine_.reset_slot(sid);
    s.cached_tokens.clear();
    s.ckpt_tokens.clear();
    s.ckpt_logits.clear();
    s.prefill_off = 0;
    s.prefill_initial_new = 0;
    s.active_chunk_len = 0;
    s.chunk_block_cur = 0;
    s.prefill_base_mtp_pos = 0;
    s.has_vision = false;
    s.owner.clear();
    s.ttl_s = 0;
    s.phase = SlotPhase::Idle;
  }

  void finish_slot(int32_t sid, const std::string& finish_reason) {
    auto& s = slots_[static_cast<size_t>(sid)];
    const bool keeps = !s.req || s.req->sp.cache_prompt;
    const bool aborted_mid_chunk = (s.phase == SlotPhase::Prefill && s.chunk_block_cur > 0);
    engine_.release_slot_prefill_streams(sid);
    if (s.req && s.parser) {
      const ParseDelta tail = s.parser->finish();
      emit_delta_sse(s, tail);
      std::string fr = finish_reason;
      if (s.parser->saw_tool_call() && fr == "stop") fr = "tool_calls";
      if (s.req->sp.stream) {
        if (s.req->sp.include_usage) {
          const std::string uj = build_usage_json(
              s.req->prompt_tokens.size(), s.req->cached_tokens,
              s.req->generated_tokens, s.req->generated_reasoning_tokens);
          const std::string tj = build_timings_json(
              s.req->prompt_tokens.size(), s.req->cached_tokens,
              s.req->generated_tokens, s.req->prompt_ms, s.req->predicted_ms,
              s.req->speculative_active, s.req->draft_proposed, s.req->draft_accepted,
              s.req->reuse_proposed, s.req->reuse_accepted,
              s.req->decode_steps, s.req->draft_ms, s.req->verify_ms);
          s.req->push_sse(build_sse_chunk(
              s.req->id, s.req->created, opts_.alias, "{}", fr.c_str(), &uj, &tj));
        } else {
          s.req->push_sse(build_sse_chunk(s.req->id, s.req->created, opts_.alias, "{}", fr.c_str()));
        }
        s.req->push_sse("data: [DONE]\n\n");
      }
      s.req->final_content = s.parser->full_content();
      s.req->final_reasoning = s.parser->full_reasoning();
      s.req->final_tool_calls = s.parser->tool_calls();
      s.req->mark_done(fr);
    }
    if (ngram_pool_ && s.req && s.req->sp.cache_prompt &&
        s.history.size() > s.req->prompt_tokens.size() + 6) {
      const size_t p_sz = s.req->prompt_tokens.size();
      ngram_pool_->ingest(
          std::span<const int32_t>(s.history.data() + p_sz, s.history.size() - p_sz),
          s.ngram_state.owner);
    }
    if (global_sam_pool_ && s.req && s.req->sp.cache_prompt &&
        s.history.size() > s.req->prompt_tokens.size() + 6) {
      const size_t p_sz = s.req->prompt_tokens.size();
      global_sam_pool_->ingest(
          std::span<const int32_t>(s.history.data() + p_sz, s.history.size() - p_sz),
          s.owner);
    }
    s.req.reset();
    s.parser.reset();
    s.role_sent = false;
    s.in_think = false;
    s.history.clear();
    s.local_ngram.clear();
    s.ngram_state.reset();
    s.local_sam.reset_synced();
    s.draft_hit_streak = 0;
    s.post_think_burst = false;
    s.df_al_ema = 3.0;
    s.carry_state.clear();
    s.prefill_off = 0;
    s.prefill_initial_new = 0;
    s.active_chunk_len = 0;
    s.chunk_block_cur = 0;
    s.prefill_base_mtp_pos = 0;
    s.tc_state = TcState::Unconstrained;
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    s.last_active = clock_now();
    if (opts_.slot_idle_ttl_s == 0 || !keeps) {
      forget_page(sid);
    } else if (aborted_mid_chunk) {
      int32_t restored_pos = 0;
      if (!s.ckpt_tokens.empty() && engine_.restore_slot_checkpoint(sid, restored_pos) &&
          static_cast<size_t>(restored_pos) == s.ckpt_tokens.size()) {
        s.cached_tokens = s.ckpt_tokens;
        s.phase = SlotPhase::Cached;
      } else {
        forget_page(sid);
      }
    } else if (!s.cached_tokens.empty() &&
               s.cached_tokens.size() == static_cast<size_t>(engine_.slot_pos(sid))) {
      s.phase = SlotPhase::Cached;
    } else {
      forget_page(sid);
    }
  }

  void fail_slot(int32_t sid, const std::string& err, int http_status = 500) {
    auto& s = slots_[static_cast<size_t>(sid)];
    engine_.release_slot_prefill_streams(sid);
    if (s.req) {
      if (s.req->sp.stream) {
        s.req->push_sse("data: {\"error\":{\"message\":\"" + json_escape(err) +
                        "\",\"code\":" + std::to_string(http_status) + "}}\n\n");
        s.req->push_sse("data: [DONE]\n\n");
      }
      s.req->mark_error(err, http_status);
    }
    if (ngram_pool_ && s.req && s.req->sp.cache_prompt &&
        s.history.size() > s.req->prompt_tokens.size() + 6) {
      const size_t p_sz = s.req->prompt_tokens.size();
      ngram_pool_->ingest(
          std::span<const int32_t>(s.history.data() + p_sz, s.history.size() - p_sz),
          s.ngram_state.owner);
    }
    if (global_sam_pool_ && s.req && s.req->sp.cache_prompt &&
        s.history.size() > s.req->prompt_tokens.size() + 6) {
      const size_t p_sz = s.req->prompt_tokens.size();
      global_sam_pool_->ingest(
          std::span<const int32_t>(s.history.data() + p_sz, s.history.size() - p_sz),
          s.owner);
    }
    s.req.reset();
    s.parser.reset();
    s.role_sent = false;
    s.in_think = false;
    s.history.clear();
    s.local_ngram.clear();
    s.ngram_state.reset();
    s.local_sam.reset_synced();
    s.draft_hit_streak = 0;
    s.post_think_burst = false;
    s.df_al_ema = 3.0;
    s.carry_state.clear();
    s.tc_state = TcState::Unconstrained;
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    forget_page(sid);
    s.last_active = clock_now();
  }

  bool try_evict_lru_cached(int32_t exclude_sid = -1) {
    int32_t victim = -1;
    auto oldest = std::chrono::steady_clock::time_point::max();
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (static_cast<int32_t>(i) == exclude_sid) continue;
      const auto& s = slots_[i];
      if (s.phase == SlotPhase::Cached && idle_since(s) < oldest) {
        oldest = idle_since(s);
        victim = static_cast<int32_t>(i);
      }
    }
    if (victim < 0) return false;
    forget_page(victim);
    ++pressure_evictions_;
    return true;
  }

  void enforce_memory_pressure(int32_t exclude_sid = -1) {
    if (opts_.min_free_ram_mib <= 0) return;
    const size_t min_bytes = static_cast<size_t>(opts_.min_free_ram_mib) << 20;
    for (;;) {
      const uint64_t avail = kps::serve::next_host_mem_reading();
      if (avail == 0 || avail >= min_bytes || !try_evict_lru_cached(exclude_sid)) break;
    }
  }

  bool missing_tool_call_args(const SlotRuntime& s) const {
    if (!s.parser || !s.parser->saw_tool_call()) return true;
    const auto& calls = s.parser->tool_calls();
    return calls.empty() || calls.back().arguments.empty();
  }

  bool build_tool_name_trie(const SamplingParams& sp, kps::serve::ToolNameTrie& out) const {
    out.clear();
    auto add_name = [&](const std::string& name, int32_t tag) {
      auto nt = kps::keel::tokenize(tok_, name, /*add_special=*/false, /*parse_special=*/false);
      if (nt.empty()) return;
      std::vector<int32_t> seq;
      seq.reserve(nt.size() + 1);
      for (auto id : nt) seq.push_back(static_cast<int32_t>(id));
      seq.push_back(special_.args);
      out.add_sequence(seq, tag);
    };
    if (sp.tool_choice == ToolChoiceMode::Named) {
      add_name(sp.forced_tool_name, 0);
    } else {
      for (size_t i = 0; i < sp.offered_tool_names.size(); ++i) {
        add_name(sp.offered_tool_names[i], static_cast<int32_t>(i));
      }
    }
    return !out.empty();
  }

  int32_t sample_with_tool_choice(SlotRuntime& s, std::vector<float>& logits) const {
    const auto mode = s.req->sp.tool_choice;
    ToolChoiceNodeState st{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
    apply_tc_mask_to_logits(mode, special_, s.tc_trie, tok_.eog_ids, st, logits);
    const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
    const ToolChoiceNodeState next_st = advance_tc_node_state(mode, special_, s.tc_trie, st, tid);
    s.tc_state = next_st.tc_state;
    s.tc_trie_node = next_st.tc_trie_node;
    return tid;
  }

  [[nodiscard]] int32_t thinking_steps_until_forced_close(const SlotRuntime& s) const noexcept {
    if (!s.req || !s.in_think || special_.think_close < 0) {
      return std::numeric_limits<int32_t>::max();
    }
    const int32_t eff_room = effective_thinking_answer_room(
        s.req->sp.thinking_answer_room, opts_.thinking_answer_room, s.req->sp.max_tokens);
    if (eff_room <= 0) return std::numeric_limits<int32_t>::max();
    const int32_t think_cap = std::max<int32_t>(1, s.req->sp.max_tokens - eff_room);
    return think_cap - static_cast<int32_t>(s.req->generated_tokens);
  }

  [[nodiscard]] bool should_force_think_close_now(const SlotRuntime& s) const noexcept {
    return thinking_steps_until_forced_close(s) <= 1;
  }

  int32_t force_think_close_token(SlotRuntime& s) const noexcept {
    const int32_t tid = special_.think_close;
    const ToolChoiceNodeState st{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
    const ToolChoiceNodeState next_st =
        advance_tc_node_state(s.req->sp.tool_choice, special_, s.tc_trie, st, tid);
    s.tc_state = next_st.tc_state;
    s.tc_trie_node = next_st.tc_trie_node;
    return tid;
  }

  void init_tool_choice_state(SlotRuntime& s) const {
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    s.in_think = s.req->sp.starts_in_think;
    if (s.parser) s.parser->set_initial_in_think(s.in_think);
    s.history = s.req->prompt_tokens;
    s.carry_state.clear();
    s.b4_costs = {};
    if (s.req->sp.seeded) s.draft_rng.seed(s.req->sp.seed ^ 0x764c4d4452414654ULL);
    else s.draft_rng.seed(std::random_device{}());
    if (opts_.ink_prompt_reuse) s.prompt_index.reset(s.req->prompt_tokens);
    s.local_ngram.clear();
    s.ngram_state.reset();
    s.ngram_state.owner = kps::serve::NgramMapPool::owner_key(s.req->sp.scope_key);
    s.local_sam.reset_synced();
    s.draft_hit_streak = 0;
    s.post_think_burst = false;
    s.df_al_ema = 3.0;
    s.df_tree_last_nodes = 0;
    s.df_tree_steps = 0;
    s.df_tree_nodes_sum = 0;
    if (opts_.sam_enabled && !s.history.empty()) {
      s.local_sam.sync_history(s.history);
    }
    if (opts_.ngram_map_k && !s.history.empty()) {
      kps::serve::SlotNgramOps::index_range(
          s.local_ngram, s.history, 0, cpu_draft_policy_.min_n, cpu_draft_policy_.max_n);
    }

    const auto mode = s.req->sp.tool_choice;
    if (s.req->sp.tool_name_trie_active()) {
      (void)build_tool_name_trie(s.req->sp, s.tc_trie);
    }
    if (mode == ToolChoiceMode::Required || mode == ToolChoiceMode::Named) {
      if (s.in_think && special_.think_close >= 0) {
        s.tc_state = TcState::InThink;
      } else if (s.req->sp.thinking_disabled || special_.think_open < 0 || special_.think_close < 0) {
        s.tc_state = TcState::ForceToolCalls;
      } else {
        s.tc_state = TcState::AwaitStart;
      }
    } else if (mode == ToolChoiceMode::Auto && !s.tc_trie.empty()) {
      s.tc_state = s.in_think ? TcState::InThinkAuto : TcState::AutoWatch;
    } else {
      s.tc_state = TcState::Unconstrained;
    }
  }

  bool handle_emitted_token(int32_t sid, int32_t tid, bool& done_out) {
    done_out = false;
    auto& s = slots_[static_cast<size_t>(sid)];
    if (kps::keel::is_eog(tok_, static_cast<uint64_t>(tid))) {
      s.req->wrote_until_now();  // the step that ended the answer was hers too
      finish_slot(sid, "stop");
      done_out = true;
      return true;
    }
    s.req->count_word();
    s.history.push_back(tid);
    if (opts_.sam_enabled) {
      s.local_sam.sync_history(s.history);
    }
    if (opts_.ngram_map_k) {
      kps::serve::SlotNgramOps::index_position(
          s.local_ngram, s.history, s.history.size() - 1,
          cpu_draft_policy_.min_n, cpu_draft_policy_.max_n);
    }
    const bool was_in_think = s.in_think;
    const std::string piece = kps::keel::token_to_piece(tok_, static_cast<uint64_t>(tid), /*special=*/true);
    const ParseDelta pd = s.parser->feed(piece);
    classify_reasoning_token(
        tid, special_.think_open, special_.think_close,
        was_in_think, s.parser->is_in_think(),
        s.in_think, s.req->generated_reasoning_tokens);
    if (was_in_think && !s.in_think) {
      // Instant burst on [/THINK] exit: open DFlash-2 to full block width and warm SAM threshold!
      s.post_think_burst = true;
      s.df_al_ema = 5.0;
    }
    emit_delta_sse(s, pd);
    if (pd.hit_stop) {
      finish_slot(sid, "stop");
      done_out = true;
      return true;
    }
    if (static_cast<int32_t>(s.req->generated_tokens) >= s.req->sp.max_tokens) {
      finish_slot(sid, "length");
      done_out = true;
      return true;
    }
    return true;
  }

  bool try_speculative_tree_slot(
      int32_t sid,
      int32_t batch_k,
      bool allow_reuse,
      bool allow_solospec,
      bool& done_out,
      bool& need_fallback_plain,
      double& out_b4_draft_ms,
      std::string& err) {
    done_out = false;
    need_fallback_plain = false;
    out_b4_draft_ms = 0.0;
    auto& s = slots_[static_cast<size_t>(sid)];
    engine_.select_slot(sid);
    const int32_t base_pos = engine_.slot_pos(sid);
    const int32_t rem_ctx = opts_.ctx - base_pos - 1;
    const int32_t rem_gen = s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens) - 1;
    const int32_t room = std::min(rem_ctx, rem_gen);
    if (room < 1) {
      need_fallback_plain = true;
      return false;
    }

    kps::keel::solospec::VellumTreePlan plan{};
    bool used_reuse = false;
    bool used_solospec = false;
    const int32_t eff_block = std::min(eff_solospec_block(batch_k), rem_ctx);
    int32_t eff_verify = std::min(eff_solospec_verify(batch_k), eff_block);
    const bool use_b4 = opts_.adaptive_b4 && batch_k == 1 && allow_solospec;
    if (should_bypass_spec_for_tc(s.tc_state) ||
        thinking_steps_until_forced_close(s) <= eff_verify + 1) {
      need_fallback_plain = true;
      return false;
    }

    if (allow_reuse && opts_.ink_prompt_reuse && room >= 3) {
      const int32_t reuse_cap = (batch_k > 1)
                                    ? eff_verify
                                    : (opts_.solospec_verify > 0 ? opts_.solospec_verify
                                                                 : kps::keel::solospec::kMaxTreeNodes);
      const int count = s.prompt_index.propose(s.req->prompt_tokens, s.history, room, plan, reuse_cap);
      if (count >= 3 && plan.base_pos == base_pos && plan.n_nodes >= 2) {
        used_reuse = true;
      }
    }

    if (!used_reuse && allow_solospec && engine_.has_solospec_adapter() && room >= 2) {
      if (use_b4 && !s.b4_costs.permit()) {
        need_fallback_plain = true;
        return false;
      }
      if (use_b4) {
        eff_verify = std::min(eff_verify, kps::keel::solospec::B4VerifyCosts::kMaxAdaptiveN);
      }
      if (eff_block >= 2 && eff_verify >= 2) {
        const auto t_d0 = std::chrono::steady_clock::now();
        std::vector<float> input_embeds;
        const int32_t mask_id = engine_.solospec_config().mask_token_id;
        if (!build_solospec_input_embeds(
                engine_, eff_block, s.next_tok, mask_id, s.carry_state, input_embeds, err)) {
          return false;
        }
        const bool want_tree = use_solospec_tree(eff_verify);
        const bool need_draft_h = want_tree && engine_.has_solospec_litetree();
        std::vector<float> block_logits;
        std::vector<float> draft_h;
        if (!engine_.forward_solospec_draft(
                input_embeds, {}, base_pos, block_logits, need_draft_h ? &draft_h : nullptr, err)) {
          if (err.find("pending M2") != std::string::npos) {
            err.clear();
            need_fallback_plain = true;
          }
          return false;
        }
        const int32_t V = engine_.arch().vocab_size;
        if (want_tree) {
          std::vector<kps::keel::solospec::DraftDepthCandidates> dcands;
          const int32_t cand_k = std::clamp(engine_.solospec_config().litetree_top_k, 4, 8);
          extract_draft_candidates_from_logits(block_logits, eff_block, V, cand_k, dcands);
          kps::keel::solospec::GumbelHedgeParams hedge{};
          if (s.req->sp.temperature > 0.0) {
            hedge.enabled = true;
            hedge.temperature = static_cast<float>(s.req->sp.temperature);
            hedge.hedge_weight = 0.35f;
            hedge.seed = s.draft_rng() ^ (static_cast<uint64_t>(base_pos) * 0xd6e8feb86659fd93ull);
            scale_draft_candidates_temperature(dcands, s.req->sp.temperature, hedge.preserve_draft_mass);
          }
          const kps::keel::solospec::TokenEmbedLookup emb_lk =
              need_draft_h ? engine_.make_embed_lookup() : kps::keel::solospec::TokenEmbedLookup{};
          if (!kps::keel::decode_opt::build_verify_tree_fast(
                  s.next_tok, base_pos, eff_verify, dcands, plan, s.tree_scratch,
                  engine_.solospec_litetree(), nullptr, V,
                  need_draft_h ? draft_h.data() : nullptr, engine_.arch().dim,
                  hedge, emb_lk, use_b4 ? &s.b4_costs : nullptr,
                  opts_.solospec_spine_cap > 0 ? opts_.solospec_spine_cap : 0)) {
            err = "build_verify_tree_fast failed";
            return false;
          }
        } else {
          plan = {};
          plan.base_pos = base_pos;
          plan.n_nodes = eff_verify;
          plan.token_ids[0] = s.next_tok;
          plan.parent_idx[0] = -1;
          for (int32_t r = 1; r < eff_verify; ++r) {
            const float* row = block_logits.data() + static_cast<size_t>(r - 1) * static_cast<size_t>(V);
            int32_t best = 0;
            float best_v = row[0];
            for (int32_t v = 1; v < V; ++v) {
              if (row[v] > best_v) {
                best_v = row[v];
                best = v;
              }
            }
            plan.token_ids[static_cast<size_t>(r)] = best;
            plan.parent_idx[static_cast<size_t>(r)] = r - 1;
          }
          if (!plan.rebuild_metadata() || !plan.validate()) {
            err = "chain VellumTreePlan invalid";
            return false;
          }
        }
        out_b4_draft_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_d0)
                              .count();
        if (use_b4 && plan.n_nodes <= 1) {
          need_fallback_plain = true;
          return false;
        }
        used_solospec = (plan.n_nodes >= 2);
      }
    }

    if (!used_reuse && !used_solospec) {
      need_fallback_plain = true;
      return false;
    }

    const int32_t N = plan.n_nodes;
    const auto t_v0 = std::chrono::steady_clock::now();
    std::vector<int32_t> tree_tokens(static_cast<size_t>(N));
    std::vector<int32_t> parent_idx(static_cast<size_t>(N));
    std::vector<uint32_t> ancestry_mask(static_cast<size_t>(N));
    for (int32_t u = 0; u < N; ++u) {
      tree_tokens[static_cast<size_t>(u)] = plan.token_ids[static_cast<size_t>(u)];
      parent_idx[static_cast<size_t>(u)] = plan.parent_idx[static_cast<size_t>(u)];
      ancestry_mask[static_cast<size_t>(u)] = plan.ancestry_mask[static_cast<size_t>(u)];
    }

    std::vector<int32_t> tree_argmax;
    std::vector<std::vector<float>> all_logits;
    std::vector<float> all_h;
    if (!engine_.forward_trunk_tree(
            tree_tokens, parent_idx, ancestry_mask, tree_argmax, all_logits, &all_h, err)) {
      if (is_oom_error(err) && try_evict_lru_cached(sid)) {
        err.clear();
        if (!engine_.forward_trunk_tree(
                tree_tokens, parent_idx, ancestry_mask, tree_argmax, all_logits, &all_h, err)) {
          return false;
        }
      } else {
        if (err.find("pending M2") != std::string::npos) {
          err.clear();
          need_fallback_plain = true;
        }
        return false;
      }
    }

    const int32_t V = engine_.arch().vocab_size;
    if (static_cast<int32_t>(all_logits.size()) != N || V <= 0) {
      err = "forward_trunk_tree returned invalid logit row count";
      return false;
    }

    std::array<ToolChoiceNodeState, kps::keel::solospec::kMaxTreeNodes> node_tc{};
    node_tc[0] = ToolChoiceNodeState{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
    for (int32_t u = 1; u < N; ++u) {
      node_tc[static_cast<size_t>(u)] = advance_tc_node_state(
          s.req->sp.tool_choice, special_, s.tc_trie,
          node_tc[static_cast<size_t>(plan.parent_idx[static_cast<size_t>(u)])],
          plan.token_ids[static_cast<size_t>(u)]);
    }

    const size_t need_flat = static_cast<size_t>(N) * static_cast<size_t>(V);
    if (flat_verify_logits_.size() < need_flat) flat_verify_logits_.resize(need_flat);
    for (int32_t u = 0; u < N; ++u) {
      float* dst = flat_verify_logits_.data() + static_cast<size_t>(u) * static_cast<size_t>(V);
      std::memcpy(dst, all_logits[static_cast<size_t>(u)].data(), static_cast<size_t>(V) * sizeof(float));
      std::span<float> row_span(dst, static_cast<size_t>(V));
      apply_tc_mask_to_logits(
          s.req->sp.tool_choice, special_, s.tc_trie, tok_.eog_ids,
          node_tc[static_cast<size_t>(u)], row_span);
      filter_logits_for_verify(s.req->sp, row_span);
    }

    kps::keel::solospec::VerifyTreeParams vparams{};
    vparams.greedy = (s.req->sp.temperature <= 0.0 || s.req->sp.min_p >= 1.0);
    vparams.temperature = static_cast<float>(std::max(1e-4, s.req->sp.temperature));
    vparams.use_gumbel_max = true;
    vparams.rng_seed = s.rng();
    vparams.eos_token_id = -1;
    vparams.max_new_tokens = std::max<int32_t>(
        1, s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens));

    kps::keel::solospec::VerifyTreeResult vres{};
    if (!kps::keel::solospec::verify_tree_host(
            plan, flat_verify_logits_.data(), V, vparams, vres)) {
      err = "verify_tree_host failed";
      return false;
    }

    int32_t eog_idx = -1;
    for (int32_t k = 0; k < vres.n_committed; ++k) {
      if (kps::keel::is_eog(tok_, static_cast<uint64_t>(vres.committed_tokens[static_cast<size_t>(k)]))) {
        eog_idx = k;
        break;
      }
    }
    const int32_t eff_accepted_drafts =
        (eog_idx >= 0 && eog_idx < vres.accepted_draft_count) ? eog_idx : vres.accepted_draft_count;
    const int32_t eff_path_len = eff_accepted_drafts + 1;
    const int32_t last_node = vres.accepted_path[static_cast<size_t>(eff_path_len - 1)];

    const int32_t D = engine_.arch().dim;
    std::span<const float> last_h_span{};
    if (static_cast<int32_t>(all_h.size()) >= N * D) {
      last_h_span = std::span<const float>(
          all_h.data() + static_cast<size_t>(last_node) * static_cast<size_t>(D),
          static_cast<size_t>(D));
    }
    if (!engine_.commit_tree_path(
            base_pos,
            std::span<const int32_t>(vres.accepted_path.data(), static_cast<size_t>(eff_path_len)),
            last_h_span,
            err)) {
      return false;
    }
    engine_.set_active_mtp_valid_start(std::max(0, engine_.active_pos() - 1));
    engine_.set_active_mtp_pos(std::max(0, engine_.active_pos() - 1));

    for (int32_t j = 0; j < eff_path_len; ++j) {
      s.cached_tokens.push_back(plan.token_ids[static_cast<size_t>(vres.accepted_path[static_cast<size_t>(j)])]);
    }

    const int32_t proposed_cnt = N - 1;
    s.req->draft_proposed += static_cast<uint64_t>(proposed_cnt);
    s.req->draft_accepted += static_cast<uint64_t>(eff_accepted_drafts);
    total_draft_proposed_.fetch_add(static_cast<uint64_t>(proposed_cnt), std::memory_order_relaxed);
    total_draft_accepted_.fetch_add(static_cast<uint64_t>(eff_accepted_drafts), std::memory_order_relaxed);
    if (used_reuse) {
      s.req->reuse_proposed += static_cast<uint64_t>(proposed_cnt);
      s.req->reuse_accepted += static_cast<uint64_t>(eff_accepted_drafts);
      total_reuse_proposed_.fetch_add(static_cast<uint64_t>(proposed_cnt), std::memory_order_relaxed);
      total_reuse_accepted_.fetch_add(static_cast<uint64_t>(eff_accepted_drafts), std::memory_order_relaxed);
    }

    const double verify_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_v0)
                                 .count();
    if (used_solospec && use_b4) {
      s.b4_costs.settle_split(N, eff_path_len, out_b4_draft_ms, std::max(0.001, verify_ms));
    }

    const int32_t emit_limit = (eog_idx >= 0) ? (eog_idx + 1) : vres.n_committed;
    for (int32_t k = 0; k < emit_limit; ++k) {
      const int32_t tid = vres.committed_tokens[static_cast<size_t>(k)];
      handle_emitted_token(sid, tid, done_out);
      if (done_out) break;
    }

    if (!done_out && emit_limit > 0) {
      const int32_t last_tok = vres.committed_tokens[static_cast<size_t>(emit_limit - 1)];
      s.next_tok = last_tok;
      const ToolChoiceNodeState next_tc = advance_tc_node_state(
          s.req->sp.tool_choice, special_, s.tc_trie,
          node_tc[static_cast<size_t>(last_node)], last_tok);
      s.tc_state = next_tc.tc_state;
      s.tc_trie_node = next_tc.tc_trie_node;
      if (used_reuse) {
        s.prompt_index.settle(
            eff_accepted_drafts, proposed_cnt, static_cast<int32_t>(s.req->generated_tokens));
      }
      if (used_solospec) {
        update_carry_state_from_verify(
            s.carry_state, eff_block, engine_.solospec_config().carry_top_k,
            vres.rejected_suffix_nodes, all_logits, V);
      } else {
        s.carry_state.clear();
      }
    } else if (used_reuse && s.req) {
      s.prompt_index.settle(
          eff_accepted_drafts, proposed_cnt, static_cast<int32_t>(s.req->generated_tokens));
    } else {
      s.carry_state.clear();
    }
    return true;
  }

  // Match full cached_tokens first; otherwise fall back to saved prompt-end GDP checkpoint
  // so stripped assistant thinking on Turn N+1 still reuses the entire prior prompt KV+GDP!
  // How a request goes on in a slot's page: nothing where the page is not its own to take, or its time had run out when
  // the request came, though nobody has looked since.
  kps::serve::PageMatch goes_on_in(size_t i, const NanoRequest& r) const {
    const auto& s = slots_[i];
    const auto& prompt = r.prompt_tokens;
    const auto& sp = r.sp;
    const bool has_vision = r.has_vision();
    if (r.came_at - idle_since(s) >= std::chrono::seconds(opts_.slot_idle_ttl_s)) return {};
    if (has_vision || s.has_vision || !sp.cache_prompt || s.owner != sp.scope_key) return {};
    if (!kps::keel::may_take_over(sp.cache_ttl_s, s.ttl_s, opts_.slot_idle_ttl_s)) return {};
    const bool has_ckpt = engine_.slot_checkpoint_bytes(static_cast<int32_t>(i)) > 0;
    return kps::serve::match_page(prompt, s.cached_tokens,
                                  has_ckpt ? std::span<const int32_t>(s.ckpt_tokens) : std::span<const int32_t>{},
                                  !s.ckpt_logits.empty());
  }

  // Whether a page's caller came back in time and waits for her turn: its time does not run out meanwhile.
  bool is_asked_for(size_t i) {
    std::lock_guard<std::mutex> lk(mu_);
    return std::any_of(queue_.begin(), queue_.end(), [&](const auto& r) {
      return !is_req_cancelled(r) && goes_on_in(i, *r).len > 0;
    });
  }

  int32_t pick_slot_for(const NanoRequest& r, size_t& out_lcp, bool& out_use_ckpt) {
    out_lcp = 0;
    out_use_ckpt = false;
    int32_t best_prefix_sid = -1;
    size_t best_prefix_len = 0;
    bool best_use_ckpt = false;
    int32_t first_idle = -1;
    int32_t lru_cached = -1;
    auto lru_time = std::chrono::steady_clock::time_point::max();

    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& s = slots_[i];
      if (s.phase == SlotPhase::Idle && first_idle < 0) first_idle = static_cast<int32_t>(i);
      if (s.phase == SlotPhase::Cached) {
        if (idle_since(s) < lru_time) {
          lru_time = idle_since(s);
          lru_cached = static_cast<int32_t>(i);
        }
        const auto m = goes_on_in(i, r);
        if (m.len > best_prefix_len) {
          best_prefix_len = m.len;
          best_prefix_sid = static_cast<int32_t>(i);
          best_use_ckpt = m.use_ckpt;
        }
      }
    }
    if (best_prefix_sid >= 0) {
      out_lcp = best_prefix_len;
      out_use_ckpt = best_use_ckpt;
      return best_prefix_sid;
    }
    if (first_idle >= 0) return first_idle;
    if (lru_cached >= 0) return lru_cached;
    return -1;
  }

  void run_loop() {
    refresh_snapshot();
    while (true) {
      // 1. Reclaim expired idle slots back to 0.0 MiB (GDP + elastic 4K KV bands + idx_scores)
      const auto now = clock_now();
      bool any_live = false;
      bool any_active = false;
      for (size_t i = 0; i < slots_.size(); ++i) {
        auto& s = slots_[i];
        if (s.phase == SlotPhase::Cached) {
          const double idle_s = std::chrono::duration<double>(now - idle_since(s)).count();
          if (idle_s >= static_cast<double>(opts_.slot_idle_ttl_s) && !is_asked_for(i)) {
            forget_page(static_cast<int32_t>(i));
          } else {
            any_live = true;
          }
        } else if (s.phase != SlotPhase::Idle) {
          any_live = true;
          any_active = true;
        }
      }
      enforce_memory_pressure();
      if (!any_live && engine_.idx_scores_bytes() > 0) {
        engine_.release_idx_scores_if_idle();
      }

      const double eff_read_floor =
          kps::serve::resolve_effective_read_floor_tps(opts_.read_floor_tps, opts_.min_slot_tps);

      // 2. Admit queued requests into available slots (Warm/Short SJF + cold prefill pacing)
      {
        int32_t active_now = 0;
        int32_t cold_prefill_now = 0;
        for (const auto& s : slots_) {
          if (s.phase == SlotPhase::Prefill) {
            ++active_now;
            if (!kps::serve::is_warm_or_short_prefill(static_cast<int32_t>(s.prefill_initial_new))) {
              ++cold_prefill_now;
            }
          } else if (s.phase == SlotPhase::Decode) {
            ++active_now;
          }
        }
        if (active_now == 0) {
          ema_batched_slot_tps_ = 0.0;
          ema_batched_k_ = 0.0;
          read_ledger_.idle();
        }
        std::unique_lock<std::mutex> lk(mu_);
        // A kept page needs no work: sleep beside it, and wake for a request, the TTL or RAM pressure.
        if (!any_active && queue_.empty() && !stop_) {
          refresh_snapshot();
          cv_.wait_for(lk, std::chrono::milliseconds(500));
        }
        if (stop_ && queue_.empty() && !any_active) break;
        while (!queue_.empty()) {
          if (!can_admit_active(active_now, static_cast<int32_t>(slots_.size()),
                                opts_.max_active_decode, opts_.min_slot_tps,
                                ema_batched_slot_tps_, ema_batched_k_)) {
            break;
          }

          size_t best_qi = queue_.size();
          int32_t best_sid = -1;
          size_t best_lcp = 0;
          bool best_use_ckpt = false;
          int32_t best_new = 0;
          bool best_warm = false;
          for (size_t qi = 0; qi < queue_.size(); ++qi) {
            size_t q_lcp = 0;
            bool q_ckpt = false;
            const int32_t q_sid = pick_slot_for(*queue_[qi], q_lcp, q_ckpt);
            if (q_sid < 0) continue;
            const int32_t q_new = static_cast<int32_t>(queue_[qi]->prompt_tokens.size() - q_lcp);
            const bool q_warm = kps::serve::is_warm_or_short_prefill(q_new);
            // Keep at most 1 cold prefill in flight at a time so queued cold reads never evict
            // cached multi-turn slots prematurely or stampede admission before batched decode
            // speed is measured, while warm/short callers still admit and preempt immediately.
            if (!q_warm && cold_prefill_now >= 1) continue;

            bool take = false;
            if (best_qi == queue_.size()) {
              take = true;
            } else if (opts_.warm_read_order == kps::serve::ReadOrder::shortest) {
              take = (q_new < best_new);
            } else if (opts_.warm_read_order == kps::serve::ReadOrder::arrival) {
              const bool q_arr = (q_new <= kps::serve::kArrivalPrefillTokens);
              const bool b_arr = (best_new <= kps::serve::kArrivalPrefillTokens);
              take = (q_arr && !b_arr);
            } else {
              take = (q_warm && !best_warm);
            }
            if (take) {
              best_qi = qi;
              best_sid = q_sid;
              best_lcp = q_lcp;
              best_use_ckpt = q_ckpt;
              best_new = q_new;
              best_warm = q_warm;
            }
          }
          if (best_qi == queue_.size() || best_sid < 0) break;

          auto req = std::move(queue_[best_qi]);
          queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(best_qi));
          if (is_req_cancelled(req)) {
            req->mark_done("stop");
            continue;
          }
          size_t lcp = best_lcp;
          const bool use_ckpt = best_use_ckpt;
          const int32_t sid = best_sid;
          auto& s = slots_[static_cast<size_t>(sid)];
          if (lcp == 0) {
            enforce_memory_pressure(sid);
            forget_page(sid);
          } else if (use_ckpt) {
            int32_t restored_pos = 0;
            if (engine_.restore_slot_checkpoint(sid, restored_pos) &&
                static_cast<size_t>(restored_pos) == lcp) {
              s.cached_tokens = s.ckpt_tokens;
              s.cache_hits++;
              ++partial_cache_hits_;
            } else {
              lcp = 0;
              forget_page(sid);
            }
          } else {
            s.cache_hits++;
          }
          s.total_requests++;
          s.req = std::move(req);
          s.req_seq = s.req->seq;
          s.has_vision = s.req->has_vision();
          s.owner = s.req->sp.scope_key;
          s.ttl_s = s.req->sp.cache_ttl_s;
          s.req->cached_tokens = lcp;
          s.req->speculative_active =
              engine_.has_solospec_adapter() || engine_.has_dflash2() ||
              opts_.sam_enabled || opts_.global_sam || opts_.ink_prompt_reuse ||
              (engine_.has_mtp() && opts_.mtp_depth > 0);
          s.parser = std::make_unique<NanoStreamParser>(s.req->sp.stop, s.req->id);
          if (s.req->sp.seeded) s.rng.seed(s.req->sp.seed);
          else s.rng.seed(std::random_device{}());
          s.prefill_off = lcp;
          s.prefill_initial_new = s.req->prompt_tokens.size() - lcp;
          s.active_chunk_len = 0;
          s.chunk_block_cur = 0;
          s.prefill_base_mtp_pos = 0;
          s.next_tok = 0;
          s.role_sent = false;
          init_tool_choice_state(s);
          s.phase = SlotPhase::Prefill;
          s.last_active = clock_now();
          ++active_now;
          if (!kps::serve::is_warm_or_short_prefill(static_cast<int32_t>(s.prefill_initial_new))) {
            ++cold_prefill_now;
          }
        }
      }

      // 3. Gather active prefill and decode slots
      std::vector<int32_t> prefill_sids;
      std::vector<int32_t> decode_sids;
      for (size_t i = 0; i < slots_.size(); ++i) {
        auto& s = slots_[i];
        if (s.phase == SlotPhase::Prefill || s.phase == SlotPhase::Decode) {
          if (is_req_cancelled(s.req)) {
            finish_slot(static_cast<int32_t>(i), "stop");
            continue;
          }
          if (s.phase == SlotPhase::Prefill) prefill_sids.push_back(static_cast<int32_t>(i));
          else decode_sids.push_back(static_cast<int32_t>(i));
        }
      }

      if (prefill_sids.empty() && decode_sids.empty()) {
        refresh_snapshot();
        continue;
      }

      // 4. Advance prefill via tiny-warm fast lane + ReadShareLedger-gated layer-group yielding!
      auto step_prefill_slot = [&](int32_t sid, bool force_single_pass) -> double {
        auto& s = slots_[static_cast<size_t>(sid)];
        if (!s.req) return 0.0;
        engine_.select_slot(sid);
        std::string gerr;
        if (s.req->has_pixtral_vision() && !s.req->vision_encoded) {
          if (!engine_.has_vision()) {
            fail_slot(sid, "vision model is not loaded on this server", 400);
            return 0.0;
          }
          double vis_ms = 0.0;
          if (!engine_.encode_vision_images(s.req->images, s.req->vision_embeds, vis_ms, gerr)) {
            fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
            return 0.0;
          }
          s.req->vision_rows.clear();
          for (size_t i = 0; i < s.req->prompt_tokens.size(); ++i) {
            if (s.req->prompt_tokens[i] == kps::keel::pixtral_vision::kPixtralImageTokenId) {
              s.req->vision_rows.push_back(static_cast<int32_t>(i));
            }
          }
          const size_t expect_rows =
              s.req->vision_embeds.size() / static_cast<size_t>(engine_.arch().dim);
          if (s.req->vision_rows.size() != expect_rows) {
            fail_slot(sid, "image token count mismatch with encoded vision embeddings", 400);
            return 0.0;
          }
          s.req->prompt_ms += vis_ms;
          s.req->vision_encoded = true;
          std::cerr << "[annul_nemochonk] vision encoded " << s.req->images.size()
                    << " image(s) -> " << expect_rows << " tokens in "
                    << std::fixed << std::setprecision(1) << vis_ms << " ms\n";
        } else if (s.req->has_biweave_media() && !s.req->vision_encoded) {
          std::vector<int32_t> vis_rows, aud_rows;
          for (size_t i = 0; i < s.req->prompt_tokens.size(); ++i) {
            const int32_t tid = s.req->prompt_tokens[i];
            if (tid == kps::keel::pixtral_vision::kPixtralImageTokenId) {
              vis_rows.push_back(static_cast<int32_t>(i));
            } else if (tid == kps::keel::pixtral_vision::kNemoChonkAudioTokenId) {
              aud_rows.push_back(static_cast<int32_t>(i));
            }
          }
          size_t expect_vis = 0u, expect_aud = 0u;
          for (const auto& spn : s.req->biweave_media.spans) {
            if (spn.is_audio) expect_aud += static_cast<size_t>(std::max<int32_t>(0, spn.token_count));
            else expect_vis += static_cast<size_t>(std::max<int32_t>(0, spn.token_count));
          }
          if (vis_rows.size() != expect_vis || aud_rows.size() != expect_aud) {
            fail_slot(sid, "Biweave media token count mismatch with [IMG]/[AUDIO] placeholders", 400);
            return 0.0;
          }
          std::vector<float> vis_emb, aud_emb;
          double enc_ms = 0.0;
          if (!s.req->biweave_media.clips.empty()) {
            double vms = 0.0;
            if (!engine_.encode_biweave_clips(
                    s.req->biweave_media.clips, vis_emb, vms, gerr, s.req->sp.scope_key)) {
              fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
              return 0.0;
            }
            enc_ms += vms;
          }
          if (!s.req->biweave_media.audio_chunks.empty()) {
            double ams = 0.0;
            if (!engine_.encode_biweave_audio_chunks(
                    s.req->biweave_media.audio_chunks, aud_emb, nullptr, ams, gerr,
                    s.req->sp.scope_key)) {
              fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
              return 0.0;
            }
            enc_ms += ams;
          }
          kps::keel::biweave::BiweaveEmbedOverrides ov;
          if (!ov.stage(vis_emb, vis_rows, aud_emb, aud_rows, engine_.arch().dim, gerr) ||
              !ov.validate_bounds(static_cast<int32_t>(s.req->prompt_tokens.size()), gerr)) {
            fail_slot(sid, gerr, 400);
            return 0.0;
          }
          ov.materialize_contiguous(s.req->vision_rows, s.req->vision_embeds);
          s.req->prompt_ms += enc_ms;
          s.req->vision_encoded = true;
        }

        const size_t eff_max_chunk = static_cast<size_t>(
            std::max<int32_t>(1, std::min<int32_t>(opts_.prefill_chunk, engine_.opts().max_batch)));
        const size_t rem = s.req->prompt_tokens.size() - s.prefill_off;
        const size_t chunk = (s.chunk_block_cur > 0 && s.active_chunk_len > 0)
                                 ? s.active_chunk_len
                                 : std::min<size_t>(rem, eff_max_chunk);
        const bool is_last = (s.prefill_off + chunk == s.req->prompt_tokens.size());
        const bool whole_page = (is_last && chunk == 0);
        std::span<const int32_t> cspan(s.req->prompt_tokens.data() + s.prefill_off, chunk);
        std::vector<int32_t> c_vrows;
        std::vector<float> c_vembeds;
        kps::keel::VisionScatterView c_vview{};
        if (chunk > 0 && s.req->has_vision()) {
          kps::keel::VisionScatterView full_vview{
              s.req->vision_embeds.data(),
              s.req->vision_rows.data(),
              static_cast<int32_t>(s.req->vision_rows.size())};
          kps::keel::NemoChonkAqlEngine::slice_vision_scatter(
              full_vview, static_cast<int32_t>(s.prefill_off), static_cast<int32_t>(chunk),
              engine_.arch().dim, c_vrows, c_vembeds, c_vview);
        }

        enforce_memory_pressure(sid);
        const int32_t n_blocks = std::max<int32_t>(1, engine_.arch().n_blocks);
        const size_t min_slice_chunk = static_cast<size_t>(
            std::min<int32_t>(256, std::max<int32_t>(8, engine_.opts().max_batch)));
        const bool use_layer_groups =
            !whole_page && !force_single_pass &&
            (s.chunk_block_cur > 0 || (opts_.prefill_layer_groups > 1 && chunk >= min_slice_chunk));
        const int32_t eff_groups = use_layer_groups
                                       ? std::min<int32_t>(std::max<int32_t>(2, opts_.prefill_layer_groups), n_blocks)
                                       : 1;
        const int32_t block_step = (n_blocks + eff_groups - 1) / eff_groups;
        const int32_t b_begin = use_layer_groups ? s.chunk_block_cur : 0;
        const int32_t b_end = use_layer_groups ? std::min<int32_t>(n_blocks, b_begin + block_step) : n_blocks;
        const bool slice_finishes_chunk = (b_end >= n_blocks);
        if (b_begin == 0) {
          s.active_chunk_len = chunk;
          if (is_last) s.prefill_base_mtp_pos = static_cast<int32_t>(s.prefill_off);
        }

        const bool need_logits =
            (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
        const bool want_warm_mtp =
            engine_.has_mtp() && opts_.mtp_depth > 0 && opts_.warm_mtp && !need_logits;
        const bool need_mtp_h =
            (is_last && slice_finishes_chunk && !whole_page && want_warm_mtp &&
             chunk > 1 && engine_.opts().warm_mtp_max_tokens > 0);

        std::vector<float> logits;
        std::vector<float> all_h;
        std::vector<int32_t> am;
        int32_t first_tok = 0;
        const auto t_pp0 = std::chrono::steady_clock::now();
        bool ok = true;
        if (whole_page) {
          logits = s.ckpt_logits;
          first_tok = s.ckpt_first_tok;
        } else if (!use_layer_groups && is_last) {
          ok = (c_vview.n_rows > 0)
                   ? engine_.prefill_multimodal(cspan, c_vview, first_tok, &logits, want_warm_mtp, gerr)
                   : engine_.prefill(cspan, first_tok, &logits, want_warm_mtp, gerr);
          if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
            gerr.clear();
            ok = (c_vview.n_rows > 0)
                     ? engine_.prefill_multimodal(cspan, c_vview, first_tok, &logits, want_warm_mtp, gerr)
                     : engine_.prefill(cspan, first_tok, &logits, want_warm_mtp, gerr);
          }
        } else {
          const int32_t lr = (is_last && slice_finishes_chunk) ? 1 : 0;
          const auto* vptr = (c_vview.n_rows > 0) ? &c_vview : nullptr;
          const int32_t df_win = engine_.has_dflash2() ? engine_.dflash2_config().sliding_window : 0;
          const bool skip_df =
              (df_win > 0) &&
              (s.prefill_off + static_cast<size_t>(chunk) + static_cast<size_t>(df_win) <=
               s.req->prompt_tokens.size());
          ok = engine_.forward_trunk_layer_group(
              cspan, b_begin, b_end, lr, am,
              (is_last && slice_finishes_chunk) ? &logits : nullptr,
              need_mtp_h ? &all_h : nullptr,
              gerr, vptr, /*use_prefill_streams=*/use_layer_groups,
              /*skip_dflash2_commit=*/skip_df);
          if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
            gerr.clear();
            ok = engine_.forward_trunk_layer_group(
                cspan, b_begin, b_end, lr, am,
                (is_last && slice_finishes_chunk) ? &logits : nullptr,
                need_mtp_h ? &all_h : nullptr,
                gerr, vptr, /*use_prefill_streams=*/use_layer_groups,
                /*skip_dflash2_commit=*/skip_df);
          }
          if (ok && is_last && slice_finishes_chunk) {
            first_tok = am.empty() ? 0 : am[0];
            ok = engine_.finalize_prefill_mtp_warm(
                cspan, s.prefill_base_mtp_pos, need_mtp_h ? &all_h : nullptr, want_warm_mtp, gerr);
          }
        }
        const double pp_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_pp0)
                                 .count();
        if (!ok) {
          fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
          return pp_ms;
        }

        s.req->prompt_ms += pp_ms;
        s.last_active = clock_now();
        if (!slice_finishes_chunk) {
          s.chunk_block_cur = b_end;
          return pp_ms;
        }

        s.chunk_block_cur = 0;
        s.active_chunk_len = 0;
        s.cached_tokens.insert(s.cached_tokens.end(), cspan.begin(), cspan.end());
        s.prefill_off += chunk;
        if (is_last) {
          engine_.release_slot_prefill_streams(sid);
          if (!whole_page && !s.has_vision && opts_.slot_idle_ttl_s > 0 &&
              engine_.save_slot_checkpoint(sid)) {
            s.ckpt_tokens = s.cached_tokens;
            s.ckpt_logits = logits;
            s.ckpt_first_tok = first_tok;
          }
          if (need_logits) first_tok = sample_with_tool_choice(s, logits);
          if (s.req->sp.max_tokens <= 0) {
            finish_slot(sid, "length");
          } else {
            bool done_tok = false;
            handle_emitted_token(sid, first_tok, done_tok);
            if (!done_tok) {
              s.next_tok = first_tok;
              s.phase = SlotPhase::Decode;
            }
          }
        }
        return pp_ms;
      };

      if (!prefill_sids.empty()) {
        auto build_pf_cands = [&]() {
          std::vector<kps::serve::PrefillCandidate> cands;
          cands.reserve(slots_.size());
          for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& sl = slots_[i];
            if (sl.phase != SlotPhase::Prefill || !sl.req) continue;
            const int32_t rem = static_cast<int32_t>(sl.req->prompt_tokens.size() - sl.prefill_off);
            cands.push_back({
                static_cast<int32_t>(i),
                static_cast<int32_t>(sl.prefill_initial_new),
                rem,
                sl.req_seq});
          }
          return cands;
        };

        const int32_t eff_tiny_cap = std::min<int32_t>(
            kps::serve::kTinyWarmDrainTokens,
            std::max<int32_t>(1, std::min<int32_t>(opts_.prefill_chunk, engine_.opts().max_batch)));
        // 4a. Single-pass tiny warm hits (<= min(64, prefill_chunk) new tokens) drain immediately
        int32_t drained_slots = 0;
        int32_t drained_toks = 0;
        for (;;) {
          auto cands = build_pf_cands();
          std::vector<kps::serve::PrefillCandidate> single_pass_cands;
          single_pass_cands.reserve(cands.size());
          for (const auto& c : cands) {
            if (slots_[static_cast<size_t>(c.sid)].chunk_block_cur == 0 && c.rem <= eff_tiny_cap) {
              single_pass_cands.push_back(c);
            }
          }
          const auto tiny = kps::serve::pick_next_tiny_warm_slot(single_pass_cands);
          if (!kps::serve::should_continue_tiny_warm_drain(tiny, drained_slots, drained_toks, 1)) {
            // Also drain exact whole-page cache hits (rem == 0) immediately!
            int32_t zero_sid = -1;
            for (const auto& c : cands) {
              if (c.rem == 0) { zero_sid = c.sid; break; }
            }
            if (zero_sid >= 0) {
              const double ms = step_prefill_slot(zero_sid, /*force_single_pass=*/true);
              read_ledger_.on_read_chunk(ms);
              ++drained_slots;
              continue;
            }
            break;
          }
          const double ms = step_prefill_slot(tiny.sid, /*force_single_pass=*/true);
          read_ledger_.on_read_chunk(ms);
          ++drained_slots;
          drained_toks += tiny.rem;
        }

        // Refresh decode_sids in case a tiny warm slot just transitioned to Decode!
        decode_sids.clear();
        for (size_t i = 0; i < slots_.size(); ++i) {
          if (slots_[i].phase == SlotPhase::Decode && slots_[i].req) {
            decode_sids.push_back(static_cast<int32_t>(i));
          }
        }

        // 4b. Standard prefill slice gated by ReadShareLedger so active writers hold floor tok/s
        if (drained_slots == 0 && read_ledger_.may_read(!decode_sids.empty())) {
          auto cands = build_pf_cands();
          if (!cands.empty()) {
            const auto pick = kps::serve::pick_next_prefill_slot(
                cands, last_warm_prefill_sid_, opts_.warm_read_order);
            if (pick.sid >= 0) {
              if (pick.is_warm_or_short) last_warm_prefill_sid_ = pick.sid;
              const double slice_ms = step_prefill_slot(pick.sid, /*force_single_pass=*/false);
              read_ledger_.on_read_chunk(slice_ms);
              auto& ps = slots_[static_cast<size_t>(pick.sid)];
              if (ps.phase == SlotPhase::Decode && ps.req) {
                decode_sids.push_back(pick.sid);
              }
            }
          }
        }
      }

      // 5. Run ONE decode step across ALL active decode slots (and credit ReadShareLedger!)
      if (!decode_sids.empty()) {
        std::string gerr;
        if (should_use_single_slot_spec(static_cast<int32_t>(decode_sids.size()))) {
          const int32_t sid = decode_sids[0];
          auto& s = slots_[static_cast<size_t>(sid)];
          engine_.select_slot(sid);
          if (is_req_cancelled(s.req)) {
            finish_slot(sid, "stop");
          } else if (engine_.slot_pos(sid) + 1 >= opts_.ctx) {
            finish_slot(sid, "length");
          } else {
            const auto req_ref = s.req;
            const size_t gen_before = req_ref ? req_ref->generated_tokens : 0u;
            const auto t_dec0 = std::chrono::steady_clock::now();
            bool spec_done = false;
            bool need_fallback_plain = true;
            double b4_draft_ms = 0.0;
            const bool allow_solospec = engine_.has_solospec_adapter() && (1 <= opts_.solospec_max_batch);
            bool spec_ran = false;
            if (allow_solospec) {
              spec_ran = try_speculative_tree_slot(
                  sid, 1, opts_.ink_prompt_reuse, allow_solospec,
                  spec_done, need_fallback_plain, b4_draft_ms, gerr);
              if (!spec_ran && !need_fallback_plain) {
                fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
              }
            } else if (opts_.sam_enabled || opts_.global_sam ||
                       opts_.ink_prompt_reuse || opts_.ngram_map_k ||
                       s.req->sp.needs_tool_enforcement()) {
              std::vector<int32_t> cpu_emitted;
              int32_t cpu_prop = 0, cpu_acc = 0;
              bool cpu_ran = false;
              bool ok_cpu = decode_linear_cpu_spec_single(
                  sid, cpu_emitted, cpu_prop, cpu_acc, cpu_ran, gerr);
              if (!ok_cpu && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                gerr.clear();
                ok_cpu = decode_linear_cpu_spec_single(
                    sid, cpu_emitted, cpu_prop, cpu_acc, cpu_ran, gerr);
              }
              if (!ok_cpu) {
                fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
                need_fallback_plain = false;
              } else if (cpu_ran) {
                spec_ran = true;
                need_fallback_plain = false;
                const int32_t feed_tok = s.next_tok;
                s.req->reuse_proposed += static_cast<uint64_t>(cpu_prop);
                s.req->reuse_accepted += static_cast<uint64_t>(cpu_acc);
                total_reuse_proposed_.fetch_add(static_cast<uint64_t>(cpu_prop), std::memory_order_relaxed);
                total_reuse_accepted_.fetch_add(static_cast<uint64_t>(cpu_acc), std::memory_order_relaxed);
                s.cached_tokens.push_back(feed_tok);
                const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
                for (size_t k = 0; k < cpu_emitted.size() && s.cached_tokens.size() < target_pos; ++k) {
                  s.cached_tokens.push_back(cpu_emitted[k]);
                }
                bool done_tok = false;
                for (int32_t tid : cpu_emitted) {
                  handle_emitted_token(sid, tid, done_tok);
                  if (done_tok) break;
                }
                if (!done_tok && !cpu_emitted.empty()) s.next_tok = cpu_emitted.back();
              }
            }
            if (spec_ran) {
              const double dec_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_dec0)
                                        .count();
              const size_t n_em = req_ref ? std::max<size_t>(1u, req_ref->generated_tokens - gen_before) : 1u;
              if (dec_ms > 0.0) {
                read_ledger_.on_decode_wave(
                    dec_ms, (1000.0 * static_cast<double>(n_em)) / dec_ms, eff_read_floor);
              }
              // Guard invariant: cached_tokens.size() == engine_.slot_pos(sid) strictly.
              const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
              if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
                forget_page(sid);
              }
            } else if (need_fallback_plain) {
              const bool wait_b4_plain = should_wait_b4_plain_for_fallback(
                  opts_.adaptive_b4, allow_solospec, s.b4_costs, b4_draft_ms);
              const bool near_think_close =
                  thinking_steps_until_forced_close(s) <= opts_.mtp_depth + 1;
              const bool tc_safe_for_mtp =
                  !s.req->sp.needs_tool_enforcement() ||
                  (s.req->sp.tool_choice == ToolChoiceMode::Auto &&
                   s.tc_state == TcState::InThinkAuto);
              const int32_t df_blk = effective_dflash2_block();
              const bool near_think_close_df =
                  thinking_steps_until_forced_close(s) <= df_blk + 1;
              if (!wait_b4_plain && !near_think_close_df &&
                  engine_.has_dflash2() && engine_.slot_dflash2_synced(sid) && df_blk >= 2) {
                std::vector<int32_t> emitted;
                kps::keel::NemoChonkStepStats st{};
                const int32_t feed_tok = s.next_tok;
                const auto t_df0 = std::chrono::steady_clock::now();
                bool ok = decode_dflash2_single(sid, emitted, st, gerr);
                if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                  gerr.clear();
                  ok = decode_dflash2_single(sid, emitted, st, gerr);
                }
                if (!ok) {
                  fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
                } else {
                  const double df_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - t_df0)
                                           .count();
                  if (df_ms > 0.0) {
                    const double n_em = static_cast<double>(std::max<size_t>(1u, emitted.size()));
                    read_ledger_.on_decode_wave(df_ms, (1000.0 * n_em) / df_ms, eff_read_floor);
                  }
                  s.req->draft_proposed += static_cast<uint64_t>(st.mtp_proposed);
                  s.req->draft_accepted += static_cast<uint64_t>(st.mtp_accepted);
                  total_draft_proposed_.fetch_add(static_cast<uint64_t>(st.mtp_proposed), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(static_cast<uint64_t>(st.mtp_accepted), std::memory_order_relaxed);
                  s.cached_tokens.push_back(feed_tok);
                  const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
                  for (size_t k = 0; k < emitted.size() && s.cached_tokens.size() < target_pos; ++k) {
                    s.cached_tokens.push_back(emitted[k]);
                  }
                  bool done_tok = false;
                  for (int32_t tid : emitted) {
                    handle_emitted_token(sid, tid, done_tok);
                    if (done_tok) break;
                  }
                  if (!done_tok && !emitted.empty()) s.next_tok = emitted.back();
                  if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
                    forget_page(sid);
                  }
                }
              } else if (!wait_b4_plain && !near_think_close && tc_safe_for_mtp &&
                  engine_.has_mtp() && opts_.mtp_depth > 0) {
                std::vector<int32_t> emitted;
                kps::keel::NemoChonkStepStats st{};
                const int32_t feed_tok = s.next_tok;
                const auto t_mtp0 = std::chrono::steady_clock::now();
                bool ok = true;
                if (s.req->sp.temperature <= 0.0) {
                  const float conf_stop = static_cast<float>(opts_.mtp_conf_stop);
                  ok = engine_.decode_greedy_step(feed_tok, opts_.mtp_depth, emitted, st, gerr, conf_stop);
                  if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                    gerr.clear();
                    ok = engine_.decode_greedy_step(feed_tok, opts_.mtp_depth, emitted, st, gerr, conf_stop);
                  }
                } else {
                  ok = decode_sampled_step_mtp_single(sid, opts_.mtp_depth, emitted, st, gerr);
                  if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                    gerr.clear();
                    ok = decode_sampled_step_mtp_single(sid, opts_.mtp_depth, emitted, st, gerr);
                  }
                }
                if (!ok) {
                  fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
                } else {
                  const double mtp_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - t_mtp0)
                                            .count();
                  s.req->decode_steps += 1;
                  if (s.req->sp.temperature <= 0.0) {
                    s.req->verify_ms += mtp_ms;
                  }
                  if (mtp_ms > 0.0) {
                    const double n_em = static_cast<double>(std::max<size_t>(1u, emitted.size()));
                    read_ledger_.on_decode_wave(mtp_ms, (1000.0 * n_em) / mtp_ms, eff_read_floor);
                  }
                  s.req->draft_proposed += static_cast<uint64_t>(st.mtp_proposed);
                  s.req->draft_accepted += static_cast<uint64_t>(st.mtp_accepted);
                  total_draft_proposed_.fetch_add(static_cast<uint64_t>(st.mtp_proposed), std::memory_order_relaxed);
                  total_draft_accepted_.fetch_add(static_cast<uint64_t>(st.mtp_accepted), std::memory_order_relaxed);
                  s.cached_tokens.push_back(feed_tok);
                  const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
                  // The last word is not in the page yet, unless the draft guessed the end token and it was accepted.
                  for (size_t k = 0; k < emitted.size() && s.cached_tokens.size() < target_pos; ++k) {
                    s.cached_tokens.push_back(emitted[k]);
                  }
                  bool done_tok = false;
                  for (int32_t tid : emitted) {
                    if (s.req && s.req->sp.needs_tool_enforcement()) {
                      ToolChoiceNodeState tst{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
                      tst = advance_tc_node_state(s.req->sp.tool_choice, special_, s.tc_trie, tst, tid);
                      s.tc_state = tst.tc_state;
                      s.tc_trie_node = tst.tc_trie_node;
                    }
                    handle_emitted_token(sid, tid, done_tok);
                    if (done_tok) break;
                  }
                  if (!done_tok && !emitted.empty()) s.next_tok = emitted.back();
                  if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
                    forget_page(sid);
                  }
                }
              } else {
                const int32_t feed_tok = s.next_tok;
                const int32_t one[1] = {feed_tok};
                const bool force_close = should_force_think_close_now(s);
                const bool need_logits = !force_close &&
                    (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
                std::vector<int32_t> am;
                std::vector<float> logits;
                const auto t_pl0 = std::chrono::steady_clock::now();
                bool ok = engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, gerr);
                if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                  gerr.clear();
                  ok = engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, gerr);
                }
                if (!ok) {
                  fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
                } else {
                  const double pl_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - t_pl0)
                                           .count();
                  if (pl_ms > 0.0) {
                    read_ledger_.on_decode_wave(pl_ms, 1000.0 / pl_ms, eff_read_floor);
                  }
                  if (wait_b4_plain) {
                    s.b4_costs.settle_split(1, 1, b4_draft_ms, std::max(0.001, pl_ms));
                  }
                  s.carry_state.clear();
                  s.cached_tokens.push_back(feed_tok);
                  const int32_t tok_out = force_close
                                              ? force_think_close_token(s)
                                              : (need_logits ? sample_with_tool_choice(s, logits) : am[0]);
                  bool done_tok = false;
                  handle_emitted_token(sid, tok_out, done_tok);
                  if (!done_tok) s.next_tok = tok_out;
                }
              }
            }
          }
          s.last_active = clock_now();
        } else {
          // Multi-slot continuous batching: NEVER serialize slots through single-slot SoloSpec
          // when K > 1; batch all active decode slots together into ONE forward_decode_slots call!
          std::vector<int32_t> run_sids;
          std::vector<int32_t> run_toks;
          run_sids.reserve(decode_sids.size());
          run_toks.reserve(decode_sids.size());
          bool any_sampled = false;
          for (int32_t sid : decode_sids) {
            auto& s = slots_[static_cast<size_t>(sid)];
            if (is_req_cancelled(s.req)) {
              finish_slot(sid, "stop");
              continue;
            }
            if (engine_.slot_pos(sid) + 1 >= opts_.ctx) {
              finish_slot(sid, "length");
              continue;
            }
            run_sids.push_back(sid);
            run_toks.push_back(s.next_tok);
            if (!should_force_think_close_now(s) &&
                (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement())) {
              any_sampled = true;
            }
          }
          if (!run_sids.empty()) {
            const int32_t B = static_cast<int32_t>(run_sids.size());
            auto slot_tc_safe_for_batched = [&](const SlotRuntime& s) -> bool {
              return !s.req->sp.needs_tool_enforcement() ||
                     (s.req->sp.tool_choice == ToolChoiceMode::Auto &&
                      s.tc_state == TcState::InThinkAuto);
            };

            // Priority 1: Multi-slot batched DFlash-2 (+ per-slot SAM first on greedy slots)
            bool can_bat_dflash2 = false;
            int32_t bat_df_w = 0;
            if (engine_.has_dflash2() && engine_.supports_batched_verify() &&
                opts_.dflash_max_batch >= 2 && B >= 2 && B <= opts_.dflash_max_batch) {
              const int32_t max_cfg_w = std::min<int32_t>({
                  opts_.dflash_batch_block,
                  engine_.dflash2_config().block_size,
                  kps::keel::NemoChonkAqlEngine::kMaxBatchedVerifyW,
                  kps::keel::NemoChonkAqlEngine::kMaxVerifyW});
              const int32_t max_batch_w = opts_.max_batch / B;
              bat_df_w = std::min(max_cfg_w, max_batch_w);
              can_bat_dflash2 = (bat_df_w >= 2);
              if (can_bat_dflash2) {
                for (int32_t sid : run_sids) {
                  const auto& s = slots_[static_cast<size_t>(sid)];
                  if (!engine_.slot_dflash2_synced(sid) ||
                      !slot_tc_safe_for_batched(s) ||
                      thinking_steps_until_forced_close(s) <= bat_df_w ||
                      engine_.slot_pos(sid) + bat_df_w + 1 > opts_.ctx) {
                    can_bat_dflash2 = false;
                    break;
                  }
                }
              }
            }

            // Priority 2: Multi-slot per-slot SAM on greedy waves (C=2..4) when DFlash-2 is not active
            bool can_bat_sam = false;
            std::vector<std::vector<int32_t>> sam_bat_drafts;
            int32_t sam_bat_w = 0;
            if (!can_bat_dflash2 && opts_.sam_enabled && engine_.supports_batched_verify() &&
                B >= 2 && B <= 4 && !any_sampled) {
              const int32_t max_sam_w = std::min<int32_t>(
                  kps::keel::NemoChonkAqlEngine::kMaxBatchedVerifyW, opts_.max_batch / B);
              const int32_t max_sam_d = max_sam_w - 1;
              if (max_sam_d >= sam_policy_.min_draft) {
                sam_bat_drafts.resize(static_cast<size_t>(B));
                bool all_matched = true;
                int32_t max_d = 0;
                for (int32_t b = 0; b < B; ++b) {
                  auto& s = slots_[static_cast<size_t>(run_sids[static_cast<size_t>(b)])];
                  if (!slot_tc_safe_for_batched(s) ||
                      thinking_steps_until_forced_close(s) <= max_sam_w ||
                      engine_.slot_pos(run_sids[static_cast<size_t>(b)]) + max_sam_w + 1 > opts_.ctx) {
                    all_matched = false;
                    break;
                  }
                  const int32_t rem_gen =
                      s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens) - 1;
                  const int32_t cap_b = std::min(max_sam_d, rem_gen);
                  int tier = -1;
                  const int32_t n_sam = propose_sam_draft_for_slot(
                      s, cap_b, sam_policy_.min_draft, /*allow_global_sam=*/false,
                      sam_bat_drafts[static_cast<size_t>(b)], tier);
                  if (n_sam < sam_policy_.min_draft) {
                    all_matched = false;
                    break;
                  }
                  max_d = std::max(max_d, n_sam);
                }
                if (all_matched && max_d >= sam_policy_.min_draft) {
                  can_bat_sam = true;
                  sam_bat_w = 1 + max_d;
                }
              }
            }

            // Priority 3: Multi-slot batched blk.40 MTP (fallback when DFlash-2 / SAM not eligible)
            int32_t bat_mtp_d = 0;
            if (!can_bat_dflash2 && !can_bat_sam &&
                engine_.supports_batched_mtp() && opts_.mtp_depth > 0 && B >= 2) {
              if (opts_.mtp_batch_depth >= 0) {
                bat_mtp_d = std::min<int32_t>(opts_.mtp_batch_depth, 3);
              } else {
                const std::string_view bname(engine_.backend_name());
                const bool can_auto_gate_mtp =
                    ((bname == "catalyst-aql" || bname == "catalyst-cuda") &&
                     engine_.supports_slots_minp()) ||
                    (bname == "catalyst-metal" && engine_.has_metal_fitq2_grouped_active_m16());
                if (B <= 4 || !can_auto_gate_mtp) {
                  bat_mtp_d = std::min<int32_t>(opts_.mtp_depth, 1);
                } else if (B <= 16 && mtp_auto_gate_.should_use_mtp(B)) {
                  bat_mtp_d = std::min<int32_t>(opts_.mtp_depth, 1);
                }
              }
            }
            bool can_bat_mtp =
                (bat_mtp_d > 0) &&
                (static_cast<int64_t>(run_sids.size()) * static_cast<int64_t>(bat_mtp_d + 1) <=
                 static_cast<int64_t>(opts_.max_batch));
            if (can_bat_mtp) {
              for (int32_t sid : run_sids) {
                const auto& s = slots_[static_cast<size_t>(sid)];
                if (!slot_tc_safe_for_batched(s) ||
                    thinking_steps_until_forced_close(s) <= bat_mtp_d + 1 ||
                    engine_.slot_pos(sid) + bat_mtp_d + 2 > opts_.ctx) {
                  can_bat_mtp = false;
                  break;
                }
              }
            }
            if (can_bat_dflash2) {
              bool ok = decode_slots_with_dflash2(run_sids, bat_df_w, gerr);
              if (!ok && is_oom_error(gerr) && try_evict_lru_cached()) {
                gerr.clear();
                ok = decode_slots_with_dflash2(run_sids, bat_df_w, gerr);
              }
              if (!ok) {
                const int code = is_oom_error(gerr) ? 507 : 500;
                for (int32_t sid : run_sids) fail_slot(sid, gerr, code);
              }
            } else if (can_bat_sam) {
              bool ok = decode_slots_with_sam(run_sids, sam_bat_w, sam_bat_drafts, gerr);
              if (!ok && is_oom_error(gerr) && try_evict_lru_cached()) {
                gerr.clear();
                ok = decode_slots_with_sam(run_sids, sam_bat_w, sam_bat_drafts, gerr);
              }
              if (!ok) {
                const int code = is_oom_error(gerr) ? 507 : 500;
                for (int32_t sid : run_sids) fail_slot(sid, gerr, code);
              }
            } else if (can_bat_mtp) {
              bool ok = decode_slots_with_mtp(run_sids, bat_mtp_d, gerr);
              if (!ok && is_oom_error(gerr) && try_evict_lru_cached()) {
                gerr.clear();
                ok = decode_slots_with_mtp(run_sids, bat_mtp_d, gerr);
              }
              if (!ok) {
                const int code = is_oom_error(gerr) ? 507 : 500;
                for (int32_t sid : run_sids) fail_slot(sid, gerr, code);
              }
            } else {
              std::vector<int32_t> am;
              std::vector<std::vector<float>> all_logits;
              std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> all_minp;
              bool use_slots_minp = any_sampled && engine_.supports_slots_minp();
              std::vector<float> slot_deltas;
              if (use_slots_minp) {
                slot_deltas.resize(run_sids.size(), 1.0f);
                for (size_t i = 0; i < run_sids.size(); ++i) {
                  const auto& s = slots_[static_cast<size_t>(run_sids[i])];
                  const bool force_close = should_force_think_close_now(s);
                  if (force_close || s.req->sp.temperature <= 0.0) {
                    if (!force_close && s.req->sp.needs_tool_enforcement()) {
                      use_slots_minp = false;
                      break;
                    }
                    slot_deltas[i] = 1.0f;
                  } else if (s.req->sp.needs_tool_enforcement() ||
                             !(s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0)) {
                    use_slots_minp = false;
                    break;
                  } else {
                    slot_deltas[i] = compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p);
                  }
                }
              }
              const auto t_bat0 = std::chrono::steady_clock::now();
              bool ok = use_slots_minp
                            ? engine_.forward_decode_slots_minp(run_sids, run_toks, slot_deltas, am, all_minp, gerr)
                            : engine_.forward_decode_slots(run_sids, run_toks, am,
                                                           any_sampled ? &all_logits : nullptr, gerr);
              if (!ok && is_oom_error(gerr) && try_evict_lru_cached()) {
                gerr.clear();
                ok = use_slots_minp
                         ? engine_.forward_decode_slots_minp(run_sids, run_toks, slot_deltas, am, all_minp, gerr)
                         : engine_.forward_decode_slots(run_sids, run_toks, am,
                                                        any_sampled ? &all_logits : nullptr, gerr);
              }
              if (!ok) {
                const int code = is_oom_error(gerr) ? 507 : 500;
                for (int32_t sid : run_sids) fail_slot(sid, gerr, code);
              } else {
                const double bat_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t_bat0)
                                          .count();
                if (bat_ms > 0.0) {
                  const double step_tps = 1000.0 / bat_ms;
                  read_ledger_.on_decode_wave(bat_ms, step_tps, eff_read_floor);
                  if (run_sids.size() >= 5 && run_sids.size() <= 16) {
                    mtp_auto_gate_.record(static_cast<int32_t>(run_sids.size()), /*used_mtp=*/false,
                                          bat_ms, run_sids.size());
                  }
                  if (run_sids.size() >= 2) {
                    if (ema_batched_slot_tps_ <= 0.0) {
                      ema_batched_slot_tps_ = step_tps;
                      ema_batched_k_ = static_cast<double>(run_sids.size());
                    } else {
                      ema_batched_slot_tps_ = 0.3 * step_tps + 0.7 * ema_batched_slot_tps_;
                      ema_batched_k_ = 0.3 * static_cast<double>(run_sids.size()) + 0.7 * ema_batched_k_;
                    }
                  }
                }
                for (size_t i = 0; i < run_sids.size(); ++i) {
                  const int32_t sid = run_sids[i];
                  auto& s = slots_[static_cast<size_t>(sid)];
                  s.cached_tokens.push_back(run_toks[i]);
                  const bool force_close = should_force_think_close_now(s);
                  const bool need_logits = !force_close &&
                      (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
                  int32_t tok_out = am[i];
                  if (force_close) {
                    tok_out = force_think_close_token(s);
                  } else if (need_logits) {
                    if (use_slots_minp) {
                      int32_t best_p = 0;
                      build_filtered_probs_from_minp(
                          s.req->sp, all_minp[i], engine_.arch().vocab_size, mtp_scratch_p_, best_p);
                      tok_out = sample_from_sparse_probs(mtp_scratch_p_, best_p, s.rng);
                    } else {
                      tok_out = sample_with_tool_choice(s, all_logits[i]);
                    }
                  }
                  bool done_tok = false;
                  handle_emitted_token(sid, tok_out, done_tok);
                  if (!done_tok) s.next_tok = tok_out;
                  s.last_active = clock_now();
                }
              }
            }
          }
        }
      }

      refresh_snapshot();
    }
    refresh_snapshot();
  }

  int32_t propose_sam_draft_for_slot(
      SlotRuntime& s,
      int32_t cap,
      int32_t min_draft,
      bool allow_global_sam,
      std::vector<int32_t>& out_drafts,
      int& out_tier) {
    out_drafts.clear();
    out_tier = -1;
    if (cap < min_draft) return 0;
    const int32_t V = engine_.arch().vocab_size;
    const bool sam_warm = (s.draft_hit_streak > 0) || s.post_think_burst;
    const int32_t sam_min_match = sam_policy_.min_match_for(s.in_think, sam_warm);
    auto is_stop_fn = [&](int32_t t) { return kps::keel::is_eog(tok_, static_cast<uint64_t>(t)); };

    if (opts_.sam_enabled && s.history.size() >= static_cast<size_t>(sam_min_match + 1)) {
      s.local_sam.sync_history(s.history);
      int32_t match_len = 0;
      const int32_t n_sam = s.local_sam.propose_self_suffix(
          sam_min_match, cap, V, out_drafts, &match_len, is_stop_fn);
      if (n_sam >= min_draft) {
        out_tier = 4;
        return n_sam;
      }
      out_drafts.clear();
    }
    if (allow_global_sam && global_sam_pool_ && !s.in_think &&
        !(s.req->sp.seeded && s.req->sp.temperature > 0.0)) {
      int32_t match_len = 0;
      const int32_t n_gsam = global_sam_pool_->propose(
          s.history, s.owner, sam_policy_.cold_min_match, cap, V,
          out_drafts, &match_len, is_stop_fn);
      if (n_gsam >= min_draft) {
        out_tier = 5;
        return n_gsam;
      }
      out_drafts.clear();
    }
    return 0;
  }

  // Unified 4-tier zero-GPU-draft linear speculative step (Tiers 0..2b -> baked verify_mtp_chain up to W=16):
  //   Tier 0: Grammar-forced deterministic tool-call chain (ForceToolCalls / InToolName)
  //   Tier 1: Prompt verbatim reuse (InkwellPromptIndex::propose_linear)
  //   Tier 2a: Per-slot rolling n-gram table (SlotNgramOps::propose, gated by CpuDraftPolicy)
  //   Tier 2b: Cross-session owner-scoped NgramMapPool::propose_linear
  bool decode_linear_cpu_spec_single(
      int32_t sid,
      std::vector<int32_t>& emitted,
      int32_t& out_proposed,
      int32_t& out_accepted,
      bool& ran_out,
      std::string& err) {
    emitted.clear();
    out_proposed = 0;
    out_accepted = 0;
    ran_out = false;
    auto& s = slots_[static_cast<size_t>(sid)];
    const int32_t base_pos = engine_.active_pos();
    const int32_t rem_ctx = opts_.ctx - base_pos - 2;
    const int32_t rem_gen =
        s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens) - 1;
    const int32_t rem_think =
        (thinking_steps_until_forced_close(s) > 1000000)
            ? rem_gen
            : (thinking_steps_until_forced_close(s) - 2);
    const int32_t max_w = std::min<int32_t>(
        opts_.cpu_draft_max_verify, kps::keel::NemoChonkAqlEngine::kMaxVerifyW);
    const int32_t cap = std::min({
        max_w - 1,
        cpu_draft_policy_.max_draft_for_concurrency(1),
        rem_ctx,
        rem_gen,
        rem_think});
    if (cap < 1) return true;

    const int32_t V = engine_.arch().vocab_size;
    const auto tc_mode = s.req->sp.tool_choice;
    const ToolChoiceNodeState tc_start{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
    std::vector<int32_t> raw_drafts;
    std::vector<int32_t> lin_buf;
    int tier = -1;

    // Tier 0: Grammar-forced deterministic tool-call chain (0 GPU draft cost, 100% accept)
    if (s.req->sp.needs_tool_enforcement()) {
      if (propose_tc_forced_chain(tc_mode, special_, s.tc_trie, tc_start, cap, raw_drafts) >= 1) {
        tier = 0;
      }
    }
    const bool has_df2 = engine_.has_dflash2() && engine_.slot_dflash2_synced(sid);
    const int32_t sam_min_draft = has_df2 ? sam_policy_.dflash_min_draft : sam_policy_.min_draft;
    auto is_stop_fn = [&](int32_t t) { return kps::keel::is_eog(tok_, static_cast<uint64_t>(t)); };

    // Tier 1a & 1b: Per-slot online SAM (+ optional owner-scoped cross-session Global SAM)
    if (tier < 0) {
      propose_sam_draft_for_slot(s, cap, sam_min_draft, /*allow_global_sam=*/true, raw_drafts, tier);
    }
    // Tier 1c: Prompt verbatim reuse (fallback when SAM disabled or shorter prompt-only match)
    if (tier < 0 && opts_.ink_prompt_reuse && !has_df2 && cap >= 3 && !s.req->prompt_tokens.empty()) {
      const int n_p = s.prompt_index.propose_linear(
          s.req->prompt_tokens, s.history, cap, lin_buf, cap + 1);
      if (n_p >= 3 && static_cast<int32_t>(lin_buf.size()) == n_p + 1) {
        raw_drafts.assign(lin_buf.begin() + 1, lin_buf.end());
        tier = 1;
      }
    }
    // Tier 2a: Per-slot rolling n-gram table (skip weak n-gram preempt when DFlash-2 is active)
    if (tier < 0 && opts_.ngram_map_k && !has_df2 && cap >= 2) {
      int32_t first_k = 0;
      const int32_t t2_cap =
          (s.req->sp.temperature > 0.0 && s.draft_hit_streak == 0)
              ? std::min<int32_t>(cap, 4)
              : cap;
      const int32_t n_s = kps::serve::SlotNgramOps::propose(
          s.local_ngram, s.history, t2_cap, V, raw_drafts,
          cpu_draft_policy_.min_n, cpu_draft_policy_.max_n, is_stop_fn, &first_k);
      if (n_s >= 2 && cpu_draft_policy_.should_accept_match(first_k, s.in_think, s.draft_hit_streak)) {
        tier = 2;
      } else {
        raw_drafts.clear();
      }
    }
    // Tier 2b: Cross-session owner-scoped NgramMapPool (skip for seeded sampled calls or when DFlash-2 is active)
    if (tier < 0 && ngram_pool_ && !has_df2 && cap >= 3 && !s.in_think &&
        !(s.req->sp.seeded && s.req->sp.temperature > 0.0)) {
      const int n_m = ngram_pool_->propose_linear(
          s.history, static_cast<int>(s.req->generated_tokens), cap, s.ngram_state, lin_buf, cap + 1);
      if (n_m >= 3 && static_cast<int32_t>(lin_buf.size()) == n_m + 1) {
        raw_drafts.assign(lin_buf.begin() + 1, lin_buf.end());
        tier = 3;
      }
    }

    if (tier > 0 && s.req->sp.needs_tool_enforcement() && !raw_drafts.empty()) {
      filter_tc_draft_prefix(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_start, raw_drafts);
    }
    if (raw_drafts.empty()) return true;

    const int32_t n_draft = static_cast<int32_t>(raw_drafts.size());
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(static_cast<size_t>(n_draft + 1));
    verify_toks.push_back(s.next_tok);
    verify_toks.insert(verify_toks.end(), raw_drafts.begin(), raw_drafts.end());

    // Check if any step along the proposed chain needs tool-choice logit masking.
    bool any_tc_mask = false;
    if (s.req->sp.needs_tool_enforcement()) {
      ToolChoiceNodeState tc_chk = tc_start;
      for (int32_t d = 0; d <= n_draft; ++d) {
        if (tc_state_needs_masking(tc_mode, tc_chk.tc_state)) {
          any_tc_mask = true;
          break;
        }
        if (d < n_draft) {
          tc_chk = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_chk, raw_drafts[static_cast<size_t>(d)]);
        }
      }
    }

    const bool greedy = (s.req->sp.temperature <= 0.0);
    const bool use_gpu_minp =
        !greedy && !any_tc_mask && engine_.supports_minp_extract() &&
        s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0;
    const float minp_delta =
        use_gpu_minp ? compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p) : 1.0f;

    std::vector<int32_t> v_am;
    std::vector<std::vector<float>> v_logits;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> v_minp;
    const auto t_v0 = std::chrono::steady_clock::now();
    if (greedy && !any_tc_mask) {
      if (!engine_.verify_mtp_chain(verify_toks, v_am, nullptr, err)) return false;
    } else if (use_gpu_minp) {
      std::vector<float> v_deltas(verify_toks.size(), minp_delta);
      if (!engine_.verify_mtp_chain_minp(verify_toks, v_deltas, v_am, v_minp, err)) return false;
    } else {
      if (!engine_.verify_mtp_chain(verify_toks, v_am, &v_logits, err)) return false;
    }
    const double v_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_v0)
                            .count();
    s.req->verify_ms += v_ms;
    s.req->decode_steps += 1;

    int32_t n_acc = 0;
    bool hit_eog = false;
    ToolChoiceNodeState tc_cur = tc_start;
    std::vector<SparseProbEntry> q_point(1);

    auto pick_greedy_row = [&](int32_t row_idx, const ToolChoiceNodeState& tc_st) -> int32_t {
      if (!any_tc_mask) return v_am[static_cast<size_t>(row_idx)];
      auto& row = v_logits[static_cast<size_t>(row_idx)];
      apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_st, row);
      return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
    };

    for (int32_t d = 0; d < n_draft; ++d) {
      const int32_t dtok = raw_drafts[static_cast<size_t>(d)];
      int32_t out_tok = 0;
      bool acc = false;
      if (greedy) {
        out_tok = pick_greedy_row(d, tc_cur);
        acc = (out_tok == dtok);
      } else {
        q_point[0] = SparseProbEntry{dtok, 1.0};
        if (use_gpu_minp) {
          int32_t best_p = 0;
          build_filtered_probs_from_minp(
              s.req->sp, v_minp[static_cast<size_t>(d)], V, mtp_scratch_p_, best_p);
          acc = spec_verify_probs_exact(
              s.req->sp, mtp_scratch_p_, best_p, dtok, q_point, s.rng, out_tok, mtp_scratch_diff_);
        } else {
          auto& row = v_logits[static_cast<size_t>(d)];
          if (any_tc_mask) {
            apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_cur, row);
          }
          acc = spec_verify_step_exact(
              s.req->sp, row, dtok, q_point, s.rng, out_tok, mtp_scratch_p_, mtp_scratch_diff_);
        }
      }
      emitted.push_back(out_tok);
      if (s.req->sp.needs_tool_enforcement()) {
        tc_cur = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_cur, out_tok);
      }
      if (acc) {
        ++n_acc;
        if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok))) {
          hit_eog = true;
          break;
        }
      } else {
        break;
      }
    }

    if (n_acc == n_draft && !hit_eog) {
      int32_t bonus_tok = 0;
      if (greedy) {
        bonus_tok = pick_greedy_row(n_draft, tc_cur);
      } else if (use_gpu_minp) {
        int32_t best_b = 0;
        build_filtered_probs_from_minp(
            s.req->sp, v_minp[static_cast<size_t>(n_draft)], V, mtp_scratch_p_, best_b);
        bonus_tok = sample_from_sparse_probs(mtp_scratch_p_, best_b, s.rng);
      } else {
        auto& row = v_logits[static_cast<size_t>(n_draft)];
        if (any_tc_mask) {
          apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_cur, row);
        }
        bonus_tok = sample_logits_host(row, s.req->sp, s.rng);
      }
      emitted.push_back(bonus_tok);
      if (s.req->sp.needs_tool_enforcement()) {
        tc_cur = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_cur, bonus_tok);
      }
    }

    const int32_t n_keep = 1 + n_acc;
    if (!engine_.rollback_mtp_chain(base_pos, n_keep, n_draft + 1, err)) return false;
    // Keep blk.40 sliding-window attention clean after CPU-verified multi-token jump.
    engine_.set_active_mtp_valid_start_public(std::max(0, engine_.active_pos() - 1));

    if (s.req->sp.needs_tool_enforcement()) {
      s.tc_state = tc_cur.tc_state;
      s.tc_trie_node = tc_cur.tc_trie_node;
    }
    const int gen_after = static_cast<int>(s.req->generated_tokens) + static_cast<int>(emitted.size());
    if (tier == 1) s.prompt_index.settle(n_acc, n_draft, gen_after, max_w);
    if (tier == 3) s.ngram_state.settle(n_acc, n_draft, gen_after, max_w);
    s.draft_hit_streak = (n_acc > 0) ? (s.draft_hit_streak + 1) : 0;

    out_proposed = n_draft;
    out_accepted = n_acc;
    ran_out = true;
    return true;
  }

  int32_t effective_dflash2_block(const SlotRuntime* slot = nullptr) const noexcept {
    if (!engine_.has_dflash2()) return 0;
    const int32_t cfg_b = std::min<int32_t>(
        engine_.dflash2_config().block_size, kps::keel::NemoChonkAqlEngine::kMaxVerifyW);
    if (opts_.dflash_block_auto && slot != nullptr) {
      if (slot->post_think_burst || slot->df_al_ema >= 4.5) return std::min<int32_t>(cfg_b, 16);
      if (slot->df_al_ema >= 3.4) return std::min<int32_t>(cfg_b, 12);
      if (slot->df_al_ema >= 2.5) return std::min<int32_t>(cfg_b, 8);
      return std::min<int32_t>(cfg_b, 5);
    }
    if (opts_.dflash_block_size >= 2) {
      return std::min<int32_t>(opts_.dflash_block_size, cfg_b);
    }
    return cfg_b;
  }

  // Single-slot 5-layer pure-SWA DFlash-2 branching tree verify step (greedy AND lossless Coupled Gumbel-Max).
  // Builds an N <= 32 rooted tree from the CandidateSelector lattice, verifies all N nodes in ONE
  // forward_trunk_tree pass, commits the winning path (GDP + DSA KV), and compacts+commits kept DFlash-2 taps.
  bool decode_dflash2_tree_single(
      int32_t sid,
      std::vector<int32_t>& emitted,
      kps::keel::NemoChonkStepStats& stats,
      std::string& err) {
    emitted.clear();
    stats = {};
    auto& s = slots_[static_cast<size_t>(sid)];
    const int32_t base_pos = engine_.active_pos();
    const int32_t rem_ctx_nodes = opts_.ctx - base_pos;
    const int32_t rem_gen =
        s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens) - 1;
    const int32_t rem_think =
        (thinking_steps_until_forced_close(s) > 1000000)
            ? rem_gen
            : (thinking_steps_until_forced_close(s) - 2);
    const bool is_auto_tree = opts_.dflash_tree_auto();
    auto adaptive_cfg = is_auto_tree
                            ? engine_.adaptive_dflash2_tree_config(
                                  static_cast<float>(opts_.dflash_tree_min_prob))
                            : kps::keel::muse_tree::AdaptiveTreeConfig{};
    int32_t tree_budget_cap = opts_.dflash_tree_nodes;
    if (is_auto_tree) {
      tree_budget_cap = kps::keel::muse_tree::adaptive_tree_draft_budget(
          adaptive_cfg, s.df_al_ema, s.post_think_burst);
      adaptive_cfg.burst_max_nodes = std::min(adaptive_cfg.burst_max_nodes, tree_budget_cap);
    }
    const int32_t max_nodes = std::min({
        tree_budget_cap,
        kps::keel::NemoChonkAqlEngine::kMaxTreeNodes,
        rem_ctx_nodes});
    const int32_t df_max_draft = std::max(1, engine_.dflash2_config().block_size - 1);
    const int32_t n_draft_req = std::min({
        df_max_draft,
        kps::keel::NemoChonkAqlEngine::kMaxVerifyW - 1,
        max_nodes - 1,
        rem_ctx_nodes - 1,
        rem_gen,
        rem_think});

    auto fallback_plain_one = [&]() -> bool {
      std::vector<int32_t> am;
      std::vector<float> logits;
      const int32_t one[1] = {s.next_tok};
      const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
      if (!engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, err)) return false;
      emitted.push_back(need_logits ? sample_with_tool_choice(s, logits) : am[0]);
      stats.tokens_emitted = 1;
      return true;
    };

    if (max_nodes < 2 || n_draft_req < 1) {
      return fallback_plain_one();
    }

    const int32_t V = engine_.arch().vocab_size;
    const bool greedy = (s.req->sp.temperature <= 0.0 || s.req->sp.min_p >= 1.0);
    const auto tc_mode = s.req->sp.tool_choice;
    const ToolChoiceNodeState tc_start{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
    const bool use_gpu_minp =
        !greedy && !s.req->sp.needs_tool_enforcement() && engine_.supports_minp_extract() &&
        s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0;
    const float minp_delta =
        use_gpu_minp ? compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p) : 1.0f;
    const uint64_t gumbel_seed = greedy ? 0ull : s.rng();

    const auto t_df_d0 = std::chrono::steady_clock::now();
    kps::keel::NemoChonkAqlEngine::DFlash2SelectorCandidates sel_cand{};
    if (!engine_.dflash2_draft_block_selector(s.next_tok, n_draft_req, sel_cand, err)) {
      return false;
    }

    kps::keel::muse_tree::MuseTreeBuildParams tparams{};
    tparams.max_nodes = max_nodes;
    tparams.greedy = greedy;
    tparams.coupled_gumbel = !greedy;
    tparams.temperature = static_cast<float>(std::max(1e-4, s.req->sp.temperature));
    tparams.edge_sigma = static_cast<float>(opts_.dflash_tree_sigma);
    tparams.top_p = static_cast<float>(s.req->sp.top_p);
    tparams.min_p = static_cast<float>(s.req->sp.min_p);
    tparams.gumbel_seed = gumbel_seed;
    if (is_auto_tree) {
      tparams.reserve_spine = false;
      tparams.adaptive = adaptive_cfg;
    } else {
      tparams.reserve_spine = true;
      if (opts_.dflash_tree_min_prob > 0.0) {
        tparams.adaptive.profile = kps::keel::muse_tree::AdaptiveTreeProfile::Off;
        tparams.adaptive.min_nodes = std::min<int32_t>(3, max_nodes);
        tparams.adaptive.min_node_prob = static_cast<float>(opts_.dflash_tree_min_prob);
      }
    }

    kps::keel::muse_tree::MuseTreePlan plan{};
    const bool built = engine_.build_dflash2_selector_tree(
        sel_cand, s.next_tok, base_pos, n_draft_req, tparams, plan);
    s.req->draft_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_df_d0)
                           .count();
    if (!built || plan.n_nodes < 2) {
      return fallback_plain_one();
    }

    const int32_t N = plan.n_nodes;
    s.df_tree_last_nodes = N;
    s.df_tree_nodes_sum += static_cast<uint64_t>(N);
    s.df_tree_steps += 1;
    total_df_tree_steps_.fetch_add(1, std::memory_order_relaxed);
    total_df_tree_nodes_sum_.fetch_add(static_cast<uint64_t>(N), std::memory_order_relaxed);
    last_df_tree_nodes_.store(N, std::memory_order_relaxed);
    stats.mtp_proposed = N - 1;
    std::vector<int32_t> tree_tokens(static_cast<size_t>(N));
    std::vector<int32_t> parent_idx(static_cast<size_t>(N));
    std::vector<uint32_t> ancestry_mask(static_cast<size_t>(N));
    for (int32_t u = 0; u < N; ++u) {
      tree_tokens[static_cast<size_t>(u)] = plan.token_ids[static_cast<size_t>(u)];
      parent_idx[static_cast<size_t>(u)] = plan.parent_idx[static_cast<size_t>(u)];
      ancestry_mask[static_cast<size_t>(u)] =
          static_cast<uint32_t>(plan.ancestry_mask[static_cast<size_t>(u)]);
    }

    std::array<ToolChoiceNodeState, kps::keel::NemoChonkAqlEngine::kMaxTreeNodes> node_tc{};
    bool any_tc_mask = false;
    if (s.req->sp.needs_tool_enforcement()) {
      node_tc[0] = tc_start;
      any_tc_mask = tc_state_needs_masking(tc_mode, node_tc[0].tc_state);
      for (int32_t u = 1; u < N; ++u) {
        node_tc[static_cast<size_t>(u)] = advance_tc_node_state(
            tc_mode, special_, s.tc_trie,
            node_tc[static_cast<size_t>(plan.parent_idx[static_cast<size_t>(u)])],
            plan.token_ids[static_cast<size_t>(u)]);
        if (tc_state_needs_masking(tc_mode, node_tc[static_cast<size_t>(u)].tc_state)) {
          any_tc_mask = true;
        }
      }
    }

    std::vector<int32_t> v_am;
    std::vector<std::vector<float>> v_logits;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> v_minp;
    const auto t_df_v0 = std::chrono::steady_clock::now();
    if (greedy && !any_tc_mask) {
      if (!engine_.forward_trunk_tree(
              tree_tokens, parent_idx, ancestry_mask, v_am, nullptr, nullptr, err)) {
        return false;
      }
    } else if (!greedy && use_gpu_minp && !any_tc_mask) {
      std::vector<float> v_deltas(static_cast<size_t>(N), minp_delta);
      if (!engine_.forward_trunk_tree(
              tree_tokens, parent_idx, ancestry_mask, v_am, nullptr, nullptr, err,
              v_deltas, &v_minp)) {
        return false;
      }
    } else {
      if (!engine_.forward_trunk_tree(
              tree_tokens, parent_idx, ancestry_mask, v_am, &v_logits, nullptr, err)) {
        return false;
      }
    }
    s.req->verify_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_df_v0)
                            .count();
    s.req->decode_steps += 1;

    const int32_t max_emit = std::max<int32_t>(
        1, s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens));
    std::vector<int32_t> accepted_path;
    accepted_path.reserve(static_cast<size_t>(N));
    accepted_path.push_back(0);
    int32_t cur = 0;
    int32_t n_acc = 0;
    ToolChoiceNodeState tc_cur = tc_start;

    while (true) {
      int32_t out_tok = 0;
      if (greedy) {
        if (!any_tc_mask) {
          out_tok = v_am[static_cast<size_t>(cur)];
        } else {
          auto& row = v_logits[static_cast<size_t>(cur)];
          apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, node_tc[static_cast<size_t>(cur)], row);
          out_tok = static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        }
      } else if (use_gpu_minp && !any_tc_mask) {
        int32_t best_p = 0;
        build_filtered_probs_from_minp(
            s.req->sp, v_minp[static_cast<size_t>(cur)], V, mtp_scratch_p_, best_p);
        out_tok = sample_coupled_gumbel_from_sparse_probs(
            mtp_scratch_p_, best_p, gumbel_seed, plan.logical_pos[static_cast<size_t>(cur)] + 1);
      } else {
        auto& row = v_logits[static_cast<size_t>(cur)];
        if (any_tc_mask) {
          apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, node_tc[static_cast<size_t>(cur)], row);
        }
        int32_t best_p = 0;
        build_filtered_probs(s.req->sp, row, mtp_scratch_p_, best_p);
        out_tok = sample_coupled_gumbel_from_sparse_probs(
            mtp_scratch_p_, best_p, gumbel_seed, plan.logical_pos[static_cast<size_t>(cur)] + 1);
      }

      emitted.push_back(out_tok);
      if (s.req->sp.needs_tool_enforcement()) {
        tc_cur = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_cur, out_tok);
      }
      if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok)) ||
          static_cast<int32_t>(emitted.size()) >= max_emit) {
        break;
      }
      const int32_t child = plan.find_child_by_token(cur, out_tok);
      if (child >= 0 && static_cast<int32_t>(accepted_path.size()) < N) {
        accepted_path.push_back(child);
        ++n_acc;
        cur = child;
      } else {
        break;
      }
    }

    if (!engine_.commit_tree_path(base_pos, accepted_path, {}, err)) return false;
    if (!engine_.compact_and_commit_dflash2_tree_taps(accepted_path, err)) return false;
    engine_.set_active_mtp_valid_start_public(std::max(0, engine_.active_pos() - 1));
    if (s.req->sp.needs_tool_enforcement()) {
      s.tc_state = tc_cur.tc_state;
      s.tc_trie_node = tc_cur.tc_trie_node;
    }
    const int32_t n_keep = static_cast<int32_t>(accepted_path.size());
    s.df_al_ema = 0.25 * static_cast<double>(n_keep) + 0.75 * s.df_al_ema;
    s.post_think_burst = false;
    stats.mtp_accepted = n_acc;
    stats.tokens_emitted = static_cast<int32_t>(emitted.size());
    return true;
  }

  // Shared per-slot DFlash-2 draft proposer (greedy, CandidateSelector, GPU min_p, or dense logits).
  // Composed by both decode_dflash2_single and decode_slots_with_dflash2.
  bool draft_dflash2_for_slot(
      int32_t sid,
      int32_t n_draft_req,
      bool use_gpu_minp,
      float minp_delta,
      std::vector<int32_t>& raw_drafts,
      std::vector<std::vector<SparseProbEntry>>& draft_qs,
      std::string& err) {
    raw_drafts.clear();
    draft_qs.clear();
    auto& s = slots_[static_cast<size_t>(sid)];
    engine_.select_slot(sid);

    const int32_t V = engine_.arch().vocab_size;
    const bool greedy = (s.req->sp.temperature <= 0.0);
    const bool use_d2t = engine_.mtp_draft_vocab_active();
    const auto tc_mode = s.req->sp.tool_choice;
    const ToolChoiceNodeState tc_start{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};

    if (greedy) {
      if (!engine_.dflash2_draft_block(s.next_tok, n_draft_req, raw_drafts, nullptr, err)) {
        return false;
      }
      if (s.req->sp.needs_tool_enforcement() && !raw_drafts.empty()) {
        filter_tc_draft_prefix(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_start, raw_drafts);
      }
      return true;
    }

    if (engine_.has_dflash2_selector()) {
      kps::keel::NemoChonkAqlEngine::DFlash2SelectorCandidates sel_cand{};
      if (!engine_.dflash2_draft_block_selector(s.next_tok, n_draft_req, sel_cand, err)) {
        return false;
      }
      draft_qs.resize(static_cast<size_t>(n_draft_req));
      raw_drafts.reserve(static_cast<size_t>(n_draft_req));
      std::vector<int32_t> cand_ids, legal_ids;
      std::vector<float> cand_logits, legal_logits;
      int32_t prev_tok = s.next_tok;
      ToolChoiceNodeState tc_sel = tc_start;
      for (int32_t d = 0; d < n_draft_req; ++d) {
        const int32_t cnt = engine_.dflash2_selector_score_slot(sel_cand, d, prev_tok, cand_ids, cand_logits);
        if (cnt <= 0) break;
        std::span<const int32_t> use_ids(cand_ids.data(), static_cast<size_t>(cnt));
        std::span<const float> use_logits(cand_logits.data(), static_cast<size_t>(cnt));
        if (s.req->sp.needs_tool_enforcement()) {
          legal_ids.clear();
          legal_logits.clear();
          for (int32_t k = 0; k < cnt; ++k) {
            if (is_tc_token_allowed(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_sel, cand_ids[static_cast<size_t>(k)])) {
              legal_ids.push_back(cand_ids[static_cast<size_t>(k)]);
              legal_logits.push_back(cand_logits[static_cast<size_t>(k)]);
            }
          }
          if (legal_ids.empty()) break;
          use_ids = legal_ids;
          use_logits = legal_logits;
        }
        int32_t best_q = 0;
        build_filtered_probs_from_candidates(
            s.req->sp, use_ids, use_logits, V, draft_qs[static_cast<size_t>(d)], best_q);
        const int32_t chosen = sample_from_sparse_probs(draft_qs[static_cast<size_t>(d)], best_q, s.draft_rng);
        raw_drafts.push_back(chosen);
        prev_tok = chosen;
        if (s.req->sp.needs_tool_enforcement()) {
          tc_sel = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_sel, chosen);
        }
      }
      draft_qs.resize(raw_drafts.size());
      return true;
    }

    draft_qs.resize(static_cast<size_t>(n_draft_req));
    raw_drafts.reserve(static_cast<size_t>(n_draft_req));
    if (use_gpu_minp) {
      std::vector<int32_t> dummy_am;
      std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> d_minp;
      if (!engine_.dflash2_draft_block_minp(
              s.next_tok, n_draft_req, minp_delta, dummy_am, d_minp, err)) {
        return false;
      }
      for (int32_t d = 0; d < n_draft_req; ++d) {
        int32_t best_q = 0;
        build_filtered_probs_from_minp(
            s.req->sp, d_minp[static_cast<size_t>(d)], V, draft_qs[static_cast<size_t>(d)], best_q,
            use_d2t ? &engine_.mtp_draft_vocab_ids() : nullptr);
        raw_drafts.push_back(sample_from_sparse_probs(draft_qs[static_cast<size_t>(d)], best_q, s.draft_rng));
      }
      return true;
    }

    std::vector<int32_t> dummy_am;
    std::vector<std::vector<float>> d_logits;
    if (!engine_.dflash2_draft_block(s.next_tok, n_draft_req, dummy_am, &d_logits, err)) {
      return false;
    }
    for (int32_t d = 0; d < n_draft_req; ++d) {
      int32_t best_q = 0;
      build_filtered_probs(s.req->sp, d_logits[static_cast<size_t>(d)], draft_qs[static_cast<size_t>(d)], best_q);
      if (use_d2t) {
        remap_sparse_probs_d2t(draft_qs[static_cast<size_t>(d)], best_q, engine_.mtp_draft_vocab_ids());
      }
      raw_drafts.push_back(sample_from_sparse_probs(draft_qs[static_cast<size_t>(d)], best_q, s.draft_rng));
    }
    if (s.req->sp.needs_tool_enforcement() && !raw_drafts.empty()) {
      filter_tc_draft_prefix(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_start, raw_drafts);
      draft_qs.resize(raw_drafts.size());
    }
    return true;
  }

  // Single-slot 5-layer pure-SWA DFlash-2 speculative step (greedy AND lossless sampled).
  // Drafts B-1 tokens in ONE 5-layer DFlash-2 forward pass, verifies [anchor, d_1..d_{B-1}]
  // in ONE baked trunk pass (W <= 16), rolls back rejected suffix, and auto-commits kept taps.
  bool decode_dflash2_single(
      int32_t sid,
      std::vector<int32_t>& emitted,
      kps::keel::NemoChonkStepStats& stats,
      std::string& err) {
    if (opts_.dflash_tree_enabled() && engine_.has_dflash2_selector()) {
      return decode_dflash2_tree_single(sid, emitted, stats, err);
    }
    emitted.clear();
    stats = {};
    auto& s = slots_[static_cast<size_t>(sid)];
    const int32_t base_pos = engine_.active_pos();
    const int32_t eff_block = effective_dflash2_block(&s);
    const int32_t rem_ctx = opts_.ctx - base_pos - 2;
    const int32_t rem_gen =
        s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens) - 1;
    const int32_t rem_think =
        (thinking_steps_until_forced_close(s) > 1000000)
            ? rem_gen
            : (thinking_steps_until_forced_close(s) - 2);
    const int32_t n_draft_req = std::min({
        eff_block - 1,
        kps::keel::NemoChonkAqlEngine::kMaxVerifyW - 1,
        rem_ctx,
        rem_gen,
        rem_think});
    if (n_draft_req < 1) {
      std::vector<int32_t> am;
      std::vector<float> logits;
      const int32_t one[1] = {s.next_tok};
      const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
      if (!engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, err)) return false;
      emitted.push_back(need_logits ? sample_with_tool_choice(s, logits) : am[0]);
      stats.tokens_emitted = 1;
      return true;
    }

    const int32_t V = engine_.arch().vocab_size;
    const bool greedy = (s.req->sp.temperature <= 0.0);
    const auto tc_mode = s.req->sp.tool_choice;
    const ToolChoiceNodeState tc_start{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};

    std::vector<int32_t> raw_drafts;
    std::vector<std::vector<SparseProbEntry>> draft_qs;
    const bool use_gpu_minp =
        !greedy && !s.req->sp.needs_tool_enforcement() && engine_.supports_minp_extract() &&
        s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0;
    const float minp_delta =
        use_gpu_minp ? compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p) : 1.0f;

    const auto t_df_d0 = std::chrono::steady_clock::now();
    if (!draft_dflash2_for_slot(sid, n_draft_req, use_gpu_minp, minp_delta, raw_drafts, draft_qs, err)) {
      return false;
    }
    s.req->draft_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_df_d0)
                           .count();

    if (raw_drafts.empty()) {
      std::vector<int32_t> am;
      std::vector<float> logits;
      const int32_t one[1] = {s.next_tok};
      const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
      if (!engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, err)) return false;
      emitted.push_back(need_logits ? sample_with_tool_choice(s, logits) : am[0]);
      stats.tokens_emitted = 1;
      return true;
    }

    const int32_t n_draft = static_cast<int32_t>(raw_drafts.size());
    stats.mtp_proposed = n_draft;
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(static_cast<size_t>(n_draft + 1));
    verify_toks.push_back(s.next_tok);
    verify_toks.insert(verify_toks.end(), raw_drafts.begin(), raw_drafts.end());

    bool any_tc_mask = false;
    if (s.req->sp.needs_tool_enforcement()) {
      ToolChoiceNodeState tc_chk = tc_start;
      for (int32_t d = 0; d <= n_draft; ++d) {
        if (tc_state_needs_masking(tc_mode, tc_chk.tc_state)) {
          any_tc_mask = true;
          break;
        }
        if (d < n_draft) {
          tc_chk = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_chk, raw_drafts[static_cast<size_t>(d)]);
        }
      }
    }

    std::vector<int32_t> v_am;
    std::vector<std::vector<float>> v_logits;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> v_minp;
    const auto t_df_v0 = std::chrono::steady_clock::now();
    if (greedy && !any_tc_mask) {
      if (!engine_.verify_mtp_chain(verify_toks, v_am, nullptr, err)) return false;
    } else if (use_gpu_minp && !any_tc_mask) {
      std::vector<float> v_deltas(verify_toks.size(), minp_delta);
      if (!engine_.verify_mtp_chain_minp(verify_toks, v_deltas, v_am, v_minp, err)) return false;
    } else {
      if (!engine_.verify_mtp_chain(verify_toks, v_am, &v_logits, err)) return false;
    }
    s.req->verify_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_df_v0)
                            .count();
    s.req->decode_steps += 1;

    int32_t n_acc = 0;
    bool hit_eog = false;
    ToolChoiceNodeState tc_cur = tc_start;

    auto pick_greedy_row = [&](int32_t row_idx, const ToolChoiceNodeState& tc_st) -> int32_t {
      if (!any_tc_mask) return v_am[static_cast<size_t>(row_idx)];
      auto& row = v_logits[static_cast<size_t>(row_idx)];
      apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_st, row);
      return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
    };

    for (int32_t d = 0; d < n_draft; ++d) {
      const int32_t dtok = raw_drafts[static_cast<size_t>(d)];
      int32_t out_tok = 0;
      bool acc = false;
      if (greedy) {
        out_tok = pick_greedy_row(d, tc_cur);
        acc = (out_tok == dtok);
      } else if (use_gpu_minp && !any_tc_mask) {
        int32_t best_p = 0;
        build_filtered_probs_from_minp(
            s.req->sp, v_minp[static_cast<size_t>(d)], V, mtp_scratch_p_, best_p);
        acc = spec_verify_probs_exact(
            s.req->sp, mtp_scratch_p_, best_p, dtok, draft_qs[static_cast<size_t>(d)],
            s.rng, out_tok, mtp_scratch_diff_);
      } else {
        auto& row = v_logits[static_cast<size_t>(d)];
        if (any_tc_mask) {
          apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_cur, row);
        }
        acc = spec_verify_step_exact(
            s.req->sp, row, dtok, draft_qs[static_cast<size_t>(d)],
            s.rng, out_tok, mtp_scratch_p_, mtp_scratch_diff_);
      }
      emitted.push_back(out_tok);
      if (s.req->sp.needs_tool_enforcement()) {
        tc_cur = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_cur, out_tok);
      }
      if (acc) {
        ++n_acc;
        if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok))) {
          hit_eog = true;
          break;
        }
      } else {
        break;
      }
    }

    if (n_acc == n_draft && !hit_eog) {
      int32_t bonus_tok = 0;
      if (greedy) {
        bonus_tok = pick_greedy_row(n_draft, tc_cur);
      } else if (use_gpu_minp && !any_tc_mask) {
        int32_t best_b = 0;
        build_filtered_probs_from_minp(
            s.req->sp, v_minp[static_cast<size_t>(n_draft)], V, mtp_scratch_p_, best_b);
        bonus_tok = sample_from_sparse_probs(mtp_scratch_p_, best_b, s.rng);
      } else {
        auto& row = v_logits[static_cast<size_t>(n_draft)];
        if (any_tc_mask) {
          apply_tc_mask_to_logits(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_cur, row);
        }
        bonus_tok = sample_logits_host(row, s.req->sp, s.rng);
      }
      emitted.push_back(bonus_tok);
      if (s.req->sp.needs_tool_enforcement()) {
        tc_cur = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_cur, bonus_tok);
      }
    }

    const int32_t n_keep = 1 + n_acc;
    if (!engine_.rollback_mtp_chain(base_pos, n_keep, n_draft + 1, err)) return false;
    engine_.set_active_mtp_valid_start_public(std::max(0, engine_.active_pos() - 1));
    if (s.req->sp.needs_tool_enforcement()) {
      s.tc_state = tc_cur.tc_state;
      s.tc_trie_node = tc_cur.tc_trie_node;
    }
    s.df_al_ema = 0.25 * static_cast<double>(n_keep) + 0.75 * s.df_al_ema;
    s.post_think_burst = false;
    stats.mtp_accepted = n_acc;
    stats.tokens_emitted = static_cast<int32_t>(emitted.size());
    return true;
  }

  bool decode_sampled_step_mtp_single(
      int32_t sid,
      int32_t mtp_depth,
      std::vector<int32_t>& emitted,
      kps::keel::NemoChonkStepStats& stats,
      std::string& err) {
    emitted.clear();
    stats = {};
    auto& s = slots_[static_cast<size_t>(sid)];
    const int32_t base_pos = engine_.active_pos();
    const int32_t D_draft = std::clamp<int32_t>(mtp_depth, 1, kps::keel::NemoChonkAqlEngine::kMaxMtpDepth);
    if (base_pos + D_draft + 2 > opts_.ctx) {
      std::vector<int32_t> am;
      std::vector<float> logits;
      const int32_t one[1] = {s.next_tok};
      if (!engine_.forward_trunk(one, 1, am, &logits, err)) return false;
      emitted.push_back(sample_logits_host(logits, s.req->sp, s.rng));
      stats.tokens_emitted = 1;
      return true;
    }

    const int32_t V = engine_.arch().vocab_size;
    const bool use_d2t = engine_.mtp_draft_vocab_active();
    const bool use_gpu_minp =
        engine_.supports_minp_extract() &&
        s.req->sp.temperature > 0.0 && s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0 &&
        !s.req->sp.needs_tool_enforcement();
    const float minp_delta =
        use_gpu_minp ? compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p) : 1.0f;

    std::vector<int32_t> draft_toks;
    draft_toks.reserve(static_cast<size_t>(D_draft + 1));
    draft_toks.push_back(s.next_tok);
    std::vector<std::vector<SparseProbEntry>> draft_qs(static_cast<size_t>(D_draft));
    int32_t prev_tok = s.next_tok;
    int32_t m_pos = std::max(0, base_pos - 1);
    bool use_trunk_h = true;
    const auto t_sd0 = std::chrono::steady_clock::now();
    for (int32_t d = 0; d < D_draft; ++d) {
      int32_t dummy_am = 0;
      int32_t best_q = 0;
      if (use_gpu_minp) {
        kps::keel::NemoChonkAqlEngine::MinpRowData d_minp{};
        if (!engine_.forward_mtp_step_one_minp(prev_tok, m_pos, use_trunk_h, minp_delta, dummy_am, d_minp, err)) {
          return false;
        }
        build_filtered_probs_from_minp(
            s.req->sp, d_minp, V, draft_qs[static_cast<size_t>(d)], best_q,
            use_d2t ? &engine_.mtp_draft_vocab_ids() : nullptr);
      } else {
        if (!engine_.forward_mtp_step_one(prev_tok, m_pos, use_trunk_h, dummy_am, &mtp_draft_logits_, err)) {
          return false;
        }
        build_filtered_probs(s.req->sp, mtp_draft_logits_, draft_qs[static_cast<size_t>(d)], best_q);
        if (use_d2t) {
          remap_sparse_probs_d2t(draft_qs[static_cast<size_t>(d)], best_q, engine_.mtp_draft_vocab_ids());
        }
      }
      const int32_t dtok = sample_from_sparse_probs(draft_qs[static_cast<size_t>(d)], best_q, s.draft_rng);
      draft_toks.push_back(dtok);
      prev_tok = dtok;
      m_pos += 1;
      use_trunk_h = false;
      if (opts_.mtp_conf_stop > 0.0 && d + 1 < D_draft) {
        double max_q = 0.0;
        for (const auto& e : draft_qs[static_cast<size_t>(d)]) max_q = std::max(max_q, e.p);
        if (max_q < opts_.mtp_conf_stop) break;
      }
    }
    s.req->draft_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_sd0)
                           .count();
    const int32_t eff_draft = static_cast<int32_t>(draft_toks.size()) - 1;
    stats.mtp_proposed = eff_draft;

    std::vector<int32_t> v_am;
    std::vector<std::vector<float>> v_logits;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> v_minp;
    const auto t_sv0 = std::chrono::steady_clock::now();
    if (use_gpu_minp) {
      std::vector<float> v_deltas(draft_toks.size(), minp_delta);
      if (!engine_.verify_mtp_chain_minp(draft_toks, v_deltas, v_am, v_minp, err)) return false;
    } else {
      if (!engine_.verify_mtp_chain(draft_toks, v_am, &v_logits, err)) return false;
    }
    s.req->verify_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_sv0)
                            .count();

    int32_t n_acc = 0;
    bool hit_eog = false;
    for (int32_t d = 0; d < eff_draft; ++d) {
      int32_t out_tok = 0;
      bool acc = false;
      if (use_gpu_minp) {
        int32_t best_p = 0;
        build_filtered_probs_from_minp(s.req->sp, v_minp[static_cast<size_t>(d)], V, mtp_scratch_p_, best_p);
        acc = spec_verify_probs_exact(
            s.req->sp, mtp_scratch_p_, best_p,
            draft_toks[static_cast<size_t>(d + 1)], draft_qs[static_cast<size_t>(d)],
            s.rng, out_tok, mtp_scratch_diff_);
      } else {
        acc = spec_verify_step_exact(
            s.req->sp, v_logits[static_cast<size_t>(d)],
            draft_toks[static_cast<size_t>(d + 1)], draft_qs[static_cast<size_t>(d)],
            s.rng, out_tok, mtp_scratch_p_, mtp_scratch_diff_);
      }
      emitted.push_back(out_tok);
      if (acc) {
        n_acc++;
        if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok))) {
          hit_eog = true;
          break;
        }
      } else {
        break;
      }
    }
    if (n_acc == eff_draft && !hit_eog) {
      int32_t best_b = 0;
      if (use_gpu_minp) {
        build_filtered_probs_from_minp(s.req->sp, v_minp[static_cast<size_t>(eff_draft)], V, mtp_scratch_p_, best_b);
      } else {
        build_filtered_probs(s.req->sp, v_logits[static_cast<size_t>(eff_draft)], mtp_scratch_p_, best_b);
      }
      emitted.push_back(sample_from_sparse_probs(mtp_scratch_p_, best_b, s.rng));
    }
    const int32_t n_keep = 1 + n_acc;
    if (!engine_.rollback_mtp_chain(base_pos, n_keep, eff_draft + 1, err)) return false;
    stats.mtp_accepted = n_acc;
    stats.tokens_emitted = static_cast<int32_t>(emitted.size());
    return true;
  }

  // Shared batched verify + exact greedy/lossless-sampled accept + rollback + tap-slice commit.
  // Composed by decode_slots_with_dflash2 and decode_slots_with_sam.
  bool verify_and_commit_slots_wave(
      const std::vector<int32_t>& run_sids,
      const std::vector<int32_t>& base_pos,
      int32_t W,
      const std::vector<int32_t>& flat_verify,
      const std::vector<int32_t>& slot_eff_draft,
      const std::vector<bool>& slot_used_sam,
      const std::vector<std::vector<std::vector<SparseProbEntry>>>& slot_draft_qs,
      bool any_sampled,
      bool use_gpu_minp,
      const std::vector<float>& verify_deltas,
      std::chrono::steady_clock::time_point t_wave0,
      std::string& err) {
    const int32_t B = static_cast<int32_t>(run_sids.size());
    const int32_t V = engine_.arch().vocab_size;
    std::vector<int32_t> v_am;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> v_minp;
    const auto t_v0 = std::chrono::steady_clock::now();
    if (use_gpu_minp) {
      if (!engine_.forward_verify_slots_minp(run_sids, flat_verify, W, verify_deltas, v_am, v_minp, err)) {
        return false;
      }
    } else if (!engine_.forward_verify_slots(
                   run_sids, flat_verify, W, v_am, any_sampled ? &mtp_verify_logits_ : nullptr, err)) {
      return false;
    }
    const double v_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_v0)
                            .count();

    std::vector<std::vector<int32_t>> emitted(static_cast<size_t>(B));
    std::vector<int32_t> n_acc(static_cast<size_t>(B), 0);
    std::vector<int32_t> n_keep(static_cast<size_t>(B), 1);
    size_t total_emitted = 0;
    for (int32_t b = 0; b < B; ++b) {
      auto& s = slots_[static_cast<size_t>(run_sids[static_cast<size_t>(b)])];
      const bool sampled_slot = (s.req->sp.temperature > 0.0);
      const int32_t eff_d = slot_eff_draft[static_cast<size_t>(b)];
      const int32_t rem_gen = std::max<int32_t>(
          1, s.req->sp.max_tokens - static_cast<int32_t>(s.req->generated_tokens));
      bool hit_eog = false;
      bool hit_max = false;
      for (int32_t d = 0; d < eff_d; ++d) {
        const size_t row_idx = static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d);
        const int32_t dtok = flat_verify[row_idx + 1u];
        int32_t out_tok = 0;
        bool acc = false;
        if (sampled_slot) {
          if (use_gpu_minp) {
            int32_t best_p = 0;
            build_filtered_probs_from_minp(s.req->sp, v_minp[row_idx], V, mtp_scratch_p_, best_p);
            acc = spec_verify_probs_exact(
                s.req->sp, mtp_scratch_p_, best_p, dtok,
                slot_draft_qs[static_cast<size_t>(b)][static_cast<size_t>(d)],
                s.rng, out_tok, mtp_scratch_diff_);
          } else {
            std::span<const float> row(
                mtp_verify_logits_.data() + row_idx * static_cast<size_t>(V), static_cast<size_t>(V));
            acc = spec_verify_step_exact(
                s.req->sp, row, dtok,
                slot_draft_qs[static_cast<size_t>(b)][static_cast<size_t>(d)],
                s.rng, out_tok, mtp_scratch_p_, mtp_scratch_diff_);
          }
        } else {
          out_tok = v_am[row_idx];
          acc = (out_tok == dtok);
        }
        emitted[static_cast<size_t>(b)].push_back(out_tok);
        if (static_cast<int32_t>(emitted[static_cast<size_t>(b)].size()) >= rem_gen) {
          hit_max = true;
          break;
        }
        if (acc) {
          n_acc[static_cast<size_t>(b)]++;
          if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok))) {
            hit_eog = true;
            break;
          }
        } else {
          break;
        }
      }
      if (n_acc[static_cast<size_t>(b)] == eff_d && !hit_eog && !hit_max) {
        const size_t bonus_idx = static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(eff_d);
        int32_t bonus_tok = v_am[bonus_idx];
        if (sampled_slot) {
          int32_t best_b = 0;
          if (use_gpu_minp) {
            build_filtered_probs_from_minp(s.req->sp, v_minp[bonus_idx], V, mtp_scratch_p_, best_b);
          } else {
            std::span<const float> row(
                mtp_verify_logits_.data() + bonus_idx * static_cast<size_t>(V), static_cast<size_t>(V));
            build_filtered_probs(s.req->sp, row, mtp_scratch_p_, best_b);
          }
          bonus_tok = sample_from_sparse_probs(mtp_scratch_p_, best_b, s.rng);
        }
        emitted[static_cast<size_t>(b)].push_back(bonus_tok);
      }
      n_keep[static_cast<size_t>(b)] = 1 + n_acc[static_cast<size_t>(b)];
      total_emitted += emitted[static_cast<size_t>(b)].size();
    }

    if (!engine_.rollback_verify_slots(run_sids, base_pos, W, n_keep, err)) return false;

    const double bat_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_wave0)
                              .count();
    if (bat_ms > 0.0) {
      const double avg_tok_per_slot =
          static_cast<double>(std::max<size_t>(static_cast<size_t>(B), total_emitted)) /
          static_cast<double>(B);
      const double step_tps = (1000.0 * avg_tok_per_slot) / bat_ms;
      const double eff_read_floor =
          kps::serve::resolve_effective_read_floor_tps(opts_.read_floor_tps, opts_.min_slot_tps);
      read_ledger_.on_decode_wave(bat_ms, step_tps, eff_read_floor);
      if (B >= 2) {
        if (ema_batched_slot_tps_ <= 0.0) {
          ema_batched_slot_tps_ = step_tps;
          ema_batched_k_ = static_cast<double>(B);
        } else {
          ema_batched_slot_tps_ = 0.3 * step_tps + 0.7 * ema_batched_slot_tps_;
          ema_batched_k_ = 0.3 * static_cast<double>(B) + 0.7 * ema_batched_k_;
        }
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = run_sids[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(sid)];
      engine_.select_slot(sid);
      engine_.set_active_mtp_valid_start_public(std::max(0, engine_.slot_pos(sid) - 1));
      s.req->verify_ms += v_ms;
      s.req->decode_steps += 1;
      const uint64_t prop = static_cast<uint64_t>(slot_eff_draft[static_cast<size_t>(b)]);
      const uint64_t acc_u = static_cast<uint64_t>(n_acc[static_cast<size_t>(b)]);
      if (slot_used_sam[static_cast<size_t>(b)]) {
        s.req->reuse_proposed += prop;
        s.req->reuse_accepted += acc_u;
        total_reuse_proposed_.fetch_add(prop, std::memory_order_relaxed);
        total_reuse_accepted_.fetch_add(acc_u, std::memory_order_relaxed);
        s.draft_hit_streak = (acc_u > 0) ? (s.draft_hit_streak + 1) : 0;
      } else {
        s.req->draft_proposed += prop;
        s.req->draft_accepted += acc_u;
        total_draft_proposed_.fetch_add(prop, std::memory_order_relaxed);
        total_draft_accepted_.fetch_add(acc_u, std::memory_order_relaxed);
        s.df_al_ema = 0.25 * static_cast<double>(n_keep[static_cast<size_t>(b)]) + 0.75 * s.df_al_ema;
        s.post_think_burst = false;
      }
      const size_t base_f = static_cast<size_t>(b) * static_cast<size_t>(W);
      for (int32_t k = 0; k < n_keep[static_cast<size_t>(b)]; ++k) {
        s.cached_tokens.push_back(flat_verify[base_f + static_cast<size_t>(k)]);
      }
      bool done_tok = false;
      for (int32_t tid : emitted[static_cast<size_t>(b)]) {
        if (s.req && s.req->sp.needs_tool_enforcement()) {
          ToolChoiceNodeState tst{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
          tst = advance_tc_node_state(s.req->sp.tool_choice, special_, s.tc_trie, tst, tid);
          s.tc_state = tst.tc_state;
          s.tc_trie_node = tst.tc_trie_node;
        }
        handle_emitted_token(sid, tid, done_tok);
        if (done_tok) break;
      }
      if (!done_tok && !emitted[static_cast<size_t>(b)].empty()) {
        s.next_tok = emitted[static_cast<size_t>(b)].back();
      }
      const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
      if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
        forget_page(sid);
      }
      s.last_active = clock_now();
    }
    return true;
  }

  // Multi-slot batched DFlash-2 speculative step (C=2..dflash_max_batch):
  //   Step 1: Per-slot draft — zero-GPU SAM first on greedy slots (if match >= W-1),
  //           else 5-layer DFlash-2 (greedy / CandidateSelector / min_p / full logits).
  //   Step 2: ONE batched trunk verify pass (B * W rows) capturing per-slot DFlash-2 taps.
  //   Step 3: Exact per-slot greedy/lossless-sampled verify + 1-launch GDP rollback + per-slot tap slice commit.
  bool decode_slots_with_dflash2(
      const std::vector<int32_t>& run_sids,
      int32_t W,
      std::string& err) {
    const int32_t B = static_cast<int32_t>(run_sids.size());
    const int32_t D_draft = W - 1;
    const auto t_wave0 = std::chrono::steady_clock::now();

    bool any_sampled = false;
    bool use_gpu_minp = engine_.supports_minp_extract();
    std::vector<int32_t> base_pos(static_cast<size_t>(B));
    std::vector<int32_t> flat_verify(static_cast<size_t>(B) * static_cast<size_t>(W), 0);
    std::vector<int32_t> slot_eff_draft(static_cast<size_t>(B), 0);
    std::vector<bool> slot_used_sam(static_cast<size_t>(B), false);
    std::vector<float> verify_deltas(static_cast<size_t>(B) * static_cast<size_t>(W), 1.0f);
    std::vector<std::vector<std::vector<SparseProbEntry>>> slot_draft_qs(static_cast<size_t>(B));

    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = run_sids[static_cast<size_t>(b)];
      const auto& s = slots_[static_cast<size_t>(sid)];
      base_pos[static_cast<size_t>(b)] = engine_.slot_pos(sid);
      flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W)] = s.next_tok;
      if (s.req->sp.temperature > 0.0) {
        any_sampled = true;
        if (s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0 && !s.req->sp.needs_tool_enforcement()) {
          const float delta = compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p);
          for (int32_t w = 0; w < W; ++w) {
            verify_deltas[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(w)] = delta;
          }
        } else {
          use_gpu_minp = false;
        }
      }
    }
    if (!any_sampled) use_gpu_minp = false;

    // Step 1a: Zero-GPU SAM check on greedy slots first; collect remaining slots for ONE batched DFlash-2 burst!
    std::vector<int32_t> df_slot_indices;
    std::vector<int32_t> df_sids;
    std::vector<int32_t> df_anchors;
    std::vector<float> df_minp_deltas;
    df_slot_indices.reserve(static_cast<size_t>(B));
    df_sids.reserve(static_cast<size_t>(B));
    df_anchors.reserve(static_cast<size_t>(B));
    df_minp_deltas.reserve(static_cast<size_t>(B));
    bool any_df_sampled = false;
    bool any_df_sampled_tc_enforce = false;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = run_sids[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(sid)];
      const bool greedy = (s.req->sp.temperature <= 0.0);
      // On greedy slots, check per-slot SAM first: if SAM proposes >= D_draft tokens, skip GPU draft!
      // On sampled slots, skip SAM so DFlash-2 CandidateSelector / min_p produces exact normalized q.
      if (greedy && opts_.sam_enabled) {
        const auto t_s0 = std::chrono::steady_clock::now();
        std::vector<int32_t> sam_drafts;
        int tier = -1;
        const int32_t n_sam = propose_sam_draft_for_slot(
            s, D_draft, D_draft, /*allow_global_sam=*/false, sam_drafts, tier);
        if (n_sam >= D_draft) {
          s.req->draft_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_s0)
                                 .count();
          slot_used_sam[static_cast<size_t>(b)] = true;
          slot_eff_draft[static_cast<size_t>(b)] = D_draft;
          for (int32_t d = 0; d < D_draft; ++d) {
            flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d + 1)] =
                sam_drafts[static_cast<size_t>(d)];
          }
          continue;
        }
      }
      df_slot_indices.push_back(b);
      df_sids.push_back(sid);
      df_anchors.push_back(s.next_tok);
      df_minp_deltas.push_back(verify_deltas[static_cast<size_t>(b) * static_cast<size_t>(W)]);
      if (!greedy) {
        any_df_sampled = true;
        if (s.req->sp.needs_tool_enforcement()) any_df_sampled_tc_enforce = true;
      }
    }

    // Step 1b: Single batched 5-layer DFlash-2 burst when >= 2 slots need neural drafting!
    if (df_sids.size() >= 2u && engine_.supports_batched_dflash2_draft() &&
        static_cast<int32_t>(df_sids.size()) * W <= kps::keel::NemoChonkAqlEngine::kMaxBatchedDfRows) {
      const auto t_d0 = std::chrono::steady_clock::now();
      const int32_t B_df = static_cast<int32_t>(df_sids.size());
      const int32_t V = engine_.arch().vocab_size;
      const bool use_d2t = engine_.mtp_draft_vocab_active();
      std::vector<std::vector<int32_t>> bat_drafts;
      std::vector<std::vector<std::vector<float>>> bat_logits;
      std::vector<std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData>> bat_minp;
      std::vector<kps::keel::NemoChonkAqlEngine::DFlash2SelectorCandidates> bat_sel;
      std::span<const float> dlt_span(df_minp_deltas.data(), df_minp_deltas.size());
      const bool want_sel = any_df_sampled && engine_.has_dflash2_selector();
      const bool want_minp = any_df_sampled && !want_sel && use_gpu_minp && !any_df_sampled_tc_enforce;
      const bool want_dense = any_df_sampled && !want_sel && !want_minp;
      if (!engine_.dflash2_draft_slots(
              df_sids, df_anchors, D_draft,
              want_minp ? &dlt_span : nullptr,
              bat_drafts,
              want_dense ? &bat_logits : nullptr,
              want_minp ? &bat_minp : nullptr,
              want_sel ? &bat_sel : nullptr,
              err)) {
        return false;
      }
      const double share_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count() /
          static_cast<double>(B_df);
      for (int32_t k = 0; k < B_df; ++k) {
        const int32_t b = df_slot_indices[static_cast<size_t>(k)];
        const int32_t sid = df_sids[static_cast<size_t>(k)];
        auto& s = slots_[static_cast<size_t>(sid)];
        s.req->draft_ms += share_ms;
        std::vector<int32_t> raw_drafts;
        const auto tc_mode = s.req->sp.tool_choice;
        const ToolChoiceNodeState tc_start{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
        if (s.req->sp.temperature <= 0.0) {
          raw_drafts = std::move(bat_drafts[static_cast<size_t>(k)]);
          if (s.req->sp.needs_tool_enforcement() && !raw_drafts.empty()) {
            filter_tc_draft_prefix(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_start, raw_drafts);
          }
        } else if (want_sel) {
          auto& dq = slot_draft_qs[static_cast<size_t>(b)];
          dq.resize(static_cast<size_t>(D_draft));
          std::vector<int32_t> cand_ids, legal_ids;
          std::vector<float> cand_logits, legal_logits;
          int32_t prev_tok = s.next_tok;
          ToolChoiceNodeState tc_sel = tc_start;
          for (int32_t d = 0; d < D_draft; ++d) {
            const int32_t cnt = engine_.dflash2_selector_score_slot(
                bat_sel[static_cast<size_t>(k)], d, prev_tok, cand_ids, cand_logits);
            if (cnt <= 0) break;
            std::span<const int32_t> u_ids(cand_ids.data(), static_cast<size_t>(cnt));
            std::span<const float> u_lgs(cand_logits.data(), static_cast<size_t>(cnt));
            if (s.req->sp.needs_tool_enforcement()) {
              legal_ids.clear();
              legal_logits.clear();
              for (int32_t j = 0; j < cnt; ++j) {
                if (is_tc_token_allowed(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_sel, cand_ids[static_cast<size_t>(j)])) {
                  legal_ids.push_back(cand_ids[static_cast<size_t>(j)]);
                  legal_logits.push_back(cand_logits[static_cast<size_t>(j)]);
                }
              }
              if (legal_ids.empty()) break;
              u_ids = legal_ids;
              u_lgs = legal_logits;
            }
            int32_t best_q = 0;
            build_filtered_probs_from_candidates(s.req->sp, u_ids, u_lgs, V, dq[static_cast<size_t>(d)], best_q);
            const int32_t chosen = sample_from_sparse_probs(dq[static_cast<size_t>(d)], best_q, s.draft_rng);
            raw_drafts.push_back(chosen);
            prev_tok = chosen;
            if (s.req->sp.needs_tool_enforcement()) {
              tc_sel = advance_tc_node_state(tc_mode, special_, s.tc_trie, tc_sel, chosen);
            }
          }
          dq.resize(raw_drafts.size());
        } else if (want_minp) {
          auto& dq = slot_draft_qs[static_cast<size_t>(b)];
          dq.resize(static_cast<size_t>(D_draft));
          for (int32_t d = 0; d < D_draft; ++d) {
            int32_t best_q = 0;
            build_filtered_probs_from_minp(
                s.req->sp, bat_minp[static_cast<size_t>(k)][static_cast<size_t>(d)], V,
                dq[static_cast<size_t>(d)], best_q, use_d2t ? &engine_.mtp_draft_vocab_ids() : nullptr);
            raw_drafts.push_back(sample_from_sparse_probs(dq[static_cast<size_t>(d)], best_q, s.draft_rng));
          }
        } else {
          auto& dq = slot_draft_qs[static_cast<size_t>(b)];
          dq.resize(static_cast<size_t>(D_draft));
          for (int32_t d = 0; d < D_draft; ++d) {
            int32_t best_q = 0;
            build_filtered_probs(s.req->sp, bat_logits[static_cast<size_t>(k)][static_cast<size_t>(d)],
                                 dq[static_cast<size_t>(d)], best_q);
            if (use_d2t) remap_sparse_probs_d2t(dq[static_cast<size_t>(d)], best_q, engine_.mtp_draft_vocab_ids());
            raw_drafts.push_back(sample_from_sparse_probs(dq[static_cast<size_t>(d)], best_q, s.draft_rng));
          }
          if (s.req->sp.needs_tool_enforcement() && !raw_drafts.empty()) {
            filter_tc_draft_prefix(tc_mode, special_, s.tc_trie, tok_.eog_ids, tc_start, raw_drafts);
            dq.resize(raw_drafts.size());
          }
        }
        const int32_t eff_d = std::min<int32_t>(D_draft, static_cast<int32_t>(raw_drafts.size()));
        slot_eff_draft[static_cast<size_t>(b)] = eff_d;
        for (int32_t d = 0; d < eff_d; ++d) {
          flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d + 1)] =
              raw_drafts[static_cast<size_t>(d)];
        }
      }
    } else {
      for (size_t k = 0; k < df_sids.size(); ++k) {
        const int32_t b = df_slot_indices[k];
        const int32_t sid = df_sids[k];
        auto& s = slots_[static_cast<size_t>(sid)];
        const bool greedy = (s.req->sp.temperature <= 0.0);
        const bool slot_use_minp =
            !greedy && !s.req->sp.needs_tool_enforcement() && engine_.supports_minp_extract() &&
            s.req->sp.min_p > 0.0 && s.req->sp.min_p < 1.0;
        std::vector<int32_t> raw_drafts;
        const auto t_d0 = std::chrono::steady_clock::now();
        if (!draft_dflash2_for_slot(sid, D_draft, slot_use_minp, df_minp_deltas[k],
                                    raw_drafts, slot_draft_qs[static_cast<size_t>(b)], err)) {
          return false;
        }
        s.req->draft_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_d0)
                               .count();
        const int32_t eff_d = std::min<int32_t>(D_draft, static_cast<int32_t>(raw_drafts.size()));
        slot_eff_draft[static_cast<size_t>(b)] = eff_d;
        for (int32_t d = 0; d < eff_d; ++d) {
          flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d + 1)] =
              raw_drafts[static_cast<size_t>(d)];
        }
      }
    }

    return verify_and_commit_slots_wave(
        run_sids, base_pos, W, flat_verify, slot_eff_draft, slot_used_sam,
        slot_draft_qs, any_sampled, use_gpu_minp, verify_deltas, t_wave0, err);
  }

  // Multi-slot batched per-slot SAM speculative step (C=2..4 greedy waves when DFlash-2 is inactive).
  bool decode_slots_with_sam(
      const std::vector<int32_t>& run_sids,
      int32_t W,
      const std::vector<std::vector<int32_t>>& sam_drafts,
      std::string& err) {
    const int32_t B = static_cast<int32_t>(run_sids.size());
    const int32_t D_draft = W - 1;
    const auto t_wave0 = std::chrono::steady_clock::now();

    std::vector<int32_t> base_pos(static_cast<size_t>(B));
    std::vector<int32_t> flat_verify(static_cast<size_t>(B) * static_cast<size_t>(W), 0);
    std::vector<int32_t> slot_eff_draft(static_cast<size_t>(B), 0);
    std::vector<bool> slot_used_sam(static_cast<size_t>(B), true);
    std::vector<float> verify_deltas;
    std::vector<std::vector<std::vector<SparseProbEntry>>> slot_draft_qs(static_cast<size_t>(B));

    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = run_sids[static_cast<size_t>(b)];
      const auto& s = slots_[static_cast<size_t>(sid)];
      base_pos[static_cast<size_t>(b)] = engine_.slot_pos(sid);
      flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W)] = s.next_tok;
      const auto& dvec = sam_drafts[static_cast<size_t>(b)];
      const int32_t eff_d = std::min<int32_t>(D_draft, static_cast<int32_t>(dvec.size()));
      slot_eff_draft[static_cast<size_t>(b)] = eff_d;
      for (int32_t d = 0; d < eff_d; ++d) {
        flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d + 1)] =
            dvec[static_cast<size_t>(d)];
      }
    }

    return verify_and_commit_slots_wave(
        run_sids, base_pos, W, flat_verify, slot_eff_draft, slot_used_sam,
        slot_draft_qs, /*any_sampled=*/false, /*use_gpu_minp=*/false, verify_deltas, t_wave0, err);
  }

  bool decode_slots_with_mtp(
      const std::vector<int32_t>& run_sids,
      int32_t mtp_depth,
      std::string& err) {
    const int32_t B = static_cast<int32_t>(run_sids.size());
    const int32_t D_draft = std::clamp<int32_t>(mtp_depth, 1, 3);
    const int32_t W = 1 + D_draft;
    const int32_t V = engine_.arch().vocab_size;

    bool any_sampled = false;
    bool use_gpu_minp = engine_.supports_minp_extract();
    std::vector<int32_t> base_pos(static_cast<size_t>(B));
    std::vector<int32_t> cur_toks(static_cast<size_t>(B));
    std::vector<int32_t> m_pos(static_cast<size_t>(B));
    std::vector<int32_t> flat_verify(static_cast<size_t>(B) * static_cast<size_t>(W));
    std::vector<float> draft_deltas(static_cast<size_t>(B), 1.0f);
    std::vector<float> verify_deltas(static_cast<size_t>(B) * static_cast<size_t>(W), 1.0f);
    for (int32_t b = 0; b < B; ++b) {
      const auto& s = slots_[static_cast<size_t>(run_sids[static_cast<size_t>(b)])];
      base_pos[static_cast<size_t>(b)] = engine_.slot_pos(run_sids[static_cast<size_t>(b)]);
      cur_toks[static_cast<size_t>(b)] = s.next_tok;
      m_pos[static_cast<size_t>(b)] = std::max(0, base_pos[static_cast<size_t>(b)] - 1);
      flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W)] = s.next_tok;
      if (s.req->sp.temperature > 0.0 && s.req->sp.min_p < 1.0) {
        any_sampled = true;
        if (s.req->sp.min_p > 0.0) {
          const float delta = compute_safe_minp_delta(s.req->sp.temperature, s.req->sp.min_p);
          draft_deltas[static_cast<size_t>(b)] = delta;
          for (int32_t w = 0; w < W; ++w) {
            verify_deltas[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(w)] = delta;
          }
        } else {
          use_gpu_minp = false;
        }
      }
    }
    if (!any_sampled) use_gpu_minp = false;

    const auto t_bat0 = std::chrono::steady_clock::now();
    std::vector<std::vector<std::vector<SparseProbEntry>>> draft_qs(
        static_cast<size_t>(D_draft), std::vector<std::vector<SparseProbEntry>>(static_cast<size_t>(B)));
    std::vector<int32_t> d_am;
    std::vector<kps::keel::NemoChonkAqlEngine::MinpRowData> d_minp, v_minp;
    for (int32_t d = 0; d < D_draft; ++d) {
      if (use_gpu_minp) {
        if (!engine_.forward_mtp_slots_minp(
                run_sids, cur_toks, m_pos, /*from_trunk_h=*/(d == 0),
                draft_deltas, d_am, d_minp, err)) {
          return false;
        }
      } else if (!engine_.forward_mtp_slots(
                     run_sids, cur_toks, m_pos, /*from_trunk_h=*/(d == 0),
                     d_am, any_sampled ? &mtp_draft_logits_ : nullptr, err)) {
        return false;
      }
      for (int32_t b = 0; b < B; ++b) {
        auto& s = slots_[static_cast<size_t>(run_sids[static_cast<size_t>(b)])];
        int32_t dtok = d_am[static_cast<size_t>(b)];
        if (s.req->sp.temperature > 0.0 && s.req->sp.min_p < 1.0) {
          int32_t best_q = 0;
          if (use_gpu_minp) {
            build_filtered_probs_from_minp(
                s.req->sp, d_minp[static_cast<size_t>(b)], V,
                draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)], best_q,
                engine_.mtp_draft_vocab_active() ? &engine_.mtp_draft_vocab_ids() : nullptr);
          } else {
            const int32_t draft_v = engine_.mtp_draft_vocab_active() ? engine_.mtp_draft_vocab_size() : V;
            std::span<const float> row(
                mtp_draft_logits_.data() + static_cast<size_t>(b) * static_cast<size_t>(draft_v),
                static_cast<size_t>(draft_v));
            build_filtered_probs(s.req->sp, row, draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)], best_q);
            if (engine_.mtp_draft_vocab_active()) {
              remap_sparse_probs_d2t(draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)], best_q,
                                     engine_.mtp_draft_vocab_ids());
            }
          }
          dtok = sample_from_sparse_probs(
              draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)], best_q, s.draft_rng);
        }
        cur_toks[static_cast<size_t>(b)] = dtok;
        flat_verify[static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d + 1)] = dtok;
        m_pos[static_cast<size_t>(b)] += 1;
      }
    }

    std::vector<int32_t> v_am;
    if (use_gpu_minp) {
      if (!engine_.forward_verify_slots_minp(run_sids, flat_verify, W, verify_deltas, v_am, v_minp, err)) {
        return false;
      }
    } else if (!engine_.forward_verify_slots(
                   run_sids, flat_verify, W, v_am, any_sampled ? &mtp_verify_logits_ : nullptr, err)) {
      return false;
    }

    std::vector<std::vector<int32_t>> emitted(static_cast<size_t>(B));
    std::vector<int32_t> n_acc(static_cast<size_t>(B), 0);
    std::vector<int32_t> n_keep(static_cast<size_t>(B), 1);
    size_t total_emitted = 0;
    for (int32_t b = 0; b < B; ++b) {
      auto& s = slots_[static_cast<size_t>(run_sids[static_cast<size_t>(b)])];
      const bool sampled_slot = (s.req->sp.temperature > 0.0 && s.req->sp.min_p < 1.0);
      bool hit_eog = false;
      for (int32_t d = 0; d < D_draft; ++d) {
        const size_t row_idx = static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(d);
        const int32_t dtok = flat_verify[row_idx + 1u];
        int32_t out_tok = 0;
        bool acc = false;
        if (sampled_slot) {
          if (use_gpu_minp) {
            int32_t best_p = 0;
            build_filtered_probs_from_minp(s.req->sp, v_minp[row_idx], V, mtp_scratch_p_, best_p);
            acc = spec_verify_probs_exact(
                s.req->sp, mtp_scratch_p_, best_p, dtok,
                draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)],
                s.rng, out_tok, mtp_scratch_diff_);
          } else {
            std::span<const float> row(
                mtp_verify_logits_.data() + row_idx * static_cast<size_t>(V), static_cast<size_t>(V));
            acc = spec_verify_step_exact(
                s.req->sp, row, dtok, draft_qs[static_cast<size_t>(d)][static_cast<size_t>(b)],
                s.rng, out_tok, mtp_scratch_p_, mtp_scratch_diff_);
          }
        } else {
          out_tok = v_am[row_idx];
          acc = (out_tok == dtok);
        }
        emitted[static_cast<size_t>(b)].push_back(out_tok);
        if (acc) {
          n_acc[static_cast<size_t>(b)]++;
          if (kps::keel::is_eog(tok_, static_cast<uint64_t>(out_tok))) {
            hit_eog = true;
            break;
          }
        } else {
          break;
        }
      }
      if (n_acc[static_cast<size_t>(b)] == D_draft && !hit_eog) {
        const size_t bonus_idx = static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(D_draft);
        int32_t bonus_tok = v_am[bonus_idx];
        if (sampled_slot) {
          int32_t best_b = 0;
          if (use_gpu_minp) {
            build_filtered_probs_from_minp(s.req->sp, v_minp[bonus_idx], V, mtp_scratch_p_, best_b);
          } else {
            std::span<const float> row(
                mtp_verify_logits_.data() + bonus_idx * static_cast<size_t>(V), static_cast<size_t>(V));
            build_filtered_probs(s.req->sp, row, mtp_scratch_p_, best_b);
          }
          bonus_tok = sample_from_sparse_probs(mtp_scratch_p_, best_b, s.rng);
        }
        emitted[static_cast<size_t>(b)].push_back(bonus_tok);
      }
      n_keep[static_cast<size_t>(b)] = 1 + n_acc[static_cast<size_t>(b)];
      total_emitted += emitted[static_cast<size_t>(b)].size();
    }

    if (!engine_.rollback_verify_slots(run_sids, base_pos, W, n_keep, err)) return false;

    const double bat_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_bat0)
                              .count();
    if (bat_ms > 0.0) {
      const double avg_tok_per_slot =
          static_cast<double>(std::max<size_t>(static_cast<size_t>(B), total_emitted)) /
          static_cast<double>(B);
      const double step_tps = (1000.0 * avg_tok_per_slot) / bat_ms;
      const double eff_read_floor =
          kps::serve::resolve_effective_read_floor_tps(opts_.read_floor_tps, opts_.min_slot_tps);
      read_ledger_.on_decode_wave(bat_ms, step_tps, eff_read_floor);
      if (D_draft == 1 && B >= 5 && B <= 16) {
        mtp_auto_gate_.record(B, /*used_mtp=*/true, bat_ms,
                              std::max<size_t>(static_cast<size_t>(B), total_emitted));
      }
      if (B >= 2) {
        if (ema_batched_slot_tps_ <= 0.0) {
          ema_batched_slot_tps_ = step_tps;
          ema_batched_k_ = static_cast<double>(B);
        } else {
          ema_batched_slot_tps_ = 0.3 * step_tps + 0.7 * ema_batched_slot_tps_;
          ema_batched_k_ = 0.3 * static_cast<double>(B) + 0.7 * ema_batched_k_;
        }
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = run_sids[static_cast<size_t>(b)];
      auto& s = slots_[static_cast<size_t>(sid)];
      s.req->draft_proposed += static_cast<uint64_t>(D_draft);
      s.req->draft_accepted += static_cast<uint64_t>(n_acc[static_cast<size_t>(b)]);
      total_draft_proposed_.fetch_add(static_cast<uint64_t>(D_draft), std::memory_order_relaxed);
      total_draft_accepted_.fetch_add(static_cast<uint64_t>(n_acc[static_cast<size_t>(b)]), std::memory_order_relaxed);
      const size_t base_f = static_cast<size_t>(b) * static_cast<size_t>(W);
      for (int32_t k = 0; k < n_keep[static_cast<size_t>(b)]; ++k) {
        s.cached_tokens.push_back(flat_verify[base_f + static_cast<size_t>(k)]);
      }
      bool done_tok = false;
      for (int32_t tid : emitted[static_cast<size_t>(b)]) {
        if (s.req && s.req->sp.needs_tool_enforcement()) {
          ToolChoiceNodeState tst{s.tc_state, s.tc_trie_node, missing_tool_call_args(s)};
          tst = advance_tc_node_state(s.req->sp.tool_choice, special_, s.tc_trie, tst, tid);
          s.tc_state = tst.tc_state;
          s.tc_trie_node = tst.tc_trie_node;
        }
        handle_emitted_token(sid, tid, done_tok);
        if (done_tok) break;
      }
      if (!done_tok && !emitted[static_cast<size_t>(b)].empty()) {
        s.next_tok = emitted[static_cast<size_t>(b)].back();
      }
      const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
      if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
        forget_page(sid);
      }
      s.last_active = clock_now();
    }
    return true;
  }

  kps::keel::NemoChonkAqlEngine& engine_;
  const kps::keel::TokenizerTable& tok_;
  const CliOptions& opts_;
  const kps::keel::biweave_tts::BiweaveTtsSidecarClient* tts_client_{nullptr};
  NanoSpecialTokens special_{};
  std::vector<SlotRuntime> slots_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<NanoRequest>> queue_;
  std::atomic<int32_t> ahead_s_{0};
  bool stop_{false};
  std::thread worker_;
  std::atomic<uint64_t> next_req_id_{1};
  std::atomic<uint64_t> total_draft_proposed_{0};
  std::atomic<uint64_t> total_draft_accepted_{0};
  std::atomic<uint64_t> total_reuse_proposed_{0};
  std::atomic<uint64_t> total_reuse_accepted_{0};
  std::atomic<uint64_t> total_df_tree_steps_{0};
  std::atomic<uint64_t> total_df_tree_nodes_sum_{0};
  std::atomic<int32_t> last_df_tree_nodes_{0};
  uint64_t partial_cache_hits_{0};
  uint64_t pressure_evictions_{0};
  double ema_batched_slot_tps_{0.0};
  double ema_batched_k_{0.0};
  struct MtpBatchAutoGate {
    struct Bucket {
      double ema_mtp_tps{0.0};
      double ema_plain_tps{0.0};
      uint32_t mtp_samples{0};
      uint32_t plain_samples{0};
      uint32_t waves_since_probe{0};
      uint32_t reprobe_left{0};
      bool reprobing_mtp{false};
    };
    static constexpr uint32_t kWarmupWaves = 2;
    static constexpr uint32_t kReprobeInterval = 64;
    static constexpr uint32_t kReprobeWaves = 2;
    Bucket buckets[2]{};  // [0]: B in [5..8], [1]: B in [9..16]

    static int bucket_idx(int32_t B) noexcept { return (B <= 8) ? 0 : 1; }

    bool should_use_mtp(int32_t B) noexcept {
      if (B < 5 || B > 16) return false;
      Bucket& bk = buckets[bucket_idx(B)];
      if (bk.plain_samples < kWarmupWaves) return false;
      if (bk.mtp_samples < kWarmupWaves) return true;
      if (bk.reprobe_left > 0) return bk.reprobing_mtp;
      if (bk.waves_since_probe >= kReprobeInterval) {
        bk.reprobing_mtp = !(bk.ema_mtp_tps > bk.ema_plain_tps);
        bk.reprobe_left = kReprobeWaves;
        bk.waves_since_probe = 0;
        return bk.reprobing_mtp;
      }
      return bk.ema_mtp_tps > bk.ema_plain_tps;
    }

    void record(int32_t B, bool used_mtp, double elapsed_ms, size_t tokens_emitted) noexcept {
      if (B < 5 || B > 16 || elapsed_ms <= 0.0 || tokens_emitted == 0) return;
      Bucket& bk = buckets[bucket_idx(B)];
      const double slot_tps =
          (1000.0 * static_cast<double>(tokens_emitted)) / (static_cast<double>(B) * elapsed_ms);
      if (used_mtp) {
        bk.ema_mtp_tps = (bk.mtp_samples == 0) ? slot_tps : (0.35 * slot_tps + 0.65 * bk.ema_mtp_tps);
        ++bk.mtp_samples;
      } else {
        bk.ema_plain_tps = (bk.plain_samples == 0) ? slot_tps : (0.35 * slot_tps + 0.65 * bk.ema_plain_tps);
        ++bk.plain_samples;
      }
      if (bk.reprobe_left > 0) {
        --bk.reprobe_left;
      } else if (bk.plain_samples >= kWarmupWaves && bk.mtp_samples >= kWarmupWaves) {
        ++bk.waves_since_probe;
      }
    }
  };

  kps::serve::ReadShareLedger read_ledger_{};
  MtpBatchAutoGate mtp_auto_gate_{};
  kps::serve::CpuDraftPolicy cpu_draft_policy_{};
  kps::serve::SamDraftPolicy sam_policy_{};
  std::unique_ptr<kps::serve::NgramMapPool> ngram_pool_;
  std::unique_ptr<kps::serve::GlobalSamPool> global_sam_pool_;
  int32_t last_warm_prefill_sid_{-1};
  std::vector<float> flat_verify_logits_;
  std::vector<float> mtp_draft_logits_;
  std::vector<float> mtp_verify_logits_;
  std::vector<SparseProbEntry> mtp_scratch_p_;
  std::vector<SparseProbEntry> mtp_scratch_diff_;

  mutable std::mutex stats_mu_;
  Snapshot snap_{};
};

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
  std::cout << "\n=== Annul NemoChonk Benchmark ===\n";
  std::cout << "arch: backend=" << engine.backend_name()
            << " kv_quant=" << engine.kv_quant_name()
            << " kv_blendq=" << engine.kv_blendq_summary()
            << " idx_k=" << engine.idx_k_quant_name()
            << " mtp_kv=" << engine.mtp_kv_quant_name()
            << " dim=" << engine.arch().dim << " blocks=" << engine.arch().n_blocks
            << " mtp=" << engine.arch().n_mtp_blocks
            << " experts=" << engine.arch().n_experts << "x" << engine.arch().top_k
            << " latent=" << engine.arch().moe_latent_dim
            << " solospec=" << (engine.has_solospec_adapter() ? "on" : "off")
            << " slots=" << engine.max_slots() << " ctx=" << opts.ctx << "\n\n";

  // 1. Prefill benchmarks: pp128, pp512, pp2048, pp5120, pp32k
  for (int32_t pp : {128, 512, 2048, 5120, 32768}) {
    if (pp + 16 > opts.ctx) continue;
    engine.reset_slot(0);
    engine.select_slot(0);
    std::vector<int32_t> prompt(static_cast<size_t>(pp));
    for (int32_t i = 0; i < pp; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i % 4096);
    int32_t first_tok = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!engine.prefill(prompt, first_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::cerr << "prefill pp" << pp << " failed: " << err << "\n";
      return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const double tps = (ms > 0.0) ? (1000.0 * pp / ms) : 0.0;
    const std::string label = (pp == 32768) ? "pp32k" : ("pp" + std::to_string(pp));
    std::cout << "  " << std::setw(6) << label << " : " << std::fixed << std::setprecision(2)
              << tps << " tok/s  (" << ms << " ms, next_tok=" << first_tok
              << ", kv_res=" << (engine.total_kv_resident_bytes() / (1024.0 * 1024.0)) << " MiB)\n";
  }

  // 2. Single-slot decode benchmarks: tg128 at mtp_depth = 0..3
  const int32_t n_gen = std::min(128, std::max(16, opts.max_tokens));
  std::vector<int32_t> seed_prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> depths = engine.has_mtp() ? std::vector<int32_t>{0, 1, 2, 3} : std::vector<int32_t>{0};
  for (int32_t d : depths) {
    engine.reset_slot(0);
    engine.select_slot(0);
    int32_t cur_tok = 0;
    if (!engine.prefill(seed_prompt, cur_tok, nullptr, /*warm_mtp=*/(d > 0 && opts.warm_mtp), err)) {
      std::cerr << "prefill seed failed: " << err << "\n";
      return 1;
    }
    int32_t emitted_total = 0, proposed_total = 0, accepted_total = 0, steps = 0;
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
                          std::chrono::steady_clock::now() - t0).count();
    const double tps = (ms > 0.0) ? (1000.0 * emitted_total / ms) : 0.0;
    const double kv_mib = engine.total_kv_resident_bytes() / (1024.0 * 1024.0);
    std::cout << "  tg" << std::setw(3) << emitted_total << " (mtp=" << d << ") : "
              << std::fixed << std::setprecision(2) << tps << " tok/s  ("
              << ms << " ms, " << steps << " steps";
    if (d > 0 && proposed_total > 0) {
      std::cout << ", acc=" << accepted_total << "/" << proposed_total << " "
                << (100.0 * accepted_total / proposed_total) << "%";
    }
    std::cout << ", kv=" << kv_mib << " MiB)\n";
  }

  // 2b. Single-slot SoloSpec decode benchmark (if adapter loaded)
  if (engine.has_solospec_adapter()) {
    engine.reset_slot(0);
    engine.select_slot(0);
    int32_t cur_tok = 0;
    if (!engine.prefill(seed_prompt, cur_tok, nullptr, /*warm_mtp=*/false, err)) {
      std::cerr << "solospec prefill seed failed: " << err << "\n";
      return 1;
    }
    const int32_t B_ss = std::clamp(
        opts.solospec_block > 0 ? opts.solospec_block : engine.solospec_config().block_size, 2, 16);
    const int32_t N_ss = std::clamp(
        opts.solospec_verify > 0 ? opts.solospec_verify : engine.solospec_config().verify_nodes,
        2, std::min(B_ss, kps::keel::solospec::kMaxTreeNodes));
    const bool tree_ss = (opts.solospec_tree_override >= 0)
                             ? (opts.solospec_tree_override != 0)
                             : (engine.has_solospec_litetree() || N_ss <= 8);
    kps::keel::solospec::SoloSpecCarryState carry{};
    kps::keel::decode_opt::SoloSpecTreeScratch tscratch{};
    int32_t emitted_total = 0, proposed_total = 0, accepted_total = 0, steps = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (emitted_total < n_gen) {
      const int32_t base_pos = engine.slot_pos(0);
      if (base_pos + B_ss >= opts.ctx) break;
      std::vector<float> input_embeds;
      if (!build_solospec_input_embeds(
              engine, B_ss, cur_tok, engine.solospec_config().mask_token_id, carry, input_embeds, err)) {
        std::cerr << "solospec bench embed failed: " << err << "\n";
        return 1;
      }
      std::vector<float> block_logits, draft_h;
      const bool need_h = tree_ss && engine.has_solospec_litetree();
      if (!engine.forward_solospec_draft(
              input_embeds, {}, base_pos, block_logits, need_h ? &draft_h : nullptr, err)) {
        std::cout << "  tg (solospec) skipped: " << err << "\n";
        break;
      }
      const int32_t V = engine.arch().vocab_size;
      kps::keel::solospec::VellumTreePlan plan{};
      if (tree_ss) {
        std::vector<kps::keel::solospec::DraftDepthCandidates> dcands;
        extract_draft_candidates_from_logits(block_logits, B_ss, V, 6, dcands);
        const auto emb_lk = need_h ? engine.make_embed_lookup() : kps::keel::solospec::TokenEmbedLookup{};
        if (!kps::keel::decode_opt::build_verify_tree_fast(
                cur_tok, base_pos, N_ss, dcands, plan, tscratch,
                engine.solospec_litetree(), nullptr, V,
                need_h ? draft_h.data() : nullptr, engine.arch().dim, {}, emb_lk, nullptr)) {
          std::cerr << "solospec bench build_verify_tree_fast failed\n";
          return 1;
        }
      } else {
        plan.base_pos = base_pos;
        plan.n_nodes = N_ss;
        plan.token_ids[0] = cur_tok;
        plan.parent_idx[0] = -1;
        for (int32_t r = 1; r < N_ss; ++r) {
          const float* row = block_logits.data() + static_cast<size_t>(r - 1) * static_cast<size_t>(V);
          int32_t best = 0;
          for (int32_t v = 1; v < V; ++v) if (row[v] > row[best]) best = v;
          plan.token_ids[static_cast<size_t>(r)] = best;
          plan.parent_idx[static_cast<size_t>(r)] = r - 1;
        }
        if (!plan.rebuild_metadata() || !plan.validate()) {
          std::cerr << "solospec bench chain plan invalid\n";
          return 1;
        }
      }
      std::vector<int32_t> ttoks(static_cast<size_t>(plan.n_nodes));
      std::vector<int32_t> pidx(static_cast<size_t>(plan.n_nodes));
      std::vector<uint32_t> amask(static_cast<size_t>(plan.n_nodes));
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        ttoks[static_cast<size_t>(u)] = plan.token_ids[static_cast<size_t>(u)];
        pidx[static_cast<size_t>(u)] = plan.parent_idx[static_cast<size_t>(u)];
        amask[static_cast<size_t>(u)] = plan.ancestry_mask[static_cast<size_t>(u)];
      }
      std::vector<int32_t> tam;
      std::vector<std::vector<float>> all_logits;
      std::vector<float> all_h;
      if (!engine.forward_trunk_tree(ttoks, pidx, amask, tam, all_logits, &all_h, err)) {
        std::cout << "  tg (solospec) verify skipped: " << err << "\n";
        break;
      }
      std::vector<float> flat(static_cast<size_t>(plan.n_nodes) * static_cast<size_t>(V));
      for (int32_t u = 0; u < plan.n_nodes; ++u) {
        std::memcpy(flat.data() + static_cast<size_t>(u) * static_cast<size_t>(V),
                    all_logits[static_cast<size_t>(u)].data(), static_cast<size_t>(V) * sizeof(float));
      }
      kps::keel::solospec::VerifyTreeParams vp{};
      vp.greedy = true;
      kps::keel::solospec::VerifyTreeResult vr{};
      if (!kps::keel::solospec::verify_tree_host(plan, flat.data(), V, vp, vr) || vr.n_committed <= 0) {
        std::cerr << "solospec bench verify_tree_host failed\n";
        return 1;
      }
      const int32_t D = engine.arch().dim;
      const int32_t lnode = vr.accepted_path[static_cast<size_t>(vr.accepted_path_len - 1)];
      std::span<const float> lh(
          all_h.data() + static_cast<size_t>(lnode) * static_cast<size_t>(D), static_cast<size_t>(D));
      if (!engine.commit_tree_path(
              base_pos, std::span<const int32_t>(vr.accepted_path.data(), static_cast<size_t>(vr.accepted_path_len)),
              lh, err)) {
        std::cerr << "solospec bench commit_tree_path failed: " << err << "\n";
        return 1;
      }
      engine.set_active_mtp_valid_start(std::max(0, engine.active_pos() - 1));
      engine.set_active_mtp_pos(std::max(0, engine.active_pos() - 1));
      update_carry_state_from_verify(
          carry, B_ss, engine.solospec_config().carry_top_k, vr.rejected_suffix_nodes, all_logits, V);
      emitted_total += vr.n_committed;
      proposed_total += (plan.n_nodes - 1);
      accepted_total += vr.accepted_draft_count;
      cur_tok = vr.committed_tokens[static_cast<size_t>(vr.n_committed - 1)];
      steps++;
    }
    if (steps > 0) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      const double tps = (ms > 0.0) ? (1000.0 * emitted_total / ms) : 0.0;
      const double kv_mib = engine.total_kv_resident_bytes() / (1024.0 * 1024.0);
      std::cout << "  tg" << std::setw(3) << emitted_total << " (solospec B=" << B_ss << ",N=" << N_ss << ") : "
                << std::fixed << std::setprecision(2) << tps << " tok/s  ("
                << ms << " ms, " << steps << " steps";
      if (proposed_total > 0) {
        std::cout << ", acc=" << accepted_total << "/" << proposed_total << " "
                  << (100.0 * accepted_total / proposed_total) << "%";
      }
      std::cout << ", kv=" << kv_mib << " MiB)\n";
    }
  }

  // 3. Multi-slot batched decode benchmarks: B = 2, 4, 8, 16 (up to engine.max_slots())
  for (int32_t B : {2, 4, 8, 16}) {
    if (B > engine.max_slots()) continue;
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    for (int32_t i = 0; i < B; ++i) {
      sids[static_cast<size_t>(i)] = i;
      engine.reset_slot(i);
      engine.select_slot(i);
      if (!engine.prefill(seed_prompt, toks[static_cast<size_t>(i)], nullptr, /*warm_mtp=*/false, err)) {
        std::cerr << "multi prefill B=" << B << " failed: " << err << "\n";
        return 1;
      }
    }
    const int32_t n_steps = 32;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t st = 0; st < n_steps; ++st) {
      std::vector<int32_t> am;
      if (!engine.forward_decode_slots(sids, toks, am, nullptr, err)) {
        std::cerr << "multi decode B=" << B << " failed: " << err << "\n";
        return 1;
      }
      toks = am;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const int32_t total_tok = B * n_steps;
    const double agg_tps = (ms > 0.0) ? (1000.0 * total_tok / ms) : 0.0;
    const double kv_mib = engine.total_kv_resident_bytes() / (1024.0 * 1024.0);
    const double gdp_mib = engine.total_gdp_resident_bytes() / (1024.0 * 1024.0);
    std::cout << "  batch B=" << B << " tg" << total_tok << " : " << std::fixed << std::setprecision(2)
              << agg_tps << " tok/s agg (" << (agg_tps / B) << " tok/s/slot, "
              << "kv=" << std::setprecision(1) << kv_mib << " MiB, gdp=" << gdp_mib << " MiB)\n";
  }

  for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i);
  if (engine.elastic_kv_enabled()) {
    std::cout << "  elastic_kv : reserved=" << std::fixed << std::setprecision(1)
              << (engine.total_kv_reserved_bytes() / (1024.0 * 1024.0))
              << " MiB  after_reset_kv=" << (engine.total_kv_resident_bytes() / (1024.0 * 1024.0))
              << " MiB  after_reset_gdp=" << (engine.total_gdp_resident_bytes() / (1024.0 * 1024.0)) << " MiB\n";
  }
  return 0;
}

int run_self_test() {
  namespace jw = kps::serve::native_json_wire;
  auto check = [](bool cond, const char* msg) {
    if (!cond) {
      std::cerr << "[self-test FAIL] " << msg << "\n";
      return false;
    }
    return true;
  };

  // 1. CLI & --kv-quant parsing tests
  {
    CliOptions o{};
    std::string e;
    const char* argv_def[] = {"annul_nemochonk_serve", "--model", "m.gguf"};
    if (!check(parse_cli(3, const_cast<char**>(argv_def), o, e), "default cli parse")) return 1;
    if (!check(o.kv_quant == kps::keel::tq_kv::VellumKvQuantMode::TQ4, "default kv_quant == TQ4")) return 1;
    if (!check(o.kv_blendq == "off", "default kv_blendq == off")) return 1;

    const char* tq_cases[] = {"tq4", "TQ4", "turboquant4", "TurboQuant4"};
    for (const char* v : tq_cases) {
      kps::keel::tq_kv::VellumKvQuantMode m{};
      if (!check(parse_kv_quant(v, m) && m == kps::keel::tq_kv::VellumKvQuantMode::TQ4,
                 "parse_kv_quant tq4 variant")) return 1;
    }
    const char* fp_cases[] = {"fp16", "FP16", "f16", "F16"};
    for (const char* v : fp_cases) {
      kps::keel::tq_kv::VellumKvQuantMode m{};
      if (!check(parse_kv_quant(v, m) && m == kps::keel::tq_kv::VellumKvQuantMode::FP16,
                 "parse_kv_quant fp16 variant")) return 1;
    }
    kps::keel::tq_kv::VellumKvQuantMode bad_m{};
    if (!check(!parse_kv_quant("invalid", bad_m), "invalid kv_quant rejected")) return 1;

    CliOptions o_bad{};
    std::string e_bad;
    const char* argv_bad[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--kv-quant", "bogus"};
    if (!check(!parse_cli(5, const_cast<char**>(argv_bad), o_bad, e_bad) && !e_bad.empty(),
               "cli --kv-quant bogus fails")) return 1;

    const char* bq_ok[] = {
        "off", "idx-f16", "mtp-f16", "idx-f16,mtp-f16", "edges", "early",
        "balanced", "balanced,mtp-f16", "attn:0,7", "idx-f16,attn:0-1,7", "attn:all"};
    for (const char* v : bq_ok) {
      CliOptions o_bq{};
      std::string e_bq;
      const char* argv_bq[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--kv-blendq", v};
      if (!check(parse_cli(5, const_cast<char**>(argv_bq), o_bq, e_bq) && o_bq.kv_blendq == v,
                 "cli --kv-blendq valid spec")) return 1;
    }
    const char* bq_bad[] = {"bogus", "attn:", "attn:4-2", "idx-f16,", "2"};
    for (const char* v : bq_bad) {
      CliOptions o_bq{};
      std::string e_bq;
      const char* argv_bq[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--kv-blendq", v};
      if (!check(!parse_cli(5, const_cast<char**>(argv_bq), o_bq, e_bq) && !e_bq.empty(),
                 "cli --kv-blendq invalid spec rejected")) return 1;
    }

    CliOptions o_ss{};
    std::string e_ss;
    const char* argv_ss[] = {
        "annul_nemochonk_serve", "--model", "m.gguf", "--kv-quant", "FP16",
        "--solospec-adapter", "/tmp/ad", "--solospec-litetree", "/tmp/lt.safetensors",
        "--solospec-block", "12", "--solospec-verify", "8", "--solospec-max-batch", "16",
        "--solospec-tree", "--ink-prompt-reuse", "--solospec-adaptive-b4"};
    if (!check(parse_cli(18, const_cast<char**>(argv_ss), o_ss, e_ss), "solospec flags parse")) return 1;
    if (!check(o_ss.kv_quant == kps::keel::tq_kv::VellumKvQuantMode::FP16 &&
               o_ss.solospec_adapter_path == "/tmp/ad" &&
               o_ss.solospec_litetree_path == "/tmp/lt.safetensors" &&
               o_ss.solospec_block == 12 && o_ss.solospec_verify == 8 &&
               o_ss.solospec_max_batch == 16 && o_ss.solospec_tree_override == 1 &&
               o_ss.ink_prompt_reuse && o_ss.adaptive_b4,
               "solospec parsed field values")) return 1;

    if (!check(o.min_slot_tps == 10.0 && o.max_active_decode == 0,
               "default min_slot_tps == 10.0 and max_active_decode == 0")) return 1;
    CliOptions o_cap{};
    std::string e_cap;
    const char* argv_cap[] = {
        "annul_nemochonk_serve", "--model", "m.gguf",
        "--min-slot-tps", "12.5", "--max-active-decode", "16"};
    if (!check(parse_cli(7, const_cast<char**>(argv_cap), o_cap, e_cap) &&
               o_cap.min_slot_tps == 12.5 && o_cap.max_active_decode == 16,
               "--min-slot-tps and --max-active-decode parse")) return 1;
    CliOptions o_bad_tps{};
    const char* argv_bad_tps[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--min-slot-tps", "-1.0"};
    if (!check(!parse_cli(5, const_cast<char**>(argv_bad_tps), o_bad_tps, e_cap),
               "negative --min-slot-tps rejected")) return 1;
  }

  // 2. Bus #66777 accounting invariants: single-turn & multi-turn long [THINK] + hit_stop/max_tokens + split subword
  {
    constexpr int32_t kTokThinkOpen = 10;
    constexpr int32_t kTokThinkClose = 11;
    constexpr int32_t kTokWord = 20;
    constexpr int32_t kTokAns = 21;
    constexpr int32_t kTokEog = 2;
    constexpr int32_t kTokBracketL = 30;
    constexpr int32_t kTokThinkWord = 31;
    constexpr int32_t kTokBracketR = 32;

    auto piece_of = [&](int32_t tid) -> std::string {
      switch (tid) {
        case kTokThinkOpen: return "[THINK]";
        case kTokThinkClose: return "[/THINK]";
        case kTokWord: return "step ";
        case kTokAns: return "ok";
        case kTokBracketL: return "[";
        case kTokThinkWord: return "THINK";
        case kTokBracketR: return "]";
        default: return "x";
      }
    };

    auto run_ledger_sim = [&](size_t prompt_len,
                              size_t cached_len,
                              const std::vector<int32_t>& emitted,
                              const std::vector<std::string>& stops,
                              int32_t max_tokens,
                              size_t& out_comp,
                              size_t& out_reas,
                              std::string& out_fr,
                              std::string& out_usage,
                              std::string& out_timings,
                              std::string& out_sse_final) {
      NanoStreamParser parser(stops, "req-sim");
      bool in_think = false;
      size_t gen_toks = 0;
      size_t reas_toks = 0;
      std::string fr = "stop";
      for (int32_t tid : emitted) {
        if (tid == kTokEog) {
          fr = "stop";
          break;
        }
        ++gen_toks;
        const bool was = in_think;
        const ParseDelta pd = parser.feed(piece_of(tid));
        classify_reasoning_token(tid, kTokThinkOpen, kTokThinkClose, was, parser.is_in_think(), in_think, reas_toks);
        if (pd.hit_stop) {
          fr = "stop";
          break;
        }
        if (static_cast<int32_t>(gen_toks) >= max_tokens) {
          fr = "length";
          break;
        }
      }
      (void)parser.finish();
      out_comp = gen_toks;
      out_reas = reas_toks;
      out_fr = fr;
      out_usage = build_usage_json(prompt_len, cached_len, gen_toks, reas_toks);
      out_timings = build_timings_json(prompt_len, cached_len, gen_toks, 12.5, 48.25, true, 16, 12, 4, 4);
      out_sse_final = build_sse_chunk("req-sim", 123456, "mistral5-nano", "{}", fr.c_str(), &out_usage, &out_timings);
    };

    // Case 2a: Single-turn long [THINK] (1200 reasoning tokens + 40 answer tokens + EOG)
    std::vector<int32_t> turn1_emitted;
    turn1_emitted.push_back(kTokThinkOpen);
    for (int i = 0; i < 1200; ++i) turn1_emitted.push_back(kTokWord);
    turn1_emitted.push_back(kTokThinkClose);
    for (int i = 0; i < 40; ++i) turn1_emitted.push_back(kTokAns);
    turn1_emitted.push_back(kTokEog);

    size_t c1 = 0, r1 = 0;
    std::string fr1, u1, t1, sse1;
    run_ledger_sim(117, 0, turn1_emitted, {}, 8192, c1, r1, fr1, u1, t1, sse1);
    if (!check(c1 == 1242 && r1 == 1202 && r1 <= c1, "single-turn long [THINK] counts")) return 1;
    auto u1o = jw::object(u1);
    auto u1_det = jw::object(u1o.at("completion_tokens_details"));
    auto t1o = jw::object(t1);
    if (!check(jw::unsigned_integer(u1o.at("prompt_tokens"), "prompt_tokens") == 117 &&
               jw::unsigned_integer(u1o.at("completion_tokens"), "completion_tokens") == 1242 &&
               jw::unsigned_integer(u1_det.at("reasoning_tokens"), "reasoning_tokens") == 1202 &&
               jw::unsigned_integer(t1o.at("prompt_n"), "prompt_n") == 117 &&
               jw::unsigned_integer(t1o.at("cache_n"), "cache_n") == 0 &&
               jw::unsigned_integer(t1o.at("predicted_n"), "predicted_n") == 1242,
               "single-turn usage + timings JSON fields")) return 1;
    if (!check(sse1.find("\"completion_tokens_details\":{\"reasoning_tokens\":1202}") != std::string::npos &&
               sse1.find("\"timings\":{\"prompt_n\":117,\"cache_n\":0,\"predicted_n\":1242") != std::string::npos,
               "SSE include_usage chunk contains reasoning_tokens and timings")) return 1;

    // Case 2b: Multi-turn render_mistral5_request & isolated Turn 2 ledger
    kps::serve::RenderedPrompt r_echo, r_strip;
    std::string r_err;
    SamplingParams sp_echo{}, sp_strip{};
    const std::string body_echo =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"long think\",\"content\":\"answer\"},"
        "{\"role\":\"user\",\"content\":\"next\"}],\"max_completion_tokens\":64}";
    const std::string body_strip =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
        "{\"role\":\"assistant\",\"content\":\"answer\"},"
        "{\"role\":\"user\",\"content\":\"next\"}],\"max_tokens\":64}";
    if (!check(render_mistral5_request(body_echo, 8192, r_echo, sp_echo, r_err), "render echoed")) return 1;
    if (!check(render_mistral5_request(body_strip, 8192, r_strip, sp_strip, r_err), "render stripped")) return 1;
    if (!check(sp_echo.max_tokens == 64 && sp_strip.max_tokens == 64, "max_completion_tokens == max_tokens")) return 1;
    if (!check(r_echo.str().find("[THINK]long think[/THINK]") != std::string::npos &&
               r_strip.str().find("[THINK]") == std::string::npos,
               "chat_template renders echoed reasoning_content and omits stripped")) return 1;

    // Turn 2 generates 28 tokens (10 think + 18 answer), cached_tokens = 1862, prompt_tokens = 2014
    std::vector<int32_t> turn2_emitted = {kTokThinkOpen};
    for (int i = 0; i < 8; ++i) turn2_emitted.push_back(kTokWord);
    turn2_emitted.push_back(kTokThinkClose);
    for (int i = 0; i < 18; ++i) turn2_emitted.push_back(kTokAns);
    turn2_emitted.push_back(kTokEog);
    size_t c2 = 0, r2 = 0;
    std::string fr2, u2, t2, sse2;
    run_ledger_sim(2014, 1862, turn2_emitted, {}, 8192, c2, r2, fr2, u2, t2, sse2);
    auto u2o = jw::object(u2);
    auto t2o = jw::object(t2);
    if (!check(c2 == 28 && r2 == 10 &&
               jw::unsigned_integer(u2o.at("prompt_tokens"), "prompt_tokens") == 2014 &&
               jw::unsigned_integer(t2o.at("prompt_n"), "prompt_n") +
                   jw::unsigned_integer(t2o.at("cache_n"), "cache_n") == 2014 &&
               jw::unsigned_integer(t2o.at("predicted_n"), "predicted_n") == 28,
               "multi-turn prompt_n + cache_n == prompt_tokens and Turn 2 completion isolated")) return 1;

    // Case 2c: hit_stop mid-[THINK] & max_tokens mid-[THINK] & split subword [THINK]
    std::vector<int32_t> mid_stop_emitted = {kTokBracketL, kTokThinkWord, kTokBracketR, kTokWord, kTokWord, kTokWord, kTokAns};
    size_t c3 = 0, r3 = 0;
    std::string fr3, u3, t3, sse3;
    run_ledger_sim(50, 0, mid_stop_emitted, {"step step"}, 8192, c3, r3, fr3, u3, t3, sse3);
    if (!check(fr3 == "stop" && c3 == 5 && r3 == 3, "split subword [THINK] + hit_stop mid-think")) return 1;

    size_t c4 = 0, r4 = 0;
    std::string fr4, u4, t4, sse4;
    run_ledger_sim(50, 0, turn1_emitted, {}, 25, c4, r4, fr4, u4, t4, sse4);
    if (!check(fr4 == "length" && c4 == 25 && r4 == 25 && r4 <= c4, "max_tokens mid-think")) return 1;

    // Case 2d: Stray [/THINK] outside [THINK] goes to content and does NOT increment reasoning_tokens
    {
      std::vector<int32_t> stray_emitted = {kTokAns, kTokThinkClose, kTokAns, kTokEog};
      size_t c5 = 0, r5 = 0;
      std::string fr5, u5, t5, sse5;
      run_ledger_sim(20, 0, stray_emitted, {}, 8192, c5, r5, fr5, u5, t5, sse5);
      if (!check(fr5 == "stop" && c5 == 3 && r5 == 0,
                 "stray [/THINK] outside [THINK] not counted as reasoning")) return 1;
    }

    // Case 2e: prefix:true assistant turn ending in unclosed [THINK] sets starts_in_think and parser state
    {
      SamplingParams sp_open{}, sp_closed{}, sp_noprefix{};
      kps::serve::RenderedPrompt p_open, p_closed, p_noprefix;
      std::string p_err;
      const std::string body_open_blk =
          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
          "{\"role\":\"assistant\",\"prefix\":true,"
          "\"content\":[{\"type\":\"thinking\",\"thinking\":\"partial\",\"closed\":false}]}]}";
      const std::string body_open_str =
          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
          "{\"role\":\"assistant\",\"prefix\":true,\"content\":\"[THINK]partial\"}]}";
      const std::string body_closed =
          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
          "{\"role\":\"assistant\",\"prefix\":true,\"content\":\"[THINK]done[/THINK]ans\"}]}";
      const std::string body_noprefix =
          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
          "{\"role\":\"assistant\",\"content\":\"[THINK]partial\"}]}";
      if (!check(render_mistral5_request(body_open_blk, 8192, p_open, sp_open, p_err) &&
                 sp_open.starts_in_think,
                 "prefix:true unclosed thinking part -> starts_in_think")) return 1;
      sp_open = {};
      if (!check(render_mistral5_request(body_open_str, 8192, p_open, sp_open, p_err) &&
                 sp_open.starts_in_think,
                 "prefix:true unclosed [THINK] string -> starts_in_think")) return 1;
      if (!check(render_mistral5_request(body_closed, 8192, p_closed, sp_closed, p_err) &&
                 !sp_closed.starts_in_think,
                 "prefix:true closed [/THINK] -> !starts_in_think")) return 1;
      if (!check(render_mistral5_request(body_noprefix, 8192, p_noprefix, sp_noprefix, p_err) &&
                 !sp_noprefix.starts_in_think,
                 "non-prefix -> !starts_in_think")) return 1;

      NanoStreamParser p_init({}, "req-pref");
      p_init.set_initial_in_think(true);
      bool in_t = true;
      size_t reas_pref = 0;
      const std::vector<int32_t> cont = {kTokWord, kTokWord, kTokThinkClose, kTokAns};
      std::string got_reas, got_cont;
      for (int32_t tid : cont) {
        const bool was = in_t;
        const ParseDelta d = p_init.feed(piece_of(tid));
        got_reas += d.reasoning;
        got_cont += d.content;
        classify_reasoning_token(tid, kTokThinkOpen, kTokThinkClose, was, p_init.is_in_think(), in_t, reas_pref);
      }
      const ParseDelta tail = p_init.finish();
      got_reas += tail.reasoning;
      got_cont += tail.content;
      if (!check(reas_pref == 3 && !in_t && got_reas == "step step " && got_cont == "ok",
                 "prefix:true initial InThink ledger + parser routing")) return 1;
    }
  }

  // 3. InkwellPromptIndex + ToolChoiceNodeState + ToolNameTrie + filter_logits_for_verify + verify_tree_host + B4VerifyCosts
  {
    InkwellPromptIndex idx;
    std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
    idx.reset(prompt);
    std::vector<int32_t> hist = prompt;
    hist.push_back(99);
    hist.push_back(10);
    hist.push_back(11);
    hist.push_back(12);
    hist.push_back(13);
    hist.push_back(14);
    hist.push_back(15);
    kps::keel::solospec::VellumTreePlan plan{};
    const int n_cold = idx.propose(prompt, hist, 10, plan, 16);
    if (!check(n_cold >= 3 && plan.n_nodes == n_cold + 1 && plan.token_ids[1] == 16, "InkwellPromptIndex 6-gram cold propose")) return 1;
    idx.settle(n_cold, n_cold, 7);
    hist.push_back(16);
    hist.push_back(17);
    const int n_strong = idx.propose(prompt, hist, 10, plan, 16);
    if (!check(n_strong >= 3 && plan.n_nodes == n_strong + 1 && plan.token_ids[1] == 18, "InkwellPromptIndex 8-gram cursor/strong propose")) return 1;
    idx.settle(n_strong, n_strong, 9);

    kps::serve::ToolNameTrie trie;
    const int32_t tok_get = 4, tok_weather = 5, tok_args = 6, tok_tc = 7, tok_to = 8, tok_tc_end = 9;
    std::vector<int32_t> seq = {tok_get, tok_weather, tok_args};
    trie.add_sequence(seq, 0);
    std::vector<int32_t> forced_out;
    if (!check(trie.forced_chain(0, forced_out, 8) == 3 && forced_out == seq &&
               trie.is_token_allowed(0, tok_get) && !trie.is_token_allowed(0, tok_weather),
               "ToolNameTrie forced_chain and is_token_allowed")) return 1;
    kps::serve::SlotNgramTable snt(256);
    std::vector<int32_t> rep_hist = {10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13};
    kps::serve::SlotNgramOps::index_range(snt, rep_hist, 0, 4, 8);
    std::vector<int32_t> snt_drafts;
    int32_t snt_k = 0;
    const int32_t snt_n = kps::serve::SlotNgramOps::propose(snt, rep_hist, 8, 256, snt_drafts, 4, 8, {}, &snt_k);
    if (!check(snt_n >= 3 && snt_k == 4 && snt_drafts[0] == 14 && snt_drafts[1] == 15 && snt_drafts[2] == 16,
               "SlotNgramOps rolling n-gram propose")) return 1;
    NanoSpecialTokens sp_toks{tok_to, tok_tc_end, tok_tc, tok_args};
    ToolChoiceNodeState st0{TcState::InToolName, 0, true};
    ToolChoiceNodeState st1 = advance_tc_node_state(ToolChoiceMode::Required, sp_toks, trie, st0, tok_get);
    if (!check(st1.tc_state == TcState::InToolName && st1.tc_trie_node > 0, "ToolChoiceNodeState clone step 1")) return 1;

    constexpr int32_t V = 16;
    kps::keel::solospec::VellumTreePlan tplan{};
    tplan.base_pos = 10;
    tplan.n_nodes = 3;
    tplan.token_ids[0] = tok_tc;
    tplan.parent_idx[0] = -1;
    tplan.token_ids[1] = tok_get;
    tplan.parent_idx[1] = 0;
    tplan.token_ids[2] = tok_weather;
    tplan.parent_idx[2] = 1;
    if (!check(tplan.rebuild_metadata() && tplan.validate(), "tplan valid")) return 1;

    std::vector<float> vlogits(static_cast<size_t>(3 * V), -10.0f);
    // Node 0 prefers unrelated token 1, but ToolNameTrie masks everything except tok_get!
    vlogits[0 * V + 1] = 10.0f;
    vlogits[0 * V + tok_get] = 2.0f;
    // Node 1 prefers tok_weather
    vlogits[1 * V + tok_weather] = 5.0f;
    // Node 2 prefers tok_args
    vlogits[2 * V + tok_args] = 5.0f;

    ToolChoiceNodeState ntc[3];
    ntc[0] = st0;
    ntc[1] = advance_tc_node_state(ToolChoiceMode::Required, sp_toks, trie, ntc[0], tplan.token_ids[1]);
    ntc[2] = advance_tc_node_state(ToolChoiceMode::Required, sp_toks, trie, ntc[1], tplan.token_ids[2]);
    SamplingParams sp_samp{};
    sp_samp.temperature = 0.8;
    sp_samp.min_p = 0.1;
    sp_samp.top_k = 4;
    sp_samp.top_p = 0.9;
    sp_samp.tool_choice = ToolChoiceMode::Required;
    for (int u = 0; u < 3; ++u) {
      std::span<float> rspan(vlogits.data() + u * V, V);
      apply_tc_mask_to_logits(ToolChoiceMode::Required, sp_toks, trie, {}, ntc[u], rspan);
      filter_logits_for_verify(sp_samp, rspan);
    }
    kps::keel::solospec::VerifyTreeParams vp{};
    vp.greedy = false;
    vp.temperature = 0.8f;
    vp.rng_seed = 42;
    kps::keel::solospec::VerifyTreeResult vr{};
    if (!check(kps::keel::solospec::verify_tree_host(tplan, vlogits.data(), V, vp, vr), "verify_tree_host")) return 1;
    if (!check(vr.n_committed == 3 &&
               vr.committed_tokens[0] == tok_get &&
               vr.committed_tokens[1] == tok_weather &&
               vr.committed_tokens[2] == tok_args,
               "ToolNameTrie + min_p/top_p/top_k + verify_tree_host exact path")) return 1;

    kps::keel::solospec::B4VerifyCosts b4{};
    if (!check(!b4.permit(), "B4 initially unpermitted before 2 plain observations")) return 1;
    if (!check(should_wait_b4_plain_for_fallback(true, true, b4, 0.0),
               "B4 calibrating forces plain 1-token fallback over MTP")) return 1;
    b4.settle_split(1, 1, 0.0, 20.0);
    b4.settle_split(1, 1, 0.0, 18.0);
    if (!check(b4.permit(), "B4 permitted after 2 plain observations")) return 1;

    // Weak SoloSpec draft skip (N <= 1, b4_draft_ms > 0) must wait for plain 1-token decode and charge
    // b4_draft_ms via settle_split(1, 1, b4_draft_ms, plain_ms) until SoloSpec retires.
    for (int step = 0; step < 64 && !b4.retired; ++step) {
      const double weak_draft_ms = 12.0;
      if (!check(should_wait_b4_plain_for_fallback(true, true, b4, weak_draft_ms),
                 "B4 weak draft skip forces plain 1-token settle even if mtp_depth > 0")) return 1;
      b4.settle_split(1, 1, weak_draft_ms, 19.0);
    }
    if (!check(b4.retired && !b4.permit(), "B4 retires unproductive SoloSpec drafts via weak-draft settle_split")) return 1;
    if (!check(!should_wait_b4_plain_for_fallback(true, true, b4, 0.0),
               "Retired B4 with 0 draft cost allows native blk.40 MTP (if mtp_depth>0) or plain fallback")) return 1;

    // Temperature 1/T scaling on dcands when preserve_draft_mass == false
    std::vector<kps::keel::solospec::DraftDepthCandidates> dc(1);
    dc[0].token_ids = {1, 2};
    dc[0].log_probs = {-0.5f, -1.5f};
    scale_draft_candidates_temperature(dc, 0.5, /*preserve_draft_mass=*/false);
    // diff was 1.0, at T=0.5 scaled diff is 2.0 => p0 = 1 / (1 + e^-2)
    const double expect_lp0 = -std::log(1.0 + std::exp(-2.0));
    if (!check(std::abs(static_cast<double>(dc[0].log_probs[0]) - expect_lp0) < 1e-4,
               "scale_draft_candidates_temperature applies 1/T renormalization")) return 1;
  }

  // 4. #67230 Red-Team Regressions: Multi-slot continuous batching, TC bypass, bounded filter_logits, cancel
  {
    if (!check(should_use_single_slot_spec(1) && !should_use_single_slot_spec(2) &&
               !should_use_single_slot_spec(4),
               "should_use_single_slot_spec enables tree only for K==1")) return 1;

    if (!check(should_bypass_spec_for_tc(TcState::AwaitStart) &&
               should_bypass_spec_for_tc(TcState::ForceToolCalls) &&
               should_bypass_spec_for_tc(TcState::InToolName) &&
               !should_bypass_spec_for_tc(TcState::Unconstrained) &&
               !should_bypass_spec_for_tc(TcState::AutoWatch) &&
               !should_bypass_spec_for_tc(TcState::InThink) &&
               !should_bypass_spec_for_tc(TcState::InThinkAuto) &&
               !should_bypass_spec_for_tc(TcState::InToolArgs),
               "should_bypass_spec_for_tc bypasses grammar/trie-forced tokens")) return 1;

    // filter_logits_for_verify with min_p == 0 && top_p < 1.0 floors deep tail at max_l - 24*T
    {
      SamplingParams sp_f{};
      sp_f.temperature = 0.5;
      sp_f.min_p = 0.0;
      sp_f.top_p = 0.9;
      sp_f.top_k = 0;
      std::vector<float> fl(1024, -100.0f);
      fl[0] = 10.0f;
      fl[1] = 8.0f;
      fl[2] = -3.0f;  // < max_l - 24*0.5 = -2.0 -> masked to -inf by floor!
      filter_logits_for_verify(sp_f, fl);
      if (!check(std::isfinite(fl[0]) && std::isinf(fl[2]) && fl[2] < 0.0f &&
                 std::isinf(fl[500]) && fl[500] < 0.0f,
                 "filter_logits_for_verify bounds min_p=0 top_p<1 tail cleanly")) return 1;
    }

    // Streaming cancellation via NanoSseStream + transport_cancelled
    {
      auto r_sse = std::make_shared<NanoRequest>();
      std::atomic<bool> disconnected{false};
      std::atomic<int> wakes{0};
      r_sse->transport_cancelled = [&]() { return disconnected.load(std::memory_order_acquire); };
      NanoSseStream stream(r_sse, [&]() { wakes.fetch_add(1, std::memory_order_relaxed); });
      disconnected.store(true, std::memory_order_release);
      std::string ev;
      if (!check(!stream.next(&ev) &&
                 r_sse->cancelled.load(std::memory_order_acquire) &&
                 wakes.load(std::memory_order_relaxed) >= 1,
                 "NanoSseStream::next detects transport_cancelled and sets cancelled")) return 1;
    }

    // Non-streaming cancellation via wait_nano_request_until_done_or_cancelled
    {
      auto r_wait = std::make_shared<NanoRequest>();
      std::atomic<bool> disconnected{true};
      std::atomic<int> wakes{0};
      r_wait->transport_cancelled = [&]() { return disconnected.load(std::memory_order_acquire); };
      const bool ok_done = wait_nano_request_until_done_or_cancelled(
          r_wait, [&]() { wakes.fetch_add(1, std::memory_order_relaxed); });
      if (!check(!ok_done &&
                 r_wait->cancelled.load(std::memory_order_acquire) &&
                 wakes.load(std::memory_order_relaxed) >= 1,
                 "wait_nano_request_until_done_or_cancelled returns 499 path on transport_cancelled")) return 1;
    }

    // Dynamic >= 10 tok/s per-caller concurrency admission gate
    {
      if (!check(can_admit_active(0, 32, 0, 10.0, 9.5, 16.0) &&
                 can_admit_active(1, 32, 0, 10.0, 9.5, 16.0),
                 "can_admit_active always admits active_now=0/1")) return 1;
      if (!check(can_admit_active(16, 32, 0, 10.0, 11.9, 16.0) &&
                 can_admit_active(18, 32, 0, 10.0, 11.9, 16.0) &&
                 !can_admit_active(19, 32, 0, 10.0, 11.9, 16.0),
                 "can_admit_active scales from K=16 @ 11.9 tok/s up to 19 and caps before < 10.0 tok/s")) return 1;
      if (!check(!can_admit_active(2, 32, 0, 10.0, 9.5, 2.0),
                 "can_admit_active caps immediately when ema_batched_slot_tps < min_slot_tps")) return 1;
      if (!check(can_admit_active(7, 32, 8, 10.0, 25.0, 8.0) &&
                 !can_admit_active(8, 32, 8, 10.0, 25.0, 8.0),
                 "can_admit_active enforces explicit max_active_decode=8")) return 1;
      if (!check(can_admit_active(31, 32, 0, 0.0, 5.0, 16.0) &&
                 !can_admit_active(32, 32, 0, 0.0, 5.0, 16.0),
                 "min_slot_tps=0 disables dynamic throttle up to slots_cap")) return 1;
    }

    // Exact lossless speculative rejection sampling (model-card temp=1.0, top_p=1.0, min_p=0.005)
    {
      CliOptions o_mb{};
      std::string e_mb;
      const char* argv_mb[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--mtp-batch-depth", "2",
                               "--mtp-override", "/tmp/blk40.safetensors", "--mtp-lora", "/tmp/ml",
                               "--mtp-litetree", "/tmp/mlt.safetensors", "--solospec-spine-cap", "4"};
      if (!check(parse_cli(13, const_cast<char**>(argv_mb), o_mb, e_mb) &&
                     o_mb.mtp_batch_depth == 2 &&
                     o_mb.mtp_override_path == "/tmp/blk40.safetensors" &&
                     o_mb.mtp_lora_path == "/tmp/ml" &&
                     o_mb.solospec_litetree_path == "/tmp/mlt.safetensors" &&
                     o_mb.solospec_spine_cap == 4,
                 "--mtp-batch-depth / --mtp-override / --mtp-lora / --mtp-litetree / --solospec-spine-cap parse cleanly")) return 1;
      CliOptions o_bad_sc{};
      std::string e_bad_sc;
      const char* argv_bad_sc[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--solospec-spine-cap", "-1"};
      if (!check(!parse_cli(5, const_cast<char**>(argv_bad_sc), o_bad_sc, e_bad_sc),
                 "--solospec-spine-cap rejects -1")) return 1;

      // Wave 6 shortlist CLI & strict float32 nextafterf minp_delta superset guarantee at extreme T
      {
        CliOptions o_sl{};
        std::string e_sl;
        const char* argv_sl[] = {"annul_nemochonk_serve", "--model", "m.gguf",
                                 "--lm-head-shortlist", "2b", "--lm-head-shortlist-k", "2048"};
        if (!check(parse_cli(7, const_cast<char**>(argv_sl), o_sl, e_sl) &&
                       o_sl.lm_head_shortlist_mode == kps::keel::MuseLmHeadShortlistMode::TwoBit &&
                       o_sl.lm_head_shortlist_k == 2048,
                   "--lm-head-shortlist / --lm-head-shortlist-k parse cleanly")) return 1;
        CliOptions o_sl_bad{};
        const char* argv_sl_bad[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--lm-head-shortlist", "bogus"};
        if (!check(!parse_cli(5, const_cast<char**>(argv_sl_bad), o_sl_bad, e_sl),
                   "invalid --lm-head-shortlist rejected")) return 1;
        for (double T : {1.0, 10.0, 100.0, 1e4}) {
          const double mp = 0.005;
          const float safe_d = compute_safe_minp_delta(T, mp);
          const double exact_d = T * std::log(mp) - 1e-6;
          if (!check(static_cast<double>(safe_d) < exact_d,
                     "compute_safe_minp_delta strictly below double logit floor at extreme T")) return 1;
        }
      }

      SamplingParams sp_mc{};
      sp_mc.temperature = 1.0;
      sp_mc.top_p = 1.0;
      sp_mc.min_p = 0.005;
      // Target puts mass on {0, 1, 2, 3}; draft is badly mismatched & puts mass on {1, 2, 4} (disjoint {0,3} vs {4}!)
      const std::vector<float> t_logits = {2.0f, 1.5f, 0.5f, -0.5f, -20.0f, -20.0f};
      const std::vector<float> q_logits = {-20.0f, 2.2f, -0.3f, -20.0f, 1.0f, -20.0f};
      std::vector<SparseProbEntry> p_true, q_true, sp_p, sp_diff;
      int32_t bp = 0, bq = 0;
      build_filtered_probs(sp_mc, t_logits, p_true, bp);
      build_filtered_probs(sp_mc, q_logits, q_true, bq);
      std::vector<double> expected(6, 0.0);
      for (const auto& e : p_true) expected[static_cast<size_t>(e.id)] = e.p;

      std::mt19937_64 drng(12345), vrng(67890);
      std::vector<int64_t> counts(6, 0);
      constexpr int64_t kTrials = 100000;
      for (int64_t i = 0; i < kTrials; ++i) {
        const int32_t dtok = sample_from_sparse_probs(q_true, bq, drng);
        int32_t out = -1;
        (void)spec_verify_step_exact(sp_mc, t_logits, dtok, q_true, vrng, out, sp_p, sp_diff);
        counts[static_cast<size_t>(out)]++;
      }
      double max_err = 0.0;
      for (size_t v = 0; v < 6; ++v) {
        const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
        max_err = std::max(max_err, std::fabs(emp - expected[v]));
      }
      if (!check(counts[4] == 0 && counts[5] == 0 && max_err < 0.008,
                 "spec_verify_step_exact reproduces target distribution exactly (max_err < 0.008)")) return 1;

      // Greedy edge case
      SamplingParams sp_g{};
      sp_g.temperature = 0.0;
      int32_t out_g = -1;
      const bool acc_hit = spec_verify_step_exact(sp_g, t_logits, 0, q_true, vrng, out_g, sp_p, sp_diff);
      const bool acc_miss = spec_verify_step_exact(sp_g, t_logits, 1, q_true, vrng, out_g, sp_p, sp_diff);
      if (!check(acc_hit && !acc_miss && out_g == 0,
                 "spec_verify_step_exact handles greedy exact accept/reject")) return 1;

      // Sub-vocab d2t LUT CLI parsing + validation + 100K-trial lossless OOV target verify
      CliOptions o_l4{};
      std::string e_l4;
      const char* argv_l4[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--mtp-depth", "4",
                               "--mtp-draft-vocab", "/tmp/d2t.safetensors", "--mtp-conf-stop", "0.18",
                               "--max-batch", "64", "--mtp-batch-depth", "2",
                               "--dflash-draft", "/tmp/df2", "--dflash-block", "12",
                               "--dflash-max-batch", "4", "--dflash-batch-block", "6"};
      if (!check(parse_cli(21, const_cast<char**>(argv_l4), o_l4, e_l4) &&
                     o_l4.mtp_depth == 4 && o_l4.mtp_draft_vocab_path == "/tmp/d2t.safetensors" &&
                     std::fabs(o_l4.mtp_conf_stop - 0.18) < 1e-9 && o_l4.max_batch == 64 &&
                     o_l4.max_batch_set && o_l4.mtp_batch_depth == 2 &&
                     o_l4.dflash_draft_dir == "/tmp/df2" && o_l4.dflash_block_size == 12 &&
                     o_l4.dflash_max_batch == 4 && o_l4.dflash_batch_block == 6,
                 "--mtp-depth 4 / --mtp-draft-vocab / --dflash-draft / --dflash-block / --dflash-max-batch / --dflash-batch-block parse cleanly")) return 1;
      const char* bad_d5[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--mtp-depth", "5"};
      const char* bad_cs[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--mtp-conf-stop", "1.5"};
      const char* bad_bd[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--mtp-batch-depth", "4"};
      const char* bad_dfb[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--dflash-block", "17"};
      const char* bad_dfmb[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--dflash-max-batch", "65"};
      const char* bad_dfbb[] = {"annul_nemochonk_serve", "--model", "m.gguf", "--dflash-batch-block", "9"};
      CliOptions o_tmp{};
      std::string e_tmp;
      if (!check(!parse_cli(5, const_cast<char**>(bad_d5), o_tmp, e_tmp) &&
                 !parse_cli(5, const_cast<char**>(bad_cs), o_tmp, e_tmp) &&
                 !parse_cli(5, const_cast<char**>(bad_bd), o_tmp, e_tmp) &&
                 !parse_cli(5, const_cast<char**>(bad_dfb), o_tmp, e_tmp) &&
                 !parse_cli(5, const_cast<char**>(bad_dfmb), o_tmp, e_tmp) &&
                 !parse_cli(5, const_cast<char**>(bad_dfbb), o_tmp, e_tmp),
                 "invalid --mtp-depth / --mtp-conf-stop / --mtp-batch-depth / --dflash-* rejected")) return 1;
      std::vector<int32_t> good_lut(128);
      for (int32_t i = 0; i < 128; ++i) good_lut[static_cast<size_t>(i)] = 255 - i;
      std::vector<int32_t> bad_dup = good_lut; bad_dup[5] = bad_dup[0];
      std::vector<int32_t> bad_oob = good_lut; bad_oob[3] = 256;
      std::vector<int32_t> bad_mod(64, 0);
      for (int32_t i = 0; i < 64; ++i) bad_mod[static_cast<size_t>(i)] = i;
      if (!check(kps::keel::validate_mtp_draft_vocab_lut(good_lut, 256, e_tmp) &&
                 !kps::keel::validate_mtp_draft_vocab_lut(bad_dup, 256, e_tmp) &&
                 !kps::keel::validate_mtp_draft_vocab_lut(bad_oob, 256, e_tmp) &&
                 !kps::keel::validate_mtp_draft_vocab_lut(bad_mod, 256, e_tmp),
                 "validate_mtp_draft_vocab_lut accepts valid 128-aligned unique LUT and rejects dup/OOB/mod128")) return 1;

      // Exact sub-vocab d2t lossless rejection sampling: target puts mass on {0,1,2,3}, OOV tokens {0,3} absent from d2t={1,2,4,5}
      const std::vector<int32_t> sub_d2t = {1, 2, 4, 5};
      const std::vector<float> q_sub = {2.2f, -0.3f, 1.0f, -20.0f};
      std::vector<SparseProbEntry> q_mapped;
      int32_t bq_m = 0;
      build_filtered_probs(sp_mc, q_sub, q_mapped, bq_m);
      remap_sparse_probs_d2t(q_mapped, bq_m, sub_d2t);
      std::vector<int64_t> sub_counts(6, 0);
      for (int64_t i = 0; i < kTrials; ++i) {
        const int32_t dtok = sample_from_sparse_probs(q_mapped, bq_m, drng);
        int32_t out = -1;
        (void)spec_verify_probs_exact(sp_mc, p_true, bp, dtok, q_mapped, vrng, out, sp_diff);
        sub_counts[static_cast<size_t>(out)]++;
      }
      double sub_max_err = 0.0;
      for (size_t v = 0; v < 6; ++v) {
        const double emp = static_cast<double>(sub_counts[v]) / static_cast<double>(kTrials);
        sub_max_err = std::max(sub_max_err, std::fabs(emp - expected[v]));
      }
      if (!check(sub_counts[4] == 0 && sub_counts[5] == 0 && sub_max_err < 0.008 && sub_counts[0] > 0 && sub_counts[3] > 0,
                 "d2t sub-vocab speculative verify is 100% lossless including OOV target tokens")) return 1;

      // Verify build_filtered_probs_from_minp remaps d2t on EVERY early-return path
      {
        const std::vector<int32_t> tiny_d2t = {10, 20, 30, 40};
        std::vector<SparseProbEntry> op;
        int32_t ob = -1;

        // (a) order.size() == 1 (sharp candidate)
        const std::vector<int32_t> ids_sharp = {1, 2};
        const std::vector<float> lg_sharp = {5.0f, -10.0f};
        kps::keel::NemoChonkAqlEngine::MinpRowData r_sharp{};
        r_sharp.count = 2; r_sharp.best_id = 1; r_sharp.max_logit = 5.0f;
        r_sharp.ids = ids_sharp; r_sharp.logits = lg_sharp;
        r_sharp.vocab_size = 4; r_sharp.is_draft_vocab = true;
        SamplingParams sp_a{}; sp_a.temperature = 1.0; sp_a.min_p = 0.05; sp_a.top_p = 1.0;
        build_filtered_probs_from_minp(sp_a, r_sharp, 4, op, ob, &tiny_d2t);
        if (!check(ob == 20 && op.size() == 1u && op[0].id == 20,
                   "minp d2t remap on order.size()==1 early return")) return 1;

        // (b) temperature <= 0
        SamplingParams sp_b{}; sp_b.temperature = 0.0; sp_b.min_p = 0.05;
        r_sharp.best_id = 2;
        build_filtered_probs_from_minp(sp_b, r_sharp, 4, op, ob, &tiny_d2t);
        if (!check(ob == 30 && op.size() == 1u && op[0].id == 30,
                   "minp d2t remap on temp<=0 early return")) return 1;

        // (c) cand.empty()
        const std::vector<int32_t> ids_empty = {3};
        const std::vector<float> lg_empty = {-100.0f};
        kps::keel::NemoChonkAqlEngine::MinpRowData r_empty{};
        r_empty.count = 1; r_empty.best_id = 3; r_empty.max_logit = 5.0f;
        r_empty.ids = ids_empty; r_empty.logits = lg_empty;
        r_empty.vocab_size = 4; r_empty.is_draft_vocab = true;
        build_filtered_probs_from_minp(sp_a, r_empty, 4, op, ob, &tiny_d2t);
        if (!check(ob == 40 && op.size() == 1u && op[0].id == 40,
                   "minp d2t remap on cand.empty() early return")) return 1;

        // (d) !isfinite(sum)
        const std::vector<int32_t> ids_inf = {1, 2};
        const std::vector<float> lg_inf = {1000.0f, 999.0f};
        kps::keel::NemoChonkAqlEngine::MinpRowData r_inf{};
        r_inf.count = 2; r_inf.best_id = 1; r_inf.max_logit = 0.0f;
        r_inf.ids = ids_inf; r_inf.logits = lg_inf;
        r_inf.vocab_size = 4; r_inf.is_draft_vocab = true;
        build_filtered_probs_from_minp(sp_a, r_inf, 4, op, ob, &tiny_d2t);
        if (!check(ob == 20 && op.size() == 1u && op[0].id == 20,
                   "minp d2t remap on non-finite sum early return")) return 1;
      }

      // Verify --dflash-tree-nodes / --dflash-tree-sigma CLI parsing & Coupled Gumbel-Max exactness
      {
        CliOptions o_df{};
        std::string e_df;
        const char* argv_df[] = {
            "annul_nemochonk_serve", "--model", "m.gguf",
            "--dflash-tree-nodes", "24", "--dflash-tree-sigma", "1.5"};
        if (!check(parse_cli(7, const_cast<char**>(argv_df), o_df, e_df) &&
                   o_df.dflash_tree_nodes == 24 &&
                   !o_df.dflash_tree_auto() &&
                   o_df.dflash_tree_enabled() &&
                   std::fabs(o_df.dflash_tree_sigma - 1.5) < 1e-9,
                   "--dflash-tree-nodes and --dflash-tree-sigma parse")) return 1;
        CliOptions o_df_auto{};
        const char* argv_df_auto[] = {
            "annul_nemochonk_serve", "--model", "m.gguf",
            "--dflash-tree-nodes", "auto", "--dflash-tree-min-prob", "0.12"};
        if (!check(parse_cli(7, const_cast<char**>(argv_df_auto), o_df_auto, e_df) &&
                   o_df_auto.dflash_tree_auto() &&
                   o_df_auto.dflash_tree_enabled() &&
                   o_df_auto.dflash_tree_nodes == CliOptions::kDFlashTreeNodesAuto &&
                   std::fabs(o_df_auto.dflash_tree_min_prob - 0.12) < 1e-9,
                   "--dflash-tree-nodes auto and --dflash-tree-min-prob parse")) return 1;
        CliOptions o_df_bad{};
        const char* argv_df_bad1[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-nodes", "1"};
        const char* argv_df_bad2[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-nodes", "33"};
        const char* argv_df_bad3[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-sigma", "0.05"};
        const char* argv_df_bad4[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-nodes", "-1"};
        const char* argv_df_bad5[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-min-prob", "1.0"};
        const char* argv_df_bad6[] = {
            "annul_nemochonk_serve", "--model", "m.gguf", "--dflash-tree-min-prob", "-0.01"};
        if (!check(!parse_cli(5, const_cast<char**>(argv_df_bad1), o_df_bad, e_df) &&
                   !parse_cli(5, const_cast<char**>(argv_df_bad2), o_df_bad, e_df) &&
                   !parse_cli(5, const_cast<char**>(argv_df_bad3), o_df_bad, e_df) &&
                   !parse_cli(5, const_cast<char**>(argv_df_bad4), o_df_bad, e_df) &&
                   !parse_cli(5, const_cast<char**>(argv_df_bad5), o_df_bad, e_df) &&
                   !parse_cli(5, const_cast<char**>(argv_df_bad6), o_df_bad, e_df),
                   "--dflash-tree-nodes / --dflash-tree-sigma / --dflash-tree-min-prob bounds reject")) return 1;

        // Coupled Gumbel-Max empirical marginal matches exact target distribution (0.0000 KLD)
        const std::vector<SparseProbEntry> p_exact = {
            {7, 0.45}, {19, 0.30}, {42, 0.15}, {99, 0.10}};
        std::array<int, 4> cg_counts{};
        std::mt19937_64 cg_rng(0xD7A542ULL);
        constexpr int kCgTrials = 60000;
        for (int t = 0; t < kCgTrials; ++t) {
          const int32_t tok = sample_coupled_gumbel_from_sparse_probs(
              p_exact, 7, cg_rng(), 17 + (t & 15));
          for (size_t i = 0; i < p_exact.size(); ++i) {
            if (p_exact[i].id == tok) { ++cg_counts[i]; break; }
          }
        }
        double cg_max_err = 0.0;
        for (size_t i = 0; i < p_exact.size(); ++i) {
          const double emp = static_cast<double>(cg_counts[i]) / static_cast<double>(kCgTrials);
          cg_max_err = std::max(cg_max_err, std::fabs(emp - p_exact[i].p));
        }
        if (!check(cg_max_err < 0.008,
                   "sample_coupled_gumbel_from_sparse_probs exact marginal parity (0.0000 KLD)")) {
          return 1;
        }
      }
    }
  }

  // 5. Pixtral Vision config, CLI flags, early reject, 2D axial RoPE, patch merge & token grid
  {
    CliOptions o_vis{};
    std::string e_vis;
    const char* argv_vis[] = {
        "annul_nemochonk_serve", "--model", "m.gguf",
        "--vision-model", "/tmp/vis.safetensors", "--vision-max-tokens", "512"};
    if (!check(parse_cli(7, const_cast<char**>(argv_vis), o_vis, e_vis) &&
               o_vis.vision_model_path == "/tmp/vis.safetensors" &&
               o_vis.vision_max_tokens == 512,
               "--vision-model and --vision-max-tokens parse")) return 1;
    CliOptions o_vbad{};
    const char* argv_vbad[] = {
        "annul_nemochonk_serve", "--model", "m.gguf", "--vision-max-tokens", "16"};
    if (!check(!parse_cli(5, const_cast<char**>(argv_vbad), o_vbad, e_vis),
               "invalid --vision-max-tokens rejected")) return 1;

    // Early reject image_url when vision is disabled (before base64 decode / subprocess)
    kps::serve::RenderedPrompt vp;
    SamplingParams vsp{};
    std::string verr;
    const std::string img_body =
        "{\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"text\",\"text\":\"read\"},"
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,NOTVALID\"}}]}]}";
    if (!check(!render_mistral5_request(img_body, 128, vp, vsp, verr, /*vision_enabled=*/false) &&
               verr.find("vision model is not loaded") != std::string::npos,
               "image_url rejected before base64 decode when vision disabled")) return 1;

    // Exact native Mistral Pixtral interleaved 2D axial RoPE check: [S, 64]
    const auto vcfg = kps::keel::pixtral_vision::PixtralVisionConfig::DefaultNemoChonkNano();
    std::vector<float> rcos, rsin;
    kps::keel::pixtral_vision::build_pixtral_rope_tables(4, 6, vcfg, rcos, rsin);
    if (!check(rcos.size() == 24u * 64u && rsin.size() == 24u * 64u, "pixtral rope shape")) return 1;
    // Patch (0, 0): all cos=1, sin=0
    if (!check(std::fabs(rcos[0] - 1.0f) < 1e-6f && std::fabs(rsin[0]) < 1e-6f &&
               std::fabs(rcos[32] - 1.0f) < 1e-6f && std::fabs(rsin[32]) < 1e-6f,
               "pixtral rope (0,0) identity")) return 1;
    // Patch (2, 3) = index 2*6 + 3 = 15: verify h uses theta^(-4k/128), w uses theta^(-(4k+2)/128)
    const size_t p15 = 15u * 64u;
    const float exp_h1 = 2.0f / std::pow(10000.0f, 4.0f / 128.0f);
    const float exp_w1 = 3.0f / std::pow(10000.0f, 6.0f / 128.0f);
    if (!check(std::fabs(rcos[p15 + 1] - std::cos(exp_h1)) < 1e-5f &&
               std::fabs(rsin[p15 + 1] - std::sin(exp_h1)) < 1e-5f &&
               std::fabs(rcos[p15 + 32 + 1] - std::cos(exp_w1)) < 1e-5f &&
               std::fabs(rsin[p15 + 32 + 1] - std::sin(exp_w1)) < 1e-5f,
               "pixtral 2D axial rope exact interleaved frequencies")) return 1;

    // 2x2 patch merge F.unfold gather order
    const auto midx = kps::keel::pixtral_vision::build_pixtral_patch_merge_src_indices(4, 6, 2);
    if (!check(midx.size() == 2u * 3u * 4u &&
               midx[0] == 0 && midx[1] == 1 && midx[2] == 6 && midx[3] == 7 &&
               midx[4] == 2 && midx[5] == 3 && midx[6] == 8 && midx[7] == 9 &&
               midx[12] == 12 && midx[13] == 13 && midx[14] == 18 && midx[15] == 19,
               "pixtral 2x2 patch merge src indices")) return 1;

    // Image token grid markers
    const std::string mk = kps::keel::pixtral_vision::build_pixtral_image_token_markers(2, 3);
    if (!check(mk == "[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]",
               "pixtral image token grid markers")) return 1;

    // Resize bounds & unit-28 alignment
    const auto [th, tw] = kps::keel::pixtral_vision::smart_resize_pixtral(3000, 1500, vcfg, 512);
    if (!check(th % 28 == 0 && tw % 28 == 0 && th <= 1540 && tw <= 1540 &&
               (th / 28) * (tw / 28) <= 512,
               "pixtral smart_resize alignment and caps")) return 1;
  }

  // Wave 5: GPU minp_extract + non-identity d2t + order.size()==1 + overflow + conf_stop + spec_verify_probs_exact parity
  {
    constexpr int32_t kFullV = 64;
    // Strictly non-identity d2t LUT: every index i maps to a distinct target token != i
    const std::vector<int32_t> d2t = {17, 29, 41, 53, 61, 11, 23, 37};
    SamplingParams sp{};
    sp.temperature = 1.0;
    sp.min_p = 0.05;
    sp.top_p = 0.95;

    auto simulate_gpu_minp = [&](const std::vector<float>& row_logits, bool is_draft, bool force_ovf,
                                 std::vector<int32_t>& out_ids, std::vector<float>& out_vals) {
      const int32_t V = static_cast<int32_t>(row_logits.size());
      float mx = row_logits[0];
      int32_t best_i = 0;
      for (int32_t i = 1; i < V; ++i) {
        if (row_logits[static_cast<size_t>(i)] > mx) {
          mx = row_logits[static_cast<size_t>(i)];
          best_i = i;
        }
      }
      const double delta = sp.temperature * std::log(sp.min_p) - 1e-4;
      const double floor_l = static_cast<double>(mx) + delta;
      out_ids.clear();
      out_vals.clear();
      for (int32_t i = 0; i < V; ++i) {
        if (static_cast<double>(row_logits[static_cast<size_t>(i)]) >= floor_l) {
          out_ids.push_back(i);
          out_vals.push_back(row_logits[static_cast<size_t>(i)]);
        }
      }
      kps::keel::NemoChonkAqlEngine::MinpRowData r{};
      r.count = static_cast<int32_t>(out_ids.size());
      r.overflow = force_ovf ? 1 : 0;
      r.best_id = best_i;
      r.max_logit = mx;
      r.ids = out_ids;
      r.logits = out_vals;
      r.raw_full_row = force_ovf ? row_logits.data() : nullptr;
      r.vocab_size = V;
      r.is_draft_vocab = is_draft;
      return r;
    };

    // Case A: order.size() == 1 early-return MUST still remap through d2t!
    {
      const std::vector<float> sharp_draft = {-20.f, -20.f, -20.f, 12.0f, -20.f, -20.f, -20.f, -20.f};
      std::vector<int32_t> ids;
      std::vector<float> vals;
      auto minp_r = simulate_gpu_minp(sharp_draft, /*is_draft=*/true, /*force_ovf=*/false, ids, vals);
      std::vector<SparseProbEntry> p_dense, p_minp;
      int32_t best_dense = -1, best_minp = -1;
      build_filtered_probs(sp, sharp_draft, p_dense, best_dense);
      remap_sparse_probs_d2t(p_dense, best_dense, d2t);
      build_filtered_probs_from_minp(sp, minp_r, kFullV, p_minp, best_minp, &d2t);
      if (!check(best_minp == 53 && p_minp.size() == 1u && p_minp[0].id == 53 &&
                 best_dense == best_minp && p_dense.size() == p_minp.size() &&
                 p_dense[0].id == p_minp[0].id,
                 "Wave 5 minp_extract order.size()==1 non-identity d2t remap")) return 1;
    }

    // Case B: multi-candidate + overflow + conf_stop + spec_verify_probs_exact bit-exact parity!
    {
      const std::vector<float> draft_lg = {1.0f, 3.2f, 2.9f, -5.0f, 2.5f, -4.0f, 0.1f, -3.0f};
      std::vector<float> target_lg(static_cast<size_t>(kFullV), -8.0f);
      target_lg[29] = 3.1f;  // d2t[1]
      target_lg[41] = 3.4f;  // d2t[2]
      target_lg[61] = 2.6f;  // d2t[4]
      target_lg[5] = 2.8f;   // non-draft vocab token

      for (bool force_ovf : {false, true}) {
        std::vector<int32_t> d_ids, t_ids;
        std::vector<float> d_vals, t_vals;
        auto d_minp = simulate_gpu_minp(draft_lg, /*is_draft=*/true, force_ovf, d_ids, d_vals);
        auto t_minp = simulate_gpu_minp(target_lg, /*is_draft=*/false, force_ovf, t_ids, t_vals);

        std::vector<SparseProbEntry> q_dense, q_minp, p_dense, p_minp;
        int32_t bq_dense = -1, bq_minp = -1, bp_dense = -1, bp_minp = -1;
        build_filtered_probs(sp, draft_lg, q_dense, bq_dense);
        remap_sparse_probs_d2t(q_dense, bq_dense, d2t);
        build_filtered_probs_from_minp(sp, d_minp, kFullV, q_minp, bq_minp, &d2t);

        build_filtered_probs(sp, target_lg, p_dense, bp_dense);
        build_filtered_probs_from_minp(sp, t_minp, kFullV, p_minp, bp_minp);

        if (!check(bq_dense == bq_minp && bq_minp == 29 && q_dense.size() == q_minp.size(),
                   "Wave 5 draft minp vs dense count/best parity")) return 1;
        if (!check(bp_dense == bp_minp && bp_minp == 41 && p_dense.size() == p_minp.size(),
                   "Wave 5 target minp vs dense count/best parity")) return 1;

        double max_q_dense = 0.0, max_q_minp = 0.0;
        for (size_t i = 0; i < q_dense.size(); ++i) {
          max_q_dense = std::max(max_q_dense, q_dense[i].p);
          max_q_minp = std::max(max_q_minp, q_minp[i].p);
          if (!check(q_dense[i].id == q_minp[i].id && std::fabs(q_dense[i].p - q_minp[i].p) < 1e-12,
                     "Wave 5 draft minp vs dense prob parity")) return 1;
        }
        // Verify conf_stop decision parity
        const double conf_thresh = 0.50;
        if (!check((max_q_dense < conf_thresh) == (max_q_minp < conf_thresh),
                   "Wave 5 conf_stop threshold parity")) return 1;

        // Verify exact speculative rejection sampling parity across 64 draws
        std::mt19937_64 rng_dense(20261225ull), rng_minp(20261225ull);
        std::mt19937_64 drng_dense(20261226ull), drng_minp(20261226ull);
        std::vector<SparseProbEntry> scratch_p1, scratch_d1, scratch_d2;
        for (int trial = 0; trial < 64; ++trial) {
          const int32_t dtok_dense = sample_from_sparse_probs(q_dense, bq_dense, drng_dense);
          const int32_t dtok_minp = sample_from_sparse_probs(q_minp, bq_minp, drng_minp);
          int32_t out_dense = -1, out_minp = -1;
          const bool acc_dense = spec_verify_step_exact(
              sp, target_lg, dtok_dense, q_dense, rng_dense, out_dense, scratch_p1, scratch_d1);
          const bool acc_minp = spec_verify_probs_exact(
              sp, p_minp, bp_minp, dtok_minp, q_minp, rng_minp, out_minp, scratch_d2);
          if (!check(dtok_dense == dtok_minp && acc_dense == acc_minp && out_dense == out_minp,
                     "Wave 5 spec_verify_probs_exact minp vs dense exact parity")) return 1;
        }
      }
    }
  }

  // ReadShareLedger + ReadOrder + --prefill-layer-groups + --thinking-answer-room
  {
    CliOptions o_rs{};
    std::string e_rs;
    const char* argv_rs[] = {
        "annul_nemochonk_serve",
        "--model", "m.gguf",
        "--read-floor-tps", "10.0",
        "--warm-reads", "shortest",
        "--prefill-layer-groups", "8",
        "--thinking-answer-room", "512"};
    if (!check(parse_cli(11, const_cast<char**>(argv_rs), o_rs, e_rs) &&
               std::fabs(o_rs.read_floor_tps - 10.0) < 1e-9 &&
               o_rs.warm_read_order == kps::serve::ReadOrder::shortest &&
               o_rs.prefill_layer_groups == 8 &&
               o_rs.thinking_answer_room == 512,
               "ReadShareLedger and layer-group CLI flags parse cleanly")) return 1;

    if (!check(effective_thinking_answer_room(-1, 512, 128) == 64 &&
               effective_thinking_answer_room(0, 512, 128) == 0 &&
               effective_thinking_answer_room(32, 0, 128) == 32 &&
               effective_thinking_answer_room(512, 512, 2048) == 512,
               "effective_thinking_answer_room clamps to max_tokens/2 and honors per-request 0 override")) return 1;

    kps::serve::RenderedPrompt rp_tr;
    SamplingParams sp_tr{};
    std::string err_tr;
    if (!check(render_mistral5_request(
                   "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":128,\"thinking_answer_room\":48}",
                   128, rp_tr, sp_tr, err_tr) &&
               sp_tr.thinking_answer_room == 48,
               "JSON thinking_answer_room parsed cleanly")) return 1;

    kps::serve::ReadShareLedger led{};
    if (!check(led.may_read(true) && std::fabs(led.share(10.0) - 0.90) < 1e-9,
               "ReadShareLedger starts ready to read")) return 1;
    led.on_decode_wave(40.0, 25.0, 10.0);  // 25 tok/s vs 10 floor -> 60% read share
    if (!check(std::fabs(led.share(10.0) - 0.60) < 1e-9, "ReadShareLedger 25 vs 10 -> 60% share")) return 1;
    led.on_read_chunk(500.0);  // spends beyond 400 ms cap -> pauses reading while writers active
    if (!check(!led.may_read(true) && led.may_read(false),
               "ReadShareLedger pauses read for active writers until paid back, never blocks idle")) return 1;
  }

  std::cout << "[annul_nemochonk_serve] --self-test PASSED (CLI, --kv-quant, #66777, SoloSpec tree/trie/B4, #67230, Pixtral vision, Wave5 minp+d2t, ReadShareLedger+LayerGroup+AnswerRoom)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_nemochonk_serve")) return 0;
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
  if (opts.self_test) {
    return run_self_test();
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
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || \
    (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
  // Large UMA hosts (>=40 GiB MemAvailable): promote default max_batch -> 2048 inside engine.init()
  // ONLY after verifying !kfd_->is_discrete_vram(), so discrete 32 GiB VRAM GPUs keep max_batch=512
  // and preserve their GDDR6 for elastic KV. The same rule Muse has carried: prefill_width.hpp.
  init_opts.auto_max_batch_uma = !opts.max_batch_set;
#endif
  init_opts.max_slots = opts.serve ? opts.slots : (opts.bench ? opts.slots : 1);
  init_opts.warm_mtp_max_tokens = opts.warm_mtp_max_tokens;
  init_opts.elastic_kv = opts.elastic_kv;
  init_opts.kv_quant = opts.kv_quant;
  init_opts.kv_blendq = opts.kv_blendq;
  init_opts.enable_solospec = !opts.solospec_adapter_path.empty();
  init_opts.hsaco_path = opts.hsaco_path;
  init_opts.mtp_draft_vocab_path = opts.mtp_draft_vocab_path;
  init_opts.lm_head_shortlist_mode = opts.lm_head_shortlist_mode;
  init_opts.lm_head_shortlist_k = opts.lm_head_shortlist_k;
  if (!engine.init(init_opts, err)) {
    std::cerr << "[annul_nemochonk] init failed: " << err << "\n";
    return 1;
  }
  // The width the scheduler hands the engine follows the bite the engine settled on, unless a caller
  // named one. Read after init(), because that is where the prefill-width rule is applied.
  {
    const int32_t asked = opts.prefill_chunk;
    opts.prefill_chunk = kps::keel::resolve_prefill_chunk(
        opts.prefill_chunk, opts.prefill_chunk_set, engine.max_batch());
    if (opts.prefill_chunk != asked) {
      std::cerr << "[annul_nemochonk] prefill width " << asked << " -> " << opts.prefill_chunk
                << " rows (engine bite " << engine.max_batch() << ")\n";
    }
  }
  if (!engine.load_model(opts.model_path, err)) {
    std::cerr << "[annul_nemochonk] load_model failed: " << err << "\n";
    return 1;
  }
  if (!opts.vision_model_path.empty()) {
    if (!engine.load_vision_model(opts.vision_model_path, opts.vision_max_tokens, err)) {
      std::cerr << "[annul_nemochonk] load_vision_model failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_nemochonk] loaded Pixtral vision ("
              << (engine.vision_weights_bytes() >> 20)
              << " MiB BF16, max_image_tokens=" << engine.vision_max_image_tokens() << ")\n";
  }
  if (opts.biweave.has_vision_paths()) {
    if (!engine.load_biweave_vision_model(
            opts.biweave.vision_trunk_path, opts.biweave.vision_proj_path,
            opts.vision_max_tokens, err)) {
      std::cerr << "[annul_nemochonk] load_biweave_vision_model failed: " << err << "\n";
      return 1;
    }
  }
  if (opts.biweave.has_audio_paths()) {
    if (!engine.load_biweave_audio_model(
            opts.biweave.audio_trunk_path, opts.biweave.audio_proj_path, err)) {
      std::cerr << "[annul_nemochonk] load_biweave_audio_model failed: " << err << "\n";
      return 1;
    }
  }
  if (opts.biweave.has_ast_path()) {
    if (!engine.load_ast_audio_tagger(opts.biweave.ast_model_dir, err)) {
      std::cerr << "[annul_nemochonk] load_ast_audio_tagger failed: " << err << "\n";
      return 1;
    }
  }
  kps::keel::biweave_tts::BiweaveTtsSidecarClient tts_client;
  if (!kps::serve::configure_biweave_tts_client(opts.biweave, tts_client, err)) {
    std::cerr << "[annul_nemochonk] Track-3 TTS sidecar config failed: " << err << "\n";
    return 1;
  }

  if (!opts.solospec_adapter_path.empty()) {
    kps::keel::solospec::SoloSpecAdapter adapter{};
    const std::string& ap = opts.solospec_adapter_path;
    const bool is_gguf = (ap.size() >= 5u && ap.compare(ap.size() - 5u, 5u, ".gguf") == 0);
    const bool loaded = is_gguf
                            ? kps::keel::solospec::SoloSpecAdapter::load_from_gguf(ap, adapter, err)
                            : kps::keel::solospec::SoloSpecAdapter::load_from_directory(ap, adapter, err);
    if (!loaded) {
      std::cerr << "[annul_nemochonk] SoloSpec adapter load failed: " << err << "\n";
      return 1;
    }
    if (!engine.load_solospec_adapter(adapter, err)) {
      std::cerr << "[annul_nemochonk] load_solospec_adapter failed: " << err << "\n";
      return 1;
    }
    if (opts.solospec_block > 0 || opts.solospec_verify > 0) {
      const auto blk_ov = (opts.solospec_block > 0)
                              ? std::optional<int32_t>(opts.solospec_block)
                              : std::nullopt;
      const auto ver_ov = (opts.solospec_verify > 0)
                              ? std::optional<int32_t>(opts.solospec_verify)
                              : std::nullopt;
      if (!engine.set_solospec_overrides(std::nullopt, std::nullopt, blk_ov, ver_ov, err)) {
        std::cerr << "[annul_nemochonk] set_solospec_overrides failed: " << err << "\n";
        return 1;
      }
    }
  }
  if (!opts.solospec_litetree_path.empty()) {
    kps::keel::solospec::SoloSpecLiteTreeHead lt_head{};
    if (!kps::keel::solospec::SoloSpecLiteTreeHead::load_from_safetensors_file(
            opts.solospec_litetree_path, lt_head, err)) {
      std::cerr << "[annul_nemochonk] SoloSpec LiteTree load failed: " << err << "\n";
      return 1;
    }
    if (!engine.load_solospec_litetree(lt_head, err)) {
      std::cerr << "[annul_nemochonk] load_solospec_litetree failed: " << err << "\n";
      return 1;
    }
  }
  if (!opts.mtp_override_path.empty()) {
    if (!engine.load_mtp_override_safetensors(opts.mtp_override_path, err)) {
      std::cerr << "[annul_nemochonk] MTP override load failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_nemochonk] loaded MTP override: " << opts.mtp_override_path << "\n";
  }
  if (!opts.mtp_lora_path.empty()) {
    kps::keel::solospec::SoloSpecAdapter mtp_adapter{};
    const std::string& mp = opts.mtp_lora_path;
    const bool is_gguf = (mp.size() >= 5u && mp.compare(mp.size() - 5u, 5u, ".gguf") == 0);
    const bool loaded = is_gguf
                            ? kps::keel::solospec::SoloSpecAdapter::load_from_gguf(mp, mtp_adapter, err)
                            : kps::keel::solospec::SoloSpecAdapter::load_from_directory(mp, mtp_adapter, err);
    if (!loaded) {
      std::cerr << "[annul_nemochonk] MTP LoRA adapter load failed: " << err << "\n";
      return 1;
    }
    if (!engine.load_mtp_lora(mtp_adapter, err)) {
      std::cerr << "[annul_nemochonk] load_mtp_lora failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_nemochonk] loaded MTP LoRA: " << mp << "\n";
  }
  if (!opts.dflash_draft_dir.empty()) {
    if (!engine.load_dflash2_dir(opts.dflash_draft_dir, err)) {
      std::cerr << "[annul_nemochonk] load_dflash2_dir failed: " << err << "\n";
      return 1;
    }
    const auto& dfc = engine.dflash2_config();
    std::cerr << "[annul_nemochonk] loaded DFlash-2 drafter ("
              << (engine.dflash2_weights_bytes() >> 20) << " MiB BF16, layers=" << dfc.n_layers
              << " B=" << dfc.block_size << " window=" << dfc.sliding_window
              << " taps=" << dfc.target_layer_ids.size() << ")\n";
  }

  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_load0).count();
  std::cerr << "[annul_nemochonk] loaded in " << std::fixed << std::setprecision(2) << load_s
            << "s (backend=" << engine.backend_name()
            << " kv_quant=" << engine.kv_quant_name()
            << " kv_blendq=" << engine.kv_blendq_summary()
            << " idx_k=" << engine.idx_k_quant_name()
            << " mtp_kv=" << engine.mtp_kv_quant_name()
            << " blocks=" << engine.arch().n_blocks << " mtp=" << engine.arch().n_mtp_blocks
            << " vocab=" << engine.arch().vocab_size
            << " ctx=" << opts.ctx
            << " max_batch=" << opts.max_batch
            << " slots=" << engine.max_slots()
            << " mtp_depth=" << opts.mtp_depth
            << " mtp_batch_depth=" << opts.mtp_batch_depth
            << " mtp_conf_stop=" << opts.mtp_conf_stop;
  if (engine.mtp_draft_vocab_active()) {
    std::cerr << " mtp_draft_vocab=" << engine.mtp_draft_vocab_size();
  }
  if (engine.has_dflash2()) {
    const auto& dfc = engine.dflash2_config();
    std::cerr << " dflash2=" << dfc.n_layers << "L,B="
              << (opts.dflash_block_size >= 2 ? std::min(opts.dflash_block_size, dfc.block_size) : dfc.block_size)
              << ",W=" << dfc.sliding_window
              << ",max_batch=" << opts.dflash_max_batch
              << ",batch_block=" << opts.dflash_batch_block;
  }
  if (engine.has_mtp_override()) {
    std::cerr << " mtp_override_q8=" << (engine.mtp_override_is_q8() ? "on" : "off");
  }
  if (engine.lm_head_shortlist_active()) {
    std::cerr << " lm_head_shortlist=" << engine.lm_head_shortlist_mode_name()
              << "(k=" << engine.lm_head_shortlist_k() << ","
              << (engine.lm_head_shortlist_bytes() >> 20) << "MiB)";
  }
  const int32_t eff_bat_d = (opts.mtp_batch_depth >= 0) ? opts.mtp_batch_depth : std::min(opts.mtp_depth, 1);
  if (engine.has_mtp() && opts.slots >= 2 && eff_bat_d > 0 &&
      static_cast<int64_t>(opts.slots) * static_cast<int64_t>(eff_bat_d + 1) > static_cast<int64_t>(opts.max_batch)) {
    std::cerr << "\n[annul_nemochonk] warning: slots(" << opts.slots << ") * (mtp_batch_depth("
              << eff_bat_d << ") + 1) exceeds max_batch(" << opts.max_batch
              << "); raise --max-batch for full-concurrency batched MTP\n";
  }
  if (engine.has_solospec_adapter()) {
    std::cerr << " solospec=on B=" << engine.solospec_config().block_size
              << " N=" << engine.solospec_config().verify_nodes
              << " litetree=" << (engine.has_solospec_litetree() ? "on" : "off");
  }
  if (opts.ink_prompt_reuse) std::cerr << " ink_prompt_reuse=on";
  if (opts.adaptive_b4) std::cerr << " adaptive_b4=on";
  if (engine.elastic_kv_enabled()) {
    std::cerr << " elastic_kv=on reserved="
              << (engine.total_kv_reserved_bytes() / (1024.0 * 1024.0)) << "MiB resident="
              << (engine.total_kv_resident_bytes() / (1024.0 * 1024.0)) << "MiB gdp="
              << (engine.total_gdp_resident_bytes() / (1024.0 * 1024.0)) << "MiB";
  }
  std::cerr << ")\n";

  if (opts.bench) {
    return run_benchmark(engine, opts);
  }

  if (opts.serve) {
    NanoScheduler sched(engine, tok, opts, tts_client.is_configured() ? &tts_client : nullptr);
    kps::serve::HttpEdgeConfig cfg{};
    cfg.host = opts.host;
    cfg.port = opts.port;
    cfg.workers = std::min<uint64_t>(128u, std::max<uint64_t>(16u, static_cast<uint64_t>(opts.slots) * 2u + 8u));
    cfg.backlog = std::max<int>(128, static_cast<int>(cfg.workers) * 2);
    cfg.max_body_bytes = 32ull << 20;
    cfg.keep_alive_idle_ms = 60000;
    kps::serve::HttpEdge edge(cfg);

    edge.set_health_handler([&]() { return sched.health_json(); });
    edge.set_slots_handler([&]() { return sched.slots_json(); });
    edge.set_props_handler([&]() { return sched.props_json(); });
    edge.set_models_handler([&]() { return sched.models_json(); });
    edge.set_audio_speech_handler([&](kps::serve::HttpRequest&& req) {
      return kps::serve::handle_biweave_audio_speech_request(
          tts_client.is_configured() ? &tts_client : nullptr, req.body_view());
    });
    edge.set_chat_request_handler([&](kps::serve::HttpRequest&& http_req) -> kps::serve::ChatPathResult {
      kps::serve::ChatPathResult res{};
      kps::serve::BiweaveChatAudioOutputSpec audio_out_spec{};
      {
        std::string audio_err;
        if (!kps::serve::parse_biweave_chat_audio_output_from_body(
                http_req.body_view(), audio_out_spec, audio_err)) {
          res.is_error = true;
          res.http_status = 400;
          res.body = "{\"error\":{\"message\":\"" + json_escape(audio_err) + "\"}}";
          return res;
        }
        if (audio_out_spec.want_audio && !tts_client.is_configured()) {
          res.is_error = true;
          res.http_status = 503;
          res.body = "{\"error\":{\"message\":\"modalities includes \\\"audio\\\" but Biweave TTS sidecar is not configured (--biweave-tts-url)\"}}";
          return res;
        }
      }
      kps::serve::RenderedPrompt prompt;
      SamplingParams sp{};
      std::vector<kps::keel::pixtral_vision::PreprocessedPixtralImage> images;
      BiweaveMistralMediaPayload biweave_media;
      std::string perr;
      if (!render_mistral5_request(http_req.body_view(), opts.max_tokens, prompt, sp, perr,
                                   engine.has_vision(), opts.vision_max_tokens, &images,
                                   engine.has_biweave_vision(), engine.has_biweave_audio(),
                                   &biweave_media, opts.grounded_vision_facts,
                                   opts.grounded_audio_facts, &engine.modality_bank())) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}";
        return res;
      }
      if (audio_out_spec.want_audio && sp.stream) {
        res.is_error = true;
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"modalities includes \\\"audio\\\" is not supported with stream=true; use stream=false or POST /v1/audio/speech\",\"type\":\"invalid_request_error\"}}";
        return res;
      }
      if (!images.empty() && !engine.has_vision()) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"vision model is not loaded on this server\"}}";
        return res;
      }
      if (!tok.loaded || !tok.encode_ready) {
        res.http_status = 500;
        res.body = "{\"error\":{\"message\":\"tokenizer not ready for text encoding\"}}";
        return res;
      }
      if (std::string tc_err; !sched.supports_tool_choice_mode(sp, tc_err)) {
        res.http_status = 500;
        res.body = "{\"error\":{\"message\":\"" + json_escape(tc_err) + "\"}}";
        return res;
      }
      auto u64_toks = prompt.encode(tok, /*add_special=*/true);
      if (u64_toks.empty()) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"empty tokenized prompt\"}}";
        return res;
      }
      if (static_cast<int32_t>(u64_toks.size()) >= opts.ctx) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"prompt exceeds max_ctx\"}}";
        return res;
      }
      std::vector<int32_t> ptoks;
      ptoks.reserve(u64_toks.size());
      for (auto id : u64_toks) ptoks.push_back(static_cast<int32_t>(id));

      auto nreq = sched.submit(std::move(ptoks), std::move(sp), std::move(http_req.transport_cancelled),
                               std::move(images), std::move(biweave_media));
      if (nreq->sp.stream) {
        res.http_status = 200;
        res.stream = std::make_shared<NanoSseStream>(nreq, [&sched]() { sched.wake(); });
        return res;
      }
      if (!wait_nano_request_until_done_or_cancelled(nreq, [&sched]() { sched.wake(); })) {
        res.http_status = 499;
        res.body = "{\"error\":{\"message\":\"request cancelled\",\"type\":\"request_cancelled\"}}";
        return res;
      }
      if (nreq->failed) {
        res.http_status = nreq->http_status;
        res.body = "{\"error\":{\"message\":\"" + json_escape(nreq->error) + "\"}}";
        return res;
      }
      std::string audio_json_field;
      if (audio_out_spec.want_audio) {
        int audio_status = 200;
        std::string audio_err;
        if (!kps::serve::synthesize_biweave_chat_audio_json_field(
                &tts_client, audio_out_spec, nreq->final_content,
                "audio_" + nreq->id, audio_json_field, audio_status, audio_err)) {
          res.http_status = audio_status;
          res.body = "{\"error\":{\"message\":\"" + json_escape(audio_err) + "\"}}";
          return res;
        }
      }
      std::ostringstream oss;
      oss << "{\"id\":\"" << json_escape(nreq->id)
          << "\",\"object\":\"chat.completion\",\"created\":" << nreq->created
          << ",\"model\":\"" << json_escape(opts.alias)
          << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
      if (nreq->final_content.empty() && !nreq->final_tool_calls.empty()) {
        oss << "null";
      } else {
        oss << "\"" << json_escape(nreq->final_content) << "\"";
      }
      if (!nreq->final_reasoning.empty()) {
        oss << ",\"reasoning_content\":\"" << json_escape(nreq->final_reasoning) << "\"";
      }
      if (!nreq->final_tool_calls.empty()) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0; i < nreq->final_tool_calls.size(); ++i) {
          if (i > 0) oss << ",";
          const auto& tc = nreq->final_tool_calls[i];
          oss << "{\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
              << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments) << "\"}}";
        }
        oss << "]";
      }
      if (!audio_json_field.empty()) {
        oss << audio_json_field;
      }
      oss << "},\"finish_reason\":\"" << json_escape(nreq->finish_reason) << "\"}],"
          << "\"usage\":"
          << build_usage_json(nreq->prompt_tokens.size(), nreq->cached_tokens,
                              nreq->generated_tokens, nreq->generated_reasoning_tokens)
          << ",\"timings\":"
          << build_timings_json(nreq->prompt_tokens.size(), nreq->cached_tokens,
                                nreq->generated_tokens, nreq->prompt_ms, nreq->predicted_ms,
                                nreq->speculative_active, nreq->draft_proposed, nreq->draft_accepted,
                                nreq->reuse_proposed, nreq->reuse_accepted,
                                nreq->decode_steps, nreq->draft_ms, nreq->verify_ms)
          << "}";
      res.http_status = 200;
      res.body = oss.str();
      return res;
    });

    g_active_edge.store(&edge, std::memory_order_release);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::cerr << "[annul_nemochonk] listening on http://" << opts.host << ":" << opts.port
              << " (alias=" << opts.alias << " slots=" << opts.slots << " ctx=" << opts.ctx
              << " ttl=" << opts.slot_idle_ttl_s << "s)\n";
    std::string edge_err;
    if (!edge.start(&edge_err)) {
      std::cerr << "[annul_nemochonk] HttpEdge start failed: " << edge_err << "\n";
      sched.stop();
      return 1;
    }
    edge.serve_forever();
    g_active_edge.store(nullptr, std::memory_order_release);
    sched.stop();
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
                           std::chrono::steady_clock::now() - t_pp0).count();
  std::cerr << "[annul_nemochonk] prefill " << prompt_toks.size() << " toks in "
            << std::fixed << std::setprecision(2) << pp_ms << " ms ("
            << (pp_ms > 0.0 ? 1000.0 * prompt_toks.size() / pp_ms : 0.0) << " tok/s)\n";

  if (opts.dump_logits > 0) {
    dump_top_logits(first_logits, tok, opts.dump_logits);
  }

  std::vector<int32_t> generated;
  if (opts.max_tokens > 0) generated.push_back(cur_tok);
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
                           std::chrono::steady_clock::now() - t_tg0).count();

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
