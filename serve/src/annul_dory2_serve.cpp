// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Annul Catalyst-AQL / Catalyst-CUDA / Catalyst-ZE / Host-CPU
// Dory 2.0 (Dory2ForCausalLM) Multimodal CLI & HttpEdge Server.
// Zero ROCm/HIP runtime libs, zero libcudart, zero libcublas, zero OpenCL/SYCL,
// zero third-party HTTP/ML frameworks.

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/dory2_aql_engine.hpp"
#include "kps/keel/dory2_cuda_engine.hpp"
#if defined(ANNUL_HAS_CATALYST_ZE)
#include "kps/keel/dory2_ze_engine.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_METAL)
#include "kps/keel/dory2_metal_engine.hpp"
#endif
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/dory2_mm_encoder.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/dory2_batch_scheduler.hpp"
#include "kps/serve/dory2_biweave_http.hpp"
#include "kps/serve/dory2_mm_server.hpp"
#include "kps/serve/dory2_prefix_cache.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/nano_mm_server.hpp"
#include "kps/serve/nano_substrates.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

enum class RequestedDevice : uint8_t {
  Auto = 0,
  Aql = 1,
  Cuda = 2,
  Ze = 3,
  Cpu = 4,
  Metal = 5,
};

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};

void handle_signal(int) noexcept {
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

bool parse_i32(std::string_view s, int32_t& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno == ERANGE || !end || *end != '\0' || v < INT32_MIN || v > INT32_MAX) return false;
  out = static_cast<int32_t>(v);
  return true;
}

bool parse_u64(std::string_view s, uint64_t& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  char* end = nullptr;
  out = std::strtoull(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_f32(std::string_view s, float& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  char* end = nullptr;
  out = std::strtof(tmp.c_str(), &end);
  return end != nullptr && *end == '\0' && std::isfinite(out);
}

bool parse_f64(std::string_view s, double& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  char* end = nullptr;
  out = std::strtod(tmp.c_str(), &end);
  return end != nullptr && *end == '\0' && std::isfinite(out);
}

std::vector<int32_t> parse_token_csv(std::string_view s) {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t sep = s.find_first_of(", \t\n\r", pos);
    if (sep == std::string_view::npos) sep = s.size();
    if (sep > pos) {
      int32_t v = 0;
      if (parse_i32(s.substr(pos, sep - pos), v)) out.push_back(v);
    }
    pos = sep + 1u;
  }
  return out;
}

[[maybe_unused]] bool load_token_sequences_file(
    const std::string& path,
    std::vector<std::vector<int32_t>>& out,
    std::string& err) {
  std::ifstream ifs(path);
  if (!ifs) {
    err = "cannot open tokens file: " + path;
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    auto seq = parse_token_csv(line);
    if (!seq.empty()) out.push_back(std::move(seq));
  }
  if (out.empty()) {
    err = "tokens file contains no tokens: " + path;
    return false;
  }
  return true;
}

struct CliOptions {
  kps::serve::dory2_mm::Dory2MmServerConfig srv;
  RequestedDevice device = RequestedDevice::Auto;
  bool max_vram_explicit = false;
  bool user_set_kv_quant = false;
  bool user_set_chunk = false;
  bool user_set_bench_prefill = false;
  bool user_set_bench_decode = false;
  bool parity_check = false;
  bool bench = false;
  int32_t bench_batch = 0;
  int32_t bench_prefix = 192;
  bool serve = false;
  bool show_help = false;
  bool hessian_linear_depth_weighting = false;
  std::string dump_logits_path;
  std::string eval_kld_path;
  std::string collect_hessians_dir;
  std::string tokens_csv;
  std::string tokens_file;
  std::string host = "127.0.0.1";
  uint16_t port = 8190;
  int32_t bench_prefill = 256;
  int32_t bench_decode = 64;
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " (--model <dir> | --gguf <file> | --weights-f32-dir <dir>) [options]\n"
      << "Backend & Model Options:\n"
      << "  --device <aql|cuda|ze|metal|cpu|auto> Execution backend (default: auto)\n"
      << "  --model <dir>                   BF16 safetensors directory (config.json + tokenizer.json)\n"
      << "  --gguf <path>                   Native FTQ2 (incl. T5p5) / Q8_0 / Q6_K / BF16 GGUF model\n"
      << "  --tokenizer <path>              Explicit HF tokenizer.json path\n"
      << "  --allow-synthetic-tokenizer     Allow built-in synthetic byte tokenizer in CPU mode\n"
      << "  --weights-f32-dir <dir>         Per-tensor .f32 weights directory\n"
      << "  --stock-fallback <dir>          BF16 safetensors fallback for missing .f32 tensors\n"
      << "  --hsaco <path>                  Compiled gfx1151/gfx1201 .hsaco module (Catalyst-AQL)\n"
      << "  --cubin <path>                  Compiled sm_80 .cubin module (Catalyst-CUDA)\n"
      << "  --zebin <path>                  Compiled bmg-g31 .zebin module (Catalyst-ZE)\n"
      << "  --metal-src <path>              Path to metal_dory2.metal or .metallib (Catalyst-Metal)\n"
      << "  --ze-pci-bdf <bdf>              Explicit Intel GPU PCI-BDF selector (Catalyst-ZE)\n"
      << "  --loops, --loop-passes <1..4>   ELR recurrent loop budget (default: 4)\n"
      << "  --max-vram-mib <N>              Hard VRAM/UMA ceiling in MiB (default: backend-specific)\n"
      << "  --slots <N>                     Concurrent KV/GDP slots (default: 1)\n"
      << "  --ctx <N>                       Max context length per slot (default: 4096)\n"
      << "  --kv-quant <fp16|blendq|tq8>    KV cache precision (tq8 = K:TQ8 + V:TQ8, 1.97x smaller, >43 dB SNR; blendq = K:TQ8 + V:TQ4; default: fp16)\n"
      << "  --kv-tq8                        Shorthand for --kv-quant tq8\n"
      << "  --kv-blendq                     Shorthand for --kv-quant blendq\n"
      << "  --elastic-kv                    Enable shared paged TQ8/BlendQ KV pool (16 tok/page, supports 128k max ctx)\n"
      << "  --kv-pool-tokens <N>            Shared elastic KV pool capacity in tokens (implies --elastic-kv)\n"
      << "  --max-request-tokens <N>        Max tokens per single request/question (e.g. 32768 on 128k slots)\n"
      << "  --slot-idle-ttl-s <N>           Reclaim idle slot KV pages after N seconds (default: 0 = off)\n"
      << "  --chunk <N>, --max-chunk <N>    Prefill chunk size (default: 256; auto >=2048 when slots>=8)\n"
      << "  --device-ordinal <N>            GPU device ordinal (default: 0)\n"
      << "Multimodal & Biweave v0.2.0 Options:\n"
      << "  --biweave-vision-trunk <path>   Biweave Qwen4 ViT trunk (.gguf Q8_0 or safetensors)\n"
      << "  --biweave-vision-proj <path>    Biweave Dory2 H=3072 vision_proj safetensors\n"
      << "  --biweave-audio-trunk <path>    Biweave Qwen3-ASR 12.5 Hz AuT trunk (.gguf Q8_0 or safetensors)\n"
      << "  --biweave-audio-proj <path>     Biweave Dory2 H=3072 audio_proj safetensors\n"
      << "  --ast-model <path>              AstAudioTagger 527-class specialist (.gguf Q8_0 or dir)\n"
      << "  --media-root <dir>              Allowed root directory for O_NOFOLLOW local media ingest\n"
      << "  --vision-max-tokens <N>         Max merged vision tokens per image/frame (default: 1024)\n"
      << "  --grounded-visual-facts         Emit grounded visual determinist header (color/shape/OCR/ROI/tier)\n"
      << "  --auto-roi-crop                 Auto-crop sparse non-primitive image canvases to tight ROI\n"
      << "  --biweave-tts-url <url>         Loopback-only Track-3 TTS sidecar URL (/v1/audio/speech)\n"
      << "  --biweave-tts-backend <name>    Track-3 TTS backend: qwen3_tts_12hz | voxcpm2\n"
      << "  --biweave-tts-timeout-ms <N>    Track-3 TTS sidecar HTTP timeout in ms (default: 15000)\n"
      << "  --mm-gemma4-dir <dir>           Gemma-4 archive directory for vision/audio towers\n"
      << "  --pixtral-vision <path>         Pixtral vision safetensors path (native H=3072)\n"
      << "  --vision-backend <auto|pixtral|gemma4>\n"
      << "                                  Vision encoder backend (default: auto)\n"
      << "  --mm-projector <path>           Optional safetensors H=3072 projection weights\n"
      << "  --mm-embed-rms <f32>            Target RMS scaling for projected soft-token embeddings\n"
      << "                                  (default: auto-calibrated to embed_tokens RMS on bridge,\n"
      << "                                   0.0 on --mm-projector; pass 0 to disable scaling)\n"
      << "  --audio-event-sidecar <off|on>  Optional AST audio-event tagger sidecar (default: off)\n"
      << "  --audio-event-model <dir>       AST safetensors model directory\n"
      << "Diagnostic & Offline Modes:\n"
      << "  --tokens <id,id,...>            Explicit token IDs for parity/dump/hessians\n"
      << "  --tokens-file <path>            Lines of token IDs for multi-seq D2L2 dump/hessians\n"
      << "  --parity-check                  Verify GPU logits vs host FP32 oracle\n"
      << "  --bench                         Measure prefill & decode tok/s + VRAM\n"
      << "  --bench-batch <B>, --bench-c32  Measure C=1 cold/prefix + C=B batched decision & decode throughput\n"
      << "  --bench-prefix <N>              Shared prefix tokens for --bench-batch (default: 192)\n"
      << "  --bench-prefill <N>             Prefill tokens (default: 256; --bench-batch delta default: 64)\n"
      << "  --bench-decode <N>              Decode benchmark tokens (default: 64)\n"
      << "  --dump-logits <path>            Dump per-token logits binary (D2L2/D2LG)\n"
      << "  --eval-kld <ref_logits.bin>     Compute mean KLD, Top-1 match %, delta-PPL vs ref\n"
      << "  --collect-hessians <out_dir>    Accumulate per-matrix diag + block-128 Hessians\n"
      << "  --hessian-depth-weighting <m>   uniform | linear (default: uniform)\n"
      << "Zero-Generated-Token Decision Engine & House Substrate Options:\n"
      << "  --decision-prompt-format <dory-json|nano-plain>\n"
      << "                                  Decision prompt framing (default: dory-json, native multi-turn JSON)\n"
      << "  --think-tokens <N>              Short-thought budget 0..128 (default: 0, strict zero-token)\n"
      << "  --choice-perms <N>              Cyclic option-permutation readout 0..10 (0=auto, 1=off; default: 1)\n"
      << "  --choice-rev-margin <f64>       Lazy reversed-option average when top1-top2 < margin (default: 0.0)\n"
      << "  --duel-top2-margin <f64>        Top-2/Top-3 contender duel margin threshold in [0.0, 1.0] (default: 0.0)\n"
      << "  --choice-prior-debias-gamma <f64>\n"
      << "                                  Universal cached [N/A] prior debias on ZS+FS [0.0, 2.0] (default: 0.0)\n"
      << "  --contender-tournament          Enable Trajectory CA Zero-Token Batched Contender Tournament\n"
      << "  --zero-token-tourney <off|on>   Alias for --contender-tournament (default: off)\n"
      << "  --contender-u-gate <f64>        Contender tournament soft_nll escalation gate [0.0, 5.0] (default: 0.14)\n"
      << "  --contender-top3-gap <f64>      Include Rank #3 in duel when z2-z3 < gap [0.0, 10.0] (default: 0.85)\n"
      << "  --contender-duel-beta <f64>     Focused contender duel fusion weight [0.0, 1.0] (default: 0.72)\n"
      << "  --wide-fanout-cyclic            Enable K>=5 5-irrational Weyl-Klein quartet -> Latin duel\n"
      << "  --auto-clause-ledger            Enable label-free AutoClauseLedger + exact civil-date span math\n"
      << "  --worked-example-diff           Enable schema-agnostic WorkedExampleDiff (1-shot delta)\n"
      << "  --auto-factual-ledger <off|on>  Enable/disable both --auto-clause-ledger and --worked-example-diff\n"
      << "  --dory-json-preface <off|auto|on>\n"
      << "                                  Pre-state causal focus header for wide-K/long states (default: off)\n"
      << "  --fewshot-debias-gamma <f64>    Subtract gamma * log_softmax(z_prior) on few-shot prompts (default: 0.0)\n"
      << "  --fewshot-zs-fuse <f64>         Blend weight in [0.0, 1.0] on zero-shot TTT branch (default: 0.0)\n"
      << "  --fewshot-ttt-lam <f64>         Convex support bias L2 regularization >= 0.0 (default: 0.0, off)\n"
      << "  --fewshot-ttt-ridge <f64>       Weight >= 0.0 on Kernel Ridge Prototype s_ridge (default: 0.0)\n"
      << "  --fewshot-ttt-alpha <f64>       Scale >= 0.0 on convex support bias b* (default: 1.0)\n"
      << "  --fewshot-ttt-ridge-l14         Concat post-K L37 recurrent exit with h_51 in Kernel Ridge (v3 compat)\n"
      << "  --fewshot-ttt-ridge-l37         Alias for --fewshot-ttt-ridge-l14 (Dory 2.0 L37 recurrent exit)\n"
      << "  --sandwich-ask <off|auto|on>    Prepend QUESTION before long state/media (default: off)\n"
      << "  --assets-dir <dir>              Optional directory for triggers.json/route_profile.json\n"
      << "  --route-profile <path>          Path to route_profile.json substrate\n"
      << "  --route-profile-variant <name>  House/variant override in route_profile.json\n"
      << "  --route-path <profile|direct>   Route-model evaluation path (default: profile)\n"
      << "  --route-substitutes <spec>      Route substitute policy (auto|off|house:<name>|csv)\n"
      << "  --no-route-substitutes          Disable route_profile.json post-pick substitutes\n"
      << "  --triggers <path>               Path to triggers.json substrate (outage/calm/journal)\n"
      << "  --score-trim-tilt <f64>         Optional score rubric tilt in [-10.0, 10.0]\n"
      << "  --abstain-threshold <f64>       Optional choice abstain threshold in [0.0, 1.0]\n"
      << "  --visual-zoom-escalation        Enable open image 3-pass zoom + ask-person escalation (default: on)\n"
      << "  --no-visual-zoom-escalation     Disable visual zoom escalation on image decisions\n"
      << "  --visual-ask-human-threshold <f64>\n"
      << "                                  Confidence floor after >=2 zoom passes before ask_human=true (default: 0.62)\n"
      << "HTTP Serving Options:\n"
      << "  --serve                         Start native HttpEdge OpenAI + Multimodal + Dory API server\n"
      << "  --host <ip>                     Listen host (default: 127.0.0.1)\n"
      << "  --port <port>                   Listen port (default: 8190)\n"
      << "  --http-threads <N>              Concurrent HTTP workers (default: min(64, max(8, slots*2)))\n"
      << "  --batch-wait-us <N>             Rocket score batch coalesce window in us (default: 1000)\n"
      << "  --prefix-cache-min-tokens <N>   Min shared prefix length for reuse (default: 16)\n"
      << "  --prefix-cache-max-snapshots <N> Max GPU-resident prefix snapshots (default: 8)\n"
      << "  --shared-prefix-cache           Allow cross-request prefix caching on non-loopback hosts without HMAC\n"
      << "  --allow-unauthenticated-prefix-cache\n"
      << "                                  Alias for --shared-prefix-cache\n"
      << "  --no-prefix-cache               Disable automatic GPU prefix cache reuse\n"
      << "  --self-spec                     Enable lossless SAM + ELR self-speculative decoding\n"
      << "  --no-self-spec                  Disable self-speculative decoding (default)\n"
      << "  --self-spec-loops <1|2>         ELR draft loop count when --self-spec is on (default: 1)\n"
      << "  --self-spec-draft <1..8>        ELR draft length per round (default: 3)\n"
      << "  --self-spec-sam                 Enable per-request SAM zero-cost drafter (default: on)\n"
      << "  --no-self-spec-sam              Disable per-request SAM drafter\n"
      << "  --alias <name>                  Served model ID (default: dory2-4b)\n"
      << "  --serve-id <id>                 Serve instance ID (default: annul-dory2-serve)\n"
      << "  --max-body-bytes <N>            Max HTTP body size in bytes (default: 33554432)\n"
      << "  --require-auth-scope            Enforce HMAC scope auth before prefix-cache lookup\n"
      << "  --scope-hmac-key <spec>         HMAC key (hex, env:VAR, or env var name)\n"
      << "  --version                       Print build commit and exit\n"
      << "  -h, --help                      Show help\n";
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  // Enable Tetractys v4 calibrated decision defaults out of the box (every helper has an explicit opt-out).
  opts.srv.choice_prior_debias_gamma = 0.35;
  opts.srv.contender_tournament = true;
  opts.srv.wide_fanout_cyclic = true;
  opts.srv.dory_json_preface = kps::serve::nano_mm::SandwichAskMode::Auto;
  opts.srv.auto_clause_ledger = true;
  opts.srv.worked_example_diff = true;
  bool user_set_grounded_vis = false;
  bool user_set_auto_roi = false;
  bool user_set_grounded_aud = false;
  bool user_disabled_ast = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view a(argv[i]);
    auto need = [&]() -> std::string_view {
      if (i + 1 >= argc) {
        err = "missing value for " + std::string(a);
        return {};
      }
      return std::string_view(argv[++i]);
    };
    if (a == "-h" || a == "--help") { opts.show_help = true; return true; }
    else if (a == "--device") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "auto") opts.device = RequestedDevice::Auto;
      else if (lv == "aql") opts.device = RequestedDevice::Aql;
      else if (lv == "cuda") opts.device = RequestedDevice::Cuda;
      else if (lv == "ze") opts.device = RequestedDevice::Ze;
      else if (lv == "metal") opts.device = RequestedDevice::Metal;
      else if (lv == "cpu") opts.device = RequestedDevice::Cpu;
      else { err = "invalid --device (expected aql|cuda|ze|metal|cpu|auto)"; return false; }
    } else if (a == "--model") opts.srv.eng.model_dir = std::string(need());
    else if (a == "--gguf") opts.srv.eng.gguf_path = std::string(need());
    else if (a == "--tokenizer") opts.srv.tokenizer_path = std::string(need());
    else if (a == "--allow-synthetic-tokenizer") opts.srv.allow_synthetic_tokenizer = true;
    else if (a == "--weights-f32-dir") opts.srv.eng.weights_f32_dir = std::string(need());
    else if (a == "--stock-fallback") opts.srv.eng.stock_fallback = std::string(need());
    else if (a == "--hsaco") opts.srv.eng.hsaco_path = std::string(need());
    else if (a == "--cubin") opts.srv.eng.cubin_path = std::string(need());
    else if (a == "--zebin") opts.srv.eng.zebin_path = std::string(need());
    else if (a == "--metal-src") opts.srv.eng.metal_src_path = std::string(need());
    else if (a == "--ze-pci-bdf") opts.srv.eng.pci_bdf = std::string(need());
    else if (a == "--loops" || a == "--loop-passes") {
      if (!parse_i32(need(), opts.srv.eng.default_loops) ||
          opts.srv.eng.default_loops < 1 || opts.srv.eng.default_loops > 4) {
        err = "invalid " + std::string(a) + " (expected 1..4)";
        return false;
      }
    } else if (a == "--decision-prompt-format") {
      const auto v = need();
      if (!err.empty()) return false;
      if (!kps::serve::dory2_mm::parse_decision_prompt_format(
              v, opts.srv.decision_prompt_format)) {
        err = "invalid --decision-prompt-format (expected dory-json|nano-plain)";
        return false;
      }
    } else if (a == "--think-tokens") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0 || v > 128) {
        err = "invalid --think-tokens (expected 0..128)";
        return false;
      }
      opts.srv.default_think_tokens = v;
    } else if (a == "--choice-perms") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0 || v > 10) {
        err = "invalid --choice-perms (expected 0..10; 0=auto, 1=off)";
        return false;
      }
      opts.srv.choice_perms = v;
    } else if (a == "--choice-rev-margin") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --choice-rev-margin (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.choice_rev_margin = d;
    } else if (a == "--duel-top2-margin") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --duel-top2-margin (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.duel_top2_margin = d;
    } else if (a == "--choice-prior-debias-gamma") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 2.0) {
        err = "invalid --choice-prior-debias-gamma (expected float in [0.0, 2.0])";
        return false;
      }
      opts.srv.choice_prior_debias_gamma = d;
    } else if (a == "--contender-tournament") {
      opts.srv.contender_tournament = true;
    } else if (a == "--no-contender-tournament") {
      opts.srv.contender_tournament = false;
    } else if (a == "--zero-token-tourney") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "off") opts.srv.contender_tournament = false;
      else if (lv == "on") opts.srv.contender_tournament = true;
      else { err = "invalid --zero-token-tourney (expected off|on)"; return false; }
    } else if (a == "--contender-u-gate") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 5.0) {
        err = "invalid --contender-u-gate (expected float in [0.0, 5.0])";
        return false;
      }
      opts.srv.contender_u_gate = d;
    } else if (a == "--contender-top3-gap") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 10.0) {
        err = "invalid --contender-top3-gap (expected float in [0.0, 10.0])";
        return false;
      }
      opts.srv.contender_top3_gap = d;
    } else if (a == "--contender-duel-beta") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --contender-duel-beta (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.contender_duel_beta = d;
    } else if (a == "--wide-fanout-cyclic") {
      opts.srv.wide_fanout_cyclic = true;
    } else if (a == "--no-wide-fanout-cyclic") {
      opts.srv.wide_fanout_cyclic = false;
    } else if (a == "--auto-clause-ledger") {
      opts.srv.auto_clause_ledger = true;
    } else if (a == "--no-auto-clause-ledger") {
      opts.srv.auto_clause_ledger = false;
    } else if (a == "--worked-example-diff") {
      opts.srv.worked_example_diff = true;
    } else if (a == "--no-worked-example-diff") {
      opts.srv.worked_example_diff = false;
    } else if (a == "--auto-factual-ledger") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "off") {
        opts.srv.auto_clause_ledger = false;
        opts.srv.worked_example_diff = false;
      } else if (lv == "on") {
        opts.srv.auto_clause_ledger = true;
        opts.srv.worked_example_diff = true;
      } else {
        err = "invalid --auto-factual-ledger (expected off|on)";
        return false;
      }
    } else if (a == "--dory-json-preface") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "off") opts.srv.dory_json_preface = kps::serve::nano_mm::SandwichAskMode::Off;
      else if (lv == "auto") opts.srv.dory_json_preface = kps::serve::nano_mm::SandwichAskMode::Auto;
      else if (lv == "on") opts.srv.dory_json_preface = kps::serve::nano_mm::SandwichAskMode::On;
      else { err = "invalid --dory-json-preface (expected off|auto|on)"; return false; }
    } else if (a == "--fewshot-debias-gamma") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 2.0) {
        err = "invalid --fewshot-debias-gamma (expected float in [0.0, 2.0])";
        return false;
      }
      opts.srv.fewshot_debias_gamma = d;
    } else if (a == "--fewshot-zs-fuse") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --fewshot-zs-fuse (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.fewshot_zs_fuse = d;
    } else if (a == "--fewshot-ttt-lam") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0) {
        err = "invalid --fewshot-ttt-lam (expected finite float >= 0.0)";
        return false;
      }
      opts.srv.fewshot_ttt_lam = d;
    } else if (a == "--fewshot-ttt-ridge") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0) {
        err = "invalid --fewshot-ttt-ridge (expected finite float >= 0.0)";
        return false;
      }
      opts.srv.fewshot_ttt_ridge = d;
    } else if (a == "--fewshot-ttt-alpha") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0) {
        err = "invalid --fewshot-ttt-alpha (expected finite float >= 0.0)";
        return false;
      }
      opts.srv.fewshot_ttt_alpha = d;
    } else if (a == "--fewshot-ttt-ridge-l14" || a == "--fewshot-ttt-ridge-l37") {
      opts.srv.fewshot_ttt_ridge_l14 = true;
    } else if (a == "--sandwich-ask") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "off") opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::Off;
      else if (lv == "auto") opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::Auto;
      else if (lv == "on") opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::On;
      else { err = "invalid --sandwich-ask (expected off|auto|on)"; return false; }
    } else if (a == "--assets-dir") {
      opts.srv.assets_dir = std::string(need());
    } else if (a == "--route-profile") {
      opts.srv.route_profile_path = std::string(need());
    } else if (a == "--route-profile-variant") {
      opts.srv.route_profile_variant = std::string(need());
    } else if (a == "--route-path") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv != "profile" && lv != "direct") {
        err = "invalid --route-path (expected profile|direct)";
        return false;
      }
      opts.srv.route_path = lv;
    } else if (a == "--route-substitutes") {
      opts.srv.route_substitutes = std::string(need());
    } else if (a == "--no-route-substitutes") {
      opts.srv.route_substitutes = "off";
    } else if (a == "--triggers") {
      opts.srv.triggers_path = std::string(need());
    } else if (a == "--score-trim-tilt") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < -10.0 || d > 10.0) {
        err = "invalid --score-trim-tilt (expected finite float in [-10.0, 10.0])";
        return false;
      }
      opts.srv.score_trim_tilt = d;
    } else if (a == "--abstain-threshold") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --abstain-threshold (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.abstain_threshold = d;
    } else if (a == "--visual-zoom-escalation") {
      opts.srv.visual_zoom_escalation = true;
    } else if (a == "--no-visual-zoom-escalation") {
      opts.srv.visual_zoom_escalation = false;
    } else if (a == "--visual-ask-human-threshold") {
      double d = 0.0;
      if (!parse_f64(need(), d) || d < 0.0 || d > 1.0) {
        err = "invalid --visual-ask-human-threshold (expected float in [0.0, 1.0])";
        return false;
      }
      opts.srv.visual_ask_human_threshold = d;
    } else if (a == "--max-vram-mib") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 512) { err = "invalid --max-vram-mib"; return false; }
      opts.srv.eng.max_vram_mib = static_cast<size_t>(v);
      opts.max_vram_explicit = true;
    } else if (a == "--slots") {
      if (!parse_i32(need(), opts.srv.eng.num_slots) || opts.srv.eng.num_slots < 1) {
        err = "invalid --slots";
        return false;
      }
    } else if (a == "--ctx") {
      if (!parse_i32(need(), opts.srv.eng.max_ctx) || opts.srv.eng.max_ctx < 16) {
        err = "invalid --ctx";
        return false;
      }
    } else if (a == "--kv-quant") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (!kps::keel::dory2::parse_dory2_kv_quant(lv, opts.srv.eng.kv_quant)) {
        err = "invalid --kv-quant (expected fp16|blendq|tq8)";
        return false;
      }
      opts.user_set_kv_quant = true;
    } else if (a == "--kv-tq8") {
      opts.srv.eng.kv_quant = kps::keel::dory2::Dory2KvQuant::TQ8;
      opts.user_set_kv_quant = true;
    } else if (a == "--kv-blendq") {
      opts.srv.eng.kv_quant = kps::keel::dory2::Dory2KvQuant::BlendQ;
      opts.user_set_kv_quant = true;
    } else if (a == "--elastic-kv") {
      opts.srv.eng.elastic_kv = true;
      if (!opts.user_set_kv_quant &&
          opts.srv.eng.kv_quant == kps::keel::dory2::Dory2KvQuant::FP16) {
        opts.srv.eng.kv_quant = kps::keel::dory2::Dory2KvQuant::BlendQ;
      }
    } else if (a == "--kv-pool-tokens") {
      if (!parse_i32(need(), opts.srv.eng.kv_pool_tokens) || opts.srv.eng.kv_pool_tokens < 16) {
        err = "invalid --kv-pool-tokens";
        return false;
      }
      opts.srv.eng.elastic_kv = true;
      if (!opts.user_set_kv_quant &&
          opts.srv.eng.kv_quant == kps::keel::dory2::Dory2KvQuant::FP16) {
        opts.srv.eng.kv_quant = kps::keel::dory2::Dory2KvQuant::BlendQ;
      }
    } else if (a == "--max-request-tokens") {
      if (!parse_i32(need(), opts.srv.max_request_tokens) || opts.srv.max_request_tokens < 16) {
        err = "invalid --max-request-tokens";
        return false;
      }
    } else if (a == "--slot-idle-ttl-s") {
      if (!parse_i32(need(), opts.srv.slot_idle_ttl_s) || opts.srv.slot_idle_ttl_s < 0) {
        err = "invalid --slot-idle-ttl-s";
        return false;
      }
    } else if (a == "--chunk" || a == "--max-chunk") {
      if (!parse_i32(need(), opts.srv.eng.max_chunk) || opts.srv.eng.max_chunk < 1) {
        err = "invalid " + std::string(a);
        return false;
      }
      opts.user_set_chunk = true;
    } else if (a == "--device-ordinal") {
      if (!parse_i32(need(), opts.srv.eng.device_ordinal) || opts.srv.eng.device_ordinal < 0) {
        err = "invalid --device-ordinal";
        return false;
      }
    } else if (a == "--mm-gemma4-dir") {
      opts.srv.mm.gemma4_model_dir = std::string(need());
    } else if (a == "--pixtral-vision") {
      opts.srv.mm.pixtral_vision_path = std::string(need());
    } else if (a == "--vision-backend") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (!kps::keel::dory2::parse_dory2_vision_backend(lv, opts.srv.mm.vision_backend)) {
        err = "invalid --vision-backend (expected auto|pixtral|gemma4)";
        return false;
      }
    } else if (a == "--mm-projector") {
      opts.srv.mm.mm_projector_path = std::string(need());
    } else if (a == "--mm-embed-rms") {
      float rms = 0.0f;
      if (!parse_f32(need(), rms) || rms < 0.0f) {
        err = "invalid --mm-embed-rms";
        return false;
      }
      opts.srv.mm.mm_embed_rms = rms;
      opts.srv.mm.mm_embed_rms_explicit = true;
    } else if (a == "--audio-event-sidecar") {
      const std::string lv = kps::serve::nano_mm::ascii_lower(need());
      if (!err.empty()) return false;
      if (lv == "off") opts.srv.mm.audio_event_sidecar = false;
      else if (lv == "on") opts.srv.mm.audio_event_sidecar = true;
      else { err = "invalid --audio-event-sidecar (expected off|on)"; return false; }
    } else if (a == "--audio-event-model") {
      opts.srv.mm.audio_event_model_dir = std::string(need());
    } else if (a == "--tokens") opts.tokens_csv = std::string(need());
    else if (a == "--tokens-file") opts.tokens_file = std::string(need());
    else if (a == "--parity-check") opts.parity_check = true;
    else if (a == "--bench") opts.bench = true;
    else if (a == "--bench-c32") opts.bench_batch = 32;
    else if (a == "--bench-batch") {
      if (!parse_i32(need(), opts.bench_batch) || opts.bench_batch < 1) {
        err = "invalid --bench-batch";
        return false;
      }
    } else if (a == "--bench-prefix") {
      if (!parse_i32(need(), opts.bench_prefix) || opts.bench_prefix < 0) {
        err = "invalid --bench-prefix";
        return false;
      }
    } else if (a == "--bench-prefill") {
      if (!parse_i32(need(), opts.bench_prefill) || opts.bench_prefill < 1) {
        err = "invalid --bench-prefill";
        return false;
      }
      opts.user_set_bench_prefill = true;
    } else if (a == "--bench-decode") {
      if (!parse_i32(need(), opts.bench_decode) || opts.bench_decode < 1) {
        err = "invalid --bench-decode";
        return false;
      }
      opts.user_set_bench_decode = true;
    } else if (a == "--dump-logits") opts.dump_logits_path = std::string(need());
    else if (a == "--eval-kld") opts.eval_kld_path = std::string(need());
    else if (a == "--collect-hessians") opts.collect_hessians_dir = std::string(need());
    else if (a == "--hessian-depth-weighting") {
      const std::string_view m = need();
      if (m == "uniform") opts.hessian_linear_depth_weighting = false;
      else if (m == "linear") opts.hessian_linear_depth_weighting = true;
      else { err = "invalid --hessian-depth-weighting (expected uniform or linear)"; return false; }
    } else if (a == "--serve") opts.serve = true;
    else if (a == "--host") opts.host = std::string(need());
    else if (a == "--port") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0 || v > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(v);
    } else if (a == "--alias") opts.srv.model_alias = std::string(need());
    else if (a == "--http-threads") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 1 || v > 256) { err = "invalid --http-threads"; return false; }
      opts.srv.http_threads = static_cast<size_t>(v);
    } else if (a == "--batch-wait-us") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) { err = "invalid --batch-wait-us"; return false; }
      opts.srv.batch_wait_us = static_cast<int64_t>(v);
    } else if (a == "--prefix-cache-max-snapshots" || a == "--prefix-cache-snapshots") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) { err = "invalid " + std::string(a); return false; }
      opts.srv.prefix_cache_snapshots = static_cast<size_t>(v);
    } else if (a == "--prefix-cache-min-tokens") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) {
        err = "invalid --prefix-cache-min-tokens";
        return false;
      }
      opts.srv.prefix_cache_min_tokens = static_cast<size_t>(v);
    } else if (a == "--shared-prefix-cache" || a == "--allow-unauthenticated-prefix-cache") {
      opts.srv.allow_unauthenticated_shared_cache = true;
    } else if (a == "--no-prefix-cache") {
      opts.srv.prefix_cache_enabled = false;
    } else if (a == "--self-spec") {
      opts.srv.self_spec = true;
    } else if (a == "--no-self-spec") {
      opts.srv.self_spec = false;
    } else if (a == "--self-spec-loops") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 1 || v > 2) {
        err = "invalid --self-spec-loops (expected 1 or 2)";
        return false;
      }
      opts.srv.self_spec_loops = v;
    } else if (a == "--self-spec-draft") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 1 || v > 8) {
        err = "invalid --self-spec-draft (expected 1..8)";
        return false;
      }
      opts.srv.self_spec_draft = v;
    } else if (a == "--self-spec-sam") {
      opts.srv.self_spec_sam = true;
    } else if (a == "--no-self-spec-sam") {
      opts.srv.self_spec_sam = false;
    } else if (a == "--biweave-vision-trunk") {
      opts.srv.biweave_vision_trunk_path = std::string(need());
    } else if (a == "--biweave-vision-proj") {
      opts.srv.biweave_vision_proj_path = std::string(need());
    } else if (a == "--biweave-audio-trunk") {
      opts.srv.biweave_audio_trunk_path = std::string(need());
    } else if (a == "--biweave-audio-proj") {
      opts.srv.biweave_audio_proj_path = std::string(need());
    } else if (a == "--ast-model") {
      opts.srv.ast_model_dir = std::string(need());
      user_disabled_ast = false;
    } else if (a == "--no-ast-model") {
      opts.srv.ast_model_dir.clear();
      user_disabled_ast = true;
    } else if (a == "--media-root") {
      opts.srv.media_root = std::string(need());
    } else if (a == "--vision-max-tokens") {
      if (!parse_i32(need(), opts.srv.vision_max_tokens) || opts.srv.vision_max_tokens < 1) {
        err = "invalid --vision-max-tokens";
        return false;
      }
    } else if (a == "--grounded-visual-facts") {
      opts.srv.grounded_visual_facts = true;
      user_set_grounded_vis = true;
    } else if (a == "--no-grounded-visual-facts") {
      opts.srv.grounded_visual_facts = false;
      user_set_grounded_vis = true;
    } else if (a == "--auto-roi-crop") {
      opts.srv.auto_roi_crop = true;
      user_set_auto_roi = true;
    } else if (a == "--no-auto-roi-crop") {
      opts.srv.auto_roi_crop = false;
      user_set_auto_roi = true;
    } else if (a == "--grounded-audio-facts") {
      opts.srv.grounded_audio_facts = true;
      user_set_grounded_aud = true;
    } else if (a == "--no-grounded-audio-facts") {
      opts.srv.grounded_audio_facts = false;
      user_set_grounded_aud = true;
    } else if (a == "--auto-vision-tier") {
      opts.srv.auto_vision_tier = true;
    } else if (a == "--no-auto-vision-tier") {
      opts.srv.auto_vision_tier = false;
    } else if (a == "--skip-silent-audio") {
      opts.srv.skip_silent_audio = true;
    } else if (a == "--no-skip-silent-audio") {
      opts.srv.skip_silent_audio = false;
    } else if (a == "--biweave-tts-url") {
      opts.srv.biweave_tts_url = std::string(need());
    } else if (a == "--biweave-tts-backend") {
      const std::string_view b = need();
      if (!kps::keel::biweave_tts::parse_biweave_tts_backend(b, opts.srv.biweave_tts_backend)) {
        err = "invalid --biweave-tts-backend (expected qwen3_tts_12hz or voxcpm2)";
        return false;
      }
    } else if (a == "--biweave-tts-timeout-ms") {
      if (!parse_i32(need(), opts.srv.biweave_tts_timeout_ms) || opts.srv.biweave_tts_timeout_ms < 500) {
        err = "invalid --biweave-tts-timeout-ms";
        return false;
      }
    } else if (a == "--serve-id") opts.srv.serve_id = std::string(need());
    else if (a == "--max-body-bytes") {
      uint64_t n = 0;
      if (!parse_u64(need(), n) || n < 1024ull) { err = "invalid --max-body-bytes"; return false; }
      opts.srv.max_body_bytes = n;
    } else if (a == "--require-auth-scope") {
      opts.srv.require_authenticated_scope = true;
    } else if (a == "--scope-hmac-key") {
      const auto spec = need();
      if (!err.empty()) return false;
      if (!kps::serve::nano_mm::parse_scope_hmac_key_spec(
              spec, opts.srv.scope_hmac_key, err)) {
        return false;
      }
    } else {
      err = "unknown option: " + std::string(a);
      return false;
    }
    if (!err.empty()) return false;
  }
  opts.srv.bind_host = opts.host;
  if (!opts.srv.biweave_vision_trunk_path.empty() != !opts.srv.biweave_vision_proj_path.empty()) {
    err = "--biweave-vision-trunk and --biweave-vision-proj must be provided together";
    return false;
  }
  if (!opts.srv.biweave_audio_trunk_path.empty() != !opts.srv.biweave_audio_proj_path.empty()) {
    err = "--biweave-audio-trunk and --biweave-audio-proj must be provided together";
    return false;
  }
  if (!opts.srv.biweave_vision_trunk_path.empty()) {
    if (!user_set_grounded_vis) opts.srv.grounded_visual_facts = true;
    if (!user_set_auto_roi) opts.srv.auto_roi_crop = true;
  }
  if (!opts.srv.biweave_audio_trunk_path.empty()) {
    if (!user_set_grounded_aud) opts.srv.grounded_audio_facts = true;
    if (opts.srv.ast_model_dir.empty() && !user_disabled_ast) {
      std::error_code ec;
      const std::filesystem::path aud_dir =
          std::filesystem::path(opts.srv.biweave_audio_trunk_path).parent_path();
      const std::array<std::filesystem::path, 3> cands = {
          aud_dir / "ced-tiny",
          aud_dir.parent_path() / "ced-tiny",
          aud_dir.parent_path().parent_path() / "ced-tiny",
      };
      for (const auto& c : cands) {
        if (!c.empty() &&
            std::filesystem::is_regular_file(c / "config.json", ec) && !ec &&
            std::filesystem::is_regular_file(c / "model.safetensors", ec) && !ec) {
          opts.srv.ast_model_dir = c.string();
          break;
        }
      }
    }
  }
  if (!opts.srv.biweave_tts_url.empty()) {
    kps::keel::biweave_tts::ParsedLoopbackUrl parsed_tts{};
    if (!kps::keel::biweave_tts::parse_and_validate_loopback_tts_url(
            opts.srv.biweave_tts_url, parsed_tts, err)) {
      return false;
    }
  }
  return true;
}

int32_t compute_auto_max_chunk(const CliOptions& opts) noexcept {
  if (opts.user_set_chunk || opts.srv.eng.num_slots < 8) {
    return opts.srv.eng.max_chunk;
  }
  const int32_t desired = std::max<int32_t>(
      opts.srv.eng.max_chunk,
      (opts.srv.eng.max_vram_mib == 0u && opts.srv.eng.num_slots >= 16) ? 4096 : 2048);
  const double weights_est_mib = opts.srv.eng.gguf_path.empty() ? 5200.0 : 3200.0;
  const double per_slot_mib = 50.0 + (static_cast<double>(opts.srv.eng.max_ctx) * 0.06);
  const double base_mib = weights_est_mib + static_cast<double>(opts.srv.eng.num_slots) * per_slot_mib;
  const double cap_mib = static_cast<double>(opts.srv.eng.max_vram_mib);
  if (cap_mib <= 0.0) return desired;
  const double headroom_mib = std::max(0.0, cap_mib - base_mib);
  const int32_t safe_chunk = static_cast<int32_t>((headroom_mib * 1024.0) / 384.0);
  if (safe_chunk <= opts.srv.eng.max_chunk) return opts.srv.eng.max_chunk;
  return std::min(desired, safe_chunk);
}

template <typename Engine>
int run_with_engine(CliOptions opts) {
  std::string err;
  const char* backend_label = kps::serve::dory2_mm::dory2_backend_label<Engine>();

  // Preserve per-backend default VRAM caps from annul#304 when --max-vram-mib wasn't passed.
  if (!opts.max_vram_explicit) {
    if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2CudaEngine>) {
      opts.srv.eng.max_vram_mib = 9800u;
    }
#if defined(ANNUL_HAS_CATALYST_ZE)
    else if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2ZeEngine>) {
      opts.srv.eng.max_vram_mib = 5120u;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_METAL)
    else if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2MetalEngine>) {
      opts.srv.eng.max_vram_mib = 0u;  // Auto-detect Apple Silicon recommendedMaxWorkingSetSize
    }
#endif
  }

  if (opts.bench_batch > 0 && opts.srv.eng.num_slots < opts.bench_batch) {
    opts.srv.eng.num_slots = opts.bench_batch;
  }
  opts.srv.eng.max_chunk = compute_auto_max_chunk(opts);

  // Legacy CLI alias compatibility (--hsaco passed on CUDA build without --cubin).
  if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2CudaEngine>) {
    if (opts.srv.eng.cubin_path.empty() && !opts.srv.eng.hsaco_path.empty()) {
      opts.srv.eng.cubin_path = opts.srv.eng.hsaco_path;
    }
  }

  if (opts.serve && !opts.parity_check && opts.dump_logits_path.empty() &&
      opts.eval_kld_path.empty() && opts.collect_hessians_dir.empty() &&
      !opts.bench && opts.bench_batch == 0) {
    kps::serve::dory2_mm::Dory2MmServer<Engine> server(opts.srv);
    const auto t0 = std::chrono::steady_clock::now();
    if (!server.init(err)) {
      std::cerr << "annul_dory2_serve: server init failed: " << err << "\n";
      return 1;
    }
    const double load_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto& eng = server.engine();
    std::printf(
        "DORY2_LOADED backend=%s device=\"%s\" load_sec=%.2f tracked_vram_mib=%.1f "
        "(weights=%.1f kv=%.1f gdp=%.1f scratch=%.1f) driver_delta_mib=%.1f cap_mib=%zu "
        "loops=%d vision_backend=%s vision_ready=%s audio_ready=%s audio_event_ready=%s "
        "biweave_vision_ready=%d biweave_audio_ready=%d ast_ready=%d biweave_tts_ready=%d "
        "biweave_voice_loop_ready=%d mm_embed_rms=%.6f\n",
        backend_label,
        eng.device_name().c_str(),
        load_sec,
        static_cast<double>(eng.tracked_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(eng.weights_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(eng.kv_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(eng.gdp_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(eng.scratch_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(eng.driver_vram_delta_bytes()) / (1024.0 * 1024.0),
        opts.srv.eng.max_vram_mib,
        opts.srv.eng.default_loops,
        std::string(server.encoder().vision_backend_id()).c_str(),
        (server.encoder().vision_ready() || server.biweave_vision_ready()) ? "true" : "false",
        (server.encoder().audio_ready() || server.biweave_audio_ready()) ? "true" : "false",
        (server.encoder().audio_event_ready() || server.biweave_ast_ready()) ? "true" : "false",
        server.biweave_vision_ready() ? 1 : 0,
        server.biweave_audio_ready() ? 1 : 0,
        server.biweave_ast_ready() ? 1 : 0,
        server.biweave_tts_ready() ? 1 : 0,
        server.biweave_voice_loop_ready() ? 1 : 0,
        static_cast<double>(server.encoder().effective_mm_embed_rms()));
    std::fflush(stdout);

    kps::serve::HttpEdgeConfig edge_cfg;
    edge_cfg.host = opts.host;
    edge_cfg.port = opts.port;
    edge_cfg.workers =
        (opts.srv.http_threads > 0u)
            ? static_cast<uint64_t>(opts.srv.http_threads)
            : static_cast<uint64_t>(std::min<int32_t>(64, std::max<int32_t>(8, opts.srv.eng.num_slots * 2)));
    edge_cfg.max_body_bytes =
        (server.biweave_vision_ready() || server.biweave_audio_ready())
            ? std::max<uint64_t>(opts.srv.max_body_bytes, 64ull << 20)
            : opts.srv.max_body_bytes;
    edge_cfg.backlog = 64;
    edge_cfg.read_timeout_ms = 60000;
    edge_cfg.keep_alive_idle_ms = 30000;

    kps::serve::HttpEdge edge(edge_cfg);
    server.bind_http_edge(edge);
    if (!edge.start(&err)) {
      std::cerr << "annul_dory2_serve: HttpEdge bind failed: " << err << "\n";
      server.shutdown();
      return 1;
    }

    g_active_edge.store(&edge, std::memory_order_release);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cerr << "annul_dory2_serve: listening on http://" << opts.host << ":"
              << edge.bound_port() << " health=" << server.health_json() << "\n";
    edge.serve_forever();

    g_active_edge.store(nullptr, std::memory_order_release);
    server.shutdown();
    return 0;
  }

  // Offline CLI modes (--parity-check, --dump-logits, --eval-kld, --collect-hessians, --bench)
  // optionally combined with --serve.
  Engine engine;
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine.load(opts.srv.eng, err)) {
    std::cerr << "annul_dory2_serve: load failed: " << err << "\n";
    return 1;
  }

  // Fail-closed multimodal startup validation whenever vision/audio flags are configured.
  kps::keel::dory2::Dory2MmEncoder mm_probe;
  const bool has_mm_flags =
      opts.srv.mm.vision_backend != kps::keel::dory2::Dory2VisionBackend::Auto ||
      !opts.srv.mm.pixtral_vision_path.empty() ||
      !opts.srv.mm.gemma4_model_dir.empty() ||
      !opts.srv.mm.mm_projector_path.empty() ||
      opts.srv.mm.audio_event_sidecar;
  if (has_mm_flags) {
    auto eff_mm = opts.srv.mm;
    if (!eff_mm.mm_embed_rms_explicit && eff_mm.mm_projector_path.empty()) {
      float auto_rms = 0.0f;
      std::string rms_err;
      if (engine.compute_embed_tokens_rms(2048u, auto_rms, rms_err) &&
          std::isfinite(auto_rms) && auto_rms > 0.0f) {
        eff_mm.mm_embed_rms = auto_rms;
      }
    }
    kps::keel::dory2::Dory2AqlEngine* aql_ptr = nullptr;
    if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2AqlEngine>) {
      aql_ptr = &engine;
    }
    if (!mm_probe.init(eff_mm, aql_ptr, err)) {
      std::cerr << "annul_dory2_serve: multimodal init failed: " << err << "\n";
      engine.shutdown();
      return 1;
    }
  }

  const double load_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "DORY2_LOADED backend=%s device=\"%s\" load_sec=%.2f tracked_vram_mib=%.1f "
      "(weights=%.1f kv=%.1f gdp=%.1f scratch=%.1f) driver_delta_mib=%.1f cap_mib=%zu loops=%d\n",
      backend_label,
      engine.device_name().c_str(),
      load_sec,
      static_cast<double>(engine.tracked_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.weights_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.kv_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.gdp_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.scratch_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.driver_vram_delta_bytes()) / (1024.0 * 1024.0),
      opts.srv.eng.max_vram_mib,
      opts.srv.eng.default_loops);
  std::fflush(stdout);

  // 1. --parity-check
  if (opts.parity_check) {
    std::vector<std::vector<int32_t>> suites;
    if (!opts.tokens_csv.empty()) {
      suites.push_back(parse_token_csv(opts.tokens_csv));
    } else {
      suites.push_back({1, 11});
      suites.push_back({1, 100, 200, 300, 11});
    }
    bool all_ok = true;
    for (size_t s = 0; s < suites.size(); ++s) {
      std::vector<kps::keel::dory2::ParityPositionStats> stats;
      if (!engine.run_parity_check(suites[s], opts.srv.eng.default_loops, stats, err)) {
        std::cerr << "annul_dory2_serve: parity-check failed: " << err << "\n";
        mm_probe.shutdown();
        engine.shutdown();
        return 1;
      }
      double worst_abs = 0.0;
      for (const auto& st : stats) {
        worst_abs = std::max(worst_abs, st.max_abs);
        std::printf(
            "PARITY suite=%zu K=%d pos=%d tok=%d max_abs=%.6g rmse=%.6g "
            "gpu_top1=%d cpu_top1=%d top1=%s top5=%s\n",
            s, opts.srv.eng.default_loops, st.pos, st.token_id, st.max_abs, st.rmse,
            st.gpu_top1, st.cpu_top1,
            st.top1_match ? "MATCH" : "MISMATCH",
            st.top5_match ? "MATCH" : "MISMATCH");
        if (!st.top1_match || st.max_abs >= 5e-2) all_ok = false;
      }
      std::printf("PARITY_SUITE_SUMMARY suite=%zu K=%d n_tokens=%zu worst_max_abs=%.6g status=%s\n",
                  s, opts.srv.eng.default_loops, stats.size(), worst_abs,
                  all_ok ? "PASS" : "FAIL");
    }
    std::fflush(stdout);
    if (!all_ok) {
      mm_probe.shutdown();
      engine.shutdown();
      return 3;
    }
  }

  // 2. --dump-logits
  if (!opts.dump_logits_path.empty()) {
    if constexpr (requires(Engine& e, const std::string& p, std::span<const int32_t> t,
                           const std::vector<std::vector<int32_t>>& seqs, int32_t k,
                           std::string& er) {
                    e.dump_logits_sequences(p, seqs, k, er);
                    e.dump_logits_binary(p, t, k, er);
                  }) {
      if (!opts.tokens_file.empty()) {
        std::vector<std::vector<int32_t>> seqs;
        if (!load_token_sequences_file(opts.tokens_file, seqs, err) ||
            !engine.dump_logits_sequences(
                opts.dump_logits_path, seqs, opts.srv.eng.default_loops, err)) {
          std::cerr << "annul_dory2_serve: dump-logits failed: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
        size_t total_toks = 0;
        for (const auto& sq : seqs) total_toks += sq.size();
        std::printf("DORY2_DUMP_LOGITS_OK format=D2L2 path=%s sequences=%zu tokens=%zu K=%d\n",
                    opts.dump_logits_path.c_str(), seqs.size(), total_toks,
                    opts.srv.eng.default_loops);
      } else {
        std::vector<int32_t> toks = !opts.tokens_csv.empty()
            ? parse_token_csv(opts.tokens_csv)
            : std::vector<int32_t>{1, 100, 200, 300, 400, 500, 600, 700, 11};
        if (!engine.dump_logits_binary(
                opts.dump_logits_path, toks, opts.srv.eng.default_loops, err)) {
          std::cerr << "annul_dory2_serve: dump-logits failed: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
        std::printf("DORY2_DUMP_LOGITS_OK format=D2LG path=%s tokens=%zu K=%d\n",
                    opts.dump_logits_path.c_str(), toks.size(), opts.srv.eng.default_loops);
      }
    } else {
      std::cerr << "annul_dory2_serve: --dump-logits is supported on GPU backends (aql/cuda/ze/metal)\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 2;
    }
  }

  // 3. --eval-kld
  if (!opts.eval_kld_path.empty()) {
    if constexpr (requires(Engine& e, const std::string& p, int32_t k,
                           kps::keel::dory2::KldEvalReport& rep, std::string& er) {
                    e.eval_kld_against_ref(p, k, rep, er);
                  }) {
      kps::keel::dory2::KldEvalReport rep{};
      if (!engine.eval_kld_against_ref(
              opts.eval_kld_path, opts.srv.eng.default_loops, rep, err)) {
        std::cerr << "annul_dory2_serve: eval-kld failed: " << err << "\n";
        mm_probe.shutdown();
        engine.shutdown();
        return 1;
      }
      std::printf(
          "DORY2_KLD_EVAL K=%d n_tokens=%d mean_kld=%.6f max_kld=%.6f top1_match=%.2f%% "
          "ref_ppl=%.4f test_ppl=%.4f delta_ppl=%+.4f\n",
          rep.loops, rep.n_tokens, rep.mean_kld, rep.max_kld, rep.top1_match_pct,
          rep.ref_ppl, rep.test_ppl, rep.delta_ppl);
    } else {
      std::cerr << "annul_dory2_serve: --eval-kld is supported on GPU backends (aql/cuda/ze/metal)\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 2;
    }
  }

  // 4. --collect-hessians
  if (!opts.collect_hessians_dir.empty()) {
    if constexpr (requires(Engine& e, const std::string& d,
                           const std::vector<std::vector<int32_t>>& seqs, int32_t k,
                           std::string& er, bool lw) {
                    e.collect_hessians(d, seqs, k, er, lw);
                  }) {
      std::vector<std::vector<int32_t>> seqs;
      if (!opts.tokens_file.empty()) {
        if (!load_token_sequences_file(opts.tokens_file, seqs, err)) {
          std::cerr << "annul_dory2_serve: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
      } else if (!opts.tokens_csv.empty()) {
        seqs.push_back(parse_token_csv(opts.tokens_csv));
      } else {
        std::vector<int32_t> def(64);
        for (size_t i = 0; i < def.size(); ++i) {
          def[i] = static_cast<int32_t>(1 + (i * 97) % 50000);
        }
        seqs.push_back(std::move(def));
      }
      const auto h0 = std::chrono::steady_clock::now();
      if (!engine.collect_hessians(opts.collect_hessians_dir, seqs, opts.srv.eng.default_loops,
                                   err, opts.hessian_linear_depth_weighting)) {
        std::cerr << "annul_dory2_serve: collect-hessians failed: " << err << "\n";
        mm_probe.shutdown();
        engine.shutdown();
        return 1;
      }
      const double hsec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
      std::printf(
          "DORY2_HESSIANS_OK out_dir=%s sequences=%zu K=%d depth_weighting=%s sec=%.2f\n",
          opts.collect_hessians_dir.c_str(), seqs.size(), opts.srv.eng.default_loops,
          opts.hessian_linear_depth_weighting ? "linear" : "uniform", hsec);
    } else {
      std::cerr << "annul_dory2_serve: --collect-hessians is supported on GPU backends (aql/cuda/ze/metal)\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 2;
    }
  }

  // 5. --bench
  if (opts.bench) {
    if (!engine.reset_slot(0, err)) {
      std::cerr << "bench reset failed: " << err << "\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 1;
    }
    std::vector<int32_t> warm = {1, 11};
    std::vector<float> dummy_logits;
    if (!engine.forward_tokens(0, warm, opts.srv.eng.default_loops, &dummy_logits, nullptr, err)) {
      std::cerr << "bench warmup failed: " << err << "\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 1;
    }

    if (!engine.reset_slot(0, err)) {
      mm_probe.shutdown();
      engine.shutdown();
      return 1;
    }
    std::vector<int32_t> prompt(static_cast<size_t>(opts.bench_prefill));
    for (size_t i = 0; i < prompt.size(); ++i) {
      prompt[i] = static_cast<int32_t>(1 + ((i * 131 + 17) % 60000));
    }
    const auto p0 = std::chrono::steady_clock::now();
    if (!engine.forward_tokens(0, prompt, opts.srv.eng.default_loops, &dummy_logits, nullptr, err)) {
      std::cerr << "bench prefill failed: " << err << "\n";
      mm_probe.shutdown();
      engine.shutdown();
      return 1;
    }
    const double p_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
    const double p_tps = static_cast<double>(prompt.size()) / std::max(1e-9, p_sec);

    int32_t tok = kps::keel::dory2::lm_head_argmax(dummy_logits);
    const auto d0 = std::chrono::steady_clock::now();
    for (int32_t step = 0; step < opts.bench_decode; ++step) {
      int32_t nxt = 0;
      if (!engine.decode_token_argmax(0, tok, opts.srv.eng.default_loops, nxt, err)) {
        std::cerr << "bench decode failed: " << err << "\n";
        mm_probe.shutdown();
        engine.shutdown();
        return 1;
      }
      tok = nxt;
    }
    const double d_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
    const double d_tps = static_cast<double>(opts.bench_decode) / std::max(1e-9, d_sec);
    std::printf(
        "DORY2_BENCH backend=%s K=%d prefill_tok=%d prefill_sec=%.4f prefill_tps=%.2f "
        "decode_tok=%d decode_sec=%.4f decode_tps=%.2f tracked_vram_mib=%.1f driver_delta_mib=%.1f\n",
        backend_label,
        opts.srv.eng.default_loops,
        opts.bench_prefill, p_sec, p_tps,
        opts.bench_decode, d_sec, d_tps,
        static_cast<double>(engine.tracked_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(engine.driver_vram_delta_bytes()) / (1024.0 * 1024.0));
    std::fflush(stdout);
  }

  // 5b. --bench-batch <B> / --bench-c32 (C=1 cold/prefix + C=B batched decision & decode benchmark)
  if (opts.bench_batch > 0) {
    if constexpr (requires(Engine& e, std::span<const kps::keel::dory2::BatchPromptItem> bi,
                           int32_t k, std::vector<kps::keel::dory2::DoryTelemetryResult>& ot,
                           std::string& er) {
                    e.score_batch_prompts(bi, k, ot, er);
                  }) {
      const int32_t B = opts.bench_batch;
      const int32_t prefix_len = opts.bench_prefix;
      const int32_t delta_len = opts.user_set_bench_prefill ? opts.bench_prefill : 64;
      const int32_t decode_steps = opts.user_set_bench_decode ? opts.bench_decode : 16;
      const int32_t loops = opts.srv.eng.default_loops;
      const std::vector<int32_t> opt_ids = {100, 200, 300, 400};

      std::vector<int32_t> shared_prefix(static_cast<size_t>(prefix_len));
      for (int32_t i = 0; i < prefix_len; ++i) {
        shared_prefix[static_cast<size_t>(i)] = static_cast<int32_t>(1 + ((i * 131 + 17) % 60000));
      }
      std::vector<std::vector<int32_t>> deltas(static_cast<size_t>(B + 2));
      std::vector<std::vector<int32_t>> full_prompts(static_cast<size_t>(B + 2));
      for (int32_t b = 0; b < B + 2; ++b) {
        deltas[static_cast<size_t>(b)].resize(static_cast<size_t>(delta_len));
        for (int32_t j = 0; j < delta_len; ++j) {
          deltas[static_cast<size_t>(b)][static_cast<size_t>(j)] =
              static_cast<int32_t>(1000 + ((b * 997 + j * 137 + 29) % 58000));
        }
        auto& fp = full_prompts[static_cast<size_t>(b)];
        fp.reserve(static_cast<size_t>(prefix_len + delta_len));
        fp.insert(fp.end(), shared_prefix.begin(), shared_prefix.end());
        fp.insert(fp.end(), deltas[static_cast<size_t>(b)].begin(), deltas[static_cast<size_t>(b)].end());
      }

      // Warmup
      {
        if (!engine.reset_slot(0, err)) {
          std::cerr << "bench-batch warmup reset failed: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
        std::vector<int32_t> warm = {1, 11};
        kps::keel::dory2::BatchPromptItem witem{};
        witem.slot = 0;
        witem.tokens = warm;
        witem.option_token_ids = opt_ids;
        std::vector<kps::keel::dory2::DoryTelemetryResult> wtel;
        if (!engine.score_batch_prompts(
                std::span<const kps::keel::dory2::BatchPromptItem>(&witem, 1u), loops, wtel, err)) {
          std::cerr << "bench-batch warmup failed: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
      }

      // (1) Cold & Prefix-Cached C=1 Decision Latency via Dory2ScoreBatcher
      {
        using BenchBatcher = kps::serve::dory2::Dory2ScoreBatcher<
            Engine, kps::keel::dory2::DoryTelemetryResult, kps::keel::dory2::BatchPromptItem>;
        kps::serve::dory2::BatchSchedulerConfig bcfg{};
        bcfg.num_slots = 1;
        bcfg.default_loops = loops;
        bcfg.batch_wait_us = 0;
        bcfg.prefix_cache.num_slots = 1;
        bcfg.prefix_cache.min_prefix_tokens =
            static_cast<size_t>(std::max<int32_t>(1, std::min<int32_t>(16, prefix_len)));
        bcfg.prefix_cache.max_snapshots = 4;
        bcfg.prefix_cache.enabled = (prefix_len > 0);
        BenchBatcher c1_batcher(engine, bcfg);

        typename BenchBatcher::ScoreRequest cold_req{};
        cold_req.prompt_ids = full_prompts[0];
        cold_req.option_token_ids = opt_ids;
        cold_req.loops = loops;
        cold_req.allow_prefix_reuse = false;
        const auto c0 = std::chrono::steady_clock::now();
        const auto cold_resp = c1_batcher.submit_score(cold_req);
        const double cold_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        if (!cold_resp.ok) {
          std::cerr << "bench-batch C=1 cold failed: " << cold_resp.error << "\n";
          c1_batcher.stop();
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }

        double cached_ms = cold_ms;
        bool cached_hit = false;
        size_t cached_matched = 0;
        if (prefix_len > 0) {
          typename BenchBatcher::ScoreRequest p1{};
          p1.prompt_ids = full_prompts[0];
          p1.option_token_ids = opt_ids;
          p1.loops = loops;
          p1.allow_prefix_reuse = true;
          typename BenchBatcher::ScoreRequest p2 = p1;
          p2.prompt_ids = full_prompts[1];
          (void)c1_batcher.submit_score(p1);
          (void)c1_batcher.submit_score(p2);

          typename BenchBatcher::ScoreRequest probe = p1;
          probe.prompt_ids = full_prompts[static_cast<size_t>(B + 1)];
          const auto p0 = std::chrono::steady_clock::now();
          const auto pr = c1_batcher.submit_score(probe);
          cached_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
          cached_hit = pr.prefix_hit;
          cached_matched = pr.matched_prefix_len;
        }
        c1_batcher.stop();
        std::printf(
            "DORY2_BENCH_C1_DECISION backend=%s K=%d cold_tokens=%d cold_ms=%.3f "
            "prefix_tokens=%d delta_tokens=%d cached_hit=%d cached_matched=%zu cached_ms=%.3f speedup=%.2fx\n",
            backend_label, loops, prefix_len + delta_len, cold_ms, prefix_len, delta_len,
            cached_hit ? 1 : 0, cached_matched, cached_ms, cold_ms / std::max(1e-6, cached_ms));
      }

      // (2a) Batched C=B Cold Zero-Token Decisions
      {
        for (int32_t b = 0; b < B; ++b) {
          if (!engine.reset_slot(b, err)) {
            std::cerr << "bench-batch cold reset failed: " << err << "\n";
            mm_probe.shutdown();
            engine.shutdown();
            return 1;
          }
        }
        std::vector<kps::keel::dory2::BatchPromptItem> batch_items(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) {
          batch_items[static_cast<size_t>(b)].slot = b;
          batch_items[static_cast<size_t>(b)].tokens = full_prompts[static_cast<size_t>(b)];
          batch_items[static_cast<size_t>(b)].option_token_ids = opt_ids;
        }
        std::vector<kps::keel::dory2::DoryTelemetryResult> batch_tel;
        const auto b0 = std::chrono::steady_clock::now();
        if (!engine.score_batch_prompts(batch_items, loops, batch_tel, err)) {
          std::cerr << "bench-batch cold score_batch_prompts failed: " << err << "\n";
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
        const double batch_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        const double batch_ms = batch_sec * 1000.0;
        const int64_t total_toks = static_cast<int64_t>(B) * (prefix_len + delta_len);
        std::printf(
            "DORY2_BENCH_BATCH_DECISION_COLD backend=%s K=%d B=%d tokens_per_req=%d total_tokens=%lld "
            "batch_ms=%.3f ms_per_decision=%.3f decisions_per_sec=%.2f prefill_tps=%.2f\n",
            backend_label, loops, B, prefix_len + delta_len, static_cast<long long>(total_toks),
            batch_ms, batch_ms / static_cast<double>(B),
            static_cast<double>(B) / std::max(1e-9, batch_sec),
            static_cast<double>(total_toks) / std::max(1e-9, batch_sec));
      }

      // (2b) Batched C=B Prefix-Cached Delta Zero-Token Decisions
      {
        for (int32_t b = 0; b < B; ++b) {
          if (!engine.reset_slot(b, err)) {
            mm_probe.shutdown();
            engine.shutdown();
            return 1;
          }
        }
        double rewind_ms = 0.0;
        if (prefix_len > 0) {
          std::vector<kps::keel::dory2::BatchPromptItem> pfx_items(static_cast<size_t>(B));
          for (int32_t b = 0; b < B; ++b) {
            pfx_items[static_cast<size_t>(b)].slot = b;
            pfx_items[static_cast<size_t>(b)].tokens = shared_prefix;
          }
          std::vector<kps::keel::dory2::DoryTelemetryResult> pfx_tel;
          if (!engine.score_batch_prompts(pfx_items, loops, pfx_tel, err)) {
            mm_probe.shutdown();
            engine.shutdown();
            return 1;
          }
          if constexpr (kps::serve::dory2::HasDory2Snapshots<Engine>) {
            for (int32_t b = 0; b < B; ++b) {
              int32_t spos = 0;
              if (!engine.snapshot_slot(b, "__bench_c_pfx_" + std::to_string(b), spos, err)) {
                mm_probe.shutdown();
                engine.shutdown();
                return 1;
              }
            }
            std::vector<kps::keel::dory2::BatchPromptItem> warm_d(static_cast<size_t>(B));
            for (int32_t b = 0; b < B; ++b) {
              warm_d[static_cast<size_t>(b)].slot = b;
              warm_d[static_cast<size_t>(b)].tokens = deltas[static_cast<size_t>(b)];
            }
            std::vector<kps::keel::dory2::DoryTelemetryResult> wt;
            if (!engine.score_batch_prompts(warm_d, loops, wt, err)) {
              mm_probe.shutdown();
              engine.shutdown();
              return 1;
            }
            const auto r0 = std::chrono::steady_clock::now();
            for (int32_t b = 0; b < B; ++b) {
              int32_t rpos = 0;
              if (!engine.rewind_slot(b, "__bench_c_pfx_" + std::to_string(b), rpos, err)) {
                mm_probe.shutdown();
                engine.shutdown();
                return 1;
              }
            }
            rewind_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
          }
        }
        std::vector<kps::keel::dory2::BatchPromptItem> delta_items(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) {
          delta_items[static_cast<size_t>(b)].slot = b;
          delta_items[static_cast<size_t>(b)].tokens = deltas[static_cast<size_t>(b)];
          delta_items[static_cast<size_t>(b)].option_token_ids = opt_ids;
        }
        std::vector<kps::keel::dory2::DoryTelemetryResult> delta_tel;
        const auto d0 = std::chrono::steady_clock::now();
        if (!engine.score_batch_prompts(delta_items, loops, delta_tel, err)) {
          mm_probe.shutdown();
          engine.shutdown();
          return 1;
        }
        const double batch_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
        const double batch_ms = batch_sec * 1000.0;
        const double total_ms = rewind_ms + batch_ms;
        const int64_t total_delta = static_cast<int64_t>(B) * delta_len;
        std::printf(
            "DORY2_BENCH_BATCH_DECISION_DELTA backend=%s K=%d B=%d prefix_tokens=%d delta_tokens=%d "
            "total_delta_tokens=%lld rewind_ms=%.3f batch_ms=%.3f total_ms=%.3f "
            "ms_per_decision=%.3f decisions_per_sec=%.2f prefill_tps=%.2f\n",
            backend_label, loops, B, prefix_len, delta_len, static_cast<long long>(total_delta),
            rewind_ms, batch_ms, total_ms, total_ms / static_cast<double>(B),
            static_cast<double>(B) / std::max(1e-9, total_ms / 1000.0),
            static_cast<double>(total_delta) / std::max(1e-9, batch_sec));
      }

      // (3) Batched C=B Decode Throughput via forward_batch_1tok
      if constexpr (requires(Engine& e, std::span<const kps::keel::dory2::BatchTokenItem> ti,
                             int32_t k, std::vector<std::vector<float>>* ol, std::string& er) {
                      e.forward_batch_1tok(ti, k, ol, nullptr, er);
                    }) {
        std::vector<int32_t> cur_toks(static_cast<size_t>(B), 100);
        for (int32_t b = 0; b < B; ++b) cur_toks[static_cast<size_t>(b)] = deltas[static_cast<size_t>(b)].back();
        std::vector<kps::keel::dory2::BatchTokenItem> tok_items(static_cast<size_t>(B));
        std::vector<std::vector<float>> out_logits;
        const auto g0 = std::chrono::steady_clock::now();
        for (int32_t step = 0; step < decode_steps; ++step) {
          for (int32_t b = 0; b < B; ++b) {
            tok_items[static_cast<size_t>(b)].slot = b;
            tok_items[static_cast<size_t>(b)].token = cur_toks[static_cast<size_t>(b)];
          }
          if (!engine.forward_batch_1tok(tok_items, loops, &out_logits, nullptr, err)) {
            mm_probe.shutdown();
            engine.shutdown();
            return 1;
          }
          for (int32_t b = 0; b < B; ++b) {
            if (static_cast<size_t>(b) < out_logits.size() && !out_logits[static_cast<size_t>(b)].empty()) {
              cur_toks[static_cast<size_t>(b)] =
                  kps::keel::dory2::lm_head_argmax(out_logits[static_cast<size_t>(b)]);
            }
          }
        }
        const double dec_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        const int64_t total_dec = static_cast<int64_t>(B) * decode_steps;
        std::printf(
            "DORY2_BENCH_BATCH_DECODE backend=%s K=%d B=%d steps=%d total_tokens=%lld "
            "decode_sec=%.4f agg_tps=%.2f per_slot_tps=%.2f\n",
            backend_label, loops, B, decode_steps, static_cast<long long>(total_dec), dec_sec,
            static_cast<double>(total_dec) / std::max(1e-9, dec_sec),
            static_cast<double>(decode_steps) / std::max(1e-9, dec_sec));
      }
      std::fflush(stdout);
    }
  }

  mm_probe.shutdown();
  engine.shutdown();

  if (opts.serve) {
    CliOptions serve_only = opts;
    serve_only.parity_check = false;
    serve_only.bench = false;
    serve_only.bench_batch = 0;
    serve_only.dump_logits_path.clear();
    serve_only.eval_kld_path.clear();
    serve_only.collect_hessians_dir.clear();
    return run_with_engine<Engine>(serve_only);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_dory2_serve")) return 0;

  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_dory2_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }

  // Resolve requested backend without touching libcuda.so.1 / libze_loader.so.1 on CPU or AQL builds.
#if defined(ANNUL_HAS_CATALYST_AQL)
  constexpr bool kHasAql = true;
#else
  constexpr bool kHasAql = false;
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA)
  constexpr bool kHasCuda = true;
#else
  constexpr bool kHasCuda = false;
#endif
#if defined(ANNUL_HAS_CATALYST_ZE)
  constexpr bool kHasZe = true;
#else
  constexpr bool kHasZe = false;
#endif
#if defined(ANNUL_HAS_CATALYST_METAL)
  constexpr bool kHasMetal = true;
#else
  constexpr bool kHasMetal = false;
#endif

  RequestedDevice resolved = opts.device;
  if (resolved == RequestedDevice::Auto) {
    if (kHasMetal && !kHasAql && !kHasCuda && !kHasZe) {
      resolved = RequestedDevice::Metal;
    } else if (kHasZe && !kHasAql && !kHasCuda) {
      resolved = RequestedDevice::Ze;
    } else if (kHasAql && !kHasCuda && !kHasZe) {
      resolved = RequestedDevice::Aql;
    } else if (kHasCuda && !kHasAql && !kHasZe) {
      resolved = RequestedDevice::Cuda;
    } else if (kHasMetal && !opts.srv.eng.metal_src_path.empty()) {
      resolved = RequestedDevice::Metal;
    } else if (kHasZe && !opts.srv.eng.zebin_path.empty()) {
      resolved = RequestedDevice::Ze;
    } else if (kHasCuda && !opts.srv.eng.cubin_path.empty() && opts.srv.eng.hsaco_path.empty()) {
      resolved = RequestedDevice::Cuda;
    } else if (kHasMetal) {
      resolved = RequestedDevice::Metal;
    } else if (kHasAql) {
      resolved = RequestedDevice::Aql;
    } else if (kHasCuda) {
      resolved = RequestedDevice::Cuda;
    } else {
      resolved = RequestedDevice::Cpu;
    }
  }

  if (resolved == RequestedDevice::Aql) {
    if constexpr (kHasAql) {
      return run_with_engine<kps::keel::dory2::Dory2AqlEngine>(opts);
    } else {
      std::cerr << "annul_dory2_serve: --device aql requested, but ANNUL_HAS_CATALYST_AQL is disabled\n";
      return 2;
    }
  }
  if (resolved == RequestedDevice::Cuda) {
    if constexpr (kHasCuda) {
      return run_with_engine<kps::keel::dory2::Dory2CudaEngine>(opts);
    } else {
      std::cerr << "annul_dory2_serve: --device cuda requested, but ANNUL_HAS_CATALYST_CUDA is disabled\n";
      return 2;
    }
  }
  if (resolved == RequestedDevice::Ze) {
#if defined(ANNUL_HAS_CATALYST_ZE)
    return run_with_engine<kps::keel::dory2::Dory2ZeEngine>(opts);
#else
    std::cerr << "annul_dory2_serve: --device ze requested, but ANNUL_HAS_CATALYST_ZE is disabled\n";
    return 2;
#endif
  }
  if (resolved == RequestedDevice::Metal) {
#if defined(ANNUL_HAS_CATALYST_METAL)
    return run_with_engine<kps::keel::dory2::Dory2MetalEngine>(opts);
#else
    std::cerr << "annul_dory2_serve: --device metal requested, but ANNUL_HAS_CATALYST_METAL is disabled\n";
    return 2;
#endif
  }
  return run_with_engine<kps::keel::dory2::Dory2CpuEngine>(opts);
}
