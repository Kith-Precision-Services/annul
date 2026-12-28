// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Unified Multimodal Gemma-4 / Kith Nano Serving Binary.
// Serves /v1/decide, /v1/advise, /v1/chat/completions, /health, /props, /slots,
// /v1/models, /tokenize, and /cache/reclaim over HttpEdge across Apple Metal,
// AMD RDNA4 Vulkan, NVIDIA CUDA, and Intel/arm64 CPU.

#include "kps/serve/http_edge.hpp"
#include "kps/serve/nano_mm_server.hpp"

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_signal_stop{false};

void handle_shutdown_signal(int) noexcept {
  g_signal_stop.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_u64(std::string_view s, uint64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoull(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_f64(std::string_view s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtod(tmp.c_str(), &end);
  return end != nullptr && *end == '\0' && std::isfinite(out);
}

struct CliOptions {
  kps::serve::nano_mm::NanoMmServerConfig srv;
  std::string host{"127.0.0.1"};
  uint16_t port{8140};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <path-to-safetensors-or-gguf-dir> [options]\n"
      << "Options:\n"
      << "  --model, --bundle <path>       Path to Gemma-4 / Nano v3 Safetensors dir or GGUF\n"
      << "  --host <ip>                    IPv4 listen address (default: 127.0.0.1)\n"
      << "  --port <port>                  TCP listen port (default: 8140)\n"
      << "  --device <cpu|metal|vulkan|cuda|auto>\n"
      << "                                 Compute backend (default: auto)\n"
      << "  --device-ordinal <N>           GPU device ordinal (default: 0)\n"
      << "  --weight-dtype <q8_0|bf16>     Linear weight residency (default: bf16)\n"
      << "  --kv-quant <fp16|tq8|tq4>      KV cache storage format (default: fp16)\n"
      << "  --loop-passes <N>              Default T=1 upper-layer loop passes 1..6 (default: 1)\n"
      << "  --choice-perms <N>             Cyclic option-permutation readout 0..10 (0=auto, 1=off; default: 1)\n"
      << "  --sandwich-ask <off|auto|on>   Prepend QUESTION before long state/media (auto: >900 chars or media; default: off)\n"
      << "  --audio-event-sidecar <off|on> Optional AST audio-event tagger sidecar (default: off)\n"
      << "  --audio-event-model <dir>      AST safetensors model directory (required when sidecar is on)\n"
      << "  --max-body-bytes <N>           Max HTTP body size in bytes (default: 33554432)\n"
      << "  --slots <N>                    Concurrent KV slots 1..64 (default: 4)\n"
      << "  --media-threads <N>            Host threads all pictures and sounds share (default: up to 16)\n"
      << "  --media-lanes <N>              Callers whose picture or sound is read at once (default: 4)\n"
      << "  --ctx <N>                      Max context tokens per slot (default: 4096)\n"
      << "  --elastic-global-kv            Grow full-attention KV per occupied slot (default: on)\n"
      << "  --no-elastic-global-kv         Eagerly allocate full-attention KV for all slots up front\n"
      << "  --prefill-chunk <N>            Prefill subchunk rows 1..4096 (default: 1024 on CUDA, 512 on Vulkan, 64 otherwise)\n"
      << "  --pass-words <N>               Most words one GPU pass carries for callers that wait together,\n"
      << "                                 on two-way models; 0 = one prompt per pass (default: 4096)\n"
      << "  --alias <name>                 Served model ID alias (default: kith-nano-v3)\n"
      << "  --model-version <text>         Version of the served bundle, shown in /health (default: none)\n"
      << "  --serve-id <id>                Serve instance ID (default: annul-nano-serve)\n"
      << "  --assets-dir <dir>             Optional directory for triggers.json/route_profile.json\n"
      << "  --route-profile <path>         Path to route_profile.json substrate\n"
      << "  --route-profile-variant <name> House/variant override in route_profile.json\n"
      << "  --route-path <profile|direct>  Route-model evaluation path (default: profile)\n"
      << "  --route-substitutes <spec>     Route substitute policy (auto|off|house:<name>|csv)\n"
      << "  --no-route-substitutes         Disable route_profile.json post-pick substitutes\n"
      << "  --triggers <path>              Path to triggers.json substrate (outage/calm/journal)\n"
      << "  --score-trim-tilt <f64>        Optional score rubric tilt (default: bundle config)\n"
      << "  --abstain-threshold <f64>      Optional choice abstain threshold in [0.0, 1.0]\n"
      << "  --think-tokens <N>             System-1.5 short-thought budget 0..128 (default: 0, fast path only)\n"
      << "  --think-margin <f64>           Skip thinking when top1-top2 >= margin, in [0.0, 1.0] (default: 0.0)\n"
      << "  --think-logpool-w <f64>        Log-pool weight in [0.0, 1.0] on S1.5 readout vs T=1/TTT (default: 0.0, off)\n"
      << "  --think-calc                   Enable deterministic S1.5 [[expr]] micro-evaluator injection (default: off)\n"
      << "  --think-chains <N>             KV-forked S1.5 self-consistency chains 1..8 (default: 1, bit-exact v11)\n"
      << "  --think-temp <f64>             Sampling temperature in [0.0, 2.0] for stochastic S1.5 chains (default: 0.55)\n"
      << "  --compare-facts                Append deterministic [COMPARE] numeric-comparison facts to state\n"
      << "  --compare-facts-tail           Append deterministic [COMPARE] facts after Options: / before Answer:\n"
      << "  --choice-rev-margin <f64>      Run reversed-option T=1 pass & average logits when top1-top2 < margin (default: 0.0)\n"
      << "  --duel-top2-margin <f64>       Symmetric AB+BA pruned top-2 duel when K>=3 and top1-top2 < margin, in [0.0, 1.0] (default: 0.0)\n"
      << "  --fewshot-debias-gamma <f64>   Subtract gamma * log_softmax(z_prior) on few-shot prompts (default: 0.0)\n"
      << "  --fewshot-zs-fuse <f64>        Blend weight in [0.0, 1.0] on de-diluted zero-shot TTT branch (default: 0.0)\n"
      << "  --fewshot-ttt-lam <f64>        Convex support bias L2 regularization >= 0.0 (default: 0.0, off)\n"
      << "  --fewshot-ttt-ridge <f64>      Weight >= 0.0 on Kernel Ridge Prototype s_ridge (default: 0.0)\n"
      << "  --fewshot-ttt-alpha <f64>      Scale >= 0.0 on convex support bias b* (default: 1.0)\n"
      << "  --fewshot-ttt-ridge-l14        Concatenate pre-collapse L14 mean hidden state with L34 in Kernel Ridge\n"
      << "  --fewshot-ttt-sym              Symmetric 2-perm (fwd+rev) TTT-Support evaluation (default: off)\n"
      << "  --no-fewshot-ttt-sym           Disable symmetric 2-perm TTT-Support evaluation (single shift=0 pass)\n"
      << "  --fewshot-ttt-loocv            Closed-form Golub-Heath-Wahba LOOCV TTT gating + L34_perp + adaptive beta_fuse (default: off)\n"
      << "  --no-fewshot-ttt-loocv         Disable LOOCV TTT gating (annul_v18b parity)\n"
      << "  --rubric-verify-w <f64>        Blend weight in [0.0, 1.0] on State-Last K-tail binary rubric verifier (default: 0.0, off)\n"
      << "  --rubric-verify-margin <f64>   Run rubric verifier when top1-top2 < margin, in [0.0, 1.0] (default: 1.0)\n"
      << "  --hoist-letters                Bind letter prefixes (A) <key>) & option-order sort on hoisted few-shot examples (default: off)\n"
      << "  --no-hoist-letters             Keep canonical unlettered hoisted few-shot examples (annul_v17 parity)\n"
      << "  --cubin <path>                 Catalyst-CUDA .cubin module path (required with --device cuda)\n"
      << "  --require-auth-scope           Enforce HMAC scope auth before prefix-cache lookup\n"
      << "  --scope-hmac-key <hex_or_env>  HMAC key (hex, env:VAR, or env var name; fallback ANNUL_SCOPE_HMAC_KEY)\n"
      << "  -h, --help                     Show this help message\n";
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
    } else if (arg == "--model" || arg == "--bundle") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.model_path = std::string(v);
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
    } else if (arg == "--device") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv == "auto") opts.srv.device = kps::serve::nano_mm::RequestedDevice::Auto;
      else if (lv == "cpu") opts.srv.device = kps::serve::nano_mm::RequestedDevice::Cpu;
      else if (lv == "metal") opts.srv.device = kps::serve::nano_mm::RequestedDevice::Metal;
      else if (lv == "vulkan" || lv == "vk") {
        opts.srv.device = kps::serve::nano_mm::RequestedDevice::Vulkan;
      } else if (lv == "cuda") {
        opts.srv.device = kps::serve::nano_mm::RequestedDevice::Cuda;
      } else {
        err = "invalid --device (expected cpu|metal|vulkan|cuda|auto): " + std::string(v);
        return false;
      }
    } else if (arg == "--device-ordinal") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 64) {
        err = "invalid --device-ordinal: " + std::string(v);
        return false;
      }
      opts.srv.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--weight-dtype") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv == "q8_0" || lv == "q8") {
        opts.srv.vram_profile = kps::keel::gemma4::Gemma4VramProfile::ProfileB_HybridQ8;
      } else if (lv == "bf16" || lv == "f16") {
        opts.srv.vram_profile = kps::keel::gemma4::Gemma4VramProfile::ProfileA_Bf16;
      } else {
        err = "invalid --weight-dtype (expected q8_0|bf16): " + std::string(v);
        return false;
      }
    } else if (arg == "--kv-quant") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv == "fp16" || lv == "f16") {
        opts.srv.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
      } else if (lv == "tq8") {
        opts.srv.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ8;
      } else if (lv == "tq4") {
        opts.srv.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
      } else {
        err = "invalid --kv-quant (expected fp16|tq8|tq4): " + std::string(v);
        return false;
      }
    } else if (arg == "--loop-passes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 6) {
        err = "invalid --loop-passes (expected 1..6): " + std::string(v);
        return false;
      }
      opts.srv.default_loop_passes = static_cast<int32_t>(n);
      opts.srv.loop_passes_explicit = true;
    } else if (arg == "--choice-perms") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 10) {
        err = "invalid --choice-perms (expected 0..10; 0=auto, 1=off): " + std::string(v);
        return false;
      }
      opts.srv.choice_perms = static_cast<int32_t>(n);
    } else if (arg == "--sandwich-ask") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv == "off") {
        opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::Off;
      } else if (lv == "auto") {
        opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::Auto;
      } else if (lv == "on") {
        opts.srv.sandwich_ask = kps::serve::nano_mm::SandwichAskMode::On;
      } else {
        err = "invalid --sandwich-ask (expected off|auto|on): " + std::string(v);
        return false;
      }
    } else if (arg == "--audio-event-sidecar") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv == "off") {
        opts.srv.audio_event_sidecar = false;
      } else if (lv == "on") {
        opts.srv.audio_event_sidecar = true;
      } else {
        err = "invalid --audio-event-sidecar (expected off|on): " + std::string(v);
        return false;
      }
    } else if (arg == "--audio-event-model") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.audio_event_model_path = std::string(v);
    } else if (arg == "--max-body-bytes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      uint64_t n = 0;
      if (!parse_u64(v, n) || n < 1024ull) {
        err = "invalid --max-body-bytes: " + std::string(v);
        return false;
      }
      opts.srv.max_body_bytes = n;
    } else if (arg == "--slots") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 64) {
        err = "invalid --slots (expected 1..64): " + std::string(v);
        return false;
      }
      opts.srv.max_slots = static_cast<int32_t>(n);
    } else if (arg == "--media-threads") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 256) {
        err = "invalid --media-threads (expected 1..256): " + std::string(v);
        return false;
      }
      opts.srv.media_threads = static_cast<int32_t>(n);
    } else if (arg == "--media-lanes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 64) {
        err = "invalid --media-lanes (expected 1..64): " + std::string(v);
        return false;
      }
      opts.srv.media_lanes = static_cast<int32_t>(n);
    } else if (arg == "--ctx") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 64 || n > 131072) {
        err = "invalid --ctx (expected 64..131072): " + std::string(v);
        return false;
      }
      opts.srv.max_ctx = static_cast<int32_t>(n);
    } else if (arg == "--elastic-global-kv") {
      opts.srv.elastic_global_kv = true;
    } else if (arg == "--no-elastic-global-kv") {
      opts.srv.elastic_global_kv = false;
    } else if (arg == "--prefill-chunk") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 4096) {
        err = "invalid --prefill-chunk (expected 1..4096): " + std::string(v);
        return false;
      }
      opts.srv.prefill_chunk = static_cast<int32_t>(n);
      opts.srv.prefill_chunk_explicit = true;
    } else if (arg == "--model-version") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.model_version = std::string(v);
    } else if (arg == "--pass-words") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 65536) {
        err = "invalid --pass-words (expected 0..65536): " + std::string(v);
        return false;
      }
      opts.srv.pass_words = static_cast<int32_t>(n);
    } else if (arg == "--alias") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.model_alias = std::string(v);
    } else if (arg == "--serve-id") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.serve_id = std::string(v);
    } else if (arg == "--assets-dir") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.assets_dir = std::string(v);
    } else if (arg == "--route-profile") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.route_profile_path = std::string(v);
    } else if (arg == "--route-profile-variant") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.route_profile_variant = std::string(v);
    } else if (arg == "--route-path") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      const std::string lv = kps::serve::nano_mm::ascii_lower(v);
      if (lv != "profile" && lv != "direct") {
        err = "invalid --route-path (expected profile|direct): " + std::string(v);
        return false;
      }
      opts.srv.route_path = lv;
    } else if (arg == "--route-substitutes") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.route_substitutes = std::string(v);
    } else if (arg == "--no-route-substitutes") {
      opts.srv.route_substitutes = "off";
    } else if (arg == "--triggers") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.triggers_path = std::string(v);
    } else if (arg == "--score-trim-tilt") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < -10.0 || d > 10.0) {
        err = "invalid --score-trim-tilt (expected finite float in [-10, 10]): " + std::string(v);
        return false;
      }
      opts.srv.score_trim_tilt = d;
    } else if (arg == "--abstain-threshold") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --abstain-threshold (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.abstain_threshold = d;
    } else if (arg == "--cubin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      opts.srv.cubin_path = std::string(v);
    } else if (arg == "--think-tokens") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 0 || n > 128) {
        err = "invalid --think-tokens (expected 0..128): " + std::string(v);
        return false;
      }
      opts.srv.default_think_tokens = static_cast<int32_t>(n);
    } else if (arg == "--think-margin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --think-margin (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.default_think_margin = d;
    } else if (arg == "--think-logpool-w") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --think-logpool-w (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.default_think_logpool_w = d;
    } else if (arg == "--think-calc") {
      opts.srv.default_think_calc = true;
    } else if (arg == "--think-chains") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      int64_t n = 0;
      if (!parse_i64(v, n) || n < 1 || n > 8) {
        err = "invalid --think-chains (expected 1..8): " + std::string(v);
        return false;
      }
      opts.srv.default_think_chains = static_cast<int32_t>(n);
    } else if (arg == "--think-temp") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 2.0) {
        err = "invalid --think-temp (expected float in [0.0, 2.0]): " + std::string(v);
        return false;
      }
      opts.srv.default_think_temp = d;
    } else if (arg == "--compare-facts") {
      opts.srv.compare_facts = true;
    } else if (arg == "--compare-facts-tail") {
      opts.srv.compare_facts_tail = true;
    } else if (arg == "--choice-rev-margin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --choice-rev-margin (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.choice_rev_margin = d;
    } else if (arg == "--duel-top2-margin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --duel-top2-margin (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.duel_top2_margin = d;
    } else if (arg == "--fewshot-debias-gamma") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 2.0) {
        err = "invalid --fewshot-debias-gamma (expected float in [0.0, 2.0]): " + std::string(v);
        return false;
      }
      opts.srv.fewshot_debias_gamma = d;
    } else if (arg == "--fewshot-zs-fuse") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --fewshot-zs-fuse (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.fewshot_zs_fuse = d;
    } else if (arg == "--fewshot-ttt-lam") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0) {
        err = "invalid --fewshot-ttt-lam (expected finite float >= 0.0): " + std::string(v);
        return false;
      }
      opts.srv.fewshot_ttt_lam = d;
    } else if (arg == "--fewshot-ttt-ridge") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0) {
        err = "invalid --fewshot-ttt-ridge (expected finite float >= 0.0): " + std::string(v);
        return false;
      }
      opts.srv.fewshot_ttt_ridge = d;
    } else if (arg == "--fewshot-ttt-alpha") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0) {
        err = "invalid --fewshot-ttt-alpha (expected finite float >= 0.0): " + std::string(v);
        return false;
      }
      opts.srv.fewshot_ttt_alpha = d;
    } else if (arg == "--fewshot-ttt-ridge-l14") {
      opts.srv.fewshot_ttt_ridge_l14 = true;
    } else if (arg == "--fewshot-ttt-sym") {
      opts.srv.fewshot_ttt_sym = true;
    } else if (arg == "--no-fewshot-ttt-sym") {
      opts.srv.fewshot_ttt_sym = false;
    } else if (arg == "--fewshot-ttt-loocv") {
      opts.srv.fewshot_ttt_loocv = true;
    } else if (arg == "--no-fewshot-ttt-loocv") {
      opts.srv.fewshot_ttt_loocv = false;
    } else if (arg == "--rubric-verify-w") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --rubric-verify-w (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.rubric_verify_w = d;
    } else if (arg == "--rubric-verify-margin") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      double d = 0.0;
      if (!parse_f64(v, d) || d < 0.0 || d > 1.0) {
        err = "invalid --rubric-verify-margin (expected float in [0.0, 1.0]): " + std::string(v);
        return false;
      }
      opts.srv.rubric_verify_margin = d;
    } else if (arg == "--hoist-letters") {
      opts.srv.hoist_letters = true;
    } else if (arg == "--no-hoist-letters") {
      opts.srv.hoist_letters = false;
    } else if (arg == "--require-auth-scope") {
      opts.srv.require_authenticated_scope = true;
    } else if (arg == "--scope-hmac-key") {
      const auto v = need_val(arg);
      if (!err.empty()) return false;
      if (!kps::serve::nano_mm::parse_scope_hmac_key_spec(v, opts.srv.scope_hmac_key, err)) {
        return false;
      }
    } else {
      err = "unknown argument: " + std::string(arg);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(__GLIBC__)
  // Freed blocks of 1 MB and more go back to the system. Left alone, glibc raises that limit to the
  // largest block it has seen freed, and keeps gigabytes of old prompts' inputs in its arenas.
  mallopt(M_MMAP_THRESHOLD, 1 << 20);
#endif
  if (!kps::keel::host_simd_supported()) {
    std::cerr << "annul_nano_serve: built for " << kps::keel::kHostSimd
              << ", which this processor does not have; build it on this machine\n";
    return 1;
  }
  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_nano_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.srv.model_path.empty()) {
    std::cerr << "annul_nano_serve: --model <path> is required\n";
    print_usage(argv[0]);
    return 2;
  }

  if (opts.srv.scope_hmac_key.empty()) {
    if (const char* env_k = std::getenv("ANNUL_SCOPE_HMAC_KEY"); env_k && *env_k != '\0') {
      if (!kps::serve::nano_mm::parse_scope_hmac_key_spec(
              env_k, opts.srv.scope_hmac_key, err)) {
        std::cerr << "annul_nano_serve: " << err << "\n";
        return 2;
      }
    }
  }

  opts.srv.bind_host = opts.host;
  kps::serve::nano_mm::NanoMmServer server(opts.srv);
  std::cerr << "annul_nano_serve: loading Gemma-4 model from " << opts.srv.model_path << "...\n";
  if (!server.init(err)) {
    std::cerr << "annul_nano_serve: init failed: " << err << "\n";
    return 1;
  }

  kps::serve::HttpEdgeConfig edge_cfg;
  edge_cfg.host = opts.host;
  edge_cfg.port = opts.port;
  edge_cfg.workers = static_cast<uint64_t>(std::max<int32_t>(8, opts.srv.max_slots * 2));
  edge_cfg.max_body_bytes = opts.srv.max_body_bytes;
  edge_cfg.backlog = 64;
  edge_cfg.read_timeout_ms = 60000;
  edge_cfg.keep_alive_idle_ms = 30000;

  kps::serve::HttpEdge edge(edge_cfg);
  server.bind_http_edge(edge);

  if (!edge.start(&err)) {
    std::cerr << "annul_nano_serve: HttpEdge bind failed: " << err << "\n";
    server.shutdown();
    return 1;
  }

  g_active_edge.store(&edge, std::memory_order_release);
  std::signal(SIGINT, handle_shutdown_signal);
  std::signal(SIGTERM, handle_shutdown_signal);

  std::cerr << "annul_nano_serve: listening on http://" << opts.host << ":" << edge.bound_port()
            << " health=" << server.health_json() << "\n";

  edge.serve_forever();

  g_active_edge.store(nullptr, std::memory_order_release);
  server.shutdown();
  std::cerr << "annul_nano_serve: shutdown complete.\n";
  return 0;
}
