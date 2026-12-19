// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Muse Glimmer 1.5 CLI, Benchmark & OpenAI HTTP Server.
// Supports Catalyst-AQL (AMD direct /dev/kfd), Catalyst-CUDA (NVIDIA direct libcuda.so.1),
// Catalyst-Metal (Apple Silicon MSL 3.1), DFlash-2 speculative decoding, real incremental
// SSE streaming, tool calling, elastic demand-backed 1M-context KV bands, and SWA-safe prefix reuse.

#include "kps/keel/muse_glimmer_engine.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/native_json_wire.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<kps::serve::HttpEdge*> g_active_edge{nullptr};
std::atomic<bool> g_stop_requested{false};
std::atomic<uint64_t> g_completion_seq{1};

void on_signal(int) noexcept {
  g_stop_requested.store(true, std::memory_order_release);
  if (auto* edge = g_active_edge.load(std::memory_order_acquire)) {
    edge->stop();
  }
}

struct CliOptions {
  std::string model_dir;
  std::string assistant_dir;
  std::string pack_mxfp4_dir;
  int32_t dflash_draft{15};
  std::string hsaco_path;
  std::string host{"127.0.0.1"};
  uint16_t port{8146};
  std::string alias{"muse-glimmer-1.5"};
  int32_t ctx{131072};
  int32_t max_batch{512};
  int32_t slots{4};
  int32_t slot_idle_ttl_s{1800};
  int32_t swa_ring_cap{0};
  int32_t device_ordinal{0};
  bool elastic_kv{true};
  kps::keel::MuseWeightMode weight_mode{kps::keel::MuseWeightMode::Mxfp4};
  std::string prompt;
  std::string reasoning_effort{"low"};
  int32_t max_tokens{8192};
  bool bench{false};
  bool serve{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <Muse-Glimmer-1.5-30B-dir> [options]\n"
      << "Options:\n"
      << "  --model <dir>          Directory with config.json, tokenizer.json, and Safetensors\n"
      << "  --assistant <dir>      Optional DFlash-2 assistant directory for speculative decoding\n"
      << "  --pack-mxfp4 <dir>     Pack BF16 Safetensors offline on CPU into ~16.4 GiB .amuse cache\n"
      << "  --dflash-draft <N>     DFlash-2 draft tokens per step (1..15, default: 15)\n"
      << "  --hsaco <path>         Path to Catalyst-AQL .hsaco, Catalyst-CUDA .cubin, or Metal .metallib/dir\n"
      << "  --cubin <path>         Alias for --hsaco (Catalyst-CUDA .cubin module)\n"
      << "  --metallib <path>      Alias for --hsaco (Catalyst-Metal .metallib or shader directory)\n"
      << "  --weights <mxfp4|bf16> Weight packing mode (default: mxfp4)\n"
      << "  --ctx <N>              Max context length per slot (default: 131072, up to 1048576)\n"
      << "  --max-batch <N>        Max prefill chunk rows (default: 512)\n"
      << "  --slots <N>            Concurrent elastic KV slots (1..64, default: 4)\n"
      << "  --slot-idle-ttl-s <S>  Idle slot reclaim TTL in seconds (default: 1800)\n"
      << "  --swa-ring-cap <N>     SWA KV ring capacity per slot (0 = auto 4096)\n"
      << "  --elastic-kv           Demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-kv        Eagerly allocate full --ctx KV upfront\n"
      << "  --device <ordinal>     GPU device ordinal (default: 0)\n"
      << "  --prompt <text>        Run greedy generation on prompt text\n"
      << "  --reasoning-effort <l> low|medium|high|xhigh (default: low)\n"
      << "  --max-tokens <N>       Default max completion tokens (default: 8192)\n"
      << "  --bench                Run pp128/pp512/pp2048 + tg64 + batched B=2/4/8 benchmark\n"
      << "  --serve                Start OpenAI-compatible HTTP server\n"
      << "  --host <ip>            Server listen IP (default: 127.0.0.1)\n"
      << "  --port <port>          Server listen port (default: 8146)\n"
      << "  --alias <name>         Served model id (default: muse-glimmer-1.5)\n"
      << "  -h, --help             Show this message\n";
}

bool parse_i64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtoll(tmp.c_str(), &end, 10);
  return end != nullptr && *end == '\0';
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto need_val = [&](std::string_view flag) -> std::string_view {
      if (i + 1 >= argc) { err = "missing value for " + std::string(flag); return {}; }
      return std::string_view(argv[++i]);
    };
    if (arg == "-h" || arg == "--help") { opts.show_help = true; return true; }
    else if (arg == "--model") opts.model_dir = std::string(need_val(arg));
    else if (arg == "--assistant") opts.assistant_dir = std::string(need_val(arg));
    else if (arg == "--pack-mxfp4") opts.pack_mxfp4_dir = std::string(need_val(arg));
    else if (arg == "--dflash-draft") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 15) { err = "invalid --dflash-draft"; return false; }
      opts.dflash_draft = static_cast<int32_t>(n);
    }
    else if (arg == "--hsaco" || arg == "--cubin" || arg == "--metallib") opts.hsaco_path = std::string(need_val(arg));
    else if (arg == "--host") opts.host = std::string(need_val(arg));
    else if (arg == "--alias") opts.alias = std::string(need_val(arg));
    else if (arg == "--prompt") opts.prompt = std::string(need_val(arg));
    else if (arg == "--reasoning-effort") opts.reasoning_effort = std::string(need_val(arg));
    else if (arg == "--weights") {
      auto v = need_val(arg);
      if (v == "mxfp4") opts.weight_mode = kps::keel::MuseWeightMode::Mxfp4;
      else if (v == "bf16") opts.weight_mode = kps::keel::MuseWeightMode::Bf16;
      else { err = "invalid --weights (expected mxfp4 or bf16)"; return false; }
    } else if (arg == "--port") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(n);
    } else if (arg == "--ctx") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 64 || n > 1048576) { err = "invalid --ctx"; return false; }
      opts.ctx = static_cast<int32_t>(n);
    } else if (arg == "--max-batch") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 4096) { err = "invalid --max-batch"; return false; }
      opts.max_batch = static_cast<int32_t>(n);
    } else if (arg == "--slots") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 64) { err = "invalid --slots (1..64)"; return false; }
      opts.slots = static_cast<int32_t>(n);
    } else if (arg == "--slot-idle-ttl-s") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --slot-idle-ttl-s"; return false; }
      opts.slot_idle_ttl_s = static_cast<int32_t>(n);
    } else if (arg == "--swa-ring-cap") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0 || n > 65536) { err = "invalid --swa-ring-cap"; return false; }
      opts.swa_ring_cap = static_cast<int32_t>(n);
    } else if (arg == "--device") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --device"; return false; }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--max-tokens") {
      int64_t n = 0; if (!parse_i64(need_val(arg), n) || n < 1 || n > 131072) { err = "invalid --max-tokens"; return false; }
      opts.max_tokens = static_cast<int32_t>(n);
    } else if (arg == "--elastic-kv") opts.elastic_kv = true;
    else if (arg == "--no-elastic-kv") opts.elastic_kv = false;
    else if (arg == "--bench") opts.bench = true;
    else if (arg == "--serve") opts.serve = true;
    else { err = "unknown argument: " + std::string(arg); return false; }
    if (!err.empty()) return false;
  }
  if (opts.model_dir.empty()) { err = "--model is required"; return false; }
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
        } else out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

int32_t effort_to_strength(std::string_view effort, bool& ok) {
  ok = true;
  if (effort == "low") return 8;
  if (effort == "medium") return 32;
  if (effort == "high") return 256;
  if (effort == "xhigh") return 512;
  ok = false;
  return 8;
}

// Makers' card defaults for Muse Glimmer 1.5: temperature=1.0, top_p=0.95, top_k=64.
struct SamplingConfig {
  double temperature = 1.0;
  double top_p = 0.95;
  double min_p = 0.0;
  int32_t top_k = 64;
  uint64_t seed = 0u;
  bool seeded = false;
};

int32_t sample_logits_span(
    std::span<const float> logits,
    const SamplingConfig& cfg,
    std::mt19937_64& rng) {
  const int32_t V = static_cast<int32_t>(logits.size());
  if (V <= 0) return 0;
  if (cfg.temperature <= 1e-6) {
    int32_t best = 0;
    for (int32_t i = 1; i < V; ++i) {
      if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    }
    return best;
  }
  float max_l = -1e30f;
  for (float v : logits) max_l = std::max(max_l, v);
  const float inv_t = static_cast<float>(1.0 / cfg.temperature);
  std::vector<std::pair<float, int32_t>> probs;
  probs.reserve(256);
  double sum = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    const float z = (logits[static_cast<size_t>(i)] - max_l) * inv_t;
    if (z > -20.0f) {
      const float p = std::exp(z);
      probs.emplace_back(p, i);
      sum += p;
    }
  }
  if (probs.empty() || sum <= 0.0) return 0;
  std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });
  size_t keep = probs.size();
  if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < keep) {
    keep = static_cast<size_t>(cfg.top_k);
  }
  if (cfg.min_p > 0.0 && keep > 1) {
    const float thresh = static_cast<float>(cfg.min_p) * probs[0].first;
    size_t mp_keep = 1;
    while (mp_keep < keep && probs[mp_keep].first >= thresh) ++mp_keep;
    keep = mp_keep;
  }
  if (cfg.top_p > 0.0 && cfg.top_p < 1.0 && keep > 1) {
    double ktot = 0.0;
    for (size_t i = 0; i < keep; ++i) ktot += probs[i].first;
    double cum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      cum += probs[i].first / std::max(1e-30, ktot);
      if (cum >= cfg.top_p) { keep = i + 1; break; }
    }
  }
  double ksum = 0.0;
  for (size_t i = 0; i < keep; ++i) ksum += probs[i].first;
  std::uniform_real_distribution<double> u(0.0, ksum);
  double r = u(rng);
  for (size_t i = 0; i < keep; ++i) {
    r -= probs[i].first;
    if (r <= 0.0) return probs[i].second;
  }
  return probs[keep - 1].second;
}

uint64_t make_unseeded_rng_seed() {
  static std::atomic<uint64_t> seq{1};
  uint64_t x = static_cast<uint64_t>(std::random_device{}());
  x ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  x ^= seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull;
  // SplitMix64 finalizer so simultaneous unseeded callers get independent streams.
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Parse Muse Glimmer 1.5 recipient channel output:
//   to=self<|message|>...<|eom|>
//   to=user<|message|>...<|eot|>
//   to=<tool_name><|message|>{...}<|eom|>/<|eot|>
struct MuseParsedOutput {
  std::string reasoning;
  std::string content;
  struct ToolCall { std::string name; std::string arguments; };
  std::vector<ToolCall> tool_calls;
};

// Convert Muse Glimmer's native <atem:function_calls> XML (or raw JSON/freeform text) into valid OpenAI JSON ToolCall list.
void append_muse_tool_calls(
    const std::string& recipient,
    const std::string& body,
    std::vector<MuseParsedOutput::ToolCall>& dst) {
  const size_t inv_first = body.find("<atem:invoke");
  if (inv_first == std::string::npos) {
    size_t first_non_ws = 0;
    while (first_non_ws < body.size() &&
           (body[first_non_ws] == ' ' || body[first_non_ws] == '\n' ||
            body[first_non_ws] == '\r' || body[first_non_ws] == '\t')) {
      ++first_non_ws;
    }
    if (first_non_ws < body.size() && body[first_non_ws] == '{') {
      dst.push_back({recipient, body.substr(first_non_ws)});
    } else {
      // Always emit valid JSON arguments (matches Nano for x-kith-freeform / bare-text tool calls).
      dst.push_back({recipient, "{\"input\":\"" + json_escape(body) + "\"}"});
    }
    return;
  }
  size_t pos = inv_first;
  while (pos != std::string::npos) {
    const size_t tag_end = body.find('>', pos);
    if (tag_end == std::string::npos) break;
    std::string fn_name = recipient;
    if (const size_t np = body.find("name=\"", pos); np != std::string::npos && np < tag_end) {
      const size_t nq = body.find('"', np + 6);
      if (nq != std::string::npos && nq < tag_end) fn_name = body.substr(np + 6, nq - (np + 6));
    }
    const size_t inv_close = body.find("</atem:invoke>", tag_end);
    const size_t block_end = (inv_close == std::string::npos) ? body.size() : inv_close;
    std::ostringstream args;
    args << "{";
    bool first_p = true;
    size_t pp = body.find("<atem:parameter", tag_end);
    while (pp != std::string::npos && pp < block_end) {
      const size_t p_gt = body.find('>', pp);
      if (p_gt == std::string::npos || p_gt >= block_end) break;
      std::string pname;
      if (const size_t kp = body.find("name=\"", pp); kp != std::string::npos && kp < p_gt) {
        const size_t kq = body.find('"', kp + 6);
        if (kq != std::string::npos && kq < p_gt) pname = body.substr(kp + 6, kq - (kp + 6));
      }
      const size_t p_close = body.find("</atem:parameter>", p_gt);
      if (p_close == std::string::npos || p_close > block_end) break;
      const std::string pval = body.substr(p_gt + 1, p_close - (p_gt + 1));
      if (!pname.empty()) {
        if (!first_p) args << ",";
        first_p = false;
        args << "\"" << json_escape(pname) << "\":";
        // Preserve JSON primitives/objects/arrays verbatim; quote plain strings.
        const bool is_json_lit =
            !pval.empty() &&
            (pval.front() == '{' || pval.front() == '[' || pval == "true" || pval == "false" || pval == "null");
        if (is_json_lit) args << pval;
        else args << "\"" << json_escape(pval) << "\"";
      }
      pp = body.find("<atem:parameter", p_close + 17);
    }
    args << "}";
    dst.push_back({fn_name, args.str()});
    if (inv_close == std::string::npos) break;
    pos = body.find("<atem:invoke", inv_close + 14);
  }
}

MuseParsedOutput parse_muse_channels(const std::string& raw) {
  MuseParsedOutput out{};
  size_t pos = 0;
  while (pos < raw.size()) {
    while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\n' || raw[pos] == '\r')) ++pos;
    if (raw.compare(pos, 9, "<|start|>") == 0) pos += 9;
    if (raw.compare(pos, 9, "assistant") == 0) pos += 9;
    while (pos < raw.size() && raw[pos] == ' ') ++pos;

    std::string recipient = "user";
    if (raw.compare(pos, 3, "to=") == 0) {
      pos += 3;
      const size_t msg_tag = raw.find("<|message|>", pos);
      if (msg_tag == std::string::npos) {
        out.content += raw.substr(pos);
        break;
      }
      recipient = raw.substr(pos, msg_tag - pos);
      pos = msg_tag + 11;
    } else if (const size_t msg_tag = raw.find("<|message|>", pos);
               msg_tag != std::string::npos && msg_tag - pos < 64) {
      pos = msg_tag + 11;
    }

    size_t end_eom = raw.find("<|eom|>", pos);
    size_t end_eot = raw.find("<|eot|>", pos);
    size_t end_pos = std::min(end_eom, end_eot);
    std::string body = (end_pos == std::string::npos) ? raw.substr(pos) : raw.substr(pos, end_pos - pos);

    if (recipient == "self") {
      if (!out.reasoning.empty()) out.reasoning += "\n";
      out.reasoning += body;
    } else if (recipient == "user" || recipient == "commentary") {
      if (!out.content.empty() && !body.empty()) out.content += "\n";
      out.content += body;
    } else {
      append_muse_tool_calls(recipient, body, out.tool_calls);
    }

    if (end_pos == std::string::npos) break;
    pos = end_pos + 7;  // len("<|eom|>") == len("<|eot|>") == 7
  }
  return out;
}

// Incremental O(N) streaming parser for Muse Glimmer 1.5 channels.
// Emits live deltas for `reasoning` (to=self), `content` (to=user), and complete `tool_calls`.
class MuseStreamChannelParser {
 public:
  struct Delta {
    std::string reasoning;
    std::string content;
    std::vector<MuseParsedOutput::ToolCall> tool_calls;
  };

  Delta feed(std::string_view chunk) {
    Delta out{};
    buf_.append(chunk.data(), chunk.size());
    process(out, /*eof=*/false);
    return out;
  }

  Delta finish() {
    Delta out{};
    process(out, /*eof=*/true);
    return out;
  }

 private:
  enum class State { Header, Body };
  State state_ = State::Header;
  std::string recipient_ = "user";
  std::string buf_;
  std::string tool_acc_;

  void emit_body(std::string_view text, Delta& out) {
    if (text.empty()) return;
    if (recipient_ == "self") {
      out.reasoning.append(text.data(), text.size());
    } else if (recipient_ == "user" || recipient_ == "commentary") {
      out.content.append(text.data(), text.size());
    } else {
      tool_acc_.append(text.data(), text.size());
    }
  }

  void flush_tool(Delta& out) {
    if (recipient_ != "self" && recipient_ != "user" && recipient_ != "commentary") {
      append_muse_tool_calls(recipient_, tool_acc_, out.tool_calls);
      tool_acc_.clear();
    }
  }

  void process(Delta& out, bool eof) {
    while (!buf_.empty()) {
      if (state_ == State::Header) {
        size_t pos = 0;
        while (pos < buf_.size() && (buf_[pos] == ' ' || buf_[pos] == '\n' || buf_[pos] == '\r')) ++pos;
        if (pos > 0) buf_.erase(0, pos);
        if (buf_.empty()) break;
        if (buf_.compare(0, 9, "<|start|>") == 0) { buf_.erase(0, 9); continue; }
        if (buf_.compare(0, 9, "assistant") == 0) { buf_.erase(0, 9); continue; }

        const size_t msg_tag = buf_.find("<|message|>");
        if (msg_tag != std::string::npos) {
          std::string hdr = buf_.substr(0, msg_tag);
          if (hdr.compare(0, 3, "to=") == 0) {
            recipient_ = hdr.substr(3);
          } else {
            recipient_ = "user";
          }
          buf_.erase(0, msg_tag + 11);
          tool_acc_.clear();
          state_ = State::Body;
          continue;
        }
        // Wait for header tag unless clearly plain text or EOF.
        const bool maybe_hdr =
            (buf_.size() < 48) &&
            (buf_[0] == '<' || buf_[0] == 'a' || buf_[0] == 't');
        if (!eof && maybe_hdr) break;
        recipient_ = "user";
        state_ = State::Body;
        continue;
      }

      // State::Body — scan for <|eom|> or <|eot|>.
      const size_t end_eom = buf_.find("<|eom|>");
      const size_t end_eot = buf_.find("<|eot|>");
      const size_t end_pos = std::min(end_eom, end_eot);
      if (end_pos != std::string::npos) {
        emit_body(std::string_view(buf_).substr(0, end_pos), out);
        flush_tool(out);
        buf_.erase(0, end_pos + 7);
        state_ = State::Header;
        continue;
      }

      if (eof) {
        emit_body(buf_, out);
        flush_tool(out);
        buf_.clear();
        break;
      }

      // Keep up to 7 trailing bytes in case a partial <|eom|> or <|eot|> spans chunks,
      // and avoid splitting a multi-byte UTF-8 sequence.
      constexpr size_t kGuard = 7u;
      if (buf_.size() <= kGuard) break;
      const size_t raw_safe = buf_.size() - kGuard;
      const size_t utf8_safe = kps::serve::native_json_wire::utf8_complete_prefix(
          std::string_view(buf_).substr(0, raw_safe));
      if (utf8_safe == 0) break;
      emit_body(std::string_view(buf_).substr(0, utf8_safe), out);
      buf_.erase(0, utf8_safe);
      break;
    }
  }
};

struct ParsedChatRequest {
  std::string prompt_str;
  std::string effort;
  int32_t max_tokens = 8192;
  SamplingConfig sampling{};
  bool stream = false;
  bool include_usage = false;
  std::vector<std::string> stop_seqs;
};

bool is_oom_error(std::string_view err) {
  return err.find("OOM") != std::string_view::npos ||
         err.find("out of memory") != std::string_view::npos ||
         err.find("Out of memory") != std::string_view::npos ||
         err.find("ENOMEM") != std::string_view::npos ||
         err.find("cuMemCreate") != std::string_view::npos ||
         err.find("alloc") != std::string_view::npos;
}

std::string extract_message_content(std::string_view val) {
  if (val == "null" || val.empty()) return {};
  if (val.front() == '"') return kps::serve::native_json_wire::string(val);
  if (val.front() == '[') {
    std::string out;
    for (auto part_v : kps::serve::native_json_wire::array(val)) {
      auto pobj = kps::serve::native_json_wire::object(part_v);
      if (pobj.count("text") && pobj["text"] != "null") {
        if (!out.empty()) out += "\n";
        out += kps::serve::native_json_wire::string(pobj["text"]);
      }
    }
    return out;
  }
  return {};
}

ParsedChatRequest parse_openai_chat_request(const std::string& json_body, const CliOptions& opts) {
  ParsedChatRequest req{};
  req.effort = opts.reasoning_effort;
  req.max_tokens = opts.max_tokens;

  auto parse_signed_i64 = [](std::string_view raw, const char* name) -> int64_t {
    int64_t v = 0;
    if (!parse_i64(raw, v)) throw std::runtime_error(std::string(name) + " must be an integer");
    return v;
  };
  auto root = kps::serve::native_json_wire::object(json_body);
  if (auto it = root.find("max_tokens"); it != root.end() && it->second != "null") {
    const int64_t mt = parse_signed_i64(it->second, "max_tokens");
    if (mt < 1 || mt > 131072) throw std::runtime_error("max_tokens must be in [1, 131072]");
    req.max_tokens = static_cast<int32_t>(mt);
  } else if (auto it2 = root.find("max_completion_tokens"); it2 != root.end() && it2->second != "null") {
    const int64_t mt = parse_signed_i64(it2->second, "max_completion_tokens");
    if (mt < 1 || mt > 131072) throw std::runtime_error("max_completion_tokens must be in [1, 131072]");
    req.max_tokens = static_cast<int32_t>(mt);
  }

  if (auto it = root.find("temperature"); it != root.end() && it->second != "null") {
    req.sampling.temperature = kps::serve::native_json_wire::number(it->second, "temperature");
    if (!std::isfinite(req.sampling.temperature) || req.sampling.temperature < 0.0 || req.sampling.temperature > 10.0) {
      throw std::runtime_error("temperature must be in [0.0, 10.0]");
    }
  }
  if (auto it = root.find("top_p"); it != root.end() && it->second != "null") {
    req.sampling.top_p = kps::serve::native_json_wire::number(it->second, "top_p");
    if (!std::isfinite(req.sampling.top_p) || req.sampling.top_p <= 0.0 || req.sampling.top_p > 1.0) {
      throw std::runtime_error("top_p must be in (0.0, 1.0]");
    }
  }
  if (auto it = root.find("min_p"); it != root.end() && it->second != "null") {
    req.sampling.min_p = kps::serve::native_json_wire::number(it->second, "min_p");
    if (!std::isfinite(req.sampling.min_p) || req.sampling.min_p < 0.0 || req.sampling.min_p > 1.0) {
      throw std::runtime_error("min_p must be in [0.0, 1.0]");
    }
  }
  if (auto it = root.find("top_k"); it != root.end() && it->second != "null") {
    const int64_t tk = parse_signed_i64(it->second, "top_k");
    if (tk < 0 || tk > 250000) throw std::runtime_error("top_k must be >= 0");
    req.sampling.top_k = static_cast<int32_t>(tk);
  }
  if (auto it = root.find("seed"); it != root.end() && it->second != "null") {
    req.sampling.seed = kps::serve::native_json_wire::unsigned_integer(it->second, "seed");
    req.sampling.seeded = true;
  }
  auto parse_json_bool = [](std::string_view v, const char* name) -> bool {
    if (v == "true") return true;
    if (v == "false") return false;
    throw std::runtime_error(std::string(name) + " must be a boolean");
  };
  if (auto it = root.find("stream"); it != root.end() && it->second != "null") {
    req.stream = parse_json_bool(it->second, "stream");
  }
  if (auto it = root.find("stream_options"); it != root.end() && it->second != "null") {
    auto so = kps::serve::native_json_wire::object(it->second);
    if (auto iu = so.find("include_usage"); iu != so.end() && iu->second != "null") {
      req.include_usage = parse_json_bool(iu->second, "include_usage");
    }
  }
  if (auto it = root.find("stop"); it != root.end() && it->second != "null") {
    if (!it->second.empty() && it->second.front() == '"') {
      auto s = kps::serve::native_json_wire::string(it->second);
      if (!s.empty()) req.stop_seqs.push_back(std::move(s));
    } else if (!it->second.empty() && it->second.front() == '[') {
      for (auto sv : kps::serve::native_json_wire::array(it->second)) {
        auto s = kps::serve::native_json_wire::string(sv);
        if (!s.empty()) req.stop_seqs.push_back(std::move(s));
      }
    }
  }
  if (auto it = root.find("reasoning_effort"); it != root.end() && it->second != "null") {
    req.effort = kps::serve::native_json_wire::string(it->second);
  }
  if (auto it = root.find("chat_template_kwargs"); it != root.end() && it->second != "null") {
    auto kw = kps::serve::native_json_wire::object(it->second);
    if (auto re = kw.find("reasoning_effort"); re != kw.end() && re->second != "null") {
      req.effort = kps::serve::native_json_wire::string(re->second);
    }
  }

  bool ok_e = false;
  const int32_t strength = effort_to_strength(req.effort, ok_e);
  if (!ok_e) throw std::runtime_error("reasoning_effort must be low, medium, high, or xhigh");

  // Parse optional OpenAI tools & tool_choice.
  std::string tool_choice_mode = "auto";
  std::string forced_tool_name;
  if (auto it = root.find("tool_choice"); it != root.end() && it->second != "null") {
    if (!it->second.empty() && it->second.front() == '"') {
      tool_choice_mode = kps::serve::native_json_wire::string(it->second);
      if (tool_choice_mode != "auto" && tool_choice_mode != "none" && tool_choice_mode != "required") {
        throw std::runtime_error("tool_choice must be auto, none, required, or a named function object");
      }
    } else if (!it->second.empty() && it->second.front() == '{') {
      auto tc = kps::serve::native_json_wire::object(it->second);
      if (auto fn_it = tc.find("function"); fn_it != tc.end() && fn_it->second != "null") {
        auto fn = kps::serve::native_json_wire::object(fn_it->second);
        if (auto nm = fn.find("name"); nm != fn.end()) {
          forced_tool_name = kps::serve::native_json_wire::string(nm->second);
          tool_choice_mode = "named";
        }
      }
      if (forced_tool_name.empty()) {
        throw std::runtime_error("tool_choice object missing function.name");
      }
    }
  }

  std::string tools_block;
  if (tool_choice_mode != "none") {
    if (auto it = root.find("tools"); it != root.end() && it->second != "null") {
      auto tarr = kps::serve::native_json_wire::array(it->second);
      if (!tarr.empty()) {
        std::ostringstream ts;
        ts << "You may call tools by sending a message to `to=<tool_name>` with a JSON object of arguments.\n"
           << "Available tools:\n";
        for (auto tv : tarr) {
          auto tobj = kps::serve::native_json_wire::object(tv);
          auto fit = tobj.find("function");
          if (fit == tobj.end()) continue;
          auto fobj = kps::serve::native_json_wire::object(fit->second);
          const std::string name = fobj.count("name") ? kps::serve::native_json_wire::string(fobj["name"]) : "";
          const std::string desc = (fobj.count("description") && fobj["description"] != "null")
                                       ? kps::serve::native_json_wire::string(fobj["description"]) : "";
          const std::string_view params = (fobj.count("parameters") && fobj["parameters"] != "null")
                                              ? fobj["parameters"] : "{}";
          ts << "- " << name;
          if (!desc.empty()) ts << ": " << desc;
          ts << "\n  parameters: " << params << "\n";
        }
        if (tool_choice_mode == "required") {
          ts << "You MUST call at least one of the available tools in your response.\n";
        } else if (tool_choice_mode == "named") {
          ts << "You MUST call the tool `" << forced_tool_name << "` in your response.\n";
        }
        tools_block = ts.str();
      }
    }
  }

  auto mit = root.find("messages");
  if (mit == root.end()) throw std::runtime_error("missing messages field");
  std::vector<std::string> sys_parts;
  std::ostringstream conv;
  for (auto mview : kps::serve::native_json_wire::array(mit->second)) {
    auto mobj = kps::serve::native_json_wire::object(mview);
    std::string role = mobj.count("role") ? kps::serve::native_json_wire::string(mobj["role"]) : "";
    std::string content = mobj.count("content") ? extract_message_content(mobj["content"]) : "";
    if (role == "system" || role == "developer") {
      if (!content.empty()) sys_parts.push_back(content);
    } else if (role == "user") {
      conv << "<|start|>user<|message|>" << content << "<|eot|>";
    } else if (role == "assistant") {
      bool emitted = false;
      if (auto r_it = mobj.find("reasoning_content"); r_it != mobj.end() && r_it->second != "null") {
        const std::string rc = kps::serve::native_json_wire::string(r_it->second);
        if (!rc.empty()) {
          conv << "<|start|>assistant to=self<|message|>" << rc << "<|eom|>";
          emitted = true;
        }
      }
      if (auto tc_it = mobj.find("tool_calls"); tc_it != mobj.end() && tc_it->second != "null") {
        for (auto tcv : kps::serve::native_json_wire::array(tc_it->second)) {
          auto tco = kps::serve::native_json_wire::object(tcv);
          if (auto fn_it = tco.find("function"); fn_it != tco.end()) {
            auto fn = kps::serve::native_json_wire::object(fn_it->second);
            const std::string nm = fn.count("name") ? kps::serve::native_json_wire::string(fn["name"]) : "tool";
            const std::string args = (fn.count("arguments") && fn["arguments"] != "null")
                                         ? kps::serve::native_json_wire::string(fn["arguments"]) : "{}";
            conv << "<|start|>assistant to=" << nm << "<|message|>" << args << "<|eom|>";
            emitted = true;
          }
        }
      }
      if (!content.empty() || !emitted) {
        conv << "<|start|>assistant to=user<|message|>" << content << "<|eot|>";
      }
    } else if (role == "tool") {
      std::string tname = (mobj.count("name") && mobj["name"] != "null")
                              ? kps::serve::native_json_wire::string(mobj["name"]) : "tool";
      conv << "<|start|>tool " << tname << "<|message|><tool_output name=\"" << tname
           << "\">\n" << content << "\n</tool_output><|eot|>";
    } else {
      throw std::runtime_error("unsupported message role: " + role);
    }
  }
  if (!tools_block.empty()) sys_parts.push_back(std::move(tools_block));
  if (tool_choice_mode == "none") {
    sys_parts.push_back("Do not invoke any tools; reply directly to the user.");
  }
  sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");

  std::ostringstream full;
  full << "<|begin_of_text|><|start|>system<|message|>";
  for (size_t i = 0; i < sys_parts.size(); ++i) {
    if (i > 0) full << "\n\n";
    full << sys_parts[i];
  }
  full << "<|eot|>" << conv.str() << "<|start|>assistant";
  if (tool_choice_mode == "none") {
    // Allow thinking or direct reply without forcing tool call.
  } else if (tool_choice_mode == "named" && !forced_tool_name.empty()) {
    full << " to=" << forced_tool_name << "<|message|>";
  }
  req.prompt_str = full.str();
  return req;
}

bool check_stop_hit(std::string& text, const std::vector<std::string>& stop_seqs) {
  for (const auto& st : stop_seqs) {
    if (st.empty()) continue;
    const size_t p = text.find(st);
    if (p != std::string::npos) {
      text.resize(p);
      return true;
    }
  }
  return false;
}

// One queued/active HTTP chat completion request owned exclusively by MuseScheduler.
struct MuseJob {
  std::string comp_id;
  std::vector<int32_t> ptoks;
  ParsedChatRequest req;
  std::mt19937_64 rng;
  bool need_sample = false;

  // Scheduler-thread-only decode state (touched ONLY by MuseScheduler::worker_loop).
  MuseStreamChannelParser parser{};
  std::vector<uint64_t> gen_ids;
  std::string content_acc;
  int32_t cur_tok = 0;
  int32_t cached_toks = 0;
  int32_t n_gen = 0;
  int32_t tool_idx = 0;
  bool role_sent = false;
  bool had_tool_call = false;
  bool hit_stop_str = false;

  // Shared completion / streaming synchronization between scheduler thread and HTTP worker.
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> sse_queue;
  std::atomic<bool> cancelled{false};
  bool finished = false;
  bool failed = false;
  int http_status = 200;
  std::string error_msg;
  std::string finish_reason = "stop";

  MuseJob(std::string id, std::vector<int32_t> prompt_toks, ParsedChatRequest parsed_req)
      : comp_id(std::move(id)),
        ptoks(std::move(prompt_toks)),
        req(std::move(parsed_req)),
        rng(req.sampling.seeded ? req.sampling.seed : make_unseeded_rng_seed()),
        need_sample(req.sampling.temperature > 1e-6) {}
};

// Producer-backed live SSE stream reading events produced by MuseScheduler.
class MuseJobSseStream final : public kps::serve::ChatPathResult::Stream {
 public:
  explicit MuseJobSseStream(std::shared_ptr<MuseJob> job) : job_(std::move(job)) {}

  ~MuseJobSseStream() override { cancel(); }

  void cancel() override {
    if (job_) {
      job_->cancelled.store(true, std::memory_order_release);
      job_->cv.notify_all();
    }
  }

  bool next(std::string* sse_event) override {
    if (!sse_event || !job_) return false;
    std::unique_lock<std::mutex> lk(job_->mu);
    job_->cv.wait(lk, [&]() {
      return !job_->sse_queue.empty() || job_->finished ||
             job_->cancelled.load(std::memory_order_acquire);
    });
    if (job_->cancelled.load(std::memory_order_acquire)) return false;
    if (!job_->sse_queue.empty()) {
      *sse_event = std::move(job_->sse_queue.front());
      job_->sse_queue.pop_front();
      return true;
    }
    return false;
  }

 private:
  std::shared_ptr<MuseJob> job_;
};

// Single-GPU-thread continuous-batching scheduler with strict Idle/Active slot ownership,
// multi-slot batched decode (decode_slots_batch), safe solo DFlash-2 fast path, and
// lock-free microsecond /health, /props, and /slots snapshots.
class MuseScheduler {
 public:
  MuseScheduler(
      kps::keel::MuseGlimmerEngine& engine,
      const kps::keel::TokenizerTable& tok,
      const CliOptions& opts)
      : engine_(engine),
        tok_(tok),
        opts_(opts),
        slots_(static_cast<size_t>(std::max(1, engine.max_slots()))) {
    props_json_ = build_props_json();
    refresh_snapshots(0);
    worker_ = std::thread([this]() { worker_loop(); });
  }

  ~MuseScheduler() { stop(); }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (stop_) return;
      stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void enqueue(std::shared_ptr<MuseJob> job) {
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (stop_) {
        fail_job_detached(*job, 503, "server shutting down");
        return;
      }
      pending_.push_back(std::move(job));
    }
    q_cv_.notify_one();
  }

  std::string health_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return health_json_;
  }

  std::string props_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return props_json_;
  }

  std::string slots_json() const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    return slots_json_;
  }

 private:
  struct SlotEntry {
    std::shared_ptr<MuseJob> job;
  };

  static void fail_job_detached(MuseJob& job, int status, const std::string& msg) {
    std::lock_guard<std::mutex> lk(job.mu);
    job.failed = true;
    job.http_status = status;
    job.error_msg = msg;
    if (job.req.stream) {
      std::ostringstream oss;
      oss << "data: {\"error\":{\"message\":\"" << json_escape(msg) << "\"}}\n\ndata: [DONE]\n\n";
      job.sse_queue.push_back(oss.str());
    }
    job.finished = true;
    job.cv.notify_all();
  }

  std::string build_props_json() const {
    const auto st = engine_.memory_stats();
    std::ostringstream oss;
    oss << "{\"model\":\"" << json_escape(opts_.alias)
        << "\",\"backend\":\"" << engine_.backend_name()
        << "\",\"total_slots\":" << st.total_slots
        << ",\"default_generation_settings\":{\"n_ctx\":" << opts_.ctx
        << ",\"max_tokens\":" << opts_.max_tokens
        << ",\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64,\"min_p\":0.0"
        << ",\"reasoning_effort\":\"" << json_escape(opts_.reasoning_effort) << "\"}"
        << ",\"card_defaults\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64,\"reasoning_effort\":\"xhigh\"}"
        << ",\"reasoning_effort_differs_from_card\":" << (opts_.reasoning_effort != "xhigh" ? "true" : "false")
        << ",\"elastic_kv\":" << (opts_.elastic_kv ? "true" : "false")
        << ",\"dflash2_enabled\":" << (engine_.has_dflash2() ? "true" : "false")
        << ",\"dflash2_draft\":" << (engine_.has_dflash2() ? opts_.dflash_draft : 0)
        << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
        << ",\"honoured_params\":[\"temperature\",\"top_p\",\"min_p\",\"top_k\",\"seed\","
           "\"max_tokens\",\"max_completion_tokens\",\"stream\",\"stream_options\",\"stop\","
           "\"reasoning_effort\",\"chat_template_kwargs\",\"tools\",\"tool_choice\"]}";
    return oss.str();
  }

  void refresh_snapshots(size_t queue_depth) {
    const auto st = engine_.memory_stats();
    const auto snaps = engine_.slot_snapshots();
    int32_t processing = 0;
    for (const auto& sl : slots_) {
      if (sl.job != nullptr) ++processing;
    }

    std::ostringstream hoss;
    hoss << "{\"status\":\"ok\",\"model\":\"" << json_escape(opts_.alias)
         << "\",\"backend\":\"" << engine_.backend_name()
         << "\",\"dflash2_enabled\":" << (engine_.has_dflash2() ? "true" : "false")
         << ",\"elastic_kv\":" << (opts_.elastic_kv ? "true" : "false")
         << ",\"slots_total\":" << st.total_slots
         << ",\"slots_active\":" << st.active_slots
         << ",\"slots_processing\":" << processing
         << ",\"queue_depth\":" << queue_depth
         << ",\"max_ctx\":" << opts_.ctx
         << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
         << ",\"kv_reserved_bytes\":" << st.kv_reserved_bytes
         << ",\"kv_full_resident_bytes\":" << st.kv_full_resident_bytes
         << ",\"kv_swa_resident_bytes\":" << st.kv_swa_resident_bytes << "}";

    std::ostringstream soss;
    soss << "[";
    for (size_t i = 0; i < snaps.size(); ++i) {
      if (i > 0) soss << ",";
      const auto& s = snaps[i];
      soss << "{\"id\":" << s.id
           << ",\"pos\":" << s.pos
           << ",\"n_ctx\":" << opts_.ctx
           << ",\"kv_resident_bytes\":" << s.kv_resident_bytes
           << ",\"idle_s\":" << s.idle_s
           << ",\"is_processing\":" << (s.in_use ? "true" : "false")
           << ",\"touched\":" << (s.touched ? "true" : "false") << "}";
    }
    soss << "]";

    std::lock_guard<std::mutex> lk(snap_mu_);
    health_json_ = hoss.str();
    slots_json_ = soss.str();
  }

  // Strictly selects an IDLE slot (never an active/in-use slot). Returns -1 if all slots are busy.
  int32_t pick_idle_slot(std::span<const int32_t> ptoks) const {
    const auto snaps = engine_.slot_snapshots();
    int32_t best_reuse_slot = -1;
    int32_t best_reuse = 0;
    int32_t empty_slot = -1;
    int32_t lru_slot = -1;
    int64_t oldest_idle = -1;
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job != nullptr) continue;
      if (engine_.slot_in_use(s)) continue;
      const int32_t r = engine_.reusable_prefix_len(s, ptoks);
      if (r > best_reuse) {
        best_reuse = r;
        best_reuse_slot = s;
      }
      if (static_cast<size_t>(s) < snaps.size()) {
        if (!snaps[static_cast<size_t>(s)].touched && empty_slot < 0) empty_slot = s;
        if (lru_slot < 0 || snaps[static_cast<size_t>(s)].idle_s > oldest_idle) {
          oldest_idle = snaps[static_cast<size_t>(s)].idle_s;
          lru_slot = s;
        }
      } else if (lru_slot < 0) {
        lru_slot = s;
      }
    }
    if (best_reuse_slot >= 0) return best_reuse_slot;
    if (empty_slot >= 0) return empty_slot;
    return lru_slot;
  }

  void push_sse_delta(MuseJob& job, const MuseStreamChannelParser::Delta& d,
                      std::vector<std::string>& out_events) {
    if (!d.reasoning.empty()) {
      std::ostringstream oss;
      oss << "data: {\"id\":\"" << job.comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
          << json_escape(opts_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
      if (!job.role_sent) { oss << "\"role\":\"assistant\","; job.role_sent = true; }
      oss << "\"reasoning_content\":\"" << json_escape(d.reasoning)
          << "\"},\"finish_reason\":null}]}\n\n";
      out_events.push_back(oss.str());
    }
    if (!d.content.empty()) {
      std::ostringstream oss;
      oss << "data: {\"id\":\"" << job.comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
          << json_escape(opts_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
      if (!job.role_sent) { oss << "\"role\":\"assistant\","; job.role_sent = true; }
      oss << "\"content\":\"" << json_escape(d.content)
          << "\"},\"finish_reason\":null}]}\n\n";
      out_events.push_back(oss.str());
    }
    for (const auto& tc : d.tool_calls) {
      job.had_tool_call = true;
      const int32_t idx = job.tool_idx++;
      std::ostringstream oss;
      oss << "data: {\"id\":\"" << job.comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
          << json_escape(opts_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{";
      if (!job.role_sent) { oss << "\"role\":\"assistant\","; job.role_sent = true; }
      oss << "\"tool_calls\":[{\"index\":" << idx << ",\"id\":\"call_muse_" << idx
          << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tc.name)
          << "\",\"arguments\":\"" << json_escape(tc.arguments)
          << "\"}}]},\"finish_reason\":null}]}\n\n";
      out_events.push_back(oss.str());
    }
  }

  void release_slot(int32_t sid) {
    slots_[static_cast<size_t>(sid)].job.reset();
    engine_.set_slot_in_use(sid, false);
  }

  void finish_slot_job(int32_t sid, const std::string& finish_reason) {
    auto job = slots_[static_cast<size_t>(sid)].job;
    release_slot(sid);
    if (!job) return;
    std::vector<std::string> events;
    if (job->req.stream) {
      push_sse_delta(*job, job->parser.finish(), events);
      const std::string fr = job->had_tool_call ? "tool_calls" : finish_reason;
      std::ostringstream oss;
      oss << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"model\":\""
          << json_escape(opts_.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
          << fr << "\"}]";
      if (job->req.include_usage) {
        oss << ",\"usage\":{\"prompt_tokens\":" << job->ptoks.size()
            << ",\"completion_tokens\":" << job->n_gen
            << ",\"total_tokens\":" << (job->ptoks.size() + static_cast<size_t>(job->n_gen))
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << job->cached_toks << "}}";
      }
      oss << "}\n\ndata: [DONE]\n\n";
      events.push_back(oss.str());
    }
    {
      std::lock_guard<std::mutex> lk(job->mu);
      for (auto& ev : events) job->sse_queue.push_back(std::move(ev));
      job->finish_reason = finish_reason;
      job->finished = true;
    }
    job->cv.notify_all();
  }

  void fail_slot_job(int32_t sid, int status, const std::string& msg) {
    auto job = slots_[static_cast<size_t>(sid)].job;
    release_slot(sid);
    if (!job) return;
    fail_job_detached(*job, status, msg);
  }

  // Emits one newly generated token for `sid`. Returns true if the job finished and released its slot.
  bool accept_generated_token(int32_t sid, int32_t tid) {
    auto& job = *slots_[static_cast<size_t>(sid)].job;
    if (tid == engine_.arch().eos_token_id || tid == engine_.arch().eot_token_id) {
      finish_slot_job(sid, "stop");
      return true;
    }
    ++job.n_gen;
    if (job.req.stream) {
      const std::vector<uint64_t> one_id = {static_cast<uint64_t>(tid)};
      const std::string piece = kps::keel::detokenize_ids(tok_, one_id);
      auto delta = job.parser.feed(piece);
      if (!job.req.stop_seqs.empty() && !delta.content.empty()) {
        job.content_acc += delta.content;
        if (check_stop_hit(job.content_acc, job.req.stop_seqs)) {
          job.hit_stop_str = true;
        }
      }
      std::vector<std::string> events;
      push_sse_delta(job, delta, events);
      if (!events.empty()) {
        std::lock_guard<std::mutex> lk(job.mu);
        for (auto& ev : events) job.sse_queue.push_back(std::move(ev));
        job.cv.notify_one();
      }
    } else {
      job.gen_ids.push_back(static_cast<uint64_t>(tid));
      if (!job.req.stop_seqs.empty()) {
        const std::vector<uint64_t> one_id = {static_cast<uint64_t>(tid)};
        const std::string piece = kps::keel::detokenize_ids(tok_, one_id);
        auto delta = job.parser.feed(piece);
        if (!delta.content.empty()) {
          job.content_acc += delta.content;
          if (check_stop_hit(job.content_acc, job.req.stop_seqs)) {
            job.hit_stop_str = true;
          }
        }
      }
    }
    if (job.hit_stop_str) {
      finish_slot_job(sid, "stop");
      return true;
    }
    if (job.n_gen >= job.req.max_tokens) {
      finish_slot_job(sid, "length");
      return true;
    }
    job.cur_tok = tid;
    return false;
  }

  void reap_cancelled_slots() {
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      auto& job = slots_[static_cast<size_t>(s)].job;
      if (job && job->cancelled.load(std::memory_order_acquire)) {
        auto dead = job;
        release_slot(s);
        std::lock_guard<std::mutex> lk(dead->mu);
        dead->finished = true;
        dead->cv.notify_all();
      }
    }
  }

  bool has_idle_slot() const {
    for (const auto& sl : slots_) {
      if (sl.job == nullptr) return true;
    }
    return false;
  }

  void admit_pending_jobs() {
    while (has_idle_slot()) {
      std::shared_ptr<MuseJob> job;
      size_t q_left = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (pending_.empty()) break;
        job = std::move(pending_.front());
        pending_.pop_front();
        q_left = pending_.size();
      }
      if (!job || job->cancelled.load(std::memory_order_acquire)) {
        if (job) {
          std::lock_guard<std::mutex> lk(job->mu);
          job->finished = true;
          job->cv.notify_all();
        }
        continue;
      }

      engine_.evict_idle_slots();
      const int32_t sid = pick_idle_slot(job->ptoks);
      if (sid < 0) {
        std::lock_guard<std::mutex> lk(q_mu_);
        pending_.push_front(std::move(job));
        break;
      }

      // Claim slot exclusively BEFORE prefill so no concurrent/eviction path can touch it.
      slots_[static_cast<size_t>(sid)].job = job;
      engine_.set_slot_in_use(sid, true);
      refresh_snapshots(q_left);

      std::string gerr;
      int32_t first_tok = 0;
      std::vector<float> logits;
      bool ok = engine_.prefill_with_reuse(
          sid, job->ptoks, first_tok, job->cached_toks, job->need_sample ? &logits : nullptr, gerr);
      while (!ok && is_oom_error(gerr) && engine_.evict_lru_slot(sid)) {
        ok = engine_.prefill_with_reuse(
            sid, job->ptoks, first_tok, job->cached_toks, job->need_sample ? &logits : nullptr, gerr);
      }
      if (!ok) {
        fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
        refresh_snapshots(q_left);
        continue;
      }
      if (job->need_sample) {
        first_tok = sample_logits_span(logits, job->req.sampling, job->rng);
      }
      (void)accept_generated_token(sid, first_tok);
      refresh_snapshots(q_left);
    }
  }

  void worker_loop() {
    std::vector<int32_t> active_sids;
    std::vector<int32_t> batch_toks;
    std::vector<int32_t> out_argmax;
    std::vector<float> all_logits;
    const int32_t V = engine_.arch().vocab_size;

    while (true) {
      reap_cancelled_slots();
      admit_pending_jobs();

      active_sids.clear();
      for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
        if (slots_[static_cast<size_t>(s)].job != nullptr) active_sids.push_back(s);
      }

      if (active_sids.empty()) {
        engine_.evict_idle_slots();
        std::unique_lock<std::mutex> lk(q_mu_);
        if (stop_ && pending_.empty()) break;
        const size_t qd = pending_.size();
        lk.unlock();
        refresh_snapshots(qd);
        lk.lock();
        if (pending_.empty() && !stop_) {
          q_cv_.wait_for(lk, std::chrono::seconds(1), [&]() { return stop_ || !pending_.empty(); });
        }
        if (stop_ && pending_.empty()) break;
        continue;
      }

      std::string gerr;
      if (active_sids.size() == 1u) {
        const int32_t sid = active_sids[0];
        auto& job = *slots_[static_cast<size_t>(sid)].job;
        if (!job.need_sample && engine_.slot_dflash2_synced(sid)) {
          kps::keel::MuseGlimmerEngine::DFlash2StepResult sr{};
          bool ok = engine_.dflash2_decode_step(sid, job.cur_tok, opts_.dflash_draft, sr, gerr);
          while (!ok && is_oom_error(gerr) && engine_.evict_lru_slot(sid)) {
            ok = engine_.dflash2_decode_step(sid, job.cur_tok, opts_.dflash_draft, sr, gerr);
          }
          if (!ok) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
          } else {
            for (int32_t t : sr.committed_tokens) {
              if (accept_generated_token(sid, t)) break;
            }
          }
        } else {
          const int32_t one[1] = {job.cur_tok};
          int32_t next_tok = 0;
          all_logits.clear();
          bool ok = engine_.prefill_slot(sid, one, next_tok, job.need_sample ? &all_logits : nullptr, gerr);
          while (!ok && is_oom_error(gerr) && engine_.evict_lru_slot(sid)) {
            ok = engine_.prefill_slot(sid, one, next_tok, job.need_sample ? &all_logits : nullptr, gerr);
          }
          if (!ok) {
            fail_slot_job(sid, is_oom_error(gerr) ? 507 : 503, gerr);
          } else {
            if (job.need_sample) {
              next_tok = sample_logits_span(all_logits, job.req.sampling, job.rng);
            }
            (void)accept_generated_token(sid, next_tok);
          }
        }
      } else {
        batch_toks.resize(active_sids.size());
        bool any_sample = false;
        for (size_t b = 0; b < active_sids.size(); ++b) {
          const auto& job = *slots_[static_cast<size_t>(active_sids[b])].job;
          batch_toks[b] = job.cur_tok;
          if (job.need_sample) any_sample = true;
        }
        out_argmax.clear();
        all_logits.clear();
        bool ok = engine_.decode_slots_batch(
            active_sids, batch_toks, out_argmax, any_sample ? &all_logits : nullptr, gerr);
        while (!ok && is_oom_error(gerr) && engine_.evict_lru_slot(-1)) {
          ok = engine_.decode_slots_batch(
              active_sids, batch_toks, out_argmax, any_sample ? &all_logits : nullptr, gerr);
        }
        if (!ok) {
          const int status = is_oom_error(gerr) ? 507 : 503;
          for (int32_t sid : active_sids) fail_slot_job(sid, status, gerr);
        } else {
          for (size_t b = 0; b < active_sids.size(); ++b) {
            const int32_t sid = active_sids[b];
            auto& job = *slots_[static_cast<size_t>(sid)].job;
            int32_t next_tok = out_argmax[b];
            if (job.need_sample) {
              const std::span<const float> row(
                  all_logits.data() + b * static_cast<size_t>(V), static_cast<size_t>(V));
              next_tok = sample_logits_span(row, job.req.sampling, job.rng);
            }
            (void)accept_generated_token(sid, next_tok);
          }
        }
      }

      size_t qd = 0;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        qd = pending_.size();
      }
      refresh_snapshots(qd);
    }

    // Drain any remaining queued or active jobs cleanly on shutdown.
    for (int32_t s = 0; s < static_cast<int32_t>(slots_.size()); ++s) {
      if (slots_[static_cast<size_t>(s)].job != nullptr) {
        fail_slot_job(s, 503, "server shutting down");
      }
    }
    std::deque<std::shared_ptr<MuseJob>> leftover;
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      leftover.swap(pending_);
    }
    for (auto& j : leftover) {
      if (j) fail_job_detached(*j, 503, "server shutting down");
    }
  }

  kps::keel::MuseGlimmerEngine& engine_;
  const kps::keel::TokenizerTable& tok_;
  const CliOptions& opts_;
  std::vector<SlotEntry> slots_;

  mutable std::mutex snap_mu_;
  std::string health_json_;
  std::string props_json_;
  std::string slots_json_;

  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<std::shared_ptr<MuseJob>> pending_;
  bool stop_ = false;
  std::thread worker_;
};

int run_benchmark(kps::keel::MuseGlimmerEngine& engine, const CliOptions& opts) {
  std::string err;
  std::cout << "\n=== Annul " << engine.backend_name() << " Muse Glimmer 1.5 Benchmark ===\n";
  std::cout << "arch: dim=" << engine.arch().dim << " layers=" << engine.arch().n_layers
            << " (swa=" << engine.arch().n_swa_layers() << " w=" << engine.arch().sliding_window
            << ", full=" << engine.arch().n_full_layers() << ") heads=" << engine.arch().n_heads
            << ":" << engine.arch().n_kv_heads << " hd=" << engine.arch().head_dim
            << " ffn=" << engine.arch().intermediate_size << " vocab=" << engine.arch().vocab_size << "\n\n";

  // 1. Prefill benchmarks: pp128, pp512, pp2048
  for (int32_t pp : {128, 512, 2048}) {
    if (pp + 16 > opts.ctx) continue;
    engine.reset_all_slots();
    std::vector<int32_t> prompt(static_cast<size_t>(pp));
    for (int32_t i = 0; i < pp; ++i) prompt[static_cast<size_t>(i)] = 1000 + (i % 4096);
    int32_t first_tok = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!engine.prefill_slot(0, prompt, first_tok, nullptr, err)) {
      std::cerr << "prefill pp" << pp << " failed: " << err << "\n";
      return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double tps = (ms > 0.0) ? (1000.0 * pp / ms) : 0.0;
    const auto ms_mem = engine.memory_stats();
    std::cout << "  pp" << std::setw(4) << pp << " : " << std::fixed << std::setprecision(2)
              << tps << " tok/s  (" << ms << " ms, next_tok=" << first_tok
              << ", kv_res=" << ((ms_mem.kv_full_resident_bytes + ms_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0))
              << " MiB)\n";
  }

  // 2. Single-slot plain decode tg64
  {
    engine.reset_all_slots();
    std::vector<int32_t> seed = {200000, 1000, 1001, 1002, 1003, 1004, 1005, 1006};
    int32_t cur = 0;
    if (!engine.prefill_slot(0, seed, cur, nullptr, err)) {
      std::cerr << "seed prefill failed: " << err << "\n";
      return 1;
    }
    const int32_t n_gen = 64;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < n_gen; ++i) {
      const int32_t one[1] = {cur};
      if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
        std::cerr << "tg64 failed: " << err << "\n";
        return 1;
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  tg 64 (B=1) : " << std::fixed << std::setprecision(2)
              << (1000.0 * n_gen / ms) << " tok/s  (" << ms << " ms, " << (ms / n_gen) << " ms/tok)\n";
  }

  // 3. Multi-slot batched decode (B=2..32 up to opts.slots)
  for (int32_t B : {2, 4, 8, 16, 28, 32}) {
    if (B > opts.slots) continue;
    engine.reset_all_slots();
    std::vector<int32_t> sids(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      sids[static_cast<size_t>(b)] = b;
      std::vector<int32_t> seed = {200000, 1000 + b * 10, 1001 + b * 10, 1002 + b * 10};
      int32_t nt = 0;
      if (!engine.prefill_slot(b, seed, nt, nullptr, err)) {
        std::cerr << "batch prefill failed: " << err << "\n";
        return 1;
      }
      toks[static_cast<size_t>(b)] = nt;
    }
    const int32_t steps = 32;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> out_am;
    for (int32_t s = 0; s < steps; ++s) {
      if (!engine.decode_slots_batch(sids, toks, out_am, nullptr, err)) {
        std::cerr << "batch decode B=" << B << " failed: " << err << "\n";
        return 1;
      }
      toks = out_am;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double agg = 1000.0 * (steps * B) / ms;
    std::cout << "  tg 32 (B=" << B << ") : " << std::fixed << std::setprecision(2)
              << agg << " agg tok/s  (" << (agg / B) << " tok/s/slot, " << ms << " ms)\n";
  }

  const auto peak_mem = engine.memory_stats();
  engine.reset_all_slots();
  const auto idle_mem = engine.memory_stats();
  std::cout << "  elastic_kv  : reserved=" << std::fixed << std::setprecision(1)
            << (idle_mem.kv_reserved_bytes / (1024.0 * 1024.0)) << " MiB"
            << "  peak_active=" << ((peak_mem.kv_full_resident_bytes + peak_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << " MiB"
            << "  after_reset=" << ((idle_mem.kv_full_resident_bytes + idle_mem.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << " MiB\n";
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
  if (opts.show_help) { print_usage(argv[0]); return 0; }

  if (!opts.pack_mxfp4_dir.empty()) {
    const auto t0 = std::chrono::steady_clock::now();
    std::cerr << "[annul_muse] packing MXFP4 .amuse bundle on CPU -> " << opts.pack_mxfp4_dir << "\n";
    if (!kps::keel::MuseGlimmerEngine::pack_mxfp4_dir(opts.model_dir, opts.assistant_dir, opts.pack_mxfp4_dir, err)) {
      std::cerr << "[annul_muse] pack_mxfp4_dir failed: " << err << "\n";
      return 1;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[annul_muse] packed MXFP4 .amuse bundle in " << std::fixed << std::setprecision(2) << s << "s\n";
    return 0;
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  kps::keel::MuseGlimmerEngine engine;
  kps::keel::MuseInitOptions init_opts{};
  init_opts.device_ordinal = opts.device_ordinal;
  init_opts.max_ctx = opts.ctx;
  init_opts.max_batch = opts.max_batch;
  init_opts.max_slots = opts.slots;
  init_opts.slot_idle_ttl_s = opts.slot_idle_ttl_s;
  init_opts.swa_ring_cap = opts.swa_ring_cap;
  init_opts.elastic_kv = opts.elastic_kv;
  init_opts.weight_mode = opts.weight_mode;
  init_opts.hsaco_path = opts.hsaco_path;
  if (!engine.init(init_opts, err)) {
    std::cerr << "[annul_muse] init failed: " << err << "\n";
    return 1;
  }
  if (!engine.load_model_dir(opts.model_dir, err)) {
    std::cerr << "[annul_muse] load_model_dir failed: " << err << "\n";
    return 1;
  }
  if (!opts.assistant_dir.empty()) {
    if (!engine.load_dflash2_dir(opts.assistant_dir, err)) {
      std::cerr << "[annul_muse] load_dflash2_dir failed: " << err << "\n";
      return 1;
    }
    std::cerr << "[annul_muse] DFlash-2 assistant loaded (layers=" << engine.dflash2_config().n_layers
              << " block_size=" << engine.dflash2_config().block_size
              << " draft=" << opts.dflash_draft << ")\n";
  }

  kps::keel::TokenizerTable tok{};
  const std::filesystem::path tok_path = std::filesystem::path(opts.model_dir) / "tokenizer.json";
  if (std::filesystem::is_regular_file(tok_path)) {
    std::string terr;
    if (!kps::keel::load_muse_tokenizer_json(tok_path.string(), engine.arch(), tok, terr)) {
      std::cerr << "[annul_muse] warning: tokenizer load failed: " << terr << "\n";
    }
  }

  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  const auto ms = engine.memory_stats();
  std::cerr << "[annul_muse] loaded in " << std::fixed << std::setprecision(2) << load_s << "s "
            << "(backend=" << engine.backend_name()
            << " layers=" << engine.arch().n_layers << " weights=" << (ms.weight_bytes / (1024.0 * 1024.0 * 1024.0))
            << "GiB slots=" << opts.slots << " ctx=" << opts.ctx
            << " elastic_kv=" << (opts.elastic_kv ? "on" : "off")
            << " kv_reserved=" << (ms.kv_reserved_bytes / (1024.0 * 1024.0)) << "MiB"
            << " kv_resident=" << ((ms.kv_full_resident_bytes + ms.kv_swa_resident_bytes) / (1024.0 * 1024.0)) << "MiB)\n";

  if (opts.bench) return run_benchmark(engine, opts);

  if (!opts.prompt.empty() && !opts.serve) {
    if (!tok.loaded || !tok.encode_ready) {
      std::cerr << "[annul_muse] tokenizer not ready\n";
      return 1;
    }
    bool ok_e = false;
    const int32_t strength = effort_to_strength(opts.reasoning_effort, ok_e);
    const std::string formatted =
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: " + std::to_string(strength) +
        ".<|eot|><|start|>user<|message|>" + opts.prompt + "<|eot|><|start|>assistant";
    auto u64_toks = kps::keel::tokenize(tok, formatted, /*add_special=*/false, /*parse_special=*/true);
    std::vector<int32_t> ptoks;
    ptoks.reserve(u64_toks.size());
    for (auto id : u64_toks) ptoks.push_back(static_cast<int32_t>(id));

    int32_t cur = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    if (!engine.prefill_slot(0, ptoks, cur, nullptr, err)) {
      std::cerr << "[annul_muse] prefill failed: " << err << "\n";
      return 1;
    }
    const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    std::vector<uint64_t> gen_ids;
    const auto td0 = std::chrono::steady_clock::now();
    int32_t df_steps = 0, df_drafted = 0, df_accepted = 0;
    double df_draft_ms = 0.0, df_verify_ms = 0.0;
    if (engine.has_dflash2()) {
      while (static_cast<int32_t>(gen_ids.size()) < opts.max_tokens) {
        if (cur == engine.arch().eos_token_id || cur == engine.arch().eot_token_id) break;
        gen_ids.push_back(static_cast<uint64_t>(cur));
        if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) break;
        kps::keel::MuseGlimmerEngine::DFlash2StepResult sr{};
        if (!engine.dflash2_decode_step(0, cur, opts.dflash_draft, sr, err)) {
          std::cerr << "[annul_muse] dflash2 step failed: " << err << "\n";
          return 1;
        }
        ++df_steps;
        df_drafted += sr.n_drafted;
        df_accepted += sr.n_accepted;
        df_draft_ms += sr.draft_ms;
        df_verify_ms += sr.verify_ms;
        bool hit_stop = false;
        for (size_t j = 0; j + 1 < sr.committed_tokens.size(); ++j) {
          const int32_t t = sr.committed_tokens[j];
          if (t == engine.arch().eos_token_id || t == engine.arch().eot_token_id) { hit_stop = true; break; }
          gen_ids.push_back(static_cast<uint64_t>(t));
          if (static_cast<int32_t>(gen_ids.size()) >= opts.max_tokens) { hit_stop = true; break; }
        }
        if (hit_stop) break;
        cur = sr.next_anchor;
      }
    } else {
      for (int32_t i = 0; i < opts.max_tokens; ++i) {
        if (cur == engine.arch().eos_token_id || cur == engine.arch().eot_token_id) break;
        gen_ids.push_back(static_cast<uint64_t>(cur));
        const int32_t one[1] = {cur};
        if (!engine.prefill_slot(0, one, cur, nullptr, err)) {
          std::cerr << "[annul_muse] decode failed: " << err << "\n";
          return 1;
        }
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const std::string raw = kps::keel::detokenize_ids(tok, gen_ids);
    const auto parsed = parse_muse_channels(raw);
    std::cerr << "[annul_muse] prefill=" << ptoks.size() << " tok (" << pp_ms << " ms, "
              << (1000.0 * ptoks.size() / std::max(1e-3, pp_ms)) << " tok/s) | decode="
              << gen_ids.size() << " tok (" << dec_ms << " ms, "
              << (1000.0 * gen_ids.size() / std::max(1e-3, dec_ms)) << " tok/s)";
    if (df_steps > 0) {
      std::cerr << " | dflash2: steps=" << df_steps
                << " mean_tok/step=" << std::fixed << std::setprecision(2)
                << (static_cast<double>(gen_ids.size()) / df_steps)
                << " acc=" << (100.0 * df_accepted / std::max(1, df_drafted)) << "%"
                << " draft=" << (df_draft_ms / df_steps) << "ms"
                << " verify=" << (df_verify_ms / df_steps) << "ms";
    }
    std::cerr << "\n";
    if (!parsed.reasoning.empty()) std::cout << "[THINKING]\n" << parsed.reasoning << "\n[/THINKING]\n";
    std::cout << parsed.content << "\n";
    return 0;
  }

  if (opts.serve) {
    MuseScheduler sched(engine, tok, opts);
    kps::serve::HttpEdgeConfig cfg{};
    cfg.host = opts.host;
    cfg.port = opts.port;
    cfg.workers = std::min<uint64_t>(128u, std::max<uint64_t>(16u, static_cast<uint64_t>(opts.slots) * 2u + 8u));
    cfg.backlog = std::max<int>(128, static_cast<int>(cfg.workers) * 2);
    kps::serve::HttpEdge edge(cfg);

    edge.set_health_handler([&]() { return sched.health_json(); });
    edge.set_props_handler([&]() { return sched.props_json(); });
    edge.set_slots_handler([&]() { return sched.slots_json(); });
    edge.set_models_handler([&]() {
      return std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + json_escape(opts.alias) +
             "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}";
    });

    edge.set_chat_handler([&](const std::string& json_body) -> kps::serve::ChatPathResult {
      kps::serve::ChatPathResult res{};
      ParsedChatRequest req{};
      try {
        req = parse_openai_chat_request(json_body, opts);
      } catch (const std::exception& ex) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"" + json_escape(ex.what()) + "\"}}";
        return res;
      }

      if (!tok.loaded || !tok.encode_ready) {
        res.http_status = 500;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"tokenizer not ready\"}}";
        return res;
      }

      auto u64_toks = kps::keel::tokenize(tok, req.prompt_str, /*add_special=*/false, /*parse_special=*/true);
      std::vector<int32_t> ptoks;
      ptoks.reserve(u64_toks.size());
      for (auto id : u64_toks) ptoks.push_back(static_cast<int32_t>(id));
      if (static_cast<int32_t>(ptoks.size()) >= opts.ctx) {
        res.http_status = 400;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"prompt exceeds max_ctx\"}}";
        return res;
      }

      const std::string comp_id = "chatcmpl-muse-" + std::to_string(g_completion_seq.fetch_add(1));
      const size_t prompt_tok_count = ptoks.size();
      const bool want_stream = req.stream;
      auto job = std::make_shared<MuseJob>(comp_id, std::move(ptoks), std::move(req));
      sched.enqueue(job);

      if (want_stream) {
        res.http_status = 200;
        res.stream = std::make_shared<MuseJobSseStream>(std::move(job));
        return res;
      }

      {
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return job->finished; });
      }
      if (job->failed) {
        res.http_status = job->http_status;
        res.is_error = true;
        res.body = "{\"error\":{\"message\":\"" + json_escape(job->error_msg) + "\"}}";
        return res;
      }

      const std::string raw = kps::keel::detokenize_ids(tok, job->gen_ids);
      auto parsed = parse_muse_channels(raw);
      std::string finish_reason = job->finish_reason;
      if (!job->req.stop_seqs.empty()) {
        if (check_stop_hit(parsed.content, job->req.stop_seqs)) finish_reason = "stop";
      }
      if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

      std::ostringstream oss;
      oss << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"model\":\""
          << json_escape(opts.alias) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
      if (parsed.content.empty() && !parsed.tool_calls.empty()) {
        oss << "\"content\":null";
      } else {
        oss << "\"content\":\"" << json_escape(parsed.content) << "\"";
      }
      if (!parsed.reasoning.empty()) {
        oss << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning) << "\"";
      }
      if (!parsed.tool_calls.empty()) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
          if (i > 0) oss << ",";
          oss << "{\"id\":\"call_muse_" << i << "\",\"type\":\"function\",\"function\":{\"name\":\""
              << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
              << json_escape(parsed.tool_calls[i].arguments) << "\"}}";
        }
        oss << "]";
      }
      oss << "},\"finish_reason\":\"" << finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
          << prompt_tok_count << ",\"completion_tokens\":" << job->gen_ids.size()
          << ",\"total_tokens\":" << (prompt_tok_count + job->gen_ids.size())
          << ",\"prompt_tokens_details\":{\"cached_tokens\":" << job->cached_toks << "}}}";
      res.http_status = 200;
      res.body = oss.str();
      return res;
    });

    g_active_edge.store(&edge, std::memory_order_release);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::cerr << "[annul_muse] listening on http://" << opts.host << ":" << opts.port
              << " (workers=" << cfg.workers << " slots=" << opts.slots << ")\n";
    std::string edge_err;
    if (!edge.start(&edge_err)) {
      std::cerr << "[annul_muse] server failed: " << edge_err << "\n";
      sched.stop();
      return 1;
    }
    edge.serve_forever();
    edge.stop();
    sched.stop();
    return 0;
  }

  return 0;
}
