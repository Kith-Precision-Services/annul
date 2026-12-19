// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Catalyst-AQL Mistral 5 Nano / Flash ("NemoChonk") CLI & Server.
// Direct /dev/kfd user-mode AQL execution: zero llama.cpp, zero ggml, zero ROCm/HIP/HSA linkage.
// Supports elastic demand-backed multi-concurrency up to 1M context, continuous batched decode,
// chunked prefill interleaving, exact full-prefix multi-turn KV/GDP reuse, idle TTL reclaim to
// 0.0 MiB, native Mistral 5 thinking/tool-call template & SSE streaming, and exact sampling.

#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/native_json_wire.hpp"
#include "kps/serve/tool_name_trie.hpp"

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
#include <vector>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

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
  int32_t prefill_chunk{512};
  int32_t slots{8};
  int32_t slot_idle_ttl_s{1800};
  int32_t min_free_ram_mib{8192};
  int32_t device_ordinal{0};
  int32_t mtp_depth{3};
  int32_t warm_mtp_max_tokens{32};
  bool warm_mtp{true};
  bool elastic_kv{true};
  std::string prompt;
  std::vector<int32_t> tokens;
  int32_t max_tokens{8192};
  int32_t dump_logits{0};
  bool bench{false};
  bool serve{false};
  bool show_help{false};
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <gguf-path> [options]\n"
      << "Options:\n"
      << "  --model <path>            Path to NemoChonk MXFP4+MTP GGUF\n"
      << "  --hsaco <path>            Path to Catalyst-AQL nemochonk_gfx1151.hsaco\n"
      << "  --ctx <N>                 Max context length per slot (default: 8192; up to 1048576)\n"
      << "  --max-batch <N>           Max prefill chunk rows in engine (default: 512)\n"
      << "  --prefill-chunk <N>       Interleaved prefill chunk rows (default: 512)\n"
      << "  --slots <1..64>           Concurrent elastic family slots (default: 8)\n"
      << "  --slot-idle-ttl-s <N>     Idle seconds before reclaiming KV+GDP to 0 MiB (default: 1800; 0=immediate)\n"
      << "  --min-free-ram-mib <N>    Early-evict oldest cached slot below this MemAvailable MiB (default: 8192)\n"
      << "  --device <ordinal>        GPU device ordinal (default: 0)\n"
      << "  --mtp-depth <0..3>        Built-in MTP draft depth for single-slot greedy (default: 3; 0 disables)\n"
      << "  --warm-mtp-tokens <N>     Max trailing prompt tokens warmed into MTP KV (default: 32)\n"
      << "  --no-warm-mtp             Skip warming MTP KV cache on prompt prefill\n"
      << "  --elastic-kv              Demand-backed reclaimable KV bands (default: on)\n"
      << "  --no-elastic-kv           Eagerly allocate full --ctx KV cache up front\n"
      << "  --prompt <text>           Run greedy generation on prompt text\n"
      << "  --tokens <id,id,...>      Run greedy generation on exact token IDs\n"
      << "  --max-tokens <N>          Max tokens to generate (default: 8192)\n"
      << "  --dump-logits <K>         Print top-K logits after prefill for parity verification\n"
      << "  --bench                   Run pp128/pp512/pp2048/tg64 plain + MTP + multi-slot benchmark suite\n"
      << "  --serve                   Start OpenAI-compatible HTTP server\n"
      << "  --host <ip>               Server listen IP (default: 127.0.0.1)\n"
      << "  --port <port>             Server listen port (default: 8145)\n"
      << "  --alias <name>            Served model alias (default: mistral5-nano)\n"
      << "  -h, --help                Show this message\n";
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
    } else if (arg == "--prefill-chunk") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 16 || n > 8192) { err = "invalid --prefill-chunk"; return false; }
      opts.prefill_chunk = static_cast<int32_t>(n);
    } else if (arg == "--slots") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 1 || n > 64) { err = "invalid --slots (1..64)"; return false; }
      opts.slots = static_cast<int32_t>(n);
    } else if (arg == "--slot-idle-ttl-s") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 86400) { err = "invalid --slot-idle-ttl-s"; return false; }
      opts.slot_idle_ttl_s = static_cast<int32_t>(n);
    } else if (arg == "--min-free-ram-mib") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 1048576) { err = "invalid --min-free-ram-mib"; return false; }
      opts.min_free_ram_mib = static_cast<int32_t>(n);
    } else if (arg == "--device") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0) { err = "invalid --device"; return false; }
      opts.device_ordinal = static_cast<int32_t>(n);
    } else if (arg == "--mtp-depth") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 3) { err = "invalid --mtp-depth (0..3)"; return false; }
      opts.mtp_depth = static_cast<int32_t>(n);
    } else if (arg == "--warm-mtp-tokens") {
      int64_t n = 0;
      if (!parse_i64(need_val(arg), n) || n < 0 || n > 4096) { err = "invalid --warm-mtp-tokens"; return false; }
      opts.warm_mtp_max_tokens = static_cast<int32_t>(n);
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
  opts.prefill_chunk = std::min(opts.prefill_chunk, opts.max_batch);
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
#if defined(__linux__)
  std::ifstream ifs("/proc/meminfo");
  std::string key;
  size_t val_kib = 0;
  std::string unit;
  while (ifs >> key >> val_kib >> unit) {
    if (key == "MemAvailable:") return val_kib * 1024u;
  }
#elif defined(__APPLE__)
  mach_port_t host = mach_host_self();
  vm_size_t page_size = 0;
  if (host_page_size(host, &page_size) == KERN_SUCCESS) {
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
      const uint64_t avail_pages =
          static_cast<uint64_t>(vm_stat.free_count) +
          static_cast<uint64_t>(vm_stat.inactive_count) +
          static_cast<uint64_t>(vm_stat.speculative_count) +
          static_cast<uint64_t>(vm_stat.purgeable_count);
      return static_cast<size_t>(avail_pages * static_cast<uint64_t>(page_size));
    }
  }
#endif
  return std::numeric_limits<size_t>::max();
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
  ToolChoiceMode tool_choice{ToolChoiceMode::Auto};
  std::string forced_tool_name;
  std::vector<std::string> offered_tool_names;
  std::vector<std::string> stop;

  bool tool_name_trie_active() const noexcept {
    return tool_choice != ToolChoiceMode::None && !offered_tool_names.empty();
  }
  bool needs_tool_enforcement() const noexcept {
    return tool_choice != ToolChoiceMode::Auto || !offered_tool_names.empty();
  }
};

int32_t sample_logits_host(const std::vector<float>& logits, const SamplingParams& sp, std::mt19937_64& rng) {
  const int32_t V = static_cast<int32_t>(logits.size());
  if (V <= 0) return 0;
  int32_t best_idx = 0;
  double max_l = static_cast<double>(logits[0]);
  for (int32_t i = 1; i < V; ++i) {
    const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
    if (li > max_l) {
      max_l = li;
      best_idx = i;
    }
  }
  if (sp.temperature <= 0.0 || sp.min_p >= 1.0 || !std::isfinite(max_l)) {
    return best_idx;
  }
  const double inv_t = 1.0 / sp.temperature;
  std::vector<int32_t> cand;
  if (sp.min_p > 0.0) {
    // p < min_p * max_p <=> exp((li - max_l) / T) < min_p (max_p unnormalized = exp(0) = 1.0).
    const double logit_floor = max_l + sp.temperature * std::log(sp.min_p) - 1e-6;
    for (int32_t i = 0; i < V; ++i) {
      const double li = static_cast<double>(logits[static_cast<size_t>(i)]);
      if (std::isfinite(li) && li >= logit_floor && std::exp((li - max_l) * inv_t) >= sp.min_p) {
        cand.push_back(i);
      }
    }
    if (cand.empty()) return best_idx;
  } else {
    cand.reserve(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
      if (std::isfinite(logits[static_cast<size_t>(i)])) cand.push_back(i);
    }
    if (cand.empty()) return best_idx;
  }
  auto cmp_desc = [&](int32_t a, int32_t b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; };
  if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < cand.size()) {
    std::partial_sort(cand.begin(), cand.begin() + sp.top_k, cand.end(), cmp_desc);
    cand.resize(static_cast<size_t>(sp.top_k));
  } else if (sp.top_p > 0.0 && sp.top_p < 1.0 && cand.size() > 1) {
    std::sort(cand.begin(), cand.end(), cmp_desc);
  }
  if (cand.size() == 1) return cand[0];
  std::vector<double> probs(cand.size());
  double sum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) {
    const double p = std::exp((static_cast<double>(logits[static_cast<size_t>(cand[i])]) - max_l) * inv_t);
    probs[i] = p;
    sum += p;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) return best_idx;
  size_t keep = cand.size();
  if (sp.top_p > 0.0 && sp.top_p < 1.0) {
    double cum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += probs[i] / sum;
      if (cum >= sp.top_p) {
        keep = i + 1;
        break;
      }
    }
    sum = 0.0;
    for (size_t i = 0; i < keep; ++i) sum += probs[i];
  }
  std::uniform_real_distribution<double> u(0.0, sum);
  double r = u(rng);
  for (size_t i = 0; i < keep; ++i) {
    r -= probs[i];
    if (r <= 0.0) return cand[i];
  }
  return cand[keep - 1];
}

// Clean-room renderer matching Mistral 5 Nano's GGUF chat_template.
bool render_mistral5_request(
    std::string_view json_body,
    int32_t default_max_tokens,
    std::string& out_prompt,
    SamplingParams& out_sp,
    std::string& out_err) {
  namespace jw = kps::serve::native_json_wire;
  out_prompt.clear();
  out_sp = SamplingParams{};
  out_sp.max_tokens = default_max_tokens;
  try {
    auto root = jw::object(json_body);
    if (auto it = root.find("max_tokens"); it != root.end() && it->second != "null") {
      out_sp.max_tokens = static_cast<int32_t>(jw::unsigned_integer(it->second, "max_tokens"));
    } else if (auto it2 = root.find("max_completion_tokens"); it2 != root.end() && it2->second != "null") {
      out_sp.max_tokens = static_cast<int32_t>(jw::unsigned_integer(it2->second, "max_completion_tokens"));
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
    std::string tools_block;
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
          tools_block = "[AVAILABLE_TOOLS][" + entries + "][/AVAILABLE_TOOLS]";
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
    std::string tool_choice_sys;
    if (out_sp.tool_choice == ToolChoiceMode::None && had_tools_field) {
      tool_choice_sys = "[SYSTEM_PROMPT]Do not call any tools; reply directly to the user.[/SYSTEM_PROMPT]";
    } else if (out_sp.tool_choice == ToolChoiceMode::Required) {
      tool_choice_sys = "[SYSTEM_PROMPT]You MUST call at least one of the available tools in your response.[/SYSTEM_PROMPT]";
    } else if (out_sp.tool_choice == ToolChoiceMode::Named) {
      tool_choice_sys = "[SYSTEM_PROMPT]You MUST call the tool \"" + out_sp.forced_tool_name +
                        "\" in your response.[/SYSTEM_PROMPT]";
    }

    std::string settings_block = "[MODEL_SETTINGS]{";
    if (!json_schema_raw.empty()) {
      settings_block += "\"json_schema\": " + json_schema_raw + ", ";
    }
    settings_block += "\"reasoning_effort\": \"" + out_sp.reasoning_effort + "\"}[/MODEL_SETTINGS]";

    auto extract_content = [&](std::string_view raw, const std::string& role, bool& had_text) -> std::string {
      if (raw.empty() || raw == "null") return "";
      std::string out;
      std::string sep = had_text ? "\n\n" : "";
      if (raw.front() == '"') {
        std::string s = jw::string(raw);
        if (!s.empty()) {
          out += sep + s;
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
              out += sep + t;
              sep.clear();
              had_text = true;
            }
          } else if (ptype == "thinking" && role == "assistant" && p.count("thinking") && p["thinking"] != "null") {
            out += "[THINK]" + jw::string(p["thinking"]);
            bool closed = true;
            if (auto cit = p.find("closed"); cit != p.end() && cit->second != "null") {
              closed = parse_json_bool(cit->second, "closed");
            }
            if (closed) out += "[/THINK]";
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
    std::vector<std::tuple<std::string, std::string, std::string>> pending_calls;
    std::vector<std::pair<std::string, std::string>> pending_results;  // tool_call_id, content

    for (size_t i = 0; i < msgs.size(); ++i) {
      const auto& m = msgs[i];
      const bool first = (i == 0) || (msgs[i - 1].role != m.role);
      const bool last = (i + 1 == msgs.size()) || (msgs[i + 1].role != m.role);
      if (first || m.role == "system" || m.role == "developer") had_text = false;
      if (m.role == "system" || m.role == "developer") {
        out_prompt += "[SYSTEM_PROMPT]" + extract_content(m.content_raw, m.role, had_text) + "[/SYSTEM_PROMPT]";
      } else if (m.role == "user") {
        if (first_user) {
          first_user = false;
          out_prompt += tool_choice_sys;
          out_prompt += tools_block;
          out_prompt += settings_block;
        }
        if (first) out_prompt += "[INST]";
        out_prompt += extract_content(m.content_raw, m.role, had_text);
        if (last) out_prompt += "[/INST]";
      } else if (m.role == "assistant") {
        if (!m.reasoning_content.empty()) {
          out_prompt += "[THINK]" + m.reasoning_content + "[/THINK]";
          had_text = false;
        }
        out_prompt += extract_content(m.content_raw, m.role, had_text);
        if (first) pending_calls.clear();
        for (const auto& c : m.tool_calls) pending_calls.push_back(c);
        if (last) {
          for (const auto& [cid, cname, cargs] : pending_calls) {
            out_prompt += "[TOOL_CALLS]" + cname + "[ARGS]" + (cargs.empty() ? "{}" : cargs);
          }
          if (!m.prefix) out_prompt += "</s>";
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
              if (rid == cid) out_prompt += "[TOOL_RESULTS]" + rtxt + "[/TOOL_RESULTS]";
            }
          }
          for (const auto& [rid, rtxt] : pending_results) {
            const bool matched = !rid.empty() &&
                                 std::find(matched_ids.begin(), matched_ids.end(), rid) != matched_ids.end();
            if (!matched) out_prompt += "[TOOL_RESULTS]" + rtxt + "[/TOOL_RESULTS]";
          }
          pending_results.clear();
          pending_calls.clear();
        }
      } else {
        throw std::runtime_error("unsupported message role: " + m.role);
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
    const std::string* usage_json = nullptr) {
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
  oss << "}\n\n";
  return oss.str();
}

std::string build_usage_json(size_t prompt_toks, size_t cached_toks, size_t comp_toks) {
  std::ostringstream oss;
  oss << "{\"prompt_tokens\":" << prompt_toks
      << ",\"completion_tokens\":" << comp_toks
      << ",\"total_tokens\":" << (prompt_toks + comp_toks)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_toks << "}}";
  return oss.str();
}

struct NanoRequest {
  std::string id;
  int64_t created{0};
  std::vector<int32_t> prompt_tokens;
  SamplingParams sp;
  std::function<bool()> transport_cancelled;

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
  std::string final_content;
  std::string final_reasoning;
  std::vector<ParsedToolCall> final_tool_calls;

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
  explicit NanoSseStream(std::shared_ptr<NanoRequest> req) : req_(std::move(req)) {}
  bool next(std::string* sse_event) override {
    std::unique_lock<std::mutex> lk(req_->mu);
    req_->cv.wait(lk, [&]() {
      return !req_->sse_queue.empty() || req_->done || req_->cancelled.load(std::memory_order_acquire);
    });
    if (!req_->sse_queue.empty()) {
      *sse_event = std::move(req_->sse_queue.front());
      req_->sse_queue.pop_front();
      return true;
    }
    return false;
  }
  void cancel() override {
    req_->cancelled.store(true, std::memory_order_release);
    req_->cv.notify_all();
  }
 private:
  std::shared_ptr<NanoRequest> req_;
};

// Continuous multi-slot scheduler owning NemoChonkAqlEngine exclusively!
class NanoScheduler {
 public:
  NanoScheduler(kps::keel::NemoChonkAqlEngine& engine,
                const kps::keel::TokenizerTable& tok,
                const CliOptions& opts)
      : engine_(engine), tok_(tok), opts_(opts) {
    special_.think_open = find_special_id(tok_, "[THINK]");
    special_.think_close = find_special_id(tok_, "[/THINK]");
    special_.tool_calls = find_special_id(tok_, "[TOOL_CALLS]");
    special_.args = find_special_id(tok_, "[ARGS]");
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

  std::shared_ptr<NanoRequest> submit(
      std::vector<int32_t> prompt_tokens,
      SamplingParams sp,
      std::function<bool()> transport_cancelled) {
    auto req = std::make_shared<NanoRequest>();
    const uint64_t seq = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    req->id = "chatcmpl-nc-" + std::to_string(seq);
    req->created = unix_now_s();
    req->prompt_tokens = std::move(prompt_tokens);
    req->sp = std::move(sp);
    req->transport_cancelled = std::move(transport_cancelled);
    {
      std::lock_guard<std::mutex> lk(mu_);
      queue_.push_back(req);
    }
    cv_.notify_one();
    return req;
  }

  std::string health_json() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model\":\"" << json_escape(opts_.alias)
        << "\",\"backend\":\"" << engine_.backend_name() << "\""
        << ",\"mtp\":" << (engine_.has_mtp() ? "true" : "false")
        << ",\"mtp_depth\":" << (engine_.has_mtp() ? opts_.mtp_depth : 0)
        << ",\"elastic_kv\":" << (engine_.elastic_kv_enabled() ? "true" : "false")
        << ",\"max_ctx\":" << opts_.ctx
        << ",\"max_slots\":" << snap_.max_slots
        << ",\"slots_active\":" << snap_.slots_active
        << ",\"slots_cached\":" << snap_.slots_cached
        << ",\"slots_idle\":" << snap_.slots_idle
        << ",\"slot_idle_ttl_s\":" << opts_.slot_idle_ttl_s
        << ",\"prefill_chunk\":" << opts_.prefill_chunk
        << ",\"kv_reserved_bytes\":" << snap_.kv_reserved
        << ",\"kv_resident_bytes\":" << snap_.kv_resident
        << ",\"gdp_resident_bytes\":" << snap_.gdp_resident
        << ",\"checkpoint_bytes\":" << snap_.checkpoint_bytes
        << ",\"idx_scores_bytes\":" << snap_.idx_scores
        << ",\"mem_available_bytes\":" << snap_.mem_available
        << ",\"total_requests\":" << snap_.total_requests
        << ",\"cache_hits\":" << snap_.cache_hits
        << ",\"partial_cache_hits\":" << snap_.partial_cache_hits
        << ",\"pressure_evictions\":" << snap_.pressure_evictions << "}";
    return oss.str();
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
          << ",\"total_requests\":" << s.total_requests << "}";
    }
    oss << "]";
    return oss.str();
  }

  std::string props_json() const {
    std::ostringstream oss;
    oss << "{\"model_alias\":\"" << json_escape(opts_.alias)
        << "\",\"total_slots\":" << engine_.max_slots()
        << ",\"default_generation_settings\":{\"n_ctx\":" << opts_.ctx
        << ",\"n_predict\":" << opts_.max_tokens
        << ",\"temperature\":1.0,\"top_p\":1.0,\"min_p\":0.005,\"top_k\":0}"
        << ",\"honoured_params\":[\"temperature\",\"top_p\",\"min_p\",\"top_k\",\"seed\","
           "\"max_tokens\",\"max_completion_tokens\",\"stop\",\"stream\","
           "\"stream_options.include_usage\",\"reasoning_effort\","
           "\"chat_template_kwargs.reasoning_effort\",\"enable_thinking\","
           "\"chat_template_kwargs.enable_thinking\",\"thinking\","
           "\"tools\",\"tool_choice\",\"response_format\"]"
        << ",\"reasoning_efforts\":[\"low\",\"high\",\"max\"]"
        << ",\"supports_tools\":true,\"supports_stream\":true,\"supports_sampling\":true"
        << ",\"supports_vision\":false,\"mtp_with_sampling\":false"
        << ",\"elastic_kv\":" << (engine_.elastic_kv_enabled() ? "true" : "false") << "}";
    return oss.str();
  }

  std::string models_json() const {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(opts_.alias)
        << "\",\"object\":\"model\",\"owned_by\":\"annul\",\"max_model_len\":" << opts_.ctx << "}]}";
    return oss.str();
  }

 private:
  struct NanoSpecialTokens {
    int32_t think_open{-1};
    int32_t think_close{-1};
    int32_t tool_calls{-1};
    int32_t args{-1};
  };

  static int32_t find_special_id(const kps::keel::TokenizerTable& tok, std::string_view piece) {
    if (!tok.loaded) return -1;
    if (auto it = tok.piece_to_id.find(std::string(piece)); it != tok.piece_to_id.end()) {
      return static_cast<int32_t>(it->second);
    }
    return -1;
  }

  enum class SlotPhase { Idle, Cached, Prefill, Decode };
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

  struct SlotRuntime {
    SlotPhase phase{SlotPhase::Idle};
    std::vector<int32_t> cached_tokens;
    std::vector<int32_t> ckpt_tokens;
    std::chrono::steady_clock::time_point last_active{std::chrono::steady_clock::now()};
    uint64_t cache_hits{0};
    uint64_t total_requests{0};

    std::shared_ptr<NanoRequest> req;
    std::unique_ptr<NanoStreamParser> parser;
    std::mt19937_64 rng;
    size_t prefill_off{0};
    int32_t next_tok{0};
    bool role_sent{false};

    TcState tc_state{TcState::Unconstrained};
    kps::serve::ToolNameTrie tc_trie;
    int32_t tc_trie_node{0};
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
    size_t idx_scores{0};
    size_t mem_available{0};
    uint64_t total_requests{0};
    uint64_t cache_hits{0};
    uint64_t partial_cache_hits{0};
    uint64_t pressure_evictions{0};
    std::vector<SlotSnap> slots;
  };

  void refresh_snapshot() {
    const auto now = std::chrono::steady_clock::now();
    Snapshot sn{};
    sn.max_slots = engine_.max_slots();
    sn.idx_scores = engine_.idx_scores_bytes();
    sn.kv_reserved = engine_.total_kv_reserved_bytes();
    sn.kv_resident = engine_.total_kv_resident_bytes();
    sn.gdp_resident = engine_.total_gdp_resident_bytes();
    sn.checkpoint_bytes = engine_.total_checkpoint_bytes();
    sn.mem_available = host_mem_available_bytes();
    sn.partial_cache_hits = partial_cache_hits_;
    sn.pressure_evictions = pressure_evictions_;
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

  void finish_slot(int32_t sid, const std::string& finish_reason) {
    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.req && s.parser) {
      const ParseDelta tail = s.parser->finish();
      emit_delta_sse(s, tail);
      std::string fr = finish_reason;
      if (s.parser->saw_tool_call() && fr == "stop") fr = "tool_calls";
      if (s.req->sp.stream) {
        if (s.req->sp.include_usage) {
          const std::string uj = build_usage_json(s.req->prompt_tokens.size(), s.req->cached_tokens, s.req->generated_tokens);
          s.req->push_sse(build_sse_chunk(s.req->id, s.req->created, opts_.alias, "{}", fr.c_str(), &uj));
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
    s.req.reset();
    s.parser.reset();
    s.role_sent = false;
    s.prefill_off = 0;
    s.tc_state = TcState::Unconstrained;
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    s.last_active = std::chrono::steady_clock::now();
    if (opts_.slot_idle_ttl_s == 0) {
      engine_.reset_slot(sid);
      s.cached_tokens.clear();
      s.ckpt_tokens.clear();
      s.phase = SlotPhase::Idle;
    } else if (!s.cached_tokens.empty()) {
      s.phase = SlotPhase::Cached;
    } else {
      engine_.reset_slot(sid);
      s.ckpt_tokens.clear();
      s.phase = SlotPhase::Idle;
    }
  }

  void fail_slot(int32_t sid, const std::string& err, int http_status = 500) {
    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.req) {
      if (s.req->sp.stream) {
        s.req->push_sse("data: {\"error\":{\"message\":\"" + json_escape(err) +
                        "\",\"code\":" + std::to_string(http_status) + "}}\n\n");
        s.req->push_sse("data: [DONE]\n\n");
      }
      s.req->mark_error(err, http_status);
    }
    s.req.reset();
    s.parser.reset();
    s.role_sent = false;
    s.tc_state = TcState::Unconstrained;
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    engine_.reset_slot(sid);
    s.cached_tokens.clear();
    s.ckpt_tokens.clear();
    s.phase = SlotPhase::Idle;
    s.last_active = std::chrono::steady_clock::now();
  }

  bool try_evict_lru_cached(int32_t exclude_sid = -1) {
    int32_t victim = -1;
    auto oldest = std::chrono::steady_clock::time_point::max();
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (static_cast<int32_t>(i) == exclude_sid) continue;
      const auto& s = slots_[i];
      if (s.phase == SlotPhase::Cached && s.last_active < oldest) {
        oldest = s.last_active;
        victim = static_cast<int32_t>(i);
      }
    }
    if (victim < 0) return false;
    engine_.reset_slot(victim);
    slots_[static_cast<size_t>(victim)].cached_tokens.clear();
    slots_[static_cast<size_t>(victim)].ckpt_tokens.clear();
    slots_[static_cast<size_t>(victim)].phase = SlotPhase::Idle;
    ++pressure_evictions_;
    return true;
  }

  void enforce_memory_pressure(int32_t exclude_sid = -1) {
    if (opts_.min_free_ram_mib <= 0) return;
    const size_t min_bytes = static_cast<size_t>(opts_.min_free_ram_mib) << 20;
    while (host_mem_available_bytes() < min_bytes) {
      if (!try_evict_lru_cached(exclude_sid)) break;
    }
  }

  void mask_eog_logits(std::vector<float>& logits) const {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (uint64_t eog : tok_.eog_ids) {
      if (eog < logits.size()) logits[static_cast<size_t>(eog)] = neg_inf;
    }
  }

  static void mask_token_logit(std::vector<float>& logits, int32_t tid) {
    if (tid >= 0 && static_cast<size_t>(tid) < logits.size()) {
      logits[static_cast<size_t>(tid)] = -std::numeric_limits<float>::infinity();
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
    if (mode == ToolChoiceMode::None) {
      mask_token_logit(logits, special_.tool_calls);
      return sample_logits_host(logits, s.req->sp, s.rng);
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    switch (s.tc_state) {
      case TcState::Unconstrained:
        return sample_logits_host(logits, s.req->sp, s.rng);
      case TcState::AutoWatch: {
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        if (tid == special_.think_open && special_.think_close >= 0) {
          s.tc_state = TcState::InThinkAuto;
        } else if (tid == special_.tool_calls) {
          s.tc_state = TcState::InToolName;
          s.tc_trie_node = 0;
        }
        return tid;
      }
      case TcState::InThinkAuto: {
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        if (tid == special_.think_close) s.tc_state = TcState::AutoWatch;
        return tid;
      }
      case TcState::AwaitStart: {
        // Restrict token 0 to {[THINK], [TOOL_CALLS]} so plain text or EOS cannot slip out.
        for (size_t i = 0; i < logits.size(); ++i) {
          const int32_t id = static_cast<int32_t>(i);
          if (id != special_.think_open && id != special_.tool_calls) logits[i] = neg_inf;
        }
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        if (tid == special_.think_open) {
          s.tc_state = TcState::InThink;
        } else {
          s.tc_state = TcState::InToolName;
          s.tc_trie_node = 0;
        }
        return tid;
      }
      case TcState::InThink: {
        mask_eog_logits(logits);
        mask_token_logit(logits, special_.tool_calls);
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        if (tid == special_.think_close) s.tc_state = TcState::ForceToolCalls;
        return tid;
      }
      case TcState::ForceToolCalls: {
        s.tc_state = TcState::InToolName;
        s.tc_trie_node = 0;
        return special_.tool_calls;
      }
      case TcState::InToolName: {
        if (!s.tc_trie.mask_logits(s.tc_trie_node, logits)) {
          s.tc_state = TcState::InToolArgs;
          s.tc_trie_node = 0;
          return special_.args;
        }
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        const int32_t next = s.tc_trie.step(s.tc_trie_node, tid);
        if (next < 0 || s.tc_trie.is_terminal(next)) {
          s.tc_state = TcState::InToolArgs;
          s.tc_trie_node = 0;
        } else {
          s.tc_trie_node = next;
        }
        return tid;
      }
      case TcState::InToolArgs: {
        const bool missing = missing_tool_call_args(s);
        if (mode == ToolChoiceMode::Named || missing) mask_token_logit(logits, special_.tool_calls);
        if (missing) mask_eog_logits(logits);
        const int32_t tid = sample_logits_host(logits, s.req->sp, s.rng);
        if (tid == special_.tool_calls) {
          s.tc_state = TcState::InToolName;
          s.tc_trie_node = 0;
        }
        return tid;
      }
    }
    return sample_logits_host(logits, s.req->sp, s.rng);
  }

  void init_tool_choice_state(SlotRuntime& s) const {
    s.tc_trie.clear();
    s.tc_trie_node = 0;
    const auto mode = s.req->sp.tool_choice;
    if (s.req->sp.tool_name_trie_active()) {
      (void)build_tool_name_trie(s.req->sp, s.tc_trie);
    }
    if (mode == ToolChoiceMode::Required || mode == ToolChoiceMode::Named) {
      if (s.req->sp.thinking_disabled || special_.think_open < 0 || special_.think_close < 0) {
        s.tc_state = TcState::ForceToolCalls;
      } else {
        s.tc_state = TcState::AwaitStart;
      }
    } else if (mode == ToolChoiceMode::Auto && !s.tc_trie.empty()) {
      s.tc_state = TcState::AutoWatch;
    } else {
      s.tc_state = TcState::Unconstrained;
    }
  }

  bool handle_emitted_token(int32_t sid, int32_t tid, bool& done_out) {
    done_out = false;
    auto& s = slots_[static_cast<size_t>(sid)];
    if (kps::keel::is_eog(tok_, static_cast<uint64_t>(tid))) {
      finish_slot(sid, "stop");
      done_out = true;
      return true;
    }
    ++s.req->generated_tokens;
    const std::string piece = kps::keel::token_to_piece(tok_, static_cast<uint64_t>(tid), /*special=*/true);
    const ParseDelta pd = s.parser->feed(piece);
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

  // Match full cached_tokens first; otherwise fall back to saved prompt-end GDP checkpoint
  // so stripped assistant thinking on Turn N+1 still reuses the entire prior prompt KV+GDP!
  int32_t pick_slot_for(const std::vector<int32_t>& prompt, size_t& out_lcp, bool& out_use_ckpt) {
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
        if (s.last_active < lru_time) {
          lru_time = s.last_active;
          lru_cached = static_cast<int32_t>(i);
        }
        const size_t csz = s.cached_tokens.size();
        if (csz > 0 && csz < prompt.size() && csz > best_prefix_len) {
          if (std::equal(s.cached_tokens.begin(), s.cached_tokens.end(), prompt.begin())) {
            best_prefix_len = csz;
            best_prefix_sid = static_cast<int32_t>(i);
            best_use_ckpt = false;
          }
        }
        const size_t ksz = s.ckpt_tokens.size();
        if (ksz > 0 && ksz < prompt.size() && ksz > best_prefix_len &&
            engine_.slot_checkpoint_bytes(static_cast<int32_t>(i)) > 0) {
          if (std::equal(s.ckpt_tokens.begin(), s.ckpt_tokens.end(), prompt.begin())) {
            best_prefix_len = ksz;
            best_prefix_sid = static_cast<int32_t>(i);
            best_use_ckpt = true;
          }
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
      const auto now = std::chrono::steady_clock::now();
      bool any_live = false;
      for (size_t i = 0; i < slots_.size(); ++i) {
        auto& s = slots_[i];
        if (s.phase == SlotPhase::Cached) {
          const double idle_s = std::chrono::duration<double>(now - s.last_active).count();
          if (idle_s >= static_cast<double>(opts_.slot_idle_ttl_s)) {
            engine_.reset_slot(static_cast<int32_t>(i));
            s.cached_tokens.clear();
            s.ckpt_tokens.clear();
            s.phase = SlotPhase::Idle;
          } else {
            any_live = true;
          }
        } else if (s.phase != SlotPhase::Idle) {
          any_live = true;
        }
      }
      enforce_memory_pressure();
      if (!any_live && engine_.idx_scores_bytes() > 0) {
        engine_.release_idx_scores_if_idle();
      }

      // 2. Admit queued requests into available slots
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (!any_live && queue_.empty() && !stop_) {
          refresh_snapshot();
          cv_.wait_for(lk, std::chrono::milliseconds(500));
        }
        if (stop_ && queue_.empty() && !any_live) break;
        while (!queue_.empty()) {
          auto& front = queue_.front();
          if (is_req_cancelled(front)) {
            front->mark_done("stop");
            queue_.pop_front();
            continue;
          }
          size_t lcp = 0;
          bool use_ckpt = false;
          const int32_t sid = pick_slot_for(front->prompt_tokens, lcp, use_ckpt);
          if (sid < 0) break;
          auto req = std::move(front);
          queue_.pop_front();
          auto& s = slots_[static_cast<size_t>(sid)];
          if (lcp == 0) {
            enforce_memory_pressure(sid);
            engine_.reset_slot(sid);
            s.cached_tokens.clear();
            s.ckpt_tokens.clear();
          } else if (use_ckpt) {
            int32_t restored_pos = 0;
            if (engine_.restore_slot_checkpoint(sid, restored_pos) &&
                static_cast<size_t>(restored_pos) == lcp) {
              s.cached_tokens = s.ckpt_tokens;
              s.cache_hits++;
              ++partial_cache_hits_;
            } else {
              lcp = 0;
              engine_.reset_slot(sid);
              s.cached_tokens.clear();
              s.ckpt_tokens.clear();
            }
          } else {
            s.cache_hits++;
          }
          s.total_requests++;
          s.req = std::move(req);
          s.req->cached_tokens = lcp;
          s.parser = std::make_unique<NanoStreamParser>(s.req->sp.stop, s.req->id);
          if (s.req->sp.seeded) s.rng.seed(s.req->sp.seed);
          else s.rng.seed(std::random_device{}());
          s.prefill_off = lcp;
          s.next_tok = 0;
          s.role_sent = false;
          init_tool_choice_state(s);
          s.phase = SlotPhase::Prefill;
          s.last_active = std::chrono::steady_clock::now();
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

      // 4. Advance ONE interleaved prefill chunk (never starves active decodes!)
      if (!prefill_sids.empty()) {
        const int32_t sid = prefill_sids[0];
        auto& s = slots_[static_cast<size_t>(sid)];
        engine_.select_slot(sid);
        const size_t rem = s.req->prompt_tokens.size() - s.prefill_off;
        const size_t chunk = std::min<size_t>(rem, static_cast<size_t>(opts_.prefill_chunk));
        const bool is_last = (s.prefill_off + chunk == s.req->prompt_tokens.size());
        std::span<const int32_t> cspan(s.req->prompt_tokens.data() + s.prefill_off, chunk);
        std::string gerr;
        if (is_last) {
          enforce_memory_pressure(sid);
          const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
          std::vector<float> logits;
          int32_t first_tok = 0;
          const bool want_warm_mtp = engine_.has_mtp() && opts_.mtp_depth > 0 && opts_.warm_mtp && !need_logits;
          bool ok = engine_.prefill(cspan, first_tok, need_logits ? &logits : nullptr, want_warm_mtp, gerr);
          if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
            gerr.clear();
            ok = engine_.prefill(cspan, first_tok, need_logits ? &logits : nullptr, want_warm_mtp, gerr);
          }
          if (!ok) {
            fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
          } else {
            if (need_logits) first_tok = sample_with_tool_choice(s, logits);
            s.cached_tokens.insert(s.cached_tokens.end(), cspan.begin(), cspan.end());
            // Save prompt-end GDP checkpoint so stripped thinking on Turn N+1 still hits cache!
            if (opts_.slot_idle_ttl_s > 0 && engine_.save_slot_checkpoint(sid)) {
              s.ckpt_tokens = s.cached_tokens;
            }
            s.prefill_off += chunk;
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
        } else {
          enforce_memory_pressure(sid);
          std::vector<int32_t> dummy_am;
          bool ok = engine_.forward_trunk(cspan, 0, dummy_am, nullptr, gerr);
          if (!ok && is_oom_error(gerr) && try_evict_lru_cached(sid)) {
            gerr.clear();
            ok = engine_.forward_trunk(cspan, 0, dummy_am, nullptr, gerr);
          }
          if (!ok) {
            fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
          } else {
            s.cached_tokens.insert(s.cached_tokens.end(), cspan.begin(), cspan.end());
            s.prefill_off += chunk;
          }
        }
        s.last_active = std::chrono::steady_clock::now();
      }

      // 5. Run ONE decode step across ALL active decode slots!
      if (!decode_sids.empty()) {
        std::string gerr;
        if (decode_sids.size() == 1) {
          const int32_t sid = decode_sids[0];
          auto& s = slots_[static_cast<size_t>(sid)];
          engine_.select_slot(sid);
          if (engine_.slot_pos(sid) + 1 >= opts_.ctx) {
            finish_slot(sid, "length");
          } else if (s.req->sp.temperature <= 0.0 && !s.req->sp.needs_tool_enforcement() &&
                     engine_.has_mtp() && opts_.mtp_depth > 0) {
            std::vector<int32_t> emitted;
            kps::keel::NemoChonkStepStats st{};
            const int32_t feed_tok = s.next_tok;
            if (!engine_.decode_greedy_step(feed_tok, opts_.mtp_depth, emitted, st, gerr)) {
              if (is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                gerr.clear();
              } else {
                fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
              }
            } else {
              // Sync cached_tokens strictly to engine_.slot_pos(sid)
              s.cached_tokens.push_back(feed_tok);
              const size_t target_pos = static_cast<size_t>(engine_.slot_pos(sid));
              for (size_t k = 0; k + 1 < emitted.size() && s.cached_tokens.size() < target_pos; ++k) {
                s.cached_tokens.push_back(emitted[k]);
              }
              bool done_tok = false;
              for (int32_t tid : emitted) {
                handle_emitted_token(sid, tid, done_tok);
                if (done_tok) break;
              }
              if (!done_tok && !emitted.empty()) s.next_tok = emitted.back();
              // Rewind cached_tokens if we broke early? Wait: trunk already committed target_pos tokens!
              // Guard invariant: cached_tokens.size() == engine_.slot_pos(sid) strictly.
              if (s.phase == SlotPhase::Cached && s.cached_tokens.size() != target_pos) {
                engine_.reset_slot(sid);
                s.cached_tokens.clear();
                s.phase = SlotPhase::Idle;
              }
            }
          } else {
            const int32_t feed_tok = s.next_tok;
            const int32_t one[1] = {feed_tok};
            const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
            std::vector<int32_t> am;
            std::vector<float> logits;
            if (!engine_.forward_trunk(one, 1, am, need_logits ? &logits : nullptr, gerr)) {
              if (is_oom_error(gerr) && try_evict_lru_cached(sid)) {
                gerr.clear();
              } else {
                fail_slot(sid, gerr, is_oom_error(gerr) ? 507 : 500);
              }
            } else {
              s.cached_tokens.push_back(feed_tok);
              const int32_t tok_out = need_logits ? sample_with_tool_choice(s, logits) : am[0];
              bool done_tok = false;
              handle_emitted_token(sid, tok_out, done_tok);
              if (!done_tok) s.next_tok = tok_out;
            }
          }
          s.last_active = std::chrono::steady_clock::now();
        } else {
          // Batched multi-slot continuous decode: ALL model weights read ONCE for all B slots!
          std::vector<int32_t> run_sids;
          std::vector<int32_t> run_toks;
          bool any_sampled = false;
          for (int32_t sid : decode_sids) {
            auto& s = slots_[static_cast<size_t>(sid)];
            if (engine_.slot_pos(sid) + 1 >= opts_.ctx) {
              finish_slot(sid, "length");
              continue;
            }
            run_sids.push_back(sid);
            run_toks.push_back(s.next_tok);
            if (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement()) any_sampled = true;
          }
          if (!run_sids.empty()) {
            std::vector<int32_t> am;
            std::vector<std::vector<float>> all_logits;
            if (!engine_.forward_decode_slots(run_sids, run_toks, am,
                                              any_sampled ? &all_logits : nullptr, gerr)) {
              if (is_oom_error(gerr) && try_evict_lru_cached()) {
                gerr.clear();
              } else {
                const int code = is_oom_error(gerr) ? 507 : 500;
                for (int32_t sid : run_sids) fail_slot(sid, gerr, code);
              }
            } else {
              for (size_t i = 0; i < run_sids.size(); ++i) {
                const int32_t sid = run_sids[i];
                auto& s = slots_[static_cast<size_t>(sid)];
                s.cached_tokens.push_back(run_toks[i]);
                const bool need_logits = (s.req->sp.temperature > 0.0 || s.req->sp.needs_tool_enforcement());
                const int32_t tok_out = need_logits ? sample_with_tool_choice(s, all_logits[i]) : am[i];
                bool done_tok = false;
                handle_emitted_token(sid, tok_out, done_tok);
                if (!done_tok) s.next_tok = tok_out;
                s.last_active = std::chrono::steady_clock::now();
              }
            }
          }
        }
      }

      refresh_snapshot();
    }
    refresh_snapshot();
  }

  kps::keel::NemoChonkAqlEngine& engine_;
  const kps::keel::TokenizerTable& tok_;
  const CliOptions& opts_;
  NanoSpecialTokens special_{};
  std::vector<SlotRuntime> slots_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<NanoRequest>> queue_;
  bool stop_{false};
  std::thread worker_;
  std::atomic<uint64_t> next_req_id_{1};
  uint64_t partial_cache_hits_{0};
  uint64_t pressure_evictions_{0};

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
  std::cout << "\n=== Annul Catalyst-AQL NemoChonk Benchmark ===\n";
  std::cout << "arch: dim=" << engine.arch().dim << " blocks=" << engine.arch().n_blocks
            << " mtp=" << engine.arch().n_mtp_blocks
            << " experts=" << engine.arch().n_experts << "x" << engine.arch().top_k
            << " latent=" << engine.arch().moe_latent_dim
            << " slots=" << engine.max_slots() << " ctx=" << opts.ctx << "\n\n";

  // 1. Prefill benchmarks: pp128, pp512, pp2048
  for (int32_t pp : {128, 512, 2048}) {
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
    std::cout << "  pp" << std::setw(4) << pp << " : " << std::fixed << std::setprecision(2)
              << tps << " tok/s  (" << ms << " ms, next_tok=" << first_tok;
    if (engine.elastic_kv_enabled()) {
      std::cout << ", kv_res=" << (engine.elastic_kv_resident_bytes() / (1024.0 * 1024.0)) << " MiB";
    }
    std::cout << ")\n";
  }

  // 2. Single-slot decode benchmarks: tg64/128 at mtp_depth = 0..3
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
    std::cout << "  tg" << std::setw(3) << emitted_total << " (mtp=" << d << ") : "
              << std::fixed << std::setprecision(2) << tps << " tok/s  ("
              << ms << " ms, " << steps << " steps";
    if (d > 0 && proposed_total > 0) {
      std::cout << ", acc=" << accepted_total << "/" << proposed_total << " "
                << (100.0 * accepted_total / proposed_total) << "%";
    }
    std::cout << ")\n";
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
  init_opts.max_slots = opts.serve ? opts.slots : (opts.bench ? opts.slots : 1);
  init_opts.warm_mtp_max_tokens = opts.warm_mtp_max_tokens;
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
                            std::chrono::steady_clock::now() - t_load0).count();
  std::cerr << "[annul_nemochonk] loaded in " << std::fixed << std::setprecision(2) << load_s
            << "s (blocks=" << engine.arch().n_blocks << " mtp=" << engine.arch().n_mtp_blocks
            << " vocab=" << engine.arch().vocab_size << " ctx=" << opts.ctx
            << " slots=" << engine.max_slots();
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
    NanoScheduler sched(engine, tok, opts);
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
    edge.set_chat_request_handler([&](kps::serve::HttpRequest&& http_req) -> kps::serve::ChatPathResult {
      kps::serve::ChatPathResult res{};
      std::string prompt_str;
      SamplingParams sp{};
      std::string perr;
      if (!render_mistral5_request(http_req.body_view(), opts.max_tokens, prompt_str, sp, perr)) {
        res.http_status = 400;
        res.body = "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}";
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
      auto u64_toks = kps::keel::tokenize(tok, prompt_str, /*add_special=*/true, /*parse_special=*/true);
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

      auto nreq = sched.submit(std::move(ptoks), std::move(sp), std::move(http_req.transport_cancelled));
      if (nreq->sp.stream) {
        res.http_status = 200;
        res.stream = std::make_shared<NanoSseStream>(nreq);
        return res;
      }
      {
        std::unique_lock<std::mutex> lk(nreq->mu);
        nreq->cv.wait(lk, [&]() { return nreq->done; });
      }
      if (nreq->failed) {
        res.http_status = nreq->http_status;
        res.body = "{\"error\":{\"message\":\"" + json_escape(nreq->error) + "\"}}";
        return res;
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
      oss << "},\"finish_reason\":\"" << json_escape(nreq->finish_reason) << "\"}],"
          << "\"usage\":" << build_usage_json(nreq->prompt_tokens.size(), nreq->cached_tokens, nreq->generated_tokens)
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
