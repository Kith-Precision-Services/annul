// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Nano v3 Declarative Pre-Serve Substrates:
//   1. DefaultTemps (per-organ temperatures + explicit flags for choice_lm_scale)
//   2. score_trim_tilt (centered linear logit tilt over score ladders)
//   3. TriggerSubstrate (triggers.json outage/calm matchers + deterministic JournalFacts)
//   4. Structured facts parser & prose renderer (held_s, announced, waiting_on, window_s, deadline_s)
//   5. Deterministic urgency logit bias (triggers + JournalFacts + ParsedFacts, zero DeBERTa)
//   6. RouteProfileSubstrate (full 672-combo 4x4x3x7x2 attribute marginalization + conditional
//      substitutes + houses.<variant> + legacy attr_weights compatibility)
//   7. Shared choice_lm prompt builder (exact Gemma-4 base & chat framing + UTF-8 head+tail truncation)

#pragma once

#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kps::serve::nano_mm {

// ---------------------------------------------------------------------------
// Shared String, JSON & Math Helpers
// ---------------------------------------------------------------------------

inline std::string json_quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  out.push_back('"');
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
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

inline std::string json_double(double v) {
  if (!std::isfinite(v)) return "0.0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", v);
  return std::string(buf);
}

inline double round6(double x) noexcept {
  return std::nearbyint(x * 1000000.0) / 1000000.0;
}

inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  return out;
}

inline std::string trim_ws(std::string_view s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

inline std::vector<double> softmax_f64(const std::vector<double>& logits) {
  if (logits.empty()) return {};
  double mx = -std::numeric_limits<double>::infinity();
  for (double v : logits) mx = std::max(mx, v);
  std::vector<double> exps(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double e = std::exp(logits[i] - mx);
    exps[i] = e;
    sum += e;
  }
  const double denom = std::max(sum, 1e-30);
  for (double& e : exps) e /= denom;
  return exps;
}

inline double competing_log_odds(const std::vector<double>& p) noexcept {
  if (p.empty()) return 0.0;
  auto clamp_p = [](double x) noexcept { return std::clamp(x, 1e-8, 1.0 - 1e-8); };
  if (p.size() == 1u) {
    const double p0 = clamp_p(p[0]);
    return std::log(p0 / (1.0 - p0));
  }
  double top1 = -std::numeric_limits<double>::infinity();
  double top2 = -std::numeric_limits<double>::infinity();
  for (double raw : p) {
    const double v = clamp_p(raw);
    if (v >= top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    }
  }
  const double o1 = top1 / (1.0 - top1);
  const double o2 = top2 / (1.0 - top2);
  return std::log(o1 / o2);
}

inline std::vector<double> fold_to_ladder(const std::vector<double>& p, size_t n) {
  const size_t src = p.size();
  if (n == 0 || n == src) return p;
  std::vector<double> out(n, 0.0);
  if (src == 5 && n == 4) {
    constexpr size_t kMap[5] = {0, 1, 2, 3, 3};
    for (size_t i = 0; i < 5; ++i) out[kMap[i]] += p[i];
    return out;
  }
  const double denom = static_cast<double>(std::max<size_t>(1, src - 1));
  for (size_t i = 0; i < src; ++i) {
    const size_t idx = static_cast<size_t>(
        std::llround(static_cast<double>(i * (n - 1)) / denom));
    out[std::min(idx, n - 1)] += p[i];
  }
  return out;
}

inline std::string json_value_to_str(const kps::keel::gemma4::JsonValue& v) {
  if (const auto* s = v.as_string()) return *s;
  if (v.is_null()) return {};
  if (const auto* b = v.as_bool()) return *b ? "true" : "false";
  if (const auto* d = v.as_number()) {
    if (std::isfinite(*d) && std::floor(*d) == *d && std::abs(*d) < 9e15) {
      return std::to_string(static_cast<int64_t>(std::llround(*d)));
    }
    return json_double(*d);
  }
  return {};
}

[[nodiscard]] inline bool parse_finite_json_f64(
    const kps::keel::gemma4::JsonValue& v,
    std::string_view name,
    double& out,
    std::string& err) {
  if (const auto* n = v.as_number()) {
    if (!std::isfinite(*n)) {
      err = std::string(name) + " must be finite";
      return false;
    }
    out = *n;
    return true;
  }
  if (const auto* s = v.as_string()) {
    const std::string tr = trim_ws(*s);
    if (tr.empty()) {
      err = std::string(name) + " must be a finite number";
      return false;
    }
    char* end = nullptr;
    const double parsed = std::strtod(tr.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(parsed)) {
      err = std::string(name) + " must be a finite number";
      return false;
    }
    out = parsed;
    return true;
  }
  err = std::string(name) + " must be a finite number";
  return false;
}

[[nodiscard]] inline bool json_truthy(const kps::keel::gemma4::JsonValue& v) noexcept {
  if (v.is_null()) return false;
  if (const auto* b = v.as_bool()) return *b;
  if (const auto* n = v.as_number()) return *n != 0.0;
  if (const auto* s = v.as_string()) return !s->empty();
  if (const auto* a = v.as_array()) return !a->empty();
  if (const auto* o = v.as_object()) return !o->empty();
  return false;
}

// ---------------------------------------------------------------------------
// Hardened Path & Regular-File Loader (No Traversal, No Symlinks)
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool validate_relative_normal_path(
    std::string_view rel,
    std::filesystem::path& out,
    std::string& err,
    std::string_view label = "path") {
  namespace fs = std::filesystem;
  out.clear();
  if (rel.empty()) {
    err = std::string(label) + " must not be empty";
    return false;
  }
  const fs::path p(rel);
  if (p.is_absolute() || p.has_root_directory() || p.has_root_name()) {
    err = "refusing absolute " + std::string(label) + ": " + std::string(rel);
    return false;
  }
  size_t parts = 0;
  for (const auto& comp : p) {
    const std::string s = comp.string();
    if (s.empty() || s == "." || s == "..") {
      err = "refusing unsafe " + std::string(label) + " component: " + std::string(rel);
      return false;
    }
    out /= comp;
    ++parts;
  }
  if (parts == 0) {
    err = std::string(label) + " has no normal path segments";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool read_regular_file_no_symlink(
    const std::filesystem::path& file_path,
    std::string& out,
    std::string& err,
    const std::optional<std::filesystem::path>& confine_root = std::nullopt,
    size_t max_bytes = 8u << 20) {
  namespace fs = std::filesystem;
  out.clear();
  std::error_code ec;

  if (confine_root) {
    const fs::path root_c = fs::weakly_canonical(*confine_root, ec);
    if (ec) {
      err = "failed to resolve root directory: " + confine_root->string();
      return false;
    }
    const fs::path rel = file_path.lexically_relative(*confine_root);
    fs::path checked_rel;
    if (!validate_relative_normal_path(rel.string(), checked_rel, err, "bundle file")) {
      return false;
    }
    fs::path cur = root_c;
    for (const auto& seg : checked_rel) {
      cur /= seg;
      const fs::file_status st = fs::symlink_status(cur, ec);
      if (ec) {
        err = "cannot stat " + cur.string() + ": " + ec.message();
        return false;
      }
      if (fs::is_symlink(st)) {
        err = "refusing symlink path: " + cur.string();
        return false;
      }
    }
    const fs::path target_c = fs::canonical(cur, ec);
    if (ec) {
      err = "cannot canonicalize " + cur.string() + ": " + ec.message();
      return false;
    }
    const std::string r_str = root_c.string();
    const std::string t_str = target_c.string();
    if (t_str.size() <= r_str.size() || t_str.compare(0, r_str.size(), r_str) != 0 ||
        (r_str.back() != '/' && t_str[r_str.size()] != '/')) {
      err = "path escapes bundle directory: " + file_path.string();
      return false;
    }
  }

#if !defined(_WIN32)
  const int fd = ::open(file_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    const int e = errno;
    if (e == ELOOP) {
      err = "refusing symlink file: " + file_path.string();
    } else {
      err = "failed to open " + file_path.string() + ": " + std::strerror(e);
    }
    return false;
  }
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{fd};

  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    err = "cannot fstat " + file_path.string() + ": " + std::strerror(errno);
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    err = "not a regular file: " + file_path.string();
    return false;
  }
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
    err = "substrate file exceeds maximum size (" + std::to_string(st.st_size) + " > " +
          std::to_string(max_bytes) + "): " + file_path.string();
    return false;
  }

  out.reserve(static_cast<size_t>(st.st_size));
  char buf[16384];
  while (true) {
    const size_t remaining_cap = (max_bytes + 1u) - out.size();
    const size_t to_read = std::min<size_t>(sizeof(buf), remaining_cap);
    const ssize_t n = ::read(fd, buf, to_read);
    if (n < 0) {
      if (errno == EINTR) continue;
      err = "failed to read " + file_path.string() + ": " + std::strerror(errno);
      out.clear();
      return false;
    }
    if (n == 0) break;
    out.append(buf, static_cast<size_t>(n));
    if (out.size() > max_bytes) {
      err = "substrate file exceeds maximum size (>" + std::to_string(max_bytes) + "): " +
            file_path.string();
      out.clear();
      return false;
    }
  }
  return true;
#else
  const fs::file_status st = fs::symlink_status(file_path, ec);
  if (ec) {
    err = "cannot stat " + file_path.string() + ": " + ec.message();
    return false;
  }
  if (fs::is_symlink(st)) {
    err = "refusing symlink file: " + file_path.string();
    return false;
  }
  if (!fs::is_regular_file(st)) {
    err = "not a regular file: " + file_path.string();
    return false;
  }
  const uintmax_t sz = fs::file_size(file_path, ec);
  if (ec) {
    err = "cannot read file size for " + file_path.string() + ": " + ec.message();
    return false;
  }
  if (sz > max_bytes) {
    err = "substrate file exceeds maximum size (" + std::to_string(sz) + " > " +
          std::to_string(max_bytes) + "): " + file_path.string();
    return false;
  }
  std::ifstream ifs(file_path, std::ios::binary);
  if (!ifs) {
    err = "failed to open " + file_path.string();
    return false;
  }
  char buf[16384];
  while (ifs) {
    const size_t to_read = std::min<size_t>(sizeof(buf), (max_bytes + 1u) - out.size());
    ifs.read(buf, static_cast<std::streamsize>(to_read));
    const std::streamsize got = ifs.gcount();
    if (got > 0) {
      out.append(buf, static_cast<size_t>(got));
      if (out.size() > max_bytes) {
        err = "substrate file exceeds maximum size (>" + std::to_string(max_bytes) + "): " +
              file_path.string();
        out.clear();
        return false;
      }
    }
  }
  if (ifs.bad()) {
    err = "failed to read " + file_path.string();
    out.clear();
    return false;
  }
  return true;
#endif
}

// ---------------------------------------------------------------------------
// Constants Matching Nano v3 Declarative Contracts
// ---------------------------------------------------------------------------

inline constexpr std::array<std::string_view, 5> kLevels5 = {
    "none", "low", "medium", "high", "now"};
inline constexpr std::array<std::string_view, 5> kUrgencyDefault = {
    "Whenever", "This week", "Today", "Within the hour", "Drop everything"};
inline constexpr std::array<std::string_view, 5> kUrgencyDescs = {
    "Whenever — no time pressure, backlog or informational",
    "This week — routine follow-up within several days",
    "Today — should be handled today during normal work",
    "Within the hour — active degradation or near-term deadline",
    "Drop everything — immediate critical outage or emergency"};
inline constexpr std::array<std::string_view, 5> kContract5 = {
    "Whenever", "This week", "Today", "Within the hour", "Now"};
inline constexpr std::string_view kRouteAsk = "Which model should take this task?";
inline constexpr double kProfileTie = 0.10;

inline constexpr std::array<std::string_view, 7> kDomains = {
    "code", "math_science", "systems_infra", "writing",
    "review_audit", "research", "chat_admin"};

struct AttrGroupSpec {
  std::string_view name;
  size_t lo;
  size_t hi;
};

inline constexpr std::array<AttrGroupSpec, 5> kAttrGroups = {{
    {"depth", 0, 4},
    {"stakes", 4, 8},
    {"horizon", 8, 11},
    {"domain", 11, 18},
    {"bulk", 18, 20},
}};

inline std::pair<std::string_view, std::vector<std::pair<std::string, std::string>>>
route_attr_prompt(size_t gi) {
  switch (gi) {
    case 0:
      return {"What reasoning depth does this task require?", {
          {"0", "trivial — simple lookup, one-liner, or straightforward reply"},
          {"1", "light — brief analysis or small self-contained change"},
          {"2", "deep — multi-step reasoning, design, or non-trivial code"},
          {"3", "frontier — hardest research, architecture, or complex debugging"},
      }};
    case 1:
      return {"What are the stakes if this task goes wrong?", {
          {"0", "low — casual or easily reversible, minimal impact"},
          {"1", "moderate — normal day-to-day engineering or writing"},
          {"2", "high — production, security, financial, or user-facing impact"},
          {"3", "critical — irreversible, safety-critical, or mission-critical"},
      }};
    case 2:
      return {"What is the time horizon and multi-step scope of this task?", {
          {"0", "short — single turn or immediate quick answer"},
          {"1", "medium — multi-step task within one session"},
          {"2", "long — extended multi-file, multi-stage, or ongoing project"},
      }};
    case 3:
      return {"Which primary domain best describes this task?", {
          {"code", "code — software engineering, coding, debugging, refactoring"},
          {"math_science", "math_science — mathematics, physics, statistics, scientific proof"},
          {"systems_infra", "systems_infra — systems, DevOps, Linux, networking, databases, GPU/infra"},
          {"writing", "writing — prose, documentation, copywriting, editing"},
          {"review_audit", "review_audit — code review, security audit, verification, QA"},
          {"research", "research — literature synthesis, investigation, technical research"},
          {"chat_admin", "chat_admin — general chat, scheduling, admin, light coordination"},
      }};
    default:
      return {"Is this a single focused request or high-volume bulk work?", {
          {"0", "single — one focused task or item"},
          {"1", "bulk — high-volume repetitive batch or mass classification"},
      }};
  }
}

// ---------------------------------------------------------------------------
// Substrate 1: DefaultTemps (with explicit flags for choice_lm_scale)
// ---------------------------------------------------------------------------

struct DefaultTemps {
  double score{1.0};
  double ns{1.0};
  double noul{1.0};
  double choice{1.0};
  double urgency{1.0};
  bool choice_temp_linear{false};

  bool score_explicit{false};
  bool ns_explicit{false};
  bool noul_explicit{false};
  bool choice_explicit{false};
  bool urgency_explicit{false};

  [[nodiscard]] bool load_from_json(const kps::keel::gemma4::JsonValue& dt, std::string& err) {
    if (!dt.as_object()) {
      err = "default_temps must be a JSON object";
      return false;
    }
    auto read_pos = [&](const char* key, double& dst, bool& flag) -> bool {
      const auto* v = dt.get(key);
      if (!v || v->is_null()) return true;
      double val = 0.0;
      if (!parse_finite_json_f64(*v, std::string("default_temps.") + key, val, err)) {
        return false;
      }
      if (val <= 0.0) {
        err = std::string("default_temps.") + key + " must be > 0";
        return false;
      }
      dst = val;
      flag = true;
      return true;
    };
    if (!read_pos("score", score, score_explicit)) return false;
    if (!read_pos("ns", ns, ns_explicit)) return false;
    if (!read_pos("noul", noul, noul_explicit)) return false;
    if (!read_pos("choice", choice, choice_explicit)) return false;
    if (!read_pos("urgency", urgency, urgency_explicit)) return false;
    if (const auto b = dt.get_bool("choice_temp_linear")) {
      choice_temp_linear = *b;
    }
    return true;
  }

  [[nodiscard]] double for_organ(std::string_view organ) const noexcept {
    if (organ == "score") return score;
    if (organ == "ns") return ns;
    if (organ == "noul") return noul;
    if (organ == "choice") return choice;
    if (organ == "urgency") return urgency;
    return 1.0;
  }

  [[nodiscard]] double choice_lm_scale(std::string_view organ) const noexcept {
    if (organ == "score") return score_explicit ? score : 1.0;
    if (organ == "ns") return ns_explicit ? ns : 1.0;
    if (organ == "noul") return noul_explicit ? noul : 1.0;
    if (organ == "choice") return choice_explicit ? choice : 1.0;
    if (organ == "urgency") return urgency_explicit ? urgency : 1.0;
    return 1.0;
  }
};

// ---------------------------------------------------------------------------
// Substrate 2: Centered Score-Trim Logit Tilt
// ---------------------------------------------------------------------------

inline void apply_score_trim_tilt(std::vector<double>& logits, double tilt) noexcept {
  const size_t k = logits.size();
  if (k < 2u || !std::isfinite(tilt) || tilt == 0.0) return;
  const double center = static_cast<double>(k - 1u) / 2.0;
  const double half_span = std::max(center, 1.0);
  for (size_t i = 0; i < k; ++i) {
    logits[i] += tilt * (static_cast<double>(i) - center) / half_span;
  }
}

// ---------------------------------------------------------------------------
// Substrate 3, 4 & 5: Triggers, JournalFacts, Structured Facts & Urgency Bias
// ---------------------------------------------------------------------------

inline bool is_ascii_word_char(unsigned char c) noexcept {
  return std::isalnum(c) != 0 || c == '_';
}

// Case-insensitive phrase match with word-boundary guards ONLY when the phrase edge is
// ASCII alphanumeric (never on '_', so "worker_" matches "worker_1").
inline std::optional<size_t> last_phrase_match_pos(
    std::string_view low_line,
    const std::vector<std::string>& low_phrases) noexcept {
  std::optional<size_t> best;
  for (const auto& ph : low_phrases) {
    if (ph.empty() || ph.size() > low_line.size()) continue;
    const bool lead_b = std::isalnum(static_cast<unsigned char>(ph.front())) != 0;
    const bool tail_b = std::isalnum(static_cast<unsigned char>(ph.back())) != 0;
    size_t pos = 0;
    while (pos + ph.size() <= low_line.size()) {
      const size_t hit = low_line.find(ph, pos);
      if (hit == std::string_view::npos) break;
      const bool ok_l = !lead_b || hit == 0 ||
                        !is_ascii_word_char(static_cast<unsigned char>(low_line[hit - 1]));
      const size_t end = hit + ph.size();
      const bool ok_r = !tail_b || end == low_line.size() ||
                        !is_ascii_word_char(static_cast<unsigned char>(low_line[end]));
      if (ok_l && ok_r) {
        if (!best || hit > *best) best = hit;
      }
      pos = hit + 1;
    }
  }
  return best;
}

inline bool any_phrase_matches(
    std::string_view low_text,
    const std::vector<std::string>& low_phrases) noexcept {
  return last_phrase_match_pos(low_text, low_phrases).has_value();
}

struct JournalFacts {
  bool service_exited_fail{false};
  bool oom_service{false};
  bool oom_worker{false};
  bool watchdog_kill{false};
  bool gpu_fatal{false};
  bool hung_task_warn{false};
  bool worker_crash{false};
  bool service_recovered{false};
  std::string journal_state{"none"};  // "none" | "down" | "warn" | "recovered"
  uint32_t fail_count{0};
  uint32_t warn_count{0};
  uint32_t recovery_count{0};

  [[nodiscard]] bool has_signals() const noexcept {
    return service_exited_fail || oom_service || oom_worker || watchdog_kill ||
           gpu_fatal || hung_task_warn || worker_crash || service_recovered ||
           fail_count > 0 || warn_count > 0 || recovery_count > 0;
  }

  [[nodiscard]] std::string to_json() const {
    return std::string("{\"service_exited_fail\":") + (service_exited_fail ? "true" : "false") +
           ",\"oom_service\":" + (oom_service ? "true" : "false") +
           ",\"oom_worker\":" + (oom_worker ? "true" : "false") +
           ",\"watchdog_kill\":" + (watchdog_kill ? "true" : "false") +
           ",\"gpu_fatal\":" + (gpu_fatal ? "true" : "false") +
           ",\"hung_task_warn\":" + (hung_task_warn ? "true" : "false") +
           ",\"worker_crash\":" + (worker_crash ? "true" : "false") +
           ",\"service_recovered\":" + (service_recovered ? "true" : "false") +
           ",\"journal_state\":" + json_quote(journal_state) +
           ",\"fail_count\":" + std::to_string(fail_count) +
           ",\"warn_count\":" + std::to_string(warn_count) +
           ",\"recovery_count\":" + std::to_string(recovery_count) + "}";
  }
};

struct ParsedFacts {
  std::optional<double> held_s;
  std::optional<bool> announced;
  std::optional<std::string> waiting_on;
  std::optional<double> window_s;
  std::optional<double> deadline_s;
};

inline double unit_to_seconds(std::string_view unit) noexcept {
  if (unit.empty()) return 1.0;
  const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(unit[0])));
  if (c == 'm') return 60.0;
  if (c == 'h') return 3600.0;
  return 1.0;
}

inline std::optional<double> match_duration_fact(
    std::string_view low,
    std::string_view key,
    bool allow_for_word,
    bool require_sep) noexcept {
  size_t pos = 0;
  while (pos + key.size() <= low.size()) {
    const size_t hit = low.find(key, pos);
    if (hit == std::string_view::npos) return std::nullopt;
    pos = hit + 1;
    if (hit > 0 && is_ascii_word_char(static_cast<unsigned char>(low[hit - 1]))) continue;
    size_t i = hit + key.size();
    if (i < low.size() && is_ascii_word_char(static_cast<unsigned char>(low[i]))) continue;

    while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
    if (allow_for_word && low.substr(i, 3) == "for" &&
        (i + 3 >= low.size() || !is_ascii_word_char(static_cast<unsigned char>(low[i + 3])))) {
      i += 3;
      while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
    }
    if (i < low.size() && (low[i] == ':' || low[i] == '=')) {
      ++i;
      while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
    } else if (require_sep) {
      continue;
    }

    const size_t num_start = i;
    bool seen_dot = false;
    while (i < low.size() && (std::isdigit(static_cast<unsigned char>(low[i])) ||
                              (!seen_dot && low[i] == '.'))) {
      if (low[i] == '.') seen_dot = true;
      ++i;
    }
    if (i == num_start || (i == num_start + 1 && seen_dot)) continue;
    const std::string num_s(low.substr(num_start, i - num_start));
    char* end = nullptr;
    const double val = std::strtod(num_s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) continue;

    while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
    const size_t u_start = i;
    while (i < low.size() && std::isalpha(static_cast<unsigned char>(low[i]))) ++i;
    const std::string_view unit = low.substr(u_start, i - u_start);
    const bool valid_unit =
        unit == "s" || unit == "sec" || unit == "secs" || unit == "second" || unit == "seconds" ||
        unit == "m" || unit == "min" || unit == "mins" || unit == "minute" || unit == "minutes" ||
        unit == "h" || unit == "hr" || unit == "hrs" || unit == "hour" || unit == "hours";
    if (!valid_unit) continue;
    if (i < low.size() && is_ascii_word_char(static_cast<unsigned char>(low[i]))) continue;
    return val * unit_to_seconds(unit);
  }
  return std::nullopt;
}

inline ParsedFacts parse_facts(std::string_view state) {
  ParsedFacts out;
  const std::string low = ascii_lower(state);
  out.held_s = match_duration_fact(low, "held", /*allow_for_word=*/true, /*require_sep=*/false);
  out.window_s = match_duration_fact(low, "window", /*allow_for_word=*/false, /*require_sep=*/true);
  out.deadline_s = match_duration_fact(low, "deadline", /*allow_for_word=*/false, /*require_sep=*/true);

  // announced [:|=]? (yes|no|true|false)
  {
    const std::string_view key = "announced";
    size_t pos = 0;
    while (pos + key.size() <= low.size()) {
      const size_t hit = low.find(key, pos);
      if (hit == std::string_view::npos) break;
      pos = hit + 1;
      if (hit > 0 && is_ascii_word_char(static_cast<unsigned char>(low[hit - 1]))) continue;
      size_t i = hit + key.size();
      if (i < low.size() && is_ascii_word_char(static_cast<unsigned char>(low[i]))) continue;
      while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
      if (i < low.size() && (low[i] == ':' || low[i] == '=')) {
        ++i;
        while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
      }
      const size_t w0 = i;
      while (i < low.size() && std::isalpha(static_cast<unsigned char>(low[i]))) ++i;
      const std::string_view w = std::string_view(low).substr(w0, i - w0);
      if (w == "yes" || w == "true") {
        out.announced = true;
        break;
      }
      if (w == "no" || w == "false") {
        out.announced = false;
        break;
      }
    }
  }

  // waiting on [:=] <text up to . ; \n>
  {
    const std::string_view key = "waiting on";
    size_t pos = 0;
    while (pos + key.size() <= low.size()) {
      const size_t hit = low.find(key, pos);
      if (hit == std::string_view::npos) break;
      pos = hit + 1;
      if (hit > 0 && is_ascii_word_char(static_cast<unsigned char>(low[hit - 1]))) continue;
      size_t i = hit + key.size();
      while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
      if (i >= low.size() || (low[i] != ':' && low[i] != '=')) continue;
      ++i;
      while (i < low.size() && (low[i] == ' ' || low[i] == '\t')) ++i;
      size_t e = i;
      while (e < state.size() && state[e] != '.' && state[e] != ';' && state[e] != '\n') ++e;
      const std::string tr = trim_ws(state.substr(i, e - i));
      if (!tr.empty()) {
        out.waiting_on = tr;
        break;
      }
    }
  }
  return out;
}

inline constexpr double kMaxFactDurationSeconds = 1e15;

inline int64_t round_ties_even_i64(double x) noexcept {
  if (!std::isfinite(x)) return 0;
  constexpr double kClamp = 4.5e15;  // well within exact IEEE-754 double & int64_t range
  const double cx = std::clamp(x, -kClamp, kClamp);
  const double fl = std::floor(cx);
  const double frac = cx - fl;
  const int64_t lo = static_cast<int64_t>(fl);
  if (frac > 0.5) return lo + 1;
  if (frac < 0.5) return lo;
  return (lo % 2 == 0) ? lo : (lo + 1);
}

[[nodiscard]] inline bool apply_structured_facts(
    std::string_view state,
    const kps::keel::gemma4::JsonValue* facts,
    std::string& out,
    std::string& err) {
  const auto trim_end = [](std::string_view sv) {
    size_t e = sv.size();
    while (e > 0 && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(0, e));
  };
  const std::string s = trim_end(state);
  if (!facts || facts->is_null()) {
    out = s;
    return true;
  }
  const auto* obj = facts->as_object();
  if (!obj) {
    err = "facts must be a JSON object or null";
    return false;
  }
  const ParsedFacts have = parse_facts(s);
  auto get_non_null = [&](const char* k) -> const kps::keel::gemma4::JsonValue* {
    auto it = obj->find(k);
    if (it == obj->end() || it->second.is_null()) return nullptr;
    return &it->second;
  };

  std::vector<std::string> parts;
  if (!have.held_s) {
    constexpr std::array<std::pair<const char*, double>, 3> kHeldKeys = {{
        {"held_s", 1.0}, {"elapsed_s", 1.0}, {"held_min", 60.0}}};
    for (const auto& [k, mult] : kHeldKeys) {
      if (const auto* v = get_non_null(k)) {
        double raw = 0.0;
        if (!parse_finite_json_f64(*v, std::string("facts.") + k, raw, err)) return false;
        const double scaled = raw * mult;
        if (!std::isfinite(scaled) || std::fabs(scaled) > kMaxFactDurationSeconds) {
          err = std::string("facts.") + k + " duration out of range (max |s| <= 1e15)";
          return false;
        }
        parts.push_back("Held " + std::to_string(round_ties_even_i64(scaled)) + " s.");
        break;
      }
    }
  }
  if (!have.announced) {
    if (const auto* v = get_non_null("announced")) {
      parts.push_back(std::string("Announced: ") + (json_truthy(*v) ? "yes." : "no."));
    }
  }
  if (!have.waiting_on) {
    if (const auto* v = get_non_null("waiting_on")) {
      if (json_truthy(*v)) {
        std::string ws = trim_ws(json_value_to_str(*v));
        while (!ws.empty() && ws.back() == '.') ws.pop_back();
        if (!ws.empty()) parts.push_back("Waiting on: " + ws + ".");
      }
    }
  }
  if (!have.window_s) {
    for (const char* k : {"window_s", "drain_s"}) {
      if (const auto* v = get_non_null(k)) {
        double raw = 0.0;
        if (!parse_finite_json_f64(*v, std::string("facts.") + k, raw, err)) return false;
        if (std::fabs(raw) > kMaxFactDurationSeconds) {
          err = std::string("facts.") + k + " duration out of range (max |s| <= 1e15)";
          return false;
        }
        parts.push_back("Window: " + std::to_string(round_ties_even_i64(raw)) + " s.");
        break;
      }
    }
  }
  if (!have.deadline_s) {
    if (const auto* v = get_non_null("deadline_s")) {
      double raw = 0.0;
      if (!parse_finite_json_f64(*v, "facts.deadline_s", raw, err)) return false;
      if (std::fabs(raw) > kMaxFactDurationSeconds) {
        err = "facts.deadline_s duration out of range (max |s| <= 1e15)";
        return false;
      }
      parts.push_back("Deadline: " + std::to_string(round_ties_even_i64(raw)) + " s.");
    }
  }

  if (parts.empty()) {
    out = s;
    return true;
  }
  std::string line;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) line.push_back(' ');
    line += parts[i];
  }
  out = s.empty() ? line : (s + " " + line);
  return true;
}

class TriggerSubstrate {
 public:
  TriggerSubstrate() { load_defaults(); }

  void load_defaults() {
    outage_phrases_.clear();
    calm_phrases_.clear();
    urgency_asks_.clear();
    journal_enabled_ = true;
    use_default_systemd_start_ = true;
    use_default_gpu_numbered_reset_ = true;

    service_unit_fail_ = {
        "failed with result", "entered failed state", "main process exited",
        "start request repeated too quickly", "active: failed",
        "status=1/failure", "status=2/", "status=137", "status=139", "status=134"};
    crash_signals_ = {
        "sigsegv", "sigabrt", "sigbus", "sigfpe", "sigill", "sigkill",
        "dumped core", "core dumped", "segmentation fault", "segfault",
        "killed by signal"};
    service_recovered_ = {
        "active: active (running)", "ready to accept connections",
        "listening on", "service recovered"};
    gpu_fatal_ = {
        "gpuvm fault", "ring gfx", "amdgpu: gpu reset", "gpu hang",
        "xid ", "nvrm: xid", "error_device_lost", "device lost", "gpu fault"};
    gpu_recovered_ = {
        "gpu reset succeeded", "gpu recovered", "drm: amdgpu reset succeeded"};
    oom_kill_ = {
        "oom-kill", "oom_kill", "out of memory: killed process",
        "out of memory:", "killed process", "memory cgroup out of memory",
        "result 'oom-kill'", "out of memory"};
    worker_context_ = {
        "worker", "worker_", "subagent", "child pid", "child process",
        "ephemeral", "test runner", "pytest", "cargo test", "bench"};
    watchdog_kill_ = {
        "watchdog timeout", "failed with result 'watchdog'",
        "watchdog! killing", "watchdog kill", "watchdog"};
    hung_task_warn_ = {
        "blocked for more than", "hung_task_timeout_secs",
        "soft lockup", "rcu_sched self-detected stall", "hung_task"};
    loaded_from_file_ = false;
  }

  [[nodiscard]] bool loaded_from_file() const noexcept { return loaded_from_file_; }

  [[nodiscard]] bool load_from_json(const kps::keel::gemma4::JsonValue& root, std::string& err) {
    const auto* obj = root.as_object();
    if (!obj) {
      err = "triggers.json must be a JSON object";
      return false;
    }
    load_defaults();

    auto parse_str_arr = [&](const kps::keel::gemma4::JsonValue& parent,
                             const char* key,
                             std::vector<std::string>& dst,
                             bool& found) -> bool {
      found = false;
      const auto* v = parent.get(key);
      if (!v || v->is_null()) return true;
      const auto* arr = v->as_array();
      if (!arr) {
        err = std::string("triggers.json field '") + key + "' must be an array of strings";
        return false;
      }
      dst.clear();
      for (const auto& item : *arr) {
        const auto* s = item.as_string();
        if (!s) {
          err = std::string("triggers.json field '") + key + "' must contain only strings";
          return false;
        }
        const std::string low = ascii_lower(trim_ws(*s));
        if (!low.empty()) dst.push_back(low);
      }
      found = true;
      return true;
    };

    bool found = false;
    if (!parse_str_arr(root, "outage", outage_phrases_, found)) return false;
    if (!found) {
      if (!parse_str_arr(root, "outage_phrases", outage_phrases_, found)) return false;
    }
    if (!parse_str_arr(root, "calm", calm_phrases_, found)) return false;
    if (!found) {
      if (!parse_str_arr(root, "calm_phrases", calm_phrases_, found)) return false;
    }
    if (!parse_str_arr(root, "urgency_asks", urgency_asks_, found)) return false;

    if (const auto* jr = root.get("journal_rules"); jr && !jr->is_null()) {
      const auto* jrobj = jr->as_object();
      if (!jrobj) {
        err = "triggers.json journal_rules must be a JSON object";
        return false;
      }
      static const std::set<std::string_view> kKnownJournalRuleKeys = {
          "enabled", "service_unit_fail", "service_exited_fail", "crash_signals",
          "service_recovered", "gpu_fatal", "gpu_recovered", "oom_kill",
          "worker_context", "watchdog_kill", "hung_task_warn"};
      for (const auto& [k, _] : *jrobj) {
        if (!kKnownJournalRuleKeys.count(k)) {
          err = "triggers.json journal_rules contains unknown key: " + k;
          return false;
        }
      }
      if (const auto* ev = jr->get("enabled"); ev && !ev->is_null()) {
        const auto* eb = ev->as_bool();
        if (!eb) {
          err = "triggers.json journal_rules.enabled must be a boolean";
          return false;
        }
        journal_enabled_ = *eb;
      }
      const bool has_unit_fail =
          jr->get("service_unit_fail") && !jr->get("service_unit_fail")->is_null();
      const bool has_exited_fail =
          jr->get("service_exited_fail") && !jr->get("service_exited_fail")->is_null();
      if (has_unit_fail && has_exited_fail) {
        err = "triggers.json journal_rules cannot specify both service_unit_fail and service_exited_fail";
        return false;
      }
      if (has_exited_fail) {
        if (!parse_str_arr(*jr, "service_exited_fail", service_unit_fail_, found)) return false;
      } else {
        if (!parse_str_arr(*jr, "service_unit_fail", service_unit_fail_, found)) return false;
      }
      if (!parse_str_arr(*jr, "crash_signals", crash_signals_, found)) return false;
      if (!parse_str_arr(*jr, "service_recovered", service_recovered_, found)) return false;
      if (found) use_default_systemd_start_ = false;
      if (!parse_str_arr(*jr, "gpu_fatal", gpu_fatal_, found)) return false;
      if (!parse_str_arr(*jr, "gpu_recovered", gpu_recovered_, found)) return false;
      if (found) use_default_gpu_numbered_reset_ = false;
      if (!parse_str_arr(*jr, "oom_kill", oom_kill_, found)) return false;
      if (!parse_str_arr(*jr, "worker_context", worker_context_, found)) return false;
      if (!parse_str_arr(*jr, "watchdog_kill", watchdog_kill_, found)) return false;
      if (!parse_str_arr(*jr, "hung_task_warn", hung_task_warn_, found)) return false;
    }

    loaded_from_file_ = true;
    return true;
  }

  [[nodiscard]] bool matches_outage(std::string_view text) const {
    if (outage_phrases_.empty()) return false;
    const std::string low = ascii_lower(text);
    return any_phrase_matches(low, outage_phrases_);
  }

  [[nodiscard]] bool has_extra_urgency_ask(std::string_view ask) const {
    if (urgency_asks_.empty()) return false;
    const std::string low = ascii_lower(ask);
    return any_phrase_matches(low, urgency_asks_);
  }

  [[nodiscard]] JournalFacts extract_journal_facts(std::string_view text) const {
    JournalFacts out;
    if (!journal_enabled_ || trim_ws(text).empty()) return out;

    std::optional<size_t> last_svc_fail, last_svc_rec, last_gpu_fail, last_gpu_rec;
    std::optional<size_t> last_oom_svc, last_wd_kill;

    auto is_clean_zero_exit = [](std::string_view low) noexcept {
      return low.find("status=0/success") != std::string_view::npos ||
             low.find("code=exited, status=0") != std::string_view::npos;
    };
    auto is_explicit_unit_fail = [](std::string_view low) noexcept {
      return low.find("failed with result") != std::string_view::npos ||
             low.find("entered failed state") != std::string_view::npos ||
             low.find("active: failed") != std::string_view::npos;
    };
    auto last_systemd_started = [](std::string_view low, size_t base) -> std::optional<size_t> {
      const std::string_view needle = "started ";
      size_t pos = 0;
      std::optional<size_t> best;
      while (pos + needle.size() < low.size()) {
        const size_t hit = low.find(needle, pos);
        if (hit == std::string_view::npos) break;
        pos = hit + 1;
        if (hit > 0 && is_ascii_word_char(static_cast<unsigned char>(low[hit - 1]))) continue;
        size_t w0 = hit + needle.size();
        while (w0 < low.size() && low[w0] == ' ') ++w0;
        size_t w1 = w0;
        while (w1 < low.size() && (std::isalnum(static_cast<unsigned char>(low[w1])) ||
                                   low[w1] == '_' || low[w1] == '-' || low[w1] == '.')) {
          ++w1;
        }
        const std::string_view word = low.substr(w0, w1 - w0);
        if (word.empty() || word == "starting" || word == "stopping" || word == "restarting" ||
            word == "failed" || word == "failing" || word == "crashing" || word == "dropping" ||
            word == "to") {
          continue;
        }
        best = base + hit;
      }
      return best;
    };
    auto last_gpu_num_reset = [](std::string_view low, size_t base) -> std::optional<size_t> {
      const size_t hit = low.rfind("gpu reset(");
      if (hit != std::string_view::npos &&
          low.find("succeeded", hit) != std::string_view::npos) {
        return base + hit;
      }
      return std::nullopt;
    };

    size_t offset = 0;
    while (offset <= text.size()) {
      size_t nl = text.find('\n', offset);
      if (nl == std::string_view::npos) nl = text.size();
      const std::string low = ascii_lower(text.substr(offset, nl - offset));
      if (!trim_ws(low).empty()) {
        const bool is_worker = any_phrase_matches(low, worker_context_);
        const auto wd_rel = last_phrase_match_pos(low, watchdog_kill_);
        const auto oom_rel = last_phrase_match_pos(low, oom_kill_);
        const auto crash_rel = last_phrase_match_pos(low, crash_signals_);
        auto unit_rel = last_phrase_match_pos(low, service_unit_fail_);
        if (unit_rel && is_clean_zero_exit(low) && !is_explicit_unit_fail(low) && !crash_rel) {
          unit_rel.reset();
        }
        const auto gpu_fail_rel = last_phrase_match_pos(low, gpu_fatal_);
        const bool hung_hit = any_phrase_matches(low, hung_task_warn_);

        std::optional<size_t> gpu_rec_pos;
        if (const auto r = last_phrase_match_pos(low, gpu_recovered_)) gpu_rec_pos = offset + *r;
        if (use_default_gpu_numbered_reset_) {
          if (const auto r = last_gpu_num_reset(low, offset)) {
            if (!gpu_rec_pos || *r > *gpu_rec_pos) gpu_rec_pos = *r;
          }
        }
        std::optional<size_t> svc_rec_pos;
        if (const auto r = last_phrase_match_pos(low, service_recovered_)) svc_rec_pos = offset + *r;
        if (use_default_systemd_start_) {
          if (const auto r = last_systemd_started(low, offset)) {
            if (!svc_rec_pos || *r > *svc_rec_pos) svc_rec_pos = *r;
          }
        }

        bool line_fail = false;
        if (wd_rel) {
          out.watchdog_kill = true;
          const size_t p = offset + *wd_rel;
          last_wd_kill = last_wd_kill ? std::max(*last_wd_kill, p) : p;
          line_fail = true;
        }
        if (oom_rel) {
          const bool explicit_unit_oom =
              unit_rel.has_value() || low.find("this unit has been killed") != std::string::npos;
          if (is_worker && !explicit_unit_oom) {
            out.oom_worker = true;
            ++out.warn_count;
          } else {
            out.oom_service = true;
            const size_t p = offset + *oom_rel;
            last_oom_svc = last_oom_svc ? std::max(*last_oom_svc, p) : p;
            line_fail = true;
          }
        }
        if (gpu_fail_rel) {
          const size_t p = offset + *gpu_fail_rel;
          last_gpu_fail = last_gpu_fail ? std::max(*last_gpu_fail, p) : p;
          line_fail = true;
        }
        if (unit_rel) {
          if (!wd_rel && !oom_rel) {
            out.service_exited_fail = true;
            const size_t p = offset + *unit_rel;
            last_svc_fail = last_svc_fail ? std::max(*last_svc_fail, p) : p;
            line_fail = true;
          }
        } else if (crash_rel) {
          if (!wd_rel && !oom_rel) {
            if (is_worker) {
              out.worker_crash = true;
              ++out.warn_count;
            } else {
              out.service_exited_fail = true;
              const size_t p = offset + *crash_rel;
              last_svc_fail = last_svc_fail ? std::max(*last_svc_fail, p) : p;
              line_fail = true;
            }
          }
        }
        if (line_fail) ++out.fail_count;
        if (hung_hit && !wd_rel) {
          out.hung_task_warn = true;
          ++out.warn_count;
        }
        if (gpu_rec_pos) {
          const size_t p = *gpu_rec_pos;
          if (last_gpu_fail && p >= *last_gpu_fail && (!last_gpu_rec || *last_gpu_rec < *last_gpu_fail)) {
            ++out.recovery_count;
          }
          last_gpu_rec = last_gpu_rec ? std::max(*last_gpu_rec, p) : p;
        }
        if (svc_rec_pos) {
          const size_t p = *svc_rec_pos;
          const bool was_down =
              (last_svc_fail && p >= *last_svc_fail && (!last_svc_rec || *last_svc_rec < *last_svc_fail)) ||
              (last_oom_svc && p >= *last_oom_svc && (!last_svc_rec || *last_svc_rec < *last_oom_svc)) ||
              (last_wd_kill && p >= *last_wd_kill && (!last_svc_rec || *last_svc_rec < *last_wd_kill));
          if (was_down) ++out.recovery_count;
          last_svc_rec = last_svc_rec ? std::max(*last_svc_rec, p) : p;
        }
      }
      if (nl == text.size()) break;
      offset = nl + 1;
    }

    const bool svc_down = last_svc_fail && (!last_svc_rec || *last_svc_rec < *last_svc_fail);
    const bool oom_down = last_oom_svc && (!last_svc_rec || *last_svc_rec < *last_oom_svc);
    const bool wd_down = last_wd_kill && (!last_svc_rec || *last_svc_rec < *last_wd_kill);
    const bool gpu_down = last_gpu_fail && (!last_gpu_rec || *last_gpu_rec < *last_gpu_fail);
    const bool any_down = svc_down || oom_down || wd_down || gpu_down;
    const bool any_rec = (last_svc_fail && !svc_down) || (last_oom_svc && !oom_down) ||
                         (last_wd_kill && !wd_down) || (last_gpu_fail && !gpu_down);
    out.gpu_fatal = gpu_down;
    out.service_recovered = !any_down && any_rec;
    const bool any_warn = out.oom_worker || out.hung_task_warn || out.worker_crash;

    if (any_down) out.journal_state = "down";
    else if (any_warn) out.journal_state = "warn";
    else if (out.service_recovered) out.journal_state = "recovered";
    else out.journal_state = "none";
    return out;
  }

 private:
  bool loaded_from_file_{false};
  bool journal_enabled_{true};
  bool use_default_systemd_start_{true};
  bool use_default_gpu_numbered_reset_{true};
  std::vector<std::string> outage_phrases_;
  std::vector<std::string> calm_phrases_;
  std::vector<std::string> urgency_asks_;
  std::vector<std::string> service_unit_fail_;
  std::vector<std::string> crash_signals_;
  std::vector<std::string> service_recovered_;
  std::vector<std::string> gpu_fatal_;
  std::vector<std::string> gpu_recovered_;
  std::vector<std::string> oom_kill_;
  std::vector<std::string> worker_context_;
  std::vector<std::string> watchdog_kill_;
  std::vector<std::string> hung_task_warn_;
};

inline bool is_known_urgency_ladder(const std::vector<std::string>& rungs) {
  auto matches_arr = [&](const auto& arr, size_t len) {
    if (rungs.size() != len) return false;
    for (size_t i = 0; i < len; ++i) {
      if (ascii_lower(trim_ws(rungs[i])) != ascii_lower(arr[i])) return false;
    }
    return true;
  };
  return matches_arr(kLevels5, 5) || matches_arr(kUrgencyDefault, 5) ||
         matches_arr(kUrgencyDefault, 4) || matches_arr(kContract5, 5);
}

inline bool is_urgency_ask_text(std::string_view ask, const TriggerSubstrate& triggers) {
  const std::string low = ascii_lower(ask);
  auto has_word_prefix = [&](std::string_view pfx) {
    size_t pos = 0;
    while (pos + pfx.size() <= low.size()) {
      const size_t hit = low.find(pfx, pos);
      if (hit == std::string::npos) return false;
      if (hit == 0 || !is_ascii_word_char(static_cast<unsigned char>(low[hit - 1]))) return true;
      pos = hit + 1;
    }
    return false;
  };
  if (has_word_prefix("urgen")) return true;
  if (low.find("time-sensitiv") != std::string::npos ||
      low.find("time sensitiv") != std::string::npos ||
      low.find("timesensitiv") != std::string::npos) {
    return true;
  }
  return triggers.has_extra_urgency_ask(ask);
}

inline bool is_urgency_question(
    std::string_view qtype,
    std::string_view ask,
    const kps::keel::gemma4::JsonValue& q,
    const TriggerSubstrate& triggers) {
  if (qtype == "urgency") return true;
  if (q.get_str("path") == std::optional<std::string_view>("wordless") ||
      q.get_str("facet") == std::optional<std::string_view>("wordless")) {
    return true;
  }
  if (!trim_ws(ask).empty() && !is_urgency_ask_text(ask, triggers)) {
    return false;
  }
  const auto* crit = q.get("criteria");
  if (!crit || crit->is_null()) return true;
  std::vector<std::string> rungs;
  if (const auto* arr = crit->as_array()) {
    if (arr->empty()) return true;
    for (const auto& v : *arr) rungs.push_back(json_value_to_str(v));
  } else if (const auto* obj = crit->as_object()) {
    if (obj->empty()) return true;
    std::vector<std::string> ckeys = crit->ordered_keys();
    if (ckeys.empty()) {
      for (const auto& [k, _] : *obj) ckeys.push_back(k);
      std::sort(ckeys.begin(), ckeys.end());
    }
    for (const auto& k : ckeys) {
      rungs.push_back(json_value_to_str(obj->at(k)));
    }
  } else {
    return false;
  }
  return is_known_urgency_ladder(rungs);
}

inline std::array<double, 5> urgency_substrate_logit_bias(
    std::string_view premise,
    std::string_view ask,
    const TriggerSubstrate& triggers) {
  std::array<double, 5> bias{0.0, 0.0, 0.0, 0.0, 0.0};
  const std::string joined = std::string(premise) + " " + std::string(ask);
  const bool outage_hit = triggers.matches_outage(joined);
  const JournalFacts jf = triggers.extract_journal_facts(premise);
  const ParsedFacts pf = parse_facts(premise);

  auto add = [&](std::array<double, 5> d) {
    for (size_t i = 0; i < 5; ++i) bias[i] += d[i];
  };

  if (jf.journal_state == "down") {
    add({-1.5, -1.0, -0.3, 1.2, 2.5});
    if (outage_hit) add({-0.2, -0.2, -0.1, 0.2, 0.5});
  } else if (jf.journal_state == "warn") {
    add({-0.5, -0.2, 0.5, 0.6, -0.2});
    if (outage_hit) add({-1.0, -0.8, -0.3, 0.9, 2.0});
  } else if (jf.journal_state == "recovered") {
    add({0.3, 0.6, 0.4, -0.5, -1.5});
  } else {
    if (outage_hit) add({-1.5, -1.0, -0.3, 1.2, 2.5});
  }

  if (pf.deadline_s && std::isfinite(*pf.deadline_s) && *pf.deadline_s >= 0.0) {
    if (*pf.deadline_s <= 3600.0) add({-0.8, -0.6, -0.2, 0.9, 1.2});
    else if (*pf.deadline_s <= 86400.0) add({-0.3, -0.1, 0.5, 0.2, 0.0});
  }
  if (pf.held_s && std::isfinite(*pf.held_s) && *pf.held_s >= 300.0 &&
      pf.announced != std::optional<bool>(true)) {
    add({-0.6, -0.4, 0.0, 0.7, 1.0});
  }
  if (pf.announced == std::optional<bool>(true) && jf.journal_state != "down" && !outage_hit) {
    add({0.4, 0.4, 0.2, -0.4, -0.8});
  }
  if (pf.waiting_on) {
    add({-0.3, -0.2, 0.3, 0.4, 0.0});
  }
  return bias;
}

// ---------------------------------------------------------------------------
// Substrate 6: RouteProfileSubstrate (Full 672-Combo + Conditional Substitutes)
// ---------------------------------------------------------------------------

class RouteProfileSubstrate {
 public:
  using CondMap = std::map<std::string, std::vector<std::string>>;

  struct LongSpec {
    std::string to;
    CondMap cond;
  };

  struct SubSpec {
    std::string to;
    bool all_but_review{true};
    std::vector<std::string> kinds_list;
    std::optional<CondMap> unless_cond;
    std::optional<CondMap> hold_cond;
    std::optional<LongSpec> long_spec;

    [[nodiscard]] bool is_conditional() const noexcept {
      return unless_cond.has_value() || hold_cond.has_value() || long_spec.has_value();
    }
  };

  struct Entry {
    std::string id;
    std::vector<std::string> aliases;
    double weight{1.0};
    std::vector<std::string> bands;
    bool routed_in_v2{true};
    std::map<std::string, double> strengths;
    double cost_out{0.0};
    std::string gloss;
    std::vector<std::string> never;
    std::optional<std::vector<std::string>> levers;
    // Legacy compatibility fields (when task_attributes.domain_to_kind is absent)
    std::vector<double> attr_weights;
    double cost_bias{0.0};
  };

  static std::optional<std::string> parse_task_kind(std::string_view state) {
    size_t i = 0;
    while (i < state.size() && std::isspace(static_cast<unsigned char>(state[i]))) ++i;
    constexpr std::string_view kPfx = "Task kind:";
    if (state.substr(i, kPfx.size()) != kPfx) return std::nullopt;
    i += kPfx.size();
    while (i < state.size() && (state[i] == ' ' || state[i] == '\t')) ++i;
    const size_t start = i;
    while (i < state.size() && (std::isalpha(static_cast<unsigned char>(state[i])) || state[i] == '-')) {
      ++i;
    }
    if (i == start) return std::nullopt;
    return std::string(state.substr(start, i - start));
  }

  [[nodiscard]] bool load_from_json(const kps::keel::gemma4::JsonValue& root, std::string& err) {
    const auto* obj = root.as_object();
    if (!obj) {
      err = "route_profile.json must be a JSON object";
      return false;
    }
    domain_to_kind_.clear();
    entries_.clear();
    alias_map_.clear();
    substitutes_.clear();
    houses_default_.reset();
    houses_substitutes_.clear();
    loaded_ = false;
    full_profile_ = false;

    auto parse_cond = [](const kps::keel::gemma4::JsonValue::Object& co) -> CondMap {
      CondMap out;
      for (const auto& [k, v] : co) {
        if (k == "to") continue;
        if (const auto* arr = v.as_array()) {
          std::vector<std::string> xs;
          for (const auto& el : *arr) xs.push_back(json_value_to_str(el));
          out[k] = std::move(xs);
        }
      }
      return out;
    };

    auto parse_sub = [&](const kps::keel::gemma4::JsonValue& v, SubSpec& out) -> bool {
      out = SubSpec{};
      if (const auto* s = v.as_string()) {
        out.to = *s;
        out.all_but_review = true;
        return true;
      }
      const auto* so = v.as_object();
      if (!so) {
        err = "route substitute entry must be string or object";
        return false;
      }
      const auto to_sv = v.get_str("to");
      if (!to_sv || to_sv->empty()) {
        err = "route substitute object missing string 'to'";
        return false;
      }
      out.to = std::string(*to_sv);
      if (const auto* kv = v.get("kinds"); kv && !kv->is_null()) {
        if (const auto* s = kv->as_string()) {
          if (*s == "all_but_review") {
            out.all_but_review = true;
          } else {
            out.all_but_review = false;
            out.kinds_list = {*s};
          }
        } else if (const auto* arr = kv->as_array()) {
          out.all_but_review = false;
          for (const auto& el : *arr) out.kinds_list.push_back(json_value_to_str(el));
        } else {
          err = "invalid substitute kinds";
          return false;
        }
      }
      if (const auto* uv = v.get("unless"); uv && uv->as_object()) {
        auto cm = parse_cond(*uv->as_object());
        if (!cm.empty()) out.unless_cond = std::move(cm);
      }
      if (const auto* hv = v.get("hold"); hv && hv->as_object()) {
        auto cm = parse_cond(*hv->as_object());
        if (!cm.empty()) out.hold_cond = std::move(cm);
      }
      if (const auto* lv = v.get("long"); lv && lv->as_object() && !lv->as_object()->empty()) {
        const auto lto = lv->get_str("to");
        if (!lto || lto->empty()) {
          err = "substitute 'long' missing 'to'";
          return false;
        }
        out.long_spec = LongSpec{std::string(*lto), parse_cond(*lv->as_object())};
      }
      return true;
    };

    if (const auto* ta = root.get("task_attributes"); ta && ta->as_object()) {
      if (const auto* d2k = ta->get("domain_to_kind"); d2k && d2k->as_object()) {
        for (const auto& [dom, ks_v] : *d2k->as_object()) {
          const auto* arr = ks_v.as_array();
          if (!arr || arr->empty()) {
            err = "domain_to_kind." + dom + " must be a non-empty array";
            return false;
          }
          std::vector<std::string> ks;
          for (const auto& el : *arr) ks.push_back(json_value_to_str(el));
          domain_to_kind_[dom] = std::move(ks);
        }
        full_profile_ = !domain_to_kind_.empty();
      }
    }

    const auto* entries_v = root.get("entries");
    if (!entries_v || !entries_v->as_array()) {
      err = "route_profile.json missing entries array";
      return false;
    }
    for (const auto& item : *entries_v->as_array()) {
      if (!item.as_object()) {
        err = "route_profile entry must be an object";
        return false;
      }
      Entry e;
      const auto id_sv = item.get_str("id");
      if (!id_sv || id_sv->empty()) {
        err = "route_profile entry missing id";
        return false;
      }
      e.id = std::string(*id_sv);
      if (const auto* al = item.get("aliases"); al && al->as_array()) {
        for (const auto& a : *al->as_array()) e.aliases.push_back(json_value_to_str(a));
      }
      if (const auto* wv = item.get("weight"); wv && !wv->is_null()) {
        if (!parse_finite_json_f64(*wv, "entry." + e.id + ".weight", e.weight, err)) return false;
      }
      if (const auto* bv = item.get("bands"); bv && bv->as_array()) {
        for (const auto& b : *bv->as_array()) e.bands.push_back(json_value_to_str(b));
      }
      if (const auto rv = item.get_bool("routed_in_v2")) e.routed_in_v2 = *rv;
      if (const auto* sv = item.get("strengths"); sv && sv->as_object()) {
        for (const auto& [sk, val] : *sv->as_object()) {
          double num = 0.0;
          if (!parse_finite_json_f64(val, "entry." + e.id + ".strengths." + sk, num, err)) {
            return false;
          }
          e.strengths[sk] = num;
        }
      }
      if (const auto* cv = item.get("cost"); cv && cv->as_object()) {
        if (const auto* co = cv->get("cost_out"); co && !co->is_null()) {
          if (!parse_finite_json_f64(*co, "entry." + e.id + ".cost.cost_out", e.cost_out, err)) {
            return false;
          }
        }
      }
      if (const auto g = item.get_str("gloss")) e.gloss = std::string(*g);
      if (const auto* nv = item.get("never"); nv && nv->as_array()) {
        for (const auto& x : *nv->as_array()) e.never.push_back(json_value_to_str(x));
      }
      if (const auto* lv = item.get("levers"); lv && lv->as_array()) {
        std::vector<std::string> lvs;
        for (const auto& x : *lv->as_array()) lvs.push_back(json_value_to_str(x));
        e.levers = std::move(lvs);
      }
      if (const auto cb = item.get_f64("cost_bias")) e.cost_bias = *cb;
      if (const auto* aw = item.get("attr_weights"); aw && aw->as_array()) {
        for (const auto& w : *aw->as_array()) {
          if (const auto* d = w.as_number()) e.attr_weights.push_back(*d);
        }
      }
      entries_.push_back(std::move(e));
    }

    if (const auto* al_v = root.get("aliases"); al_v && al_v->as_object()) {
      if (const auto* am = al_v->get("map"); am && am->as_object()) {
        for (const auto& [k, v] : *am->as_object()) {
          if (const auto* s = v.as_string()) alias_map_[ascii_lower(k)] = *s;
        }
      }
    }
    if (const auto* sub_v = root.get("substitutes"); sub_v && sub_v->as_object()) {
      for (const auto& [k, v] : *sub_v->as_object()) {
        SubSpec spec;
        if (!parse_sub(v, spec)) return false;
        substitutes_[k] = std::move(spec);
      }
    }
    if (const auto* ho = root.get("houses"); ho && ho->as_object()) {
      if (const auto d = ho->get_str("default")) houses_default_ = std::string(*d);
      for (const auto& [hk, hv] : *ho->as_object()) {
        if (hk == "default" || !hv.as_object()) continue;
        if (const auto* sub_obj = hv.get("substitutes"); sub_obj && sub_obj->as_object()) {
          std::map<std::string, SubSpec> hsubs;
          for (const auto& [sk, sv] : *sub_obj->as_object()) {
            SubSpec spec;
            if (!parse_sub(sv, spec)) return false;
            hsubs[sk] = std::move(spec);
          }
          houses_substitutes_[ascii_lower(hk)] = std::move(hsubs);
        }
      }
    }

    loaded_ = !entries_.empty();
    return true;
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool has_full_profile() const noexcept { return loaded_ && full_profile_; }

  static bool lever_open(const Entry& e, const std::optional<std::string>& kind) {
    if (kind) {
      for (const auto& n : e.never) {
        if (n == *kind) return false;
      }
    }
    if (e.levers) {
      if (!kind) return false;
      for (const auto& l : *e.levers) {
        if (l == *kind) return true;
      }
      return false;
    }
    return true;
  }

  [[nodiscard]] std::map<std::string, std::string> resolve_route_options(
      const std::vector<std::string>& keys,
      const std::optional<std::string>& kind) const {
    std::map<std::string, const Entry*> routed;
    for (const auto& e : entries_) {
      if (e.routed_in_v2 && lever_open(e, kind)) routed[e.id] = &e;
    }
    std::map<std::string, std::string> out;
    for (const auto& k : keys) {
      std::string norm = ascii_lower(trim_ws(k));
      for (char& ch : norm) {
        if (ch == ' ') ch = '-';
      }
      std::string eid;
      if (auto it = alias_map_.find(norm); it != alias_map_.end()) {
        eid = it->second;
      } else {
        for (const auto& [id, ep] : routed) {
          if (norm == id) {
            eid = id;
            break;
          }
          for (const auto& al : ep->aliases) {
            if (ascii_lower(al) == norm) {
              eid = id;
              break;
            }
          }
          if (!eid.empty()) break;
        }
      }
      if (!eid.empty() && routed.count(eid)) out[k] = eid;
    }
    return out;
  }

  [[nodiscard]] bool effective_substitutes(
      const std::optional<std::string>& override_str,
      const std::optional<std::string>& variant,
      std::map<std::string, SubSpec>& out,
      std::string& err) const {
    out.clear();
    std::optional<std::string> eff_variant = variant;
    if (override_str) {
      const std::string o = trim_ws(*override_str);
      const std::string low = ascii_lower(o);
      if (low.empty() || low == "off" || low == "none") return true;
      if (low == "auto") {
        // Fall through to profile default + variant.
      } else if (low.rfind("house:", 0) == 0) {
        const std::string hname = trim_ws(o.substr(6));
        if (hname.empty()) {
          err = "route_substitutes 'house:<name>' requires a non-empty variant name";
          return false;
        }
        eff_variant = hname;
      } else {
        size_t pos = 0;
        while (pos <= o.size()) {
          size_t comma = o.find(',', pos);
          if (comma == std::string::npos) comma = o.size();
          const std::string pair = trim_ws(std::string_view(o).substr(pos, comma - pos));
          if (!pair.empty()) {
            const size_t eq = pair.find('=');
            if (eq == std::string::npos) {
              err = "malformed route_substitutes entry (expected 'src=dst'): " + pair;
              out.clear();
              return false;
            }
            const std::string lhs = trim_ws(std::string_view(pair).substr(0, eq));
            const std::string rhs = trim_ws(std::string_view(pair).substr(eq + 1));
            if (lhs.empty() || rhs.empty() || rhs.find('=') != std::string::npos) {
              err = "malformed route_substitutes entry (expected 'src=dst'): " + pair;
              out.clear();
              return false;
            }
            SubSpec sp;
            sp.to = rhs;
            sp.all_but_review = true;
            out[lhs] = std::move(sp);
          } else if (o.find(',') != std::string::npos) {
            err = "malformed route_substitutes CSV: empty entry";
            out.clear();
            return false;
          }
          if (comma == o.size()) break;
          pos = comma + 1;
        }
        return true;
      }
    }
    out = substitutes_;
    std::string h =
        eff_variant ? *eff_variant : (houses_default_ ? *houses_default_ : std::string("west"));
    h = ascii_lower(trim_ws(h));
    if (auto it = houses_substitutes_.find(h); it != houses_substitutes_.end()) {
      for (const auto& [k, v] : it->second) out[k] = v;
    }
    return true;
  }

  // Exact 672-combination (4 * 4 * 3 * 7 * 2) attribute-profile marginalization.
  [[nodiscard]] std::map<std::string, double> marginalize_model_probs(
      const std::array<std::vector<double>, 5>& gp,
      const std::set<std::string>* only,
      const std::optional<std::string>& kind,
      const std::map<std::string, SubSpec>* subs) const {
    std::map<std::string, double> out;
    const auto& pd = gp[0];
    const auto& ps = gp[1];
    const auto& ph = gp[2];
    const auto& pdom = gp[3];
    const auto& pb = gp[4];

    for (size_t d = 0; d < std::min<size_t>(4, pd.size()); ++d) {
      if (pd[d] <= 0.0) continue;
      for (size_t s = 0; s < std::min<size_t>(4, ps.size()); ++s) {
        if (ps[s] <= 0.0) continue;
        for (size_t h = 0; h < std::min<size_t>(3, ph.size()); ++h) {
          if (ph[h] <= 0.0) continue;
          const double p3 = pd[d] * ps[s] * ph[h];
          for (size_t di = 0; di < std::min<size_t>(kDomains.size(), pdom.size()); ++di) {
            if (pdom[di] <= 0.0) continue;
            const std::string_view domain = kDomains[di];
            const double p4 = p3 * pdom[di];
            for (size_t b = 0; b < std::min<size_t>(2, pb.size()); ++b) {
              const double p = p4 * pb[b];
              if (p <= 0.0) continue;
              const std::string raw = route_for_attrs(d, s, h, domain, b, only, kind);
              if (raw.empty()) continue;
              const std::string chosen = stand_in(raw, d, s, h, domain, b, subs, only, kind);
              if (!chosen.empty()) out[chosen] += p;
            }
          }
        }
      }
    }
    double z = 0.0;
    for (const auto& [_, v] : out) z += v;
    const double denom = (z > 0.0) ? z : 1.0;
    for (auto& [_, v] : out) v /= denom;
    return out;
  }

  [[nodiscard]] std::vector<double> apply_pick_substitutes(
      const std::vector<double>& probs,
      const std::vector<std::string>& keys,
      const std::map<std::string, std::string>& mapped,
      const std::map<std::string, SubSpec>& subs,
      const std::optional<std::string>& kind) const {
    if (subs.empty() || probs.empty() || probs.size() != keys.size()) return probs;
    size_t best_i = 0;
    for (size_t j = 1; j < probs.size(); ++j) {
      if (probs[j] > probs[best_i]) best_i = j;
    }
    auto mit = mapped.find(keys[best_i]);
    if (mit == mapped.end()) return probs;
    const std::string& src = mit->second;
    std::vector<double> out = probs;

    auto sit = subs.find(src);
    if (sit == subs.end() || sit->second.is_conditional()) return out;
    const SubSpec& spec = sit->second;
    if (spec.all_but_review) {
      if (kind && *kind == "review") return out;
    } else {
      if (!kind) return out;
      bool ok = false;
      for (const auto& x : spec.kinds_list) {
        if (x == *kind) { ok = true; break; }
      }
      if (!ok) return out;
    }
    const std::string target_low = ascii_lower(spec.to);
    std::optional<std::string> t_entry;
    if (auto ait = alias_map_.find(target_low); ait != alias_map_.end()) t_entry = ait->second;
    std::vector<size_t> cands;
    for (size_t j = 0; j < keys.size(); ++j) {
      if (j == best_i) continue;
      const bool direct = (ascii_lower(keys[j]) == target_low);
      auto jit = mapped.find(keys[j]);
      const bool via_entry = t_entry && jit != mapped.end() && jit->second == *t_entry;
      if (direct || via_entry) cands.push_back(j);
    }
    if (cands.empty()) return out;
    size_t target_j = cands[0];
    for (size_t j : cands) {
      if (ascii_lower(keys[j]) == target_low) {
        target_j = j;
        break;
      }
    }
    out[target_j] += out[best_i];
    out[best_i] = 0.0;
    return out;
  }

  // Legacy compatibility helpers (when route_profile.json uses lightweight attr_weights/cost_bias)
  [[nodiscard]] std::string resolve_option_legacy(std::string_view opt) const {
    const std::string low = ascii_lower(trim_ws(opt));
    std::string target = low;
    if (auto it = substitutes_.find(low); it != substitutes_.end()) {
      target = ascii_lower(it->second.to);
    }
    for (const auto& e : entries_) {
      if (ascii_lower(e.id) == target) return e.id;
      for (const auto& al : e.aliases) {
        if (ascii_lower(al) == target) return e.id;
      }
    }
    return std::string(opt);
  }

  [[nodiscard]] std::optional<double> score_entry_legacy(
      std::string_view id,
      const std::vector<float>& hidden) const {
    for (const auto& e : entries_) {
      if (e.id == id && !e.attr_weights.empty()) {
        const size_t n = std::min(e.attr_weights.size(), hidden.size());
        double acc = e.cost_bias;
        for (size_t i = 0; i < n; ++i) {
          acc += e.attr_weights[i] * static_cast<double>(hidden[i]);
        }
        return acc;
      }
    }
    return std::nullopt;
  }

 private:
  static bool cond_hits(const CondMap& cond,
                        size_t depth, size_t stakes, size_t horizon,
                        std::string_view domain, size_t bulk) {
    const std::string d_s = std::to_string(depth);
    const std::string s_s = std::to_string(stakes);
    const std::string h_s = std::to_string(horizon);
    const std::string b_s = std::to_string(bulk);
    for (const auto& [k, vs] : cond) {
      std::string_view cur;
      if (k == "depth") cur = d_s;
      else if (k == "stakes") cur = s_s;
      else if (k == "horizon") cur = h_s;
      else if (k == "domain") cur = domain;
      else if (k == "bulk") cur = b_s;
      else continue;
      for (const auto& v : vs) {
        if (v == cur) return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::string route_for_attrs(
      size_t depth, size_t stakes, size_t horizon,
      std::string_view domain, size_t bulk,
      const std::set<std::string>* only,
      const std::optional<std::string>& kind) const {
    const size_t load = depth + stakes + horizon;
    const std::string_view band =
        (load <= 1 || (bulk != 0 && load <= 3))
            ? "light"
            : ((load >= 5 || depth == 3 || stakes == 3) ? "heavy" : "standard");
    auto dit = domain_to_kind_.find(std::string(domain));
    if (dit == domain_to_kind_.end() || dit->second.empty()) return {};
    const auto& ks = dit->second;
    const double inv_k = 1.0 / static_cast<double>(ks.size());

    std::vector<const Entry*> cands;
    for (const auto& e : entries_) {
      if (e.routed_in_v2 && lever_open(e, kind) &&
          (!only || only->count(e.id)) && !e.strengths.empty()) {
        cands.push_back(&e);
      }
    }
    std::vector<const Entry*> band_pool;
    for (const Entry* e : cands) {
      for (const auto& b : e->bands) {
        if (b == band) {
          band_pool.push_back(e);
          break;
        }
      }
    }
    const auto& pool = band_pool.empty() ? cands : band_pool;
    if (pool.empty()) return {};

    std::vector<std::pair<double, const Entry*>> scored;
    scored.reserve(pool.size());
    double best = -std::numeric_limits<double>::infinity();
    for (const Entry* e : pool) {
      double avg_s = 0.0;
      for (const auto& k : ks) {
        if (auto it = e->strengths.find(k); it != e->strengths.end()) avg_s += inv_k * it->second;
      }
      const double sc = e->weight * avg_s / 10.0;
      best = std::max(best, sc);
      scored.emplace_back(sc, e);
    }
    const Entry* pick = nullptr;
    for (const auto& [sc, e] : scored) {
      if (best - sc > kProfileTie) continue;
      if (!pick || e->cost_out < pick->cost_out ||
          (e->cost_out == pick->cost_out && e->id < pick->id)) {
        pick = e;
      }
    }
    return pick ? pick->id : std::string{};
  }

  [[nodiscard]] std::string stand_in(
      const std::string& cur,
      size_t depth, size_t stakes, size_t horizon,
      std::string_view domain, size_t bulk,
      const std::map<std::string, SubSpec>* subs,
      const std::set<std::string>* only,
      const std::optional<std::string>& kind) const {
    if (!subs) return cur;
    auto it = subs->find(cur);
    if (it == subs->end()) return cur;
    const SubSpec& spec = it->second;
    if (!spec.is_conditional() || (kind && *kind == "review")) return cur;
    if (!spec.all_but_review && kind) {
      bool ok = false;
      for (const auto& x : spec.kinds_list) {
        if (x == *kind) { ok = true; break; }
      }
      if (!ok) return cur;
    }
    if (spec.hold_cond && cond_hits(*spec.hold_cond, depth, stakes, horizon, domain, bulk)) {
      return cur;
    }
    auto resolve_target = [&](const std::string& raw) -> std::string {
      const std::string low = ascii_lower(raw);
      std::string mapped = raw;
      if (auto ait = alias_map_.find(low); ait != alias_map_.end()) mapped = ait->second;
      if (!only || only->count(mapped)) return mapped;
      return cur;
    };
    if (spec.long_spec && cond_hits(spec.long_spec->cond, depth, stakes, horizon, domain, bulk)) {
      return resolve_target(spec.long_spec->to);
    }
    if (spec.unless_cond && cond_hits(*spec.unless_cond, depth, stakes, horizon, domain, bulk)) {
      return cur;
    }
    return resolve_target(spec.to);
  }

  bool loaded_{false};
  bool full_profile_{false};
  std::map<std::string, std::vector<std::string>> domain_to_kind_;
  std::vector<Entry> entries_;
  std::map<std::string, std::string> alias_map_;
  std::map<std::string, SubSpec> substitutes_;
  std::optional<std::string> houses_default_;
  std::map<std::string, std::map<std::string, SubSpec>> houses_substitutes_;
};

// ---------------------------------------------------------------------------
// Organ Helpers: Noul Rubrics & Shared choice_lm Prompt Builder
// ---------------------------------------------------------------------------

inline std::pair<std::string, std::string> noul_choice_lm_rubrics(
    const kps::keel::gemma4::JsonValue* criteria) {
  if (!criteria || criteria->is_null()) return {{}, {}};
  if (const auto* obj = criteria->as_object()) {
    std::string yes_desc;
    std::string no_desc;
    for (const auto& [k, v] : *obj) {
      const std::string kl = ascii_lower(trim_ws(k));
      if (yes_desc.empty() && (kl == "yes" || kl == "true")) {
        yes_desc = trim_ws(json_value_to_str(v));
      } else if (no_desc.empty() && (kl == "no" || kl == "false")) {
        no_desc = trim_ws(json_value_to_str(v));
      }
    }
    return {yes_desc, no_desc};
  }
  if (const auto* arr = criteria->as_array(); arr && arr->size() >= 2u) {
    return {trim_ws(json_value_to_str((*arr)[0])), trim_ws(json_value_to_str((*arr)[1]))};
  }
  return {{}, {}};
}

inline std::vector<size_t> utf8_char_offsets(std::string_view s) {
  std::vector<size_t> offs;
  offs.reserve(s.size() + 1);
  for (size_t i = 0; i < s.size(); ++i) {
    if ((static_cast<unsigned char>(s[i]) & 0xC0u) != 0x80u) offs.push_back(i);
  }
  offs.push_back(s.size());
  return offs;
}

inline std::string utf8_take_chars(std::string_view s, size_t max_chars) {
  const auto offs = utf8_char_offsets(s);
  const size_t n = offs.size() - 1;
  if (n <= max_chars) return std::string(s);
  return std::string(s.substr(0, offs[max_chars]));
}

inline std::string truncate_state_head_tail(std::string_view s, size_t max_chars) {
  const auto offs = utf8_char_offsets(s);
  const size_t n = offs.size() - 1;
  if (n <= max_chars) return std::string(s);
  constexpr std::string_view kSep = "\n...\n";
  constexpr size_t kSepLen = 5;
  if (max_chars <= kSepLen + 2) {
    return std::string(s.substr(0, offs[max_chars]));
  }
  const size_t keep = max_chars - kSepLen;
  const size_t head = (keep * 3) / 5;
  const size_t tail = keep - head;
  std::string out;
  out.reserve(s.size());
  out.append(s.substr(0, offs[head]));
  out.append(kSep);
  out.append(s.substr(offs[n - tail]));
  return out;
}

inline std::string format_lm_choice_body(
    std::string_view ask,
    const std::vector<std::pair<std::string, std::string>>& options,
    std::optional<size_t> desc_char_cap) {
  std::string out = "Question: ";
  out.append(ask);
  out.append("\n\nOptions:");
  for (size_t i = 0; i < options.size() && i < 26u; ++i) {
    out.push_back('\n');
    out.push_back(static_cast<char>('A' + i));
    out.append(") ");
    out.append(options[i].first);
    out.append(": ");
    if (desc_char_cap) {
      out.append(utf8_take_chars(options[i].second, *desc_char_cap));
    } else {
      out.append(options[i].second);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Opt-In Schema-Agnostic State Normalizer (Model Readout Only)
// ---------------------------------------------------------------------------

enum class StateNormalizeMode : uint8_t {
  Off = 0,
  On = 1,
};

[[nodiscard]] inline const char* state_normalize_mode_name(StateNormalizeMode m) noexcept {
  switch (m) {
    case StateNormalizeMode::Off: return "off";
    case StateNormalizeMode::On: return "on";
  }
  return "off";
}

namespace normalize_detail {

inline constexpr std::array<std::string_view, 4> kProtectedDelimiters = {
    "<|image|>", "<|audio|>", "<|turn>", "<turn|>"};
inline constexpr int kMaxFlattenDepth = 8;
inline constexpr int kMaxJsonScanDepth = 64;
inline constexpr size_t kMaxJsonParseAttempts = 128u;

inline std::vector<size_t> extract_delimiter_seq(std::string_view s) {
  std::vector<size_t> seq;
  size_t pos = 0u;
  while (pos < s.size()) {
    bool matched = false;
    for (size_t di = 0u; di < kProtectedDelimiters.size(); ++di) {
      const auto d = kProtectedDelimiters[di];
      if (s.compare(pos, d.size(), d) == 0) {
        seq.push_back(di);
        pos += d.size();
        matched = true;
        break;
      }
    }
    if (!matched) ++pos;
  }
  return seq;
}

inline std::string format_compact_number(double d) {
  if (!std::isfinite(d)) return "null";
  if (d == 0.0) return "0";
  if (std::floor(d) == d && std::fabs(d) < 9e15) {
    return std::to_string(static_cast<int64_t>(std::llround(d)));
  }
  char buf[64];
  if (std::fabs(d) >= 1e-4 && std::fabs(d) < 1e12) {
    std::snprintf(buf, sizeof(buf), "%.6f", d);
    std::string out(buf);
    while (!out.empty() && out.back() == '0') out.pop_back();
    if (!out.empty() && out.back() == '.') out.pop_back();
    return (out == "-0") ? "0" : out;
  }
  std::snprintf(buf, sizeof(buf), "%.6g", d);
  return std::string(buf);
}

inline std::string format_json_scalar(const kps::keel::gemma4::JsonValue& v) {
  if (v.is_null()) return "null";
  if (const auto* b = v.as_bool()) return *b ? "true" : "false";
  if (const auto* d = v.as_number()) return format_compact_number(*d);
  if (const auto* s = v.as_string()) {
    std::string out;
    out.reserve(s->size());
    bool prev_ws = false;
    for (char c : *s) {
      if (c == '\r' || c == '\n') {
        if (!prev_ws && !out.empty()) {
          out.push_back(' ');
          prev_ws = true;
        }
      } else {
        out.push_back(c);
        prev_ws = (c == ' ' || c == '\t');
      }
    }
    return trim_ws(out);
  }
  return {};
}

inline bool is_json_scalar(const kps::keel::gemma4::JsonValue& v) noexcept {
  return v.is_null() || v.as_bool() != nullptr || v.as_number() != nullptr ||
         v.as_string() != nullptr;
}

inline std::vector<std::string> deterministic_object_keys(
    const kps::keel::gemma4::JsonValue& v) {
  const auto* obj = v.as_object();
  if (!obj) return {};
  if (v.ordered_keys().size() == obj->size()) return v.ordered_keys();
  std::vector<std::string> keys;
  keys.reserve(obj->size());
  for (const auto& [k, _] : *obj) keys.push_back(k);
  std::sort(keys.begin(), keys.end());
  return keys;
}

inline std::string compact_json_inline(const kps::keel::gemma4::JsonValue& v, int rem_depth) {
  if (v.is_null()) return "null";
  if (const auto* b = v.as_bool()) return *b ? "true" : "false";
  if (const auto* d = v.as_number()) return format_compact_number(*d);
  if (const auto* s = v.as_string()) return json_quote(*s);
  if (rem_depth <= 0) return v.as_array() ? "[...]" : "{...}";
  if (const auto* arr = v.as_array()) {
    std::string out = "[";
    for (size_t i = 0u; i < arr->size(); ++i) {
      if (i > 0u) out += ", ";
      out += compact_json_inline((*arr)[i], rem_depth - 1);
    }
    out.push_back(']');
    return out;
  }
  if (const auto* obj = v.as_object()) {
    const auto keys = deterministic_object_keys(v);
    std::string out = "{";
    for (size_t i = 0u; i < keys.size(); ++i) {
      if (i > 0u) out += ", ";
      out += keys[i] + ": " + compact_json_inline(obj->at(keys[i]), rem_depth - 1);
    }
    out.push_back('}');
    return out;
  }
  return {};
}

inline void flatten_json_value(const kps::keel::gemma4::JsonValue& v,
                               const std::string& path,
                               int depth,
                               std::vector<std::string>& lines) {
  if (is_json_scalar(v)) {
    const std::string s = format_json_scalar(v);
    lines.push_back(path.empty() ? s : (path + ": " + s));
    return;
  }
  if (depth >= kMaxFlattenDepth) {
    const std::string compact = compact_json_inline(v, 4);
    lines.push_back(path.empty() ? compact : (path + ": " + compact));
    return;
  }
  if (const auto* obj = v.as_object()) {
    if (obj->empty()) {
      lines.push_back(path.empty() ? "{}" : (path + ": {}"));
      return;
    }
    for (const auto& k : deterministic_object_keys(v)) {
      const std::string next = path.empty() ? k : (path + "." + k);
      flatten_json_value(obj->at(k), next, depth + 1, lines);
    }
    return;
  }
  if (const auto* arr = v.as_array()) {
    if (arr->empty()) {
      lines.push_back(path.empty() ? "[]" : (path + ": []"));
      return;
    }
    bool all_scalar = true;
    for (const auto& el : *arr) {
      if (!is_json_scalar(el)) {
        all_scalar = false;
        break;
      }
    }
    if (all_scalar) {
      std::string joined;
      for (size_t i = 0u; i < arr->size(); ++i) {
        if (i > 0u) joined += ", ";
        joined += format_json_scalar((*arr)[i]);
      }
      lines.push_back(path.empty() ? joined : (path + ": " + joined));
      return;
    }
    for (size_t i = 0u; i < arr->size(); ++i) {
      const std::string item_path = path + "[" + std::to_string(i) + "]";
      flatten_json_value((*arr)[i], item_path, depth + 1, lines);
    }
  }
}

inline size_t find_balanced_json_end(std::string_view s, size_t start) noexcept {
  if (start >= s.size() || (s[start] != '{' && s[start] != '[')) return std::string_view::npos;
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  for (size_t i = start; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{' || c == '[') {
      if (++depth > kMaxJsonScanDepth) return std::string_view::npos;
    } else if (c == '}' || c == ']') {
      if (--depth == 0) return i;
      if (depth < 0) return std::string_view::npos;
    }
  }
  return std::string_view::npos;
}

inline size_t parse_nonneg_decimal_prefix(std::string_view s) noexcept {
  size_t i = 0u;
  size_t digits_before = 0u;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    ++i;
    ++digits_before;
  }
  if (digits_before == 0u) return 0u;
  if (i < s.size() && s[i] == '.') {
    size_t j = i + 1u;
    size_t digits_after = 0u;
    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) {
      ++j;
      ++digits_after;
    }
    if (digits_after == 0u) return 0u;
    i = j;
  }
  return i;
}

inline bool canonicalize_unit(std::string_view num_str,
                              std::string_view unit_raw,
                              bool spaced,
                              std::string& out) {
  if (unit_raw.empty()) return false;
  // Exact-case IEC/SI byte sizes avoid colliding with unrelated lowercase abbreviations.
  static constexpr std::array<std::string_view, 8> kByteUnits = {
      "KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "TiB"};
  for (std::string_view bu : kByteUnits) {
    if (unit_raw == bu) {
      out = std::string(num_str) + " " + std::string(bu);
      return true;
    }
  }
  const std::string ul = ascii_lower(unit_raw);
  const std::string sep = spaced ? " " : "";
  if (ul == "ms" || ul == "msec" || ul == "msecs" || ul == "millisecond" ||
      ul == "milliseconds") {
    char* end = nullptr;
    const std::string tmp(num_str);
    const double val = std::strtod(tmp.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val) || val < 0.0) return false;
    if (val >= 1000.0) {
      const double secs = val / 1000.0;
      const bool exact_2dp = std::fabs(secs * 100.0 - std::llround(secs * 100.0)) < 1e-6;
      if (exact_2dp) {
        out = format_compact_number(secs) + sep + "s";
        return true;
      }
    }
    out = std::string(num_str) + sep + "ms";
    return true;
  }
  if (ul == "s" || ul == "sec" || ul == "secs" || ul == "second" || ul == "seconds") {
    out = std::string(num_str) + sep + "s";
    return true;
  }
  if (ul == "min" || ul == "mins" || ul == "minute" || ul == "minutes") {
    out = std::string(num_str) + sep + "min";
    return true;
  }
  if (ul == "hr" || ul == "hrs" || ul == "hour" || ul == "hours") {
    out = std::string(num_str) + sep + "h";
    return true;
  }
  return false;
}

inline void split_token_punct(std::string_view tok,
                              std::string_view& lead,
                              std::string_view& core,
                              std::string_view& trail) noexcept {
  size_t b = 0u;
  while (b < tok.size() && (tok[b] == '(' || tok[b] == '[')) ++b;
  size_t e = tok.size();
  while (e > b && (tok[e - 1u] == '.' || tok[e - 1u] == ',' || tok[e - 1u] == ';' ||
                   tok[e - 1u] == ':' || tok[e - 1u] == ')' || tok[e - 1u] == ']')) {
    --e;
  }
  lead = tok.substr(0u, b);
  core = tok.substr(b, e - b);
  trail = tok.substr(e);
}

inline bool is_plain_kv_key(std::string_view key) noexcept {
  if (key.size() < 2u || !std::isalpha(static_cast<unsigned char>(key[0]))) return false;
  for (unsigned char c : key) {
    if (!std::isalnum(c) && c != '_' && c != '.' && c != '-') return false;
  }
  return true;
}

inline std::string normalize_plain_line(std::string_view line) {
  struct Tok {
    std::string_view ws;
    std::string_view text;
  };
  std::vector<Tok> toks;
  size_t pos = 0u;
  while (pos < line.size()) {
    const size_t ws_start = pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    const size_t t_start = pos;
    while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') ++pos;
    if (t_start == pos && ws_start == pos) break;
    toks.push_back({line.substr(ws_start, t_start - ws_start), line.substr(t_start, pos - t_start)});
  }

  std::string out;
  out.reserve(line.size() + 16u);
  for (size_t i = 0u; i < toks.size(); ++i) {
    out.append(toks[i].ws);
    const std::string_view tok = toks[i].text;
    if (tok.empty()) continue;
    if (tok.find("://") != std::string_view::npos) {
      out.append(tok);
      continue;
    }

    std::string_view lead, core, trail;
    split_token_punct(tok, lead, core, trail);
    // Plain key=val -> key: val (never touching URLs, query params, ==, =>, or base64 padding).
    if (const size_t eq = core.find('=');
        eq != std::string_view::npos && eq + 1u < core.size() &&
        core.find('=', eq + 1u) == std::string_view::npos &&
        core.find('?') == std::string_view::npos &&
        core.find('&') == std::string_view::npos &&
        core[eq + 1u] != '>') {
      const std::string_view key = core.substr(0u, eq);
      const std::string_view val = core.substr(eq + 1u);
      if (is_plain_kv_key(key)) {
        out.append(lead);
        out.append(key);
        out.append(": ");
        core = val;
        lead = {};
      }
    }

    const size_t num_len = parse_nonneg_decimal_prefix(core);
    if (num_len > 0u) {
      const std::string_view num_str = core.substr(0u, num_len);
      std::string repl;
      if (num_len < core.size()) {
        if (canonicalize_unit(num_str, core.substr(num_len), /*spaced=*/false, repl)) {
          out.append(lead);
          out.append(repl);
          out.append(trail);
          continue;
        }
      } else if (trail.empty() && i + 1u < toks.size() && !toks[i + 1u].text.empty()) {
        std::string_view nlead, ncore, ntrail;
        split_token_punct(toks[i + 1u].text, nlead, ncore, ntrail);
        if (nlead.empty() && canonicalize_unit(num_str, ncore, /*spaced=*/true, repl)) {
          out.append(lead);
          out.append(repl);
          out.append(ntrail);
          ++i;
          continue;
        }
      }
    }

    out.append(lead);
    out.append(core);
    out.append(trail);
  }
  return out;
}

inline std::string normalize_plain_span(std::string_view span, bool is_final_span) {
  std::string stage1;
  stage1.reserve(span.size() + 32u);
  size_t json_attempts = 0u;
  for (size_t i = 0u; i < span.size();) {
    const char c = span[i];
    if ((c == '{' || c == '[') && json_attempts < kMaxJsonParseAttempts) {
      const bool prev_is_word =
          i > 0u && is_ascii_word_char(static_cast<unsigned char>(span[i - 1u]));
      if (!(c == '[' && prev_is_word)) {
        const size_t end = find_balanced_json_end(span, i);
        if (end != std::string_view::npos) {
          ++json_attempts;
          kps::keel::gemma4::JsonValue val;
          std::string jerr;
          if (kps::keel::gemma4::parse_json(span.substr(i, end - i + 1u), val, jerr)) {
            bool eligible = false;
            if (const auto* obj = val.as_object()) {
              eligible = !obj->empty();
            } else if (const auto* arr = val.as_array()) {
              eligible = arr->size() >= 2u ||
                         (arr->size() == 1u &&
                          ((*arr)[0].as_object() != nullptr || (*arr)[0].as_array() != nullptr ||
                           (*arr)[0].as_string() != nullptr));
            }
            if (eligible) {
              std::vector<std::string> lines;
              flatten_json_value(val, "", 0, lines);
              if (!stage1.empty() && stage1.back() != '\n') {
                while (!stage1.empty() && (stage1.back() == ' ' || stage1.back() == '\t')) {
                  stage1.pop_back();
                }
                if (!stage1.empty() && stage1.back() != '\n') stage1.push_back('\n');
              }
              for (size_t li = 0u; li < lines.size(); ++li) {
                if (li > 0u) stage1.push_back('\n');
                stage1.append(lines[li]);
              }
              size_t next = end + 1u;
              while (next < span.size() && (span[next] == ' ' || span[next] == '\t')) ++next;
              if (next < span.size()) {
                if (span[next] != '\n' && span[next] != '\r') stage1.push_back('\n');
                i = next;
              } else {
                i = end + 1u;
              }
              continue;
            }
          }
        }
      }
    }
    stage1.push_back(c);
    ++i;
  }

  // Pass 2: line-by-line key=val + SI/IEC unit canonicalization, trailing-space trim,
  // and excess blank-line collapse (\n\n\n+ -> \n\n).
  std::string out;
  out.reserve(stage1.size() + 16u);
  size_t line_start = 0u;
  size_t nl_run = 0u;
  while (line_start <= stage1.size()) {
    const size_t nl = stage1.find('\n', line_start);
    const bool has_nl = (nl != std::string_view::npos);
    std::string_view line = has_nl
                                ? std::string_view(stage1).substr(line_start, nl - line_start)
                                : std::string_view(stage1).substr(line_start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
    if (has_nl || is_final_span) {
      while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) {
        line.remove_suffix(1u);
      }
    }
    const std::string norm_line = normalize_plain_line(line);
    if (!norm_line.empty()) {
      nl_run = 0u;
      out.append(norm_line);
    }
    if (!has_nl) break;
    if (++nl_run <= 2u) out.push_back('\n');
    line_start = nl + 1u;
  }
  return out;
}

}  // namespace normalize_detail

[[nodiscard]] inline std::string normalize_state_for_model(std::string_view state) {
  if (state.empty()) return {};
  const size_t size_cap = std::max<size_t>(256u, state.size() * 2u);
  std::string out;
  out.reserve(state.size() + 32u);

  size_t span_start = 0u;
  size_t pos = 0u;
  while (pos < state.size()) {
    std::string_view hit;
    for (std::string_view d : normalize_detail::kProtectedDelimiters) {
      if (state.compare(pos, d.size(), d) == 0) {
        hit = d;
        break;
      }
    }
    if (!hit.empty()) {
      out.append(normalize_detail::normalize_plain_span(
          state.substr(span_start, pos - span_start), /*is_final_span=*/false));
      out.append(hit);
      pos += hit.size();
      span_start = pos;
    } else {
      ++pos;
    }
  }
  out.append(normalize_detail::normalize_plain_span(
      state.substr(span_start), /*is_final_span=*/true));

  if (out.size() > size_cap ||
      normalize_detail::extract_delimiter_seq(out) !=
          normalize_detail::extract_delimiter_seq(state)) {
    return std::string(state);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Cyclic Option-Permutation Readout & Sandwich-Ask Helpers
// ---------------------------------------------------------------------------

enum class SandwichAskMode : uint8_t {
  Off = 0,
  Auto = 1,
  On = 2,
};

[[nodiscard]] inline const char* sandwich_ask_mode_name(SandwichAskMode m) noexcept {
  switch (m) {
    case SandwichAskMode::Off: return "off";
    case SandwichAskMode::Auto: return "auto";
    case SandwichAskMode::On: return "on";
  }
  return "off";
}

[[nodiscard]] inline size_t resolve_effective_choice_perms(int32_t perms, size_t k) noexcept {
  if (k <= 1u) return k;
  if (perms == 0) return std::min<size_t>(k, 4u);
  return std::clamp<size_t>(static_cast<size_t>(perms), 1u, k);
}

[[nodiscard]] inline std::vector<size_t> build_cyclic_perm_shifts(size_t k, size_t p) {
  std::vector<size_t> shifts;
  if (k == 0u || p <= 1u) {
    shifts.push_back(0u);
    return shifts;
  }
  const size_t eff_p = std::min(k, p);
  shifts.reserve(eff_p);
  for (size_t i = 0; i < eff_p; ++i) {
    shifts.push_back((i * k) / eff_p);
  }
  return shifts;
}

template <typename T>
[[nodiscard]] inline std::vector<T> rotate_options_cyclic(
    const std::vector<T>& options, size_t shift) {
  const size_t k = options.size();
  if (k == 0u) return {};
  const size_t s = shift % k;
  std::vector<T> out;
  out.reserve(k);
  for (size_t j = 0; j < k; ++j) {
    out.push_back(options[(j + s) % k]);
  }
  return out;
}

template <typename T>
[[nodiscard]] inline std::vector<T> unrotate_vector_cyclic(
    const std::vector<T>& rotated_vals, size_t shift) {
  const size_t k = rotated_vals.size();
  if (k == 0u) return {};
  const size_t s = shift % k;
  std::vector<T> orig(k);
  for (size_t j = 0; j < k; ++j) {
    orig[(j + s) % k] = rotated_vals[j];
  }
  return orig;
}

struct CyclicPermAggregate {
  std::vector<double> mean_probs;
  size_t best_idx{0};
  double perm_js_div{0.0};
  double perm_agree_rate{1.0};
};

// Aggregates un-rotated per-permutation probability vectors in canonical option order.
[[nodiscard]] inline CyclicPermAggregate aggregate_perm_probs(
    const std::vector<std::vector<double>>& unrotated_probs) {
  CyclicPermAggregate agg;
  if (unrotated_probs.empty() || unrotated_probs[0].empty()) return agg;
  const size_t p_cnt = unrotated_probs.size();
  const size_t k = unrotated_probs[0].size();
  agg.mean_probs.assign(k, 0.0);

  for (const auto& pv : unrotated_probs) {
    for (size_t j = 0; j < k; ++j) {
      agg.mean_probs[j] += std::max(pv[j], 0.0);
    }
  }
  double total = 0.0;
  for (double v : agg.mean_probs) total += v;
  const double denom = (total > 0.0) ? total : 1.0;
  for (double& v : agg.mean_probs) v /= denom;

  agg.best_idx = 0u;
  for (size_t j = 1u; j < k; ++j) {
    if (agg.mean_probs[j] > agg.mean_probs[agg.best_idx]) agg.best_idx = j;
  }

  // Jensen-Shannon divergence across {p^(p)}: mean_p KL(p^(p) || p_bar) in nats [0, ln K].
  double js_sum = 0.0;
  size_t agree = 0u;
  for (const auto& pv : unrotated_probs) {
    size_t p_best = 0u;
    double p_sum = 0.0;
    for (size_t j = 0u; j < k; ++j) {
      if (pv[j] > pv[p_best]) p_best = j;
      p_sum += std::max(pv[j], 0.0);
    }
    if (p_best == agg.best_idx) ++agree;
    const double p_norm = (p_sum > 0.0) ? p_sum : 1.0;
    double kl = 0.0;
    for (size_t j = 0u; j < k; ++j) {
      const double pj = std::max(pv[j], 0.0) / p_norm;
      const double qj = agg.mean_probs[j];
      if (pj > 0.0 && qj > 0.0) {
        kl += pj * std::log(pj / qj);
      }
    }
    js_sum += std::max(kl, 0.0);
  }
  agg.perm_js_div = std::max(0.0, js_sum / static_cast<double>(p_cnt));
  agg.perm_agree_rate = static_cast<double>(agree) / static_cast<double>(p_cnt);
  return agg;
}

inline constexpr size_t kSandwichAskAutoCharThreshold = 900u;

[[nodiscard]] inline bool should_sandwich_ask(
    SandwichAskMode mode,
    std::optional<bool> req_override,
    std::string_view state,
    bool has_media) noexcept {
  if (req_override.has_value()) return *req_override;
  switch (mode) {
    case SandwichAskMode::Off: return false;
    case SandwichAskMode::On: return true;
    case SandwichAskMode::Auto:
      return has_media || (utf8_char_offsets(state).size() - 1u) > kSandwichAskAutoCharThreshold;
  }
  return false;
}

// Build exact Gemma-4 choice_lm prompt (without leading <bos>, since archive_.tokenize adds BOS once)
// matching Rust `choice_body.rs::build_lm_choice_prompt`, including head+tail state truncation,
// option-desc trim, and ask trim when `token_len_fn` is provided and `has_media == false`.
// When `sandwich_ask` is true and `ask` is non-empty, prepends `QUESTION: {ask}\n` before the
// state block (keeping trailing `Question: {ask}` intact) so sliding-window layers see the ask.
inline std::string build_lm_choice_prompt_text(
    std::string_view prompt_style,
    std::string_view state,
    std::string_view ask,
    const std::vector<std::pair<std::string, std::string>>& options,
    size_t max_seq,
    bool has_media,
    const std::function<std::optional<size_t>(std::string_view)>& token_len_fn,
    bool sandwich_ask = false) {
  const size_t n_opts = std::min<size_t>(options.size(), 26u);
  const char last_letter = static_cast<char>('A' + (n_opts > 0 ? n_opts - 1 : 0));
  const bool is_chat = (prompt_style == "gemma4-chat");

  const std::string_view prefix = is_chat
      ? "<|turn>system\nYou are a calibrated single-pass decision engine. Read the state, question, and labeled options, then output only the single letter of the best option.<turn|>\n<|turn>user\n"
      : "";
  const std::string_view state_hdr = is_chat ? "" : "Context:\n";
  // Neutralize literal multimodal/turn delimiters in the duplicated leading ask so marker
  // counts and order in `state` stay untouched.
  const std::string sandwich_hdr =
      (sandwich_ask && !trim_ws(ask).empty())
          ? ("QUESTION: " +
             kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(ask) + "\n")
          : std::string{};
  const std::string suffix = is_chat
      ? ("\n\nAnswer with the single letter (A-" + std::string(1, last_letter) +
         ") of the best option:<turn|>\n<|turn>model\n")
      : ("\n\nChoose the single best option letter (A-" + std::string(1, last_letter) +
         ").\nAnswer:\n");

  auto assemble = [&](std::string_view st, std::string_view body) {
    std::string p;
    p.reserve(prefix.size() + sandwich_hdr.size() + state_hdr.size() + st.size() +
              body.size() + suffix.size() + 4);
    p.append(prefix);
    if (!sandwich_hdr.empty() && (!st.empty() || has_media)) {
      p.append(sandwich_hdr);
    }
    if (!st.empty()) {
      p.append(state_hdr);
      p.append(st);
      p.append("\n\n");
    }
    p.append(body);
    p.append(suffix);
    return p;
  };

  const std::string full_body = format_lm_choice_body(ask, options, std::nullopt);
  if (has_media || !token_len_fn || max_seq == 0) {
    return assemble(state, full_body);
  }

  const size_t cap = (max_seq > 4) ? (max_seq - 4) : max_seq;
  auto fits = [&](std::string_view st, std::string_view body, size_t limit) -> bool {
    const std::string cand = assemble(st, body);
    const auto n = token_len_fn(cand);
    return n.has_value() && *n <= limit;
  };

  if (fits(state, full_body, cap)) return assemble(state, full_body);
  if (!state.empty() && fits("", full_body, cap)) {
    const size_t total_chars = utf8_char_offsets(state).size() - 1;
    size_t lo = 0, hi = total_chars;
    std::string best;
    while (lo <= hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const std::string cand = truncate_state_head_tail(state, mid);
      if (fits(cand, full_body, cap)) {
        best = cand;
        if (mid == total_chars) break;
        lo = mid + 1;
      } else if (mid == 0) {
        break;
      } else {
        hi = mid - 1;
      }
    }
    return assemble(best, full_body);
  }

  size_t max_desc = 0;
  for (const auto& [_, d] : options) {
    max_desc = std::max(max_desc, utf8_char_offsets(d).size() - 1);
  }
  const std::string zero_desc = format_lm_choice_body(ask, options, size_t{0});
  if (fits("", zero_desc, max_seq)) {
    size_t lo = 0, hi = max_desc;
    std::string best_body = zero_desc;
    while (lo <= hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const std::string cand = format_lm_choice_body(ask, options, mid);
      if (fits("", cand, max_seq)) {
        best_body = cand;
        if (mid == max_desc) break;
        lo = mid + 1;
      } else if (mid == 0) {
        break;
      } else {
        hi = mid - 1;
      }
    }
    return assemble("", best_body);
  }

  const size_t ask_chars = utf8_char_offsets(ask).size() - 1;
  size_t lo = 0, hi = ask_chars;
  std::string best_body = format_lm_choice_body("", options, size_t{0});
  while (lo <= hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const std::string cand_ask = utf8_take_chars(ask, mid);
    const std::string cand = format_lm_choice_body(cand_ask, options, size_t{0});
    if (fits("", cand, max_seq)) {
      best_body = cand;
      if (mid == ask_chars) break;
      lo = mid + 1;
    } else if (mid == 0) {
      break;
    } else {
      hi = mid - 1;
    }
  }
  return assemble("", best_body);
}

}  // namespace kps::serve::nano_mm
