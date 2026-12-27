// SPDX-License-Identifier: Apache-2.0
// What every kernel bench shares: buffers with a guard behind them, and the refusal to start on a card someone else holds.
#pragma once

#include "kps/keel/catalyst_aql_runtime.hpp"
#include "plan.hpp"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

namespace kps::kernel_bench {

using namespace kps::keel::catalyst;

// Asked to stop: the burst on the card ends first. A process killed in the middle of one can make the driver reset the card.
inline volatile std::sig_atomic_t asked_to_stop = 0;

[[noreturn]] inline void die(const std::string& why) {
  std::fprintf(stderr, "kernel_bench: %s\n", why.c_str());
  std::exit(1);
}

inline int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : fallback;
}

inline std::vector<std::string> split_list(const std::string& s) {
  std::vector<std::string> out(1);
  for (const char c : s) {
    if (c == ',') out.emplace_back();
    else out.back() += c;
  }
  std::erase(out, "");
  return out;
}

// Processes with the GPU's compute device open, other than this one and the PIDs in `agreed`. The driver lists them for
// everyone. Without its list each process is asked what it has open, and those that will not say may hold the card.
inline std::vector<std::string> gpu_holders(const std::vector<std::string>& agreed) {
  namespace fs = std::filesystem;
  std::vector<std::string> out;
  std::error_code ec;
  const auto other = [&](const std::string& pid) {
    return !pid.empty() && pid.find_first_not_of("0123456789") == std::string::npos && pid != std::to_string(getpid()) &&
           std::ranges::find(agreed, pid) == agreed.end();
  };
  const auto name = [](const std::string& pid) {
    std::string comm;
    std::getline(std::ifstream("/proc/" + pid + "/comm"), comm);
    return comm + " (" + pid + ")";
  };
  if (fs::directory_iterator listed("/sys/class/kfd/kfd/proc", ec); !ec) {
    for (const auto& p : listed) {
      if (const std::string pid = p.path().filename(); other(pid)) out.push_back(name(pid));
    }
    return out;
  }
  size_t silent = 0;
  for (const auto& p : fs::directory_iterator("/proc", ec)) {
    const std::string pid = p.path().filename();
    if (!other(pid)) continue;
    std::error_code e2;
    const fs::directory_iterator open(p.path() / "fd", e2);
    if (e2) {
      silent += fs::exists(p.path(), e2);
      continue;
    }
    for (const auto& f : open) {
      std::error_code e3;
      if (fs::read_symlink(f.path(), e3) != "/dev/kfd") continue;
      out.push_back(name(pid));
      break;
    }
  }
  if (silent > 0) out.push_back("perhaps one of " + std::to_string(silent) + " processes of other users that do not say (run as root to ask them)");
  return out;
}

struct Guarded {
  KfdBuffer mem;
  size_t used = 0, guard = 0;
  [[nodiscard]] std::span<uint8_t> tail() const { return {mem.cpu_bytes() + used, guard}; }
  template <typename T> [[nodiscard]] T* as() const { return static_cast<T*>(mem.cpu_ptr); }
};

inline Guarded alloc(KfdRuntime& rt, size_t used, size_t guard) {
  Guarded g;
  g.used = (used + 255) & ~size_t{255};
  g.guard = guard;
  std::string err;
  if (!rt.alloc_coherent_uma(g.used + g.guard, size_t{2} << 20, g.mem, err)) die(err);
  fill_guard(g.tail());
  return g;
}

inline void noise(const Guarded& g, uint64_t seed, size_t bytes) {
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
  for (size_t i = 0; i < bytes / 8; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    g.as<uint64_t>()[i] = s;
  }
}

inline void uniform(const Guarded& g, uint64_t seed, size_t n, float lo, float hi) {
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  for (size_t i = 0; i < n; ++i) g.as<float>()[i] = u(gen);
}

inline void finish_the_burst_when_asked_to_stop() {
  for (const int sig : {SIGTERM, SIGINT}) std::signal(sig, [](int) { asked_to_stop = 1; });
}

inline void refuse_a_held_gpu() {
  const char* agreed = std::getenv("KERNEL_BENCH_BESIDE_PID");
  if (const auto held = gpu_holders(split_list(agreed ? agreed : "")); !held.empty()) {
    std::string who;
    for (const auto& h : held) who += " " + h;
    die("the GPU is held by" + who + "; a faulting kernel would reset the card under them");
  }
}

inline void guard_holds(const std::string& kernel, const char* what, const Guarded& g) {
  if (const int64_t at = first_broken(g.tail()); at >= 0) {
    die(kernel + " wrote " + std::to_string(at) + " bytes past the end of its " + what + "; stopped before it could fault the card");
  }
}

}  // namespace kps::kernel_bench
