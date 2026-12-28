// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared idle-slot TTL and host-RAM-pressure reclamation helpers for Annul
// serving schedulers so demand-backed elastic KV bands return cleanly to 0 B
// when sessions go idle or system memory tightens.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace kps::serve {

inline uint64_t read_host_mem_available_bytes() noexcept {
#if defined(__linux__)
  FILE* fp = std::fopen("/proc/meminfo", "r");
  if (!fp) return 0;
  char line[256];
  uint64_t avail_kib = 0;
  while (std::fgets(line, sizeof(line), fp)) {
    if (std::strncmp(line, "MemAvailable:", 13) == 0) {
      unsigned long long val = 0;
      if (std::sscanf(line + 13, "%llu", &val) == 1) {
        avail_kib = static_cast<uint64_t>(val);
      }
      break;
    }
  }
  std::fclose(fp);
  return avail_kib * 1024ull;
#elif defined(__APPLE__)
  static const mach_port_t host = mach_host_self();  // each call takes a new reference
  vm_size_t page_size = 0;
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_page_size(host, &page_size) != KERN_SUCCESS ||
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) !=
          KERN_SUCCESS) {
    return 0;
  }
  // free_count already holds the speculative pages; purgeable ones sit on the queues counted here.
  const uint64_t pages = static_cast<uint64_t>(vm.free_count) + vm.inactive_count;
  return pages * static_cast<uint64_t>(page_size);
#else
  return 0;
#endif
}

// The reading a page is dropped on. macOS refreshes its counters once a second, so the reading that
// dropped one page would drop them all: there each reading is given once, and 0 says no newer one yet.
inline uint64_t next_host_mem_reading() noexcept {
#if defined(__APPLE__)
  using Clock = std::chrono::steady_clock;
  thread_local Clock::time_point given{};
  const auto now = Clock::now();
  if (given != Clock::time_point{} && now - given < std::chrono::seconds(2)) return 0;
  given = now;
#endif
  return read_host_mem_available_bytes();
}

// A time as a number that only grows, for choosers that compare one; never used comes first. A page given less time may
// lie before the clock's 0.
[[nodiscard]] constexpr uint64_t in_order(std::chrono::steady_clock::time_point t) noexcept {
  if (t == std::chrono::steady_clock::time_point{}) return 0;
  return static_cast<uint64_t>(t.time_since_epoch().count()) + (1ull << 63);
}

struct IdleReclaimResult {
  uint64_t ttl_evictions{0};
  uint64_t pressure_evictions{0};
};

// Reclaim idle cached slots that exceeded `slot_idle_ttl_s` (when > 0), then
// evict oldest idle cached slots while host MemAvailable is below
// `min_free_ram_mib` (when > 0).
template <typename SlotsVec, typename IsEvictableFn, typename LastUsedAtFn,
          typename LastUsedSeqFn, typename EvictFn,
          typename MemAvailFn = uint64_t (*)() noexcept>
inline IdleReclaimResult run_idle_reclaim(
    SlotsVec& slots,
    int32_t slot_idle_ttl_s,
    int32_t min_free_ram_mib,
    std::chrono::steady_clock::time_point now,
    IsEvictableFn&& is_evictable,
    LastUsedAtFn&& last_used_at,
    LastUsedSeqFn&& last_used_seq,
    EvictFn&& evict,
    MemAvailFn mem_avail = &next_host_mem_reading) {
  IdleReclaimResult res{};

  if (slot_idle_ttl_s > 0) {
    const double ttl_s = static_cast<double>(slot_idle_ttl_s);
    for (auto& sp : slots) {
      auto& s = *sp;
      if (!is_evictable(s)) continue;
      const auto t = last_used_at(s);
      if (t == std::chrono::steady_clock::time_point{}) continue;  // never used. A page given less time may lie before 0
      const double idle_s =
          std::chrono::duration<double>(now - t).count();
      if (idle_s >= ttl_s) {
        if (evict(s)) ++res.ttl_evictions;
      }
    }
  }

  if (min_free_ram_mib > 0) {
    const uint64_t min_bytes = static_cast<uint64_t>(min_free_ram_mib) << 20;
    for (std::size_t iter = 0; iter < slots.size(); ++iter) {
      const uint64_t avail = mem_avail();
      if (avail == 0 || avail >= min_bytes) break;
      typename SlotsVec::value_type::element_type* victim = nullptr;
      uint64_t oldest_seq = 0;
      for (auto& sp : slots) {
        auto& s = *sp;
        if (!is_evictable(s)) continue;
        const uint64_t seq = last_used_seq(s);
        if (!victim || seq < oldest_seq) {
          victim = &s;
          oldest_seq = seq;
        }
      }
      if (!victim) break;
      if (!evict(*victim)) break;
      ++res.pressure_evictions;
    }
  }

  return res;
}

}  // namespace kps::serve
