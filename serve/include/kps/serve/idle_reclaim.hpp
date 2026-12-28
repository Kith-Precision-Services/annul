// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared idle-slot TTL and host-RAM-pressure reclamation helpers for Annul
// serving schedulers so demand-backed elastic KV bands return cleanly to 0 B
// when sessions go idle or system memory tightens.

#pragma once

#include "kps/keel/box_memory.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

namespace kps::serve {

inline uint64_t read_host_mem_available_bytes() noexcept { return keel::read_host_memory().available; }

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

// The same by the box's one memory rule: first what has outlived its time, then, while the box is short, what runs out
// before everything else on it, whichever serve holds that. `runs_out(slot)` is when it was last active plus how long it
// is kept; `bytes_of(slot)` what the box gets back: 0 for a page on a card with memory of its own, which is never offered.
template <typename SlotsVec, typename IsEvictableFn, typename RunsOutFn, typename BytesFn, typename EvictFn>
inline IdleReclaimResult run_idle_reclaim(SlotsVec& slots, keel::BoxMemory& box, IsEvictableFn&& is_evictable,
                                          RunsOutFn&& runs_out, BytesFn&& bytes_of, EvictFn&& evict) {
  IdleReclaimResult res{};
  const auto now = std::chrono::steady_clock::now();
  std::vector<typename SlotsVec::value_type::element_type*> idle;
  std::vector<keel::BoxMemory::Walk> walks;
  for (auto& sp : slots) {
    if (!is_evictable(*sp)) continue;
    if (runs_out(*sp) <= now) {
      if (evict(*sp)) ++res.ttl_evictions;
      continue;
    }
    const uint64_t bytes = bytes_of(*sp);
    if (bytes == 0u) continue;
    idle.push_back(&*sp);
    walks.push_back({runs_out(*sp), bytes});
  }
  for (int i; (i = box.must_give(walks)) >= 0;) {
    if (!evict(*idle[static_cast<size_t>(i)])) break;
    ++res.pressure_evictions;
    idle.erase(idle.begin() + i);
    walks.erase(walks.begin() + i);
  }
  return res;
}

}  // namespace kps::serve
