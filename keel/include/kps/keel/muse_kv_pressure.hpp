// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace kps::keel::muse_kv {

// Allocation pressure is recoverable. An unrelated CUDA failure must not
// discard a warmed conversation, even if the driver names an allocator.
inline bool is_oom_error(std::string_view message) noexcept {
  if (message.find("Catalyst-CUDA") != std::string_view::npos) {
    const auto rc = message.find(" failed rc=");
    if (rc != std::string_view::npos) {
      const auto value = message.substr(rc + std::string_view(" failed rc=").size());
      return (value == "2" || value.starts_with("2 ")) &&
             (message.find("cuMemAlloc(") != std::string_view::npos ||
              message.find("cuMemCreate ") != std::string_view::npos);
    }
  }
  // Elsewhere only what an allocator of ours says. A device failure may speak of memory too, and its rows are lost.
  for (const std::string_view said : {
           "(out of memory)",                             // the elastic pool's own budget
           "AQL allocation would consume host reserve",
           "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed",
           "AMDKFD_IOC_MAP_MEMORY_TO_GPU failed",
           "KFD VA reservation ",
           "DRM render node mmap failed",
           "Catalyst-Metal: allocation ",
           "Catalyst-Metal: newBufferWithLength("}) {
    if (message.find(said) != std::string_view::npos) return true;
  }
  return false;
}

// Valid only while the engine thread is backing one operation. A clone
// source is still live even when no request is currently decoding on it.
struct Hold {
  int32_t donor = -1;
  int32_t* snapshot = nullptr;
  std::span<const int32_t> peers{};

  [[nodiscard]] bool keeps(int32_t sid) const noexcept {
    return sid == donor || std::find(peers.begin(), peers.end(), sid) != peers.end();
  }
};

template<class Pool>
[[nodiscard]] size_t snapshot_victim(const Pool& pool, const int32_t* pinned) noexcept {
  size_t victim = pool.size();
  for (size_t i = 0; i < pool.size(); ++i) {
    if (pinned && static_cast<int32_t>(i) == *pinned) continue;
    if (victim == pool.size() || pool[i].last_used_seq < pool[victim].last_used_seq) victim = i;
  }
  return victim;
}

template<class Resident, class Reclaim>
bool reserve(size_t delta, size_t limit, Resident resident, Reclaim reclaim, std::string& err) {
  if (!limit || !delta) return true;
  if (delta > limit) {
    err = "Muse elastic KV request exceeds pool budget (out of memory)";
    return false;
  }
  while (resident() > limit - delta) {
    if (!reclaim()) {
      err = "Muse elastic KV pool budget exhausted (out of memory)";
      return false;
    }
  }
  return true;
}

// Reserve the entire K/V pair once. Physical pressure can still arise
// independently of the logical cap, on either allocation. Never publish K
// alone or retry the forward pass to recover a missed V.
template<class Buffer, class Resident, class Reclaim, class Alloc, class Free>
bool back_pair(size_t bytes, size_t limit, Buffer& k, Buffer& v,
               Resident resident, Reclaim reclaim, Alloc allocate, Free release,
               std::string& err) {
  if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() / 2) {
    err = "Muse invalid KV pair extent";
    return false;
  }
  if (k.size || v.size) {
    if (k.size >= bytes && v.size >= bytes) return true;
    err = "Muse incomplete KV pair";
    return false;
  }
  if (!reserve(2 * bytes, limit, resident, reclaim, err)) return false;
  auto acquire = [&](Buffer& buffer) {
    for (;;) {
      err.clear();
      if (allocate(bytes, buffer, err)) return true;
      if (!is_oom_error(err) || !reclaim()) return false;
    }
  };
  struct Pending {
    Free& drop;
    Buffer k{}, v{};
    ~Pending() {
      if (v.size) drop(v);
      if (k.size) drop(k);
    }
  } pending{release};
  if (!acquire(pending.k) || !acquire(pending.v)) return false;
  k = std::exchange(pending.k, {});
  v = std::exchange(pending.v, {});
  return true;
}

}  // namespace kps::keel::muse_kv
