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
#include <vector>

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
  // Level Zero names the call and its answer. Other calls of it may answer with the same words, and those are failures.
  // Host memory is another matter: no page given up on the card brings any back.
  if (message.find("ERROR_OUT_OF_DEVICE_MEMORY") != std::string_view::npos) {
    for (const std::string_view call : {"zeMemAllocDevice(", "zePhysicalMemCreate(", "zeVirtualMemReserve(", "zeVirtualMemMap("}) {
      if (message.find(call) != std::string_view::npos) return true;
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

// Where the lanes of a step stand before it. A step that ran out of memory is run again once an older page has made room,
// but only while they stand there still: a step may fail in the middle and leave a lane empty, and run again it would
// succeed there, and the answer go on as if nothing had ever been said.
template <class PosOf>
class LanesBefore {
 public:
  LanesBefore(PosOf pos_of, std::vector<int32_t> lanes) : pos_of_(std::move(pos_of)), lanes_(std::move(lanes)) {
    for (const int32_t lane : lanes_) at_.push_back(pos_of_(lane));
  }
  [[nodiscard]] bool unmoved() const {
    for (size_t i = 0; i < lanes_.size(); ++i) {
      if (pos_of_(lanes_[i]) != at_[i]) return false;
    }
    return true;
  }

 private:
  PosOf pos_of_;
  std::vector<int32_t> lanes_;
  std::vector<int32_t> at_;
};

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

// Which of two copies goes first: the one whose time runs out first, where they carry one, then the one longest not used.
template<class Copy>
[[nodiscard]] constexpr bool goes_before(const Copy& a, const Copy& b) noexcept {
  if constexpr (requires { a.idle_since; }) {
    if (a.idle_since != b.idle_since) return a.idle_since < b.idle_since;
  }
  return a.last_used_seq < b.last_used_seq;
}

// The copy used longest ago among those `may_go` allows, or pool.size().
template<class Pool, class MayGo>
[[nodiscard]] size_t snapshot_victim(const Pool& pool, const int32_t* pinned, MayGo may_go) noexcept {
  size_t victim = pool.size();
  for (size_t i = 0; i < pool.size(); ++i) {
    if ((pinned && static_cast<int32_t>(i) == *pinned) || !may_go(pool[i])) continue;
    if (victim == pool.size() || goes_before(pool[i], pool[victim])) victim = i;
  }
  return victim;
}

// Standby: an idle lane's page waits in host memory instead of on the card, and is put back when its caller returns.

// A copy its caller has taken back whole stays a while, since others may start from the same text: ten minutes from
// the last who did.
inline constexpr int32_t kTakenCopyS = 600;

// Whether a standby copy is spare: taken back by the only caller it had, whose page still stands in a lane. Giving it up
// costs nobody a walk. A copy whose caller has lost that page since is `alone`, all she has.
template<class Copy>
[[nodiscard]] constexpr bool is_spare(const Copy& c) noexcept { return c.taken == 1 && !c.alone; }

// The standby copy to give up first, or pool.size(): a spare one, then the one whose time runs out first. With `than`,
// of the latter only one idle since before that: a newer page never goes for an older one. With `asked_since`, none whose
// caller has come back since then and waits for it. `keep`: the copy_id of one that stays whatever its age, 0 for none.
template<class Pool, class Time>
[[nodiscard]] size_t oldest_standby(const Pool& pool, const int32_t* pinned, const Time* than, uint64_t keep = 0u,
                                    const Time* asked_since = nullptr) noexcept {
  size_t oldest = pool.size();
  for (size_t i = 0; i < pool.size(); ++i) {
    const auto& c = pool[i];
    if (!c.standby || (pinned && static_cast<int32_t>(i) == *pinned) || (keep != 0u && c.copy_id == keep)) continue;
    if (than && !is_spare(c) && !(c.idle_since < *than)) continue;
    if (asked_since && !is_spare(c) && !(c.lane_last_used < *asked_since)) continue;
    const bool first = oldest == pool.size() ||
        (is_spare(c) != is_spare(pool[oldest]) ? is_spare(c) : c.idle_since < pool[oldest].idle_since);
    if (first) oldest = i;
  }
  return oldest;
}

// Two minutes: a pause between turns usually ends sooner and then costs nothing, while a lane left longer would hold
// card memory for hours. Putting a page back takes a fraction of a second, reading it again takes minutes.
inline constexpr int32_t kStandbyIdleS = 120;

// Seconds a lane idles before it moves, 0 for never. Asked for nothing (-1), it is on only where the card has memory
// of its own: in shared memory a copy frees nothing.
[[nodiscard]] constexpr int32_t standby_idle_s(int32_t asked, bool card_has_own_memory) noexcept {
  return asked >= 0 ? asked : (card_has_own_memory ? kStandbyIdleS : 0);
}

// Of 100 parts of the pages' room on the card, how many may be in use before the clock moves an idle lane out. Below
// that nobody needs the room, while host memory fills up with pages that then push each other out.
inline constexpr int32_t kStandbyFromPct = 75;

// Whether idle pages may stay on the card for now. Not where nobody said how much room there is (0).
[[nodiscard]] constexpr bool card_has_room(size_t used_bytes, size_t limit_bytes, int32_t from_pct) noexcept {
  return limit_bytes > 0u && used_bytes < limit_bytes / 100u * static_cast<size_t>(std::clamp(from_pct, 0, 100));
}

// The most bytes standby pages may take: what was asked for, else three eighths of the host's memory. The AMD driver
// pins no more than half of it, for everything together. A host that cannot say how much it has (0) is held by its
// free-memory floor alone.
[[nodiscard]] constexpr size_t standby_budget(int32_t asked_mib, size_t host_total_bytes) noexcept {
  if (asked_mib > 0) return static_cast<size_t>(asked_mib) << 20;
  return host_total_bytes > 0u ? host_total_bytes / 8u * 3u : std::numeric_limits<size_t>::max();
}

// What standby must leave free on the host, for everything else that lives there: an eighth of it, or more if asked.
[[nodiscard]] constexpr size_t standby_host_floor(int32_t min_free_mib, size_t host_total_bytes) noexcept {
  return std::max(min_free_mib > 0 ? static_cast<size_t>(min_free_mib) << 20 : size_t{0}, host_total_bytes / 8u);
}

struct RingRows {
  int32_t start = 0;
  int32_t count = 0;
};

// The rows before `to` that a ring of `cap` still holds, for a page written as far as `written` whose history began at
// `from`. The oldest is only ever read when nothing was overwritten yet: then it is row 0, inside a short page's window.
[[nodiscard]] constexpr RingRows ring_rows_held(int32_t from, int32_t to, int32_t written, int32_t cap) noexcept {
  const int32_t start = std::min(to, std::max({0, from, written - cap}));
  return {start, to - start};
}

struct StandbyRoom {
  size_t held = 0;        // bytes the copies take now
  size_t budget = 0;      // the most they may take
  size_t host_free = 0;   // what the host has left, 0 when it cannot say
  size_t host_floor = 0;  // what must stay free

  [[nodiscard]] constexpr bool host_is_short() const noexcept { return host_free > 0u && host_free < host_floor; }
  [[nodiscard]] constexpr bool fits(size_t bytes) const noexcept {
    return bytes <= budget && held <= budget - bytes && host_free >= host_floor && bytes <= host_free - host_floor;
  }
  // Whether it would fit once the copies that may go for it, `older` bytes of them, had gone. Otherwise none should.
  [[nodiscard]] constexpr bool could_fit(size_t bytes, size_t older) const noexcept {
    return StandbyRoom{held - std::min(held, older), budget, host_free + older, host_floor}.fits(bytes);
  }
};

struct IdleLane {
  int32_t slot = -1;
  bool can_move = false;
  double idle_s = 0.0;
};

// The lane idle longest, once it has idled `after_s`; -1 for none.
[[nodiscard]] inline int32_t lane_for_standby(std::span<const IdleLane> lanes, double after_s) noexcept {
  const IdleLane* pick = nullptr;
  for (const auto& l : lanes) {
    if (l.can_move && l.idle_s >= after_s && (!pick || l.idle_s > pick->idle_s)) pick = &l;
  }
  return pick ? pick->slot : -1;
}

// Whether a caller who shares `rows` of a copy is the one who left it: she asks again with all she had asked, and only
// what she was answered may be written otherwise now, or the few tokens that open an answer. Callers who share long
// instructions share most of a copy too, and are not her.
[[nodiscard]] constexpr bool is_her_own_copy(size_t rows, int32_t asked_rows) noexcept {
  return asked_rows > 0 && rows + 16u >= static_cast<size_t>(asked_rows);
}

// Whether a caller who shares `shared` rows of a page of `rows` goes on from it: she has all that was asked there, and at
// least half of it. One who opens with the same long instructions and asks something else as short has nearly all that was
// asked too, and a long answer would be lost for him. Where her own answer was longer than all before it she is not told
// from him: her page then steps aside and comes back to her, and nothing is lost.
[[nodiscard]] constexpr bool goes_on_from(int32_t shared, int32_t asked_rows, int32_t rows) noexcept {
  const int32_t asked = asked_rows > 0 && asked_rows < rows ? asked_rows : rows;
  return shared >= rows / 2 && is_her_own_copy(static_cast<size_t>(shared > 0 ? shared : 0), asked);
}

// Whole pages that rows [0, rows) touch.
[[nodiscard]] constexpr size_t pages_for_rows(size_t rows, size_t row_bytes, size_t page_bytes) noexcept {
  return page_bytes ? (rows * row_bytes + page_bytes - 1u) / page_bytes : 0u;
}

// What a lane still backs past the rows it has. Nothing reads those pages again: a lane that was rewound for a
// shorter page kept them, and if it grows it writes them anew.
struct DeadPages {
  int32_t slot = -1;
  bool idle = false;  // no request, clone or batch is using the lane
  size_t bytes = 0;
};

// The lane to take dead pages from: the idle one holding the most, or -1 when none holds any.
[[nodiscard]] inline int32_t most_dead_pages(std::span<const DeadPages> lanes) noexcept {
  const DeadPages* most = nullptr;
  for (const auto& l : lanes) {
    if (l.idle && l.bytes > 0u && (!most || l.bytes > most->bytes)) most = &l;
  }
  return most ? most->slot : -1;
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


enum class Room { Held, Short, Broken };  // Short: a card has no pages left. Broken: something else went wrong.

// Holds room for every caller of a step before it runs, `callers` oldest first. When a card is short the longest-idle walk
// leaves (`evict_idle`, false once nothing is idle). Only then does a caller pay, and it is the newest, one at a time.
template <class Reserve, class EvictIdle, class Fail>
void hold_room_or_newest_pays(std::vector<int32_t>& callers, Reserve&& reserve, EvictIdle&& evict_idle, Fail&& fail) {
  for (size_t i = 0; i < callers.size();) {
    const Room r = reserve(callers[i]);
    if (r == Room::Held) {
      ++i;
      continue;
    }
    if (r == Room::Short && evict_idle()) continue;
    const size_t pays = (r == Room::Short) ? callers.size() - 1u : i;
    fail(callers[pays], r);
    callers.erase(callers.begin() + static_cast<std::ptrdiff_t>(pays));
  }
}

// The same, but nobody pays: false when the room cannot be had from idle walks alone (or without them, `may_evict` false).
template <class Reserve, class EvictIdle>
[[nodiscard]] bool try_hold_room(std::span<const int32_t> callers, bool may_evict, Reserve&& reserve, EvictIdle&& evict_idle) {
  for (const int32_t c : callers) {
    for (;;) {
      const Room r = reserve(c);
      if (r == Room::Held) break;
      if (r != Room::Short || !may_evict || !evict_idle()) return false;
    }
  }
  return true;
}

}  // namespace kps::keel::muse_kv
