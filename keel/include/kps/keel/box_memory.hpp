// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// One memory rule for every serve on a box.
//
// When the box has less free memory than its floor, the idle conversation whose time runs out first gives way, whichever
// serve holds it. Its time is when it was last active plus how long it is to be kept. One being read or written is never
// offered, so it never goes.
//
// The serves share a board: a directory with one small note a serve, readable with `cat`. Nobody asks and nobody answers,
// and no serve touches another's memory. Once a turn each serve
//   1. writes its own note: what it could give, and when each of those runs out;
//   2. reads the other notes, and only then the free memory;
//   3. frees its own first conversation if the box is short and none on the board runs out before it.
// It writes its next note after that memory is free. So whoever reads the new note also sees the freed memory, and two
// serves never give up a conversation each for the same need. Giving takes no lock.
//
// Taking a large step does: board and memory are read and "I am taking this" is written as one act, or two serves could
// each take the same free memory at the same moment. The lock is the kernel's, gone with a process that dies, and nobody
// waits longer than a tenth of a second for it.
//
// A note without a new heartbeat for five seconds is passed over, and so is one that makes no sense, or whose serve does
// not give although it is its turn. Below half the floor a serve frees its own first conversation without looking at the
// board. A serve without a board follows the same rule for itself alone.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <grp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace kps::keel {

struct HostMemory {
  uint64_t total = 0;
  uint64_t available = 0;  // 0: the host cannot say
  std::chrono::milliseconds lag{0};  // how long a change may take to show: until then nobody gives again on this reading
};

inline HostMemory read_host_memory() noexcept {
  HostMemory m;
#if defined(__linux__)
  if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
    char line[256];
    unsigned long long kib = 0;
    while ((m.total == 0u || m.available == 0u) && std::fgets(line, sizeof(line), f)) {
      if (std::sscanf(line, "MemTotal: %llu", &kib) == 1) m.total = kib * 1024u;
      else if (std::sscanf(line, "MemAvailable: %llu", &kib) == 1) m.available = kib * 1024u;
    }
    std::fclose(f);
  }
#elif defined(__APPLE__)
  static const mach_port_t host = mach_host_self();  // each call takes a new reference
  vm_size_t page = 0;
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_page_size(host, &page) == KERN_SUCCESS &&
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
    // free_count already holds the speculative pages; purgeable ones sit on the queues counted here.
    m.available = (static_cast<uint64_t>(vm.free_count) + vm.inactive_count) * page;
    m.lag = std::chrono::seconds(2);  // the counters are refreshed once a second
  }
  const long pages = ::sysconf(_SC_PHYS_PAGES), size = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && size > 0) m.total = static_cast<uint64_t>(pages) * static_cast<uint64_t>(size);
#endif
  return m;
}

// What must stay free on a box that was given no floor: a sixteenth of its memory, 2 GiB at least and 8 at most. Linux
// keeps its own reserve outside what it calls available, so this is for growth until the first conversation has gone.
[[nodiscard]] constexpr uint64_t default_box_floor(uint64_t total) noexcept {
  return std::clamp<uint64_t>(total / 16u, 2ull << 30, 8ull << 30);
}

class BoxMemory {
 public:
  using Clock = std::chrono::steady_clock;  // one clock for all processes of a machine
  using Time = Clock::time_point;

  // A caller who waits comes before every conversation nobody has asked for.
  static constexpr Time kWaiting = Time::max();
  // A conversation that sits in a lane keeps its turn mark until all else has gone: a mark is small and worth a whole page.
  static constexpr std::chrono::hours kMarkLast{24 * 365};

  static constexpr std::chrono::seconds kStale{5};       // without a heartbeat for this long a note is passed over
  static constexpr std::chrono::seconds kPatience{10};   // and this long may a serve whose turn it is not give
  static constexpr std::chrono::milliseconds kBeat{250}; // an unchanged note is written again this often
  static constexpr size_t kMostWalks = 64;               // a note lists the first ones; the rest have later turns

  struct Walk {          // an idle conversation this serve could give up
    Time runs_out{};     // last active + how long it is kept
    uint64_t bytes = 0;  // what the box gets back
  };

  struct Options {
    std::string name = "annul";
    uint64_t floor_bytes = 0;      // 0: default_box_floor
    std::string board = "off";     // off: none, this serve alone; auto: this user's own; else a directory
    std::string group;             // for a directory shared between users: the group that may write in it
    std::function<HostMemory()> read_memory;  // for tests
  };

  explicit BoxMemory(Options o) : o_(std::move(o)) {
    if (!o_.read_memory) o_.read_memory = [] { return read_host_memory(); };
    const HostMemory m = o_.read_memory();
    total_ = m.total;
    own_floor_ = o_.floor_bytes > 0u ? o_.floor_bytes : default_box_floor(m.total);
    if (m.total > 0u) own_floor_ = std::min(own_floor_, m.total / 2u);
    floor_ = own_floor_;
    std::random_device rd;
    id_ = (static_cast<uint64_t>(rd()) << 32 | rd()) | 1u;
    if (o_.board != "off") open_board();
  }
  BoxMemory(const BoxMemory&) = delete;
  BoxMemory& operator=(const BoxMemory&) = delete;
  ~BoxMemory() {
    started();
    if (!file_.empty()) (void)::unlink(file_.c_str());
  }

  // Once a turn, and again after each conversation freed, until it answers -1: which of `mine` must go now.
  [[nodiscard]] int must_give(std::span<const Walk> mine) {
    started();
    const std::lock_guard lk(mu_);
    int first = -1;
    for (size_t i = 0; i < mine.size(); ++i) {
      if (first < 0 || mine[i].runs_out < mine[static_cast<size_t>(first)].runs_out) first = static_cast<int>(i);
    }
    const Time now = Clock::now();
    count_gift(now);
    note_is_old_ |= taking_ > 0u;
    taking_ = 0u;  // what was granted has been taken by now, and shows in the memory
    if (wants_ > 0u && now - asked_at_ > std::chrono::seconds(2)) wants_ = 0u, note_is_old_ = true;  // who asked has not come back
    write_note(mine, now);
    read_board(now);
    if (!read_available() || first < 0 || now - last_gift_ < lag_) return -1;
    const Walk& w = mine[static_cast<size_t>(first)];
    const Turn t = whose_turn(w, now);
    if (!t.mine) return -1;
    giving_ = w.bytes;
    giving_for_ = t.for_whom;
    return first;
  }

  // Whether `bytes` more may be taken now for something that runs out at `rank`. Conversations that run out before it make
  // way, but only if all of them together are enough: otherwise none should. Half the floor may be lent for it, which they
  // pay back in their next turn. A step too large for that is announced on the board; ask again next turn.
  // A small step for a caller at work (kWaiting, a sixteenth of the floor at most: a turn mark) is lent even if nothing
  // older can make up for it. It is worth a whole conversation read again.
  [[nodiscard]] bool may_take(uint64_t bytes, Time rank) {
    const std::lock_guard lk(mu_);
    return grant(bytes, rank);
  }

  // Before a serve loads: announces what it is about to take and waits until the others have made room, `at_most` this
  // long. False if they did not; the serve then starts as it would have without a board. Until its first turn, or
  // started(), the board shows what it has still to take.
  bool wait_to_start(uint64_t bytes, std::chrono::milliseconds at_most) {
    const Time until = Clock::now() + at_most;
    bool room = false;
    for (;;) {
      {
        const std::lock_guard lk(mu_);
        room = grant(bytes, kWaiting);
        if (room || wants_ == 0u || Clock::now() >= until) break;
      }
      ::usleep(50'000);
    }
    const std::lock_guard lk(mu_);
    if (dir_.empty() || available_ == 0u) return room;
    loading_ = true;
    loader_ = std::thread([this, bytes, room, had = available_] {
      std::unique_lock lk(mu_);
      for (uint64_t seen = 0; loading_; loaded_.wait_for(lk, 2 * kBeat)) {
        if (read_available() && available_ < had) seen = std::max(seen, had - available_);
        const uint64_t left = bytes - std::min(bytes, seen);
        taking_ = room ? left : 0u;
        wants_ = room ? 0u : left;  // not granted: the others keep making room while it loads
        wants_rank_ = kWaiting;
        asked_at_ = Clock::now();
        note_is_old_ = true;
        write_note({}, Clock::now());
      }
      wants_ = taking_ = 0u;
      note_is_old_ = true;
    });
    return room;
  }
  void started() {
    {
      const std::lock_guard lk(mu_);
      loading_ = false;
    }
    loaded_.notify_all();
    if (loader_.joinable()) loader_.join();
  }

  // The floor in force: the highest any serve on the board asks for, so that all go by the same.
  [[nodiscard]] uint64_t floor() const noexcept { return floor_.load(std::memory_order_relaxed); }
  [[nodiscard]] bool has_board() const { const std::lock_guard lk(mu_); return !dir_.empty(); }
  [[nodiscard]] std::string why_alone() const { const std::lock_guard lk(mu_); return why_alone_; }

  // For /health, from any thread.
  [[nodiscard]] std::string json() const {
    const std::lock_guard lk(mu_);
    const Time now = Clock::now();
    const auto ago = [&](Time t) { return std::to_string(std::chrono::duration_cast<std::chrono::seconds>(now - t).count()); };
    std::string s = "{\"board\":\"" + (dir_.empty() ? std::string("none") : dir_) + "\"";
    if (!why_alone_.empty()) s += ",\"alone_because\":\"" + clean(why_alone_) + "\"";
    s += ",\"floor_bytes\":" + std::to_string(floor()) + ",\"available_bytes\":" + std::to_string(available_) +
         ",\"gave\":{\"walks\":" + std::to_string(gave_count_) + ",\"bytes\":" + std::to_string(gave_bytes_) +
         ",\"for_others\":" + std::to_string(gave_others_);
    if (gave_count_ > 0u) s += ",\"last_s_ago\":" + ago(last_gave_) + ",\"last_bytes\":" + std::to_string(last_gave_bytes_) + ",\"last_for\":\"" + clean(last_gave_for_) + "\"";
    s += "},\"got_from_others\":{\"walks\":" + std::to_string(got_count_) + ",\"bytes\":" + std::to_string(got_bytes_);
    if (got_count_ > 0u) s += ",\"last_s_ago\":" + ago(last_got_) + ",\"last_from\":\"" + clean(last_got_from_) + "\"";
    s += "},\"others\":[";
    for (size_t i = 0; i < board_.size(); ++i) {
      const auto& n = board_[i];
      uint64_t could = 0;
      for (const auto& w : n.walks) could += w.bytes;
      s += (i ? ",{" : "{") + std::string("\"name\":\"") + clean(n.name) + "\",\"pid\":" + std::to_string(n.pid) + ",\"floor_bytes\":" + std::to_string(n.floor) +
           ",\"walks\":" + std::to_string(n.walks.size()) + ",\"could_give_bytes\":" + std::to_string(could) + ",\"wants_bytes\":" + std::to_string(n.wants + n.taking) +
           ",\"gave_walks\":" + std::to_string(n.gave_count);
      if (!n.walks.empty()) s += ",\"first_runs_out_in_s\":" + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(n.walks.front().runs_out - now).count());
      s += "}";
    }
    return s + "]}";
  }

 private:
  struct Note {
    uint64_t id = 0, floor = 0, wants = 0, taking = 0, gave_count = 0, gave_bytes = 0;
    int64_t pid = 0;
    Time beat{}, wants_rank{}, lent{};
    std::string name;
    std::vector<Walk> walks;  // the first to run out first
  };
  struct Turn { bool mine = false; std::string for_whom; };

  static int64_t ns(Time t) noexcept { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); }
  static Time at(int64_t n) noexcept { return n == std::numeric_limits<int64_t>::max() ? Time::max() : Time(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(n))); }
  static std::string clean(std::string_view s) {
    std::string o;
    for (const char c : s) o += (c >= ' ' && c < 127 && c != '"' && c != '\\') ? c : '_';
    return o;
  }

  bool read_available() {
    const HostMemory m = o_.read_memory();
    if (m.available > 0u) available_ = m.available;
    lag_ = m.lag;
    return m.available > 0u;
  }

  // One taker at a time on a box. Whoever finds the lock held for long goes on without it.
  struct Lock {
    int fd = -1;
    explicit Lock(const std::string& dir, bool shared) {
      if (dir.empty()) return;
      const std::string f = dir + "/.taking";
      if ((fd = ::open(f.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) < 0) {
        fd = ::open(f.c_str(), O_RDONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd >= 0 && shared) (void)::fchmod(fd, 0640);  // whatever the process masks: the others must be able to read it
      }
      for (int i = 0; fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) != 0 && i < 100; ++i) ::usleep(1000);
    }
    ~Lock() { if (fd >= 0) ::close(fd); }
    Lock(const Lock&) = delete;
    Lock& operator=(const Lock&) = delete;
  };

  bool grant(uint64_t bytes, Time rank) {
    const Lock one_at_a_time(dir_, shared_);
    const Time now = Clock::now();
    read_board(now);
    const uint64_t asked = std::exchange(wants_, 0u);
    note_is_old_ |= asked > 0u || taking_ > 0u;
    taking_ = 0u;
    if (!read_available()) return true;  // a host that cannot say holds nobody back
    uint64_t others = 0, earlier = 0;    // granted to others and not yet to be seen in the memory, or asked for with more right
    for (const auto& n : board_) others += n.taking + (n.wants_rank > rank ? n.wants : 0u);
    for (const auto& w : mine_) if (w.runs_out < rank) earlier += w.bytes;
    for (const auto& n : board_) for (const auto& w : n.walks) if (w.runs_out < rank) earlier += w.bytes;
    const uint64_t lowest = floor(), need = lowest + others + bytes;
    const bool small = rank == kWaiting && bytes <= lowest / 16u;
    const bool fits = available_ >= need, lent = !fits && (small || available_ + earlier >= need) && available_ >= lowest / 2u + others + bytes;
    if (fits || lent) {
      taking_ = bytes;
      if (lent) lent_at_ = now;
    } else if (available_ + earlier >= need) {
      wants_ = bytes;
      wants_rank_ = rank;
      asked_at_ = now;
    }
    note_is_old_ |= taking_ > 0u || wants_ > 0u;
    write_note(std::vector<Walk>(mine_), now);
    return fits || lent;
  }

  // What the serves ask for that runs out later than `rank`.
  [[nodiscard]] uint64_t wanted(Time rank) const noexcept {
    uint64_t w = wants_rank_ > rank ? wants_ : 0u;
    for (const auto& n : board_) if (n.wants_rank > rank) w += n.wants;
    return w;
  }

  [[nodiscard]] Turn whose_turn(const Walk& w, Time now) {
    const uint64_t lowest = floor();
    std::string whom = "the box";
    Time latest = now - kStale;
    for (const auto& n : board_) if (n.lent > latest) latest = n.lent, whom = n.name;
    if (lent_at_ > latest) whom = "itself";
    for (const auto& n : board_) if (n.wants > 0u && n.wants_rank > w.runs_out) whom = n.name;
    if (available_ < lowest / 2u) return {true, whom};
    if (available_ >= lowest + wanted(w.runs_out)) { slow_.clear(); return {}; }
    for (const auto& n : board_) {
      if (n.walks.empty()) continue;
      const Walk& o = n.walks.front();
      if (o.runs_out > w.runs_out || (o.runs_out == w.runs_out && n.id > id_)) continue;
      auto [it, fresh] = slow_.try_emplace(n.id, Slow{o.runs_out, now});
      if (!fresh && it->second.first != o.runs_out) it->second = {o.runs_out, now};
      if (now - it->second.since < kPatience) return {};  // its turn, not mine
    }
    return {true, whom};
  }

  void count_gift(Time now) {
    if (giving_ == 0u) return;
    ++gave_count_;
    gave_bytes_ += giving_;
    last_gave_ = last_gift_ = now;
    last_gave_bytes_ = giving_;
    if (giving_for_ != "the box" && giving_for_ != "itself") ++gave_others_;
    last_gave_for_ = giving_for_;
    giving_ = 0u;
    note_is_old_ = true;
  }

  // --- the board ----------------------------------------------------------------------------------------------------

  void open_board() {
    const auto alone = [&](std::string why) { why_alone_ = std::move(why); dir_.clear(); };
    std::string dir = o_.board;
    if (dir == "auto") {
#if defined(__linux__)
      if (::access("/dev/shm", W_OK) != 0) return alone("no /dev/shm");
      dir = "/dev/shm/annul-box-memory." + std::to_string(::geteuid());
#else
      std::error_code ec;
      dir = (std::filesystem::temp_directory_path(ec) / ("annul-box-memory." + std::to_string(::geteuid()))).string();
#endif
    }
    gid_t gid = static_cast<gid_t>(-1);
    if (!o_.group.empty()) {
      const struct group* g = ::getgrnam(o_.group.c_str());
      if (g == nullptr) return alone("no group '" + o_.group + "'");
      gid = g->gr_gid;
    }
    if (::mkdir(dir.c_str(), 0700) == 0 && !o_.group.empty()) {
      if (::chown(dir.c_str(), static_cast<uid_t>(-1), gid) != 0 || ::chmod(dir.c_str(), 02770) != 0) return alone("cannot give " + dir + " to its group");
    }
    // A directory another user made is only trusted if it is root's or belongs to the group that was named.
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return alone(dir + " is not a directory");
    if (st.st_uid != ::geteuid() && st.st_uid != 0 && !(gid != static_cast<gid_t>(-1) && st.st_gid == gid)) return alone(dir + " belongs to another user");
    if ((st.st_mode & S_IWOTH) != 0) return alone(dir + " can be written by anyone");
    if (::access(dir.c_str(), R_OK | W_OK | X_OK) != 0) return alone("no permission to write in " + dir);
    dir_ = dir;
    file_ = dir_ + "/" + std::to_string(::getpid()) + "-" + std::to_string(id_ % 1000000u);
    shared_ = gid != static_cast<gid_t>(-1);
  }

  // The note is replaced whole, so a reader never sees half of one.
  void write_note(std::span<const Walk> mine, Time now) {
    std::vector<Walk> w(mine.begin(), mine.end());
    std::sort(w.begin(), w.end(), [](const Walk& a, const Walk& b) { return a.runs_out < b.runs_out; });
    if (w.size() > kMostWalks) w.resize(kMostWalks);
    const bool same = w.size() == mine_.size() && std::equal(w.begin(), w.end(), mine_.begin(), [](const Walk& a, const Walk& b) { return a.runs_out == b.runs_out && a.bytes == b.bytes; });
    mine_ = std::move(w);
    if (dir_.empty() || (same && !note_is_old_ && now - last_note_ < kBeat)) return;
    std::string s = "annul-box-memory 1\nid " + std::to_string(id_) + "\npid " + std::to_string(::getpid()) + "\nname " + clean(o_.name) +
                    "\nbeat " + std::to_string(ns(now)) + "\nfloor " + std::to_string(own_floor_) +
                    "\nwants " + std::to_string(wants_) + " " + std::to_string(ns(wants_rank_)) + "\ntaking " + std::to_string(taking_) +
                    "\nlent " + std::to_string(ns(lent_at_)) +
                    "\ngave " + std::to_string(gave_count_) + " " + std::to_string(gave_bytes_) + "\n";
    for (const auto& x : mine_) s += "walk " + std::to_string(ns(x.runs_out)) + " " + std::to_string(x.bytes) + "\n";
    s += "end\n";
    const std::string tmp = file_ + ".new";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    bool ok = fd >= 0 && (!shared_ || ::fchmod(fd, 0640) == 0) && ::write(fd, s.data(), s.size()) == static_cast<ssize_t>(s.size());
    if (fd >= 0) ::close(fd);
    ok = ok && ::rename(tmp.c_str(), file_.c_str()) == 0;
    if (!ok && ::access(dir_.c_str(), W_OK) != 0) open_board();  // somebody cleared the directory away
    if (ok) { last_note_ = now; note_is_old_ = false; }
  }

  void read_board(Time now) {
    std::vector<Note> found;
    if (DIR* d = dir_.empty() ? nullptr : ::opendir(dir_.c_str())) {
      while (const dirent* e = ::readdir(d)) {
        const std::string_view f = e->d_name;
        if (f.empty() || f.front() == '.' || f.ends_with(".new")) continue;
        Note n;
        if (read_note(dir_ + "/" + std::string(f), n) && n.id != id_ && makes_sense(n, now)) found.push_back(std::move(n));
      }
      ::closedir(d);
    }
    const bool asked = wants_ > 0u || now - lent_at_ < kStale;
    for (const auto& n : found) {  // what the others gave while this serve asked for room or had borrowed it
      for (const auto& was : board_) {
        if (was.id != n.id || n.gave_count <= was.gave_count) continue;
        last_gift_ = now;
        if (!asked) continue;
        got_count_ += n.gave_count - was.gave_count;
        got_bytes_ += n.gave_bytes - std::min(n.gave_bytes, was.gave_bytes);
        last_got_ = now;
        last_got_from_ = n.name;
      }
    }
    board_ = std::move(found);
    uint64_t f = own_floor_;
    for (const auto& n : board_) f = std::max(f, n.floor);
    floor_.store(f, std::memory_order_relaxed);
  }

  static bool read_note(const std::string& path, Note& n) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    char buf[8192];
    const ssize_t got = ::read(fd, buf, sizeof(buf));
    ::close(fd);
    if (got <= 0) return false;
    std::string_view s(buf, static_cast<size_t>(got));
    bool head = false, end = false;
    while (!s.empty() && !end) {
      const size_t nl = s.find('\n');
      if (nl == std::string_view::npos) return false;
      const std::string line(s.substr(0, nl));
      s.remove_prefix(nl + 1);
      long long a = 0, b = 0;
      unsigned long long u = 0, v = 0;
      if (line == "annul-box-memory 1") head = true;
      else if (line == "end") end = true;
      else if (line.starts_with("name ")) n.name = line.substr(5, 48);
      else if (std::sscanf(line.c_str(), "id %llu", &u) == 1) n.id = u;
      else if (std::sscanf(line.c_str(), "pid %lld", &a) == 1) n.pid = a;
      else if (std::sscanf(line.c_str(), "beat %lld", &a) == 1) n.beat = at(a);
      else if (std::sscanf(line.c_str(), "floor %llu", &u) == 1) n.floor = u;
      else if (std::sscanf(line.c_str(), "wants %llu %lld", &u, &b) == 2) n.wants = u, n.wants_rank = at(b);
      else if (std::sscanf(line.c_str(), "taking %llu", &u) == 1) n.taking = u;
      else if (std::sscanf(line.c_str(), "lent %lld", &a) == 1) n.lent = at(a);
      else if (std::sscanf(line.c_str(), "gave %llu %llu", &u, &v) == 2) n.gave_count = u, n.gave_bytes = v;
      else if (std::sscanf(line.c_str(), "walk %lld %llu", &a, &u) == 2 && n.walks.size() < kMostWalks) n.walks.push_back({at(a), u});
    }
    return head && end && n.id != 0u;
  }

  [[nodiscard]] bool makes_sense(const Note& n, Time now) const noexcept {
    if (n.beat > now + std::chrono::seconds(1) || now - n.beat > kStale) return false;
    if (total_ > 0u && (n.floor > total_ / 2u || n.wants > total_ || n.taking > total_)) return false;
    for (size_t i = 0; i < n.walks.size(); ++i) {
      if ((total_ > 0u && n.walks[i].bytes > total_) || (i > 0 && n.walks[i].runs_out < n.walks[i - 1].runs_out)) return false;
    }
    return true;
  }

  Options o_;
  std::string dir_, file_, why_alone_;
  bool shared_ = false;
  uint64_t id_ = 0, total_ = 0, own_floor_ = 0, available_ = 0;
  std::vector<Walk> mine_;
  std::vector<Note> board_;
  Time last_note_{};
  bool note_is_old_ = true;
  uint64_t wants_ = 0, taking_ = 0;  // asked for; granted and not yet to be seen in the memory
  Time wants_rank_{}, asked_at_{}, lent_at_{};
  std::atomic<uint64_t> floor_{0};
  mutable std::mutex mu_;
  std::condition_variable loaded_;
  std::thread loader_;
  bool loading_ = false;
  struct Slow { Time first{}, since{}; };
  std::map<uint64_t, Slow> slow_;  // whose turn it has been, and since when
  uint64_t giving_ = 0, gave_count_ = 0, gave_bytes_ = 0, gave_others_ = 0, last_gave_bytes_ = 0;
  uint64_t got_count_ = 0, got_bytes_ = 0;
  std::string giving_for_, last_gave_for_, last_got_from_;
  Time last_gave_{}, last_got_{}, last_gift_{};
  std::chrono::milliseconds lag_{0};
};

}  // namespace kps::keel
