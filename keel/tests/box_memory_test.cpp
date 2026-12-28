// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// One memory rule for every serve on a box, tried with real processes on a made-up box: a counter in shared memory stands
// for what is taken, and each process takes and frees from it.
#include "kps/keel/box_memory.hpp"

#include <atomic>
#include <cassert>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>

#include <sys/mman.h>
#include <sys/wait.h>

using namespace kps::keel;
using namespace std::chrono_literals;
using Walk = BoxMemory::Walk;
using Time = BoxMemory::Time;

namespace {

constexpr uint64_t kGiB = 1ull << 30, kTotal = 128 * kGiB, kFloor = 8 * kGiB;
constexpr int kServes = 4, kWalks = 40;

struct Box {  // shared by all processes of a test
  std::atomic<uint64_t> used{0}, least{UINT64_MAX};
  std::atomic<int> order{0};
  std::atomic<bool> go{false}, done{false};
  std::atomic<int> gone_as[kServes][kWalks];  // which place a walk had among those given up, 0 while it stands
  std::atomic<bool> flag[8];
  [[nodiscard]] uint64_t left() const { return kTotal - std::min(kTotal, used.load()); }
  void take(uint64_t b) {
    used += b;
    uint64_t l = left(), m = least.load();
    while (l < m && !least.compare_exchange_weak(m, l)) {}
  }
};

struct Page { Time runs_out{}; uint64_t bytes = 0; int id = 0; };

#define CHECK(c) do { if (!(c)) { std::cerr << "FAILED line " << __LINE__ << ": " #c "\n"; std::_Exit(1); } } while (0)

std::string scratch() {
  static int n = 0;
  auto d = std::filesystem::temp_directory_path() / ("box-memory-test." + std::to_string(::getpid()) + "." + std::to_string(n++));
  std::filesystem::remove_all(d);
  return d.string();
}

BoxMemory::Options options(const std::string& name, const std::string& board, Box& box) {
  BoxMemory::Options o;
  o.name = name;
  o.floor_bytes = kFloor;
  o.board = board;
  o.read_memory = [&box] { return HostMemory{kTotal, std::max<uint64_t>(1, box.left())}; };
  return o;
}

// A serve as they all are: a turn every few milliseconds, in which it gives what it must.
struct Serve {
  Box& box;
  int who;
  BoxMemory mem;
  std::vector<Page> pages;
  Serve(Box& b, int w, const std::string& board) : box(b), who(w), mem(options("serve-" + std::to_string(w), board, b)) {}
  void hold(int id, Time runs_out, uint64_t bytes) { pages.push_back({runs_out, bytes, id}); box.take(bytes); }
  [[nodiscard]] std::vector<Walk> list() const {
    std::vector<Walk> w;
    for (const auto& p : pages) w.push_back({p.runs_out, p.bytes});
    return w;
  }
  int turn() {
    int gave = 0;
    for (int i; (i = mem.must_give(list())) >= 0; ++gave) {
      const Page p = pages[static_cast<size_t>(i)];
      box.gone_as[who][p.id] = ++box.order;
      box.used -= p.bytes;
      pages.erase(pages.begin() + i);
    }
    return gave;
  }
  void live_until_done() { while (!box.done) { turn(); ::usleep(3000); } }
};

struct Play {
  Box* box = nullptr;
  std::string board = scratch();
  std::vector<pid_t> kids;
  Play() {
    box = static_cast<Box*>(::mmap(nullptr, sizeof(Box), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0));
    CHECK(box != MAP_FAILED);
    new (box) Box();
  }
  template <class F> pid_t act(F&& f) {
    const pid_t p = ::fork();
    if (p == 0) { f(); std::_Exit(0); }
    kids.push_back(p);
    return p;
  }
  void wait_for(std::function<bool()> ok, std::chrono::milliseconds most, const char* what) {
    const auto until = std::chrono::steady_clock::now() + most;
    while (!ok()) {
      if (std::chrono::steady_clock::now() > until) { std::cerr << "waited in vain for: " << what << "\n"; for (pid_t k : kids) ::kill(k, SIGKILL); std::_Exit(1); }
      ::usleep(2000);
    }
  }
  void end() {
    box->done = true;
    for (const pid_t k : kids) { int st = 0; ::waitpid(k, &st, 0); CHECK(WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) == 0)); }
    std::filesystem::remove_all(board);
    ::munmap(box, sizeof(Box));
  }
};

size_t notes(const std::string& dir) {
  size_t n = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) n += e.path().extension() != ".new";
  return n;
}

// Three serves whose conversations run out in turn. The box fills; they go in the order of their time, whoever holds
// them, one at a time, and no more of them than the need.
void test_the_first_to_run_out_goes_whoever_holds_it() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  for (int w = 0; w < 3; ++w) {
    p.act([&, w] {
      Serve s(*p.box, w, p.board);
      for (int i = 0; i < 10; ++i) s.hold(i, t0 + std::chrono::minutes(3 * i + w), kGiB);  // times 0..29, dealt round
      s.turn();
      p.box->flag[w] = true;
      s.live_until_done();
    });
  }
  p.wait_for([&] { return p.box->flag[0] && p.box->flag[1] && p.box->flag[2]; }, 5s, "three serves");
  CHECK(p.box->order == 0);  // 30 GiB held, 98 left: nobody gives
  for (int step = 0; step < 95; ++step) { p.box->take(kGiB); ::usleep(4000); }  // someone else fills the box to 3 GiB left
  p.wait_for([&] { return p.box->left() >= kFloor; }, 5s, "room");
  ::usleep(100'000);
  const int gone = p.box->order;
  CHECK(gone == 5);  // 98 - 95 = 3 left, 8 wanted: five walks of a GiB, not one more
  for (int k = 0; k < 30; ++k) CHECK((p.box->gone_as[k % 3][k / 3] != 0) == (k < gone));
  for (int k = 0; k < gone; ++k) CHECK(p.box->gone_as[k % 3][k / 3] == k + 1);
  p.end();
}

// A crowd of short-lived conversations never pushes out one that is kept long, although it has rested longer.
void test_a_long_kept_one_outlives_a_crowd() {
  Play p;
  const Time now = std::chrono::steady_clock::now();
  p.act([&] {
    Serve s(*p.box, 0, p.board);
    s.hold(0, now - 2h + 29h, 4 * kGiB);  // resting for two hours, kept for 29
    s.turn(); p.box->flag[0] = true; s.live_until_done();
  });
  p.act([&] {
    Serve s(*p.box, 1, p.board);
    for (int i = 0; i < 20; ++i) s.hold(i, now - std::chrono::minutes(i) + 30min, kGiB);  // fresher, kept for 30 minutes
    s.turn(); p.box->flag[1] = true; s.live_until_done();
  });
  p.wait_for([&] { return p.box->flag[0] && p.box->flag[1]; }, 5s, "two serves");
  for (int i = 0; i < 114; ++i) { p.box->take(kGiB); ::usleep(3000); }
  p.wait_for([&] { return p.box->left() >= kFloor; }, 5s, "room");
  CHECK(p.box->gone_as[0][0] == 0);
  CHECK(p.box->gone_as[1][19] == 1);  // the one that rested longest of the crowd went first
  p.end();
}

// Two serves announce a large step at the same moment. Each gets its room, and what goes is what both together need.
void test_two_in_need_at_once() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  p.box->take(94 * kGiB);
  p.act([&] {
    Serve s(*p.box, 0, p.board);
    for (int i = 0; i < 24; ++i) s.hold(i, t0 + std::chrono::minutes(i), kGiB);  // 10 left
    s.turn(); p.box->flag[0] = true; s.live_until_done();
  });
  p.wait_for([&] { return p.box->flag[0].load(); }, 5s, "the holder");
  for (int w = 1; w <= 2; ++w) {
    p.act([&, w] {
      Serve s(*p.box, w, p.board);
      while (!p.box->go) ::usleep(100);
      CHECK(s.mem.wait_to_start(6 * kGiB, 5s));
      ::usleep(100'000);  // a page is allocated some time after it was granted, and then at once
      p.box->take(6 * kGiB);
      p.box->flag[w] = true;
      s.live_until_done();
    });
  }
  p.box->go = true;
  p.wait_for([&] { return p.box->flag[1] && p.box->flag[2]; }, 9s, "both starts");
  p.wait_for([&] { return p.box->left() >= kFloor; }, 5s, "the floor");
  ::usleep(100'000);
  CHECK(p.box->order == 10);  // 12 needed, 2 to spare
  CHECK(p.box->least >= kFloor / 2);
  p.end();
}

// A serve loads for a while. What it has still to take is not given to another who asks meanwhile.
void test_a_start_is_not_overrun() {
  Play p;
  p.box->take(98 * kGiB);  // 30 left: enough for the start and the floor, and 2 to spare
  p.act([&] {
    Serve s(*p.box, 0, p.board);
    CHECK(s.mem.wait_to_start(20 * kGiB, 1s));
    p.box->flag[0] = true;
    for (int i = 0; i < 20; ++i) { ::usleep(60'000); p.box->take(kGiB); }
    s.turn(); p.box->flag[1] = true; s.live_until_done();
  });
  p.wait_for([&] { return p.box->flag[0].load(); }, 3s, "the start");
  Serve me(*p.box, 1, p.board);
  while (!p.box->flag[1]) { CHECK(!me.mem.may_take(10 * kGiB, BoxMemory::kWaiting)); ::usleep(20'000); }
  CHECK(me.mem.may_take(2 * kGiB, BoxMemory::kWaiting));  // what was to spare is there again once it has loaded
  CHECK(p.box->left() == 10 * kGiB);
  p.end();
}

// One that would run out first is killed, another is frozen. The rest go on without them.
void test_a_dead_and_a_frozen_serve_block_nobody() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  pid_t pid[3];
  for (int w = 0; w < 3; ++w) {
    pid[w] = p.act([&, w] {
      Serve s(*p.box, w, p.board);
      for (int i = 0; i < 6; ++i) s.hold(i, t0 + std::chrono::minutes(60 * w + i), kGiB);
      s.turn(); p.box->flag[w] = true; s.live_until_done();
    });
  }
  p.wait_for([&] { return p.box->flag[0] && p.box->flag[1] && p.box->flag[2]; }, 5s, "three serves");
  ::kill(pid[0], SIGKILL);
  ::kill(pid[1], SIGSTOP);
  p.box->take(105 * kGiB);  // 5 left: above half the floor, so they look at the board
  const auto from = std::chrono::steady_clock::now();
  p.wait_for([&] { return p.box->left() >= kFloor; }, 8s, "the living one to give");
  const auto took = std::chrono::steady_clock::now() - from;
  CHECK(took > 3s && took < 7s);  // once their notes were five seconds old
  CHECK(p.box->gone_as[2][0] == 1 && p.box->gone_as[2][3] == 0 && p.box->order == 3);
  ::kill(pid[1], SIGCONT);
  p.end();
}

// A serve on the board that never gives although it is its turn: the next one stops waiting for it.
void test_one_that_does_not_give() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  p.act([&] {
    Serve s(*p.box, 0, p.board);
    s.hold(0, t0, 6 * kGiB);
    p.box->flag[0] = true;
    while (!p.box->done) { (void)s.mem.must_give(s.list()); ::usleep(3000); }
  });
  p.act([&] {
    Serve s(*p.box, 1, p.board);
    for (int i = 0; i < 6; ++i) s.hold(i, t0 + std::chrono::minutes(1 + i), kGiB);
    s.turn(); p.box->flag[1] = true; s.live_until_done();
  });
  p.wait_for([&] { return p.box->flag[0] && p.box->flag[1]; }, 5s, "two serves");
  p.box->take(110 * kGiB);  // 6 left
  p.wait_for([&] { return p.box->left() >= kFloor; }, 13s, "the other to give");
  CHECK(p.box->order == 2 && p.box->gone_as[1][0] == 1 && p.box->gone_as[1][1] == 2);
  p.end();
}

// Below half the floor nobody waits for anybody.
void test_below_half_the_floor_each_frees_its_own() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  pid_t frozen = 0;
  for (int w = 0; w < 2; ++w) {
    const pid_t k = p.act([&, w] {
      Serve s(*p.box, w, p.board);
      for (int i = 0; i < 8; ++i) s.hold(i, t0 + std::chrono::minutes(60 * w + i), kGiB);
      s.turn(); p.box->flag[w] = true; s.live_until_done();
    });
    if (w == 0) frozen = k;
  }
  p.wait_for([&] { return p.box->flag[0] && p.box->flag[1]; }, 5s, "two serves");
  ::kill(frozen, SIGSTOP);
  const auto from = std::chrono::steady_clock::now();
  p.box->take(110 * kGiB);  // 2 left
  p.wait_for([&] { return p.box->left() >= kFloor / 2; }, 1s, "the living one, at once");
  CHECK(std::chrono::steady_clock::now() - from < 500ms);
  ::kill(frozen, SIGCONT);
  p.end();
}

// A page may be kept if those that run out before it can make up for it, on whichever serve; if they cannot, none goes.
void test_a_page_takes_room_only_from_earlier_ones() {
  Play p;
  const Time t0 = std::chrono::steady_clock::now() + 1h;
  p.box->take(110 * kGiB);
  p.act([&] {
    Serve s(*p.box, 0, p.board);
    s.hold(0, t0, kGiB);
    s.hold(1, t0 + 2h, 8 * kGiB);  // 9 left
    s.turn(); p.box->flag[0] = true; s.live_until_done();
  });
  p.wait_for([&] { return p.box->flag[0].load(); }, 5s, "the holder");
  Serve me(*p.box, 1, p.board);
  CHECK(me.mem.may_take(kGiB, t0 - 1min));        // 9 - 1 = 8: it simply fits
  CHECK(!me.mem.may_take(2 * kGiB, t0 - 1min));   // nothing runs out before it
  CHECK(!me.mem.may_take(3 * kGiB, t0 + 1h));     // one does, but it is not enough
  CHECK(p.box->order == 0);
  CHECK(me.mem.may_take(2 * kGiB, t0 + 1h));      // it is: half the floor is lent for a moment
  me.hold(0, t0 + 1h, 2 * kGiB);
  p.wait_for([&] { me.turn(); return p.box->left() >= kFloor; }, 2s, "the earlier one to pay it back");
  CHECK(p.box->gone_as[0][0] == 1 && p.box->order == 1);
  CHECK(me.mem.may_take(120u << 20, BoxMemory::kWaiting));  // a turn mark for a caller at work: always found
  p.end();
}

// The box is below its floor and nothing older is left to give. A caller at work still finds room for her turn mark, down to
// half the floor; a larger step, or one for a page at rest, does not.
void test_a_caller_at_work_finds_room_for_her_mark() {
  Play p;
  constexpr uint64_t kMark = 115ull << 20;
  Serve me(*p.box, 0, p.board);
  p.box->take(kTotal - 7 * kGiB);
  CHECK(me.mem.may_take(kMark, BoxMemory::kWaiting));
  CHECK(!me.mem.may_take(kMark, std::chrono::steady_clock::now() + 29h));
  CHECK(!me.mem.may_take(kGiB, BoxMemory::kWaiting));
  p.box->take(3 * kGiB - kMark);  // half the floor and one mark
  CHECK(me.mem.may_take(kMark, BoxMemory::kWaiting));
  p.box->take(1);
  CHECK(!me.mem.may_take(kMark, BoxMemory::kWaiting));
  p.end();
}

// Clean leaving, notes that make no sense, a directory that disappears, strangers' directories, floors that differ.
void test_the_board_itself() {
  Play p;
  auto a = std::make_unique<Serve>(*p.box, 0, p.board);
  Serve b(*p.box, 1, p.board);
  CHECK(a->mem.has_board() && b.mem.has_board());
  a->turn(); b.turn();
  CHECK(notes(p.board) == 2);
  CHECK(b.mem.json().find("\"name\":\"serve-0\"") != std::string::npos);
  a.reset();
  CHECK(notes(p.board) == 1);  // who stops takes its note away
  b.turn();
  CHECK(b.mem.json().find("serve-0") == std::string::npos);

  const auto note = [&](const std::string& f, const std::string& body) { std::ofstream(p.board + "/" + f) << body; };
  const auto now = std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  const std::string head = "annul-box-memory 1\nid 77\npid 1\nname x\\\"y\nbeat " + now + "\n";
  note("1-1", "garbage");
  note("1-2", head + "floor 1\n");                                              // no end: half a note
  note("1-3", head + "floor " + std::to_string(100 * kGiB) + "\nend\n");        // a floor of most of the box
  note("1-4", head + "floor 1\nwants " + std::to_string(500 * kGiB) + " 9223372036854775807\nend\n");
  note("1-5", "annul-box-memory 1\nid 78\npid 1\nname old\nbeat 5\nfloor 1\nend\n");
  note("1-6", head + "floor 1\nwalk 50 1\nwalk 40 1\nend\n");                   // not in order
  b.turn();
  CHECK(b.mem.floor() == kFloor && b.mem.json().find("\"others\":[]") != std::string::npos);
  note("1-7", head + "floor " + std::to_string(10 * kGiB) + "\nend\n");
  b.turn();
  CHECK(b.mem.floor() == 10 * kGiB);  // the highest holds for all
  CHECK(b.mem.json().find("x__y") != std::string::npos);  // and its name cannot break /health

  std::filesystem::remove_all(p.board);
  ::usleep(300'000);
  b.turn(); b.turn();
  CHECK(b.mem.has_board() && notes(p.board) == 1);

  const auto alone = [&](const std::string& dir, const char* why, const std::string& group = "") {
    auto o = options("z", dir, *p.box);
    o.group = group;
    BoxMemory m(o);
    CHECK(!m.has_board() && m.why_alone().find(why) != std::string::npos);
    std::vector<Walk> w{{std::chrono::steady_clock::now(), kGiB}};
    CHECK(m.must_give(w) == -1);  // room enough: alone it keeps the same rule
  };
  const std::string open = scratch(), link = scratch(), file = scratch();
  std::filesystem::create_directory(open);
  ::chmod(open.c_str(), 0777);
  alone(open, "written by anyone");
  std::filesystem::create_directory_symlink(p.board, link);
  alone(link, "not a directory");
  std::ofstream(file) << "x";
  alone(file, "not a directory");
  alone(scratch(), "no group", "surely-no-such-group");
  for (const auto& f : {open, link, file}) std::filesystem::remove_all(f);
  {
    auto o = options("off", "off", *p.box);
    BoxMemory m(o);
    p.box->take(124 * kGiB);
    std::vector<Walk> w{{std::chrono::steady_clock::now() + 2h, kGiB}, {std::chrono::steady_clock::now() + 1h, kGiB}};
    CHECK(!m.has_board() && m.must_give(w) == 1);  // and gives its own first when short
  }
  p.end();
}

void test_floors() {
  static_assert(default_box_floor(128 * kGiB) == 8 * kGiB && default_box_floor(256 * kGiB) == 8 * kGiB);
  static_assert(default_box_floor(64 * kGiB) == 4 * kGiB && default_box_floor(12 * kGiB) == 2 * kGiB);
  const HostMemory m = read_host_memory();
  CHECK(m.total > kGiB && m.available > 0u && m.available <= m.total);
}

}  // namespace

int main() {
  const auto run = [](const char* name, void (*f)()) {
    const auto t = std::chrono::steady_clock::now();
    f();
    std::cout << "[PASS] " << name << " (" << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count() << " ms)" << std::endl;
  };
#define RUN(t) run(#t, t)
  RUN(test_floors);
  RUN(test_the_first_to_run_out_goes_whoever_holds_it);
  RUN(test_a_long_kept_one_outlives_a_crowd);
  RUN(test_two_in_need_at_once);
  RUN(test_a_start_is_not_overrun);
  RUN(test_a_page_takes_room_only_from_earlier_ones);
  RUN(test_a_caller_at_work_finds_room_for_her_mark);
  RUN(test_below_half_the_floor_each_frees_its_own);
  RUN(test_a_dead_and_a_frozen_serve_block_nobody);
  RUN(test_one_that_does_not_give);
  RUN(test_the_board_itself);
}
