// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Two walks over a seat just as it serves, one card or many. Same steps, same order, same groups; only the FIRST caller's
// private words differ. Whatever the second caller is given, every score and every stored row on every card, must be the
// same to the last bit. A difference is something of hers that reached him, and no rounding can hide it.
//
//   TWIN_WALK=<walks>[,<first seed>[,<fault>]] annul_muse_twin_walk <the serve's own arguments>
//
// fault 1: his page is not cleared when he takes the lane she left (put in on purpose; the walk must see it).
#include "kps/keel/muse_glimmer_engine.hpp"
namespace { int twin_walks(kps::keel::MuseGlimmerEngine& e); }
#define ANNUL_MUSE_INSTEAD_OF_SERVING twin_walks
#include "../src/annul_muse_serve.cpp"

namespace {

using Engine = kps::keel::MuseGlimmerEngine;
using Toks = std::vector<int32_t>;

// What he saw: a line for each thing he was given, and the numbers behind it.
struct Seen {
  std::vector<std::string> what;
  std::vector<uint64_t> number;
  std::map<size_t, std::vector<float>> scores;  // kept, so that a difference can be measured
  void add(std::string w, uint64_t n) { what.push_back(std::move(w)), number.push_back(n); }
};

uint64_t bits_of(std::span<const float> v) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const float f : v) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    h = (h ^ u) * 0x100000001B3ull, h ^= h >> 31;
  }
  return h;
}

struct Lane {
  bool used = false, hers = false;
  Toks page;       // the words the page holds
  size_t asked = 0;  // how many of them were her last prompt
  int32_t next = 0;  // the word that comes after them
  std::string last;  // what was done with it last
};

struct Tally { int reads = 0, warm = 0, rings = 0, rode = 0, rests = 0, shared = 0, stepped_back = 0, dropped = 0, made_room = 0; };

Seen walk(Engine& e, uint32_t seed, int whose, int fault, Tally* t) {
  std::mt19937 g(seed), hers(seed * 977u + 13u * static_cast<uint32_t>(whose) + 1u);
  const auto roll = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(g() % static_cast<uint32_t>(hi - lo + 1)); };
  const auto words = [](std::mt19937& r, int32_t n) { Toks w; for (int32_t i = 0; i < n; ++i) w.push_back(1000 + static_cast<int32_t>(r() % 60000u)); return w; };
  const auto fail = [&](const std::string& why) { std::fprintf(stderr, "[twin] seed %u: %s\n", seed, why.c_str()); std::fflush(stderr); ::_exit(2); };
  constexpr int32_t kLanes = 8;
  std::array<Lane, kLanes> lane{};
  std::string err;
  Seen seen;
  e.reset_all_slots();
  const Toks opening = words(g, roll(300, 900));
  const auto his_pages = [&](int step) {
    for (int32_t s = 0; s < kLanes; ++s) {
      if (!lane[static_cast<size_t>(s)].used || lane[static_cast<size_t>(s)].hers) continue;
      std::vector<uint64_t> h;
      if (!e.hash_page(s, h, err)) fail("hash: " + err);
      for (size_t c = 0; c < h.size(); ++c) seen.add("step " + std::to_string(step) + ", lane " + std::to_string(s) + ", rows on card " + std::to_string(c), h[c]);
    }
  };
  // The words a caller asks with next on this lane: on from the page, a little back, or a new talk. Her lengths are the
  // same in both walks; what she says is not.
  bool stepped = false;
  std::string asked_as;
  const auto holds_it = [&](int32_t s, const Toks& p, const std::string& when) {
    if (e.slot_pos(s) != static_cast<int32_t>(p.size()) || e.slot_tokens(s) != p) fail(when + ": lane " + std::to_string(s) + " holds " + std::to_string(e.slot_pos(s)) + " words, and was given " + std::to_string(p.size()));
    std::vector<uint64_t> h;
    std::vector<int32_t> at;
    if (!e.hash_page(s, h, err, &at)) fail("hash: " + err);
    for (size_t c = 0; c < at.size(); ++c) {
      if (at[c] != static_cast<int32_t>(p.size())) fail(when + ": card " + std::to_string(c) + " holds " + std::to_string(at[c]) + " words of lane " + std::to_string(s) + ", the seat " + std::to_string(p.size()) + (lane[static_cast<size_t>(s)].last.empty() ? "" : " | before: " + lane[static_cast<size_t>(s)].last));
    }
  };
  const auto ask = [&](int32_t s, bool her) {
    stepped = false;
    auto& l = lane[static_cast<size_t>(s)];
    std::mt19937& r = her ? hers : g;
    const int32_t kind = roll(0, 4), back = roll(1, 60), n = roll(1, roll(0, 2) ? 120 : 1800);
    Toks p;
    if (l.used && l.hers == her && l.page.size() > 400u && kind != 0) {
      p = l.page;
      if (kind == 1) p.resize(p.size() - static_cast<size_t>(back));
      else if (kind == 4 && l.asked > 0u) p.resize(l.asked), stepped = l.page.size() - l.asked > 256u;  // her answer is left out
      else p.push_back(l.next);
    } else if (kind & 1) {
      p = opening;
    }
    asked_as = ", kind " + std::to_string(kind) + ", page before " + std::to_string(l.page.size()) + ", last prompt " + std::to_string(l.asked) + ", new words " + std::to_string(n);
    const Toks more = words(r, n);
    p.insert(p.end(), more.begin(), more.end());
    return p;
  };
  // Whose page made room for another's holds nothing now. Pages are as long in both walks, so it is the same one in both.
  const auto forget_the_lost = [&] {
    for (int32_t s = 0; s < kLanes; ++s) if (e.slot_pos(s) == 0) lane[static_cast<size_t>(s)] = Lane{};
  };
  const auto read = [&](int step, int32_t s, bool her) {
    auto& l = lane[static_cast<size_t>(s)];
    const Toks p = ask(s, her);
    int32_t next = 0, warm = 0;
    std::vector<float> scores;
    bool ok = e.prefill_with_reuse(s, p, next, warm, &scores, err);
    while (!ok && is_oom_error(err) && e.evict_lru_slot(s)) {
      if (t) ++t->made_room;
      ok = e.prefill_with_reuse(s, p, next, warm, &scores, err);
    }
    if (!ok) fail("read: " + err);
    holds_it(s, p, "step " + std::to_string(step) + ", read alone, " + (her ? "hers" : "his") + ", kept " + std::to_string(warm) + asked_as);
    l = Lane{true, her, p, p.size(), next};
    forget_the_lost();
    if (t) ++t->reads, t->warm += warm > 0, t->stepped_back += stepped && warm > 0;
    if (her) return;
    seen.add("step " + std::to_string(step) + ", lane " + std::to_string(s) + ", words kept", static_cast<uint64_t>(warm));
    seen.add("step " + std::to_string(step) + ", lane " + std::to_string(s) + ", scores after the read of " + std::to_string(p.size() - static_cast<size_t>(warm)) + " words", bits_of(scores));
    seen.scores[seen.number.size() - 1u] = scores;
  };
  // Everyone who holds a page writes for a fixed number of rounds while others are read, all in the real ring. Alone in
  // their groups, or in groups that do not change: only the timing is left open.
  const auto ring = [&](int step) {
    std::vector<Engine::DFlash2TreeBatchReq> reqs;
    std::map<int32_t, int32_t> rounds;
    std::vector<int32_t> writers;
    for (int32_t s = 0; s < kLanes; ++s) if (lane[static_cast<size_t>(s)].used && roll(0, 3) != 0 && e.slot_dflash2_synced(s)) writers.push_back(s);
    if (writers.size() < 2u) return;
    const bool alone = roll(0, 1) == 0;
    const int32_t each = roll(0, 3) ? roll(1, 6) : 75;  // now and then long enough to leave the prompt's end behind the ring
    e.set_ring_for_a_test(alone ? 16 : static_cast<int32_t>((writers.size() + 1u) / 2u), true);
    if (t) ++t->rings, t->shared += !alone;
    // As the seat does: the room for all rounds is held before the first, the writers' pages in use.
    for (const int32_t s : writers) e.set_slot_in_use(s, true);
    for (const int32_t s : writers) {
      while (!e.reserve_slot_kv_for_step(s, each * 16, writers, err)) {
        if (!is_oom_error(err) || !e.evict_lru_slot(-1)) fail("room: " + err);
        if (t) ++t->made_room;
      }
    }
    forget_the_lost();
    const auto req = [&](int32_t s) {
      Engine::DFlash2TreeBatchReq r{};
      r.slot_id = s, r.anchor_tok = lane[static_cast<size_t>(s)].next, r.max_nodes = 16;
      r.max_accept = lane[static_cast<size_t>(s)].hers ? 1 : 16;  // her page grows alike in both walks
      r.gumbel_seed = 77u + static_cast<uint64_t>(s);
      return r;
    };
    for (const int32_t s : writers) reqs.push_back(req(s)), rounds[s] = each;
    // Readers: lanes that do not write in this ring. Some come at once, some while it runs.
    struct Reader { int32_t s = 0; bool her = false; Toks words; Engine::ChunkedPrefillState st; Engine::PpRingRead ride; int32_t next = 0; bool landed = false, seated = false; int32_t comes_at = 0, hangs_up = 0; std::string how; Engine::PpRingRead* rides = nullptr; };
    std::deque<Reader> readers;
    for (int32_t s = 0; s < kLanes && readers.size() < 3u; ++s) {
      if (std::find(writers.begin(), writers.end(), s) != writers.end() || roll(0, 1)) continue;
      auto& r = readers.emplace_back();
      r.s = s, r.her = roll(0, 1) != 0, r.words = ask(s, r.her), r.how = asked_as, r.comes_at = roll(0, 1) ? roll(1, static_cast<int32_t>(alone ? writers.size() : (writers.size() + 1u) / 2u)) : 0;
      r.hangs_up = roll(0, 4) ? 0 : roll(1, 6);  // after so many pieces
    }
    const auto seat = [&](Reader& r) {
      r.seated = true;
      e.set_slot_in_use(r.s, true);
      if (fault == 1 && lane[static_cast<size_t>(r.s)].used && lane[static_cast<size_t>(r.s)].hers && !r.her) e.keep_the_old_rows_for_a_test(r.s, r.words);
      bool ok = e.begin_prefill_with_reuse(r.s, r.words, true, r.st, err);
      while (!ok && is_oom_error(err) && e.evict_lru_slot(r.s)) {
        if (t) ++t->made_room;
        ok = e.begin_prefill_with_reuse(r.s, r.words, true, r.st, err);
      }
      if (!ok) fail("seat: " + err);
      if (r.hangs_up > 0) r.ride.wanted = [n = 0, last = r.hangs_up]() mutable { return ++n <= last; };
      if (!e.prepare_ring_read(r.st, r.words, static_cast<int32_t>(writers.size()), 16, 64, r.ride, err)) fail("ride: " + err);
      r.ride.on_read = [&, p = &r](std::string& why) { bool done = false; return p->landed = e.finish_ring_read(p->st, p->words, p->ride, p->next, done, why) && done; };
      if (t) ++t->rode;
    };
    int32_t checks = 0;
    const auto waiting = [&] { return std::any_of(readers.begin(), readers.end(), [&](const Reader& r) { return !r.seated && r.comes_at <= checks; }); };
    Engine::PpRingGuests guests{waiting, [&](Engine::PpRingRest& out, std::string&) {
      if (t) ++t->rests;
      for (auto& r : readers) if (!r.seated && r.comes_at <= checks) seat(r), out.reads.push_back(&r.ride);
      return true;
    }};
    const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                        std::vector<Engine::DFlash2TreeBatchReq>& next, bool&) {
      ++checks;
      for (size_t b = 0; b < cur.size(); ++b) {
        auto& l = lane[static_cast<size_t>(cur[b].slot_id)];
        l.page.push_back(l.next);
        const auto& got = outs[b].committed_tokens;
        l.page.insert(l.page.end(), got.begin(), got.end() - 1);
        l.next = got.back();
        if (e.slot_pos(cur[b].slot_id) != static_cast<int32_t>(l.page.size())) fail("lane " + std::to_string(cur[b].slot_id) + " holds " + std::to_string(e.slot_pos(cur[b].slot_id)) + " words, not " + std::to_string(l.page.size()));
        if (!l.hers) seen.add("step " + std::to_string(step) + ", lane " + std::to_string(cur[b].slot_id) + ", words written", std::accumulate(got.begin(), got.end(), uint64_t{got.size()}, [](uint64_t h, int32_t w) { return (h ^ static_cast<uint64_t>(w)) * 0x100000001B3ull; }));
        if (--rounds[cur[b].slot_id] > 0) next.push_back(req(cur[b].slot_id));
      }
      return true;
    };
    kps::keel::muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = -1, sv.eot_token_id = -1, sv.max_accept = 16, sv.temperature = 1.0f, sv.top_p = 0.95f, sv.top_k = 64, sv.coupled_gumbel = true;
    int64_t toks = 0;
    std::vector<Engine::PpRingRead> rides;  // those who are there when the ring starts
    std::vector<Reader*> there;
    for (auto& r : readers) if (r.comes_at == 0) there.push_back(&r);
    rides.reserve(there.size());
    for (auto* r : there) {
      seat(*r);
      auto& ride = rides.emplace_back(std::move(r->ride));
      r->rides = &ride;
      ride.on_read = [&, r, p = &ride](std::string& why) { bool done = false; return r->landed = e.finish_ring_read(r->st, r->words, *p, r->next, done, why) && done; };
    }
    if (!e.run_pp_dflash2_cohort_ring(reqs, sv, 100000, 64, cb, toks, err, rides, &guests)) fail("ring: " + err);
    for (const int32_t s : writers) e.set_slot_in_use(s, false);
    for (const auto& r : readers) if (r.seated) e.set_slot_in_use(r.s, false);
    for (auto& r : readers) {
      if (!r.seated) continue;
      auto& ride = r.rides ? *r.rides : r.ride;
      if (!r.landed && r.hangs_up > 0) {  // his page keeps what was read; whoever comes next may be somebody else
        bool done = false;
        const size_t ran = ride.completed, sent = ride.issued;
        if (!e.finish_ring_read(r.st, r.words, ride, r.next, done, err) || done) fail("book: " + err);
        lane[static_cast<size_t>(r.s)] = Lane{};
        lane[static_cast<size_t>(r.s)].last = "step " + std::to_string(step) + ", hung up in the ring after " + std::to_string(sent) + " pieces, " + std::to_string(ran) + " through" + r.how;
        holds_it(r.s, Toks(r.words.begin(), r.words.begin() + e.slot_pos(r.s)), "step " + std::to_string(step) + ", after a hang-up");
        if (t) ++t->dropped;
        continue;
      }
      if (!r.landed) fail("a read did not get through its ring: " + std::to_string(ride.completed) + " of " + std::to_string(ride.pieces.size()) + " pieces");
      holds_it(r.s, r.words, "step " + std::to_string(step) + ", read in the ring, " + (r.her ? "hers" : "his") + ", kept " + std::to_string(r.st.cached_tokens) + r.how + ", came at " + std::to_string(r.comes_at));
      e.save_prefix_after_ring_read(r.s);
      holds_it(r.s, r.words, "after its mark");
      lane[static_cast<size_t>(r.s)] = Lane{true, r.her, r.words, r.words.size(), r.next};
      if (!r.her) {
        seen.add("step " + std::to_string(step) + ", lane " + std::to_string(r.s) + ", the word after a read in the ring", static_cast<uint64_t>(r.next));
      }
    }
  };
  for (int32_t s = 0; s < kLanes / 2; ++s) read(-1, s, s % 2 == 0);
  for (int step = 0; step < 14; ++step) {
    const int32_t what = roll(0, 4);
    if (what <= 2) ring(step), forget_the_lost();
    else read(step, roll(0, kLanes - 1), roll(0, 1) != 0);
    his_pages(step);
  }
  return seen;
}

int twin_walks(Engine& e) {
  int walks = 10, first = 1, fault = 0;
  if (const char* v = std::getenv("TWIN_WALK")) std::sscanf(v, "%d,%d,%d", &walks, &first, &fault);
  Tally t;
  int same_differ = 0, leaks = 0;
  size_t compared = 0;
  const auto lay = [&](const Seen& a, const Seen& b, const char* which, int seed) {
    if (a.number.size() != b.number.size()) {
      std::printf("[twin] seed %d, %s: he was given %zu things in one walk and %zu in the other\n", seed, which, a.number.size(), b.number.size());
      return true;
    }
    size_t n = 0, at = a.number.size();
    for (size_t i = 0; i < a.number.size(); ++i) if (a.number[i] != b.number[i]) ++n, at = std::min(at, i);
    if (n > 0) std::printf("[twin] seed %d, %s: %zu of %zu differ, first %s\n", seed, which, n, a.number.size(), a.what[at].c_str());
    for (size_t i = 0, shown = 0; i < a.number.size() && shown < 16u; ++i) {
      if (a.number[i] == b.number[i]) continue;
      ++shown;
      std::printf("[twin]     %s", a.what[i].c_str());
      if (const auto x = a.scores.find(i), y = b.scores.find(i); x != a.scores.end() && y != b.scores.end()) {
        size_t off = 0, first = 0;
        float most = 0.0f;
        for (size_t k = 0; k < x->second.size(); ++k) {
          if (std::memcmp(&x->second[k], &y->second[k], 4) == 0) continue;
          if (off++ == 0u) first = k;
          most = std::max(most, std::fabs(x->second[k] - y->second[k]));
        }
        std::printf(": %zu of %zu scores, from word %zu on, by up to %.4g", off, x->second.size(), first, static_cast<double>(most));
      }
      std::printf("\n");
    }
    return n > 0;
  };
  for (int i = 0; i < walks; ++i) {
    const int seed = first + i;
    const Seen a = walk(e, static_cast<uint32_t>(seed), 0, fault, &t), again = walk(e, static_cast<uint32_t>(seed), 0, fault, nullptr);
    same_differ += lay(a, again, "the same walk twice", seed);
    const Seen b = walk(e, static_cast<uint32_t>(seed), 1, fault, nullptr);
    leaks += lay(a, b, "her words changed", seed);
    compared += a.number.size();
    std::fflush(stdout);
  }
  std::printf("[twin] %d walks: %zu things he was given, %d reads (%d warm), %d rings (%d with shared groups), %d reads rode (%d dropped half way), %d rests, %d stepped back over a long answer, %d times a page made room | the same walk twice differs in %d, her words reach him in %d\n",
              walks, compared, t.reads, t.warm, t.rings, t.shared, t.rode, t.dropped, t.rests, t.stepped_back, t.made_room, same_differ, leaks);
  std::fflush(stdout);
  return same_differ + leaks == 0 ? 0 : 1;
}

}  // namespace
