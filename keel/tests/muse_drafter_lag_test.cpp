// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A warm Muse page whose assistant fell behind, as after a plain batch: the page is kept, no stale row drafts,
// and drafting returns once a whole window is rebuilt. Over a tiny target and a tiny DFlash-2 assistant.

#include "kps/serve/muse_word_check.hpp"
#include "muse_tiny_model.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <thread>
#include <unistd.h>

using namespace kps::keel;
using namespace kps::keel::muse_test;

namespace {

constexpr int32_t kBatch = 32;
// Both windows 8 and both rings 40 tokens: a page can be cut back by 32, more than a window.
struct Shape {
  int32_t target_window{8};
  int32_t assistant_window{8};
  int32_t ring{0};
  bool trees{false};  // as a seat serves: TQ4 pages and the token shortlist, which the draft trees need
  int32_t ctx{2048};
  size_t pool{0};     // the most bytes all pages together may hold
  bool standby{false};  // idle pages may move to host memory
  const char* blendq{"off"};
  int32_t standby_mib{0};
  int32_t idle_ttl_s{0};
  int32_t copies{0};       // copies of read prompts kept beside the slots
  bool live_tail{false};   // the assistant skips what its ring would overwrite, as a seat serves
};
using Toks = std::vector<int32_t>;

// How far one page read or written in other steps may stand, on any card. 4-bit pages round about twice as far: an R9700
// gives 0.03 to 0.09 with them and 0.01 to 0.04 without. Another page's rows stand about 1 away.
constexpr float kRounding = 6e-2f;
constexpr float kRoundingTq4 = 1.2e-1f;

struct Seat {
  MuseGlimmerEngine engine;
  std::string err;
  const int32_t ctx;
  const float rounding;

  Seat(const Shape& shape, const char* hsaco) : ctx(shape.ctx), rounding(shape.trees ? kRoundingTq4 : kRounding) {
    MuseGlimmerArchConfig arch;
    std::vector<uint8_t> blob;
    build_synthetic_muse(arch, blob);
    arch.sliding_window = shape.target_window;
    MuseInitOptions o{};
    o.max_ctx = shape.ctx;
    o.kv_pool_bytes = shape.pool;
    o.kv_standby_idle_s = shape.standby ? 3600 : 0;  // moved when a test says so, never by the clock
    o.kv_standby_ram_mib = shape.standby_mib;
    if (shape.idle_ttl_s > 0) o.slot_idle_ttl_s = shape.idle_ttl_s;
    o.prefix_snapshots = shape.copies;
    o.dflash_live_tail = shape.live_tail;
    o.min_free_ram_mib = 64;
    o.swa_ring_cap = shape.ring;
    o.max_batch = kBatch;
    o.max_slots = 3;
    o.kv_blendq = shape.blendq;
    if (shape.trees) {
      o.kv_quant = tq_kv::VellumKvQuantMode::TQ4;
      o.lm_head_shortlist_min_vocab = 0;
      o.lm_head_shortlist_k = o.lm_head_shortlist_k1 = 128;
    }
    if (hsaco) o.hsaco_path = hsaco;
    const auto assistant = write_tiny_assistant(shape.assistant_window);
    const bool ok = engine.init(o, err) && engine.load_from_memory(blob, arch, err) &&
                    engine.load_dflash2_dir(assistant, err);
    std::filesystem::remove_all(assistant);
    if (!ok) {
      std::fprintf(stderr, "tiny seat did not load: %s\n", err.c_str());
      std::exit(1);
    }
  }

  struct Read {
    int32_t warm{0};
    int32_t next{0};
    std::vector<float> logits;
    float rounding{kRounding};
  };
  Read read(int32_t slot, const MuseGlimmerEngine::Call& prompt, bool may_draft = true, int32_t keep_at = 0) {
    Read r{.rounding = rounding};
    bool ok = engine.prefill_with_reuse(slot, prompt, r.next, r.warm, &r.logits, err, may_draft, keep_at);
    while (!ok && muse_kv::is_oom_error(err) && engine.evict_lru_slot(slot)) {  // as the server does
      ok = engine.prefill_with_reuse(slot, prompt, r.next, r.warm, &r.logits, err, may_draft, keep_at);
    }
    if (!ok) std::fprintf(stderr, "[NOTE] slot %d could not read %zu tokens: %s\n", slot, prompt.words.size(), err.c_str());
    assert(ok);
    return r;
  }

  // On slot 2, from nothing: no page of its own, and none taken from another slot.
  Read afresh(const Toks& prompt) {
    Read r{.rounding = rounding};
    engine.reset_slot(2);
    assert(engine.prefill_slot(2, prompt, r.next, &r.logits, err));
    return r;
  }

  // Slots 0 and 1 each say one token, in one batch. Returns what comes next.
  Toks tick(const Toks& at, bool resume_sampled) {
    Toks next;
    assert(engine.decode_slots_batch(Toks{0, 1}, at, next, nullptr, err, resume_sampled));
    return next;
  }

  // Writes `n` tokens on slot 0 beside slot 1, as a batch that does not feed the assistant. Returns slot 0's.
  Toks write_in_company(int32_t first, int32_t n) {
    Toks said, at{first, 9};
    for (int32_t i = 0; i < n; ++i) {
      said.push_back(at[0]);
      at = tick(at, /*resume_sampled=*/false);
    }
    return said;
  }

  // Neither drafting entry may start here: nothing is allocated, no step runs, and the slot stays as it was.
  bool refuses_to_draft(int32_t slot, int32_t anchor) {
    const int32_t pos = engine.slot_pos(slot);
    const size_t held = engine.kv_resident_bytes();
    MuseGlimmerEngine::DFlash2StepResult one{};
    one.n_drafted = -7;  // a step that starts clears this
    std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> many;
    const MuseGlimmerEngine::DFlash2TreeBatchReq req{.slot_id = slot, .anchor_tok = anchor};
    std::string why_one, why_many;
    const bool refused = !engine.dflash2_decode_step(slot, anchor, 0, one, why_one) &&
                         !engine.dflash2_tree_decode_batch(std::span(&req, 1), {}, many, why_many);
    const auto behind = [](const std::string& why) { return why.find("not synced") != std::string::npos; };
    return refused && one.n_drafted == -7 && behind(why_one) &&
           (behind(why_many) || !engine.has_dflash2_gpu_tree()) &&
           engine.slot_pos(slot) == pos && engine.kv_resident_bytes() == held;
  }

  // Returns what it said; `next`, when asked, is the word that follows.
  Toks write_alone(int32_t slot, int32_t first, int32_t n, int32_t* next = nullptr) {
    Toks said;
    int32_t t = first;
    for (int32_t i = 0; i < n; ++i) {
      said.push_back(t);
      assert(engine.prefill_slot(slot, Toks{t}, t, nullptr, err));
    }
    if (next) *next = t;
    return said;
  }
};

Toks page(int32_t n, int32_t seed) {
  Toks p(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) p[static_cast<size_t>(i)] = 6 + (i * 7 + seed * 13) % 120;
  return p;
}

Toks join(Toks a, const Toks& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// Every score as near as one page read in other steps gives. The next word follows from them, but for a tie.
void assert_same_mind(const Seat::Read& a, const Seat::Read& b) {
  assert(a.logits.size() == b.logits.size());
  const float may = std::max(a.rounding, b.rounding);
  float worst = 0.0f;
  for (size_t i = 0; i < a.logits.size(); ++i) worst = std::max(worst, std::fabs(a.logits[i] - b.logits[i]));
  if (a.next != b.next || !(worst < may)) {
    const bool in_bounds = a.next >= 0 && b.next >= 0 &&
                           static_cast<size_t>(a.next) < a.logits.size() &&
                           static_cast<size_t>(b.next) < b.logits.size();
    const float gap_a = in_bounds ? std::fabs(a.logits[static_cast<size_t>(a.next)] - a.logits[static_cast<size_t>(b.next)]) : -1.0f;
    const float gap_b = in_bounds ? std::fabs(b.logits[static_cast<size_t>(a.next)] - b.logits[static_cast<size_t>(b.next)]) : -1.0f;
    std::fprintf(stderr,
                 "[NOTE] assert_same_mind: a.next=%d b.next=%d worst=%.6g gap_a=%.6g gap_b=%.6g (tol=%.6g)\n",
                 a.next, b.next, worst, gap_a, gap_b, may);
  }
  assert(worst < may);
}

// Tree, batch and single-row decoding round differently, so two of them may part, and only where two words tie: each
// way of decoding may move each score by the seat's rounding, so words up to twice that apart can change places.
// `scores_there(page)` gives the scores after `page`; read afresh unless the caller knows better.
template <class Scores>
void assert_parts_only_at_a_tie(Seat& s, Toks page, const Toks& a, const Toks& b, Scores scores_there) {
  const auto [x, y] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
  if (x == a.end() || y == b.end()) return;
  page.insert(page.end(), a.begin(), x);
  const std::vector<float> there = scores_there(page);
  const float gap = std::fabs(there[static_cast<size_t>(*x)] - there[static_cast<size_t>(*y)]);
  if (!(gap < 2.0f * s.rounding)) {
    std::fprintf(stderr, "[NOTE] assert_parts_only_at_a_tie: word %td after %zu, %d against %d, scores %.6g and %.6g, best %.6g (tol=%.6g)\n",
                 x - a.begin(), page.size(), *x, *y, there[static_cast<size_t>(*x)], there[static_cast<size_t>(*y)],
                 *std::max_element(there.begin(), there.end()), 2.0f * s.rounding);
  }
  assert(gap < 2.0f * s.rounding);
}
void assert_parts_only_at_a_tie(Seat& s, Toks page, const Toks& a, const Toks& b) {
  assert_parts_only_at_a_tie(s, std::move(page), a, b, [&](const Toks& p) { return s.afresh(p).logits; });
}

// Rings with room for half a window past the one they hold, so a window cannot be read again.
constexpr Shape kTight{64, 64, 96};

void test_a_long_answer_in_company_keeps_the_page(Seat& s) {
  Toks turn;
  const auto next_turn = [&] {
    for (int32_t slot : {0, 1}) s.engine.reset_slot(slot);
    const Toks asked = page(100, 1);
    s.read(1, page(20, 3));
    const Toks said = s.write_in_company(s.read(0, asked).next, 40);  // past what the ring can be cut back by
    assert(!s.engine.slot_dflash2_synced(0));
    turn = join(join(asked, said), page(3, 5));
    return s.read(0, turn);
  };
  const auto warm = next_turn();
  assert(warm.warm == 140);                  // the target's whole page
  assert_same_mind(warm, s.afresh(turn));
  assert(!s.engine.slot_dflash2_synced(0));  // its assistant has 3 rows of 64
  assert(s.refuses_to_draft(0, warm.next));
  std::printf("[PASS] a long answer written in company keeps the page, and its assistant waits\n");

  // From a whole window on, the drafts say what the target says alone, over the same page: one read afresh is
  // rounded otherwise, and can part from it at a tie.
  Toks plain = s.write_alone(0, warm.next, 61 + 13);
  const Toks lead(plain.begin(), plain.begin() + 61);
  plain.erase(plain.begin(), plain.begin() + 61);
  int32_t at = 0;
  s.write_alone(0, next_turn().next, 60, &at);
  assert(s.refuses_to_draft(0, at));  // 63 rows of 64
  s.write_alone(0, at, 1, &at);
  assert(s.engine.slot_dflash2_synced(0) && at == plain[0]);
  Toks drafted{at};
  while (drafted.size() < plain.size()) {
    MuseGlimmerEngine::DFlash2StepResult r{};
    assert(s.engine.dflash2_decode_step(0, drafted.back(), 0, r, s.err));
    assert(!r.committed_tokens.empty());
    drafted.insert(drafted.end(), r.committed_tokens.begin(), r.committed_tokens.end());
  }
  drafted.resize(plain.size());
  // Exact on gfx1201. On gfx1151 a drafted row and a row alone round apart, and here the two best words tie: 0.605771 and
  // 0.611495, 0.0057 apart.
  assert_parts_only_at_a_tie(s, join(turn, lead), drafted, plain);
  std::printf("[PASS] with a whole window rebuilt it drafts again, and says what the target says\n");
}

constexpr Shape kServed{256, 8, 512, true};

void test_who_cannot_draft_keeps_every_token(Seat& s) {
  const Toks asked = page(60, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 10);
  const Toks turn = join(join(asked, said), page(3, 5));
  assert(s.engine.reusable_prefix_len(0, turn) == 65 && s.engine.reusable_prefix_len(0, turn, /*may_draft=*/false) == 70);
  const auto r = s.read(0, turn, /*may_draft=*/false);
  assert(r.warm == 70);
  assert_same_mind(r, s.afresh(turn));
  assert(s.refuses_to_draft(0, r.next));
  // Its assistant waits where it stopped, so a next turn that may draft takes it up there.
  assert(s.read(0, join(turn, Toks{r.next, 11})).warm >= 60 && s.engine.slot_dflash2_synced(0));
  std::printf("[PASS] a request that cannot draft keeps every token of its page\n");
}

void test_a_resuming_batch_brings_the_assistant_back(Seat& s) {
  // Slot 0 has 3 of its assistant's 8 rows, slot 1 a whole window. Each tick must feed both.
  Toks pages[2];
  const auto ticks_until_both_draft = [&]() -> Toks {
    const Toks asked = page(300, 1);
    for (int32_t slot : {0, 1}) s.engine.reset_slot(slot);
    s.read(1, page(20, 3));
    const Toks said = s.write_in_company(s.read(0, asked).next, 300);
    pages[0] = join(join(asked, said), page(3, 5));
    pages[1] = page(30, 4);
    const auto lagging = s.read(0, pages[0], /*may_draft=*/false);
    const auto whole = s.read(1, pages[1]);
    assert(lagging.warm == 600);
    Toks at{lagging.next, whole.next};
    for (int32_t rows = 3; rows < 8; ++rows) {
      assert(!s.engine.slot_dflash2_synced(0) && s.engine.slot_dflash2_synced(1));
      assert(s.refuses_to_draft(0, at[0]));
      for (size_t b = 0; b < 2; ++b) pages[b].push_back(at[b]);
      at = s.tick(at, /*resume_sampled=*/true);
    }
    assert(s.engine.slot_dflash2_synced(0) && s.engine.slot_dflash2_synced(1));
    return at;
  };

  // From that same place, one tree cohort says what plain ticks say, but for a tie.
  Toks at = ticks_until_both_draft();
  Toks plain[2] = {{at[0]}, {at[1]}};
  while (plain[0].size() < 12) {
    at = s.tick(at, /*resume_sampled=*/true);
    for (size_t b = 0; b < 2; ++b) plain[b].push_back(at[b]);
  }
  at = ticks_until_both_draft();
  Toks drafted[2] = {{at[0]}, {at[1]}};
  assert(s.engine.has_dflash2_gpu_tree());
  while (std::min(drafted[0].size(), drafted[1].size()) < 12) {
    std::vector<MuseGlimmerEngine::DFlash2TreeBatchReq> reqs;
    for (int32_t b = 0; b < 2; ++b) reqs.push_back({.slot_id = b, .anchor_tok = drafted[b].back(), .max_nodes = 16});
    std::vector<MuseGlimmerEngine::DFlash2TreeStepResult> out;
    assert(s.engine.dflash2_tree_decode_batch(reqs, {}, out, s.err));
    for (size_t b = 0; b < 2; ++b) {
      assert(!out[b].committed_tokens.empty());
      drafted[b].insert(drafted[b].end(), out[b].committed_tokens.begin(), out[b].committed_tokens.end());
    }
  }
  // Judged on the page as it was written, up to the word where they part. A 4-bit page written a word at a time drifts from
  // the same page read whole, on gfx1151 by up to 0.29 a score after 300 words (0.05 with FP16 or as she is served), and
  // there two words 0.027 apart as written stood 0.241 apart read afresh.
  for (size_t b = 0; b < 2; ++b) {
    const size_t before = pages[b].size();
    assert_parts_only_at_a_tie(s, pages[b], drafted[b], plain[b], [&](const Toks& p) {
      Toks now = ticks_until_both_draft();
      for (size_t i = 1; i < p.size() - before; ++i) now = s.tick(now, /*resume_sampled=*/true);
      return s.read(static_cast<int32_t>(b), p, /*may_draft=*/false).logits;
    });
  }
  std::printf("[PASS] a resuming batch feeds both assistants, and the late one rejoins on a whole window\n");
}

void test_a_page_steps_back_no_further_than_a_window(Seat& s) {
  // After a short answer in company or a long one, the next turn reads just enough again to make a whole window.
  for (const int32_t answer : {2, 10, 40}) {
    for (int32_t slot : {0, 1}) s.engine.reset_slot(slot);
    const Toks asked = page(60, 1);
    s.read(1, page(20, 3));
    const Toks said = s.write_in_company(s.read(0, asked).next, answer);
    const Toks turn = join(join(asked, said), page(3, 5));
    const auto r = s.read(0, turn);
    assert(r.warm == std::max(60, 60 + answer + 3 - 8) && s.engine.slot_dflash2_synced(0));
    assert_same_mind(r, s.afresh(turn));
  }
  std::printf("[PASS] a page steps back no further than makes its assistant whole\n");
}

void test_an_older_window_is_kept_while_it_can_be_reached(Seat& s) {
  // Read, answered in company, then alone. The assistant stopped at the prompt's end, and that is where the same
  // request, or the next turn, can take it up again.
  const Toks asked = page(60, 1);
  s.read(1, page(20, 3));
  Toks said = s.write_in_company(s.read(0, asked).next, 6);
  said = join(said, s.write_alone(0, 9, 5));
  auto r = s.read(0, asked);
  assert(r.warm == 59 && s.engine.slot_dflash2_synced(0));
  assert_same_mind(r, s.afresh(asked));
  // Written on past what the rings can step back over, it is out of reach, and a new window has begun meanwhile.
  s.write_in_company(r.next, 2);
  s.write_alone(0, 9, 45);
  assert(s.engine.slot_dflash2_synced(0));
  std::printf("[PASS] an older window is kept while the page can step back to it\n");
}

void test_a_stranger_is_not_held_back(Seat& s) {
  // A slot whose assistant is far behind, taken by a caller who shares only its first words.
  const Toks asked = page(20, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 12);
  s.read(0, join(join(asked, said), page(3, 5)), /*may_draft=*/false);
  assert(!s.engine.slot_dflash2_synced(0));
  const Toks stranger = join(Toks(asked.begin(), asked.begin() + 4), page(3, 8));
  const auto r = s.read(0, stranger);
  assert(s.engine.slot_dflash2_synced(0));  // seven words, and it may draft at once
  assert_same_mind(r, s.afresh(stranger));
  std::printf("[PASS] a stranger on a slot that fell behind drafts at once\n");
}

void test_short_turns_rebuild_the_window_between_them(Seat& s) {
  const Toks asked = page(100, 1);
  s.read(1, page(20, 3));
  Toks all = join(asked, s.write_in_company(s.read(0, asked).next, 40));
  // Three turns, each adding 25 rows. No turn alone makes a window of 64; the three together do.
  for (int turn = 1; turn <= 3; ++turn) {
    all = join(all, page(25, 5 + turn));
    const auto r = s.read(0, all);
    assert(r.warm == static_cast<int32_t>(all.size()) - 25);
    assert(s.engine.slot_dflash2_synced(0) == (turn == 3));
    assert_same_mind(r, s.afresh(all));
  }
  assert(s.read(0, all).warm == static_cast<int32_t>(all.size()) - 1 && s.engine.slot_dflash2_synced(0));
  std::printf("[PASS] short turns rebuild the assistant's window between them\n");
}

void test_a_conversation_of_short_turns_drafts_again(Seat& s) {
  // On rings too tight to step back a full window, one long answer in company followed by eight short turns
  // keeps the page whole at every turn; drafting returns once their words make a window, and stays.
  Toks all = page(100, 1);
  s.read(1, page(20, 3));
  all = join(all, s.write_in_company(s.read(0, all).next, 40));
  for (int turn = 1; turn <= 8; ++turn) {
    all = join(all, page(25, 5 + turn));
    const auto r = s.read(0, all);
    assert(r.warm == static_cast<int32_t>(all.size()) - 25);
    assert(s.engine.slot_dflash2_synced(0) == (turn >= 3));
    assert_same_mind(r, s.afresh(all));
    if (turn == 3) {
      // Once the third turn finishes the window, drafting produces the same words as plain writing.
      MuseGlimmerEngine::DFlash2StepResult d{};
      assert(s.engine.dflash2_decode_step(0, r.next, 0, d, s.err));
      assert(!d.committed_tokens.empty());
      Toks drafted;
      drafted.push_back(r.next);
      drafted.insert(drafted.end(), d.committed_tokens.begin(), d.committed_tokens.end() - 1);
      s.engine.reset_slot(2);
      const auto f = s.read(2, all);
      int32_t plain_next = 0;
      const Toks plain = s.write_alone(2, f.next, static_cast<int32_t>(drafted.size()), &plain_next);
      assert(drafted == plain && d.committed_tokens.back() == plain_next);
      all.insert(all.end(), drafted.begin(), drafted.end());
    }
  }
  std::printf("[PASS] a conversation of short turns drafts again after a long answer in company\n");
}

void test_a_branch_waits_for_its_own_window(Seat& s) {
  // The assistant restarted at 140 and was fed on to 150; a turn that branches at 145 has 5 of its rows.
  const Toks asked = page(100, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 40);
  const Toks kept = join(join(asked, said), page(10, 5));
  assert(s.read(0, kept).warm == 140);
  const Toks branch = join(Toks(kept.begin(), kept.begin() + 145), page(2, 6));
  const auto r = s.read(0, branch);
  assert(r.warm >= 145);
  assert(!s.engine.slot_dflash2_synced(0));
  assert_same_mind(r, s.afresh(branch));
  std::printf("[PASS] a branch waits for a window of its own\n");
}

// Memory can run out part-way through a read. What was read stays, and the read goes on from there.
void test_a_read_cut_short_goes_on_from_there() {
  constexpr int32_t kCtx = 32000;
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
  const auto note = std::filesystem::temp_directory_path() / ("muse-tiny-pool-" + std::to_string(::getpid()));
  run_isolated([&] {
    Seat s(Shape{.ctx = kCtx}, hsaco);
    int32_t edge = 1;  // the last token the first block of pages holds
    while (edge < kCtx && s.engine.estimate_slot_kv_bytes(edge + 1) == s.engine.estimate_slot_kv_bytes(1)) ++edge;
    std::ofstream(note) << edge << ' ' << s.engine.estimate_slot_kv_bytes(1) << ' ' << s.engine.estimate_slot_kv_bytes(edge + 1);
  });
  int32_t edge = 0;
  size_t one = 0, two = 0;
  std::ifstream(note) >> edge >> one >> two;
  std::filesystem::remove(note);
  assert(edge > 64 && edge + 200 < kCtx && two > one);
  run_isolated([&] {
    Seat s(Shape{.ctx = kCtx, .pool = 2 * one + (two - one) / 2}, hsaco);  // two callers' first blocks, and no more
    s.read(1, page(20, 3));
    s.engine.set_slot_in_use(1, true);
    const Toks asked = page(100, 1), turn = join(asked, page(edge, 2));
    s.read(0, asked);
    Seat::Read r;
    assert(!s.engine.prefill_with_reuse(0, turn, r.next, r.warm, &r.logits, s.err) && muse_kv::is_oom_error(s.err));
    const int32_t read = s.engine.slot_pos(0);
    assert(read > edge - 2 * kBatch && read <= edge);
    assert(s.engine.reusable_prefix_len(0, turn) == read);
    s.engine.set_slot_in_use(1, false);
    s.engine.reset_slot(1);  // its owner has gone
    r = s.read(0, turn);
    assert(r.warm == read && s.engine.slot_dflash2_synced(0));
    s.engine.reset_slot(0);
    assert_same_mind(r, s.afresh(turn));
  });
  std::printf("[PASS] a read cut short goes on from there\n");
}

// A step that ran out of memory runs again when room was made, but not where it left a lane elsewhere than it stood.
void test_a_step_runs_again_only_where_its_lanes_stand() {
  for (const bool empties : {false, true}) {
    std::vector<int32_t> pos{300, 40};
    const muse_kv::LanesBefore before([&](int32_t lane) { return pos[static_cast<size_t>(lane)]; }, {0, 1});
    int tries = 0, room = 0;
    const auto step = [&] {
      if (++tries == 1) return empties ? (pos[1] = 0, false) : false;
      return ++pos[0], ++pos[1], true;
    };
    bool ok = step();
    while (!ok && before.unmoved() && room++ < 3) ok = step();
    assert(ok == !empties && tries == (empties ? 1 : 2) && pos[1] == (empties ? 0 : 41));
  }
  std::printf("[PASS] a step runs again only where its lanes stand\n");
}

// Which lane gives pages back first. Pure rules, so every build checks them.
void test_dead_pages_are_taken_from_the_idle_lane_with_the_most() {
  static_assert(muse_kv::pages_for_rows(0, 128, 4096) == 0);
  static_assert(muse_kv::pages_for_rows(1, 128, 4096) == 1);
  static_assert(muse_kv::pages_for_rows(32, 128, 4096) == 1);
  static_assert(muse_kv::pages_for_rows(33, 128, 4096) == 2);
  static_assert(muse_kv::pages_for_rows(9, 128, 0) == 0);
  using Lanes = std::vector<muse_kv::DeadPages>;
  assert(muse_kv::most_dead_pages(Lanes{}) == -1);
  assert(muse_kv::most_dead_pages(Lanes{{0, true, 0}, {1, true, 0}}) == -1);
  assert(muse_kv::most_dead_pages(Lanes{{0, true, 5}, {1, true, 9}, {2, true, 7}}) == 1);
  assert(muse_kv::most_dead_pages(Lanes{{0, true, 5}, {1, false, 9}, {2, true, 5}}) == 0);
  assert(muse_kv::most_dead_pages(Lanes{{3, false, 9}}) == -1);
  std::printf("[PASS] dead pages are taken from the idle lane with the most, never from one at work\n");
}

// Which idle pages move to host memory, and when the host has room. Pure rules, so every build checks them.
void test_standby_keeps_to_its_room() {
  using Room = muse_kv::StandbyRoom;
  static_assert(muse_kv::standby_idle_s(-1, true) == muse_kv::kStandbyIdleS && muse_kv::standby_idle_s(-1, false) == 0);
  static_assert(muse_kv::standby_idle_s(0, true) == 0 && muse_kv::standby_idle_s(45, false) == 45);
  static_assert(muse_kv::standby_budget(0, 1000) == 375 && muse_kv::standby_budget(0, 0) == SIZE_MAX);
  static_assert(muse_kv::standby_budget(2, 1000) == (2u << 20));
  static_assert(muse_kv::standby_host_floor(1, 32u << 20) == (4u << 20) && muse_kv::standby_host_floor(9, 32u << 20) == (9u << 20));
  static_assert(muse_kv::standby_host_floor(3, 0) == (3u << 20) && muse_kv::standby_host_floor(-1, 0) == 0);
  constexpr Room room{.held = 30, .budget = 100, .host_free = 80, .host_floor = 20};
  static_assert(room.fits(60) && !room.fits(61));                   // the host's floor binds
  static_assert(Room{40, 100, 1000, 20}.fits(60) && !Room{40, 100, 1000, 20}.fits(61));  // the budget binds
  static_assert(!Room{0, 100, 0, 20}.fits(1) && !Room{0, 100, 10, 20}.fits(1));          // unknown, or already short
  static_assert(Room{0, 100, 10, 20}.host_is_short() && !Room{0, 100, 0, 20}.host_is_short() && !room.host_is_short());
  static_assert(room.could_fit(90, 30) && !room.could_fit(91, 30) && !Room{500, 100, 80, 20}.could_fit(101, 500));
  static_assert(Room{90, 100, 80, 20}.could_fit(40, 30) && !Room{90, 100, 80, 20}.could_fit(41, 30));  // newer ones stay
  static_assert(muse_kv::is_her_own_copy(38000, 38000) && muse_kv::is_her_own_copy(37990, 38000));
  static_assert(!muse_kv::is_her_own_copy(37000, 38000) && !muse_kv::is_her_own_copy(500, 0));
  constexpr auto rows = [](int32_t from, int32_t to, int32_t written, int32_t cap) {
    const auto r = muse_kv::ring_rows_held(from, to, written, cap);
    return std::pair{r.start, r.count};
  };
  static_assert(rows(0, 30, 30, 40) == std::pair{0, 30} && rows(0, 40, 40, 40) == std::pair{0, 40});  // full, nothing lost
  static_assert(rows(0, 41, 41, 40) == std::pair{1, 40} && rows(0, 90, 100, 40) == std::pair{60, 30});  // cut back by 10
  static_assert(rows(70, 90, 100, 40) == std::pair{70, 20} && rows(50, 45, 100, 40) == std::pair{45, 0});
  using Lanes = std::vector<muse_kv::IdleLane>;
  assert(muse_kv::lane_for_standby(Lanes{{0, true, 119.0}}, 120.0) == -1);
  assert(muse_kv::lane_for_standby(Lanes{{0, true, 130.0}, {1, true, 500.0}, {2, false, 900.0}}, 120.0) == 1);
  struct Copy { uint64_t last_used_seq; bool standby; };
  const std::vector<Copy> pool{{5, true}, {9, false}, {3, true}, {7, false}};
  const auto on_card = [](const Copy& c) { return !c.standby; };
  const int32_t pinned = 3;
  assert(muse_kv::snapshot_victim(pool, nullptr, on_card) == 3 && muse_kv::snapshot_victim(pool, &pinned, on_card) == 1);
  assert(muse_kv::snapshot_victim(pool, nullptr, [](const Copy& c) { return c.standby; }) == 2);
  struct Away { bool standby; int idle_since; int taken = 0; uint64_t copy_id = 0; bool alone = false; int lane_last_used = 0; };
  const std::vector<Away> away{{true, 50}, {false, 1}, {true, 20}, {true, 30}};
  const int32_t held = 2;
  const int before = 20, after = 21;
  const int* any = nullptr;
  assert(muse_kv::oldest_standby(away, nullptr, any) == 2 && muse_kv::oldest_standby(away, &held, any) == 3);
  assert(muse_kv::oldest_standby(away, nullptr, &before) == away.size() && muse_kv::oldest_standby(away, nullptr, &after) == 2);
  // One its only caller has back goes before any other, however new. One that several started from waits its turn.
  assert(muse_kv::oldest_standby(std::vector<Away>{{true, 20}, {true, 90, 1}, {true, 95, 1}}, nullptr, &before) == 1);
  assert(muse_kv::oldest_standby(std::vector<Away>{{true, 20}, {true, 90, 2}}, nullptr, any) == 0);
  assert(muse_kv::oldest_standby(std::vector<Away>{{true, 20, 0, 7}, {true, 90, 1, 8}}, nullptr, any, 8) == 0);  // kept until its page is out
  assert(muse_kv::oldest_standby(std::vector<Away>{{true, 20}, {true, 90, 1, 8, true}}, nullptr, any) == 0);  // all she has
  // One whose caller has come back since 80 and waits for it stays, though its time runs out first.
  const int asked = 80;
  assert(muse_kv::oldest_standby(std::vector<Away>{{true, 5, 0, 1, false, 90}, {true, 9, 0, 2, false, 40}}, nullptr, &before, 0, &asked) == 1);
  // A copy on the card, newer but with less time left, goes before one with more. Alike in that, the one longest not used.
  struct Timed { uint64_t last_used_seq; int idle_since; };
  assert(muse_kv::snapshot_victim(std::vector<Timed>{{1, 50}, {2, 20}, {3, 50}}, nullptr, [](const Timed&) { return true; }) == 1);
  assert(muse_kv::snapshot_victim(std::vector<Timed>{{2, 50}, {1, 50}}, nullptr, [](const Timed&) { return true; }) == 1);
  // Less time than the limit counts as idle for longer. More, or none given, changes nothing.
  using namespace std::chrono_literals;
  constexpr auto t = std::chrono::steady_clock::time_point{} + 9000s;
  static_assert(idle_since(t, 1800, 104400) == t - 102600s);
  static_assert(idle_since(t, 0, 104400) == t && idle_since(t, 200000, 104400) == t);
  static_assert(idle_since(std::chrono::steady_clock::time_point{}, 1800, 104400) == std::chrono::steady_clock::time_point{});
  std::printf("[PASS] standby keeps to its budget and the host's floor, and card pressure never picks its copies\n");
}

// A page that waited in host memory comes back as it left: same reach, same scores bit for bit, and its assistant
// drafts the same words. One slot writes a page twice in the same steps: it stays the first time, and the second time it
// is moved out and read back into another slot. Each takes a second turn from as far back as the page allows, so anything
// forgotten on the way shows. (Two slots side by side do not do: past 8,192 words their own pages differ in rounding.)
void test_a_page_back_from_standby_is_the_page_that_left(Seat& s) {
  struct Turn {
    Seat::Read read;
    bool synced{false};
    Toks drafted;
  };
  const auto take = [&](int32_t slot, const Toks& prompt, bool may_draft) {
    Turn t{.read = s.read(slot, prompt, may_draft)};
    t.synced = s.engine.slot_dflash2_synced(slot);
    for (int32_t step = 0, anchor = t.read.next; t.synced && step < 4; ++step) {
      MuseGlimmerEngine::DFlash2StepResult r{};
      assert(s.engine.dflash2_decode_step(slot, anchor, 0, r, s.err) && !r.committed_tokens.empty());
      for (const auto* words : {&r.verified_block, &r.committed_tokens}) t.drafted.insert(t.drafted.end(), words->begin(), words->end());
      anchor = r.committed_tokens.back();
    }
    return t;
  };
  // What a slot says, left at the furthest word it can still step back to, and going on otherwise from there.
  const auto far_back = [&](int32_t slot) {
    const Toks& said = s.engine.slot_tokens(slot);
    const auto cut = [&](size_t n) { return join(Toks(said.begin(), said.begin() + static_cast<ptrdiff_t>(n)), page(3, 11)); };
    size_t n = said.size();
    while (n > 40 && s.engine.reusable_prefix_len(slot, cut(n - 1), /*may_draft=*/false) >= static_cast<int32_t>(n) - 1) --n;
    return cut(n);
  };
  int32_t drafted = 0, waited = 0;
  // What was asked, answered alone, then in company, then a further turn of so many words, or if below 0 one cut back
  // by as many: within a window, past the rings, with the assistant left behind, half way to a new window, with rows
  // in the rings past the page's end, and filling a ring of 96 to its last cell, where the oldest row can still be read.
  std::vector<std::array<int32_t, 4>> pages{{9, 0, 0, 0}, {60, 12, 0, 0}, {300, 40, 0, 0}, {60, 0, 6, 0}, {120, 0, 40, 0},
                                            {60, 7, 5, 0}, {100, 0, 40, 25}, {120, 20, 0, -12}, {96, 0, 0, 0}};
  if (s.ctx > 8192) pages = {{4090, 12, 0, 0}, {8200, 3, 0, -9}};  // over one block of pages, and into a third
  for (const auto& [asked_n, alone, company, further] : pages) {
    for (int kind = 0; kind < 5; ++kind) {
      Toks turn, second;
      int32_t reach = 0, second_reach = 0;
      Turn stayed, stayed_second;
      for (const bool moves : {false, true}) {
        s.engine.reset_all_slots();
        Toks all = page(asked_n, 1);
        // Where the module clones pages, a slot that takes a page from another reads the last word alone, and one read
        // alone is rounded otherwise than one read in company. So both take it from a third, and hold one same page.
        s.read(2, all);
        int32_t at[2] = {s.read(0, all).next, s.read(1, all).next};
        s.engine.reset_slot(2);
        Toks said[2];
        for (int32_t slot : {0, 1}) said[slot] = s.write_alone(slot, at[slot], alone, &at[slot]);
        for (int32_t n = 0; n < company; ++n) {
          for (int32_t slot : {0, 1}) said[slot].push_back(at[slot]);
          const Toks next = s.tick(Toks{at[0], at[1]}, /*resume_sampled=*/false);
          at[0] = next[0], at[1] = next[1];
        }
        assert(said[0] == said[1] && at[0] == at[1]);
        all = join(all, said[0]);
        if (further != 0) {
          all = further > 0 ? join(all, page(further, 5)) : join(Toks(all.begin(), all.end() + further), page(4, 5));
          for (int32_t slot : {0, 1}) s.read(slot, all);
        }
        const int32_t end = static_cast<int32_t>(all.size());

        if (!moves) {
          // Going on, asking the same again, branching a few words back, a turn that may not draft, and one from far back.
          turn = kind == 1 ? all : kind == 4 ? far_back(0)
               : kind == 2 ? join(Toks(all.begin(), all.end() - 5), page(4, 8)) : join(all, page(3, 5));
          reach = s.engine.reusable_prefix_len(0, turn, kind != 3);
          stayed = take(0, turn, kind != 3);
          second = far_back(0);
          second_reach = s.engine.reusable_prefix_len(0, second);
          stayed_second = take(0, second, true);
          continue;
        }
        s.engine.set_slot_in_use(1, true);
        assert(s.engine.run_standby(0.0) && !s.engine.run_standby(0.0));
        s.engine.set_slot_in_use(1, false);
        assert(s.engine.slot_pos(0) == 0 && s.engine.slot_pos(1) == end);
        assert(s.engine.slot_snapshots()[0].kv_resident_bytes == 0 && s.engine.standby_stats().copies == 1);
        assert(s.engine.standby_prefix_len(all) == s.engine.reusable_prefix_len(1, all, /*may_draft=*/false));
        s.engine.reset_slot(1);  // so that only standby can give it
        const uint64_t before = s.engine.standby_stats().restored;
        const Turn moved = take(2, turn, kind != 3);
        if (reach > 32) {
          assert(s.engine.standby_stats().restored == before + 1);
          assert(moved.read.warm == reach && stayed.read.warm == reach);
          assert(moved.read.next == stayed.read.next && moved.read.logits == stayed.read.logits);
          assert(moved.synced == stayed.synced && moved.drafted == stayed.drafted);
          assert(far_back(2) == second && s.engine.reusable_prefix_len(2, second) == second_reach);
          const Turn moved_second = take(2, second, true);
          assert(moved_second.read.warm == second_reach && moved_second.read.logits == stayed_second.read.logits);
          assert(moved_second.synced == stayed_second.synced && moved_second.drafted == stayed_second.drafted);
          drafted += moved.synced;
          waited += !moved.synced;
          // The copy stays: for whoever left it, or for the next caller who starts from the same text.
          assert(s.engine.standby_stats().copies == 1 && s.engine.standby_stats().bytes > 0);
        } else {
          assert_same_mind(moved.read, stayed.read);
        }
      }
    }
  }
  assert(drafted >= 4 && (waited >= 1 || s.ctx > 8192));
  std::printf("[PASS] a page back from standby is the page that left: scores bit for bit, and its drafts too\n");
}

// An answer longer than the rings hold, then a turn that leaves it out, as a gateway leaves out her thinking: the page
// steps back to where the prompt ended and is the page it was there, in its lane and after a wait in host memory. A page
// read over since then is not mistaken for it.
void test_a_turn_steps_back_to_where_its_prompt_ended(Seat& s) {
  constexpr int32_t kAsked = 700, kSaid = 300;  // a ring holds 40 or 96
  const Toks asked = page(kAsked, 3), further = page(20, 9);
  const auto first_words = [&](int32_t n) { return Toks(asked.begin(), asked.begin() + n); };
  uint64_t used = 0;
  for (const int32_t kept : {0, 1, 2}) {  // in her lane, in host memory while she waits, on the card as a stage of a split seat keeps it
    const bool parked = kept == 1, as_a_stage = kept == 2;
    for (const int32_t back : {0, 10}) {  // the next prompt may also end the asked words a little sooner
      s.engine.reset_all_slots();
      const Toks asked = page(kAsked, 3 + 2 * kept + (back > 0));  // no copy of an earlier round fits
      const Seat::Read first = s.read(0, asked);
#if ANNUL_MUSE_HAS_GPU
      if (std::string err; as_a_stage) {
        const int32_t from = kAsked - s.engine.dflash_swa_ring_cap();  // both rings hold that many
        assert(!s.engine.save_stage_mark(0, kAsked - 1, from, from, back > 0, err));  // not the page that stands there
        assert(s.engine.save_stage_mark(0, kAsked, from, from, back > 0, err) && s.engine.standby_stats().marks == 1);
      }
#else
      if (as_a_stage) continue;
#endif
      s.write_alone(0, first.next, kSaid);
      assert(s.engine.slot_pos(0) == kAsked + kSaid && s.engine.standby_stats().marks == 1);
      const Toks turn = join(Toks(asked.begin(), asked.end() - back), further);
      if (parked) assert(s.engine.run_standby(0.0) && s.engine.slot_pos(0) == 0);
      assert((parked ? s.engine.standby_prefix_len(turn) : s.engine.reusable_prefix_len(0, turn)) == kAsked - back);
      const Seat::Read again = s.read(0, turn);
      assert(again.warm == kAsked - back && s.engine.standby_stats().marks_used == ++used);
      assert(s.engine.slot_dflash2_synced(0));  // and it drafts at once
      assert_same_mind(again, s.afresh(turn));
      assert(!s.refuses_to_draft(0, again.next));
    }
  }

  // The start-up word check asks the same of the real model: every score after a long answer is the score without one.
  if (s.engine.max_slots() >= 2) {
    std::vector<kps::serve::muse_word_check::Row> quiet, said;
    int32_t kept = 0;
    std::string err;
    s.engine.reset_all_slots();
    const std::vector<Toks> texts = {page(kAsked + 80, 21), page(kAsked + 80, 22)};
    assert(kps::serve::muse_word_check::score_step_back(s.engine, texts, kAsked, 8, 0, quiet, kept, err) && kept == kAsked - 2);
    s.engine.reset_all_slots();
    assert(kps::serve::muse_word_check::score_step_back(s.engine, texts, kAsked, 8, kSaid, said, kept, err) && kept == kAsked - 2);
    assert(quiet.size() == 16 && quiet == said);
    used = s.engine.standby_stats().marks_used;
  }

  // Further back than the mark reaches, everything is read again.
  s.engine.reset_all_slots();
  s.write_alone(0, s.read(0, asked).next, kSaid);
  const Toks early = join(first_words(500), further);
  assert(s.engine.reusable_prefix_len(0, early) == 0);

  // The lane goes on to another prompt that parts from this one inside its mark. The old mark went with the old words.
  const Toks other = join(first_words(kAsked - 30), page(200, 17));
  assert(s.read(0, other).warm == kAsked - 30);
  s.write_alone(0, 7, kSaid);
  const Toks home = join(asked, further);
  const Seat::Read back = s.read(0, home);
  assert(back.warm == 0);
  assert_same_mind(back, s.afresh(home));
  s.engine.reset_all_slots();
  assert(s.engine.standby_stats().marks == 0 && s.engine.standby_stats().mark_bytes == 0);
  std::printf("[PASS] after a long answer a turn steps back to where its prompt ended, in its lane and from host memory\n");
}

// Lays every row `lane` holds of `prompt` beside the same row of the page in lane 2, which was read from nothing.
struct RowsSeen {
  double own = 0.0, strangers = 9.0;  // the farthest of his own rows, the nearest of somebody else's
  int64_t rows = 0;
  void lay_beside(Seat& s, int32_t lane, const Toks& prompt, const std::string& when) {
#if ANNUL_MUSE_HAS_GPU
    MusePageAudit seen;
    assert(s.engine.slot_tokens(lane) == prompt && s.engine.audit_page(lane, 2, seen, s.err));
    if (seen.own > 0.5f) {
      std::fprintf(stderr, "[NOTE] %s of %zu words, lane %d: %s, layer %d, row %d stands %.2f off\n", when.c_str(), prompt.size(), lane, seen.part, seen.layer,
                   seen.place, static_cast<double>(seen.own));
    }
    assert(seen.own <= 0.5f);
    own = std::max(own, static_cast<double>(seen.own));
    strangers = std::min(strangers, static_cast<double>(seen.stranger));
    rows += seen.rows;
#else
    (void)s, (void)lane, (void)prompt, (void)when;
#endif
  }
};

// She answers in a few words, takes the answer back and asks something shorter. Her page is then shorter than it was, and
// the oldest rows her rings could hold are the taken-back answer's. A copy made now must not count them: whoever opens
// from it and parts a little earlier would look at them.
void test_a_copy_leaves_out_what_a_longer_answer_wrote_over(Seat& s) {
#if ANNUL_MUSE_HAS_GPU
  RowsSeen seen;
  int32_t from_copies = 0, n = 0;
  for (const int32_t said : {6, 14, 22, 30}) {
    for (const int32_t back : {2, 9, 16, 23, 30}) {
      s.engine.reset_all_slots();
      const Toks base = page(400, 40 + n), asked = join(base, page(4, 90 + n)), part = join(Toks(asked.begin(), asked.end() - back), page(12, 130 + n));
      ++n;
      const int32_t next = s.read(0, base).next;
      for (int32_t i = 0; i < 4; ++i) {  // the copy of what she read first is whole: it must be gone
        s.engine.reset_slot(1);
        s.read(1, page(300, 500 + i));
      }
      s.engine.reset_slot(1);
      s.write_alone(0, next, said);
      const int32_t stepped_back_to = s.read(0, asked, true, static_cast<int32_t>(asked.size())).warm;
      assert(stepped_back_to >= 400);
      if (s.engine.memory_stats().kv_snapshot_resident_bytes == 0u) {
        std::printf("[SKIP] this module cannot copy a page\n");
        return;
      }
      s.engine.reset_slot(0);  // her lane is lost, the copy stays
      const auto r = s.read(1, part);
      if (r.warm == 0) continue;  // the copy cannot vouch for the rows she would look at
      ++from_copies;
      const auto f = s.afresh(part);
      seen.lay_beside(s, 1, part, "after " + std::to_string(said) + " words taken back, parting " + std::to_string(back) + " early, kept " + std::to_string(r.warm));
      assert_same_mind(r, f);
    }
  }
  assert(from_copies > 0);
  std::printf("[PASS] a copy leaves out what a longer answer wrote over: %d openings from one, the farthest row %.3f off\n", from_copies, seen.own);
#else
  (void)s;
#endif
}

// Conversations of every kind take turns in two lanes: they go on, leave an answer out, ask the same again, stop sooner,
// open with the same instructions as someone else, wait in host memory, lose their page. After every read that kept
// something, each row the lane holds is laid beside the same row of a page read from nothing. A stranger's row, or her own
// from an answer she took back, stands far off; the same words read in other steps differ by rounding.
void test_no_page_ever_holds_a_row_that_is_not_its_own(Seat& s) {
#if ANNUL_MUSE_HAS_GPU
  constexpr int32_t kTalks = 6, kSteps = 260;
  std::mt19937 dice(20261227u);
  const auto roll = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(dice() % static_cast<uint32_t>(hi - lo + 1)); };
  const auto fresh_words = [&](int32_t n) { Toks w; while (static_cast<int32_t>(w.size()) < n) w.push_back(roll(6, 125)); return w; };
  struct Talk { Toks words; int32_t asked = 0; };
  std::vector<Talk> talks(kTalks);
  const Toks opening = fresh_words(150);
  RowsSeen seen;
  int32_t kept_reads = 0, from_marks = 0, kinds[6] = {};
  s.engine.reset_all_slots();
  for (int32_t step = 0; step < kSteps; ++step) {
    auto& t = talks[static_cast<size_t>(roll(0, kTalks - 1))];
    Toks prompt;
    const int32_t kind = t.words.empty() || t.words.size() > 1500u ? 5 : roll(0, 4);
    if (kind == 5) prompt = roll(0, 1) ? join(opening, fresh_words(roll(5, 200))) : fresh_words(roll(60, 400));
    if (kind == 0) prompt = join(t.words, fresh_words(roll(1, 90)));                                              // goes on
    if (kind == 1 || kind == 4) prompt = join(Toks(t.words.begin(), t.words.begin() + t.asked), fresh_words(roll(1, 60)));  // leaves the answer out
    if (kind == 2) prompt = Toks(t.words.begin(), t.words.begin() + t.asked);                                      // asks the same again
    if (kind == 3) prompt = join(Toks(t.words.begin(), t.words.begin() + std::max(20, t.asked - roll(1, 70))), fresh_words(roll(1, 40)));  // stops sooner
    ++kinds[kind];
    // As a server would: the lane that keeps the most, and now and then the other one.
    int32_t lane = s.engine.reusable_prefix_len(1, prompt) > s.engine.reusable_prefix_len(0, prompt) ? 1 : 0;
    if (roll(0, 3) == 0) lane = 1 - lane;
    const uint64_t used = s.engine.standby_stats().marks_used;
    const auto r = s.read(lane, prompt, /*may_draft=*/true, kind == 5 ? 150 : 0);
    from_marks += s.engine.standby_stats().marks_used > used;
    if (r.warm > 0) {
      ++kept_reads;
      const auto f = s.afresh(prompt);
      seen.lay_beside(s, lane, prompt, "step " + std::to_string(step) + ", kind " + std::to_string(kind) + ", kept " + std::to_string(r.warm));
      assert_same_mind(r, f);
    }
    t.asked = static_cast<int32_t>(prompt.size());
    static constexpr int32_t kAnswers[] = {0, 1, 7, 25, 33, 60, 130};
    t.words = join(prompt, s.write_alone(lane, r.next, kAnswers[roll(0, 6)]));
    if (roll(0, 5) == 0) (void)s.engine.run_standby(0.0);
    if (roll(0, 11) == 0) (void)s.engine.evict_lru_slot(-1);
    if (roll(0, 19) == 0) s.engine.reset_slot(roll(0, 1));
  }
  assert(kept_reads > kSteps / 3 && seen.strangers > 0.5);
  std::printf("[PASS] no page ever holds a row that is not its own: %d reads that kept something, %d back to a mark, %lld rows; the farthest stood %.3f off, the nearest stranger %.2f\n",
              kept_reads, from_marks, static_cast<long long>(seen.rows), seen.own, seen.strangers);
#else
  (void)s;
#endif
}

void test_standby_copies_come_and_go(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const Toks a = page(200, 1), b = page(180, 2), c = page(160, 3);
  s.read(0, a), s.read(1, b);
  s.engine.set_slot_in_use(1, true);
  assert(s.engine.run_standby(0.0) && !s.engine.run_standby(0.0));  // slot 1 is at work, slot 2 empty
  s.engine.set_slot_in_use(1, false);
  assert(!s.engine.run_standby(60.0) && s.engine.slot_pos(1) == 180);  // not idle long enough
  assert(s.engine.run_standby(0.0) && stats().copies == 2 && s.engine.kv_resident_bytes() == 0);
  // A stranger who shares only the first words takes those rows and leaves the page for its owner.
  const Toks stranger = join(Toks(a.begin(), a.begin() + 60), page(9, 7));
  const auto r = s.read(0, stranger);
  assert_same_mind(r, s.afresh(stranger));
  assert(stats().copies == 2);
  // The page goes on, idles again, and replaces the copy it came from; it never counts twice.
  s.engine.reset_all_slots();
  assert(stats().copies == 0 && stats().bytes == 0);
  s.read(0, c);
  assert(s.engine.run_standby(0.0));
  const Toks longer = join(c, page(30, 9));
  assert(s.read(1, longer).warm == 160 && stats().copies == 1);
  assert(s.engine.run_standby(0.0) && stats().copies == 1 && s.engine.standby_prefix_len(longer) == 189);
  // Two who share long instructions and have said little yet are two all the same: neither copy goes for the other.
  s.engine.reset_all_slots();
  const Toks ours = page(300, 7), hers = join(ours, page(30, 8)), his = join(ours, page(30, 9));
  for (const Toks& p : {hers, his}) {
    s.read(0, p);
    assert(s.engine.run_standby(0.0));
  }
  assert(stats().copies == 2);
  for (const Toks& p : {hers, his, hers}) {  // out again, each takes the place of her own
    const auto back = s.read(1, join(p, page(4, 5)));
    assert(back.warm >= 328);
    assert(s.engine.run_standby(0.0) && stats().copies == 2);
  }
  // Callers who start from one text each find it, though every one before has gone on past what her rings hold of it.
  s.engine.reset_all_slots();
  const Toks text = page(200, 6);
  s.read(0, text);
  assert(s.engine.run_standby(0.0));
  for (int32_t i = 0; i < 3; ++i) {
    const Toks own = join(text, page(70, 40 + i));
    const auto took = s.read(1, own);
    assert(took.warm >= 190);
    assert_same_mind(took, s.afresh(own));
    s.engine.reset_slot(2);
    if (i == 1) assert(s.engine.run_standby(0.0) && stats().copies == 2);  // the second leaves; the text stays
    s.engine.reset_slot(1);
  }
  s.engine.reset_all_slots();
  s.read(0, longer);
  assert(s.engine.run_standby(0.0) && stats().copies == 1);
  // Making room on the card moves the oldest idle page out instead of losing it, and never drops a copy for it.
  s.read(0, a), s.read(1, b);
  assert(s.engine.evict_lru_slot() && s.engine.slot_pos(0) == 0 && stats().copies == 2);
  assert(s.engine.evict_lru_slot() && stats().copies == 3 && s.engine.kv_resident_bytes() == 0);
  assert(!s.engine.evict_lru_slot() && stats().copies == 3);
  assert(s.read(0, join(a, page(3, 5))).warm >= 150);
  // A page too long for the budget stays where it is, and does not keep a shorter one from moving.
  s.engine.reset_all_slots();
  s.read(0, page(1900, 1)), s.read(1, c);
  assert(s.engine.run_standby(0.0) && !s.engine.run_standby(0.0));
  assert(s.engine.slot_pos(0) == 1900 && s.engine.slot_pos(1) == 0 && stats().copies == 1);
  std::printf("[PASS] standby copies serve a stranger, replace themselves, and take the page the card has no room for\n");
}

// Lanes whose rings never wrap here, so a stranger's prompt can keep the opening of another's page in place.
constexpr Shape kLongRings{.target_window = 8, .assistant_window = 8, .ring = 1024, .standby = true};

// A copy is replaced only by the page its own caller went on to, never by that of someone who was given her lane.
void test_a_strangers_page_never_replaces_her_copy(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const Toks text = page(400, 1), hers = join(text, page(20, 5));
  const Toks stranger = join(Toks(text.begin(), text.begin() + 300), page(40, 9));
  s.read(0, text);
  assert(s.engine.run_standby(0.0) && stats().copies == 1);
  assert(s.read(0, hers).warm == 400 && stats().copies == 1);  // she is back in the lane, and her copy stays a while
  assert(s.read(0, stranger).warm == 300);                     // her lane goes to a stranger, over her page
  assert(s.engine.run_standby(0.0));
  assert(stats().copies == 2 && s.engine.standby_prefix_len(hers) == 400);
  assert(s.read(1, hers).warm == 400);
  std::printf("[PASS] a stranger's page never replaces the copy of the one whose lane it got\n");
}

// A copy taken back is spare only while its caller's page stands in a lane. Once that page is lost it is all she has, and
// makes way by its age like any other.
void test_a_copy_that_is_all_she_has_waits_its_turn(Seat& s) {
  const Toks older = page(200, 50), hers = page(200, 51);
  for (const Toks& p : {older, hers}) {
    s.read(0, p);
    assert(s.engine.evict_lru_slot());
  }
  assert(s.read(0, join(hers, page(4, 5))).warm >= 199);
  s.engine.reset_slot(0);  // the page she went on to is lost
  const auto dropped = s.engine.standby_stats().dropped;
  for (int i = 60; s.engine.standby_stats().dropped == dropped; ++i) {
    s.read(1, page(200, i));
    assert(s.engine.evict_lru_slot());
  }
  assert(s.engine.standby_prefix_len(older) == 0 && s.engine.standby_prefix_len(hers) == 199);
  std::printf("[PASS] a copy that is all its caller has left makes way by its age, not first\n");
}

// A new mark takes the place of a page left long ago, never of one whose caller is back and waits for a lane.
void test_a_mark_does_not_cost_the_page_of_one_who_waits(Seat& s) {
  const Toks waiting = page(300, 1);
  for (const bool is_back : {false, true}) {
    s.engine.reset_all_slots();
    s.read(0, waiting);
    assert(s.engine.evict_lru_slot() && s.engine.standby_stats().copies == 1);
    s.engine.callers_wait_since(is_back ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point::max());
    if (is_back) s.engine.freshen_page(join(waiting, page(4, 5)), s.engine.clock_now());
    s.read(1, page(300, 9));
    assert(s.engine.standby_stats().copies == (is_back ? 1 : 0));
    s.engine.reset_slot(1);
  }
  s.engine.callers_wait_since(std::chrono::steady_clock::time_point::max());
  assert(s.read(0, join(waiting, page(4, 5))).warm == 300);
  std::printf("[PASS] a turn mark never costs the page of a caller who is back and waits\n");
}

// For a new mark a spare copy goes first, though it is the newest: its caller's page stands in a lane, and the other
// copies are all their callers have.
void test_a_mark_takes_a_spare_copy_first(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const Toks away = page(380, 1), hers = page(380, 2);
  for (const Toks& p : {away, hers}) {
    s.read(0, p);
    assert(s.engine.evict_lru_slot());
  }
  s.read(1, page(300, 3)), s.read(2, page(300, 4));
  const auto before = stats();
  assert(before.copies == 2 && before.marks == 4 && before.dropped == 0);
  assert(before.bytes + before.mark_bytes / 4 * 5 > before.budget);  // one mark more has no room beside all that
  assert(s.read(0, join(hers, page(4, 5))).warm == 380);
  assert(stats().dropped == 1 && s.engine.standby_prefix_len(away) == 379 && s.engine.standby_prefix_len(hers) == 0);
  std::printf("[PASS] a turn mark takes a spare copy before a page that is all its caller has\n");
}

// A lane is taken over in place only by who goes on from all its caller had asked. A shared opening, however long, is not that.
void test_a_shared_opening_does_not_cost_her_page(Seat& s) {
  const Toks opening = page(300, 7), hers = join(opening, page(100, 8)), his = join(opening, page(60, 9));
  const int32_t next = s.read(0, hers).next;
  s.write_alone(0, next, 30);
  assert(s.engine.reusable_prefix_len(0, his) == 300);
  assert(!s.engine.put_page_aside(0, join(hers, page(10, 4)), true));  // her own next turn, without what she was answered
  assert(!s.engine.put_page_aside(0, hers, true));                     // or the same again
  assert(s.engine.slot_pos(0) == 430);
  assert(s.engine.put_page_aside(0, his, true) && s.engine.slot_pos(0) == 0);
  assert(s.read(0, his).warm == 300);
  assert(s.engine.standby_prefix_len(hers) == 399 && s.read(1, hers).warm == 399);
  // Nor is one who opens the same and asks something else as short as what she asked: her long answer would be lost.
  s.engine.reset_all_slots();
  const Toks brief = join(opening, page(10, 8));
  s.write_alone(0, s.read(0, brief).next, 330);
  const Toks other = join(opening, page(10, 9));
  assert(s.engine.put_page_aside(0, other, true) && s.engine.slot_pos(0) == 0);
  assert(s.read(0, other).warm == 300);  // he opens from her copy, and his page does not replace it when it moves out
  assert(s.engine.run_standby(0.0) && s.engine.standby_stats().copies == 2);
  std::printf("[PASS] a page that shares only an opening with the next caller waits in host memory, whole\n");
}

// Marks and copies share one budget: what is there is never more, and marks alone never keep every page from moving.
void test_marks_and_copies_share_one_budget(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const auto within = [&] { return stats().bytes + stats().mark_bytes <= stats().budget; };
  s.read(0, page(300, 1));
  const size_t mark = stats().mark_bytes;
  assert(stats().marks == 1 && mark * 2 < stats().budget && mark * 3 > stats().budget);  // two fit, three do not
  s.read(1, page(300, 2));
  s.read(2, page(300, 3));
  assert(within() && stats().marks == 2);  // the third lane's mark took the place of the first's, longest not active
  s.engine.reset_all_slots();
  for (int i = 0; i < 12; ++i) {
    s.read(i % 2, page(300, 10 + i));
    assert(within());
    assert(s.engine.evict_lru_slot(1 - i % 2) && within());
    assert(s.engine.standby_prefix_len(page(300, 10 + i)) == 299);  // each page moves out, the oldest makes way
  }
  assert(stats().dropped > 0);
  std::printf("[PASS] turn marks and standby copies keep to one budget, and the longest not active makes way\n");
}

// Where idle pages stay on the card, marks still take host memory, and still give it back when the host runs short.
void test_marks_go_when_the_host_is_short_without_standby(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  s.read(0, page(300, 1)), s.read(1, page(300, 2));
  assert(stats().idle_s == 0 && stats().marks == 2);
  s.engine.pretend_host_for_test(1);
  assert(!s.engine.run_standby(0.0) && stats().marks == 0 && stats().mark_bytes == 0);
  assert(s.engine.slot_pos(0) == 300 && s.engine.slot_pos(1) == 300);
  s.engine.pretend_host_for_test(0);
  std::printf("[PASS] with standby off, a short host still gets the turn marks back\n");
}

// The copy a page came from goes once the page itself is safely out, and not before: an older walk is better than none.
void test_an_older_copy_outlives_a_move_that_fails(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const Toks text = page(300, 1), longer = join(text, page(80, 5));
  s.read(0, text);
  assert(s.engine.run_standby(0.0));
  assert(s.read(0, longer).warm == 300 && stats().copies == 1);
  s.engine.pretend_host_for_test(0, /*driver_refuses=*/true);
  assert(s.engine.evict_lru_slot() && s.engine.slot_pos(0) == 0);  // the card is short, and the driver takes no more
  assert(stats().copies == 1 && s.engine.standby_prefix_len(longer) == 300);
  s.engine.pretend_host_for_test(0);
  assert(s.read(0, longer).warm == 300);
  assert(s.engine.run_standby(0.0) && s.engine.standby_prefix_len(longer) == 379);
  std::printf("[PASS] a move that fails leaves the older copy where it was\n");
}

// The budget holds the pages used last, and no copy outlives the idle limit its slot would have had.
void test_standby_copies_age_out(Seat& s) {
  const auto stats = [&] { return s.engine.standby_stats(); };
  const auto leave = [&] { return s.engine.evict_lru_slot(); };  // as when the card is short: the idle lane's page goes out
  constexpr int kPages = 24;
  int most = 0;
  for (int i = 0; i < kPages; ++i) {
    s.read(0, page(200, 20 + i));
    assert(leave());
    assert(stats().bytes <= stats().budget);
    most = std::max(most, stats().copies);
  }
  assert(most < kPages && stats().dropped == static_cast<uint64_t>(kPages - stats().copies));
  for (int i = 0; i < kPages; ++i) {  // the newest stay, the oldest went
    assert((s.engine.standby_prefix_len(page(200, 20 + i)) > 0) == (i >= kPages - stats().copies));
  }
  // An idle page pushes nobody out while the card has room for it. It stays where it is.
  const auto room = stats();
  s.read(0, page(200, 95));
  assert(!s.engine.run_standby(0.0) && s.engine.slot_pos(0) == 200);
  assert(stats().copies == room.copies && stats().dropped == room.dropped);
  // A page left before every copy was does not take the place of a newer one.
  const auto left = stats();
  const Toks fresh = page(200, 90), stale = page(200, 91);
  s.read(1, stale);
  s.read(0, fresh);
  assert(leave() && s.engine.standby_prefix_len(stale) > 0);  // idle longest, so it goes first
  assert(s.engine.evict_lru_slot() && s.engine.standby_prefix_len(fresh) > 0);
  assert(stats().dropped > left.dropped && stats().bytes <= stats().budget);
  assert(s.engine.standby_prefix_len(page(200, 20 + kPages - left.copies)) == 0);
  s.read(1, page(200, 92));
  s.engine.set_slot_in_use(1, true);
  for (int i = 0; i < kPages; ++i) {
    s.read(0, page(200, 20 + i));
    assert(leave());
  }
  s.engine.set_slot_in_use(1, false);
  const auto full = stats();
  assert(s.engine.evict_lru_slot() && s.engine.slot_pos(1) == 0);
  assert(stats().dropped == full.dropped && stats().copies == full.copies && s.engine.standby_prefix_len(page(200, 92)) == 0);
  // Oldest means longest not active: one whose caller asks again is fresh from then, though she still waits for a lane.
  // A stranger who opens with the same words does not make it so.
  s.engine.reset_all_slots();
  const auto fill_until_one_goes = [&](int from) {
    for (int i = from;; ++i) {
      const auto dropped = stats().dropped;
      s.read(0, page(200, i));
      assert(leave());
      if (stats().dropped > dropped) return;
    }
  };
  for (int i : {100, 101}) {
    s.read(0, page(200, i));
    assert(leave());
  }
  const Toks older = page(200, 101);
  s.engine.freshen_page(join(page(200, 100), page(3, 5)), s.engine.clock_now());
  s.engine.freshen_page(join(Toks(older.begin(), older.begin() + 120), page(9, 7)), s.engine.clock_now());
  fill_until_one_goes(102);
  assert(s.engine.standby_prefix_len(page(200, 100)) > 0 && s.engine.standby_prefix_len(page(200, 101)) == 0);
  // A caller who comes back while the budget is full finds her page, though it is the oldest and a page must make way for
  // her in the lane she gets. And nobody else's goes: the copy she takes makes the room.
  s.engine.reset_all_slots();
  int waiting = 0;
  for (bool full_now = false; !full_now; ++waiting) {
    s.read(0, page(300, 20 + waiting));
    const auto dropped = stats().dropped;
    assert(leave());
    full_now = stats().dropped > dropped;
  }
  assert(stats().copies >= 2);
  const int first = waiting - stats().copies, count = stats().copies;  // the oldest that waits, and how many do
  for (int i = 0; i < count; ++i) {
    s.engine.reset_slot(0);
    s.read(0, page(300, 60 + i));  // whoever has the lane now
    const Toks next = join(page(300, 20 + first + i), page(3, 5));
    const auto before_her = stats();
    assert(s.engine.put_page_aside(0, next, /*may_draft=*/true) && stats().dropped == before_her.dropped);
    assert(s.read(0, next).warm >= 290 && stats().bytes <= stats().budget);
    assert(stats().copies == count && s.engine.standby_prefix_len(page(300, 60 + i)) > 0);
  }
  assert(!s.engine.run_standby(3600.0) && stats().copies > 0);  // not yet
  std::this_thread::sleep_for(std::chrono::milliseconds(2100));
  assert(!s.engine.run_standby(3600.0) && stats().copies == 0 && stats().bytes == 0);
  std::printf("[PASS] the oldest standby copy makes way for the newest, and none outlives the idle limit\n");
}

// A pool that runs short while a page is being read moves idle pages out, and every caller finds what it would have
// found had nothing moved: the one being read, and the ones who left.
void test_a_short_pool_moves_pages_out_before_it_loses_any() {
  constexpr int32_t kCtx = 32000;
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
  const auto note = std::filesystem::temp_directory_path() / ("muse-tiny-short-" + std::to_string(::getpid()));
  run_isolated([&] {
    const auto s = std::make_unique<Seat>(Shape{.ctx = kCtx}, hsaco);
    int32_t edge = 1;
    while (edge < kCtx && s->engine.estimate_slot_kv_bytes(edge + 1) == s->engine.estimate_slot_kv_bytes(1)) ++edge;
    std::ofstream(note) << edge << ' ' << s->engine.estimate_slot_kv_bytes(1) << ' ' << s->engine.estimate_slot_kv_bytes(edge + 1);
  });
  int32_t edge = 0;
  size_t one = 0, two = 0;
  std::ifstream(note) >> edge >> one >> two;
  std::filesystem::remove(note);
  assert(edge > 200 && edge + 200 < kCtx && two > one);
  const size_t pool = 2 * one + (two - one) / 2;  // two short pages, or one long one
  const Toks a = page(200, 1), b = page(180, 2), c = page(60, 3), turn = page(3, 5), over = page(edge + 10, 4);
  run_isolated([&] {
    const auto seat = std::make_unique<Seat>(Shape{.ctx = kCtx, .pool = pool, .standby = true}, hsaco);
    Seat& s = *seat;
    const auto stats = [&] { return s.engine.standby_stats(); };
    // What each reads with the card to itself, on a slot it never left.
    const auto undisturbed = [&](const Toks& first, const Toks& then) {
      s.engine.reset_all_slots();
      s.read(0, first);
      return s.read(0, then);
    };
    const auto same = [](const Seat::Read& x, const Seat::Read& y) { return x.warm == y.warm && x.next == y.next && x.logits == y.logits; };
    const Toks a_on = join(a, turn), b_on = join(b, turn), over_on = join(over, turn);
    const auto a_alone = undisturbed(a, a_on), b_alone = undisturbed(b, b_on), over_alone = undisturbed(over, over_on);
    s.engine.reset_all_slots();
    const auto over_first = s.read(0, over);

    // The third page needs room as it starts, and again half way through: each time the oldest idle page goes out.
    s.engine.reset_all_slots();
    s.read(0, a), s.read(1, b);
    const auto was = stats();
    assert(was.copies == 0 && same(s.read(2, over), over_first));
    assert(stats().copies == 2 && stats().moved == was.moved + 2 && stats().dropped == was.dropped);
    assert(s.engine.slot_pos(0) == 0 && s.engine.slot_pos(1) == 0 && s.engine.slot_pos(2) == static_cast<int32_t>(over.size()));
    assert(same(s.read(0, a_on), a_alone));  // and this return moves the long page out in its turn
    assert(same(s.read(1, b_on), b_alone));
    assert(same(s.read(2, over_on), over_alone));

    // While a copy is read back, the lane that makes room holds the same page. The copy in hand stays.
    const auto one_out_one_in = [&](const Toks& p) {  // `p` in standby, and still on slot 1
      s.read(0, p), s.read(1, p);
      s.engine.set_slot_in_use(1, true);
      assert(s.engine.run_standby(0.0));
    };
    const auto the_card_is_full = [&] {
      s.read(2, c);
      s.engine.set_slot_in_use(2, true);
      s.engine.set_slot_in_use(1, false);
    };
    const auto release = [&] {
      s.engine.set_slot_in_use(1, false);
      s.engine.set_slot_in_use(2, false);
      s.engine.reset_all_slots();
    };
    release();
    one_out_one_in(a);
    the_card_is_full();
    const auto held = stats();
    const auto back = s.read(0, a_on);
    assert(back.warm == a_alone.warm && s.engine.slot_pos(1) == 0 && stats().restored == held.restored + 1);
    assert(same(back, a_alone) && stats().copies == 2);  // the one in hand, and slot 1's

    // Or the copy that lane went on from goes as it moves out again, and the one in hand changes its place.
    release();
    s.read(0, b);
    assert(s.engine.run_standby(0.0));
    assert(same(s.read(1, b_on), b_alone) && stats().copies == 1);
    s.engine.set_slot_in_use(1, true);
    s.read(0, a);
    assert(s.engine.run_standby(0.0) && stats().copies == 2);
    the_card_is_full();
    assert(same(s.read(0, a_on), a_alone));
    assert(s.engine.slot_pos(1) == 0 && s.engine.slot_pos(2) == 60 && stats().copies == 2);
    assert(s.engine.standby_prefix_len(join(b_on, turn)) == static_cast<int32_t>(b_on.size()));
    release();
  });
  run_isolated([&] {  // a page host memory has no room for is lost, as it was before, and takes no copy with it
    const auto s = std::make_unique<Seat>(Shape{.ctx = kCtx, .pool = pool, .standby = true, .standby_mib = 1}, hsaco);
    s->read(0, a);
    assert(s->engine.run_standby(0.0));
    s->read(0, page(1900, 7)), s->read(1, b);
    const auto was = s->engine.standby_stats();
    s->read(2, c);
    const auto is = s->engine.standby_stats();
    assert(s->engine.slot_pos(0) == 0 && s->engine.slot_pos(1) == 180);
    assert(is.copies == 1 && is.moved == was.moved && is.dropped == was.dropped);
    assert(s->read(0, join(a, turn)).warm == 200);
  });
  std::printf("[PASS] a pool that runs short moves idle pages out, mid-read and mid-return, and loses none it can keep\n");
}

// A page cut back over the edge of a block still backs the block it left. When memory is short that block goes
// first, and the oldest lane keeps its page.
void test_a_rewound_lane_gives_its_pages_before_a_peer_loses_its_own() {
  constexpr int32_t kCtx = 32000;
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
  const auto note = std::filesystem::temp_directory_path() / ("muse-tiny-dead-" + std::to_string(::getpid()));
  run_isolated([&] {
    Seat s(Shape{.ctx = kCtx}, hsaco);
    int32_t edge = 1;
    while (edge < kCtx && s.engine.estimate_slot_kv_bytes(edge + 1) == s.engine.estimate_slot_kv_bytes(1)) ++edge;
    // What the card really holds: a driver may round a buffer up to its own page, which the estimate leaves out.
    const auto held = [&](int32_t rows) {
      s.engine.reset_all_slots();
      s.read(0, page(rows, 1));
      return s.engine.slot_snapshots()[0].kv_resident_bytes;
    };
    std::ofstream(note) << edge << ' ' << held(60) << ' ' << held(edge + 10);
  });
  int32_t edge = 0;
  size_t one = 0, two = 0;
  std::ifstream(note) >> edge >> one >> two;
  std::filesystem::remove(note);
  assert(edge > 64 && edge + 200 < kCtx && two > one);
  run_isolated([&] {
    Seat s(Shape{.ctx = kCtx, .pool = two + 2 * one - (two - one) / 2}, hsaco);  // half a block short of all three
    const auto held = [&](size_t slot) { return s.engine.slot_snapshots()[slot].kv_resident_bytes; };
    const Toks peer = page(60, 3), over = page(edge + 10, 1);
    const Toks brief = join(Toks(over.begin(), over.end() - 20), page(3, 9));  // back to 7 before the edge
    const auto cut_back = [&] {
      s.read(1, peer);  // the oldest page, so the first to go when a whole page must
      s.read(0, over);
      assert(held(0) == two);
      assert(s.read(0, brief).warm == edge - 10 && held(0) == two);
    };
    cut_back();
    s.read(2, page(70, 6));
    assert(held(0) == one);
    assert(s.engine.slot_pos(0) == edge - 7 && s.engine.slot_pos(1) == 60);
    const Toks peer_turn = join(peer, page(3, 5)), brief_turn = join(brief, page(40, 7));
    const auto kept = s.read(1, peer_turn);
    assert(kept.warm == 60);
    assert_same_mind(kept, s.afresh(peer_turn));
    // The lane that gave its pages back grows over them again, and reads what it wrote.
    s.engine.reset_slot(1);
    s.engine.reset_slot(2);
    const auto grown = s.read(0, brief_turn);
    assert(grown.warm == edge - 7 && held(0) == two);
    s.engine.reset_slot(0);
    assert_same_mind(grown, s.afresh(brief_turn));
    // Nothing is taken from a lane at work.
    s.engine.reset_all_slots();
    cut_back();
    s.engine.set_slot_in_use(0, true);
    s.read(2, page(70, 6));
    assert(held(0) == two && s.engine.slot_pos(1) == 0);
  });
  std::printf("[PASS] a rewound lane gives its pages back before a peer loses its own\n");
}

// A page another slot already read is cloned on the GPU where the module can: AQL and CUDA.
void test_a_clone_claims_only_what_was_copied(Seat& s) {
  const Toks asked = page(60, 1);
  s.read(1, page(90, 9));  // another conversation, whose rows are still in slot 1's ring
  s.read(0, asked);
  const Toks forked = join(asked, page(3, 5));
  const auto clone = s.read(1, forked);
  if (clone.warm == 0) {
    std::printf("[SKIP] this module cannot clone a page\n");
    return;
  }
  assert(clone.warm == 60 && s.engine.slot_dflash2_synced(1));
  assert(clone.logits == s.read(0, forked).logits);  // the donor's own page, bit for bit
  // Cut back past the one window that was copied, it would read the other conversation's rows.
  const Toks branch = join(Toks(asked.begin(), asked.begin() + 55), page(2, 6));
  const auto r = s.read(1, branch);
  assert(r.warm >= 55);
  assert_same_mind(r, s.afresh(branch));

  // Cloned from a page whose assistant fell behind, it steps back to make a window as that page would.
  const Toks said = s.write_in_company(s.read(0, asked).next, 40);
  const Toks turn = join(join(asked, said), page(3, 5));
  const auto want = s.afresh(turn);
  s.engine.reset_slot(2);
  const auto late = s.read(2, turn);
  assert(late.warm == 95 && s.engine.slot_dflash2_synced(2));
  assert_same_mind(late, want);
  std::printf("[PASS] a cloned page claims only the rows that were copied\n");
}

void test_a_partial_window_clone_keeps_df_from(Seat& s) {
  // On tight rings, cloning from a donor part-way through rebuilding its assistant window (25 of 64 rows from 140)
  // keeps the donor's df_from=140, so 50 and 63 rows from 140 stay unsynced until row 64 is read.
  const Toks asked = page(100, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 40);
  const Toks turn = join(join(asked, said), page(25, 5));
  const auto partial = s.read(0, turn);
  assert(partial.warm == 140 && !s.engine.slot_dflash2_synced(0));
  const Toks turn2 = join(turn, page(25, 6));
  const auto want2 = s.afresh(turn2);
  s.engine.reset_slot(2);
  const auto cloned_partial = s.read(2, turn2);
  if (cloned_partial.warm == 0) {
    std::printf("[SKIP] this module cannot clone a page\n");
    return;
  }
  assert(cloned_partial.warm == 165 && !s.engine.slot_dflash2_synced(2));
  assert_same_mind(cloned_partial, want2);
  int32_t after = 0;
  s.write_alone(2, cloned_partial.next, 13, &after);
  assert(!s.engine.slot_dflash2_synced(2));  // 63 rows from 140
  s.write_alone(2, after, 1);
  assert(s.engine.slot_dflash2_synced(2));   // 64 rows from 140
  std::printf("[PASS] a partial-window clone keeps its donor's df_from\n");
}

// The assistant's window is the longer one here, so its ring can lose rows the target's still holds.
// Every caller of a kind opens with the same instructions and tools. Read once, they are there for the next caller,
// though the first has long gone on past what its rings still hold of them, and though pages come and go beside them.
void test_an_opening_is_kept_for_the_next_caller(Seat& s) {
  constexpr int32_t kOpening = 300;
  const Toks opening = page(kOpening, 1), mine = join(opening, page(90, 2)), yours = join(opening, page(40, 3));
  const auto first = s.read(0, mine, /*may_draft=*/true, kOpening);
  assert(first.warm == 0 && s.engine.slot_dflash2_synced(0));
  assert_same_mind(first, s.afresh(mine));
  s.write_alone(0, first.next, 60);
  const auto second = s.read(1, yours, /*may_draft=*/true, kOpening);
  if (second.warm == 0) {
    std::printf("[SKIP] this module cannot clone a page\n");
    return;
  }
  assert(second.warm == kOpening && s.engine.slot_dflash2_synced(1));
  assert_same_mind(second, s.afresh(yours));
  for (int32_t i = 0; i < 6; ++i) {  // each read leaves a copy of its own, and four are kept
    s.engine.reset_slot(0);
    assert(s.read(0, page(280, 30 + i)).warm == 0);
  }
  for (int32_t slot : {0, 1, 2}) s.engine.reset_slot(slot);
  const Toks theirs = join(opening, page(50, 4));
  const auto third = s.read(1, theirs, /*may_draft=*/true, kOpening);
  assert(third.warm == kOpening);
  assert_same_mind(third, s.afresh(theirs));
  assert(s.engine.memory_stats().kv_snapshot_resident_bytes > 0);
  // Callers admitted together find nothing yet. The one read second finds what the first has read by then.
  s.engine.reset_all_slots();
  MuseGlimmerEngine::ChunkedPrefillState waiting{};
  assert(s.engine.begin_prefill_with_reuse(1, yours, true, waiting, s.err, kOpening) && waiting.cached_tokens == 0);
  assert(!s.engine.another_has_read_more(waiting, yours, true));
  assert(s.read(0, mine, /*may_draft=*/true, kOpening).warm == 0);
  assert(s.engine.another_has_read_more(waiting, yours, true));
  assert(s.engine.begin_prefill_with_reuse(1, yours, true, waiting, s.err, kOpening) && waiting.cached_tokens == kOpening);
  assert(!s.engine.another_has_read_more(waiting, yours, true));
  std::printf("[PASS] an opening read once is there for the next caller, and outlasts the pages beside it\n");
}

constexpr Shape kLongAssistant{256, 472, 512};

void test_rows_the_assistant_lost_never_count(Seat& s) {
  const Toks asked = page(600, 1);
  const Toks said = s.write_alone(0, s.read(0, asked).next, 100);
  assert(s.engine.slot_dflash2_synced(0));  // whole at 700, its ring holding rows 188 to 700
  // Cut back to 620 it would need rows from 148 on.
  const Toks branch = join(Toks(asked.begin(), asked.end()), join(Toks(said.begin(), said.begin() + 20), page(4, 6)));
  const auto r = s.read(0, branch);
  assert(r.warm == 620);
  assert_same_mind(r, s.afresh(branch));
  assert(!s.engine.slot_dflash2_synced(0));
  Toks rest = s.write_alone(0, r.next, 467);
  assert(!s.engine.slot_dflash2_synced(0));  // 471 rows of 472
  s.write_alone(0, rest.back(), 1);
  assert(s.engine.slot_dflash2_synced(0));
  std::printf("[PASS] rows the assistant lost never count as its history\n");
}

void test_alone_nothing_changes(Seat& s) {
  const Toks asked = page(60, 1);
  const Toks said = s.write_alone(0, s.read(0, asked).next, 40);
  assert(s.engine.slot_dflash2_synced(0));
  const Toks turn = join(join(asked, said), page(3, 5));
  const auto r = s.read(0, turn);
  assert(r.warm == 100 && s.engine.slot_dflash2_synced(0));
  // Printed so a build before and after can be compared byte for byte.
  uint64_t h = 1469598103934665603ull;
  const auto mix = [&](const void* p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
  };
  mix(said.data(), said.size() * sizeof(int32_t));
  mix(r.logits.data(), r.logits.size() * sizeof(float));
  int32_t anchor = r.next;
  for (int i = 0; i < 6; ++i) {
    MuseGlimmerEngine::DFlash2StepResult d{};
    assert(s.engine.dflash2_decode_step(0, anchor, 0, d, s.err));
    mix(d.committed_tokens.data(), d.committed_tokens.size() * sizeof(int32_t));
    mix(&d.n_accepted, sizeof(d.n_accepted));
    anchor = d.committed_tokens.back();
  }
  std::printf("[PASS] written alone, a page and its drafts are whole: %016llx\n", static_cast<unsigned long long>(h));
}

}  // namespace

// Everything that is kept of a call, on the card or beside it, is found by its own owner and by nobody else.
void test_a_page_meets_only_its_owner(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  const Toks words = page(300, 7), on = join(words, page(40, 8));
  const auto found = [&](const Call& call) { return std::max(s.engine.reusable_prefix_len(0, call), s.engine.standby_prefix_len(call)); };
  const auto only_hers = [&](int32_t rows) {
    assert(found(Call(on, "her", true)) == rows);
    assert(found(Call(on, "him", true)) == 0 && found(on) == 0 && found(Call(on, "her", false)) == 0);
  };
  assert(s.read(0, Call(words, "her", true)).warm == 0);
  only_hers(300);
  assert(s.read(1, Call(on, "him", true)).warm == 0);                    // nor from her lane or its copies into another
  assert(s.engine.reusable_prefix_len(1, Call(on, "her", true)) == 0);
  s.engine.reset_slot(1);
  if (s.engine.standby_idle_s() > 0) {
    assert(s.engine.run_standby(0.0));
    only_hers(300);
    assert(s.read(1, Call(on, "him", true)).warm == 0);
    s.engine.reset_slot(1);
    assert(s.read(1, Call(on, "her", true)).warm == 300);
  }
  // Who names nobody shares with everybody else who names nobody, as ever.
  s.engine.reset_all_slots();
  assert(s.read(0, words).warm == 0 && found(on) == 300 && found(Call(on, "", true)) == 300 && found(Call(on, "her", true)) == 0);
  std::printf("[PASS] a page, its mark and its copies meet only their own owner\n");
}

// A call that asks for it is read nothing that is kept, takes nobody's page away, and leaves nothing behind.
void test_a_call_that_keeps_nothing(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  const Toks hers = page(300, 3), once = join(hers, page(60, 4));
  const auto stats = [&] {
    const auto st = s.engine.standby_stats();
    return std::tuple(st.copies, st.marks, st.bytes, st.mark_bytes);
  };
  assert(s.read(0, Call(hers, "her", true)).warm == 0);
  const bool parks = s.engine.standby_idle_s() > 0;
  if (parks) {  // the lane it is given holds her page, which waits in host memory as it does for any stranger
    assert(s.engine.put_page_aside(0, Call(once, "her", false), true) && s.engine.slot_pos(0) == 0);
    assert(s.engine.standby_prefix_len(Call(once, "her", true)) == 300);
  }
  const int32_t lane = parks ? 0 : 1;
  const auto before = stats();
  const auto r = s.read(lane, Call(once, "her", false), true, /*keep_at=*/280);
  assert(r.warm == 0);
  assert_same_mind(r, s.afresh(once));
  s.engine.reset_slot(2);
  assert(stats() == before);                                                   // no mark
  assert(s.engine.reusable_prefix_len(lane, Call(once, "her", true)) == 0);    // its page is read to nobody, not even now
  assert(s.read(2, Call(once, "her", true)).warm <= 300);                      // nor cloned, nor found as a copy or an opening
  s.engine.reset_slot(2);
  const auto with_hers = stats();
  if (parks) assert(!s.engine.run_standby(0.0) && s.engine.slot_pos(lane) > 0);  // nor parked
  s.engine.set_slot_in_use(lane, true);
  assert(!s.engine.drop_pages_not_kept() && s.engine.slot_pos(lane) > 0);  // not under its caller
  s.engine.set_slot_in_use(lane, false);
  assert(s.engine.drop_pages_not_kept() && s.engine.slot_pos(lane) == 0 && !s.engine.drop_pages_not_kept());
  assert(stats() == with_hers);
  // Words of its own this time: not the page, and not the opening it was told others share, is there for the next caller.
  const Toks alone = page(400, 9), opening(alone.begin(), alone.begin() + 280), next = join(opening, page(60, 11));
  const size_t on_card = s.engine.prefix_pool_bytes();
  assert(s.read(lane, Call(alone, "her", false), true, /*keep_at=*/280).warm == 0);
  assert(s.engine.prefix_pool_bytes() == on_card);       // no opening was kept, not even one that nobody could find
  assert(s.read(2, Call(next, "her", true)).warm == 0);  // while the call is still there
  s.engine.reset_slot(2);
  assert(s.engine.drop_pages_not_kept() && s.read(2, Call(next, "her", true)).warm == 0);
  std::printf("[PASS] a call that keeps nothing finds nothing, takes nobody's page and leaves none\n");
}

// A caller may give a page less time than the seat does. It goes when that is up, wherever it waits, and before any page
// with more time left, however newly it was used. The next call of the same conversation sets the time again.
void test_a_page_given_less_time(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  const Toks his = page(300, 3), hers = page(300, 5);
  const auto there = [&](const Toks& words) {
    int32_t held = s.engine.standby_prefix_len(words);
    for (int32_t i = 0; i < 3; ++i) held = std::max(held, s.engine.reusable_prefix_len(i, words));
    return held > 0;
  };
  const auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1200)); };
  s.read(0, his);
  s.read(1, Call(hers, "", true, 1800));  // newer, but its time runs out first
  assert(s.engine.slot_snapshots()[1].idle_since < s.engine.slot_snapshots()[0].idle_since);
  if (s.engine.standby_idle_s() > 0) {
    assert(s.engine.run_standby(0.0) && s.engine.standby_stats().copies == 1 && s.engine.slot_pos(0) == 0);  // moving out loses nothing: longest idle first
    s.engine.reset_all_slots();
    s.read(0, his), s.read(1, Call(hers, "", true, 1800));
  }
  // One lane has to go. Copies of prompts on the card, where there are any, go before every lane.
  const auto give_up_a_lane = [&] {
    const auto held = [&] { return (s.engine.slot_pos(0) > 0) + (s.engine.slot_pos(1) > 0) + (s.engine.slot_pos(2) > 0); };
    for (const int before = held(); held() == before;) assert(s.engine.evict_lru_slot());
  };
  give_up_a_lane();
  assert(there(his) && s.engine.slot_pos(0) == 300 && s.engine.slot_pos(1) == 0);

  // Nor is his page any older or newer for having been copied from.
  s.engine.reset_all_slots();
  s.read(0, his), s.read(1, Call(hers, "", true, 1800));
  while (s.engine.prefix_pool_bytes() > 0) assert(s.engine.evict_lru_slot());  // from his lane, then, and no copy of his prompt
  const auto as_it_was = s.engine.slot_snapshots()[0].idle_since;
  const auto start = s.read(2, Call(join(Toks(his.begin(), his.begin() + 280), page(60, 6)), "", true, 1800));
  assert(s.engine.slot_snapshots()[0].idle_since == as_it_was && s.engine.slot_pos(0) == 300);
  give_up_a_lane();
  give_up_a_lane();
  assert(there(his) && s.engine.slot_pos(0) == 300 && s.engine.slot_pos(1) == 0 && s.engine.slot_pos(2) == 0);
  std::printf("  another call %s his page\n", start.warm > 0 ? "began with a copy of" : "could not copy, and left alone,");

  // Of two copies of prompts on the card, the one with less time left goes first.
  for (const int32_t their_time : {1800, 0}) {
    s.engine.reset_all_slots();
    s.read(0, his), s.read(1, Call(hers, "", true, their_time));
    s.engine.reset_slot(0), s.engine.reset_slot(1);
    if (s.engine.prefix_pool_bytes() == 0) break;  // this build keeps none
    const size_t both = s.engine.prefix_pool_bytes();
    assert(s.engine.evict_lru_slot() && s.engine.prefix_pool_bytes() < both && s.engine.prefix_pool_bytes() > 0);
    // Asked for by a prompt that goes on: a copy has no row to spare for the very same one.
    const bool his_stayed = s.read(0, join(his, page(20, 4))).warm == 300;
    assert(his_stayed == (their_time > 0) && (s.read(1, join(hers, page(20, 4))).warm == 300) == (their_time == 0));
    if (their_time == 0) std::printf("  copies of prompts go in the same order\n");
  }

  s.engine.reset_all_slots();
  s.read(0, his), s.read(1, Call(hers, "", true, 1));
  assert(s.engine.evict_idle_slots() == 0);
  wait();
  assert(s.engine.evict_idle_slots() == 1 && there(his) && !there(hers));
  s.read(1, Call(hers, "", true, 1));
  s.read(1, hers);  // and this one asks for no less than the seat gives
  wait();
  assert(s.engine.evict_idle_slots() == 0 && there(hers));
  s.read(1, Call(hers, "", true, 1));
  if (s.engine.standby_idle_s() > 0) {
    while (s.engine.run_standby(0.0)) {}
    assert(s.engine.standby_stats().copies == 2 && there(hers));
    wait();
    (void)s.engine.run_standby(0.0);
    assert(s.engine.standby_stats().copies == 1 && there(his) && !there(hers));
  } else {
    wait();
    assert(s.engine.evict_idle_slots() == 1);
    (void)s.engine.run_standby(0.0);  // a copy of its prompt on the card goes as well
    assert(!there(hers) && s.read(1, hers).warm == 0 && there(his));
  }
  std::printf("[PASS] a page given less time goes when it is up, and before those with more\n");
}

// Copies of prompts on the card, where their callers gave them a time: it counts from the end of the answer, does not run
// out while the caller waits, and a new copy never takes the room of one with more time left.
void test_copies_of_prompts_keep_to_their_time(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  const Toks hers = page(300, 5);
  s.read(1, Call(hers, "", true, 60));
  if (s.engine.prefix_pool_bytes() == 0) {
    std::printf("[SKIP] this build keeps no copies of prompts\n");
    return;
  }
  const auto kept_after = [&](int32_t seconds) {
    s.engine.put_clock_forward_for_test(seconds);
    (void)s.engine.run_standby(0.0);
    return s.engine.prefix_pool_bytes() > 0;
  };
  s.engine.set_slot_in_use(1, true);
  assert(kept_after(100));  // the answer is still being written
  s.engine.set_slot_in_use(1, false);
  assert(kept_after(50));   // and has ended 50 seconds ago
  s.engine.reset_slot(1);
  s.engine.callers_wait_since(s.engine.clock_now());
  s.engine.freshen_page(Call(hers, "", true, 60), s.engine.clock_now());
  assert(kept_after(100));  // she waits for a lane
  s.engine.callers_wait_since(std::chrono::steady_clock::time_point::max());
  assert(!kept_after(0));

  for (const int32_t their_time : {1800, 0}) {
    s.engine.reset_all_slots();
    for (int32_t i = 0; i < 4; ++i) s.read(0, page(300, 30 + i));  // as many as there is room for
    for (int32_t i = 0; i < 6; ++i) s.read(1, Call(page(300, 40 + i), "", true, their_time));
    for (int32_t i = 0; i < 3; ++i) s.engine.reset_slot(i);
    assert((s.read(0, join(page(300, 30), page(20, 4))).warm == 300) == (their_time > 0));  // the oldest of the four
  }
  std::printf("[PASS] copies of prompts keep to their time\n");
}

// Nobody looks at every moment. Who came while her page still had time finds it, though it is looked at only later. Who
// came after that does not, though the page still lies there.
void test_a_page_is_kept_for_who_came_in_time(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  const Toks words = page(300, 5);
  const Call hers(words, "", true, 60);
  for (const bool parked : {false, true}) {
    if (parked && s.engine.standby_idle_s() == 0) continue;
    for (const int32_t came_after : {55, 65}) {
      s.engine.reset_all_slots();
      s.read(1, hers);
      while (parked && s.engine.run_standby(0.0)) {}
      assert(s.engine.standby_stats().copies == (parked ? 1 : 0));
      const auto came_at = s.engine.clock_now() + std::chrono::seconds(came_after);
      s.engine.callers_wait_since(s.engine.clock_now());  // somebody else has been waiting all the while
      s.engine.put_clock_forward_for_test(70);
      s.engine.freshen_page(hers, came_at);
      (void)s.engine.run_standby(), (void)s.engine.evict_idle_slots();
      const bool there = parked ? s.engine.standby_stats().copies == 1 : s.engine.slot_pos(1) == 300;
      s.engine.callers_wait_since(std::chrono::steady_clock::time_point::max());
      assert(there == (came_after < 60));
    }
  }
  // One who came in time still waits. Another with the same words comes long after: the page is not taken from the first.
  enum { kInItsLane, kParked, kParkedWhileSheWaits };
  for (const int where : {kInItsLane, kParked, kParkedWhileSheWaits}) {
    const bool parked = where != kInItsLane;
    if (parked && s.engine.standby_idle_s() == 0) continue;
    s.engine.reset_all_slots();
    s.read(1, hers);
    while (where == kParked && s.engine.run_standby(0.0)) {}
    s.engine.put_clock_forward_for_test(30);
    s.engine.callers_wait_since(s.engine.clock_now());
    s.engine.freshen_page(hers, s.engine.clock_now());
    while (where == kParkedWhileSheWaits && s.engine.run_standby(0.0)) {}
    s.engine.put_clock_forward_for_test(100);
    s.engine.freshen_page(hers, s.engine.clock_now());
    (void)s.engine.run_standby(), (void)s.engine.evict_idle_slots();
    assert(parked ? s.engine.standby_stats().copies == 1 : s.engine.slot_pos(1) == 300);
    s.engine.callers_wait_since(std::chrono::steady_clock::time_point::max());
  }
  std::printf("[PASS] a page is kept for who came in time, not for who came too late\n");
}

// The card runs short while a page is read: of two idle lanes the one with less time left gives way, though it is newer.
void test_a_short_card_takes_the_page_with_less_time() {
  using Call = MuseGlimmerEngine::Call;
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
  const auto note = std::filesystem::temp_directory_path() / ("muse-tiny-time-" + std::to_string(::getpid()));
  run_isolated([&] {
    Seat s(Shape{}, hsaco);
    s.read(0, page(60, 1));
    std::ofstream(note) << s.engine.slot_snapshots()[0].kv_resident_bytes;
  });
  size_t one = 0;
  std::ifstream(note) >> one;
  std::filesystem::remove(note);
  assert(one > 0);
  for (const int32_t their_time : {60, 0}) {
    run_isolated([&] {
      Seat s(Shape{.pool = 2 * one + one / 2, .idle_ttl_s = 104400}, hsaco);
      s.read(0, page(60, 1));
      s.read(1, Call(page(60, 2), "", true, their_time));
      s.read(2, page(60, 3));
      assert((s.engine.slot_pos(0) == 60) == (their_time > 0) && (s.engine.slot_pos(1) == 60) == (their_time == 0));
    });
  }
  std::printf("[PASS] a short card takes the page with less time left\n");
}

// However many come who asked for less time, and however new their pages are, the page of one who did not stays.
void test_a_crowd_with_less_time_pushes_nobody_out(Seat& s) {
  using Call = MuseGlimmerEngine::Call;
  if (s.engine.standby_idle_s() == 0) return;
  const Toks his = page(300, 3), on = join(his, page(20, 4));
  for (const int32_t their_time : {1800, 0}) {
    s.engine.reset_all_slots();
    s.read(0, his);
    while (s.engine.run_standby(0.0)) {}
    assert(s.engine.standby_prefix_len(on) == 300);
    const auto dropped = s.engine.standby_stats().dropped;
    for (int32_t i = 0; i < 40; ++i) {
      s.read(i % 3, Call(page(300, 20 + i), "", true, their_time));
      while (s.engine.run_standby(0.0)) {}
    }
    assert(s.engine.standby_stats().dropped > dropped);  // the room did run out
    assert((s.engine.standby_prefix_len(on) == 300) == (their_time > 0));
  }
  std::printf("[PASS] a crowd that asked for less time pushes nobody else out\n");
}

int main(int argc, char** argv) {
  test_a_step_runs_again_only_where_its_lanes_stand();
  test_dead_pages_are_taken_from_the_idle_lane_with_the_most();
  test_standby_keeps_to_its_room();
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if (defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL) || (defined(ANNUL_HAS_CATALYST_ZE) && ANNUL_HAS_CATALYST_ZE)
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] NO CARD WAS TESTED: ANNUL_MUSE_TEST_HSACO is not set\n");
    return 0;
  }
#elif !((defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
        (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA))
  // Given a card's module, a build that cannot use one has failed: an exit code of 0 was read as a pass.
  std::printf("%s NO CARD WAS TESTED: this build has no GPU backend\n", (hsaco && hsaco[0]) ? "[FAIL]" : "[SKIP]");
  return (hsaco && hsaco[0]) ? 1 : 0;
#endif
  const auto on_a_fresh_seat = [&](void (*test)(Seat&), const Shape& shape = {}) {
    on_its_own([&] {
      const auto s = std::make_unique<Seat>(shape, hsaco);
      test(*s);
    });
  };
  const auto rows_of_every_kind = [&] {
    for (const auto& shape : {Shape{.standby = true, .copies = 4}, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .standby = true, .copies = 4},
                              Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .trees = true, .standby = true, .blendq = "swa-f16,full-k=tq8", .copies = 4, .live_tail = true}}) {
      on_a_fresh_seat(test_no_page_ever_holds_a_row_that_is_not_its_own, shape);
    }
    on_a_fresh_seat(test_a_copy_leaves_out_what_a_longer_answer_wrote_over, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .copies = 4});
  };
  if (argc > 1 && std::string_view(argv[1]) == "--copies") {
    on_a_fresh_seat(test_a_copy_leaves_out_what_a_longer_answer_wrote_over, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .copies = 4});
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "--rows") {
    rows_of_every_kind();
    return 0;
  }
  on_a_fresh_seat(test_alone_nothing_changes);
  if (argc > 1 && std::string_view(argv[1]) == "--alone") return all_tests_ran();
  on_a_fresh_seat(test_a_page_steps_back_no_further_than_a_window);
  on_a_fresh_seat(test_an_older_window_is_kept_while_it_can_be_reached);
  on_a_fresh_seat(test_a_stranger_is_not_held_back);
  for (const bool standby : {false, true}) {
    on_a_fresh_seat(test_a_page_meets_only_its_owner, {.ring = 64, .standby = standby, .copies = 4});
    on_a_fresh_seat(test_a_call_that_keeps_nothing, {.ring = 64, .standby = standby, .copies = 4});
    on_a_fresh_seat(test_a_page_given_less_time, {.ring = 64, .standby = standby, .idle_ttl_s = 3600, .copies = 4});
  }
  on_a_fresh_seat(test_who_cannot_draft_keeps_every_token);
  on_a_fresh_seat(test_a_long_answer_in_company_keeps_the_page, kTight);
  on_a_fresh_seat(test_a_resuming_batch_brings_the_assistant_back, kServed);
  on_a_fresh_seat(test_short_turns_rebuild_the_window_between_them, kTight);
  on_a_fresh_seat(test_a_conversation_of_short_turns_drafts_again, kTight);
  on_a_fresh_seat(test_a_branch_waits_for_its_own_window, kTight);
  on_a_fresh_seat(test_a_clone_claims_only_what_was_copied);
  on_a_fresh_seat(test_a_partial_window_clone_keeps_df_from, kTight);
  on_its_own(test_a_read_cut_short_goes_on_from_there);
  on_its_own(test_a_rewound_lane_gives_its_pages_before_a_peer_loses_its_own);
  on_its_own(test_a_short_card_takes_the_page_with_less_time);
  for (const bool standby : {false, true}) on_a_fresh_seat(test_a_page_is_kept_for_who_came_in_time, {.ring = 64, .standby = standby, .idle_ttl_s = 3600});
  on_a_fresh_seat(test_copies_of_prompts_keep_to_their_time, {.ring = 64, .idle_ttl_s = 104400, .copies = 4});
  on_a_fresh_seat(test_a_page_back_from_standby_is_the_page_that_left, Shape{.standby = true});
  on_a_fresh_seat(test_a_page_back_from_standby_is_the_page_that_left, Shape{.trees = true, .standby = true});
  on_a_fresh_seat(test_a_page_back_from_standby_is_the_page_that_left, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .standby = true});
  on_a_fresh_seat(test_a_page_back_from_standby_is_the_page_that_left, Shape{.trees = true, .ctx = 32000, .standby = true});
  for (const char* blendq : {"swa-f16,full-k=tq8", "balanced"}) {  // keys and values of unlike width, and two pools
    on_a_fresh_seat(test_a_page_back_from_standby_is_the_page_that_left,
                    Shape{.trees = true, .ctx = 32000, .standby = true, .blendq = blendq});
  }
  for (const auto& shape : {Shape{.standby = true}, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .standby = true},
                            Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .trees = true, .standby = true, .blendq = "swa-f16,full-k=tq8", .live_tail = true}}) {
    on_a_fresh_seat(test_a_turn_steps_back_to_where_its_prompt_ended, shape);
  }
  rows_of_every_kind();
  on_its_own(test_a_short_pool_moves_pages_out_before_it_loses_any);
  on_a_fresh_seat(test_standby_copies_come_and_go, Shape{.standby = true, .standby_mib = 1});
  on_a_fresh_seat(test_a_crowd_with_less_time_pushes_nobody_out, Shape{.standby = true, .standby_mib = 1, .idle_ttl_s = 104400});
  on_a_fresh_seat(test_standby_copies_age_out, Shape{.standby = true, .standby_mib = 1, .idle_ttl_s = 2});
  on_a_fresh_seat(test_a_strangers_page_never_replaces_her_copy, kLongRings);
  on_a_fresh_seat(test_a_copy_that_is_all_she_has_waits_its_turn, Shape{.standby = true, .standby_mib = 1});
  on_a_fresh_seat(test_a_mark_does_not_cost_the_page_of_one_who_waits, Shape{.target_window = 96, .assistant_window = 96, .ring = 160, .standby = true, .standby_mib = 1});
  on_a_fresh_seat(test_a_mark_takes_a_spare_copy_first, Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .standby = true, .standby_mib = 2});
  on_a_fresh_seat(test_a_shared_opening_does_not_cost_her_page, kLongRings);
  on_a_fresh_seat(test_marks_and_copies_share_one_budget, Shape{.target_window = 96, .assistant_window = 96, .ring = 160, .standby = true, .standby_mib = 1});
  on_a_fresh_seat(test_marks_go_when_the_host_is_short_without_standby);
  on_a_fresh_seat(test_an_older_copy_outlives_a_move_that_fails, Shape{.standby = true});
  on_a_fresh_seat(test_rows_the_assistant_lost_never_count, kLongAssistant);
  for (const bool live_tail : {false, true}) {
    on_a_fresh_seat(test_an_opening_is_kept_for_the_next_caller,
                    Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .copies = 4, .live_tail = live_tail});
    on_a_fresh_seat(test_an_opening_is_kept_for_the_next_caller,
                    Shape{.target_window = 64, .assistant_window = 64, .ring = 96, .trees = true, .standby = true, .copies = 4, .live_tail = live_tail});
  }
  return all_tests_ran();
}
