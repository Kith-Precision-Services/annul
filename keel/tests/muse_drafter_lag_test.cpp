// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A warm Muse page whose assistant fell behind, as after a plain batch: the page is kept, no stale row drafts,
// and drafting returns once a whole window is rebuilt. Over a tiny target and a tiny DFlash-2 assistant.

#include "muse_tiny_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string_view>
#include <unistd.h>

using namespace kps::keel;
using namespace kps::keel::muse_test;

namespace {

constexpr int32_t kBatch = 32;
// Both windows 8 and both rings 40 tokens: a page can be cut back by 32.
struct Shape {
  int32_t target_window{8};
  int32_t assistant_window{8};
  int32_t ring{0};
  bool trees{false};  // as a seat serves: TQ4 pages and the token shortlist, which the draft trees need
  int32_t ctx{2048};
  size_t pool{0};     // the most bytes all pages together may hold
};
using Toks = std::vector<int32_t>;

std::filesystem::path write_tiny_assistant(int32_t window) {
  const auto dir = std::filesystem::temp_directory_path() / ("muse-tiny-assistant-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") <<
      R"({"hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4,)"
      R"("num_key_value_heads":1,"head_dim":128,"vocab_size":128,"rms_norm_eps":1e-5,"sliding_window":)"
      << window << R"(,)"
      R"("rope_parameters":{"rope_theta":500000.0},"dflash_config":{"block_size":16,"mask_token_id":5,)"
      R"("target_layer_ids":[1,3]}})";
  DetRng rng(7ull);
  std::vector<StTensor> t;
  t.push_back(make_bf16_rand("fc.weight", {128, 256}, rng, 0.05f));
  t.push_back(make_bf16_const("hidden_norm.weight", {128}, 1.0f));
  t.push_back(make_bf16_const("norm.weight", {128}, 1.0f));
  for (int l = 0; l < 2; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    t.push_back(make_bf16_const(p + "input_layernorm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "post_attention_layernorm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "self_attn.q_norm.weight", {128}, 1.0f));
    t.push_back(make_bf16_const(p + "self_attn.k_norm.weight", {128}, 1.0f));
    t.push_back(make_bf16_rand(p + "self_attn.q_proj.weight", {512, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.k_proj.weight", {128, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.v_proj.weight", {128, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "self_attn.o_proj.weight", {128, 512}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.gate_proj.weight", {256, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.up_proj.weight", {256, 128}, rng, 0.05f));
    t.push_back(make_bf16_rand(p + "mlp.down_proj.weight", {128, 256}, rng, 0.05f));
  }
  const auto blob = serialize_safetensors(t);
  std::ofstream(dir / "model.safetensors", std::ios::binary)
      .write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
  return dir;
}

struct Seat {
  MuseGlimmerEngine engine;
  std::string err;

  Seat(const Shape& shape, const char* hsaco) {
    MuseGlimmerArchConfig arch;
    std::vector<uint8_t> blob;
    build_synthetic_muse(arch, blob);
    arch.sliding_window = shape.target_window;
    MuseInitOptions o{};
    o.max_ctx = shape.ctx;
    o.kv_pool_bytes = shape.pool;
    o.swa_ring_cap = shape.ring;
    o.max_batch = kBatch;
    o.max_slots = 3;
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
  };
  Read read(int32_t slot, const Toks& prompt) {
    Read r;
    assert(engine.prefill_with_reuse(slot, prompt, r.next, r.warm, &r.logits, err));
    return r;
  }

  // On slot 2, from nothing: no page of its own, and none taken from another slot.
  Read afresh(const Toks& prompt) {
    Read r;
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

// The same next token, and logits as near as one page read in other steps gives.
void assert_same_mind(const Seat::Read& a, const Seat::Read& b) {
  assert(a.next == b.next && a.logits.size() == b.logits.size());
  float worst = 0.0f;
  for (size_t i = 0; i < a.logits.size(); ++i) worst = std::max(worst, std::fabs(a.logits[i] - b.logits[i]));
  assert(worst < 6e-2f);
}

// Tree, batch and single-row decoding round differently, so two of them may part, and only where two words tie.
void assert_parts_only_at_a_tie(Seat& s, Toks page, const Toks& a, const Toks& b) {
  const auto [x, y] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
  if (x == a.end() || y == b.end()) return;
  page.insert(page.end(), a.begin(), x);
  const auto there = s.afresh(page).logits;
  assert(std::fabs(there[static_cast<size_t>(*x)] - there[static_cast<size_t>(*y)]) < 6e-2f);
}

void test_a_long_answer_in_company_keeps_the_page(Seat& s) {
  Toks turn;
  const auto next_turn = [&] {
    for (int32_t slot : {0, 1}) s.engine.reset_slot(slot);
    const Toks asked = page(60, 1);
    s.read(1, page(20, 3));
    const Toks said = s.write_in_company(s.read(0, asked).next, 40);  // past what the ring can be cut back by
    assert(!s.engine.slot_dflash2_synced(0));
    turn = join(join(asked, said), page(3, 5));
    return s.read(0, turn);
  };
  const auto warm = next_turn();
  assert(warm.warm == 100);                  // the target's whole page
  assert_same_mind(warm, s.afresh(turn));
  assert(!s.engine.slot_dflash2_synced(0));  // its assistant has 3 rows of 8
  assert(s.refuses_to_draft(0, warm.next));
  std::printf("[PASS] a long answer written in company keeps the page, and its assistant waits\n");

  // Five more rows make a whole window. From there the drafts say what the target says alone, over the same page:
  // one read afresh is rounded otherwise, and can part from it at a tie.
  Toks plain = s.write_alone(0, warm.next, 5 + 13);
  plain.erase(plain.begin(), plain.begin() + 5);
  int32_t at = 0;
  s.write_alone(0, next_turn().next, 4, &at);
  assert(s.refuses_to_draft(0, at));  // 7 rows of 8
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
  assert(drafted == plain);
  std::printf("[PASS] with a whole window rebuilt it drafts again, and says what the target says\n");
}

// Ring 512, the target's window 256: an answer past 256 tokens cannot be cut back over.
constexpr Shape kServed{256, 8, 512, true};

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
    const auto lagging = s.read(0, pages[0]);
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
  for (size_t b = 0; b < 2; ++b) assert_parts_only_at_a_tie(s, pages[b], drafted[b], plain[b]);
  std::printf("[PASS] a resuming batch feeds both assistants, and the late one rejoins on a whole window\n");
}

void test_a_short_answer_in_company_is_cut_back_to_the_assistant(Seat& s) {
  const Toks asked = page(60, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 10);
  const Toks turn = join(join(asked, said), page(3, 5));
  const auto r = s.read(0, turn);
  assert(r.warm == 60);
  assert(s.engine.slot_dflash2_synced(0));
  assert_same_mind(r, s.afresh(turn));
  std::printf("[PASS] a short answer in company is read again, and the assistant is whole\n");
}

void test_short_turns_rebuild_the_window_between_them(Seat& s) {
  const Toks asked = page(60, 1);
  s.read(1, page(20, 3));
  Toks all = join(asked, s.write_in_company(s.read(0, asked).next, 40));
  // Three turns, each adding three rows. No turn alone makes a window of 8; the three together do.
  for (int turn = 1; turn <= 3; ++turn) {
    all = join(all, page(3, 5 + turn));
    const auto r = s.read(0, all);
    assert(r.warm == static_cast<int32_t>(all.size()) - 3);
    assert(s.engine.slot_dflash2_synced(0) == (turn == 3));
    assert_same_mind(r, s.afresh(all));
  }
  // The same turn sent again steps back one row and is still whole; a branch before the rows began is not.
  assert(s.read(0, all).warm == static_cast<int32_t>(all.size()) - 1 && s.engine.slot_dflash2_synced(0));
  s.read(0, join(Toks(all.begin(), all.begin() + 98), page(9, 8)));
  assert(s.engine.slot_dflash2_synced(0));  // 9 new rows: a whole window of their own
  s.read(0, join(Toks(all.begin(), all.begin() + 90), page(4, 9)));
  assert(!s.engine.slot_dflash2_synced(0));
  std::printf("[PASS] short turns rebuild the assistant's window between them\n");
}

void test_a_conversation_of_short_turns_drafts_again(Seat& s) {
  // One long answer in company, then eight short turns. The page is kept whole at every one; drafting returns once their
  // words make a window, and stays.
  Toks all = page(100, 1);
  s.read(1, page(20, 3));
  all = join(all, s.write_in_company(s.read(0, all).next, 40));
  for (int turn = 1; turn <= 8; ++turn) {
    all = join(all, page(3, 5 + turn));
    const auto r = s.read(0, all);
    assert(r.warm == static_cast<int32_t>(all.size()) - 3);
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
  // The assistant restarted at 100 and was fed on to 120; a turn that branches at 104 has 4 of its rows.
  const Toks asked = page(60, 1);
  s.read(1, page(20, 3));
  const Toks said = s.write_in_company(s.read(0, asked).next, 40);
  const Toks kept = join(join(asked, said), page(20, 5));
  assert(s.read(0, kept).warm == 100);
  assert(s.engine.slot_dflash2_synced(0));
  const Toks branch = join(Toks(kept.begin(), kept.begin() + 104), page(2, 6));
  const auto r = s.read(0, branch);
  assert(r.warm == 104);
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

  // Cloned from a page whose assistant fell behind, it waits for a window as that page would.
  const Toks said = s.write_in_company(s.read(0, asked).next, 40);
  const Toks turn = join(join(asked, said), page(3, 5));
  const auto want = s.afresh(turn);
  s.engine.reset_slot(2);
  const auto late = s.read(2, turn);
  assert(late.warm == 100 && !s.engine.slot_dflash2_synced(2));
  assert_same_mind(late, want);
  s.write_alone(2, late.next, 5);
  assert(s.engine.slot_dflash2_synced(2));

  // Cloned from a donor part-way through rebuilding its window (3 of 8 rows from 100):
  // slot 2 keeps the donor's df_from=100, so 6 rows from 100 is not yet synced until 8 rows are read.
  const auto partial = s.read(0, turn);
  assert(partial.warm == 100 && !s.engine.slot_dflash2_synced(0));
  const Toks turn2 = join(turn, page(3, 6));
  const auto want2 = s.afresh(turn2);
  s.engine.reset_slot(2);
  const auto cloned_partial = s.read(2, turn2);
  assert(cloned_partial.warm == 103 && !s.engine.slot_dflash2_synced(2));
  assert_same_mind(cloned_partial, want2);
  const Toks one = s.write_alone(2, cloned_partial.next, 1);
  assert(!s.engine.slot_dflash2_synced(2));  // 7 rows from 100
  s.write_alone(2, one.back(), 1);
  assert(s.engine.slot_dflash2_synced(2));   // 8 rows from 100
  std::printf("[PASS] a cloned page claims only the rows that were copied\n");
}

// The assistant's window is the longer one here, so its ring can lose rows the target's still holds.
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

int main(int argc, char** argv) {
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#elif !((defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
        (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA))
  std::printf("[SKIP] the assistant needs a GPU backend\n");
  return 0;
#endif
  const auto on_a_fresh_seat = [&](void (*test)(Seat&), const Shape& shape = {}) {
    run_isolated([&] {
      Seat s(shape, hsaco);
      test(s);
    });
  };
  on_a_fresh_seat(test_alone_nothing_changes);
  if (argc > 1 && std::string_view(argv[1]) == "--alone") return 0;
  on_a_fresh_seat(test_a_short_answer_in_company_is_cut_back_to_the_assistant);
  on_a_fresh_seat(test_a_long_answer_in_company_keeps_the_page);
  on_a_fresh_seat(test_a_resuming_batch_brings_the_assistant_back, kServed);
  on_a_fresh_seat(test_short_turns_rebuild_the_window_between_them);
  on_a_fresh_seat(test_a_conversation_of_short_turns_drafts_again);
  on_a_fresh_seat(test_a_branch_waits_for_its_own_window);
  on_a_fresh_seat(test_a_clone_claims_only_what_was_copied);
  test_a_read_cut_short_goes_on_from_there();
  on_a_fresh_seat(test_rows_the_assistant_lost_never_count, kLongAssistant);
  return 0;
}
