// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Rehearses the pipeline coordinator without GPUs: the engine's real ring, ring reads and chained step
// drive real worker processes that stand in for the cards. Every stand-in checks that
//   - rows on an edge belong to the step it was told to run,
//   - each prompt token is read exactly once and in order on every stage,
//   - no tree arrives before the KV compaction of the tree before it,
//   - every row a page can show was written for the talk that sits on it now, never for the one before,
// and the test checks that every caller's words come out as one unbroken sequence.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#define private public  // the rehearsal sets up the coordinator's state by hand
#include "kps/keel/muse_glimmer_engine.hpp"
#undef private

#undef NDEBUG
#include <cassert>

using namespace kps::keel;
using namespace kps::keel::muse_pp;
using Engine = MuseGlimmerEngine;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int32_t kDim = 8, kSlots = 64, kWordsPerSlot = 1000000;

// Shared with the stand-ins through fork(): what each one costs, and what goes wrong.
struct Costs {
  double scale = 0.0;       // 0 = random tiny delays; otherwise measured milliseconds times this
  int32_t fail_token = -1;  // a stage-2 forward that carries this prompt token fails
};

double jitter(std::mt19937& rng) { return static_cast<double>(rng() % 200u) * 1e-3; }

void spend(const Costs& k, std::mt19937& rng, double ms) {
  const double d = k.scale > 0.0 ? ms * k.scale : jitter(rng);
  std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(d));
}

[[noreturn]] void stand_in(const std::string& shm, int32_t si, Costs k) {
  PpIpcWorker w;
  std::string err;
  if (!w.open(shm, si, err)) ::_exit(2);
  auto* c = w.ctrl();
  auto* h = w.header();
  const int32_t last = h->n_stages - 1;
  std::mt19937 rng(static_cast<uint32_t>(1000 + si));
  std::vector<int32_t> pos(kSlots, 0);
  // What stands in each page. A reset or a rewind moves only the mark, as on a card: the old rows stay behind it.
  std::vector<std::vector<int32_t>> rows(kSlots);
  const auto write = [&](int32_t sid, int32_t at, const int32_t* words, int32_t n) {
    auto& pg = rows[static_cast<size_t>(sid)];
    if (static_cast<int32_t>(pg.size()) < at + n) pg.resize(static_cast<size_t>(at + n), -1);
    std::copy_n(words, n, pg.begin() + at);
  };
  // `next` is the word that follows the page: a page shows one talk, whole and in order, or it shows somebody else's row.
  const auto page_is_his = [&](int32_t sid, int32_t next) {
    const auto& pg = rows[static_cast<size_t>(sid)];
    const int32_t p = pos[static_cast<size_t>(sid)];
    for (int32_t i = 0; i < p; ++i) {
      if (pg[static_cast<size_t>(i)] != next - p + i) return false;
    }
    return true;
  };
  struct Tree { std::vector<PpTreeBatchReqWire> reqs; int32_t V = 0; };
  std::array<Tree, kMaxPpTreeCohorts> trees;
  const auto alive = [&]() noexcept { return w.coord_alive(); };
  // Rows that travel while the card computes: they reach the edge some time after the visit has ended, and what was
  // fetched ahead must be exactly what comes next.
  std::array<std::thread, kPpEdgeBufs> on_the_way;
  std::array<uint32_t, kPpEdgeBufs> fetched{}, fetched_rows{};
  std::memset(c->meta.df_synced_mask, 0xFF, sizeof(c->meta.df_synced_mask));
  c->meta.dflash2_gpu_tree_ready = 1;
  w.mark_ready(true);
  while (true) {
    uint32_t seq = 0u;
    if (!w.wait_cmd(seq)) ::_exit(0);
    const auto op = static_cast<PpIpcOpcode>(c->opcode);
    uint8_t* base = w.slice_base();
    const auto* toks = reinterpret_cast<const int32_t*>(base + c->tokens_off);
    std::string bad;
    if (op == PpIpcOpcode::Shutdown) {
      for (auto& t : on_the_way) if (t.joinable()) t.join();
      w.finish_cmd(seq, true);
      ::_exit(0);
    } else if (op == PpIpcOpcode::ReadEmbed || op == PpIpcOpcode::KvTreeCompact64) {
      if (op == PpIpcOpcode::KvTreeCompact64) {
        const auto* cp = reinterpret_cast<const PpTreeCompactPayload*>(base + c->tree_compact_off);
        for (int32_t b = 0; b < cp->n_streams; ++b) {
          auto& p = pos[static_cast<size_t>(cp->slot_ids[b])];
          if (p != cp->base_pos[b]) bad = "compaction out of order";
          p = cp->base_pos[b] + cp->keeps[b];  // the kept words of a tree stand first in it here
        }
        spend(k, rng, 0.4);
      }
      if (op == PpIpcOpcode::ReadEmbed || (c->flags & pp_flag::kPiggybackReadEmbed) != 0u) {
        auto* out = reinterpret_cast<float*>(base + c->embed_f32_off);
        for (uint32_t i = 0; i < c->n_tokens; ++i) {
          for (int32_t d = 0; d < h->dim; ++d) out[i * static_cast<uint32_t>(h->dim) + static_cast<uint32_t>(d)] = static_cast<float>(toks[i]);
        }
      }
    } else if (op == PpIpcOpcode::ResetSlot) {
      pos[static_cast<size_t>(c->slot_id)] = 0;
    } else if (op == PpIpcOpcode::RewindSlot) {
      pos[static_cast<size_t>(c->slot_id)] -= c->int_arg0;
    } else if (op == PpIpcOpcode::DFlash2TreeDraft) {
      auto& t = trees[static_cast<size_t>(c->tree_cohort_idx)];
      const auto* rq = reinterpret_cast<const PpTreeBatchReqWire*>(base + c->tree_reqs_off);
      const auto* emb = reinterpret_cast<const float*>(base + c->draft_emb_off);
      t.reqs.assign(rq, rq + c->n_tree_reqs);
      t.V = kMaxPpTreeNodes;
      auto* meta = reinterpret_cast<int32_t*>(base + c->tree_meta_off);
      auto* out = reinterpret_cast<int32_t*>(base + c->tokens_off);
      for (size_t b = 0; b < t.reqs.size(); ++b) {
        t.V = std::min(t.V, t.reqs[b].max_nodes);
        meta[b] = pos[static_cast<size_t>(t.reqs[b].slot_id)];
        if (emb[b * static_cast<size_t>(h->dim)] != static_cast<float>(t.reqs[b].anchor_tok)) bad = "draft got another word's embedding";
      }
      const int32_t C = static_cast<int32_t>(t.reqs.size());
      for (int32_t r = 0; r < C * t.V; ++r) out[r] = t.reqs[static_cast<size_t>(r / t.V)].anchor_tok;
      c->meta.tree_n_streams = C;
      c->meta.tree_per_stream_rows = t.V;
      c->meta.tree_total_rows = C * t.V;
      c->meta.tree_max_seq = 1;
      c->meta.tree_n_splits = 1;
      spend(k, rng, C * t.V > 16 ? 12.5 : 10.0);
    } else if (op == PpIpcOpcode::RunForward) {
      const bool tree = static_cast<Engine::ForwardMode>(c->mode) == Engine::ForwardMode::TreeVerify;
      const bool chained = (c->flags & pp_flag::kChainedStep) != 0u;
      const int32_t n = static_cast<int32_t>(c->n_tokens);
      const int buf = c->int_arg2;
      // The whole edge carries one stamp: which step, how many rows, first and last word.
      // The last stage keeps a tree's words from when it drafted them; they are not sent to it again.
      const auto& mine = trees[static_cast<size_t>(c->tree_cohort_idx)].reqs;
      const bool own = tree && si == last;
      const std::array<float, 4> stamp{tree ? 1.0f : 2.0f, static_cast<float>(n),
                                       static_cast<float>(own ? mine.front().anchor_tok : toks[0]),
                                       static_cast<float>(own ? mine.back().anchor_tok : toks[n - 1])};
      if (c->in_edge_seq == 0u) fetched.fill(0u);  // a ring broke off, and an ordinary read follows: what was fetched will not come
      // A tree may come between, but the next visit through a buffer is the one that was fetched into it.
      auto& ahead = fetched[static_cast<size_t>(buf)];
      if (ahead != 0u && c->in_edge_seq != 0u && (ahead != c->in_edge_seq || fetched_rows[static_cast<size_t>(buf)] != c->n_tokens)) bad = "fetched the rows of another visit";
      ahead = 0u;
      if (c->prefetch_in_edge_seq != 0u) fetched[c->prefetch_in_buf] = c->prefetch_in_edge_seq, fetched_rows[c->prefetch_in_buf] = c->prefetch_in_rows;
      if (!chained && si > 0 && c->in_edge_seq != 0u) {
        auto& ready = h->edge_ready_seq[si - 1][buf];
        while (ready.load(std::memory_order_acquire) != c->in_edge_seq && h->edge_cancel_from_seq.load(std::memory_order_acquire) > c->in_edge_seq && alive()) std::this_thread::yield();
        if (ready.load(std::memory_order_acquire) != c->in_edge_seq) bad = "canceled";
      }
      if (si > 0) {
        if (chained && !PpChain::wait_rows(*h, si - 1, buf, c->in_edge_seq, static_cast<uint32_t>(n), alive)) bad = "canceled";
        const auto* in = reinterpret_cast<const float*>(w.edge_h(si - 1, buf));
        if (bad.empty() && !std::equal(stamp.begin(), stamp.end(), in)) bad = "rows from another step";
      }
      if (!tree) {
        auto& p = pos[static_cast<size_t>(c->slot_id)];
        for (int32_t i = 0; i < n && bad.empty(); ++i) {
          if (toks[i] % kWordsPerSlot != p + i) bad = "prompt read out of order or twice";
          if (si == 2 && toks[i] == k.fail_token) bad = "stand-in failure";
        }
        if (bad.empty() && !page_is_his(c->slot_id, toks[0])) bad = "a read could see a row that is not its own";
        write(c->slot_id, p, toks, n);
        p += n;
        const bool wants_taps = (c->flags & pp_flag::kDiscardTaps) == 0u;
        spend(k, rng, si == last ? 2.2 + (wants_taps ? 0.17 * n : 0.0) + (c->int_arg0 > 0 ? 3.0 : 0.0)
                                 : (n > 32 ? 11.8 + 0.305 * (n - 32) : (n > 16 ? 11.8 : 9.0)) * (si == 3 ? 1.25 : 1.0));
        if (si == last && c->int_arg0 > 0) {
          reinterpret_cast<int32_t*>(base + c->argmax_off)[0] = toks[n - 1] + 1;
          c->meta.n_out_argmax = 1u;
        }
      } else if (si < last) {
        const auto* meta = reinterpret_cast<const int32_t*>(base + c->tree_meta_off);
        const int32_t C = c->meta.tree_n_streams, V = c->meta.tree_per_stream_rows;
        const auto* bs = reinterpret_cast<const int32_t*>(base + c->batch_slots_off);
        for (int32_t b = 0; b < C && bad.empty(); ++b) {
          const int32_t sid = (C == 1) ? c->slot_id : bs[b * V];
          if (meta[b] != pos[static_cast<size_t>(sid)]) bad = "tree arrived before its compaction";
          else if (!page_is_his(sid, toks[b * V])) bad = "a tree could see a row that is not its own";
          std::vector<int32_t> mine_now(static_cast<size_t>(V));
          std::iota(mine_now.begin(), mine_now.end(), toks[b * V]);
          write(sid, pos[static_cast<size_t>(sid)], mine_now.data(), V);
        }
        spend(k, rng, (n > 16 ? 11.8 : 9.0) * (si == 3 ? 1.25 : 1.0));
      } else {
        auto& t = trees[static_cast<size_t>(c->tree_cohort_idx)];
        auto* sums = reinterpret_cast<muse_tree::MuseTreeVerifySummary*>(base + c->tree_summaries_off);
        PpTreeCompactPayload cp{};
        cp.n_streams = static_cast<int32_t>(t.reqs.size());
        cp.per_stream_rows = t.V;
        for (size_t b = 0; b < t.reqs.size(); ++b) {
          const auto& r = t.reqs[b];
          // The words are a fixed sequence, so any loss, repeat or swap shows. How many land varies.
          const int32_t keep = std::min<int32_t>({1 + static_cast<int32_t>((static_cast<uint32_t>(r.anchor_tok) * 2654435761u) >> 29), t.V, r.max_accept});
          muse_tree::MuseTreeVerifySummary s{};
          s.keep_count = keep;
          s.n_accepted = keep - 1;
          s.n_sampled = keep;
          for (int32_t i = 0; i < keep; ++i) s.emitted_tokens[i] = r.anchor_tok + 1 + i;
          sums[b] = s;
          cp.slot_ids[b] = r.slot_id;
          cp.base_pos[b] = pos[static_cast<size_t>(r.slot_id)];
          cp.keeps[b] = keep;
          if (!page_is_his(r.slot_id, r.anchor_tok)) bad = "the check could see a row that is not its own";
          std::vector<int32_t> mine_now(static_cast<size_t>(t.V));
          std::iota(mine_now.begin(), mine_now.end(), r.anchor_tok);
          write(r.slot_id, pos[static_cast<size_t>(r.slot_id)], mine_now.data(), t.V);
          pos[static_cast<size_t>(r.slot_id)] += keep;
        }
        std::memcpy(base + c->tree_compact_off, &cp, sizeof(cp));
        spend(k, rng, n > 16 ? 12.7 : 8.2);
      }
      if (si < last && bad.empty() && (c->flags & pp_flag::kAsyncPpPrefillOut) != 0u) {
        if (on_the_way[static_cast<size_t>(buf)].joinable()) on_the_way[static_cast<size_t>(buf)].join();
        on_the_way[static_cast<size_t>(buf)] = std::thread([&w, h, stamp, si, buf, seq = c->out_edge_seq, late = rng() % 300u] {
          std::this_thread::sleep_for(std::chrono::microseconds(late));
          std::copy(stamp.begin(), stamp.end(), reinterpret_cast<float*>(w.edge_h(si, buf)));
          h->edge_ready_seq[si][buf].store(seq, std::memory_order_release);
        });
      } else if (si < last && bad.empty()) {
        std::copy(stamp.begin(), stamp.end(), reinterpret_cast<float*>(w.edge_h(si, buf)));
        if (chained) PpChain::publish_rows(*h, si, buf, c->out_edge_seq, static_cast<uint32_t>(n));
      }
      if (chained && !bad.empty()) PpChain::cancel(*h);
    }
    w.finish_cmd(seq, bad.empty(), bad);
  }
}

struct Rig {
  Engine e;
  std::string err;
  std::vector<std::vector<int32_t>> said{std::vector<std::vector<int32_t>>(kSlots)};
  std::vector<std::vector<int32_t>> prompt{std::vector<std::vector<int32_t>>(kSlots)};
  std::vector<Engine::ChunkedPrefillState> st{std::vector<Engine::ChunkedPrefillState>(kSlots)};
  std::vector<int32_t> talk{std::vector<int32_t>(kSlots)};  // whose words a page holds: they start at talk * kWordsPerSlot

  Rig(int32_t n_stages, Costs k) {
    e.opts_.max_batch = 256;
    e.opts_.max_slots = kSlots;
    e.opts_.max_ctx = 1 << 20;
    e.opts_.elastic_kv = true;
    e.arch_.dim = kDim;
    e.arch_.vocab_size = 64;
    e.slots_.resize(kSlots);
    e.pp_df_cfg_.loaded = true;
    e.pp_df_cfg_.block_size = 16;
    e.pp_df_cfg_.mask_token_id = 5;
    e.pp_slot_df_synced_.assign(kSlots, 1u);
    e.pp_slot_df_ctx_pos_.assign(kSlots, 0);
    std::vector<std::string> dev;
    std::vector<int32_t> layers(static_cast<size_t>(n_stages), 52 / n_stages);
    layers.back() += 52 - (52 / n_stages) * n_stages;
    for (int32_t i = 0; i < n_stages; ++i) dev.push_back("0" + std::to_string(i + 1) + ":00.0");
    assert(build_pp_stage_specs(dev, layers, 52, {}, false, e.pp_specs_, err));
    e.pp_ipc_ = std::make_unique<PpIpcCoordinator>();
    assert(e.pp_ipc_->init_shm(e.pp_specs_, kDim, 256, 64, 64, kSlots, 64, 128, err, sizeof(Engine::GraphMetaHost),
                               sizeof(muse_tree::MuseTreeVerifySampling), sizeof(muse_tree::MuseTreeVerifySummary)));
    const std::string shm = e.pp_ipc_->shm_name();
    for (int32_t si = 0; si < n_stages; ++si) {
      const pid_t pid = ::fork();
      assert(pid >= 0);
      if (pid == 0) stand_in(shm, si, k);
      e.pp_ipc_->adopt_worker_pid(si, pid);
    }
    assert(e.pp_ipc_->wait_all_ready(10000u, err));
    e.pp_worker_meta_.clear();
    for (int32_t si = 0; si < n_stages; ++si) e.pp_worker_meta_.push_back(e.pp_ipc_->ctrl(si)->meta);
    std::iota(talk.begin(), talk.end(), 0);
  }
  int32_t first_word(int32_t sid) const { return talk[static_cast<size_t>(sid)] * kWordsPerSlot; }

  // Opens a prompt of `n` words for `sid`.
  void open(int32_t sid, int32_t n) {
    auto& p = prompt[static_cast<size_t>(sid)];
    p.resize(static_cast<size_t>(n));
    std::iota(p.begin(), p.end(), first_word(sid));
    st[static_cast<size_t>(sid)] = {sid, 0, 0, n, std::max(0, n - 512), true};
  }
  void read_alone(int32_t sid) {
    auto& s = st[static_cast<size_t>(sid)];
    int32_t tok = 0;
    bool done = false;
    while (!done) {
      const auto new_words = std::span<const int32_t>(prompt[static_cast<size_t>(sid)]).subspan(static_cast<size_t>(s.cached_tokens));
      if (!e.step_prefill_chunk_pp(s, new_words, std::min(2048, s.total_new - s.off), tok, nullptr, done, nullptr, err, 256)) {
        std::fprintf(stderr, "read_alone: %s\n", err.c_str());
        assert(false);
      }
    }
    said[static_cast<size_t>(sid)].push_back(tok);
  }
  Engine::DFlash2TreeBatchReq req(int32_t sid, int32_t left) const {
    Engine::DFlash2TreeBatchReq r{};
    r.slot_id = sid;
    r.anchor_tok = said[static_cast<size_t>(sid)].back();
    r.max_nodes = 16;
    r.max_accept = std::min(left, 16);
    return r;
  }
  // Every word this slot said continues its prompt without a gap, a repeat or somebody else's word.
  void check_words(int32_t sid) const {
    const auto& p = prompt[static_cast<size_t>(sid)];
    int32_t want = first_word(sid) + static_cast<int32_t>(p.size());
    for (const int32_t t : said[static_cast<size_t>(sid)]) {
      if (t != want++) {
        std::fprintf(stderr, "slot %d said %d, expected %d\n", sid, t, want - 1);
        assert(false);
      }
    }
  }
};

// Writers write `words` each while `readers` read; a reader that is through writes from the next ring on. `stop_after`
// ends the ring early (as a new request does); the loop then goes round again, as the scheduler does.
struct Outcome { int32_t rings = 0, read_through = 0, cut_reads = 0; };
Outcome turn(Rig& g, const std::vector<int32_t>& writers, const std::vector<int32_t>& readers, int32_t words,
             int32_t stop_after, int32_t cancel_sid = -1, bool expect_fail = false) {
  Outcome o;
  std::vector<int32_t> active = writers, reading = readers;
  std::map<int32_t, size_t> goal;
  for (const int32_t s : writers) goal[s] = g.said[static_cast<size_t>(s)].size() + static_cast<size_t>(words);
  const auto left = [&](int32_t s) { return static_cast<int32_t>(goal[s] - g.said[static_cast<size_t>(s)].size()); };
  while (!active.empty()) {
    ++o.rings;
    assert(o.rings < 4000);
    std::vector<Engine::DFlash2TreeBatchReq> reqs;
    for (const int32_t s : active) reqs.push_back(g.req(s, left(s)));
    std::vector<Engine::PpRingRead> rides(reading.size());
    int32_t callbacks = 0;
    std::vector<int32_t> at_prompt;
    for (size_t i = 0; i < reading.size(); ++i) {
      const int32_t sid = reading[i];
      auto& s = g.st[static_cast<size_t>(sid)];
      assert(g.e.prepare_ring_read(s, g.prompt[static_cast<size_t>(sid)], static_cast<int32_t>(active.size()), 16, 64, rides[i], g.err));
      if (sid == cancel_sid) rides[i].wanted = [n = 0]() mutable { return ++n <= 3; };
      rides[i].on_read = [&, sid, i](std::string& err) {
        int32_t tok = 0;
        bool done = false;
        if (!g.e.finish_ring_read(g.st[static_cast<size_t>(sid)], g.prompt[static_cast<size_t>(sid)], rides[i], tok, done, err)) return false;
        assert(done);
        g.said[static_cast<size_t>(sid)].push_back(tok);
        goal[sid] = 1u + static_cast<size_t>(words);
        active.push_back(sid);
        ++o.read_through;
        // The ring must end with this slot exactly at its prompt: that is where the snapshot is taken.
        at_prompt.push_back(sid);
        return true;
      };
    }
    const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                        std::vector<Engine::DFlash2TreeBatchReq>& next, bool& keep_going) {
      for (size_t b = 0; b < cur.size(); ++b) {
        const int32_t sid = cur[b].slot_id;
        auto& w = g.said[static_cast<size_t>(sid)];
        assert(cur[b].anchor_tok == w.back());
        w.insert(w.end(), outs[b].committed_tokens.begin(), outs[b].committed_tokens.end());
        if (left(sid) > 0) next.push_back(g.req(sid, left(sid)));
      }
      keep_going = !(stop_after > 0 && ++callbacks >= stop_after);
      return true;
    };
    int64_t toks = 0;
    muse_tree::MuseTreeVerifySampling sv{};
    const bool ok = g.e.run_pp_dflash2_cohort_ring(reqs, sv, 4096, 64, cb, toks, g.err, rides);
    if (expect_fail && !ok) return o;
    if (!ok) {
      std::fprintf(stderr, "ring failed: %s\n", g.err.c_str());
      assert(false);
    }
    for (const int32_t sid : at_prompt) {
      assert(g.e.slots_[static_cast<size_t>(sid)].pos == static_cast<int32_t>(g.prompt[static_cast<size_t>(sid)].size()));
      assert(g.e.slots_[static_cast<size_t>(sid)].cached_tokens == g.prompt[static_cast<size_t>(sid)]);
    }
    std::vector<int32_t> still;
    for (size_t i = 0; i < reading.size(); ++i) {
      const int32_t sid = reading[i];
      auto& s = g.st[static_cast<size_t>(sid)];
      if (s.off == s.total_new) continue;
      int32_t tok = 0;
      bool done = false;
      assert(g.e.finish_ring_read(s, g.prompt[static_cast<size_t>(sid)], rides[i], tok, done, g.err) && !done);
      ++o.cut_reads;
      still.push_back(sid);
    }
    reading = still;
    std::erase_if(active, [&](int32_t s) { return left(s) <= 0; });
  }
  for (const int32_t sid : reading) {
    if (sid != cancel_sid) g.read_alone(sid);  // no writers left: the ordinary path finishes from where the ring stopped
  }
  return o;
}

// Callers come and go while one ring runs, on fewer pages than there are callers: some come back to their own page with more
// words, some take a page another left, some are cancelled while they read or write, some reads cannot be booked. The ring
// rests for them and goes on for the others.
struct Guest { int32_t talk = 0, prompt = 0, words = 0, comes_at = 0, stops_short = 0; bool cancelled = false, bad_read = false, comes_back = false; };
struct GuestTally { int32_t rings = 0, rests = 0, served = 0, came_back = 0, cancelled = 0, failed = 0, most_groups = 0; };
GuestTally guests_come_and_go(Rig& g, std::mt19937& rng, int32_t pages, std::vector<Guest> line) {
  const auto pick = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
  GuestTally o;
  struct Seat { Guest who; bool taken = false, reads = false, writes = false; size_t goal = 0; int32_t order = 0; Engine::PpRingRead* ride = nullptr; bool landed = false, unbooked = false; };
  std::vector<Seat> seat(static_cast<size_t>(pages));
  std::deque<Guest> waiting(line.begin(), line.end());
  int32_t clock = 0, orders = 0, last_read = -1;
  std::vector<std::pair<int32_t, int32_t>> to_rewind;
  const auto left = [&](int32_t s) { return static_cast<int32_t>(seat[static_cast<size_t>(s)].goal) - static_cast<int32_t>(g.said[static_cast<size_t>(s)].size()); };
  const auto leave = [&](int32_t s) {
    g.check_words(s);
    ++o.served;
    seat[static_cast<size_t>(s)] = Seat{};
  };
  const auto drop = [&](int32_t s, int32_t& why) {
    ++why;
    seat[static_cast<size_t>(s)] = Seat{};
  };
  const auto here = [&] { return !waiting.empty() && waiting.front().comes_at <= clock; };
  const auto free_page = [&] {
    std::vector<int32_t> free;
    for (int32_t s = 0; s < pages; ++s) if (!seat[static_cast<size_t>(s)].taken) free.push_back(s);
    return free.empty() ? -1 : free[static_cast<size_t>(pick(0, static_cast<int32_t>(free.size()) - 1))];
  };
  // Seats who waits, first come first, and returns the pages that have something to read.
  const auto seat_them = [&] {
    std::vector<int32_t> fresh;
    while (here()) {
      const int32_t s = free_page();
      if (s < 0) break;
      const Guest who = waiting.front();
      waiting.pop_front();
      auto& t = seat[static_cast<size_t>(s)];
      const int32_t stands = g.e.slots_[static_cast<size_t>(s)].pos;
      t = Seat{who, true, true, false, 0, orders++};
      if (who.comes_back && stands > 0) {  // his page still holds the talk: only the new words are read
        g.prompt[static_cast<size_t>(s)].resize(static_cast<size_t>(stands + who.prompt));
        std::iota(g.prompt[static_cast<size_t>(s)].begin(), g.prompt[static_cast<size_t>(s)].end(), g.first_word(s));
        g.st[static_cast<size_t>(s)] = {s, stands, 0, who.prompt, std::max(0, who.prompt - 512), true};
        ++o.came_back;
      } else {
        g.e.reset_slot(s);
        g.talk[static_cast<size_t>(s)] = who.talk;
        g.open(s, who.prompt);
      }
      g.said[static_cast<size_t>(s)].clear();
      fresh.push_back(s);
    }
    return fresh;
  };
  const auto book = [&](int32_t s, Engine::PpRingRead& ride, std::string& err) {
    auto& t = seat[static_cast<size_t>(s)];
    int32_t tok = 0;
    bool done = false;
    if (!g.e.finish_ring_read(g.st[static_cast<size_t>(s)], g.prompt[static_cast<size_t>(s)], ride, tok, done, err)) return false;
    if (!done) return true;
    assert(t.order > last_read);  // first come, first read
    last_read = t.order;
    g.said[static_cast<size_t>(s)].push_back(tok);
    t.goal = 1u + static_cast<size_t>(t.who.words);
    t.landed = true;
    return true;
  };
  const auto some_left = [&] {
    return !waiting.empty() || std::any_of(seat.begin(), seat.end(), [](const Seat& t) { return t.taken; });
  };
  while (some_left()) {
    assert(++o.rings < 400);
    (void)seat_them();
    std::vector<int32_t> readers;
    std::vector<Engine::DFlash2TreeBatchReq> reqs;
    for (int32_t s = 0; s < pages; ++s) {
      auto& t = seat[static_cast<size_t>(s)];
      if (!t.taken) continue;
      if (t.writes) reqs.push_back(g.req(s, left(s)));
      else readers.push_back(s);
    }
    std::sort(readers.begin(), readers.end(), [&](int32_t a, int32_t b) { return seat[static_cast<size_t>(a)].order < seat[static_cast<size_t>(b)].order; });
    if (reqs.empty()) {  // nobody writes: the next one reads alone, as the scheduler lets him
      if (readers.empty()) { ++clock; continue; }
      const int32_t s = readers.front();
      auto& t = seat[static_cast<size_t>(s)];
      if (t.who.cancelled) { drop(s, o.cancelled); continue; }
      g.read_alone(s);
      last_read = std::max(last_read, t.order);
      t.goal = 1u + static_cast<size_t>(t.who.words);
      t.reads = false, t.writes = true;
      if (left(s) <= 0) leave(s);
      continue;
    }
    std::deque<Engine::PpRingRead> rides;
    bool landed = false;
    const auto board = [&](int32_t s) -> Engine::PpRingRead* {
      auto& ride = rides.emplace_back();
      assert(g.e.prepare_ring_read(g.st[static_cast<size_t>(s)], g.prompt[static_cast<size_t>(s)], static_cast<int32_t>(reqs.size()), 16, 64, ride, g.err));
      auto& t = seat[static_cast<size_t>(s)];
      t.ride = &ride;
      if (t.who.cancelled) ride.wanted = [n = 0]() mutable { return ++n <= 2; };
      ride.on_read = [&, s, r = &ride](std::string& err) {
        landed = true;
        auto& me = seat[static_cast<size_t>(s)];
        if (me.who.bad_read) return !(me.unbooked = true);
        return book(s, *r, err);
      };
      return &ride;
    };
    std::vector<Engine::PpRingRead> first(readers.size());
    for (size_t i = 0; i < readers.size(); ++i) {
      const int32_t s = readers[i];
      auto* p = board(s);
      first[i] = std::move(*p);
      seat[static_cast<size_t>(s)].ride = &first[i];
      first[i].on_read = [&, s, r = &first[i]](std::string& err) {
        landed = true;
        auto& me = seat[static_cast<size_t>(s)];
        if (me.who.bad_read) return !(me.unbooked = true);
        return book(s, *r, err);
      };
    }
    const auto settle = [&](std::vector<Engine::DFlash2TreeBatchReq>* writers) {
      for (const auto& [s, n] : to_rewind) assert(g.e.rewind_slot(s, n));
      to_rewind.clear();
      for (int32_t s = 0; s < pages; ++s) {
        auto& t = seat[static_cast<size_t>(s)];
        if (!t.taken || !t.reads) continue;
        if (t.unbooked) {
          g.e.reset_slot(s);
          drop(s, o.failed);
        } else if (t.landed) {
          assert(g.e.slots_[static_cast<size_t>(s)].pos == static_cast<int32_t>(g.prompt[static_cast<size_t>(s)].size()));
          t.reads = false, t.writes = true, t.ride = nullptr;
          if (left(s) <= 0) leave(s);
          else if (writers) writers->push_back(g.req(s, left(s)));
        } else if (t.who.cancelled && t.ride && t.ride->issued == t.ride->completed && t.ride->issued == 2u) {  // his ride allows two pieces, then it is over for good
          std::string err;
          assert(book(s, *t.ride, err));
          drop(s, o.cancelled);
        }
      }
    };
    Engine::PpRingGuests guests;
    guests.wants_rest = [&] { return landed || (here() && std::any_of(seat.begin(), seat.end(), [](const Seat& t) { return !t.taken; })); };
    guests.at_rest = [&](Engine::PpRingRest& out, std::string&) {
      ++o.rests;
      landed = false;
      settle(&out.writers);
      for (const int32_t s : seat_them()) out.reads.push_back(board(s));
      if (pick(0, 40) == 0) out.empty_the_ring = true;  // a full card, or pictures: the ring empties for that, and goes on after
      return true;
    };
    const auto cb = [&](size_t ci, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                        std::vector<Engine::DFlash2TreeBatchReq>& next, bool&) {
      ++clock;
      o.most_groups = std::max(o.most_groups, static_cast<int32_t>(ci) + 1);
      for (size_t b = 0; b < cur.size(); ++b) {
        const int32_t s = cur[b].slot_id;
        auto& t = seat[static_cast<size_t>(s)];
        auto& w = g.said[static_cast<size_t>(s)];
        assert(t.writes && cur[b].anchor_tok == w.back());
        const auto& got = outs[b].committed_tokens;
        // A caller may stop inside a tree: the rows past his last word go back at the next rest.
        const int32_t take = std::min<int32_t>(static_cast<int32_t>(got.size()), t.who.stops_short > 0 ? std::max(1, left(s) - t.who.stops_short) : static_cast<int32_t>(got.size()));
        w.insert(w.end(), got.begin(), got.begin() + take);
        const bool stops = take < static_cast<int32_t>(got.size());
        if (stops) to_rewind.emplace_back(s, static_cast<int32_t>(got.size()) - take);
        if (stops || left(s) <= 0) leave(s);
        else next.push_back(g.req(s, left(s)));
      }
      return true;
    };
    int64_t toks = 0;
    if (!g.e.run_pp_dflash2_cohort_ring(reqs, {}, 100000, 64, cb, toks, g.err, first, &guests)) {
      std::fprintf(stderr, "ring with guests failed: %s\n", g.err.c_str());
      std::_Exit(1);
    }
    settle(nullptr);
    for (int32_t s = 0; s < pages; ++s) {
      auto& t = seat[static_cast<size_t>(s)];
      if (!t.taken || !t.reads || !t.ride) continue;
      std::string err;
      assert(book(s, *t.ride, err));
      t.ride = nullptr;
      if (t.who.cancelled && !t.landed) drop(s, o.cancelled);
    }
  }
  return o;
}

void rehearse_guests(uint32_t seed) {
  std::mt19937 rng(seed * 7919u + 5u);
  const auto pick = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
  Rig g(pick(2, 8), Costs{});
  g.e.opts_.pp_ring_reads_per_tree = pick(1, 10);
  g.e.opts_.pp_ring_groups = pick(0, 1) ? kPpRingGroupsFit : 0;
  g.e.opts_.pp_ring_piece_rows = std::array{0, 128, 256}[static_cast<size_t>(pick(0, 2))];
  g.e.opts_.pp_ring_travel = pick(0, 1) != 0;
  g.e.opts_.pp_ring_read_share = pick(0, 1) * pick(16, 200);
  if (pick(0, 2) == 0) g.e.opts_.pp_ring_groups = 4;
  g.e.opts_.pp_ring_overtake = pick(0, 1) != 0;
  std::vector<Guest> line;
  int32_t at = 0;
  for (int32_t i = 0; i < 60; ++i) {
    Guest w{};
    w.talk = i + 1;
    w.prompt = pick(1, pick(0, 3) ? 200 : 1500);
    w.words = pick(1, 90);
    w.comes_at = (at += pick(0, 6));
    w.stops_short = pick(0, 2) ? 0 : pick(1, 3);
    w.cancelled = pick(0, 11) == 0;
    w.bad_read = !w.cancelled && pick(0, 14) == 0;
    w.comes_back = pick(0, 2) == 0;
    line.push_back(w);
  }
  const auto o = guests_come_and_go(g, rng, pick(2, 24), line);
  assert(o.served + o.cancelled + o.failed == 60);
  std::printf("  guests, seed %u: stages=%zu served=%d came back=%d cancelled=%d failed reads=%d in %d rings with %d rests\n", seed,
              g.e.pp_specs_.size(), o.served, o.came_back, o.cancelled, o.failed, o.rings, o.rests);
  std::fflush(stdout);
}

void rehearse(uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
  Rig g(pick(0, 1) ? 8 : 3, Costs{});
  g.e.opts_.pp_ring_reads_per_tree = pick(1, 10);
  g.e.opts_.pp_ring_travel = seed % 2u == 0u;
  g.e.opts_.pp_ring_read_order = static_cast<int32_t>(seed / 2u % 2u);
  Outcome all;
  for (int32_t t = 0; t < 6; ++t) {
    const int32_t nw = pick(1, 16), nr = pick(0, 5);
    std::vector<int32_t> writers, readers;
    for (int32_t s = 0; s < nw + nr; ++s) {
      g.said[static_cast<size_t>(s)].clear();
      g.e.reset_slot(s);
      g.open(s, s < nw ? pick(1, 300) : pick(1, 2048));
      (s < nw ? writers : readers).push_back(s);
      if (s < nw) g.read_alone(s);
    }
    const auto o = turn(g, writers, readers, pick(1, 60), pick(0, 1) ? pick(1, 25) : 0, (nr > 1 && pick(0, 3) == 0) ? readers[0] : -1);
    for (int32_t s = 0; s < nw + nr; ++s) g.check_words(s);
    all.rings += o.rings;
    all.read_through += o.read_through;
    all.cut_reads += o.cut_reads;
  }
  std::printf("  seed %u: stages=%zu rings=%d read through=%d reads cut and resumed=%d\n", seed, g.e.pp_specs_.size(), all.rings, all.read_through, all.cut_reads);
  std::fflush(stdout);
}

// Writers keep writing while a long read passes through: the slowest stage backs the pipeline up,
// and a rule that waits for a full pipeline would shut every tree out until the read is over.
void writers_are_never_shut_out() {
  Costs k{};
  k.scale = 0.1;
  Rig g(8, k);
  for (int32_t s = 0; s < 3; ++s) g.open(s, s < 2 ? 40 : 12000);
  for (int32_t s = 0; s < 2; ++s) g.read_alone(s);
  const size_t before = g.said[0].size() + g.said[1].size();
  std::vector<Engine::DFlash2TreeBatchReq> reqs{g.req(0, 16), g.req(1, 16)};
  std::vector<Engine::PpRingRead> rides(1);
  assert(g.e.prepare_ring_read(g.st[2], g.prompt[2], 2, 16, 64, rides[0], g.err));
  bool read_done = false;
  rides[0].on_read = [&](std::string&) { return read_done = true; };
  size_t results = 0, during = 0, after = 0;
  const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                      std::vector<Engine::DFlash2TreeBatchReq>& next, bool&) {
    for (size_t b = 0; b < cur.size(); ++b) {
      auto& w = g.said[static_cast<size_t>(cur[b].slot_id)];
      w.insert(w.end(), outs[b].committed_tokens.begin(), outs[b].committed_tokens.end());
      next.push_back(g.req(cur[b].slot_id, 16));
    }
    ++results;
    if (read_done) ++after;
    else during = g.said[0].size() + g.said[1].size() - before;
    return true;
  };
  int64_t toks = 0;
  assert(g.e.run_pp_dflash2_cohort_ring(reqs, {}, 4096, 64, cb, toks, g.err, rides));
  assert(read_done);
  assert(after <= reqs.size());  // only trees already on their way: the new writer waits for no more than that
  const size_t pieces = rides[0].completed;
  std::printf("  %zu read pieces passed; %zu trees and %zu words landed while they did\n", pieces, results, during);
  // At most kPpRingReadsPerTree pieces per tree at stage 0, less what the round trip of two writers leaves idle.
  assert(results * 3u * static_cast<size_t>(kPpRingReadsPerTree) >= pieces);
  g.check_words(0);
  g.check_words(1);
}

void failing_stage(bool travel) {
  Costs k{};
  k.fail_token = 3 * kWordsPerSlot + 700;
  Rig g(8, k);
  g.e.opts_.pp_ring_travel = travel;
  for (int32_t s = 0; s < 4; ++s) g.open(s, s < 3 ? 40 : 1500);
  for (int32_t s = 0; s < 3; ++s) g.read_alone(s);
  const auto t0 = Clock::now();
  (void)turn(g, {0, 1, 2}, {3}, 100000, 0, -1, /*expect_fail=*/true);
  assert(g.err.find("stand-in failure") != std::string::npos);
  assert(Clock::now() - t0 < std::chrono::seconds(20));
  // The rig still works afterwards: everybody starts over.
  k.fail_token = -1;
  for (int32_t s = 0; s < 3; ++s) {
    g.said[static_cast<size_t>(s)].clear();
    g.open(s, 30);
    g.read_alone(s);
  }
  (void)turn(g, {0, 1, 2}, {}, 20, 0);
  for (int32_t s = 0; s < 3; ++s) g.check_words(s);
  std::puts("  a stage that fails mid-read ends the ring at once, and the next ring is clean");
}

void lone_steps() {
  Rig g(8, Costs{});
  g.open(0, 50);
  g.read_alone(0);
  for (int32_t i = 0; i < 120; ++i) {
    g.e.opts_.pp_chain_step = (i / 7) % 2 == 0;  // switch back and forth, as a live comparison would
    if (i % 40 == 20) {  // a second caller comes through the ring in between
      g.said[1].clear();
      g.e.reset_slot(1);
      g.open(1, 90);
      (void)turn(g, {0}, {1}, 9, 0);
      g.check_words(1);
    }
    const auto r = g.req(0, 16);
    std::vector<Engine::DFlash2TreeStepResult> outs;
    if (!g.e.dflash2_tree_decode_batch_pp({&r, 1}, {}, outs, g.err)) {
      std::fprintf(stderr, "lone step %d: %s\n", i, g.err.c_str());
      assert(false);
    }
    g.said[0].insert(g.said[0].end(), outs[0].committed_tokens.begin(), outs[0].committed_tokens.end());
  }
  g.check_words(0);
  std::puts("  lone steps: chained and unchained alternate, and the ring in between, without a slip");
}

}  // namespace

// A short prompt behind a long one: by arrival nothing of it is read before the long one is through; with two lanes it is
// through first, and the long one, which came first, keeps every other place meanwhile.
void short_prompts_pass_a_long_one(bool two_lanes) {
  Costs k{};
  k.scale = 0.1;
  Rig g(6, k);
  g.e.opts_.pp_ring_read_order = two_lanes ? 1 : 0;
  g.open(0, 40), g.open(1, 12000), g.open(2, 900);
  g.read_alone(0);
  std::vector<Engine::PpRingRead> rides(2);
  for (size_t i = 0; i < 2; ++i) assert(g.e.prepare_ring_read(g.st[i + 1], g.prompt[i + 1], 1, 16, 64, rides[i], g.err));
  int32_t first = -1;
  size_t others = 0;  // pieces of the other prompt that were through by then
  for (int32_t i = 0; i < 2; ++i) {
    rides[static_cast<size_t>(i)].on_read = [&, i](std::string&) {
      if (first < 0) first = i, others = rides[static_cast<size_t>(1 - i)].completed;
      return true;
    };
  }
  const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                      std::vector<Engine::DFlash2TreeBatchReq>& next, bool&) {
    g.said[0].insert(g.said[0].end(), outs[0].committed_tokens.begin(), outs[0].committed_tokens.end());
    if (first < 0) next.push_back(g.req(cur[0].slot_id, 16));
    return true;
  };
  int64_t toks = 0;
  const std::vector<Engine::DFlash2TreeBatchReq> reqs{g.req(0, 16)};
  assert(g.e.run_pp_dflash2_cohort_ring(reqs, {}, 4096, 64, cb, toks, g.err, rides));
  const size_t mine = rides[1].pieces.size();
  std::printf("  %s: the %s prompt was through first, after %zu pieces of the other\n", two_lanes ? "two lanes" : "by arrival", first == 1 ? "short" : "long", others);
  assert(first == (two_lanes ? 1 : 0));
  assert(two_lanes ? (others + 2u >= mine && others <= mine + 8u) : others == 0u);
  g.check_words(0);
}

int main(int argc, char** argv) {
  const uint32_t rounds = argc > 1 ? static_cast<uint32_t>(std::atoi(argv[1])) : 12u;
  const uint32_t first = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 1u;
  ::alarm(300);  // a deadlock is a failure, not a wait
  for (uint32_t s = 0; s < rounds; ++s) rehearse(first + s);
  for (uint32_t s = 0; s < rounds; ++s) rehearse_guests(first + s);
  writers_are_never_shut_out();
  short_prompts_pass_a_long_one(false);
  short_prompts_pass_a_long_one(true);
  failing_stage(false);
  failing_stage(true);
  lone_steps();
  std::puts("[PASS] muse_pp_ring_test");
  return 0;
}
