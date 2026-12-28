// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// What one visit costs a card by the rows it carries. Two groups go round and no more, so none stands in line, and the
// ring's own notes (ANNUL_PP_RING_PROF=1) give each card's time a visit. Started like the serve; it measures instead of serving.
//
//   VISIT_CURVE=<words a page>,<rounds> ANNUL_PP_RING_PROF=1 annul_muse_visit_curve <the serve's own arguments>
//
// With ANNUL_PP_SWITCH_FILE and a kernel timer (NVIDIA: ANNUL_CUDA_KPROF=1) and VISIT_KERNELS=1, every card also prints
// its kernels for each shape (VISIT_ONLY=4x8,8x4 for some of them); each launch is then waited for, so those visits are slower than real ones.
#include "kps/keel/muse_glimmer_engine.hpp"
namespace { int visit_curve(kps::keel::MuseGlimmerEngine& e); }
#define ANNUL_MUSE_INSTEAD_OF_SERVING visit_curve
#include "../src/annul_muse_serve.cpp"

namespace {

int visit_curve(kps::keel::MuseGlimmerEngine& e) {
  using Engine = kps::keel::MuseGlimmerEngine;
  int words = 20000, rounds = 24;
  if (const char* v = std::getenv("VISIT_CURVE")) std::sscanf(v, "%d,%d", &words, &rounds);
  constexpr int32_t kLanes = 32;
  std::mt19937 g(7);
  std::string err;
  std::vector<int32_t> page;
  for (int i = 0; i < words; ++i) page.push_back(1000 + static_cast<int32_t>(g() % 60000u));
  std::vector<int32_t> next(kLanes, 0);
  // The cards print what they timed when the words in the switch file change, under the words that were there before.
  const char* file = std::getenv("VISIT_KERNELS") ? std::getenv("ANNUL_PP_SWITCH_FILE") : nullptr;
  const auto now_timing = [&](const std::string& shape) {
    if (!file) return;
    std::ofstream(file) << "kprof=1 graphs=0 shape=" << shape << "\n";
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
  };
  const auto fail = [&](const char* what) { std::fprintf(stderr, "[curve] %s: %s\n", what, err.c_str()); return 1; };
  for (int32_t s = 0; s < kLanes; ++s) {
    auto p = page;
    for (int i = 0; i < 40; ++i) p.push_back(1000 + static_cast<int32_t>(g() % 60000u));
    int32_t warm = 0;
    if (!e.prefill_with_reuse(s, p, next[static_cast<size_t>(s)], warm, nullptr, err)) return fail("read");
  }
  const struct { int32_t callers, nodes; } steps[] = {{1, 8}, {1, 16}, {1, 32}, {1, 64}, {2, 8}, {2, 16}, {2, 32}, {2, 64}, {4, 4}, {4, 8}, {4, 16}, {4, 32}, {4, 64},
                                                      {8, 4}, {8, 8}, {8, 16}, {8, 32}, {16, 4}, {16, 8}, {16, 16}};
  const std::string only = std::getenv("VISIT_ONLY") ? "," + std::string(std::getenv("VISIT_ONLY")) + "," : "";
  for (const auto& [callers, nodes] : steps) {
    if (!only.empty() && only.find("," + std::to_string(callers) + "x" + std::to_string(nodes) + ",") == std::string::npos) continue;
    now_timing(std::to_string(callers) + "x" + std::to_string(nodes));
    std::vector<int32_t> writers;
    std::vector<Engine::DFlash2TreeBatchReq> reqs;
    std::map<int32_t, int32_t> left;
    e.set_ring_for_a_test(2, false, nodes);
    const auto req = [&](int32_t s) {
      Engine::DFlash2TreeBatchReq r{};
      r.slot_id = s, r.anchor_tok = next[static_cast<size_t>(s)], r.max_nodes = nodes, r.max_accept = nodes, r.gumbel_seed = 7u + static_cast<uint64_t>(s);
      return r;
    };
    for (int32_t s = 0; s < 2 * callers; ++s) writers.push_back(s), reqs.push_back(req(s)), left[s] = rounds;
    for (const int32_t s : writers) if (!e.reserve_slot_kv_for_step(s, rounds * nodes, writers, err)) return fail("room");
    kps::keel::muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = -1, sv.eot_token_id = -1, sv.max_accept = nodes, sv.temperature = 1.0f, sv.top_p = 0.95f, sv.top_k = 64, sv.coupled_gumbel = true;
    int64_t toks = 0;
    const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                        std::vector<Engine::DFlash2TreeBatchReq>& on, bool&) {
      for (size_t b = 0; b < cur.size(); ++b) {
        next[static_cast<size_t>(cur[b].slot_id)] = outs[b].committed_tokens.back();
        if (--left[cur[b].slot_id] > 0) on.push_back(req(cur[b].slot_id));
      }
      return true;
    };
    Engine::PpRingGuests nobody{[] { return false; }, [](Engine::PpRingRest&, std::string&) { return true; }};
    std::fprintf(stderr, "[curve] rows %d = %d callers x %d nodes\n", callers * nodes, callers, nodes);
    if (!e.run_pp_dflash2_cohort_ring(reqs, sv, 100000, 256, cb, toks, err, {}, &nobody)) return fail("ring");
    std::fprintf(stderr, "[curve]   %.2f words a caller and step\n", static_cast<double>(toks) / static_cast<double>(2 * callers * rounds));
  }
  // Pieces of a read, 40 of each size, while two callers write: what a piece costs each card.
  for (const int32_t rows : {32, 48, 64, 96, 128, 192, 256}) {
    const std::string name = "r" + std::to_string(rows);
    if (!only.empty() && only.find("," + name + ",") == std::string::npos) continue;
    now_timing(name);
    e.set_ring_for_a_test(2, true, 8, rows);
    auto p = page;
    p.resize(page.size() + static_cast<size_t>(rows) * 40u);
    for (size_t i = page.size(); i < p.size(); ++i) p[i] = 1000 + static_cast<int32_t>(g() % 60000u);
    Engine::ChunkedPrefillState st;
    std::vector<Engine::PpRingRead> ride(1);
    int32_t first = 0;
    if (!e.begin_prefill_with_reuse(31, p, true, st, err) || !e.prepare_ring_read(st, p, 2, 8, 64, ride[0], err)) return fail("piece");
    ride[0].on_read = [&](std::string& why) { bool done = false; return e.finish_ring_read(st, p, ride[0], first, done, why); };
    std::vector<Engine::DFlash2TreeBatchReq> two;
    for (const int32_t s : {0, 1}) {
      if (!e.reserve_slot_kv_for_step(s, 4096, std::vector<int32_t>{0, 1}, err)) return fail("room");
      Engine::DFlash2TreeBatchReq r{};
      r.slot_id = s, r.anchor_tok = next[static_cast<size_t>(s)], r.max_nodes = r.max_accept = 8, r.gumbel_seed = 7u;
      two.push_back(r);
    }
    kps::keel::muse_tree::MuseTreeVerifySampling sv{};
    sv.eos_token_id = -1, sv.eot_token_id = -1, sv.max_accept = 8, sv.temperature = 1.0f, sv.top_p = 0.95f, sv.top_k = 64, sv.coupled_gumbel = true;
    int64_t toks = 0;
    int32_t rounds_left = 20;
    const auto cb = [&](size_t, std::span<const Engine::DFlash2TreeBatchReq> cur, std::span<const Engine::DFlash2TreeStepResult> outs,
                        std::vector<Engine::DFlash2TreeBatchReq>& on, bool&) {
      next[static_cast<size_t>(cur[0].slot_id)] = outs[0].committed_tokens.back();
      if (--rounds_left > 0) on.push_back(cur[0]), on.back().anchor_tok = next[static_cast<size_t>(cur[0].slot_id)];
      return true;
    };
    Engine::PpRingGuests nobody{[] { return false; }, [](Engine::PpRingRest&, std::string&) { return true; }};
    std::fprintf(stderr, "[curve] a read in pieces of %d\n", rows);
    if (!e.run_pp_dflash2_cohort_ring(two, sv, 100000, 256, cb, toks, err, ride, &nobody)) return fail("ring");
    e.reset_slot(31);
  }
  now_timing("done");
  if (file) {  // one more word, so that every card looks at the file again
    int32_t n = 0, w = 0;
    (void)e.prefill_with_reuse(0, page, n, w, nullptr, err);
  }
  std::fprintf(stderr, "[curve] done\n");
  return 0;
}

}  // namespace
