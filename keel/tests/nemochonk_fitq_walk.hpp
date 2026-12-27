// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// One walk through a NemoChonk model that both engines take: the backend under test, and the CPU
// reference engine (nemochonk_fitq_host_walk.cpp, the same class built without a backend).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::nemochonk_test {

struct WalkStep {
  std::string name;
  std::vector<float> logits;
};

// Returns the steps in order; empty with `err` set when the engine refuses.
std::vector<WalkStep> host_walk(const std::string& folder, std::string& err);

template <class Engine, class Options>
std::vector<WalkStep> walk(const std::string& folder, Options opts, std::string& err) {
  Engine eng;
  if (!eng.init(opts, err) || !eng.load_model(folder, err)) return {};
  const int32_t V = eng.arch().vocab_size;
  auto toks = [&](int32_t n, int32_t seed) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) t[static_cast<size_t>(i)] = (seed + i * 37 + i * i) % V;
    return t;
  };
  std::vector<WalkStep> out;
  auto run = [&](const char* name, const std::vector<int32_t>& t) {
    std::vector<int32_t> am;
    WalkStep s{name, {}};
    if (!eng.forward_trunk(t, 1, am, &s.logits, err)) return false;
    out.push_back(std::move(s));
    return true;
  };
  // Chunk widths pick the kernels: 40 the 64-row ones, 5 the 8-row ones, 1 the single-row ones.
  if (!run("prefill 40", toks(40, 3)) || !run("chunk 5", toks(5, 11)) || !run("decode 1", toks(1, 5)) ||
      !run("decode 1 again", toks(1, 9))) {
    return {};
  }
  if (eng.has_mtp()) {
    std::vector<int32_t> drafted;
    std::vector<std::vector<float>> lg;
    if (!eng.draft_mtp_logits(7, eng.pos() - 1, 2, drafted, lg, err)) return {};
    for (size_t i = 0; i < lg.size(); ++i) out.push_back({"drafter depth " + std::to_string(i + 1), lg[i]});
  }
  // The same tokens again from another slot, long enough that the indexer has to choose.
  if (!eng.select_slot(1)) return {};
  if (!run("slot 1 prefill 330", toks(330, 21)) || !run("slot 1 decode past top-k", toks(1, 2)) ||
      !run("slot 1 chunk 9 past top-k", toks(9, 8))) {
    return {};
  }
  if (!eng.select_slot(2) || !run("slot 2 prefill 3", toks(3, 30))) return {};
  // All three callers in one step: one past top-k, one short of it, one just begun.
  std::vector<int32_t> am;
  std::vector<std::vector<float>> lg;
  if (!eng.forward_decode_slots(std::vector<int32_t>{0, 1, 2}, std::vector<int32_t>{4, 19, 77}, am, &lg, err)) {
    return {};
  }
  for (size_t i = 0; i < lg.size(); ++i) out.push_back({"three callers, slot " + std::to_string(i), lg[i]});
  eng.select_slot(0);
  return out;
}

}  // namespace kps::keel::nemochonk_test
