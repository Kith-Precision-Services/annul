// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Are two builds, or two settings, the same Muse? Known texts are read to 32000 tokens as the server reads them, and then the
// text's own next 256 words are given one by one while every word's scores are kept. Nothing is sampled, so two runs can be
// laid side by side word for word. ANNUL_BENCH_WORDS=<text> with ANNUL_BENCH_WORDS_OUT=<file> writes them for another build.
// ANNUL_BENCH_WORDS_TAIL=N reads the last N tokens in 32-row pieces, as a read riding in the decode ring does.
// ANNUL_BENCH_WORDS_PAIR="tail=0|tail=1" scores once with each set of switch words and writes <file>.0, <file>.1.
// ANNUL_BENCH_WORDS_BACK=N scores a turn that leaves out an answer of N words, and the same turn when nothing was said, and
// writes <file>.said, <file>.quiet. The page must step back to where the prompt ended and be the page it was there.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kps::serve::muse_word_check {

inline constexpr int32_t kTexts = 4, kDepth = 32000, kNext = 256;
inline constexpr int32_t kTurn = 66;  // new words in the turn that steps back
using Row = std::vector<std::pair<int32_t, float>>;  // word, logit; by word

template <class Encode>
[[nodiscard]] bool load_texts(const char* path, Encode&& encode, std::vector<std::vector<int32_t>>& ids, std::string& err) {
  std::ifstream f(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  constexpr size_t kBytes = static_cast<size_t>(kDepth) * 5u;
  if (text.size() < kBytes * kTexts) { err = "word check: the text needs " + std::to_string(kBytes * kTexts) + " bytes"; return false; }
  ids.assign(kTexts, {});
  for (int32_t t = 0; t < kTexts; ++t) {
    for (auto id : encode("<|begin_of_text|>" + text.substr(static_cast<size_t>(t) * kBytes, kBytes))) {
      ids[static_cast<size_t>(t)].push_back(static_cast<int32_t>(id));
    }
    if (static_cast<int32_t>(ids[static_cast<size_t>(t)].size()) < kDepth + kTurn + kNext) { err = "word check: a text is short"; return false; }
  }
  return true;
}

// The text's own next words from `at`, given one by one to every slot, and all their scores.
template <class Engine>
[[nodiscard]] bool score_next(Engine& engine, const std::vector<std::vector<int32_t>>& ids, int32_t at, int32_t next, std::vector<Row>& rows, std::string& err) {
  const int32_t n = static_cast<int32_t>(ids.size());
  std::vector<int32_t> sids;
  for (int32_t t = 0; t < n; ++t) sids.push_back(t);
  for (int32_t i = 0; i < next; ++i) {
    std::vector<int32_t> in, am;
    for (int32_t t = 0; t < n; ++t) in.push_back(ids[static_cast<size_t>(t)][static_cast<size_t>(at + i)]);
    typename Engine::SparseLogitsBatch sp;
    std::vector<float> dense;
    bool sparse = false;
    if (!engine.decode_slots_batch_sparse(sids, in, am, sp, &dense, sparse, err)) return false;
    for (int32_t t = 0; t < n; ++t) {
      auto& row = rows.emplace_back();
      if (sparse) {
        const auto r = sp.row(t);
        for (int32_t k = 0; k < r.count; ++k) row.emplace_back(r.ids[k], r.logits[k]);
      } else {
        const size_t V = dense.size() / static_cast<size_t>(n);
        for (size_t k = 0; k < V; ++k) row.emplace_back(static_cast<int32_t>(k), dense[static_cast<size_t>(t) * V + k]);
      }
      std::sort(row.begin(), row.end());
    }
  }
  return true;
}

// Every text is read to `depth`; then, where `said` > 0, that many other words follow, as an answer does. The next turn leaves
// them out and ends the prompt two words sooner. `kept` is the least any page kept of what it had read.
template <class Engine>
[[nodiscard]] bool score_step_back(Engine& engine, const std::vector<std::vector<int32_t>>& ids, int32_t depth, int32_t next, int32_t said,
                                   std::vector<Row>& rows, int32_t& kept, std::string& err) {
  kept = depth;
  for (size_t t = 0; t < ids.size(); ++t) {
    const int32_t slot = static_cast<int32_t>(t);
    const auto text = std::span<const int32_t>(ids[t]);
    int32_t word = 0, cached = 0;
    engine.reset_slot(slot);
    if (!engine.prefill_with_reuse(slot, text.first(static_cast<size_t>(depth)), word, cached, nullptr, err)) return false;
    if (said > 0) {
      const auto other = std::span<const int32_t>(ids[(t + 1) % ids.size()]).first(static_cast<size_t>(said));
      if (!engine.prefill_slot(slot, other, word, nullptr, err)) return false;
    }
    std::vector<int32_t> turn(text.begin(), text.begin() + depth - 2);
    turn.insert(turn.end(), text.begin() + depth, text.begin() + depth + kTurn);
    if (!engine.prefill_with_reuse(slot, turn, word, cached, nullptr, err)) return false;
    kept = std::min(kept, cached);
  }
  return score_next(engine, ids, depth + kTurn, next, rows, err);
}

template <class Engine>
[[nodiscard]] bool score_texts(Engine& engine, const std::vector<std::vector<int32_t>>& ids, std::vector<Row>& rows, double& read_tok_s, std::string& err,
                               int32_t tail = 0) {
  double ms = 0.0;
  for (int32_t t = 0; t < kTexts; ++t) {
    engine.reset_slot(t);
    int32_t nt = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto text = std::span<const int32_t>(ids[static_cast<size_t>(t)]).first(kDepth);
    const size_t whole = static_cast<size_t>(kDepth - std::clamp(tail / 32 * 32, 0, kDepth / 2));
    if (!engine.prefill_slot(t, text.first(whole), nt, nullptr, err)) return false;
    for (size_t at = whole; at < text.size(); at += 32) {
      if (!engine.prefill_slot(t, text.subspan(at, 32), nt, nullptr, err)) return false;
    }
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  read_tok_s = 1000.0 * kTexts * kDepth / ms;
  if (!score_next(engine, ids, kDepth, kNext, rows, err)) return false;
  for (int32_t t = 0; t < kTexts; ++t) engine.reset_slot(t);
  return true;
}

// The file: rows, then for each its length and its (word, logit) pairs.
inline void write_rows(const char* path, const std::vector<Row>& rows) {
  std::ofstream o(path, std::ios::binary);
  const auto put = [&](const auto& v) { o.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
  put(static_cast<int32_t>(rows.size()));
  for (const auto& r : rows) {
    put(static_cast<int32_t>(r.size()));
    for (const auto& [w, l] : r) { put(w); put(l); }
  }
}

}  // namespace kps::serve::muse_word_check
