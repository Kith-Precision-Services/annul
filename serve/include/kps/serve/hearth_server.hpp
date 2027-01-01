// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Hearth (gpt-oss-120b) Serving Engine:
//   - HearthNgramMapDrafter: lightweight O(1)-indexed per-slot + optional shared
//     cross-slot n-gram map (n=4..12, m=0..15) with exact greedy and Leviathan
//     stochastic speculative verification & KV rollback accounting.
//   - HearthServer: continuous-batching mixed-frame scheduler (up to 64 slots,
//     default 28), owner-private scope-fenced LRU prefix cache, reasoning-budget
//     enforcement, live SSE streaming & cancellation, /health, /v1/models,
//     /slots, /v1/chat/completions, and /slots/evict wired onto HttpEdge.

#pragma once

#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/native_tool_grammar.hpp"
#include "kps/keel/native_vellum_sampler.hpp"
#include "kps/keel/slot_idle_ttl.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/biweave_house_cli.hpp"
#include "kps/serve/cpu_draft_stack.hpp"
#include "kps/serve/hearth_biweave_http.hpp"
#include "kps/serve/hearth_harmony.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/idle_reclaim.hpp"
#include "kps/serve/page_owner.hpp"
#include "kps/serve/slot_choice.hpp"
#include "kps/serve/slot_eviction.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace kps::serve {

enum class HearthSpeculativeMode : uint8_t {
  None = 0,
  NgramMapK = 1,
};

inline const char* hearth_speculative_mode_name(HearthSpeculativeMode mode) noexcept {
  switch (mode) {
    case HearthSpeculativeMode::None: return "none";
    case HearthSpeculativeMode::NgramMapK: return "ngram-map-k";
  }
  return "none";
}

// ---------------------------------------------------------------------------
// Clean-Room HearthNgramMapDrafter (v5 ngram-map-k equivalent)
// ---------------------------------------------------------------------------

struct HearthNgramDrafterConfig {
  HearthSpeculativeMode mode{HearthSpeculativeMode::NgramMapK};
  int32_t min_n{4};
  int32_t max_n{12};
  int32_t draft_max{8};
  bool use_shared_map{true};
  uint16_t shared_min_hits{1u};
  std::size_t slot_table_entries{16384};    // must be power of 2
  std::size_t shared_table_entries{65536};  // must be power of 2
};

struct HearthNgramStats {
  uint64_t proposed{0};
  uint64_t accepted{0};
  [[nodiscard]] double accept_rate() const noexcept {
    return proposed > 0 ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
  }
};

struct HearthDraftVerifySummary {
  // Ordered tokens accepted during this verify step (accepted drafts plus either
  // the corrected residual token on first rejection or the bonus token on full accept).
  std::vector<int32_t> emitted_tokens;
  int32_t n_draft_proposed{0};
  int32_t n_draft_accepted{0};
  // Final valid KV length after this step (relative to first_pos before step):
  //   - on rejection at j: first_pos + 1 + j  (rollback required if 1 + j < n_rows)
  //   - on full accept:    first_pos + n_rows (commit)
  int32_t valid_kv_len{0};
  bool needs_rollback{false};
};

// Noise-resistant verbatim suffix-indexed token corpus bank (v5 retained-backing equivalent).
// Stores contiguous published spans in a ring buffer indexed by key-only n-grams (k in {4,6,8,12})
// keyed by (hash, n, next_token) in 4-way sets so stochastic variants coexist and majority wins,
// with exact token-by-token suffix verification and O(1) verbatim slice extraction.
class HearthCorpusNgramBank {
 public:
  static constexpr std::size_t kCorpusCap = 262144;  // 1u << 18 (~2 MiB total with seq_id_)
  static constexpr std::size_t kCorpusMask = kCorpusCap - 1;
  static constexpr std::size_t kIndexCap = 262144;   // 1u << 18 (4-way associative sets)
  static constexpr std::size_t kIndexMask = kIndexCap - 1;

  HearthCorpusNgramBank()
      : corpus_(kCorpusCap, -1), seq_id_(kCorpusCap, 0u), index_(kIndexCap) {}

  void clear() noexcept {
    total_written_ = 0;
    next_seq_id_ = 0;
    if (++generation_ == 0) {
      for (auto& e : index_) e.generation = 0;
      generation_ = 1;
    }
  }

  void publish_span(std::span<const int32_t> span, std::size_t index_from = 0) noexcept {
    if (span.size() < 5u) return;
    if (++next_seq_id_ == 0u) next_seq_id_ = 1u;
    const uint32_t sid = next_seq_id_;
    const uint64_t base_abs = total_written_;
    for (std::size_t i = 0; i < span.size(); ++i) {
      const std::size_t slot = static_cast<std::size_t>((base_abs + i) & kCorpusMask);
      corpus_[slot] = span[i];
      seq_id_[slot] = sid;
    }
    total_written_ += span.size();

    const std::size_t begin = std::max<std::size_t>(4u, index_from);
    for (std::size_t pos = begin; pos < span.size(); ++pos) {
      const int32_t next_tok = span[pos];
      const uint64_t abs_pos = base_abs + pos;
      uint64_t h = kHashBasis;
      const std::size_t max_k = std::min<std::size_t>(12u, pos);
      for (std::size_t k = 1; k <= max_k; ++k) {
        h = hash_step(h, span[pos - k], static_cast<int32_t>(k));
        if (k == 4u || k == 6u || k == 8u || k == 12u) {
          insert(h, static_cast<uint8_t>(k), abs_pos, sid, next_tok);
        }
      }
    }
  }

  // Exact verbatim slice lookup: probes k = 12, 8, 6, 4 and returns the highest-hit verified match.
  // Requires hits >= min_hits_long (default 1) for k >= 6 and hits >= 2 for k == 4.
  int32_t propose_slice(std::span<const int32_t> history,
                        int32_t cap,
                        int32_t vocab_size,
                        uint16_t min_hits_long,
                        std::vector<int32_t>& out_drafts,
                        const std::function<bool(int32_t)>& is_stop_token = {}) const {
    out_drafts.clear();
    if (cap <= 0 || history.size() < 4u || total_written_ < 5u) return 0;

    std::array<uint64_t, 4> hashes{};
    constexpr std::array<std::size_t, 4> kLens{4u, 6u, 8u, 12u};
    const std::size_t max_k = std::min<std::size_t>(12u, history.size());
    uint64_t h = kHashBasis;
    for (std::size_t k = 1; k <= max_k; ++k) {
      h = hash_step(h, history[history.size() - k], static_cast<int32_t>(k));
      if (k == 4u) hashes[0] = h;
      else if (k == 6u) hashes[1] = h;
      else if (k == 8u) hashes[2] = h;
      else if (k == 12u) hashes[3] = h;
    }

    for (int li = 3; li >= 0; --li) {
      const std::size_t k = kLens[static_cast<std::size_t>(li)];
      if (history.size() < k) continue;
      const uint16_t need_hits = (k >= 6u) ? std::max<uint16_t>(1u, min_hits_long) : 2u;
      const uint64_t kh = hashes[static_cast<std::size_t>(li)];
      const std::size_t base = static_cast<std::size_t>(kh) & kIndexMask;

      uint64_t best_abs = 0;
      uint32_t best_sid = 0;
      uint16_t best_hits = 0;
      bool found = false;

      for (std::size_t p = 0; p < 4u; ++p) {
        const auto& e = index_[(base + p) & kIndexMask];
        if (e.generation != generation_ || e.hash != kh || e.n != static_cast<uint8_t>(k)) continue;
        if (e.hits < need_hits) continue;
        if (!is_live_match(e.abs_pos, e.seq_id, k, history)) continue;
        if (!found || e.hits > best_hits || (e.hits == best_hits && e.abs_pos > best_abs)) {
          best_abs = e.abs_pos;
          best_sid = e.seq_id;
          best_hits = e.hits;
          found = true;
        }
      }

      if (found) {
        for (int32_t s = 0; s < cap; ++s) {
          const uint64_t ap = best_abs + static_cast<uint64_t>(s);
          if (ap >= total_written_ || ap + kCorpusCap <= total_written_) break;
          const std::size_t idx = static_cast<std::size_t>(ap & kCorpusMask);
          if (seq_id_[idx] != best_sid) break;
          const int32_t tok = corpus_[idx];
          if (tok < 0 || tok >= vocab_size) break;
          out_drafts.push_back(tok);
          if (is_stop_token && is_stop_token(tok)) break;
        }
        if (!out_drafts.empty()) return static_cast<int32_t>(k);
      }
    }
    return 0;
  }

 private:
  struct IndexEntry {
    uint64_t hash{0};
    uint64_t abs_pos{0};
    int32_t next_tok{0};
    uint32_t seq_id{0};
    uint32_t generation{0};
    uint16_t hits{0};
    uint8_t n{0};
  };

  static constexpr uint64_t kHashBasis = 0xcbf29ce484222325ULL;
  static uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  static uint64_t hash_step(uint64_t h, int32_t tok, int32_t dist) noexcept {
    const uint64_t mixed = splitmix64(
        static_cast<uint64_t>(static_cast<uint32_t>(tok)) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(dist)) * 0x9e3779b97f4a7c15ULL));
    return splitmix64(h ^ mixed);
  }

  [[nodiscard]] bool is_live_match(uint64_t abs_pos,
                                   uint32_t sid,
                                   std::size_t k,
                                   std::span<const int32_t> history) const noexcept {
    if (abs_pos < k || abs_pos >= total_written_) return false;
    if ((abs_pos - k) + kCorpusCap <= total_written_) return false;
    if (seq_id_[static_cast<std::size_t>(abs_pos & kCorpusMask)] != sid) return false;
    const std::size_t h_sz = history.size();
    for (std::size_t j = 1; j <= k; ++j) {
      const std::size_t idx = static_cast<std::size_t>((abs_pos - j) & kCorpusMask);
      if (seq_id_[idx] != sid || corpus_[idx] != history[h_sz - j]) return false;
    }
    return true;
  }

  void insert(uint64_t kh, uint8_t n, uint64_t abs_pos, uint32_t sid, int32_t next_tok) noexcept {
    const std::size_t base = static_cast<std::size_t>(kh) & kIndexMask;
    std::size_t victim = base;
    uint16_t min_hits = 65535u;
    bool victim_is_stale = false;
    for (std::size_t p = 0; p < 4u; ++p) {
      const std::size_t idx = (base + p) & kIndexMask;
      auto& e = index_[idx];
      if (e.generation == generation_ && e.hash == kh && e.n == n && e.next_tok == next_tok) {
        if (e.hits < 65535u) ++e.hits;
        e.abs_pos = abs_pos;
        e.seq_id = sid;
        return;
      }
      if (e.generation != generation_) {
        e = IndexEntry{kh, abs_pos, next_tok, sid, generation_, 1u, n};
        return;
      }
      const bool stale = (e.abs_pos + kCorpusCap <= total_written_);
      if (stale && !victim_is_stale) {
        victim = idx;
        victim_is_stale = true;
      } else if (!victim_is_stale && e.hits < min_hits) {
        min_hits = e.hits;
        victim = idx;
      }
    }
    index_[victim] = IndexEntry{kh, abs_pos, next_tok, sid, generation_, 1u, n};
  }

  std::vector<int32_t> corpus_;
  std::vector<uint32_t> seq_id_;
  std::vector<IndexEntry> index_;
  uint64_t total_written_{0};
  uint32_t next_seq_id_{0};
  uint32_t generation_{1};
};

// Fixed-size O(1) generation-stamped direct-mapped n-gram continuation table (defined once in cpu_draft_stack.hpp).
using HearthNgramTable = kps::serve::SlotNgramTable;

class HearthNgramMapDrafter {
 public:
  explicit HearthNgramMapDrafter(HearthNgramDrafterConfig cfg = {})
      : cfg_(normalize_config(cfg)),
        shared_table_(cfg_.shared_table_entries) {}

  [[nodiscard]] const HearthNgramDrafterConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] bool enabled() const noexcept {
    return cfg_.mode == HearthSpeculativeMode::NgramMapK && cfg_.draft_max > 0;
  }

  // Publish a contiguous token span into the noise-resistant shared corpus bank.
  void publish_shared_span(std::span<const int32_t> span, std::size_t index_from = 0) noexcept {
    if (!enabled() || !cfg_.use_shared_map) return;
    shared_corpus_.publish_span(span, index_from);
  }

  // Index the transition history[pos - n .. pos - 1] -> history[pos] for all
  // n in [min_n, min(max_n, pos)] in O(max_n) = O(1) time. With `share` off only the slot's own map learns.
  void index_position(HearthNgramTable& slot_table,
                      std::span<const int32_t> history,
                      std::size_t pos,
                      bool share = true) noexcept {
    if (!enabled() || pos < static_cast<std::size_t>(cfg_.min_n) || pos >= history.size()) {
      return;
    }
    const int32_t next_tok = history[pos];
    const int32_t max_k = static_cast<int32_t>(
        std::min<std::size_t>(static_cast<std::size_t>(cfg_.max_n), pos));
    uint64_t h = kHashBasis;
    for (int32_t k = 1; k <= max_k; ++k) {
      h = hash_step(h, history[pos - static_cast<std::size_t>(k)], k);
      if (k >= cfg_.min_n) {
        slot_table.put(h, static_cast<uint8_t>(k), next_tok);
        if (cfg_.use_shared_map && share) {
          shared_table_.put(h, static_cast<uint8_t>(k), next_tok);
        }
      }
    }
  }

  // Index an entire token span [start_pos, history.size()).
  void index_range(HearthNgramTable& slot_table,
                   std::span<const int32_t> history,
                   std::size_t start_pos = 0,
                   bool share = true) noexcept {
    if (!enabled()) return;
    const std::size_t begin = std::max<std::size_t>(start_pos, static_cast<std::size_t>(cfg_.min_n));
    for (std::size_t pos = begin; pos < history.size(); ++pos) {
      index_position(slot_table, history, pos, share);
    }
  }

  // Propose up to `max_tokens` continuation tokens for `history`.
  // Prefers longest n-gram match, prioritizing per-slot map over shared map.
  // Optionally writes the first-step matched n-gram length into `out_first_match_k`.
  void propose(const HearthNgramTable& slot_table,
               std::span<const int32_t> history,
               int32_t max_tokens,
               int32_t vocab_size,
               std::vector<int32_t>& out_drafts,
               const std::function<bool(int32_t)>& is_stop_token = {},
               int32_t* out_first_match_k = nullptr,
               bool* out_first_match_local = nullptr) const {
    out_drafts.clear();
    if (out_first_match_k) *out_first_match_k = 0;
    if (out_first_match_local) *out_first_match_local = false;
    if (!enabled() || max_tokens <= 0 ||
        history.size() < static_cast<std::size_t>(cfg_.min_n)) {
      return;
    }
    const int32_t cap = std::min<int32_t>(
        std::min<int32_t>(max_tokens, cfg_.draft_max),
        kps::keel::kHearthMaxVerifyRowsPerOwner - 1);
    if (cap <= 0) return;

    // 1. Exact verbatim slice lookup in the noise-resistant shared corpus bank (zero chain drift!).
    std::vector<int32_t> corpus_drafts;
    int32_t corpus_k = 0;
    if (cfg_.use_shared_map) {
      corpus_drafts.reserve(static_cast<std::size_t>(cap));
      corpus_k = shared_corpus_.propose_slice(
          history, cap, vocab_size, cfg_.shared_min_hits, corpus_drafts, is_stop_token);
    }

    // 2. Per-slot rolling n-gram lookup (for in-prompt self-copy & private cache_prompt=false calls).
    constexpr std::size_t kMaxScratch = 64;
    std::array<int32_t, kMaxScratch> scratch{};
    const std::size_t tail_len =
        std::min<std::size_t>(history.size(), static_cast<std::size_t>(cfg_.max_n));
    for (std::size_t i = 0; i < tail_len; ++i) {
      scratch[i] = history[history.size() - tail_len + i];
    }
    std::size_t cur_len = tail_len;
    int32_t local_first_k = 0;
    bool local_first_is_slot = false;

    for (int32_t step = 0; step < cap; ++step) {
      const int32_t max_k = static_cast<int32_t>(
          std::min<std::size_t>(static_cast<std::size_t>(cfg_.max_n), cur_len));
      int32_t best_tok = -1;
      int32_t best_k_slot = 0;
      int32_t best_k_shared = 0;
      int32_t shared_tok = -1;

      uint64_t h = kHashBasis;
      for (int32_t k = 1; k <= max_k; ++k) {
        h = hash_step(h, scratch[cur_len - static_cast<std::size_t>(k)], k);
        if (k < cfg_.min_n) continue;
        int32_t cand = -1;
        if (slot_table.get(h, static_cast<uint8_t>(k), cand, 1u)) {
          best_tok = cand;
          best_k_slot = k;
        } else if (cfg_.use_shared_map &&
                   shared_table_.get(h, static_cast<uint8_t>(k), cand, std::max<uint16_t>(2u, cfg_.shared_min_hits))) {
          shared_tok = cand;
          best_k_shared = k;
        }
      }

      int32_t chosen = -1;
      int32_t chosen_k = 0;
      bool chosen_local = false;
      if (best_k_slot > 0 && best_k_slot >= best_k_shared) {
        chosen = best_tok;
        chosen_k = best_k_slot;
        chosen_local = true;
      } else if (best_k_shared > 0) {
        chosen = shared_tok;
        chosen_k = best_k_shared;
        chosen_local = false;
      }
      if (chosen < 0 || chosen >= vocab_size) break;
      if (step == 0) {
        local_first_k = chosen_k;
        local_first_is_slot = chosen_local;
      }

      out_drafts.push_back(chosen);
      if (is_stop_token && is_stop_token(chosen)) break;
      if (cur_len < kMaxScratch) {
        scratch[cur_len++] = chosen;
      } else {
        std::move(scratch.begin() + 1, scratch.end(), scratch.begin());
        scratch[kMaxScratch - 1] = chosen;
      }
    }

    // Prefer verified verbatim corpus slice whenever its match length >= local match (or local was shorter/empty).
    if (corpus_k > 0 && !corpus_drafts.empty() &&
        (corpus_k > local_first_k ||
         (corpus_k == local_first_k && corpus_drafts.size() >= out_drafts.size()) ||
         (!local_first_is_slot && corpus_k >= 4))) {
      out_drafts = std::move(corpus_drafts);
      if (out_first_match_k) *out_first_match_k = corpus_k;
      if (out_first_match_local) *out_first_match_local = false;
    } else if (!out_drafts.empty()) {
      if (out_first_match_k) *out_first_match_k = local_first_k;
      if (out_first_match_local) *out_first_match_local = local_first_is_slot;
    }
  }

  // Exact lossless verification of a decode span [pending_input, D_0..D_{K-1}].
  //   - logits_span has (1 + n_draft) * vocab_size FP32 elements.
  //   - Calls sampler.accept(...) for every emitted token.
  //   - Stops early if `on_token_accepted(tok)` returns false (e.g. EOG/limit).
  //   - Computes exact valid_kv_len and needs_rollback for backend commit/rollback.
  template <typename OnTokenFn>
  HearthDraftVerifySummary verify_span(
      kps::keel::NativeVellumSampler& sampler,
      std::span<const float> logits_span,
      int32_t vocab_size,
      int32_t first_pos,
      std::span<const int32_t> draft_tokens,
      OnTokenFn&& on_token_accepted,
      std::span<const int32_t> gpu_argmax_ids = {}) {
    HearthDraftVerifySummary res;
    const int32_t n_draft = static_cast<int32_t>(draft_tokens.size());
    const int32_t n_rows = 1 + n_draft;
    res.n_draft_proposed = n_draft;

    const bool fast_gpu_greedy =
        (static_cast<int32_t>(gpu_argmax_ids.size()) >= n_rows) &&
        (sampler.params().temperature <= 0.0f) &&
        !sampler.reasoning_fsm().enabled();

    if (verify_point_q_.empty()) verify_point_q_.resize(1);
    bool stopped = false;

    for (int32_t j = 0; j < n_draft; ++j) {
      const uint32_t draft_tok = static_cast<uint32_t>(draft_tokens[static_cast<std::size_t>(j)]);
      uint32_t target_id = 0;
      if (fast_gpu_greedy) {
        const uint32_t cand = static_cast<uint32_t>(gpu_argmax_ids[static_cast<std::size_t>(j)]);
        if (sampler.is_token_allowed_by_constraint(cand)) {
          target_id = cand;
        } else {
          const float* row = logits_span.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab_size);
          target_id = sampler.sample_logits(row, static_cast<std::size_t>(vocab_size));
        }
      } else {
        // Exact coupled point-mass (q(d)=1) speculative verification:
        // P(sample(p)==d) = p(d) and P(sample(p)=x | sample(p)!=d) = p(x)/(1-p(d)),
        // mathematically identical to Leviathan rejection sampling with q={d:1.0} while
        // consuming exactly 1 RNG draw/token (100% seed-invariant, zero residual alloc).
        const float* row = logits_span.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab_size);
        target_id = sampler.sample_logits(row, static_cast<std::size_t>(vocab_size));
      }
      const bool accepted = (target_id == draft_tok);
      const int32_t tok = static_cast<int32_t>(target_id);
      (void)sampler.accept(target_id, /*apply_constraints=*/true);
      res.emitted_tokens.push_back(tok);

      if (accepted) {
        ++res.n_draft_accepted;
        const bool keep_going = on_token_accepted(tok);
        if (!keep_going) {
          // span_tokens[0 .. j+1] are all accepted and already in KV.
          res.valid_kv_len = first_pos + j + 2;
          res.needs_rollback = (j + 2 < n_rows);
          stopped = true;
          break;
        }
      } else {
        // draft_tokens[j] was rejected; span_tokens[0..j] (length 1+j) are valid in KV.
        (void)on_token_accepted(tok);
        res.valid_kv_len = first_pos + 1 + j;
        res.needs_rollback = (1 + j < n_rows);
        stopped = true;
        break;
      }
    }

    if (!stopped) {
      // All K drafts accepted (including K == 0): sample bonus token from row[K].
      uint32_t bonus_tok = 0;
      if (fast_gpu_greedy) {
        const uint32_t cand = static_cast<uint32_t>(gpu_argmax_ids[static_cast<std::size_t>(n_draft)]);
        if (sampler.is_token_allowed_by_constraint(cand)) {
          bonus_tok = cand;
        } else {
          const float* bonus_row =
              logits_span.data() + static_cast<std::size_t>(n_draft) * static_cast<std::size_t>(vocab_size);
          bonus_tok = sampler.sample_logits(bonus_row, static_cast<std::size_t>(vocab_size));
        }
      } else {
        const float* bonus_row =
            logits_span.data() + static_cast<std::size_t>(n_draft) * static_cast<std::size_t>(vocab_size);
        bonus_tok = sampler.sample_logits(bonus_row, static_cast<std::size_t>(vocab_size));
      }
      (void)sampler.accept(bonus_tok, /*apply_constraints=*/true);
      res.emitted_tokens.push_back(static_cast<int32_t>(bonus_tok));
      (void)on_token_accepted(static_cast<int32_t>(bonus_tok));
      // All 1 + K span tokens have valid KV; bonus_tok itself is pending next step.
      res.valid_kv_len = first_pos + n_rows;
      res.needs_rollback = false;
    }

    total_proposed_.fetch_add(static_cast<uint64_t>(res.n_draft_proposed), std::memory_order_relaxed);
    total_accepted_.fetch_add(static_cast<uint64_t>(res.n_draft_accepted), std::memory_order_relaxed);
    return res;
  }

  void clear_shared() noexcept {
    shared_table_.clear();
    shared_corpus_.clear();
  }

  [[nodiscard]] HearthNgramStats stats() const noexcept {
    return HearthNgramStats{
        total_proposed_.load(std::memory_order_relaxed),
        total_accepted_.load(std::memory_order_relaxed),
    };
  }

 private:
  static constexpr uint64_t kHashBasis = 0xcbf29ce484222325ULL;

  static HearthNgramDrafterConfig normalize_config(HearthNgramDrafterConfig c) noexcept {
    if (c.min_n < 2) c.min_n = 2;
    if (c.max_n < c.min_n) c.max_n = c.min_n;
    if (c.max_n > 16) c.max_n = 16;
    if (c.draft_max < 0) c.draft_max = 0;
    if (c.draft_max > kps::keel::kHearthMaxVerifyRowsPerOwner - 1) {
      c.draft_max = kps::keel::kHearthMaxVerifyRowsPerOwner - 1;
    }
    return c;
  }

  static uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  static uint64_t hash_step(uint64_t h, int32_t tok, int32_t dist) noexcept {
    const uint64_t mixed = splitmix64(
        static_cast<uint64_t>(static_cast<uint32_t>(tok)) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(dist)) * 0x9e3779b97f4a7c15ULL));
    return splitmix64(h ^ mixed);
  }

  HearthNgramDrafterConfig cfg_;
  HearthNgramTable shared_table_;
  HearthCorpusNgramBank shared_corpus_;
  std::vector<kps::keel::VellumProposalEntry> verify_point_q_;
  std::atomic<uint64_t> total_proposed_{0};
  std::atomic<uint64_t> total_accepted_{0};
};

// ---------------------------------------------------------------------------
// Continuous-Batching Mixed-Frame HearthServer
// ---------------------------------------------------------------------------

struct HearthServerConfig {
  std::string model_alias{"hearth-v6"};
  std::string model_path;
  std::string serve_id{"hearth-v6"};
  uint64_t serve_generation{1};
  int32_t max_slots{28};
  int32_t max_ctx_per_slot{131072};
  int32_t default_max_tokens{4096};
  int32_t prefill_chunk_size{2048};
  int32_t slot_idle_ttl_s{kps::keel::kDefaultSlotIdleTtlS};
  int32_t slot_idle_default_s{0};  // the time of a call that names none, 0: all of slot_idle_ttl_s
  std::function<std::chrono::steady_clock::time_point()> now{std::chrono::steady_clock::now};  // of kept pages
  int32_t min_free_ram_mib{8192};
  HearthSpeculativeMode speculative_mode{HearthSpeculativeMode::NgramMapK};
  int32_t draft_max{8};
  int32_t ngram_min{4};
  int32_t ngram_max{12};
  bool shared_ngram_map{true};
  bool enable_tool_grammar{kps::keel::tool_grammar_env_enabled()};
  std::string current_date{"2026-01-01"};
  std::shared_ptr<VellumHopVerifier> hop_verifier;  // used when built with ANNUL_WIDE_SIGNED_SCOPE=1
  std::vector<kps::keel::HearthLoraSpec> lora_adapters{};
  std::vector<kps::keel::HearthDynamicLoraSpec> dynamic_loras{};
  kps::keel::biweave::BiweaveHealthStatus biweave{};
  const kps::keel::biweave_tts::BiweaveTtsSidecarClient* biweave_tts_client{nullptr};
  const kps::keel::biweave::BiweaveModalityBank* biweave_modality_bank{nullptr};
  int32_t biweave_vision_max_tokens{1024};
  bool grounded_vision_facts{false};
  bool grounded_audio_facts{false};
};

class HearthServer {
 public:
  HearthServer(kps::keel::HearthAqlBackend& backend,
               const kps::keel::TokenizerTable& tokenizer,
               HearthServerConfig cfg = {})
      : backend_(backend),
        tokenizer_(tokenizer),
        cfg_(normalize_server_config(std::move(cfg))),
        drafter_(HearthNgramDrafterConfig{
            cfg_.speculative_mode,
            cfg_.ngram_min,
            cfg_.ngram_max,
            cfg_.draft_max,
            cfg_.shared_ngram_map,
        }),
        created_epoch_(unix_now_seconds()) {}

  ~HearthServer() { stop(); }

  HearthServer(const HearthServer&) = delete;
  HearthServer& operator=(const HearthServer&) = delete;

  bool start(std::string& err) {
    err.clear();
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (running_.load(std::memory_order_acquire)) {
      err = "HearthServer already running";
      return false;
    }
    if (!tokenizer_.loaded || !tokenizer_.encode_ready) {
      err = "HearthServer requires a loaded, encode-ready tokenizer";
      return false;
    }
    if (cfg_.enable_tool_grammar && !tool_vocab_) {
      tool_vocab_ = kps::keel::NativeToolGrammarVocab::build(
          tokenizer_,
          kps::keel::ToolGrammarFamily::Harmony,
          static_cast<std::size_t>(backend_.arch().vocab_size));
    }

    slots_.clear();
    slots_.reserve(static_cast<std::size_t>(cfg_.max_slots));
    snapshots_.assign(static_cast<std::size_t>(cfg_.max_slots), SlotSnapshot{});

    for (int32_t i = 0; i < cfg_.max_slots; ++i) {
      const uint64_t scope = alloc_scope_id();
      if (!backend_.alloc_slot(i, cfg_.max_ctx_per_slot, scope, err)) {
        for (int32_t j = 0; j < i; ++j) backend_.free_slot(j);
        slots_.clear();
        snapshots_.clear();
        return false;
      }
      auto s = std::make_unique<SlotRuntime>(i, scope, drafter_.config().slot_table_entries);
      slots_.push_back(std::move(s));
      snapshots_[static_cast<std::size_t>(i)].id = i;
      snapshots_[static_cast<std::size_t>(i)].n_ctx = cfg_.max_ctx_per_slot;
      snapshots_[static_cast<std::size_t>(i)].scope_id = scope;
    }

    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    scheduler_thread_ = std::thread([this] { scheduler_loop(); });
    return true;
  }

  void stop() {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (!running_.load(std::memory_order_acquire)) return;
    stop_requested_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> ql(queue_mu_);
      sched_cv_.notify_all();
    }
    if (scheduler_thread_.joinable()) {
      scheduler_thread_.join();
    }
    for (int32_t i = 0; i < static_cast<int32_t>(slots_.size()); ++i) {
      backend_.free_slot(i);
    }
    slots_.clear();
    running_.store(false, std::memory_order_release);
  }

  [[nodiscard]] bool is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
  }

  [[nodiscard]] const HearthServerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] HearthNgramStats drafter_stats() const noexcept { return drafter_.stats(); }

  // Bind all Hearth HTTP routes onto a KPS Serve HttpEdge.
  void bind_http_edge(HttpEdge& edge) {
    edge.set_chat_request_handler([this](HttpRequest&& req) {
      return handle_chat_request(std::move(req));
    });
    edge.set_slots_handler([this]() { return slots_json(); });
    edge.set_models_handler([this]() { return models_json(); });
    edge.set_props_handler([this]() { return props_json(); });
    edge.set_lora_adapters_handler([this]() { return lora_adapters_json(); });
    edge.set_audio_speech_handler([this](HttpRequest&& req) {
      return handle_biweave_audio_speech_request(cfg_.biweave_tts_client, req.body_view());
    });
    edge.set_health_handler([this]() { return health_json(); });
    edge.set_interweave_handler([this]() { return health_json(); });
    edge.set_model_utility_handler([this](HttpRequest&& req) {
      return handle_utility_request(std::move(req));
    });
    QualificationHandlers qh;
    qh.runtime = [this]() { return HttpRouteResponse{200, health_json(), "application/json"}; };
    qh.requests = [this]() { return HttpRouteResponse{200, slots_json(), "application/json"}; };
    qh.cancel = [this](const HttpRequest& req) { return handle_slot_evict(req.body_view()); };
    edge.set_qualification_handlers(std::move(qh));
    edge.set_health_note("hearth:" + cfg_.model_alias + ":" +
                         hearth_speculative_mode_name(cfg_.speculative_mode));
  }

  // Handle POST /v1/chat/completions (streaming SSE or non-streaming JSON). An `owner` given by the program that
  // embeds this server stands before the one the body names.
  ChatPathResult handle_chat_request(HttpRequest&& http_req, std::string_view owner = {}) {
    if (!running_.load(std::memory_order_acquire)) {
      return error_result(503, "HearthServer is not running", "service_unavailable");
    }

    const bool allow_bw_media =
        backend_.has_biweave_vision() || backend_.has_biweave_audio();
    auto parsed = parse_hearth_chat_request(http_req.body_view(), allow_bw_media);
    if (!parsed.ok) {
      return error_result(400, parsed.error, "invalid_request_error");
    }
    BiweaveChatAudioOutputSpec audio_out_spec{};
    {
      std::string audio_err;
      if (!parse_biweave_chat_audio_output_from_body(
              http_req.body_view(), audio_out_spec, audio_err)) {
        return error_result(400, audio_err, "invalid_request_error");
      }
      if (audio_out_spec.want_audio && parsed.stream) {
        return error_result(
            400,
            "modalities includes \"audio\" is not supported with stream=true; use stream=false or POST /v1/audio/speech",
            "invalid_request_error");
      }
      if (audio_out_spec.want_audio &&
          (cfg_.biweave_tts_client == nullptr || !cfg_.biweave_tts_client->is_configured())) {
        return error_result(
            503,
            "modalities includes \"audio\" but Biweave TTS sidecar is not configured (--biweave-tts-url)",
            "service_unavailable");
      }
    }
    if (!owner.empty()) parsed.scope_key = owner;
    parsed.cache_ttl_s = kps::keel::named_or_default_s(parsed.cache_ttl_s, cfg_.slot_idle_default_s);
    if (parsed.id_slot >= cfg_.max_slots) {
      return error_result(400, "id_slot exceeds configured max_slots", "invalid_request_error");
    }

    int32_t resolved_adapter_id = 0;
    {
      const std::string_view raw_sel =
          !parsed.lora_adapter.empty() ? std::string_view(parsed.lora_adapter)
                                       : std::string_view(http_req.adapter_header);
      const std::string sel = hearth_detail::ascii_lower(hearth_json::trim_ws(raw_sel));
      if (!sel.empty() && sel != "off" && sel != "none") {
        bool found = false;
        for (std::size_t i = 0; i < cfg_.dynamic_loras.size(); ++i) {
          if (hearth_detail::ascii_lower(cfg_.dynamic_loras[i].name) == sel) {
            resolved_adapter_id = static_cast<int32_t>(i + 1u);
            found = true;
            break;
          }
        }
        if (!found) {
          return error_result(400, "unknown lora_adapter: " + sel, "invalid_request_error");
        }
      }
    }

    HearthBiweavePayload bw_payload{};
    {
      HearthBiweaveParseOptions bw_opts{};
      bw_opts.allow_vision = backend_.has_biweave_vision();
      bw_opts.allow_audio = backend_.has_biweave_audio();
      bw_opts.vision_max_tokens = cfg_.biweave_vision_max_tokens;
      bw_opts.grounded_vision_facts = cfg_.grounded_vision_facts;
      bw_opts.grounded_audio_facts = cfg_.grounded_audio_facts;
      bw_opts.modality_bank = cfg_.biweave_modality_bank;
      std::string bw_err;
      if (!parse_hearth_biweave_media(http_req.body_view(), bw_opts, bw_payload, bw_err)) {
        return error_result(400, bw_err, "invalid_request_error");
      }
    }

    std::string encode_err;
    int32_t first_message_end = 0;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> bw_vis_rows;
    std::vector<int32_t> bw_aud_rows;
    if (bw_payload.has_media()) {
      HearthBiweaveTokenizedPrompt bw_tok{};
      if (!encode_hearth_biweave_prompt(
              tokenizer_, parsed, bw_payload, cfg_.current_date, bw_tok, encode_err,
              &first_message_end)) {
        return error_result(400, "failed to encode Biweave Harmony prompt: " + encode_err,
                            "invalid_request_error");
      }
      prompt_tokens = std::move(bw_tok.token_ids);
      bw_vis_rows = std::move(bw_tok.vis_rows);
      bw_aud_rows = std::move(bw_tok.aud_rows);
      parsed.cache_prompt = false;
    } else {
      prompt_tokens = encode_hearth_harmony_prompt(
          tokenizer_, parsed, encode_err, cfg_.current_date, &first_message_end);
    }
    if (prompt_tokens.empty()) {
      return error_result(400, "failed to encode Harmony prompt: " + encode_err, "invalid_request_error");
    }
    if (static_cast<int32_t>(prompt_tokens.size()) >= cfg_.max_ctx_per_slot) {
      return error_result(400, "prompt length exceeds max_ctx_per_slot", "context_length_exceeded");
    }

    auto task = std::make_shared<LaneTask>();
    task->request_id = http_req.request_id != 0 ? http_req.request_id : next_local_req_id_.fetch_add(1);
    task->task_id = static_cast<int32_t>(next_task_id_.fetch_add(1) & 0x7FFFFFFFu);
    if (task->task_id == 0) task->task_id = 1;
    task->created_epoch = unix_now_seconds();
    task->completion_id = "chatcmpl-hearth-" + std::to_string(task->request_id);
    task->model_name = parsed.model.empty() ? cfg_.model_alias : parsed.model;
    const auto owner_key = page_owner(http_req, cfg_.hop_verifier, parsed.scope_key, unix_now_seconds());
    if (!owner_key) parsed.cache_prompt = false;
    task->scope_key = owner_key.value_or(std::string{});
    task->adapter_id = resolved_adapter_id;
    if (!cfg_.dynamic_loras.empty() || resolved_adapter_id != 0) {
      task->scope_key += "|lora=" + std::to_string(resolved_adapter_id);
    }
    task->req = std::move(parsed);
    task->prompt_tokens = std::move(prompt_tokens);
    task->first_message_end = first_message_end;
    task->bw_payload = std::move(bw_payload);
    task->bw_vis_rows = std::move(bw_vis_rows);
    task->bw_aud_rows = std::move(bw_aud_rows);
    task->transport_cancelled = std::move(http_req.transport_cancelled);
    task->arrived_at = cfg_.now();

    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      if (stop_requested_.load(std::memory_order_acquire)) {
        return error_result(503, "HearthServer is shutting down", "service_unavailable");
      }
      pending_queue_.push_back(task);
      sched_cv_.notify_one();
    }

    if (task->req.stream) {
      ChatPathResult out;
      out.http_status = 200;
      out.is_error = false;
      out.stream = std::make_shared<HearthSseStream>(task, [this] { wake_scheduler(); });
      return out;
    }

    // Non-streaming: wait until finished or peer disconnects.
    {
      std::unique_lock<std::mutex> lock(task->mu);
      while (!task->finished) {
        task->cv.wait_for(lock, std::chrono::milliseconds(50), [&] { return task->finished; });
        if (!task->finished && task->transport_cancelled && task->transport_cancelled()) {
          task->cancelled.store(true, std::memory_order_release);
          lock.unlock();
          wake_scheduler();
          lock.lock();
        }
      }
    }

    if (task->cancelled.load(std::memory_order_acquire) && !task->ok) {
      return error_result(499, "request cancelled", "request_cancelled");
    }
    if (!task->ok) {
      return error_result(task->http_status, task->error_message, "server_error");
    }
    std::string audio_json_field;
    if (audio_out_spec.want_audio) {
      int audio_status = 200;
      std::string audio_err;
      if (!synthesize_biweave_chat_audio_json_field(
              cfg_.biweave_tts_client, audio_out_spec, task->content,
              "audio_" + task->completion_id, audio_json_field, audio_status, audio_err)) {
        return error_result(audio_status, audio_err, "server_error");
      }
    }
    return ChatPathResult{
        200, format_completion_json(*task, audio_json_field), false, nullptr, {}};
  }

  // Convenience overload for direct in-process testing without constructing HttpRequest.
  ChatPathResult handle_chat_json(std::string_view json_body,
                                  std::string_view owner = {},
                                  std::function<bool()> transport_cancelled = {},
                                  std::string adapter_header = {}) {
    HttpRequest req;
    req.method = "POST";
    req.target = "/v1/chat/completions";
    req.body.assign(json_body.data(), json_body.size());
    req.request_id = next_local_req_id_.fetch_add(1);
    req.adapter_header = std::move(adapter_header);
    req.transport_cancelled = std::move(transport_cancelled);
    req.ok = true;
    return handle_chat_request(std::move(req), owner);
  }

  // GET /health JSON payload.
  [[nodiscard]] std::string health_json() const {
    int32_t idle = 0;
    int32_t active = 0;
    int32_t cached = 0;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      for (const auto& s : snapshots_) {
        if (s.is_processing) ++active;
        else {
          ++idle;
          if (s.n_past > 0) ++cached;
        }
      }
    }
    std::size_t queued = 0;
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      queued = pending_queue_.size();
    }
    const auto kv = backend_.kv_pool_stats();
    const auto ds = drafter_.stats();
    const uint64_t mem_avail = read_host_mem_available_bytes();
    char rate_buf[32];
    std::snprintf(rate_buf, sizeof(rate_buf), "%.4f", ds.accept_rate());

    std::string out;
    out.reserve(768);
    out += "{\"status\":\"ok\",\"model\":";
    out += hearth_json::quote(cfg_.model_alias);
    out += ",\"note\":";
    out += hearth_json::quote("hearth:" + cfg_.model_alias + ":" +
                              hearth_speculative_mode_name(cfg_.speculative_mode));
    out += ",\"serve_id\":";
    out += hearth_json::quote(cfg_.serve_id);
    out += ",\"serve_generation\":" + std::to_string(cfg_.serve_generation);
    out += ",\"elastic_kv\":";
    out += kv.elastic_global_kv ? "true" : "false";
    out += ",\"slots_total\":" + std::to_string(cfg_.max_slots);
    out += ",\"slots_idle\":" + std::to_string(idle);
    out += ",\"slots_cached\":" + std::to_string(cached);
    out += ",\"slots_active\":" + std::to_string(active);
    out += ",\"slots_queued\":" + std::to_string(queued);
    out += ",\"slot_idle_ttl_s\":" + std::to_string(cfg_.slot_idle_ttl_s);
    out += ",\"slot_idle_default_s\":" + std::to_string(kps::keel::page_time_s(cfg_.slot_idle_default_s, cfg_.slot_idle_ttl_s));
    out += ",\"min_free_ram_mib\":" + std::to_string(cfg_.min_free_ram_mib);
    out += ",\"kv_reserved_bytes\":" + std::to_string(kv.global_kv_bytes);
    out += ",\"kv_resident_bytes\":" + std::to_string(kv.backed_global_kv_bytes);
    out += ",\"mem_available_bytes\":" + std::to_string(mem_avail);
    out += ",\"pressure_evictions\":" +
           std::to_string(pressure_evictions_.load(std::memory_order_relaxed));
    out += ",\"kv_pool\":{";
    out += "\"total_pages\":" + std::to_string(kv.total_pages);
    out += ",\"active_pages\":" + std::to_string(kv.active_pages);
    out += ",\"free_pages\":" + std::to_string(kv.free_pages);
    out += ",\"page_tokens\":" + std::to_string(kv.page_tokens);
    out += ",\"total_token_capacity\":" + std::to_string(kv.total_token_capacity);
    out += ",\"active_tokens\":" + std::to_string(kv.active_tokens);
    out += ",\"global_kv_bytes\":" + std::to_string(kv.global_kv_bytes);
    out += ",\"backed_global_kv_bytes\":" + std::to_string(kv.backed_global_kv_bytes);
    out += ",\"swa_kv_bytes\":" + std::to_string(kv.swa_kv_bytes);
    out += ",\"global_kv_quant\":";
    out += hearth_json::quote(kps::keel::tq_kv::kv_quant_mode_name(kv.global_kv_quant));
    out += "},\"speculative_mode\":";
    out += hearth_json::quote(hearth_speculative_mode_name(cfg_.speculative_mode));
    out += ",\"draft_max\":" + std::to_string(cfg_.draft_max);
    out += ",\"draft_proposed\":" + std::to_string(ds.proposed);
    out += ",\"draft_accepted\":" + std::to_string(ds.accepted);
    out += ",\"draft_accept_rate\":";
    out += rate_buf;
    if (cfg_.biweave_modality_bank != nullptr) {
      kps::keel::biweave_tts::BiweaveTtsBackend tts_b =
          kps::keel::biweave_tts::BiweaveTtsBackend::Qwen3Tts12Hz;
      (void)kps::keel::biweave_tts::parse_biweave_tts_backend(cfg_.biweave.tts_backend, tts_b);
      auto live_bw = make_biweave_health_status(
          *cfg_.biweave_modality_bank, cfg_.biweave.tts_ready, tts_b);
      live_bw.tts_backend = cfg_.biweave.tts_backend;
      kps::keel::biweave::append_biweave_health_json_fields(out, live_bw);
    } else {
      kps::keel::biweave::append_biweave_health_json_fields(out, cfg_.biweave);
    }
    out += "}";
    return out;
  }

  // GET /props JSON payload (compatible with kps-engine / kps-alias-queue serveWindowFromModels).
  [[nodiscard]] std::string props_json() const {
    const std::string health = health_json();
    // Inject props-specific keys cleanly before the closing brace of health_json().
    std::string out;
    out.reserve(health.size() + 384);
    out.append(health.data(), health.size() - 1);
    out += ",\"total_slots\":" + std::to_string(cfg_.max_slots);
    out += ",\"model_path\":";
    out += hearth_json::quote(cfg_.model_path.empty() ? cfg_.model_alias : cfg_.model_path);
    out += ",\"default_generation_settings\":{\"n_ctx\":" + std::to_string(cfg_.max_ctx_per_slot);
    out += ",\"params\":{\"n_predict\":-1,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0}}";
    out += ",\"modalities\":{\"vision\":";
    out += cfg_.biweave.vision_ready ? "true" : "false";
    out += ",\"video\":";
    out += cfg_.biweave.vision_ready ? "true" : "false";
    out += ",\"audio\":";
    out += cfg_.biweave.audio_ready ? "true" : "false";
    out += "}";
    out += ",\"lora_adapters_count\":" + std::to_string(cfg_.lora_adapters.size());
    out += ",\"dynamic_loras_count\":" + std::to_string(cfg_.dynamic_loras.size());
    out += ",\"tool_grammar_enabled\":";
    out += cfg_.enable_tool_grammar ? "true" : "false";
    out += ",\"tool_grammar_mask_fires\":" +
           std::to_string(total_tool_grammar_mask_fires_.load(std::memory_order_relaxed));
    out += "}";
    return out;
  }

  // GET /lora-adapters JSON array payload.
  [[nodiscard]] std::string lora_adapters_json() const {
    std::string out = "[";
    out.reserve((cfg_.lora_adapters.size() + cfg_.dynamic_loras.size()) * 192 + 8);
    bool first = true;
    for (std::size_t i = 0; i < cfg_.lora_adapters.size(); ++i) {
      if (!first) out.push_back(',');
      first = false;
      char scale_buf[32];
      std::snprintf(scale_buf, sizeof(scale_buf), "%.6g",
                    static_cast<double>(cfg_.lora_adapters[i].scale));
      out += "{\"id\":" + std::to_string(i);
      out += ",\"mode\":\"static\",\"path\":";
      out += hearth_json::quote(cfg_.lora_adapters[i].path);
      out += ",\"scale\":";
      out += scale_buf;
      out += ",\"task_name\":\"\",\"prompt_prefix\":\"\"}";
    }
    for (std::size_t i = 0; i < cfg_.dynamic_loras.size(); ++i) {
      if (!first) out.push_back(',');
      first = false;
      char scale_buf[32];
      std::snprintf(scale_buf, sizeof(scale_buf), "%.6g",
                    static_cast<double>(cfg_.dynamic_loras[i].scale));
      out += "{\"id\":" + std::to_string(i + 1u);
      out += ",\"mode\":\"dynamic\",\"name\":";
      out += hearth_json::quote(cfg_.dynamic_loras[i].name);
      out += ",\"path\":";
      out += hearth_json::quote(cfg_.dynamic_loras[i].path);
      out += ",\"scale\":0,\"active_scale\":";
      out += scale_buf;
      out += ",\"task_name\":\"\",\"prompt_prefix\":\"\"}";
    }
    out.push_back(']');
    return out;
  }

  // GET /v1/models JSON payload.
  [[nodiscard]] std::string models_json() const {
    return "{\"object\":\"list\",\"data\":[{\"id\":" + hearth_json::quote(cfg_.model_alias) +
           ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_) +
           ",\"owned_by\":\"kps-annul\",\"modalities\":{\"vision\":" +
           (cfg_.biweave.vision_ready ? "true" : "false") + ",\"video\":" +
           (cfg_.biweave.vision_ready ? "true" : "false") + ",\"audio\":" +
           (cfg_.biweave.audio_ready ? "true" : "false") + "}}]}";
  }

  // GET /slots JSON array payload.
  [[nodiscard]] std::string slots_json() const {
    std::vector<SlotSnapshot> snap;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      snap = snapshots_;
    }
    std::string out = "[";
    out.reserve(snap.size() * 256 + 16);
    for (std::size_t i = 0; i < snap.size(); ++i) {
      if (i != 0) out.push_back(',');
      const auto& s = snap[i];
      out += "{\"id\":" + std::to_string(s.id);
      out += ",\"state\":";
      out += hearth_json::quote(s.state);
      out += ",\"is_processing\":";
      out += s.is_processing ? "true" : "false";
      out += ",\"n_ctx\":" + std::to_string(s.n_ctx);
      out += ",\"n_past\":" + std::to_string(s.n_past);
      out += ",\"scope_id\":" + std::to_string(s.scope_id);
      out += ",\"kv_pages_resident\":" + std::to_string(s.kv_pages_resident);
      out += ",\"prompt_tokens\":" + std::to_string(s.prompt_tokens);
      out += ",\"generated_tokens\":" + std::to_string(s.generated_tokens);
      out += ",\"draft_accepted\":" + std::to_string(s.draft_accepted);
      out += ",\"draft_proposed\":" + std::to_string(s.draft_proposed);
      out += ",\"request_id\":" + std::to_string(s.request_id);
      out += ",\"lease_generation\":" + std::to_string(s.lease_generation);
      out += ",\"task_id\":" + std::to_string(s.task_id);
      out += "}";
    }
    out.push_back(']');
    return out;
  }

  // Handle POST /slots/evict or qualification cancel using SlotEvictionPin.
  HttpRouteResponse handle_slot_evict(std::string_view body) {
    SlotEvictionPin pin;
    try {
      pin = parse_slot_eviction(body);
    } catch (const std::exception& ex) {
      return HttpRouteResponse{400, format_error_json(ex.what(), "invalid_eviction_pin"), "application/json"};
    }

    if (pin.slot_id < 0 || pin.slot_id >= cfg_.max_slots) {
      return HttpRouteResponse{404, format_error_json("slot_id out of range", "slot_not_found"), "application/json"};
    }

    std::shared_ptr<LaneTask> target_task;
    {
      std::lock_guard<std::mutex> lock(snapshot_mu_);
      const auto& s = snapshots_[static_cast<std::size_t>(pin.slot_id)];
      if (!s.is_processing ||
          !pin.matches(cfg_.serve_id, cfg_.serve_generation, s.request_id,
                       s.lease_generation, s.id, s.task_id)) {
        return HttpRouteResponse{
            409,
            format_error_json("slot eviction owner pin does not match active slot lease", "eviction_pin_mismatch"),
            "application/json"};
      }
      target_task = s.active_task.lock();
    }

    if (target_task) {
      target_task->cancelled.store(true, std::memory_order_release);
      wake_scheduler();
      return HttpRouteResponse{
          200,
          "{\"evicted\":true,\"slot_id\":" + std::to_string(pin.slot_id) +
              ",\"request_id\":" + std::to_string(pin.request_id) + "}",
          "application/json"};
    }
    return HttpRouteResponse{
        409,
        format_error_json("slot already released before eviction", "slot_idle"),
        "application/json"};
  }

  // Handle /slots/evict, /cache/reclaim, /tokenize, /apply-template.
  HttpRouteResponse handle_utility_request(HttpRequest&& req) {
    if (req.target == "/slots/evict") {
      return handle_slot_evict(req.body_view());
    }
    if (req.target == "/cache/reclaim") {
      reclaim_idle_caches_.store(true, std::memory_order_release);
      wake_scheduler();
      return HttpRouteResponse{200, "{\"reclaim_requested\":true}", "application/json"};
    }
    if (req.target == "/tokenize") {
      try {
        const auto trimmed = hearth_json::trim_ws(req.body_view());
        if (!hearth_json::validate_json_object(trimmed)) {
          return HttpRouteResponse{400, format_error_json("JSON object required", "bad_request"), "application/json"};
        }
        const auto fields = kps::keel::native_json_wire::object(trimmed);
        if (!fields.count("content")) {
          return HttpRouteResponse{400, format_error_json("missing 'content'", "bad_request"), "application/json"};
        }
        const std::string content = hearth_json::parse_string(fields.at("content"), "content");
        bool parse_special = false;
        if (fields.count("parse_special")) {
          parse_special = hearth_json::parse_bool(fields.at("parse_special"), "parse_special");
        }
        const auto ids = kps::keel::encode_text(tokenizer_, content, parse_special);
        std::string out = "{\"tokens\":[";
        for (std::size_t i = 0; i < ids.size(); ++i) {
          if (i != 0) out.push_back(',');
          out += std::to_string(ids[i]);
        }
        out += "]}";
        return HttpRouteResponse{200, std::move(out), "application/json"};
      } catch (const std::exception& ex) {
        return HttpRouteResponse{400, format_error_json(ex.what(), "bad_request"), "application/json"};
      }
    }
    if (req.target == "/apply-template") {
      const auto parsed = parse_hearth_chat_request(req.body_view());
      if (!parsed.ok) {
        return HttpRouteResponse{400, format_error_json(parsed.error, "bad_request"), "application/json"};
      }
      const std::string prompt = render_hearth_harmony_prompt_text(parsed, cfg_.current_date);
      return HttpRouteResponse{200, "{\"prompt\":" + hearth_json::quote(prompt) + "}", "application/json"};
    }
    return HttpRouteResponse{404, format_error_json("unknown utility route", "not_found"), "application/json"};
  }

 private:
  struct LaneTask {
    uint64_t request_id{0};
    std::chrono::steady_clock::time_point arrived_at{};
    int32_t task_id{0};
    uint64_t created_epoch{0};
    std::string completion_id;
    std::string model_name;
    std::string scope_key;
    int32_t adapter_id{0};
    HearthChatCompletionRequest req;
    std::vector<int32_t> prompt_tokens;
    int32_t first_message_end{0};
    HearthBiweavePayload bw_payload{};
    std::vector<int32_t> bw_vis_rows;
    std::vector<int32_t> bw_aud_rows;
    std::vector<float> bw_vis_embeds;
    std::vector<float> bw_aud_embeds;
    bool bw_encoded{false};
    std::function<bool()> transport_cancelled;

    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> sse_events;
    bool finished{false};
    bool ok{false};
    int http_status{200};
    std::string error_message;

    // Final completion fields (populated before finished = true).
    std::string content;
    std::string reasoning_content;
    std::vector<HearthParsedToolCall> tool_calls;
    std::string finish_reason{"stop"};
    int32_t prompt_tokens_count{0};
    int32_t cached_tokens_count{0};
    int32_t completion_tokens_count{0};
    uint64_t draft_proposed{0};
    uint64_t draft_accepted{0};
    double prompt_ms{0.0};
    double predicted_ms{0.0};

    [[nodiscard]] bool is_cancelled() const {
      if (cancelled.load(std::memory_order_acquire)) return true;
      if (transport_cancelled && transport_cancelled()) return true;
      return false;
    }

    void push_sse(std::string evt) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        sse_events.push_back(std::move(evt));
      }
      cv.notify_one();
    }

    void finish_success(std::string final_sse = {}) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        if (!final_sse.empty()) sse_events.push_back(std::move(final_sse));
        ok = true;
        http_status = 200;
        finished = true;
      }
      cv.notify_all();
    }

    void finish_error(int status, std::string msg, std::string error_sse = {}) {
      {
        std::lock_guard<std::mutex> lock(mu);
        if (finished) return;
        if (!error_sse.empty()) sse_events.push_back(std::move(error_sse));
        ok = false;
        http_status = status;
        error_message = std::move(msg);
        finished = true;
      }
      cv.notify_all();
    }
  };

  class HearthSseStream final : public ChatPathResult::Stream {
   public:
    HearthSseStream(std::shared_ptr<LaneTask> task, std::function<void()> wake_fn)
        : task_(std::move(task)), wake_fn_(std::move(wake_fn)) {}

    ~HearthSseStream() override { cancel(); }

    bool next(std::string* sse_event) override {
      if (!sse_event || done_) return false;
      std::unique_lock<std::mutex> lock(task_->mu);
      while (task_->sse_events.empty() && !task_->finished) {
        if (task_->is_cancelled()) {
          task_->cancelled.store(true, std::memory_order_release);
          lock.unlock();
          if (wake_fn_) wake_fn_();
          done_ = true;
          return false;
        }
        task_->cv.wait_for(lock, std::chrono::milliseconds(200), [&] {
          return !task_->sse_events.empty() || task_->finished;
        });
      }
      if (!task_->sse_events.empty()) {
        *sse_event = std::move(task_->sse_events.front());
        task_->sse_events.pop_front();
        return true;
      }
      done_ = true;
      return false;
    }

    void cancel() override {
      if (task_) {
        task_->cancelled.store(true, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lock(task_->mu);
          task_->cv.notify_all();
        }
        if (wake_fn_) wake_fn_();
      }
      done_ = true;
    }

   private:
    std::shared_ptr<LaneTask> task_;
    std::function<void()> wake_fn_;
    bool done_{false};
  };

  enum class SlotPhase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };

  struct SlotRuntime {
    int32_t id{0};
    uint64_t scope_id{0};
    uint64_t lease_generation{0};
    SlotPhase phase{SlotPhase::Idle};

    // Scope-fenced LRU prefix cache state (valid when phase == Idle).
    std::string cached_scope_key;
    std::vector<int32_t> cached_tokens;
    int32_t ttl_s{0};  // how long its caller lets it stay idle, 0 for as long as the serve allows

    // Active execution state.
    std::shared_ptr<LaneTask> task;
    int32_t prefill_pos{0};
    int32_t kv_len{0};
    int32_t prompt_len{0};
    int32_t cached_prefix_len{0};
    int32_t generated_tokens{0};
    int32_t max_new_tokens{0};
    int32_t pending_input_token{-1};
    std::vector<int32_t> history;
    std::unique_ptr<kps::keel::NativeToolGrammarOwner> tool_constraint;
    std::unique_ptr<kps::keel::NativeVellumSampler> sampler;
    HearthHarmonyStreamParser parser;
    HearthNgramTable local_ngram;

    // Fallback analysis token budget counter when tokenizer lacks word-piece
    // tokens needed to construct a multi-token VellumReasoningBudgetFsm.
    bool use_fallback_reasoning_budget{false};
    int32_t fallback_analysis_tokens{0};

    // Per-step frame scratch buffers (kept stable across forward_mixed_frame).
    std::vector<int32_t> span_tokens;
    std::vector<int32_t> draft_buf;
    int32_t step_n_draft{0};

    uint64_t draft_proposed{0};
    uint64_t draft_accepted{0};
    int32_t draft_hit_streak{0};
    int32_t draft_miss_streak{0};
    int32_t draft_cooldown{0};
    std::size_t shared_pub_pos{0};
    std::chrono::steady_clock::time_point t_start{};
    std::chrono::steady_clock::time_point t_prefill_done{};
    std::chrono::steady_clock::time_point last_used_at{};
    bool sse_role_emitted{false};
    std::size_t stop_holdback_bytes{0};
    int32_t streamed_tool_index{0};

    SlotRuntime(int32_t slot_id, uint64_t init_scope, std::size_t ngram_cap)
        : id(slot_id), scope_id(init_scope), local_ngram(ngram_cap) {}
  };

  struct SlotSnapshot {
    int32_t id{0};
    std::string state{"idle"};
    bool is_processing{false};
    int32_t n_ctx{0};
    int32_t n_past{0};
    uint64_t scope_id{0};
    uint32_t kv_pages_resident{0};
    int32_t prompt_tokens{0};
    int32_t generated_tokens{0};
    uint64_t draft_accepted{0};
    uint64_t draft_proposed{0};
    uint64_t request_id{0};
    uint64_t lease_generation{0};
    int32_t task_id{0};
    std::weak_ptr<LaneTask> active_task;
  };

  static HearthServerConfig normalize_server_config(HearthServerConfig c) {
    if (c.max_slots < 1) c.max_slots = 1;
    if (c.max_slots > kps::keel::kHearthMaxSlots) c.max_slots = kps::keel::kHearthMaxSlots;
    if (c.max_ctx_per_slot < 16) c.max_ctx_per_slot = 16;
    if (c.default_max_tokens < 1) c.default_max_tokens = 256;
    if (c.prefill_chunk_size < 1) c.prefill_chunk_size = 512;
    if (c.prefill_chunk_size > kps::keel::kHearthMaxPurePrefillRows) {
      c.prefill_chunk_size = kps::keel::kHearthMaxPurePrefillRows;
    }
    if (c.model_alias.empty()) c.model_alias = "hearth-v6";
    if (c.serve_id.empty()) c.serve_id = c.model_alias;
    return c;
  }

  static uint64_t unix_now_seconds() noexcept {
    const auto now = std::chrono::system_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count());
  }

  static std::string format_error_json(std::string_view message, std::string_view code) {
    return "{\"error\":{\"message\":" + hearth_json::quote(message) +
           ",\"type\":\"invalid_request_error\",\"code\":" + hearth_json::quote(code) + "}}";
  }

  static ChatPathResult error_result(int status, std::string_view message, std::string_view code) {
    return ChatPathResult{status, format_error_json(message, code), true, nullptr, {}};
  }

  static std::string sse_chunk(const LaneTask& task,
                               std::string_view delta_json,
                               std::string_view finish_reason_json,
                               std::string_view usage_extra = {}) {
    std::string out;
    out.reserve(256 + delta_json.size() + usage_extra.size());
    out += "data: {\"id\":";
    out += hearth_json::quote(task.completion_id);
    out += ",\"object\":\"chat.completion.chunk\",\"created\":";
    out += std::to_string(task.created_epoch);
    out += ",\"model\":";
    out += hearth_json::quote(task.model_name);
    out += ",\"choices\":[{\"index\":0,\"delta\":";
    out += delta_json;
    out += ",\"finish_reason\":";
    out += finish_reason_json;
    out += "}]";
    out += usage_extra;
    out += "}\n\n";
    return out;
  }

  static std::string format_completion_json(
      const LaneTask& task,
      std::string_view audio_json_field = {}) {
    const double accept_rate =
        task.draft_proposed > 0
            ? static_cast<double>(task.draft_accepted) / static_cast<double>(task.draft_proposed)
            : 0.0;
    char timing_buf[192];
    std::snprintf(timing_buf, sizeof(timing_buf),
                  "\"prompt_ms\":%.3f,\"predicted_ms\":%.3f,\"draft_accept_rate\":%.4f",
                  task.prompt_ms, task.predicted_ms, accept_rate);

    std::string out;
    out.reserve(512 + task.content.size() + task.reasoning_content.size());
    out += "{\"id\":";
    out += hearth_json::quote(task.completion_id);
    out += ",\"object\":\"chat.completion\",\"created\":";
    out += std::to_string(task.created_epoch);
    out += ",\"model\":";
    out += hearth_json::quote(task.model_name);
    out += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
    if (!task.tool_calls.empty() && task.content.empty()) {
      out += "null";
    } else {
      out += hearth_json::quote(task.content);
    }
    if (!task.reasoning_content.empty()) {
      out += ",\"reasoning_content\":";
      out += hearth_json::quote(task.reasoning_content);
    }
    if (!task.tool_calls.empty()) {
      out += ",\"tool_calls\":[";
      for (std::size_t i = 0; i < task.tool_calls.size(); ++i) {
        if (i != 0) out.push_back(',');
        const auto& tc = task.tool_calls[i];
        out += "{\"id\":";
        out += hearth_json::quote(tc.id);
        out += ",\"type\":\"function\",\"function\":{\"name\":";
        out += hearth_json::quote(tc.name);
        out += ",\"arguments\":";
        out += hearth_json::quote(tc.arguments_json);
        out += "}}";
      }
      out += "]";
    }
    if (!audio_json_field.empty()) {
      out += audio_json_field;
    }
    out += "},\"finish_reason\":";
    out += hearth_json::quote(task.finish_reason);
    out += "}],\"usage\":{\"prompt_tokens\":";
    out += std::to_string(task.prompt_tokens_count);
    out += ",\"completion_tokens\":";
    out += std::to_string(task.completion_tokens_count);
    out += ",\"total_tokens\":";
    out += std::to_string(task.prompt_tokens_count + task.completion_tokens_count);
    out += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    out += std::to_string(task.cached_tokens_count);
    out += "}},\"timings\":{\"prompt_n\":";
    out += std::to_string(task.prompt_tokens_count - task.cached_tokens_count);
    out += ",\"cache_n\":";
    out += std::to_string(task.cached_tokens_count);
    out += ",\"predicted_n\":";
    out += std::to_string(task.completion_tokens_count);
    out += ",\"draft_proposed\":";
    out += std::to_string(task.draft_proposed);
    out += ",\"draft_accepted\":";
    out += std::to_string(task.draft_accepted);
    out += ",";
    out += timing_buf;
    out += "}}";
    return out;
  }

  uint64_t alloc_scope_id() noexcept {
    return next_scope_id_.fetch_add(1, std::memory_order_relaxed);
  }

  void wake_scheduler() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    sched_cv_.notify_one();
  }

  [[nodiscard]] bool is_eog_token(int32_t tok) const noexcept {
    const auto& arch = backend_.arch();
    if (tok == arch.eos_token_id || tok == arch.call_token_id) return true;
    if (tok >= 0 && kps::keel::is_eog(tokenizer_, static_cast<uint64_t>(tok))) {
      // Never treat Harmony's mid-turn <|end|> separator as EOG.
      if (tok == arch.end_token_id) return false;
      return true;
    }
    return false;
  }

  static int32_t common_prefix_len(std::span<const int32_t> a,
                                   std::span<const int32_t> b) noexcept {
    const std::size_t lim = std::min(a.size(), b.size());
    std::size_t n = 0;
    while (n < lim && a[n] == b[n]) ++n;
    return static_cast<int32_t>(n);
  }

  [[nodiscard]] std::chrono::steady_clock::time_point idle_since(const SlotRuntime& s) const noexcept {
    return kps::keel::idle_since(s.last_used_at, s.ttl_s, cfg_.slot_idle_ttl_s);
  }

  // How many tokens of an idle slot's page a call can go on from. A page with more time than the call gives is not its
  // own to shorten; but where the page `goes_anyway`, because the call takes this slot, it may as well go on from it.
  int32_t reusable_prefix(const SlotRuntime& s, const LaneTask& task, bool goes_anyway = false) const {
    if (!task.req.cache_prompt || s.cached_scope_key != task.scope_key ||
        s.cached_tokens.empty() ||
        !(goes_anyway || kps::keel::may_take_over(task.req.cache_ttl_s, s.ttl_s, cfg_.slot_idle_ttl_s))) {
      return 0;
    }
    const int32_t lcp = std::min<int32_t>(
        common_prefix_len(s.cached_tokens, task.prompt_tokens),
        static_cast<int32_t>(task.prompt_tokens.size()) - 1);
    if (lcp <= 0) return 0;
    if (!backend_.slot_state(s.id).swa.whole_at(lcp, backend_.arch().sliding_window)) return 0;
    return lcp;
  }

  // Since when a page counts as idle where its time could run out: not at all where its caller came back in time and
  // waits for his turn.
  std::chrono::steady_clock::time_point idle_since_unasked(const SlotRuntime& s, std::chrono::steady_clock::time_point now) {
    const auto since = idle_since(s);
    if (now - since < std::chrono::seconds(cfg_.slot_idle_ttl_s)) return since;
    std::lock_guard<std::mutex> lock(queue_mu_);
    const bool asked_for = std::any_of(pending_queue_.begin(), pending_queue_.end(), [&](const auto& task) {
      return !task->is_cancelled() && task->arrived_at - since < std::chrono::seconds(cfg_.slot_idle_ttl_s) &&
             (task->req.id_slot < 0 || task->req.id_slot == s.id) && reusable_prefix(s, *task) > 0;
    });
    return asked_for ? now : since;
  }

  // Choose an idle slot: pinned id_slot, else by SlotChoice over the pages of this scope.
  int32_t pick_idle_slot(const LaneTask& task, int32_t& out_prefix_match) const {
    out_prefix_match = 0;
    if (task.req.id_slot >= 0) {
      const auto& s = *slots_[static_cast<std::size_t>(task.req.id_slot)];
      if (s.phase != SlotPhase::Idle) return -1;
      out_prefix_match = reusable_prefix(s, task, /*goes_anyway=*/true);
      return s.id;
    }

    SlotChoice choice(task.first_message_end, backend_.arch().swa_ring);
    for (const auto& sp : slots_) {
      const auto& s = *sp;
      if (s.phase != SlotPhase::Idle) continue;
      choice.offer({s.id, static_cast<int32_t>(s.cached_tokens.size()), reusable_prefix(s, task), in_order(idle_since(s)),
                    /*less_time=*/idle_since(s) != s.last_used_at});
    }
    out_prefix_match = choice.shared();
    const int32_t id = choice.slot();
    if (id >= 0 && out_prefix_match == 0) {
      const auto& s = *slots_[static_cast<std::size_t>(id)];
      const int32_t shared = reusable_prefix(s, task, /*goes_anyway=*/true);
      if (choice.continues(shared, static_cast<int32_t>(s.cached_tokens.size()))) out_prefix_match = shared;
    }
    return id;
  }

  std::unique_ptr<kps::keel::NativeToolGrammarOwner> make_tool_constraint(
      const HearthChatCompletionRequest& req) const {
    if (!cfg_.enable_tool_grammar || !tool_vocab_) return nullptr;
    if (req.tools.empty() && req.tool_choice.mode != HearthToolChoiceMode::None) {
      return nullptr;
    }
    kps::keel::ToolChoicePolicy policy = kps::keel::ToolChoicePolicy::Auto;
    switch (req.tool_choice.mode) {
      case HearthToolChoiceMode::Auto: policy = kps::keel::ToolChoicePolicy::Auto; break;
      case HearthToolChoiceMode::Required: policy = kps::keel::ToolChoicePolicy::Required; break;
      case HearthToolChoiceMode::Named: policy = kps::keel::ToolChoicePolicy::Named; break;
      case HearthToolChoiceMode::None: policy = kps::keel::ToolChoicePolicy::None; break;
    }
    std::vector<kps::keel::ToolGrammarSpec> specs;
    specs.reserve(req.tools.size());
    for (const auto& t : req.tools) {
      kps::keel::ToolGrammarSpec sp;
      sp.name = t.name;
      sp.schema_json = t.parameters_json.empty() ? std::string("{}") : t.parameters_json;
      specs.push_back(std::move(sp));
    }
    auto compiled = tool_grammar_cache_.get_or_compile(
        kps::keel::ToolGrammarFamily::Harmony,
        policy,
        req.tool_choice.named_function,
        specs);
    return std::make_unique<kps::keel::NativeToolGrammarOwner>(tool_vocab_, std::move(compiled));
  }

  std::unique_ptr<kps::keel::NativeVellumSampler> make_sampler(
      const HearthChatCompletionRequest& req,
      bool& out_fallback_budget,
      kps::keel::NativeToolConstraint* tool_constraint = nullptr) const {
    out_fallback_budget = false;
    kps::keel::VellumSamplerParams p;
    p.temperature = req.temperature;
    p.top_k = req.top_k;
    p.top_p = req.top_p;
    p.min_p = req.min_p;
    p.seed = req.seeded ? req.seed : 0x5EED12345678ULL;

    if (req.reasoning_budget_tokens >= 0) {
      // Configure VellumReasoningBudgetFsm to force Harmony channel transition:
      //   start  = <|channel|> + "analysis" + <|message|>
      //   end    = <|end|>
      //   forced = <|end|> + <|start|> + "assistant" + <|channel|> + "final" + <|message|>
      auto find_sp = [&](const char* lit) -> std::optional<uint32_t> {
        const auto it = tokenizer_.piece_to_id.find(lit);
        if (it == tokenizer_.piece_to_id.end()) return std::nullopt;
        return static_cast<uint32_t>(it->second);
      };
      const auto tok_channel = find_sp("<|channel|>");
      const auto tok_message = find_sp("<|message|>");
      const auto tok_end = find_sp("<|end|>");
      const auto tok_start = find_sp("<|start|>");
      const auto ids_analysis = kps::keel::encode_text(tokenizer_, "analysis", false);
      const auto ids_assistant = kps::keel::encode_text(tokenizer_, "assistant", false);
      const auto ids_final = kps::keel::encode_text(tokenizer_, "final", false);

      if (tok_channel && tok_message && tok_end && tok_start &&
          !ids_analysis.empty() && !ids_assistant.empty() && !ids_final.empty()) {
        p.reasoning_budget_tokens = req.reasoning_budget_tokens;
        if (req.reasoning_budget_tokens == 0) {
          p.reasoning_single_use = false;
        }
        p.reasoning_start_tokens.push_back(*tok_channel);
        for (auto id : ids_analysis) p.reasoning_start_tokens.push_back(static_cast<uint32_t>(id));
        p.reasoning_start_tokens.push_back(*tok_message);

        p.reasoning_end_tokens.push_back(*tok_end);

        p.reasoning_forced_tokens.push_back(*tok_end);
        p.reasoning_forced_tokens.push_back(*tok_start);
        for (auto id : ids_assistant) p.reasoning_forced_tokens.push_back(static_cast<uint32_t>(id));
        p.reasoning_forced_tokens.push_back(*tok_channel);
        for (auto id : ids_final) p.reasoning_forced_tokens.push_back(static_cast<uint32_t>(id));
        p.reasoning_forced_tokens.push_back(*tok_message);
        p.reasoning_single_use = true;
      } else {
        out_fallback_budget = true;
      }
    }

    return std::make_unique<kps::keel::NativeVellumSampler>(
        static_cast<std::size_t>(backend_.arch().vocab_size), std::move(p), tool_constraint);
  }

  bool admit_task_to_slot(SlotRuntime& s, std::shared_ptr<LaneTask> task, int32_t prefix_match) {
    std::string err;
    if (prefix_match > 0) {
      if (static_cast<int32_t>(s.cached_tokens.size()) > prefix_match) {
        if (!backend_.rollback_slot(s.id, prefix_match, err)) {
          // Fall back to full reset if rollback fails.
          prefix_match = 0;
        }
      }
    }
    if (prefix_match == 0) {
      const uint64_t new_scope = alloc_scope_id();
      if (!backend_.reset_slot(s.id, new_scope, err)) {
        task->finish_error(500, "backend reset_slot failed: " + err);
        return false;
      }
      s.scope_id = new_scope;
      s.cached_tokens.clear();
      s.cached_scope_key.clear();
    }

    const int32_t prompt_len = static_cast<int32_t>(task->prompt_tokens.size());
    const int32_t ctx_room = std::max<int32_t>(1, cfg_.max_ctx_per_slot - prompt_len);
    const int32_t requested_max = task->req.max_tokens > 0 ? task->req.max_tokens : cfg_.default_max_tokens;

    s.task = std::move(task);
    s.lease_generation = next_lease_gen_.fetch_add(1, std::memory_order_relaxed);
    s.phase = SlotPhase::Prefill;
    s.prompt_len = prompt_len;
    s.cached_prefix_len = prefix_match;
    s.prefill_pos = prefix_match;
    s.kv_len = prefix_match;
    s.generated_tokens = 0;
    s.max_new_tokens = std::min(requested_max, ctx_room);
    s.pending_input_token = -1;
    s.history = s.task->prompt_tokens;
    s.use_fallback_reasoning_budget = false;
    s.fallback_analysis_tokens = 0;
    s.sampler.reset();
    s.tool_constraint = make_tool_constraint(s.task->req);
    s.sampler = make_sampler(
        s.task->req, s.use_fallback_reasoning_budget, s.tool_constraint.get());
    s.parser = HearthHarmonyStreamParser("call_" + std::to_string(s.task->request_id) + "_");
    // Preserve prior turn n-grams on warm same-scope return; only index new prompt suffix.
    if (prefix_match == 0) s.local_ngram.clear();
    drafter_.index_range(s.local_ngram, s.history, static_cast<std::size_t>(prefix_match), s.task->req.cache_prompt);
    if (s.task->req.cache_prompt) {
      drafter_.publish_shared_span(s.history, 0u);
    }
    s.shared_pub_pos = s.history.size();
    s.draft_proposed = 0;
    s.draft_accepted = 0;
    s.draft_hit_streak = 0;
    s.draft_miss_streak = 0;
    s.draft_cooldown = 0;
    s.t_start = std::chrono::steady_clock::now();
    s.t_prefill_done = s.t_start;
    s.sse_role_emitted = false;
    s.streamed_tool_index = 0;

    s.stop_holdback_bytes = 0;
    for (const auto& st : s.task->req.stop) {
      if (st.size() > 1 && st.size() - 1 > s.stop_holdback_bytes) {
        s.stop_holdback_bytes = st.size() - 1;
      }
    }
    return true;
  }

  void flush_sse_deltas(SlotRuntime& s, bool is_final_flush) {
    if (!s.task || !s.task->req.stream) return;
    const std::string r_delta = s.parser.take_reasoning_delta();
    if (!r_delta.empty()) {
      s.task->push_sse(sse_chunk(*s.task, "{\"reasoning_content\":" + hearth_json::quote(r_delta) + "}", "null"));
    }
    const std::string c_delta = s.parser.take_content_delta(is_final_flush ? 0 : s.stop_holdback_bytes);
    if (!c_delta.empty()) {
      s.task->push_sse(sse_chunk(*s.task, "{\"content\":" + hearth_json::quote(c_delta) + "}", "null"));
    }
    const auto new_tools = s.parser.take_new_tool_calls();
    for (const auto& tc : new_tools) {
      const int32_t idx = s.streamed_tool_index++;
      std::string delta = "{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                          ",\"id\":" + hearth_json::quote(tc.id) +
                          ",\"type\":\"function\",\"function\":{\"name\":" + hearth_json::quote(tc.name) +
                          ",\"arguments\":" + hearth_json::quote(tc.arguments_json) + "}}]}";
      s.task->push_sse(sse_chunk(*s.task, delta, "null"));
    }
  }

  // Feed one accepted generated token into slot history, drafter, parser, and SSE.
  // Returns true if generation should continue, false if a stop condition was hit.
  bool on_generated_token(SlotRuntime& s, int32_t tok, std::string& finish_reason_out) {
    const std::size_t new_pos = s.history.size();
    s.history.push_back(tok);
    ++s.generated_tokens;

    const bool was_final = s.parser.in_final();
    const std::string piece = kps::keel::token_to_piece(tokenizer_, static_cast<uint64_t>(tok), /*special=*/true);
    if (!piece.empty()) {
      s.parser.feed(piece);
    }
    // Publish contiguous spans into shared_corpus_ (exact 12-gram verified inside analysis,
    // 6-gram verified outside) only when cache_prompt is allowed; keep local_ngram final-only.
    if (!s.parser.in_analysis()) {
      drafter_.index_position(s.local_ngram, s.history, new_pos, s.task->req.cache_prompt);
    }
    if (s.task->req.cache_prompt && s.history.size() >= s.shared_pub_pos + 32u) {
      const std::size_t start = (s.shared_pub_pos > 12u) ? (s.shared_pub_pos - 12u) : 0u;
      const std::span<const int32_t> chunk(s.history.data() + start, s.history.size() - start);
      drafter_.publish_shared_span(chunk, s.shared_pub_pos - start);
      s.shared_pub_pos = s.history.size();
    }
    if (!was_final && s.parser.in_final()) {
      // Entering final channel after cold analysis: immediately unlock speculative drafting.
      s.draft_cooldown = 0;
      s.draft_miss_streak = 0;
    }

    // Check stop sequences against accumulated visible content.
    bool stop_seq_hit = false;
    if (!s.task->req.stop.empty() && !s.parser.content().empty()) {
      const auto& content = s.parser.content();
      for (const auto& st : s.task->req.stop) {
        if (!st.empty() && content.size() >= st.size() &&
            content.compare(content.size() - st.size(), st.size(), st) == 0) {
          s.parser.trim_content_tail(st.size());
          stop_seq_hit = true;
          break;
        }
      }
    }

    flush_sse_deltas(s, /*is_final_flush=*/false);

    if (stop_seq_hit) {
      finish_reason_out = "stop";
      return false;
    }

    if (!s.task->req.ignore_eos && is_eog_token(tok)) {
      finish_reason_out = (!s.parser.tool_calls().empty() || s.parser.ended_with_call()) ? "tool_calls" : "stop";
      return false;
    }

    if (s.use_fallback_reasoning_budget && s.parser.in_analysis() &&
        s.task->req.reasoning_budget_tokens >= 0) {
      if (++s.fallback_analysis_tokens > s.task->req.reasoning_budget_tokens) {
        finish_reason_out = "length";
        return false;
      }
    }

    if (s.generated_tokens >= s.max_new_tokens) {
      finish_reason_out = !s.parser.tool_calls().empty() ? "tool_calls" : "length";
      return false;
    }

    return true;
  }

  void complete_slot(SlotRuntime& s, std::string finish_reason, bool retain_cache) {
    s.parser.finish(/*is_partial=*/false);
    flush_sse_deltas(s, /*is_final_flush=*/true);

    if (!s.parser.tool_calls().empty() && finish_reason == "stop") {
      finish_reason = "tool_calls";
    }

    const auto now = std::chrono::steady_clock::now();
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(s.t_prefill_done - s.t_start).count();
    const double predicted_ms =
        std::chrono::duration<double, std::milli>(now - s.t_prefill_done).count();

    // Flush final generated tail into the shared corpus bank (only if cache_prompt allowed).
    if (s.task && s.task->req.cache_prompt && s.history.size() > s.shared_pub_pos) {
      const std::size_t start = (s.shared_pub_pos > 12u) ? (s.shared_pub_pos - 12u) : 0u;
      const std::span<const int32_t> tail(s.history.data() + start, s.history.size() - start);
      drafter_.publish_shared_span(tail, s.shared_pub_pos - start);
      s.shared_pub_pos = s.history.size();
    }

    auto task = std::move(s.task);
    task->content = s.parser.content();
    task->reasoning_content = s.parser.reasoning_content();
    task->tool_calls = s.parser.tool_calls();
    task->finish_reason = std::move(finish_reason);
    task->prompt_tokens_count = s.prompt_len;
    task->cached_tokens_count = s.cached_prefix_len;
    task->completion_tokens_count = s.generated_tokens;
    task->draft_proposed = s.draft_proposed;
    task->draft_accepted = s.draft_accepted;
    task->prompt_ms = prompt_ms;
    task->predicted_ms = predicted_ms;

    std::string final_sse;
    if (task->req.stream) {
      const std::string usage =
          ",\"usage\":{\"prompt_tokens\":" + std::to_string(task->prompt_tokens_count) +
          ",\"completion_tokens\":" + std::to_string(task->completion_tokens_count) +
          ",\"total_tokens\":" + std::to_string(task->prompt_tokens_count + task->completion_tokens_count) +
          ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(task->cached_tokens_count) + "}}";
      final_sse = sse_chunk(*task, "{}", hearth_json::quote(task->finish_reason), usage) + "data: [DONE]\n\n";
    }
    task->finish_success(std::move(final_sse));

    // Prefix cache custody: retain exact KV-resident prefix [0 .. kv_len) under
    // the owner's scope_key if cache_prompt was enabled.
    if (retain_cache && cfg_.slot_idle_ttl_s != 0 && task->req.cache_prompt && s.kv_len > 0 &&
        s.kv_len <= static_cast<int32_t>(s.history.size())) {
      s.cached_scope_key = task->scope_key;
      s.cached_tokens.assign(s.history.begin(), s.history.begin() + s.kv_len);
      s.ttl_s = task->req.cache_ttl_s;
      s.last_used_at = cfg_.now();
    } else {
      std::string err;
      const uint64_t new_scope = alloc_scope_id();
      (void)backend_.reset_slot(s.id, new_scope, err);
      s.scope_id = new_scope;
      s.cached_scope_key.clear();
      s.cached_tokens.clear();
      s.last_used_at = {};
    }

    if (s.tool_constraint) {
      const uint64_t fires = s.tool_constraint->mask_fire_count();
      const bool released = s.tool_constraint->is_released();
      if (fires > 0) {
        total_tool_grammar_mask_fires_.fetch_add(fires, std::memory_order_relaxed);
      }
      if (fires > 0 || released) {
        const std::string diag = (released || fires >= 16) ? s.tool_constraint->diagnostic_state() : std::string();
        std::fprintf(stderr,
                     "annul_hearth_serve: [tool-grammar] req=%llu mask_fires=%llu released=%d reason=%s%s%s\n",
                     static_cast<unsigned long long>(task->request_id),
                     static_cast<unsigned long long>(fires),
                     released ? 1 : 0,
                     released ? s.tool_constraint->release_reason() : "none",
                     diag.empty() ? "" : " ",
                     diag.c_str());
      }
    }

    s.phase = SlotPhase::Idle;
    s.sampler.reset();
    s.tool_constraint.reset();
    s.history.clear();
    s.pending_input_token = -1;
    s.kv_len = static_cast<int32_t>(s.cached_tokens.size());
  }

  void abort_slot(SlotRuntime& s, int status, std::string reason, bool is_cancel) {
    auto task = std::move(s.task);
    if (task) {
      std::string err_sse;
      if (task->req.stream && !is_cancel) {
        err_sse = "data: " + format_error_json(reason, "stream_error") + "\n\ndata: [DONE]\n\n";
      }
      task->finish_error(status, std::move(reason), std::move(err_sse));
    }
    std::string err;
    const uint64_t new_scope = alloc_scope_id();
    (void)backend_.reset_slot(s.id, new_scope, err);
    s.scope_id = new_scope;
    s.cached_scope_key.clear();
    s.cached_tokens.clear();
    s.last_used_at = {};
    s.phase = SlotPhase::Idle;
    s.sampler.reset();
    s.tool_constraint.reset();
    s.history.clear();
    s.pending_input_token = -1;
    s.kv_len = 0;
  }

  void publish_snapshots() {
    std::lock_guard<std::mutex> lock(snapshot_mu_);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      const auto& s = *slots_[i];
      const auto bs = backend_.slot_state(s.id);
      auto& out = snapshots_[i];
      out.id = s.id;
      out.is_processing = (s.phase != SlotPhase::Idle);
      out.state = (s.phase == SlotPhase::Idle) ? "idle"
                  : (s.phase == SlotPhase::Prefill) ? "prefill"
                                                    : "decode";
      out.n_ctx = bs.max_ctx > 0 ? bs.max_ctx : cfg_.max_ctx_per_slot;
      out.n_past = bs.seq_len;
      out.scope_id = s.scope_id;
      out.kv_pages_resident = bs.kv_pages_resident;
      out.prompt_tokens = (s.phase != SlotPhase::Idle) ? s.prompt_len : static_cast<int32_t>(s.cached_tokens.size());
      out.generated_tokens = (s.phase != SlotPhase::Idle) ? s.generated_tokens : 0;
      out.draft_proposed = s.draft_proposed;
      out.draft_accepted = s.draft_accepted;
      out.request_id = (s.phase != SlotPhase::Idle && s.task) ? s.task->request_id : 0;
      out.lease_generation = (s.phase != SlotPhase::Idle) ? s.lease_generation : 0;
      out.task_id = (s.phase != SlotPhase::Idle && s.task) ? s.task->task_id : 0;
      out.active_task = (s.phase != SlotPhase::Idle) ? s.task : std::shared_ptr<LaneTask>{};
    }
  }

  void scheduler_loop() {
    const auto& arch = backend_.arch();
    const int32_t vocab_size = arch.vocab_size;
    const int32_t max_safe_chunk = std::max<int32_t>(
        1, std::min<int32_t>(cfg_.prefill_chunk_size, arch.swa_ring - arch.sliding_window));

    while (true) {
      // 1. Handle explicit idle cache reclaim requests + TTL / RAM-pressure eviction.
      if (reclaim_idle_caches_.exchange(false, std::memory_order_acq_rel)) {
        for (auto& sp : slots_) {
          if (sp->phase == SlotPhase::Idle && !sp->cached_tokens.empty()) {
            reset_cached_slot(*sp);
          }
        }
        drafter_.clear_shared();
      } else if (cfg_.slot_idle_ttl_s > 0 || cfg_.min_free_ram_mib > 0) {
        const auto now = cfg_.now();
        const auto rr = run_idle_reclaim(
            slots_,
            cfg_.slot_idle_ttl_s,
            cfg_.min_free_ram_mib,
            now,
            [](const SlotRuntime& s) { return s.phase == SlotPhase::Idle && !s.cached_tokens.empty(); },
            [&](const SlotRuntime& s) { return idle_since_unasked(s, now); },
            [this](const SlotRuntime& s) { return in_order(idle_since(s)); },
            [this](SlotRuntime& s) {
              reset_cached_slot(s);
              return true;
            });
        if (rr.pressure_evictions > 0) {
          pressure_evictions_.fetch_add(rr.pressure_evictions, std::memory_order_relaxed);
        }
      }

      // 2. Abort any cancelled active slots immediately.
      int32_t active_count = 0;
      for (auto& sp : slots_) {
        if (sp->phase != SlotPhase::Idle) {
          if (sp->task->is_cancelled()) {
            abort_slot(*sp, 499, "request cancelled", /*is_cancel=*/true);
          } else {
            ++active_count;
          }
        }
      }

      // 3. Admit queued tasks into idle slots.
      {
        std::unique_lock<std::mutex> lock(queue_mu_);
        // Drop cancelled tasks from queue.
        for (auto it = pending_queue_.begin(); it != pending_queue_.end();) {
          if ((*it)->is_cancelled()) {
            (*it)->finish_error(499, "request cancelled");
            it = pending_queue_.erase(it);
          } else {
            ++it;
          }
        }

        if (stop_requested_.load(std::memory_order_acquire)) {
          while (!pending_queue_.empty()) {
            auto t = std::move(pending_queue_.front());
            pending_queue_.pop_front();
            t->finish_error(503, "HearthServer shutting down");
          }
          lock.unlock();
          for (auto& sp : slots_) {
            if (sp->phase != SlotPhase::Idle) {
              abort_slot(*sp, 503, "HearthServer shutting down", /*is_cancel=*/false);
            }
          }
          publish_snapshots();
          return;
        }

        // Try to admit queued tasks (preserving FIFO among tasks whose slot is ready).
        // Never hold a std::deque iterator across lock.unlock() because concurrent
        // HTTP threads push_back() onto pending_queue_ and invalidate deque iterators!
        while (true) {
          int32_t chosen_slot = -1;
          int32_t chosen_prefix = 0;
          std::shared_ptr<LaneTask> chosen_task;
          for (auto it = pending_queue_.begin(); it != pending_queue_.end(); ++it) {
            int32_t prefix_match = 0;
            const int32_t slot_id = pick_idle_slot(**it, prefix_match);
            if (slot_id < 0) {
              if ((*it)->req.id_slot >= 0) {
                continue;  // Pinned slot busy; allow other tasks to proceed.
              }
              break;  // All slots busy.
            }
            chosen_slot = slot_id;
            chosen_prefix = prefix_match;
            chosen_task = std::move(*it);
            pending_queue_.erase(it);
            break;
          }
          if (!chosen_task) break;
          lock.unlock();
          if (admit_task_to_slot(
                  *slots_[static_cast<std::size_t>(chosen_slot)],
                  std::move(chosen_task),
                  chosen_prefix)) {
            ++active_count;
          }
          lock.lock();
        }

        if (active_count == 0) {
          publish_snapshots();
          bool has_cached = false;
          for (const auto& sp : slots_) {
            if (sp->phase == SlotPhase::Idle && !sp->cached_tokens.empty()) {
              has_cached = true;
              break;
            }
          }
          auto wake_pred = [&] {
            return stop_requested_.load(std::memory_order_acquire) ||
                   !pending_queue_.empty() ||
                   reclaim_idle_caches_.load(std::memory_order_acquire);
          };
          if (has_cached && (cfg_.slot_idle_ttl_s > 0 || cfg_.min_free_ram_mib > 0)) {
            sched_cv_.wait_for(lock, std::chrono::seconds(1), wake_pred);
          } else {
            sched_cv_.wait(lock, wake_pred);
          }
          continue;
        }
      }

      // 4. Build ONE unified HearthMixedFrame combining all active decode lanes
      //    (each with ragged 1..1+draft_max verify rows) + chunked prefill lanes.
      kps::keel::HearthMixedFrame frame{};
      std::array<SlotRuntime*, kps::keel::kHearthMaxDecodeOwners> decode_slots{};
      std::array<SlotRuntime*, kps::keel::kHearthMaxPrefillOwners> prefill_slots{};

      int32_t active_decode_lanes = 0;
      for (const auto& sp : slots_) {
        if (sp->phase == SlotPhase::Decode) ++active_decode_lanes;
      }

      for (auto& sp : slots_) {
        auto& s = *sp;
        if (s.phase != SlotPhase::Decode) continue;
        if (frame.decode_owners >= kps::keel::kHearthMaxDecodeOwners) break;

        s.draft_buf.clear();
        const bool forced_active = s.sampler && s.sampler->reasoning_fsm().forced_token().has_value();
        const int32_t rem_gen = s.max_new_tokens - s.generated_tokens;
        const int32_t rem_ctx = cfg_.max_ctx_per_slot - s.kv_len - 1;
        const int32_t conc_draft_cap =
            (active_decode_lanes <= 2) ? std::min<int32_t>(cfg_.draft_max, 15)
            : (active_decode_lanes <= 8) ? std::min<int32_t>(cfg_.draft_max, 12)
            : (s.draft_hit_streak >= 2) ? std::min<int32_t>(cfg_.draft_max, 24)
            : (s.draft_hit_streak >= 1) ? std::min<int32_t>(cfg_.draft_max, 16)
                                        : std::min<int32_t>(cfg_.draft_max, 10);
        int32_t max_draft_now = std::min<int32_t>(
            conc_draft_cap,
            std::min<int32_t>(std::max<int32_t>(0, rem_gen - 1), std::max<int32_t>(0, rem_ctx)));

        // Universal MoE speculative cost guard across ALL concurrencies (C=1..28):
        //   - Concurrency-adaptive cap: C<=2 caps at 15 (M<=16 WMMA16 sweet spot),
        //     C=3..8 caps at 12, C>=9 probes 16 and ramps to 24 on active hit_streak.
        //   - Inside Harmony <|channel|>analysis, skip speculative drafting unless >=10-tok match.
        //   - Outside analysis, accept verified k>=6 matches from EITHER local or shared corpus bank,
        //     or k>=4 during an active warm hit_streak so cold prose stays pure AR while warm returns
        //     and concurrent cohorts immediately hit high-precision verbatim slices.
        if (drafter_.enabled() && !forced_active && max_draft_now > 0) {
          int32_t first_match_k = 0;
          bool first_match_local = false;
          drafter_.propose(
              s.local_ngram,
              s.history,
              max_draft_now,
              vocab_size,
              s.draft_buf,
              [&](int32_t tok) { return !s.task->req.ignore_eos && is_eog_token(tok); },
              &first_match_k,
              &first_match_local);
          if (s.parser.in_analysis()) {
            if (first_match_k >= 10) {
              s.draft_cooldown = 0;
              s.draft_miss_streak = 0;
            } else {
              if (s.draft_cooldown > 0) --s.draft_cooldown;
              s.draft_buf.clear();
            }
          } else {
            if (first_match_k >= 6 || (s.draft_hit_streak > 0 && first_match_k >= 4)) {
              s.draft_cooldown = 0;
              s.draft_miss_streak = 0;
            } else {
              if (s.draft_cooldown > 0) --s.draft_cooldown;
              s.draft_buf.clear();
            }
          }
          if (s.tool_constraint && !s.draft_buf.empty() && s.tool_constraint->is_active()) {
            const std::size_t legal_n = s.tool_constraint->filter_draft_prefix(s.draft_buf);
            s.draft_buf.resize(legal_n);
          }
        } else if (s.draft_cooldown > 0) {
          --s.draft_cooldown;
        }

        s.step_n_draft = static_cast<int32_t>(s.draft_buf.size());
        s.span_tokens.clear();
        s.span_tokens.reserve(static_cast<std::size_t>(1 + s.step_n_draft));
        s.span_tokens.push_back(s.pending_input_token);
        for (int32_t dt : s.draft_buf) s.span_tokens.push_back(dt);

        auto& span = frame.decode[static_cast<std::size_t>(frame.decode_owners)];
        span.slot = s.id;
        span.first_pos = s.kv_len;
        span.n_rows = static_cast<int32_t>(s.span_tokens.size());
        span.tokens = s.span_tokens;
        span.emit_all_logits = true;
        span.adapter_id = s.task ? s.task->adapter_id : 0;
        decode_slots[static_cast<std::size_t>(frame.decode_owners)] = &s;
        ++frame.decode_owners;
      }

      const int32_t prefill_budget_cap =
          (frame.decode_owners > 0) ? kps::keel::kHearthMaxMixedPrefillRows
                                    : kps::keel::kHearthMaxPurePrefillRows;
      int32_t prefill_budget_rem = prefill_budget_cap;
      const int32_t n_slots = static_cast<int32_t>(slots_.size());

      for (int32_t offset = 0; offset < n_slots && prefill_budget_rem > 0; ++offset) {
        if (frame.prefill_owners >= kps::keel::kHearthMaxPrefillOwners) break;
        const int32_t idx = (prefill_rr_cursor_ + offset) % n_slots;
        auto& s = *slots_[static_cast<std::size_t>(idx)];
        if (s.phase != SlotPhase::Prefill) continue;

        const int32_t remaining = s.prompt_len - s.prefill_pos;
        if (remaining <= 0) continue;
        const int32_t chunk = std::min<int32_t>(remaining, std::min<int32_t>(max_safe_chunk, prefill_budget_rem));
        if (chunk <= 0) continue;

        auto& span = frame.prefill[static_cast<std::size_t>(frame.prefill_owners)];
        span.slot = s.id;
        span.first_pos = s.prefill_pos;
        span.n_rows = chunk;
        span.tokens = std::span<const int32_t>(
            s.task->prompt_tokens.data() + s.prefill_pos, static_cast<std::size_t>(chunk));
        span.emit_last_logit = (s.prefill_pos + chunk == s.prompt_len);
        span.adapter_id = s.task ? s.task->adapter_id : 0;
        prefill_slots[static_cast<std::size_t>(frame.prefill_owners)] = &s;
        ++frame.prefill_owners;
        prefill_budget_rem -= chunk;
      }
      if (n_slots > 0) {
        prefill_rr_cursor_ = (prefill_rr_cursor_ + 1) % n_slots;
      }

      if (frame.decode_owners == 0 && frame.prefill_owners == 0) {
        continue;
      }

      // 5. Publish active slot snapshots before emitting initial SSE role frames
      //    or dispatching GPU work so /health and /slots never lag behind SSE output.
      publish_snapshots();
      for (int32_t i = 0; i < frame.prefill_owners; ++i) {
        auto& s = *prefill_slots[static_cast<std::size_t>(i)];
        if (s.task && s.task->req.stream && !s.sse_role_emitted) {
          s.sse_role_emitted = true;
          s.task->push_sse(sse_chunk(*s.task, "{\"role\":\"assistant\"}", "null"));
        }
      }
      static const bool step_trace = []() {
        const char* v = std::getenv("ANNUL_HEARTH_STEP_TRACE");
        return v != nullptr && v[0] == '1';
      }();
      const auto t_fwd0 = step_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      kps::keel::HearthForwardOutput out{};
      std::string err;

      // Stage chunk-local Biweave vision/audio row overrides for any multimodal prefill owner
      // in this frame (exact zero-overhead no-op when no slot carries Biweave media).
      bool staged_biweave = false;
      bool bw_stage_ok = true;
      {
        const int32_t hid = backend_.arch().hidden;
        std::vector<float> f_vis_emb, f_aud_emb;
        std::vector<int32_t> f_vis_rows, f_aud_rows;
        int32_t row_cursor = frame.total_decode_rows();
        for (int32_t i = 0; i < frame.prefill_owners && bw_stage_ok; ++i) {
          auto& s = *prefill_slots[static_cast<std::size_t>(i)];
          const auto& span = frame.prefill[static_cast<std::size_t>(i)];
          if (s.task && s.task->bw_payload.has_media()) {
            if (!s.task->bw_encoded) {
              if (!s.task->bw_payload.clips.empty()) {
                if (!backend_.encode_biweave_clips(
                        s.task->bw_payload.clips, s.task->bw_vis_embeds, err, s.task->scope_key)) {
                  bw_stage_ok = false;
                  break;
                }
              }
              if (!s.task->bw_payload.audio_chunks.empty()) {
                if (!backend_.encode_biweave_audio_chunks(
                        s.task->bw_payload.audio_chunks, s.task->bw_aud_embeds, nullptr, err,
                        s.task->scope_key)) {
                  bw_stage_ok = false;
                  break;
                }
              }
              s.task->bw_encoded = true;
            }
            const int32_t c0 = span.first_pos;
            const int32_t c1 = span.first_pos + span.n_rows;
            const size_t D = static_cast<size_t>(std::max<int32_t>(0, hid));
            for (size_t k = 0; k < s.task->bw_vis_rows.size(); ++k) {
              const int32_t pr = s.task->bw_vis_rows[k];
              if (pr >= c0 && pr < c1 && (k + 1u) * D <= s.task->bw_vis_embeds.size()) {
                f_vis_rows.push_back(row_cursor + (pr - c0));
                const float* src = s.task->bw_vis_embeds.data() + k * D;
                f_vis_emb.insert(f_vis_emb.end(), src, src + D);
              }
            }
            for (size_t k = 0; k < s.task->bw_aud_rows.size(); ++k) {
              const int32_t pr = s.task->bw_aud_rows[k];
              if (pr >= c0 && pr < c1 && (k + 1u) * D <= s.task->bw_aud_embeds.size()) {
                f_aud_rows.push_back(row_cursor + (pr - c0));
                const float* src = s.task->bw_aud_embeds.data() + k * D;
                f_aud_emb.insert(f_aud_emb.end(), src, src + D);
              }
            }
          }
          row_cursor += span.n_rows;
        }
        if (bw_stage_ok && (!f_vis_rows.empty() || !f_aud_rows.empty())) {
          bw_stage_ok = backend_.set_pending_embed_overrides(
              f_vis_emb, f_vis_rows, f_aud_emb, f_aud_rows, err);
          staged_biweave = bw_stage_ok;
        }
      }
      const bool fwd_ok = bw_stage_ok && backend_.forward_mixed_frame(frame, out, err);
      if (staged_biweave) backend_.clear_pending_embed_overrides();
      const auto t_fwd1 = step_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      int32_t trace_emitted = 0, trace_prop = 0, trace_acc = 0;
      const std::size_t expected_floats =
          static_cast<std::size_t>(frame.total_logit_rows()) * static_cast<std::size_t>(vocab_size);
      if (!fwd_ok || out.logits.size() < expected_floats) {
        const std::string msg = fwd_ok ? "backend returned insufficient logits buffer"
                                       : ("backend forward_mixed_frame failed: " + err);
        for (int32_t i = 0; i < frame.decode_owners; ++i) {
          abort_slot(*decode_slots[static_cast<std::size_t>(i)], 500, msg, false);
        }
        for (int32_t i = 0; i < frame.prefill_owners; ++i) {
          abort_slot(*prefill_slots[static_cast<std::size_t>(i)], 500, msg, false);
        }
        publish_snapshots();
        continue;
      }

      // 6. Process decode / ragged speculative verify owners in frame order.
      std::size_t logit_row = 0;
      for (int32_t i = 0; i < frame.decode_owners; ++i) {
        auto& s = *decode_slots[static_cast<std::size_t>(i)];
        const auto& span = frame.decode[static_cast<std::size_t>(i)];
        const std::size_t span_floats =
            static_cast<std::size_t>(span.n_rows) * static_cast<std::size_t>(vocab_size);
        const std::span<const float> slot_logits(
            out.logits.data() + logit_row * static_cast<std::size_t>(vocab_size), span_floats);
        const std::span<const int32_t> slot_argmax =
            (out.argmax_ids.size() >= logit_row + static_cast<std::size_t>(span.n_rows))
                ? out.argmax_ids.subspan(logit_row, static_cast<std::size_t>(span.n_rows))
                : std::span<const int32_t>{};
        logit_row += static_cast<std::size_t>(span.n_rows);

        if (s.task->is_cancelled()) {
          abort_slot(s, 499, "request cancelled", true);
          continue;
        }

        std::string finish_reason;
        bool finished = false;
        HearthDraftVerifySummary summary;
        try {
          summary = drafter_.verify_span(
              *s.sampler,
              slot_logits,
              vocab_size,
              span.first_pos,
              s.draft_buf,
              [&](int32_t tok) {
                const bool cont = on_generated_token(s, tok, finish_reason);
                if (!cont) finished = true;
                return cont;
              },
              slot_argmax);
        } catch (const std::exception& ex) {
          abort_slot(s, 500, std::string("decode sampler exception: ") + ex.what(), false);
          continue;
        }

        s.draft_proposed += static_cast<uint64_t>(summary.n_draft_proposed);
        s.draft_accepted += static_cast<uint64_t>(summary.n_draft_accepted);
        trace_emitted += static_cast<int32_t>(summary.emitted_tokens.size());
        trace_prop += summary.n_draft_proposed;
        trace_acc += summary.n_draft_accepted;
        if (summary.n_draft_proposed > 0) {
          const bool profitable =
              (active_decode_lanes >= 9) ? (summary.n_draft_accepted >= 1)
                                         : (summary.n_draft_accepted >= 2);
          if (profitable) {
            s.draft_hit_streak = std::min<int32_t>(s.draft_hit_streak + 1, 16);
            s.draft_miss_streak = 0;
            s.draft_cooldown = 0;
          } else {
            s.draft_hit_streak = 0;
            s.draft_miss_streak = std::min<int32_t>(s.draft_miss_streak + 1, 6);
            s.draft_cooldown = std::min<int32_t>(32, 2 << std::min<int32_t>(s.draft_miss_streak, 4));
          }
        }
        s.kv_len = summary.valid_kv_len;

        std::string kv_err;
        bool kv_ok = true;
        if (summary.needs_rollback) {
          kv_ok = backend_.rollback_slot(s.id, s.kv_len, kv_err);
        } else {
          kv_ok = backend_.commit_slot(s.id, s.kv_len, kv_err);
        }
        if (!kv_ok) {
          abort_slot(s, 500, "backend KV commit/rollback failed: " + kv_err, false);
          continue;
        }

        if (finished) {
          complete_slot(s, std::move(finish_reason), /*retain_cache=*/true);
        } else {
          s.pending_input_token = s.history.back();
        }
      }

      // 7. Process prefill owners in frame order.
      if (step_trace && frame.decode_owners > 0) {
        const auto t_ver1 = std::chrono::steady_clock::now();
        const double fwd_ms = std::chrono::duration<double, std::milli>(t_fwd1 - t_fwd0).count();
        const double ver_ms = std::chrono::duration<double, std::milli>(t_ver1 - t_fwd1).count();
        std::fprintf(stderr, "[hearth-step] dec_lanes=%d M_dec=%d M_pf=%d fwd=%.1fms ver=%.1fms emit=%d acc=%d/%d\n",
                     frame.decode_owners, frame.total_decode_rows(), frame.total_prefill_rows(),
                     fwd_ms, ver_ms, trace_emitted, trace_acc, trace_prop);
      }
      for (int32_t i = 0; i < frame.prefill_owners; ++i) {
        auto& s = *prefill_slots[static_cast<std::size_t>(i)];
        const auto& span = frame.prefill[static_cast<std::size_t>(i)];

        const float* last_logit_ptr = nullptr;
        int32_t last_argmax_id = -1;
        if (span.emit_last_logit) {
          last_logit_ptr = out.logits.data() + logit_row * static_cast<std::size_t>(vocab_size);
          if (logit_row < out.argmax_ids.size()) {
            last_argmax_id = out.argmax_ids[logit_row];
          }
          ++logit_row;
        }

        if (s.task->is_cancelled()) {
          abort_slot(s, 499, "request cancelled", true);
          continue;
        }

        s.prefill_pos += span.n_rows;
        s.kv_len = s.prefill_pos;
        std::string kv_err;
        if (!backend_.commit_slot(s.id, s.kv_len, kv_err)) {
          abort_slot(s, 500, "backend prefill commit_slot failed: " + kv_err, false);
          continue;
        }

        if (span.emit_last_logit) {
          s.t_prefill_done = std::chrono::steady_clock::now();
          uint32_t first_tok = 0;
          try {
            first_tok =
                (last_argmax_id >= 0 && s.sampler->params().temperature <= 0.0f &&
                 !s.sampler->reasoning_fsm().enabled() &&
                 s.sampler->is_token_allowed_by_constraint(static_cast<uint32_t>(last_argmax_id)))
                    ? static_cast<uint32_t>(last_argmax_id)
                    : s.sampler->sample_logits(last_logit_ptr, static_cast<std::size_t>(vocab_size));
            (void)s.sampler->accept(first_tok, /*apply_constraints=*/true);
          } catch (const std::exception& ex) {
            abort_slot(s, 500, std::string("prefill sampler exception: ") + ex.what(), false);
            continue;
          }

          std::string finish_reason;
          const bool keep_going = on_generated_token(s, static_cast<int32_t>(first_tok), finish_reason);
          if (!keep_going) {
            complete_slot(s, std::move(finish_reason), /*retain_cache=*/true);
          } else {
            s.pending_input_token = static_cast<int32_t>(first_tok);
            s.phase = SlotPhase::Decode;
          }
        }
      }

      publish_snapshots();
    }
  }

  kps::keel::HearthAqlBackend& backend_;
  const kps::keel::TokenizerTable& tokenizer_;
  HearthServerConfig cfg_;
  HearthNgramMapDrafter drafter_;
  std::shared_ptr<const kps::keel::NativeToolGrammarVocab> tool_vocab_;
  mutable kps::keel::NativeToolGrammarCache tool_grammar_cache_;
  std::atomic<uint64_t> total_tool_grammar_mask_fires_{0};
  uint64_t created_epoch_{0};

  std::mutex lifecycle_mu_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  void reset_cached_slot(SlotRuntime& s) noexcept {
    std::string err;
    const uint64_t new_scope = alloc_scope_id();
    (void)backend_.reset_slot(s.id, new_scope, err);
    s.scope_id = new_scope;
    s.cached_tokens.clear();
    s.cached_scope_key.clear();
    s.last_used_at = {};
    s.kv_len = 0;
  }

  std::atomic<bool> reclaim_idle_caches_{false};
  std::atomic<uint64_t> pressure_evictions_{0};
  std::thread scheduler_thread_;

  mutable std::mutex queue_mu_;
  std::condition_variable sched_cv_;
  std::deque<std::shared_ptr<LaneTask>> pending_queue_;

  std::vector<std::unique_ptr<SlotRuntime>> slots_;
  mutable std::mutex snapshot_mu_;
  std::vector<SlotSnapshot> snapshots_;

  int32_t prefill_rr_cursor_{0};
  std::atomic<uint64_t> next_scope_id_{1};
  std::atomic<uint64_t> next_lease_gen_{1};
  std::atomic<uint64_t> next_local_req_id_{1};
  std::atomic<uint64_t> next_task_id_{1};
};

}  // namespace kps::serve
