// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room online O(1)-amortized Suffix Automaton (SAM) speculative drafter
// over token IDs (Blumer et al., 1985), with split-threshold match gating and
// optional owner-scoped cross-session GlobalSamPool.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace kps::serve {

// Split-threshold match policy for Suffix Automaton drafting.
struct SamDraftPolicy {
  int32_t cold_min_match{8};     // cold / prose
  int32_t warm_min_match{6};     // warm / hit-streak / post-[/THINK] structured burst
  int32_t think_min_match{10};   // conservative inside [THINK]
  int32_t min_draft{2};          // minimum draft tokens when preempting standard MTP
  int32_t dflash_min_draft{4};   // higher bar when preempting DFlash-2
  int32_t max_draft_c1{15};
  int32_t max_draft_c2_4{7};
  int32_t max_draft_c5_plus{4};

  [[nodiscard]] int32_t max_draft_for_concurrency(int32_t active_decode_slots) const noexcept {
    if (active_decode_slots <= 1) return max_draft_c1;
    if (active_decode_slots <= 4) return max_draft_c2_4;
    return max_draft_c5_plus;
  }

  [[nodiscard]] int32_t min_match_for(bool in_think, bool warm_or_post_think) const noexcept {
    if (in_think) return think_min_match;
    return warm_or_post_think ? warm_min_match : cold_min_match;
  }
};

// Online Suffix Automaton over int32_t token IDs.
// Supports both:
//   - Self-suffix continuation (propose_self_suffix): O(1) lookup via states_[last_].link
//     for the exact longest suffix of the current history that occurred earlier in history,
//     returning the most recent earlier occurrence's continuation (including periodic overlap).
//   - External query continuation (propose_external_suffix): O(|query_tail|) walk from root
//     against an archived automaton (e.g. GlobalSamPool), never crossing sentinel (-1) tokens.
class SuffixAutomaton {
 public:
  static constexpr int32_t kSentinelToken = -1;
  static constexpr std::size_t kDefaultMaxTokens = 65536u;
  static constexpr int32_t kMaxRecencyWalk = 32;

  explicit SuffixAutomaton(std::size_t max_tokens = kDefaultMaxTokens)
      : max_tokens_(std::max<std::size_t>(256u, max_tokens)) {
    reset();
  }

  void reset() {
    tokens_.clear();
    states_.clear();
    states_.push_back(State{});
    last_ = 0;
  }

  void clear() { reset(); }

  [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
  [[nodiscard]] std::size_t state_count() const noexcept { return states_.size(); }
  [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }

  // Online O(1) amortized extension by one token.
  // Compacts to the newest half of tokens_ if max_tokens_ is exceeded.
  void extend(int32_t tok) {
    if (tokens_.size() >= max_tokens_) {
      compact_tail();
    }
    extend_raw(tok);
  }

  void extend_range(std::span<const int32_t> toks) {
    if (toks.empty()) return;
    if (toks.size() >= max_tokens_) {
      const std::size_t keep = max_tokens_ / 2u;
      const auto tail = toks.subspan(toks.size() - keep);
      reset();
      tokens_.reserve(max_tokens_);
      states_.reserve(std::min<std::size_t>(max_tokens_ * 2u, 131072u));
      for (int32_t t : tail) extend_raw(t);
      return;
    }
    if (tokens_.size() + toks.size() > max_tokens_) {
      compact_tail();
      if (tokens_.size() + toks.size() > max_tokens_) {
        const std::size_t keep = std::min(tokens_.size(), max_tokens_ - toks.size());
        std::vector<int32_t> keep_toks(tokens_.end() - static_cast<std::ptrdiff_t>(keep), tokens_.end());
        reset();
        for (int32_t t : keep_toks) extend_raw(t);
      }
    }
    for (int32_t t : toks) extend_raw(t);
  }

  // Sync automaton to match a monotonically growing history prefix.
  // If history shrunk or diverged at the boundary, rebuilds from the newest tail.
  void sync_history(std::span<const int32_t> history) {
    if (history.size() < synced_history_len_) {
      reset();
      synced_history_len_ = 0;
    } else if (synced_history_len_ > 0 && !tokens_.empty() &&
               history[synced_history_len_ - 1u] != tokens_.back()) {
      reset();
      synced_history_len_ = 0;
    }
    if (history.size() > synced_history_len_) {
      extend_range(history.subspan(synced_history_len_));
      synced_history_len_ = history.size();
    }
  }

  void reset_synced() {
    reset();
    synced_history_len_ = 0;
  }

  // Propose up to max_draft continuation tokens from the longest earlier occurrence
  // of a suffix of the current sequence inside this automaton.
  // Returns number of tokens written to out_drafts; sets out_match_len to the exact match length.
  [[nodiscard]] int32_t propose_self_suffix(
      int32_t min_match,
      int32_t max_draft,
      int32_t vocab_size,
      std::vector<int32_t>& out_drafts,
      int32_t* out_match_len = nullptr,
      const std::function<bool(int32_t)>& is_stop_token = {}) const {
    out_drafts.clear();
    if (out_match_len) *out_match_len = 0;
    if (max_draft <= 0 || tokens_.size() < 2u || last_ <= 0) return 0;

    const int32_t cur_pos = static_cast<int32_t>(tokens_.size()) - 1;
    const int32_t u = states_[static_cast<std::size_t>(last_)].link;
    if (u <= 0) return 0;

    const State& su = states_[static_cast<std::size_t>(u)];
    const int32_t match_len = su.len;
    if (out_match_len) *out_match_len = match_len;
    if (match_len < min_match) return 0;

    const int32_t earlier_end = (su.endpos < cur_pos) ? su.endpos : su.prev_endpos;
    if (earlier_end < 0 || earlier_end >= cur_pos) return 0;

    const int32_t period = cur_pos - earlier_end;
    const int32_t n_tok = static_cast<int32_t>(tokens_.size());
    out_drafts.reserve(static_cast<std::size_t>(max_draft));
    for (int32_t k = 0; k < max_draft; ++k) {
      const int32_t src_pos = earlier_end + 1 + k;
      int32_t next_tok = kSentinelToken;
      if (src_pos < n_tok) {
        next_tok = tokens_[static_cast<std::size_t>(src_pos)];
      } else {
        // Periodic self-overlap continuation (e.g. repeated pattern of period `period`).
        const int32_t rel = src_pos - n_tok;
        if (rel < static_cast<int32_t>(out_drafts.size())) {
          next_tok = out_drafts[static_cast<std::size_t>(rel)];
        } else if (period > 0) {
          next_tok = tokens_[static_cast<std::size_t>(earlier_end + 1 + (k % period))];
        } else {
          break;
        }
      }
      if (next_tok < 0 || (vocab_size > 0 && next_tok >= vocab_size)) break;
      out_drafts.push_back(next_tok);
      if (is_stop_token && is_stop_token(next_tok)) break;
    }
    return static_cast<int32_t>(out_drafts.size());
  }

  // Match the suffix of an external query sequence against this automaton (e.g. GlobalSamPool).
  [[nodiscard]] int32_t propose_external_suffix(
      std::span<const int32_t> query,
      int32_t min_match,
      int32_t max_draft,
      int32_t vocab_size,
      std::vector<int32_t>& out_drafts,
      int32_t* out_match_len = nullptr,
      const std::function<bool(int32_t)>& is_stop_token = {},
      std::size_t max_query_tail = 128u) const {
    out_drafts.clear();
    if (out_match_len) *out_match_len = 0;
    if (max_draft <= 0 || tokens_.empty() || query.empty()) return 0;

    const std::size_t tail_len = std::min(query.size(), max_query_tail);
    const auto tail = query.subspan(query.size() - tail_len);

    int32_t v = 0;
    int32_t l = 0;
    for (int32_t c : tail) {
      if (c < 0) {
        v = 0;
        l = 0;
        continue;
      }
      while (v != -1 && find_edge(v, c) < 0) {
        v = states_[static_cast<std::size_t>(v)].link;
        l = (v == -1) ? 0 : states_[static_cast<std::size_t>(v)].len;
      }
      if (v == -1) {
        v = 0;
        l = 0;
      } else {
        v = find_edge(v, c);
        ++l;
      }
    }

    if (out_match_len) *out_match_len = l;
    if (v <= 0 || l < min_match) return 0;

    const int32_t endpos = states_[static_cast<std::size_t>(v)].endpos;
    const int32_t n_tok = static_cast<int32_t>(tokens_.size());
    if (endpos < 0 || endpos + 1 >= n_tok) return 0;

    out_drafts.reserve(static_cast<std::size_t>(max_draft));
    for (int32_t k = 0; k < max_draft; ++k) {
      const int32_t pos = endpos + 1 + k;
      if (pos >= n_tok) break;
      const int32_t next_tok = tokens_[static_cast<std::size_t>(pos)];
      if (next_tok < 0 || (vocab_size > 0 && next_tok >= vocab_size)) break;
      out_drafts.push_back(next_tok);
      if (is_stop_token && is_stop_token(next_tok)) break;
    }
    return static_cast<int32_t>(out_drafts.size());
  }

 private:
  struct Edge {
    int32_t tok{0};
    int32_t to{-1};
  };

  struct State {
    int32_t len{0};
    int32_t link{-1};
    int32_t endpos{-1};
    int32_t prev_endpos{-1};
    uint8_t n_inline{0};
    std::array<Edge, 4> inline_edges{};
    std::vector<Edge> overflow;
  };

  [[nodiscard]] int32_t find_edge(int32_t st, int32_t tok) const noexcept {
    const State& s = states_[static_cast<std::size_t>(st)];
    for (uint8_t i = 0; i < s.n_inline; ++i) {
      if (s.inline_edges[i].tok == tok) return s.inline_edges[i].to;
    }
    for (const Edge& e : s.overflow) {
      if (e.tok == tok) return e.to;
    }
    return -1;
  }

  void set_edge(int32_t st, int32_t tok, int32_t to) {
    State& s = states_[static_cast<std::size_t>(st)];
    for (uint8_t i = 0; i < s.n_inline; ++i) {
      if (s.inline_edges[i].tok == tok) {
        s.inline_edges[i].to = to;
        return;
      }
    }
    for (Edge& e : s.overflow) {
      if (e.tok == tok) {
        e.to = to;
        return;
      }
    }
    if (s.n_inline < s.inline_edges.size()) {
      s.inline_edges[s.n_inline++] = Edge{tok, to};
    } else {
      s.overflow.push_back(Edge{tok, to});
    }
  }

  void extend_raw(int32_t tok) {
    const int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    const int32_t cur = static_cast<int32_t>(states_.size());
    states_.push_back(State{});
    states_[static_cast<std::size_t>(cur)].len =
        states_[static_cast<std::size_t>(last_)].len + 1;
    states_[static_cast<std::size_t>(cur)].endpos = pos;
    states_[static_cast<std::size_t>(cur)].prev_endpos = -1;

    int32_t p = last_;
    while (p != -1 && find_edge(p, tok) < 0) {
      set_edge(p, tok, cur);
      p = states_[static_cast<std::size_t>(p)].link;
    }

    if (p == -1) {
      states_[static_cast<std::size_t>(cur)].link = 0;
    } else {
      const int32_t q = find_edge(p, tok);
      if (states_[static_cast<std::size_t>(p)].len + 1 ==
          states_[static_cast<std::size_t>(q)].len) {
        states_[static_cast<std::size_t>(cur)].link = q;
      } else {
        const int32_t clone = static_cast<int32_t>(states_.size());
        State cloned = states_[static_cast<std::size_t>(q)];
        cloned.len = states_[static_cast<std::size_t>(p)].len + 1;
        states_.push_back(std::move(cloned));
        while (p != -1 && find_edge(p, tok) == q) {
          set_edge(p, tok, clone);
          p = states_[static_cast<std::size_t>(p)].link;
        }
        states_[static_cast<std::size_t>(q)].link = clone;
        states_[static_cast<std::size_t>(cur)].link = clone;
      }
    }

    // Bounded suffix-link recency update so states_[last_].link always holds the
    // most recent earlier occurrence in prev_endpos (strictly < pos).
    int32_t r = states_[static_cast<std::size_t>(cur)].link;
    for (int32_t step = 0; step < kMaxRecencyWalk && r > 0; ++step) {
      State& sr = states_[static_cast<std::size_t>(r)];
      if (sr.endpos != pos) {
        sr.prev_endpos = sr.endpos;
        sr.endpos = pos;
      }
      r = sr.link;
    }
    last_ = cur;
  }

  void compact_tail() {
    const std::size_t keep = std::min(tokens_.size(), max_tokens_ / 2u);
    std::vector<int32_t> tail(tokens_.end() - static_cast<std::ptrdiff_t>(keep), tokens_.end());
    reset();
    tokens_.reserve(max_tokens_);
    for (int32_t t : tail) extend_raw(t);
  }

  std::size_t max_tokens_{kDefaultMaxTokens};
  std::vector<int32_t> tokens_;
  std::vector<State> states_;
  int32_t last_{0};
  std::size_t synced_history_len_{0};
};

// Owner-scoped cross-session Global Suffix Automaton pool (strictly isolated by scope_key).
class GlobalSamPool {
 public:
  static constexpr std::size_t kDefaultMaxOwners = 8u;
  static constexpr std::size_t kDefaultMaxTokensPerOwner = 65536u;

  explicit GlobalSamPool(std::size_t max_owners = kDefaultMaxOwners,
                         std::size_t max_tokens_per_owner = kDefaultMaxTokensPerOwner)
      : max_owners_(std::max<std::size_t>(1u, max_owners)),
        max_tokens_per_owner_(std::max<std::size_t>(512u, max_tokens_per_owner)) {}

  void ingest(std::span<const int32_t> tokens, const std::string& owner) {
    if (tokens.size() < 4u) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = owners_.find(owner);
    if (it == owners_.end()) {
      if (owners_.size() >= max_owners_) evict_lru_locked();
      auto [ins, ok] = owners_.emplace(owner, OwnerEntry{SuffixAutomaton(max_tokens_per_owner_), ++tick_});
      (void)ok;
      it = ins;
    } else {
      it->second.last_use = ++tick_;
    }
    auto& sam = it->second.sam;
    if (sam.size() > 0u) sam.extend(SuffixAutomaton::kSentinelToken);
    sam.extend_range(tokens);
  }

  [[nodiscard]] int32_t propose(
      std::span<const int32_t> query,
      const std::string& owner,
      int32_t min_match,
      int32_t max_draft,
      int32_t vocab_size,
      std::vector<int32_t>& out_drafts,
      int32_t* out_match_len = nullptr,
      const std::function<bool(int32_t)>& is_stop_token = {}) {
    out_drafts.clear();
    if (out_match_len) *out_match_len = 0;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = owners_.find(owner);
    if (it == owners_.end()) return 0;
    it->second.last_use = ++tick_;
    return it->second.sam.propose_external_suffix(
        query, min_match, max_draft, vocab_size, out_drafts, out_match_len, is_stop_token);
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    owners_.clear();
  }

 private:
  struct OwnerEntry {
    SuffixAutomaton sam;
    uint64_t last_use{0};
  };

  void evict_lru_locked() {
    auto victim = owners_.begin();
    for (auto it = owners_.begin(); it != owners_.end(); ++it) {
      if (it->second.last_use < victim->second.last_use) victim = it;
    }
    if (victim != owners_.end()) owners_.erase(victim);
  }

  std::mutex mu_;
  std::size_t max_owners_{kDefaultMaxOwners};
  std::size_t max_tokens_per_owner_{kDefaultMaxTokensPerOwner};
  uint64_t tick_{0};
  std::unordered_map<std::string, OwnerEntry> owners_;
};

}  // namespace kps::serve
