// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared compact sorted-edge token-ID trie for exact logit masking of allowed
// tool names and channel recipients across OpenAI tool_choice modes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace kps::serve {

enum class ToolChoiceMode : uint8_t { Auto, None, Required, Named };

class ToolNameTrie {
 public:
  ToolNameTrie() { nodes_.emplace_back(); }

  void clear() {
    nodes_.clear();
    nodes_.emplace_back();
  }

  bool empty() const noexcept {
    return nodes_.empty() || (nodes_.size() == 1 && nodes_[0].edges.empty() && !nodes_[0].terminal);
  }

  void add_sequence(std::span<const int32_t> seq, int32_t tag = -1) {
    if (seq.empty()) return;
    if (nodes_.empty()) nodes_.emplace_back();
    int32_t cur = 0;
    for (int32_t tok : seq) {
      if (tok < 0) return;
      auto& edges = nodes_[static_cast<size_t>(cur)].edges;
      auto it = std::lower_bound(
          edges.begin(), edges.end(), tok,
          [](const std::pair<int32_t, int32_t>& e, int32_t t) { return e.first < t; });
      if (it != edges.end() && it->first == tok) {
        cur = it->second;
      } else {
        const int32_t next_id = static_cast<int32_t>(nodes_.size());
        const size_t ins_pos = static_cast<size_t>(it - edges.begin());
        nodes_.emplace_back();
        auto& cur_edges = nodes_[static_cast<size_t>(cur)].edges;
        cur_edges.insert(cur_edges.begin() + static_cast<ptrdiff_t>(ins_pos), {tok, next_id});
        cur = next_id;
      }
    }
    nodes_[static_cast<size_t>(cur)].terminal = true;
    nodes_[static_cast<size_t>(cur)].tag = tag;
  }

  int32_t step(int32_t node, int32_t tok) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return -1;
    const auto& edges = nodes_[static_cast<size_t>(node)].edges;
    auto it = std::lower_bound(
        edges.begin(), edges.end(), tok,
        [](const std::pair<int32_t, int32_t>& e, int32_t t) { return e.first < t; });
    if (it != edges.end() && it->first == tok) return it->second;
    return -1;
  }

  bool is_terminal(int32_t node) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return false;
    return nodes_[static_cast<size_t>(node)].terminal;
  }

  int32_t tag(int32_t node) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return -1;
    return nodes_[static_cast<size_t>(node)].tag;
  }

  // Returns true iff `tok` is an outgoing edge from `node` or present in `extra_allowed`.
  bool is_token_allowed(
      int32_t node,
      int32_t tok,
      std::span<const int32_t> extra_allowed = {}) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size() || tok < 0) return false;
    if (step(node, tok) >= 0) return true;
    for (int32_t e : extra_allowed) {
      if (e == tok) return true;
    }
    return false;
  }

  // Walks a deterministic single-edge chain from `node` until a branch, terminal,
  // or `max_len` tokens. Used to emit zero-cost grammar-forced speculative drafts
  // (e.g. a unique tool name + `[ARGS]` in one verify pass).
  int32_t forced_chain(
      int32_t node,
      std::vector<int32_t>& out,
      int32_t max_len) const {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size() || max_len <= 0) return 0;
    int32_t emitted = 0;
    int32_t cur = node;
    while (emitted < max_len) {
      const auto& nd = nodes_[static_cast<size_t>(cur)];
      if (nd.terminal || nd.edges.size() != 1u) break;
      out.push_back(nd.edges[0].first);
      cur = nd.edges[0].second;
      ++emitted;
    }
    return emitted;
  }

  // Masks every logit whose token ID is not an outgoing edge from `node` (and not
  // in `extra_allowed`) to -inf, preserving exact float values on kept tokens.
  // Returns true iff at least one index in [0, logits.size()) remains unmasked.
  bool mask_logits(
      int32_t node,
      std::span<float> logits,
      std::span<const int32_t> extra_allowed = {}) const {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size() || logits.empty()) return false;
    const auto& edges = nodes_[static_cast<size_t>(node)].edges;
    const int32_t V = static_cast<int32_t>(logits.size());
    bool any_kept = false;
    for (const auto& e : edges) {
      if (e.first >= 0 && e.first < V) {
        any_kept = true;
        break;
      }
    }
    if (!any_kept) {
      for (int32_t t : extra_allowed) {
        if (t >= 0 && t < V) {
          any_kept = true;
          break;
        }
      }
    }
    if (!any_kept) return false;

    float stack_extra[8];
    std::vector<float> heap_extra;
    float* saved_extra = stack_extra;
    if (extra_allowed.size() > 8) {
      heap_extra.resize(extra_allowed.size());
      saved_extra = heap_extra.data();
    }
    for (size_t k = 0; k < extra_allowed.size(); ++k) {
      const int32_t t = extra_allowed[k];
      if (t >= 0 && t < V) saved_extra[k] = logits[static_cast<size_t>(t)];
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    size_t ei = 0;
    while (ei < edges.size() && edges[ei].first < 0) ++ei;
    for (int32_t i = 0; i < V; ++i) {
      if (ei < edges.size() && edges[ei].first == i) {
        ++ei;
      } else {
        logits[static_cast<size_t>(i)] = neg_inf;
      }
    }

    for (size_t k = 0; k < extra_allowed.size(); ++k) {
      const int32_t t = extra_allowed[k];
      if (t >= 0 && t < V) logits[static_cast<size_t>(t)] = saved_extra[k];
    }
    return true;
  }

 private:
  struct Node {
    std::vector<std::pair<int32_t, int32_t>> edges;
    bool terminal{false};
    int32_t tag{-1};
  };
  std::vector<Node> nodes_;
};

}  // namespace kps::serve
