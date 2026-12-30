// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — stock Dory 2.0 causal multi-token K=1 forward.
//
// Runs a token sequence through the full 52-layer K=1 path, reusing
// per-layer GDP/conv state and per-layer KV history across tokens.
// Conditioning depends only on (loop, budget), not on token position,
// so one conditioning vector serves every token at K=1.
//
// Cache export shape (the Incubator frozen-trunk adapter seam):
//   * GDP layers (23): GdpState per layer —
//       S: [num_value_heads=96][key_dim=64][value_dim=32] floats
//       conv: [conv_kernel-1=3][conv_channels=11264] floats (oldest first)
//   * Full-attention layers (6: 5, 12, 19, 26, 33, 42):
//       k_hist / v_hist: [num_tokens][num_kv_heads=8][head_dim=128] floats
//   * No other positional state exists (no RoPE).
// The maps are keyed by global layer index; an export is a plain
// copy of these two maps plus the token count.
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_stock_conditioned.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

struct Dory2SequenceCache {
  std::map<std::int32_t, GdpState> gdp_states;   // layer -> GDP/conv state
  std::map<std::int32_t, AttnCache> attn_caches; // layer -> KV history
  std::int32_t tokens = 0;
};

// Weight cache: each named tensor is decoded from its shard once and
// reused across every token of a sequence (the per-token drivers
// otherwise re-read the same weights from disk).
class Dory2WeightCache {
 public:
  explicit Dory2WeightCache(std::string shard1, std::string shard2)
      : shard1_(std::move(shard1)), shard2_(std::move(shard2)) {}
  [[nodiscard]] bool get(const std::string& name, ShardTensor& out, std::string& err) {
    const auto it = cache_.find(name);
    if (it != cache_.end()) {
      out = it->second;
      return true;
    }
    ShardTensor t;
    if (!load_bf16_tensor(shard1_, name, t, err) && !load_bf16_tensor(shard2_, name, t, err))
      return false;
    cache_[name] = t;
    out = t;
    return true;
  }
  // StockTensorLoader adapter over this cache.
  [[nodiscard]] StockTensorLoader loader() {
    return [this](const std::string& name, ShardTensor& t, std::string& err) {
      return get(name, t, err);
    };
  }

 private:
  std::string shard1_, shard2_;
  std::map<std::string, ShardTensor> cache_;
};

// LM head: logits = lm_head.weight @ final_hidden (vocab 131072).
[[nodiscard]] inline std::vector<float> stock_lm_head_logits(std::span<const float> hidden,
                                                             std::span<const float> lm_head_w) {
  return gemv_row_major(lm_head_w, hidden, 131072, 3072);
}

// Greedy next-token choice from logits.
[[nodiscard]] inline std::int32_t lm_head_argmax(std::span<const float> logits) {
  std::int32_t best = 0;
  for (std::int32_t i = 1; i < static_cast<std::int32_t>(logits.size()); ++i)
    if (logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(best)]) best = i;
  return best;
}

// One token through the full K=1 path (input -> recurrent -> output),
// updating the sequence cache in place. `embedding` is the token's
// embedding row.
[[nodiscard]] inline bool stock_k1_token_forward(std::span<const float> embedding,
                                                 const StockTensorLoader& load,
                                                 const std::vector<std::string>& layer_types,
                                                 const std::vector<float>& c, Dory2SequenceCache& cache,
                                                 std::span<float> out, float rms_eps, std::string& err) {
  std::vector<float> h_in(3072);
  if (!stock_input_block_forward(embedding, load, layer_types, &cache.gdp_states, &cache.attn_caches,
                                 h_in, nullptr, rms_eps, err))
    return false;
  std::vector<float> rec_out(3072);
  if (!stock_recurrent_k1(h_in, load, layer_types, &cache.gdp_states, &cache.attn_caches, c, rec_out,
                          rms_eps, err))
    return false;
  if (!stock_output_k1(rec_out, load, layer_types, &cache.gdp_states, &cache.attn_caches, c, out, rms_eps,
                       err))
    return false;
  ++cache.tokens;
  return true;
}

// Prefill: run a token sequence from a fresh cache, returning the
// final hidden state after the last token. Per-token final states
// are appended to `per_token` when non-null.
[[nodiscard]] inline bool stock_k1_sequence_forward(
    const std::vector<std::vector<float>>& embeddings, const StockTensorLoader& load,
    const std::vector<std::string>& layer_types, const std::vector<float>& c, Dory2SequenceCache& cache,
    std::vector<std::vector<float>>* per_token, std::span<float> out, float rms_eps, std::string& err) {
  if (embeddings.empty()) {
    err = "stock K=1 sequence needs at least one token";
    return false;
  }
  std::vector<float> last;
  for (const auto& emb : embeddings) {
    std::vector<float> token_out(3072);
    if (!stock_k1_token_forward(emb, load, layer_types, c, cache, token_out, rms_eps, err)) return false;
    if (per_token) per_token->push_back(token_out);
    last = token_out;
  }
  std::copy(last.begin(), last.end(), out.begin());
  return true;
}

}  // namespace kps::keel::dory2
