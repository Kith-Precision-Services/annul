// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 multi-shard GGUF v3 mmap reader & strict weight binder
// for Hearth (gpt-oss-120b: 36 layers, alternating SWA-128/Global YaRN RoPE,
// attention sinks, Q8_0 QKV/O/embedding/unembed, MXFP4 128-expert top-4 MoE,
// F32 norms/biases/router). Zero llama.cpp, zero ggml, zero external deps.

#pragma once

#include "kps/keel/hearth_aql_backend.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kps::keel {

struct HearthLayerWeights {
  int32_t layer_idx = 0;
  bool is_swa = false;

  GgufTensorView attn_norm;           // F32 [D]
  GgufTensorView attn_q_weight;       // Q8_0 [D, H*hd] -> rows = 4096, cols = 2880
  GgufTensorView attn_q_bias;         // F32 [H*hd]
  GgufTensorView attn_k_weight;       // Q8_0 [D, KV*hd] -> rows = 512, cols = 2880
  GgufTensorView attn_k_bias;         // F32 [KV*hd]
  GgufTensorView attn_v_weight;       // Q8_0 [D, KV*hd] -> rows = 512, cols = 2880
  GgufTensorView attn_v_bias;         // F32 [KV*hd]
  GgufTensorView attn_sinks;          // F32 [H]
  GgufTensorView attn_output_weight;  // Q8_0 [H*hd, D] -> rows = 2880, cols = 4096
  GgufTensorView attn_output_bias;    // F32 [D]

  GgufTensorView post_attn_norm;      // F32 [D]
  GgufTensorView router_weight;       // F32 [D, n_experts] -> rows = 128, cols = 2880
  GgufTensorView router_bias;         // F32 [n_experts]

  GgufTensorView gate_exps_weight;    // MXFP4 [D, inter, n_experts]
  GgufTensorView gate_exps_bias;      // F32 [inter, n_experts]
  GgufTensorView up_exps_weight;      // MXFP4 [D, inter, n_experts]
  GgufTensorView up_exps_bias;        // F32 [inter, n_experts]
  GgufTensorView down_exps_weight;    // MXFP4 [inter, D, n_experts]
  GgufTensorView down_exps_bias;      // F32 [D, n_experts]

  size_t gate_expert_stride_bytes = 0;
  size_t up_expert_stride_bytes = 0;
  size_t down_expert_stride_bytes = 0;
};

struct HearthModelWeights {
  HearthArchConfig arch{};
  GgufTensorView token_embd;     // Q8_0 [D, vocab]
  GgufTensorView output_norm;    // F32 [D]
  GgufTensorView output_weight;  // Q8_0 [D, vocab]
  std::vector<HearthLayerWeights> layers;
  size_t total_tensor_bytes = 0;
  uint32_t shard_count = 1;
};

// Multi-shard GGUF v3 holder owning mmap lifetime across all shards.
class HearthGgufBundle {
 public:
  // Resolves shard paths from shard-00001-of-NNNNN.gguf (or any shard path),
  // or opens a single unsharded GGUF if split.count <= 1.
  static HearthGgufBundle open(const std::string& first_path) {
    HearthGgufBundle bundle;
    auto primary = GgufDocument::open(first_path);
    const uint32_t split_count =
        static_cast<uint32_t>(primary.kv_u64("split.count").value_or(1));
    const uint32_t split_no =
        static_cast<uint32_t>(primary.kv_u64("split.no").value_or(0));

    if (split_count <= 1) {
      bundle.shard_paths_.push_back(first_path);
      bundle.shards_.push_back(std::move(primary));
      bundle.rebuild_index();
      return bundle;
    }

    if (split_count > 64) {
      throw std::runtime_error("Hearth GGUF split.count exceeds 64: " +
                               std::to_string(split_count));
    }

    // Standard GGUF shard suffix: -00001-of-00002.gguf (1-indexed in filename, 0-indexed in split.no).
    const std::string stem_prefix = extract_shard_prefix(first_path, split_no, split_count);
    bundle.shards_.resize(split_count);
    bundle.shard_paths_.resize(split_count);

    for (uint32_t i = 0; i < split_count; ++i) {
      char suffix[64];
      std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf", i + 1u, split_count);
      const std::string shard_path = stem_prefix + suffix;
      bundle.shard_paths_[i] = shard_path;
      if (i == split_no) {
        bundle.shards_[i] = std::move(primary);
      } else {
        auto doc = GgufDocument::open(shard_path);
        const uint32_t doc_no = static_cast<uint32_t>(doc.kv_u64("split.no").value_or(i));
        const uint32_t doc_cnt =
            static_cast<uint32_t>(doc.kv_u64("split.count").value_or(split_count));
        if (doc_no != i || doc_cnt != split_count) {
          throw std::runtime_error("Hearth GGUF shard mismatch in " + shard_path);
        }
        bundle.shards_[i] = std::move(doc);
      }
    }
    bundle.rebuild_index();
    return bundle;
  }

  // Build directly from in-memory shard buffers (for host ASan+UBSan unit tests).
  static HearthGgufBundle from_memory_shards(std::vector<std::span<const uint8_t>> buffers) {
    if (buffers.empty()) {
      throw std::invalid_argument("HearthGgufBundle requires at least one shard buffer");
    }
    HearthGgufBundle bundle;
    bundle.shards_.reserve(buffers.size());
    for (const auto& buf : buffers) {
      bundle.shards_.push_back(GgufDocument::from_memory(buf));
    }
    bundle.rebuild_index();
    return bundle;
  }

  [[nodiscard]] uint32_t shard_count() const noexcept {
    return static_cast<uint32_t>(shards_.size());
  }
  [[nodiscard]] const GgufDocument& primary() const { return shards_.at(0); }
  [[nodiscard]] const std::vector<std::string>& shard_paths() const noexcept {
    return shard_paths_;
  }
  [[nodiscard]] size_t total_tensors() const noexcept { return tensor_index_.size(); }

  [[nodiscard]] const GgufTensorView* find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) return nullptr;
    const auto [shard_idx, tensor_idx] = it->second;
    return &shards_[shard_idx].tensors()[tensor_idx];
  }

  [[nodiscard]] HearthArchConfig parse_arch() const {
    const auto& doc = primary();
    const auto arch_name = doc.kv_string("general.architecture").value_or("gpt-oss");
    if (arch_name != "gpt-oss") {
      throw std::runtime_error("unexpected GGUF general.architecture for Hearth: " +
                               std::string(arch_name));
    }
    HearthArchConfig cfg{};
    if (auto v = doc.kv_u64("gpt-oss.block_count")) cfg.n_layers = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.embedding_length")) cfg.hidden = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.expert_feed_forward_length")) {
      cfg.inter = static_cast<int32_t>(*v);
    } else if (auto v2 = doc.kv_u64("gpt-oss.feed_forward_length")) {
      cfg.inter = static_cast<int32_t>(*v2);
    }
    if (auto v = doc.kv_u64("gpt-oss.expert_count")) cfg.n_experts = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.expert_used_count")) cfg.top_k = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.attention.head_count")) cfg.n_q_heads = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.attention.head_count_kv")) {
      cfg.n_kv_heads = static_cast<int32_t>(*v);
    }
    if (auto v = doc.kv_u64("gpt-oss.attention.key_length")) cfg.head_dim = static_cast<int32_t>(*v);
    if (auto v = doc.kv_u64("gpt-oss.context_length")) {
      cfg.max_position_embeddings = static_cast<int32_t>(*v);
    }
    if (auto v = doc.kv_u64("gpt-oss.attention.sliding_window")) {
      cfg.sliding_window = static_cast<int32_t>(*v);
    }
    if (auto v = doc.kv_f64("gpt-oss.attention.layer_norm_rms_epsilon")) {
      cfg.rms_eps = static_cast<float>(*v);
    }
    if (auto v = doc.kv_f64("gpt-oss.rope.freq_base")) {
      cfg.rope_freq_base = static_cast<float>(*v);
    }
    if (auto v = doc.kv_f64("gpt-oss.rope.scaling.factor")) {
      cfg.yarn_scale_factor = static_cast<float>(*v);
    }
    if (auto v = doc.kv_u64("gpt-oss.rope.scaling.original_context_length")) {
      cfg.yarn_orig_ctx = static_cast<int32_t>(*v);
    }
    if (auto v = doc.kv_f64("gpt-oss.rope.scaling.yarn_beta_fast")) {
      cfg.yarn_beta_fast = static_cast<float>(*v);
    }
    if (auto v = doc.kv_f64("gpt-oss.rope.scaling.yarn_beta_slow")) {
      cfg.yarn_beta_slow = static_cast<float>(*v);
    }
    if (auto v = doc.kv_u64("tokenizer.ggml.eos_token_id")) {
      cfg.eos_token_id = static_cast<int32_t>(*v);
    }
    if (const auto* tok_emb = find_tensor("token_embd.weight")) {
      cfg.vocab_size = static_cast<int32_t>(tok_emb->ne[1]);
    }
    if (!cfg.valid()) {
      throw std::runtime_error("parsed HearthArchConfig failed validation");
    }
    return cfg;
  }

  [[nodiscard]] HearthModelWeights bind_weights() const {
    HearthModelWeights w{};
    w.arch = parse_arch();
    w.shard_count = shard_count();
    const auto& a = w.arch;
    const uint64_t D = static_cast<uint64_t>(a.hidden);
    const uint64_t I = static_cast<uint64_t>(a.inter);
    const uint64_t E = static_cast<uint64_t>(a.n_experts);
    const uint64_t Q = static_cast<uint64_t>(a.n_q_heads) * static_cast<uint64_t>(a.head_dim);
    const uint64_t KV = static_cast<uint64_t>(a.n_kv_heads) * static_cast<uint64_t>(a.head_dim);
    const uint64_t V = static_cast<uint64_t>(a.vocab_size);

    auto req = [&](std::string_view name, VellumQuantFormat fmt, uint32_t nd,
                   uint64_t d0, uint64_t d1 = 1, uint64_t d2 = 1) -> GgufTensorView {
      const auto* tv = find_tensor(name);
      if (!tv || !tv->valid()) {
        throw std::runtime_error("missing required Hearth tensor: " + std::string(name));
      }
      if (tv->format != fmt) {
        throw std::runtime_error("unexpected dtype for Hearth tensor " + std::string(name) +
                                 " (raw_type=" + std::to_string(tv->raw_type_id) + ")");
      }
      if (tv->n_dims != nd || tv->ne[0] != d0 || tv->ne[1] != d1 || tv->ne[2] != d2) {
        throw std::runtime_error("unexpected shape for Hearth tensor " + std::string(name));
      }
      w.total_tensor_bytes += tv->n_bytes;
      return *tv;
    };

    auto req_q8_or_f32 = [&](std::string_view name, uint32_t nd,
                             uint64_t d0, uint64_t d1 = 1) -> GgufTensorView {
      const auto* tv = find_tensor(name);
      if (!tv || !tv->valid()) {
        throw std::runtime_error("missing required Hearth tensor: " + std::string(name));
      }
      if (tv->format != VellumQuantFormat::Q8_0 && tv->format != VellumQuantFormat::F32) {
        throw std::runtime_error("unexpected dtype for Hearth dense tensor " + std::string(name) +
                                 " (raw_type=" + std::to_string(tv->raw_type_id) + ")");
      }
      if (tv->n_dims != nd || tv->ne[0] != d0 || tv->ne[1] != d1) {
        throw std::runtime_error("unexpected shape for Hearth tensor " + std::string(name));
      }
      w.total_tensor_bytes += tv->n_bytes;
      return *tv;
    };

    w.token_embd = req("token_embd.weight", VellumQuantFormat::Q8_0, 2, D, V);
    w.output_norm = req("output_norm.weight", VellumQuantFormat::F32, 1, D);
    w.output_weight = req("output.weight", VellumQuantFormat::Q8_0, 2, D, V);

    w.layers.resize(static_cast<size_t>(a.n_layers));
    for (int32_t l = 0; l < a.n_layers; ++l) {
      HearthLayerWeights& lw = w.layers[static_cast<size_t>(l)];
      lw.layer_idx = l;
      lw.is_swa = a.layer_is_swa(l);
      const std::string p = "blk." + std::to_string(l) + ".";

      lw.attn_norm = req(p + "attn_norm.weight", VellumQuantFormat::F32, 1, D);
      lw.attn_q_weight = req(p + "attn_q.weight", VellumQuantFormat::Q8_0, 2, D, Q);
      lw.attn_q_bias = req(p + "attn_q.bias", VellumQuantFormat::F32, 1, Q);
      lw.attn_k_weight = req(p + "attn_k.weight", VellumQuantFormat::Q8_0, 2, D, KV);
      lw.attn_k_bias = req(p + "attn_k.bias", VellumQuantFormat::F32, 1, KV);
      lw.attn_v_weight = req(p + "attn_v.weight", VellumQuantFormat::Q8_0, 2, D, KV);
      lw.attn_v_bias = req(p + "attn_v.bias", VellumQuantFormat::F32, 1, KV);
      lw.attn_sinks = req(p + "attn_sinks.weight", VellumQuantFormat::F32, 1,
                          static_cast<uint64_t>(a.n_q_heads));
      lw.attn_output_weight = req_q8_or_f32(p + "attn_output.weight", 2, Q, D);
      lw.attn_output_bias = req(p + "attn_output.bias", VellumQuantFormat::F32, 1, D);

      lw.post_attn_norm = req(p + "post_attention_norm.weight", VellumQuantFormat::F32, 1, D);
      lw.router_weight = req(p + "ffn_gate_inp.weight", VellumQuantFormat::F32, 2, D, E);
      lw.router_bias = req(p + "ffn_gate_inp.bias", VellumQuantFormat::F32, 1, E);

      lw.gate_exps_weight = req(p + "ffn_gate_exps.weight", VellumQuantFormat::MXFP4, 3, D, I, E);
      lw.gate_exps_bias = req(p + "ffn_gate_exps.bias", VellumQuantFormat::F32, 2, I, E);
      lw.up_exps_weight = req(p + "ffn_up_exps.weight", VellumQuantFormat::MXFP4, 3, D, I, E);
      lw.up_exps_bias = req(p + "ffn_up_exps.bias", VellumQuantFormat::F32, 2, I, E);
      lw.down_exps_weight = req(p + "ffn_down_exps.weight", VellumQuantFormat::MXFP4, 3, I, D, E);
      lw.down_exps_bias = req(p + "ffn_down_exps.bias", VellumQuantFormat::F32, 2, D, E);

      lw.gate_expert_stride_bytes =
          static_cast<size_t>(I) * quant_row_bytes(VellumQuantFormat::MXFP4, static_cast<size_t>(D));
      lw.up_expert_stride_bytes = lw.gate_expert_stride_bytes;
      lw.down_expert_stride_bytes =
          static_cast<size_t>(D) * quant_row_bytes(VellumQuantFormat::MXFP4, static_cast<size_t>(I));
    }
    return w;
  }

 private:
  static std::string extract_shard_prefix(
      const std::string& path, uint32_t split_no, uint32_t split_count) {
    char expected[64];
    std::snprintf(expected, sizeof(expected), "-%05u-of-%05u.gguf", split_no + 1u, split_count);
    const std::string_view suffix(expected);
    if (path.size() <= suffix.size() ||
        path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0) {
      throw std::runtime_error("Hearth multi-shard GGUF filename does not end with " +
                               std::string(suffix) + ": " + path);
    }
    return path.substr(0, path.size() - suffix.size());
  }

  void rebuild_index() {
    tensor_index_.clear();
    for (size_t s = 0; s < shards_.size(); ++s) {
      const auto& ts = shards_[s].tensors();
      for (size_t i = 0; i < ts.size(); ++i) {
        const auto [it, inserted] = tensor_index_.emplace(ts[i].name, std::make_pair(s, i));
        if (!inserted) {
          throw std::runtime_error("duplicate tensor across Hearth GGUF shards: " + ts[i].name);
        }
      }
    }
  }

  std::vector<std::string> shard_paths_;
  std::vector<GgufDocument> shards_;
  std::unordered_map<std::string, std::pair<size_t, size_t>> tensor_index_;
};

}  // namespace kps::keel
