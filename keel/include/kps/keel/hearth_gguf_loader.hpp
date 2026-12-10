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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

// ---------------------------------------------------------------------------
// Clean-Room GGUF LoRA Adapter Loader & Load-Time Zero-Overhead Merger
// ---------------------------------------------------------------------------

struct HearthLoraContribution {
  uint64_t k_in = 0;
  uint64_t n_out = 0;
  uint64_t rank = 0;
  float eff_scale = 0.0f;
  std::vector<float> a_f32;  // [rank, k_in] row-major (ne[0]=k_in, ne[1]=rank)
  std::vector<float> b_f32;  // [n_out, rank] row-major (ne[0]=rank, ne[1]=n_out)
};

class HearthLoraSet {
 public:
  static HearthLoraSet load(const std::vector<HearthLoraSpec>& specs) {
    HearthLoraSet set;
    for (const auto& spec : specs) {
      if (spec.path.empty() || spec.scale == 0.0f) continue;
      auto doc = GgufDocument::open(spec.path);
      set.add_document(doc, spec.scale, spec.path);
    }
    return set;
  }

  static HearthLoraSet from_memory(
      const std::vector<std::pair<std::span<const uint8_t>, float>>& buffers) {
    HearthLoraSet set;
    for (size_t i = 0; i < buffers.size(); ++i) {
      if (buffers[i].second == 0.0f) continue;
      auto doc = GgufDocument::from_memory(buffers[i].first);
      set.add_document(doc, buffers[i].second, "memory-lora-" + std::to_string(i));
    }
    return set;
  }

  [[nodiscard]] bool empty() const noexcept { return by_tensor_.empty(); }
  [[nodiscard]] size_t target_tensor_count() const noexcept { return by_tensor_.size(); }

  [[nodiscard]] const std::vector<HearthLoraContribution>* find(
      std::string_view base_tensor_name) const {
    const auto it = by_tensor_.find(std::string(base_tensor_name));
    if (it == by_tensor_.end() || it->second.empty()) return nullptr;
    return &it->second;
  }

  // Shared Q8_0 row-delta + block requantization helper (writes either AOS or 32B-aligned SOA).
  static void merge_into_q8_0_impl(const GgufTensorView& base,
                                   const std::vector<HearthLoraContribution>& contribs,
                                   uint8_t* dst_aos,
                                   uint8_t* dst_qs,
                                   uint16_t* dst_d,
                                   size_t d_row_stride) {
    const size_t K = static_cast<size_t>(base.ne[0]);
    const size_t N = static_cast<size_t>(base.ne[1]);
    const size_t nblk = K / 32u;
    const size_t rbytes = nblk * quant::kQ8_0BlockBytes;

    for (const auto& c : contribs) {
      if (c.k_in != K || c.n_out != N) {
        throw std::runtime_error("LoRA shape mismatch for Q8_0 tensor " + base.name);
      }
    }

    std::vector<float> row_delta(K, 0.0f);
    for (size_t n = 0; n < N; ++n) {
      std::fill(row_delta.begin(), row_delta.end(), 0.0f);
      for (const auto& c : contribs) {
        const size_t R = static_cast<size_t>(c.rank);
        const float* b_row = c.b_f32.data() + n * R;
        for (size_t j = 0; j < R; ++j) {
          const float coeff = c.eff_scale * b_row[j];
          if (coeff == 0.0f) continue;
          const float* a_row = c.a_f32.data() + j * K;
          for (size_t k = 0; k < K; ++k) {
            row_delta[k] += coeff * a_row[k];
          }
        }
      }

      const uint8_t* src_row = base.data + n * rbytes;
      for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* sb = src_row + b * quant::kQ8_0BlockBytes;
        const float d_old = quant::f16_to_f32(quant::load_le16(sb));
        const auto* qs_old = reinterpret_cast<const int8_t*>(sb + 2u);

        float vals[32];
        float amax = 0.0f;
        for (size_t i = 0; i < 32u; ++i) {
          const float v = d_old * static_cast<float>(qs_old[i]) + row_delta[b * 32u + i];
          vals[i] = v;
          const float av = std::fabs(v);
          if (av > amax) amax = av;
        }
        const float d_new = amax / 127.0f;
        const uint16_t d_f16 = quant::f32_to_f16(d_new);
        const float d_eff = quant::f16_to_f32(d_f16);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        int8_t* qs_new = nullptr;
        if (dst_aos) {
          uint8_t* db = dst_aos + n * rbytes + b * quant::kQ8_0BlockBytes;
          quant::store_le16(db, d_f16);
          qs_new = reinterpret_cast<int8_t*>(db + 2u);
        } else {
          dst_d[n * d_row_stride + b] = d_f16;
          qs_new = reinterpret_cast<int8_t*>(dst_qs + n * K + b * 32u);
        }
        for (size_t i = 0; i < 32u; ++i) {
          const long q = std::lrintf(vals[i] * inv_d);
          qs_new[i] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
        }
      }
      if (!dst_aos && d_row_stride > nblk) {
        std::memset(dst_d + n * d_row_stride + nblk, 0, (d_row_stride - nblk) * sizeof(uint16_t));
      }
    }
  }

  // Merge all LoRA deltas for `base` directly into a packed AOS Q8_0 destination buffer.
  static void merge_into_q8_0(const GgufTensorView& base,
                              const std::vector<HearthLoraContribution>& contribs,
                              uint8_t* dst) {
    merge_into_q8_0_impl(base, contribs, dst, nullptr, nullptr, 0);
  }

  // Merge all LoRA deltas for `base` directly into a 32-byte-aligned SOA Q8_0 buffer
  // (dst_qs: [N, K] int8_t contiguous; dst_d: [N, d_row_stride] FP16 scales).
  static void merge_into_q8_0_soa(const GgufTensorView& base,
                                  const std::vector<HearthLoraContribution>& contribs,
                                  uint8_t* dst_qs,
                                  uint16_t* dst_d,
                                  size_t d_row_stride) {
    merge_into_q8_0_impl(base, contribs, nullptr, dst_qs, dst_d, d_row_stride);
  }

  // Merge all LoRA deltas for an F32 base tensor and emit BF16 rows directly.
  static void merge_into_f32_to_bf16(const GgufTensorView& base,
                                     const std::vector<HearthLoraContribution>& contribs,
                                     uint16_t* dst) {
    const size_t K = static_cast<size_t>(base.ne[0]);
    const size_t N = static_cast<size_t>(base.ne[1]);
    for (const auto& c : contribs) {
      if (c.k_in != K || c.n_out != N) {
        throw std::runtime_error("LoRA shape mismatch for F32->BF16 tensor " + base.name);
      }
    }
    const float* src = reinterpret_cast<const float*>(base.data);
    std::vector<float> row_delta(K, 0.0f);
    for (size_t n = 0; n < N; ++n) {
      std::fill(row_delta.begin(), row_delta.end(), 0.0f);
      for (const auto& c : contribs) {
        const size_t R = static_cast<size_t>(c.rank);
        const float* b_row = c.b_f32.data() + n * R;
        for (size_t j = 0; j < R; ++j) {
          const float coeff = c.eff_scale * b_row[j];
          if (coeff == 0.0f) continue;
          const float* a_row = c.a_f32.data() + j * K;
          for (size_t k = 0; k < K; ++k) {
            row_delta[k] += coeff * a_row[k];
          }
        }
      }
      const float* sr = src + n * K;
      uint16_t* dr = dst + n * K;
      for (size_t k = 0; k < K; ++k) {
        dr[k] = quant::f32_to_bf16(sr[k] + row_delta[k]);
      }
    }
  }

  // Convert an F32 base tensor (with optional LoRA deltas) into 32-byte-aligned SOA Q8_0:
  //   dst_qs: [N, K] int8_t, dst_d: [N, d_row_stride] fp16.
  static void quantize_f32_to_q8_0_soa(const GgufTensorView& base,
                                       const std::vector<HearthLoraContribution>* contribs,
                                       uint8_t* dst_qs,
                                       uint16_t* dst_d,
                                       size_t d_row_stride) {
    const size_t K = static_cast<size_t>(base.ne[0]);
    const size_t N = static_cast<size_t>(base.ne[1]);
    const size_t nblk = K / 32u;
    if (contribs) {
      for (const auto& c : *contribs) {
        if (c.k_in != K || c.n_out != N) {
          throw std::runtime_error("LoRA shape mismatch for F32->Q8_0 tensor " + base.name);
        }
      }
    }
    const float* src = reinterpret_cast<const float*>(base.data);
    std::vector<float> row_buf(K);
    for (size_t n = 0; n < N; ++n) {
      std::memcpy(row_buf.data(), src + n * K, K * sizeof(float));
      if (contribs) {
        for (const auto& c : *contribs) {
          const size_t R = static_cast<size_t>(c.rank);
          const float* b_row = c.b_f32.data() + n * R;
          for (size_t j = 0; j < R; ++j) {
            const float coeff = c.eff_scale * b_row[j];
            if (coeff == 0.0f) continue;
            const float* a_row = c.a_f32.data() + j * K;
            for (size_t k = 0; k < K; ++k) row_buf[k] += coeff * a_row[k];
          }
        }
      }
      uint8_t* rq = dst_qs + n * K;
      uint16_t* rd = dst_d + n * d_row_stride;
      for (size_t b = 0; b < nblk; ++b) {
        const float* blk = row_buf.data() + b * 32u;
        float amax = 0.0f;
        for (size_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(blk[k]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        rd[b] = quant::f32_to_f16(d);
        int8_t* qb = reinterpret_cast<int8_t*>(rq + b * 32u);
        for (size_t k = 0; k < 32u; ++k) {
          const int v = static_cast<int>(std::lround(blk[k] * inv));
          qb[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
      }
      if (d_row_stride > nblk) {
        std::memset(rd + nblk, 0, (d_row_stride - nblk) * sizeof(uint16_t));
      }
    }
  }

  // Merge all LoRA deltas for an F32 base tensor into an F32 destination buffer.
  static void merge_into_f32(const GgufTensorView& base,
                             const std::vector<HearthLoraContribution>& contribs,
                             float* dst) {
    const size_t K = static_cast<size_t>(base.ne[0]);
    const size_t N = static_cast<size_t>(base.ne[1]);
    for (const auto& c : contribs) {
      if (c.k_in != K || c.n_out != N) {
        throw std::runtime_error("LoRA shape mismatch for F32 tensor " + base.name);
      }
    }
    const float* src = reinterpret_cast<const float*>(base.data);
    std::memcpy(dst, src, N * K * sizeof(float));
    for (size_t n = 0; n < N; ++n) {
      float* dr = dst + n * K;
      for (const auto& c : contribs) {
        const size_t R = static_cast<size_t>(c.rank);
        const float* b_row = c.b_f32.data() + n * R;
        for (size_t j = 0; j < R; ++j) {
          const float coeff = c.eff_scale * b_row[j];
          if (coeff == 0.0f) continue;
          const float* a_row = c.a_f32.data() + j * K;
          for (size_t k = 0; k < K; ++k) {
            dr[k] += coeff * a_row[k];
          }
        }
      }
    }
  }

 private:
  static std::vector<float> decode_dense_to_f32(const GgufTensorView& tv) {
    const size_t count = static_cast<size_t>(tv.ne[0]) * static_cast<size_t>(tv.ne[1]);
    std::vector<float> out(count);
    if (tv.format == VellumQuantFormat::F32) {
      std::memcpy(out.data(), tv.data, count * sizeof(float));
    } else if (tv.format == VellumQuantFormat::F16) {
      for (size_t i = 0; i < count; ++i) {
        out[i] = quant::f16_to_f32(quant::load_le16(tv.data + i * 2u));
      }
    } else if (tv.format == VellumQuantFormat::BF16) {
      for (size_t i = 0; i < count; ++i) {
        out[i] = quant::bf16_to_f32(quant::load_le16(tv.data + i * 2u));
      }
    } else {
      throw std::runtime_error("unsupported LoRA tensor dtype for " + tv.name +
                               " (raw_type=" + std::to_string(tv.raw_type_id) + ")");
    }
    return out;
  }

  void add_document(const GgufDocument& doc, float user_scale, const std::string& label) {
    const auto alpha_opt = doc.kv_f64("adapter.lora.alpha");
    std::unordered_map<std::string, const GgufTensorView*> a_map;
    std::unordered_map<std::string, const GgufTensorView*> b_map;

    constexpr std::string_view kSuffixA = ".lora_a";
    constexpr std::string_view kSuffixB = ".lora_b";
    for (const auto& tv : doc.tensors()) {
      if (tv.name.size() > kSuffixA.size() &&
          tv.name.compare(tv.name.size() - kSuffixA.size(), kSuffixA.size(), kSuffixA) == 0) {
        a_map.emplace(tv.name.substr(0, tv.name.size() - kSuffixA.size()), &tv);
      } else if (tv.name.size() > kSuffixB.size() &&
                 tv.name.compare(tv.name.size() - kSuffixB.size(), kSuffixB.size(), kSuffixB) == 0) {
        b_map.emplace(tv.name.substr(0, tv.name.size() - kSuffixB.size()), &tv);
      }
    }

    if (a_map.empty()) {
      throw std::runtime_error("LoRA adapter contains no *.lora_a tensors: " + label);
    }

    for (const auto& [base_name, ta] : a_map) {
      const auto it_b = b_map.find(base_name);
      if (it_b == b_map.end()) {
        throw std::runtime_error("LoRA adapter missing matching .lora_b for " + base_name +
                                 " in " + label);
      }
      const GgufTensorView* tb = it_b->second;
      if (ta->n_dims != 2 || tb->n_dims != 2 || ta->ne[1] == 0 || ta->ne[1] != tb->ne[0]) {
        throw std::runtime_error("LoRA rank/shape mismatch for " + base_name + " in " + label);
      }
      HearthLoraContribution c{};
      c.k_in = ta->ne[0];
      c.rank = ta->ne[1];
      c.n_out = tb->ne[1];
      const double alpha = alpha_opt.value_or(static_cast<double>(c.rank));
      c.eff_scale = static_cast<float>(
          static_cast<double>(user_scale) * alpha / static_cast<double>(c.rank));
      c.a_f32 = decode_dense_to_f32(*ta);
      c.b_f32 = decode_dense_to_f32(*tb);
      by_tensor_[base_name].push_back(std::move(c));
    }
  }

  std::unordered_map<std::string, std::vector<HearthLoraContribution>> by_tensor_;
};

// ---------------------------------------------------------------------------
// Clean-room Hearth v9 / Airy v3 Gated Loop-Sidecar GGUF Loader
// ---------------------------------------------------------------------------
// Loads a controllers-only loop sidecar GGUF (e.g. loop-gated-16-20.gguf, ~36 MB F32):
//   KV: general.architecture = "gpt-oss", general.type = "loop",
//       <arch>.loop.start, <arch>.loop.end, <arch>.loop.count, <arch>.loop.gate_rank
//   Per looped layer il in [start, end) and site c in {q, k, v, ffn}:
//       blk.{il}.loop_msg_query.weight       ne = [H, 4]    -> row-major [4, H]
//       blk.{il}.loop_{c}_ctrl_down.weight   ne = [2*H, R]  -> row-major [R, 2*H]
//       blk.{il}.loop_{c}_ctrl_gain.weight   ne = [R, H]    -> row-major [H, R]
//       blk.{il}.loop_{c}_ctrl_forget.weight ne = [R, H]    -> row-major [H, R]
struct HearthLoopLayerWeights {
  int32_t layer = -1;
  std::vector<float> query;                   // [4, H]
  std::array<std::vector<float>, 4> down;     // each [R, 2*H]
  std::array<std::vector<float>, 4> gain;     // each [H, R]
  std::array<std::vector<float>, 4> forget;   // each [H, R]
};

struct HearthLoopSidecar {
  std::string arch_name;
  int32_t start = 0;
  int32_t end = 0;
  int32_t default_passes = 1;
  int32_t rank = 0;
  int32_t hidden = 0;
  std::vector<HearthLoopLayerWeights> layers;  // size = end - start, indexed by (il - start)

  [[nodiscard]] bool valid() const noexcept {
    return start >= 0 && end > start && rank > 0 && hidden > 0 &&
           layers.size() == static_cast<size_t>(end - start);
  }

  static HearthLoopSidecar from_file(const std::string& path, const HearthArchConfig& arch) {
    const auto doc = GgufDocument::open(path);
    return parse_document(doc, arch, path);
  }

  static HearthLoopSidecar from_memory(const std::vector<uint8_t>& bytes, const HearthArchConfig& arch) {
    const auto doc = GgufDocument::from_memory(bytes);
    return parse_document(doc, arch, "<memory-loop-sidecar>");
  }

 private:
  static std::vector<float> decode_2d_f32(const GgufTensorView& tv, uint64_t exp_ne0, uint64_t exp_ne1,
                                          const std::string& label) {
    if (tv.n_dims != 2 || tv.ne[0] != exp_ne0 || tv.ne[1] != exp_ne1) {
      throw std::runtime_error("Loop sidecar tensor shape mismatch for " + tv.name + " in " + label +
                               ": expected [" + std::to_string(exp_ne0) + "," + std::to_string(exp_ne1) +
                               "], got [" + std::to_string(tv.ne[0]) + "," + std::to_string(tv.ne[1]) + "]");
    }
    const size_t count = static_cast<size_t>(exp_ne0) * static_cast<size_t>(exp_ne1);
    std::vector<float> out(count);
    if (tv.format == VellumQuantFormat::F32) {
      std::memcpy(out.data(), tv.data, count * sizeof(float));
    } else if (tv.format == VellumQuantFormat::F16) {
      for (size_t i = 0; i < count; ++i) out[i] = quant::f16_to_f32(quant::load_le16(tv.data + i * 2u));
    } else if (tv.format == VellumQuantFormat::BF16) {
      for (size_t i = 0; i < count; ++i) out[i] = quant::bf16_to_f32(quant::load_le16(tv.data + i * 2u));
    } else {
      throw std::runtime_error("Unsupported loop sidecar tensor dtype for " + tv.name + " in " + label);
    }
    return out;
  }

  static HearthLoopSidecar parse_document(const GgufDocument& doc, const HearthArchConfig& arch,
                                          const std::string& label) {
    HearthLoopSidecar out{};
    out.arch_name = doc.kv_string("general.architecture").value_or("gpt-oss");
    const std::string gtype(doc.kv_string("general.type").value_or(""));
    if (gtype != "loop") {
      throw std::runtime_error("Loop sidecar " + label + " has general.type='" + gtype + "' (expected 'loop')");
    }
    auto req_u32 = [&](const std::string& key) -> int32_t {
      const auto v = doc.kv_u64(key);
      if (!v.has_value()) {
        throw std::runtime_error("Loop sidecar " + label + " missing required KV key: " + key);
      }
      return static_cast<int32_t>(*v);
    };
    out.start = req_u32(out.arch_name + ".loop.start");
    out.end = req_u32(out.arch_name + ".loop.end");
    out.default_passes = req_u32(out.arch_name + ".loop.count");
    out.rank = req_u32(out.arch_name + ".loop.gate_rank");
    out.hidden = arch.hidden;

    if (out.start < 0 || out.end <= out.start || out.end > arch.n_layers) {
      throw std::runtime_error("Loop sidecar " + label + " invalid layer range [" +
                               std::to_string(out.start) + ", " + std::to_string(out.end) +
                               ") for n_layers=" + std::to_string(arch.n_layers));
    }
    if (out.rank <= 0 || out.rank > 512) {
      throw std::runtime_error("Loop sidecar " + label + " invalid gate_rank=" + std::to_string(out.rank));
    }
    if (out.default_passes < 1 || out.default_passes > 16) {
      throw std::runtime_error("Loop sidecar " + label + " invalid loop.count=" + std::to_string(out.default_passes));
    }

    auto find_t = [&](const std::string& name) -> const GgufTensorView& {
      const auto* tv = doc.find_tensor(name);
      if (!tv) throw std::runtime_error("Loop sidecar " + label + " missing tensor: " + name);
      return *tv;
    };

    static constexpr std::array<const char*, 4> kSites{"q", "k", "v", "ffn"};
    const uint64_t H = static_cast<uint64_t>(arch.hidden);
    const uint64_t R = static_cast<uint64_t>(out.rank);
    out.layers.resize(static_cast<size_t>(out.end - out.start));
    for (int32_t il = out.start; il < out.end; ++il) {
      auto& lw = out.layers[static_cast<size_t>(il - out.start)];
      lw.layer = il;
      const std::string pfx = "blk." + std::to_string(il) + ".";
      lw.query = decode_2d_f32(find_t(pfx + "loop_msg_query.weight"), H, 4u, label);
      for (size_t c = 0; c < 4u; ++c) {
        const std::string sp = pfx + "loop_" + kSites[c] + "_ctrl_";
        lw.down[c] = decode_2d_f32(find_t(sp + "down.weight"), 2u * H, R, label);
        lw.gain[c] = decode_2d_f32(find_t(sp + "gain.weight"), R, H, label);
        lw.forget[c] = decode_2d_f32(find_t(sp + "forget.weight"), R, H, label);
      }
    }
    return out;
  }
};

}  // namespace kps::keel
