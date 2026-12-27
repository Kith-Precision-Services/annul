// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 multi-shard GGUF v3 mmap reader & weight binder for
// Mistral 5 Nano / Flash ("nemochonk": hybrid GDP 3-Householder + DSA Sparse MQA
// + 3-stream Wide Residual + Latent Shortcut MXFP4 MoE + built-in MTP).
// Composes directly with HearthGgufBundle (define once, compose everywhere).

#pragma once

#include "kps/keel/hearth_gguf_loader.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel {

struct Fm2eExpertEntry {
  uint64_t byte_offset;
  uint32_t byte_len;
  uint32_t rows;
  uint32_t cols;
  uint32_t live_dim;
  uint8_t code_id;
  uint8_t pad[7];
};
static_assert(sizeof(Fm2eExpertEntry) == 32u, "Fm2eExpertEntry must be 32 bytes");

inline bool is_fm2e_tensor(const GgufTensorView& tv) noexcept {
  return tv.data != nullptr && tv.raw_type_id == 24u && tv.n_bytes >= 16u &&
         tv.data[0] == 'F' && tv.data[1] == 'M' && tv.data[2] == '2' && tv.data[3] == 'E';
}

inline bool is_ftq2_tensor(const GgufTensorView& tv) noexcept {
  return tv.data != nullptr && tv.raw_type_id == 24u && tv.n_bytes >= 32u &&
         tv.data[0] == 'F' && tv.data[1] == 'T' && tv.data[2] == 'Q' && tv.data[3] == '2';
}

inline bool parse_ftq2_dims(
    const GgufTensorView& tv,
    uint32_t& out_rows,
    uint32_t& out_cols,
    uint8_t* out_code_id = nullptr,
    bool* out_has_suh = nullptr) noexcept {
  out_rows = 0u;
  out_cols = 0u;
  if (out_code_id) *out_code_id = 0u;
  if (out_has_suh) *out_has_suh = false;
  if (!is_ftq2_tensor(tv)) return false;
  muse_fitq2::Fitq2TensorHeader hdr{};
  muse_fitq2::Fitq2BlobLayout lay{};
  if (!muse_fitq2::parse_fitq2_header_any(tv.data, tv.n_bytes, hdr, lay)) return false;
  out_rows = hdr.rows;
  out_cols = hdr.cols;
  if (out_code_id) *out_code_id = hdr.code_id;
  if (out_has_suh) *out_has_suh = (hdr.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0u;
  return true;
}

inline int32_t matrix_rows_ne1(const GgufTensorView& tv) noexcept {
  uint32_t r = 0u, c = 0u;
  if (parse_ftq2_dims(tv, r, c)) return static_cast<int32_t>(r);
  return static_cast<int32_t>(tv.ne[1]);
}

inline int32_t matrix_cols_ne0(const GgufTensorView& tv) noexcept {
  uint32_t r = 0u, c = 0u;
  if (parse_ftq2_dims(tv, r, c)) return static_cast<int32_t>(c);
  return static_cast<int32_t>(tv.ne[0]);
}

// FM2E version 1 rotates the input side only; version 2 rotates both sides (each expert's blob ends
// with its output signs). A caller that cannot apply the output rotation leaves out_two_sided null,
// and version 2 is refused.
inline bool parse_fm2e_dims(
    const GgufTensorView& tv,
    uint32_t& n_experts,
    uint32_t& max_rows,
    uint32_t& max_cols,
    bool is_w1,
    uint8_t* out_uniform_code_id = nullptr,
    bool* out_two_sided = nullptr) noexcept {
  if (out_uniform_code_id) *out_uniform_code_id = 0xFFu;
  if (!is_fm2e_tensor(tv)) return false;
  uint32_t ver = 0;
  std::memcpy(&ver, tv.data + 4, 4);
  std::memcpy(&n_experts, tv.data + 8, 4);
  if (out_two_sided) *out_two_sided = (ver == 2u);
  if ((ver != 1u && !(ver == 2u && out_two_sided)) || n_experts == 0u ||
      static_cast<uint64_t>(n_experts) > (tv.n_bytes - 16u) / 32u) {
    return false;
  }
  const uint64_t hdr_end = 16u + static_cast<uint64_t>(n_experts) * 32u;
  max_rows = 0;
  max_cols = 0;
  uint8_t uniform_cid = 0xFFu;
  for (uint32_t e = 0; e < n_experts; ++e) {
    Fm2eExpertEntry ent{};
    std::memcpy(&ent, tv.data + 16u + static_cast<size_t>(e) * 32u, 32u);
    const uint32_t live_cap = is_w1 ? ent.rows : ent.cols;
    if (ent.byte_offset < hdr_end || (ent.byte_offset & 31u) != 0u ||
        ent.byte_offset > tv.n_bytes || ent.byte_len > tv.n_bytes - ent.byte_offset ||
        ent.code_id > 3u || ent.rows == 0u || ent.cols == 0u ||
        (ent.rows & 15u) != 0u || (ent.cols & 127u) != 0u || ent.live_dim > live_cap) {
      return false;
    }
    const uint64_t tw = 16u + 4u * static_cast<uint64_t>(ent.code_id);
    const uint64_t tiles_bytes =
        static_cast<uint64_t>(ent.rows >> 4u) * static_cast<uint64_t>(ent.cols >> 4u) * tw * 4u;
    const uint64_t scales_off = (32u + tiles_bytes + 31u) & ~static_cast<uint64_t>(31u);
    const uint64_t signs_len = (ver == 2u) ? ((static_cast<uint64_t>(ent.cols) + ent.rows) >> 3u) : 0u;
    if (ver == 2u && (ent.rows & 127u) != 0u) return false;
    const uint64_t min_len = scales_off + static_cast<uint64_t>(ent.rows) * 4u + signs_len;
    if (scales_off < 32u || min_len < scales_off || static_cast<uint64_t>(ent.byte_len) < min_len) {
      return false;
    }
    if (e == 0u) uniform_cid = ent.code_id;
    else if (ent.code_id != uniform_cid) uniform_cid = 0xFFu;
    max_rows = std::max(max_rows, ent.rows);
    max_cols = std::max(max_cols, ent.cols);
  }
  if (out_uniform_code_id) *out_uniform_code_id = uniform_cid;
  return max_rows > 0u && max_cols > 0u;
}

struct NemoChonkArchConfig {
  int32_t dim = 3072;
  int32_t n_blocks = 40;           // trunk blocks (40 for Nano)
  int32_t n_mtp_blocks = 0;        // 1 when built-in MTP block is present
  int32_t n_heads = 16;            // DSA MQA query heads
  int32_t n_kv_heads = 1;          // DSA MQA KV heads (1)
  int32_t head_dim = 256;          // DSA MQA head dim
  int32_t max_ctx = 1048576;
  int32_t vocab_size = 262144;
  float norm_eps = 1e-5f;

  // Wide residual (hyper-connections)
  int32_t num_residuals = 3;

  // GDP (Gated Delta Product) linear attention
  int32_t gdp_n_qk_heads = 24;
  int32_t gdp_n_v_heads = 24;
  int32_t gdp_qk_head_dim = 128;
  int32_t gdp_v_head_dim = 64;
  int32_t gdp_conv_k = 4;
  int32_t gdp_num_householder = 3;
  bool gdp_has_decay_min = false;
  float gdp_decay_min = -1e30f;

  // DSA lightning indexer
  int32_t dsa_n_heads = 4;
  int32_t dsa_head_dim = 128;
  int32_t dsa_topk = 2048;
  float dsa_norm_eps = 1e-6f;

  // Latent shortcut MXFP4 MoE + dense FFN
  int32_t n_experts = 512;
  int32_t top_k = 10;
  int32_t n_shared_experts = 1;
  int32_t moe_latent_dim = 768;
  int32_t expert_hidden_dim = 4096;
  int32_t dense_ffn_dim = 12288;
  float routed_scale = 3.16f;
  float clamp_scale = 16.0f;
  bool router_bias_in_score_space = true;
};

struct NemoChonkBlockWeights {
  int32_t block_idx = 0;
  bool is_mtp = false;
  bool is_gdp = false;           // true = GDP linear attn, false = DSA sparse MQA
  bool has_dsa_indexer = false;
  bool has_dense_ffn = false;
  bool has_moe = false;
  bool is_fitq2_moe = false;
  bool fitq2_two_sided = false;  // experts rotated on both sides (FM2E version 2)
  bool has_wide_residual = false;
  bool has_shortcut_moe = false;

  // Wide residual connections (pre-transformed in GGUF: read=sig, write=2*sig, mix=diag(ret))
  GgufTensorView hc_attn_read;   // [3]
  GgufTensorView hc_attn_write;  // [3]
  GgufTensorView hc_attn_mix;    // F32 [3, 3]
  GgufTensorView hc_ffn_read;    // [3]
  GgufTensorView hc_ffn_write;   // [3]
  GgufTensorView hc_ffn_mix;     // F32 [3, 3]
  GgufTensorView hc_moe_read;    // [3]

  // Shared norms
  GgufTensorView attn_norm;        // [D]
  GgufTensorView ffn_norm;         // [D]
  GgufTensorView ffn_pre_exp_norm; // [D] (shortcut_moe_pre_norm)

  // Attention projections (used by both GDP & DSA)
  GgufTensorView attn_q;       // GDP: [D, 3072]; DSA: [D, 4096]
  GgufTensorView attn_k;       // GDP: [D, 9216]; DSA: [D, 256]
  GgufTensorView attn_v;       // GDP: [D, 4608]; DSA: [D, 256]
  GgufTensorView attn_out;     // GDP: [1536, D]; DSA: [4096, D]

  // GDP-only tensors
  GgufTensorView ssm_conv1d;   // [4, 16896]
  GgufTensorView ssm_a;        // [24] (pre-transformed -exp(A_log))
  GgufTensorView ssm_dt_bias;  // [24]
  GgufTensorView ssm_alpha;    // [D, 24] (w_decay)
  GgufTensorView ssm_beta;     // [D, 72] (w_beta, update-major [3, 24])
  GgufTensorView attn_gate;    // [D, 1536] (wo_gate)
  GgufTensorView ssm_norm;     // [1536] (o_norm)

  // DSA indexer tensors
  GgufTensorView idx_q_norm_w;     // [D]
  GgufTensorView idx_q_norm_b;     // [D]
  GgufTensorView idx_q_b;          // [D, 512]
  GgufTensorView idx_k;            // [D, 128]
  GgufTensorView idx_k_norm_w;     // [128]
  GgufTensorView idx_k_norm_b;     // [128]
  GgufTensorView idx_proj;         // [D, 4]

  // Dense FFN (non-gated clamped ReLU^2)
  GgufTensorView ffn_up;           // [D, 12288]
  GgufTensorView ffn_down;         // [12288, D]

  // Latent shortcut MXFP4 MoE
  GgufTensorView ffn_gate_inp;     // [D, 512] (router)
  GgufTensorView ffn_exp_probs_b;  // F32 [512] (router_biases)
  GgufTensorView ffn_latent_down;  // [D, 768]
  GgufTensorView ffn_routed_norm;  // [768]
  GgufTensorView ffn_latent_up;    // [768, D]
  GgufTensorView ffn_up_exps;      // MXFP4 [768, 4096, 512]
  GgufTensorView ffn_down_exps;    // MXFP4 [4096, 768, 512]
  GgufTensorView ffn_up_shexp;     // [D, 4096]
  GgufTensorView ffn_down_shexp;   // [4096, D]

  // MTP-only (on last block when n_mtp_blocks > 0)
  GgufTensorView nextn_eh_proj;          // [6144, D]
  GgufTensorView nextn_enorm;            // [D]
  GgufTensorView nextn_hnorm;            // [D]
  GgufTensorView nextn_shared_head_norm; // [D]
};

struct NemoChonkModelWeights {
  NemoChonkArchConfig arch{};
  GgufTensorView token_embd;     // [D, vocab]
  GgufTensorView hc_head_read;   // [3]
  GgufTensorView output_norm;    // [D]
  GgufTensorView output_weight;  // [D, vocab]
  std::vector<NemoChonkBlockWeights> blocks;
  uint32_t shard_count = 1;
  size_t total_tensor_bytes = 0;
};

class NemoChonkGgufLoader {
 public:
  // Bundle: HearthGgufBundle, or anything that answers primary(), shard_count() and find_tensor()
  // the same way (NemoChonkFitqFolder).
  template <class Bundle>
  static NemoChonkModelWeights bind(const Bundle& bundle) {
    const auto& doc = bundle.primary();
    const std::string arch_name(doc.kv_string("general.architecture").value_or("nemochonk"));
    if (arch_name != "nemochonk") {
      throw std::runtime_error("Expected general.architecture='nemochonk', got '" + arch_name + "'");
    }

    auto kv_i32 = [&](std::string_view suffix, int32_t dflt) -> int32_t {
      const std::string key = arch_name + "." + std::string(suffix);
      if (auto u = doc.kv_u64(key)) return static_cast<int32_t>(*u);
      return dflt;
    };
    auto kv_i32_any = [&](std::initializer_list<std::string_view> suffixes,
                          int32_t dflt) -> int32_t {
      for (const auto s : suffixes) {
        const std::string key = arch_name + "." + std::string(s);
        if (auto u = doc.kv_u64(key)) return static_cast<int32_t>(*u);
      }
      return dflt;
    };
    auto kv_f32 = [&](std::string_view suffix, float dflt) -> float {
      const std::string key = arch_name + "." + std::string(suffix);
      if (auto f = doc.kv_f64(key)) return static_cast<float>(*f);
      return dflt;
    };

    NemoChonkModelWeights w{};
    w.shard_count = bundle.shard_count();
    auto& a = w.arch;
    a.dim = kv_i32("embedding_length", 3072);
    const int32_t total_blocks = kv_i32("block_count", 40);
    a.n_mtp_blocks = kv_i32("nextn_predict_layers", 0);
    a.n_blocks = total_blocks - a.n_mtp_blocks;
    a.n_heads = kv_i32("attention.head_count", 16);
    a.n_kv_heads = kv_i32("attention.head_count_kv", 1);
    a.head_dim = kv_i32("attention.key_length", 256);
    a.max_ctx = kv_i32("context_length", 1048576);
    a.norm_eps = kv_f32("attention.layer_norm_rms_epsilon", 1e-5f);
    a.num_residuals = kv_i32_any({"hyper_connection.count", "hyper_connection_count"}, 3);

    a.gdp_n_qk_heads = kv_i32("ssm.group_count", 24);
    a.gdp_qk_head_dim = kv_i32("ssm.state_size", 128);
    a.gdp_n_v_heads = kv_i32("ssm.time_step_rank", 24);
    const int32_t ssm_inner = kv_i32("ssm.inner_size", 1536);
    a.gdp_v_head_dim = (a.gdp_n_v_heads > 0) ? (ssm_inner / a.gdp_n_v_heads) : 64;
    a.gdp_conv_k = kv_i32("ssm.conv_kernel", 4);
    if (auto dm = doc.kv_f64(arch_name + ".ssm.decay_min")) {
      a.gdp_has_decay_min = true;
      a.gdp_decay_min = static_cast<float>(*dm);
    }

    a.dsa_n_heads = kv_i32_any({"attention.indexer.head_count", "indexer.head_count"}, 4);
    a.dsa_head_dim = kv_i32_any({"attention.indexer.key_length", "indexer.key_length"}, 128);
    a.dsa_topk = kv_i32_any({"attention.indexer.top_k", "indexer.top_k"}, 2048);
    a.dsa_norm_eps = kv_f32("attention.layer_norm_epsilon", 1e-6f);

    a.n_experts = kv_i32("expert_count", 512);
    a.top_k = kv_i32("expert_used_count", 10);
    a.n_shared_experts = kv_i32("expert_shared_count", 1);
    a.moe_latent_dim = kv_i32("moe_latent_size", 768);
    a.routed_scale = kv_f32("expert_weights_scale", 3.16f);
    a.clamp_scale = kv_f32("ffn_activation_clamp", 16.0f);
    if (auto rbs = doc.kv_string(arch_name + ".router_bias_space")) {
      a.router_bias_in_score_space = (*rbs != "logit");
    }

    auto req = [&](std::string_view name) -> GgufTensorView {
      const auto* tv = bundle.find_tensor(name);
      if (!tv) throw std::runtime_error("Missing required NemoChonk tensor: " + std::string(name));
      w.total_tensor_bytes += tv->n_bytes;
      return *tv;
    };
    auto opt = [&](std::string_view name) -> GgufTensorView {
      const auto* tv = bundle.find_tensor(name);
      if (!tv) return GgufTensorView{};
      w.total_tensor_bytes += tv->n_bytes;
      return *tv;
    };
    auto opt_any = [&](std::initializer_list<std::string> names) -> GgufTensorView {
      for (const auto& n : names) {
        if (const auto* tv = bundle.find_tensor(n)) {
          w.total_tensor_bytes += tv->n_bytes;
          return *tv;
        }
      }
      return GgufTensorView{};
    };

    w.token_embd = req("token_embd.weight");
    if (is_ftq2_tensor(w.token_embd) || is_fm2e_tensor(w.token_embd) ||
        (w.token_embd.format != VellumQuantFormat::Q8_0 &&
         w.token_embd.format != VellumQuantFormat::BF16 &&
         w.token_embd.format != VellumQuantFormat::F16 &&
         w.token_embd.format != VellumQuantFormat::F32)) {
      throw std::runtime_error(
          "Unsupported token_embd.weight format in NemoChonk GGUF (expected Q8_0, BF16, F16, or F32)");
    }
    a.vocab_size = static_cast<int32_t>(w.token_embd.ne[1]);
    w.hc_head_read = opt("hc_head_read.weight");
    w.output_norm = req("output_norm.weight");
    w.output_weight = opt("output.weight");
    if (!w.output_weight.data) w.output_weight = w.token_embd;

    bool seen_fitq2_moe = false;
    bool seen_ffn_dim = false;
    w.blocks.resize(static_cast<size_t>(total_blocks));
    for (int32_t b = 0; b < total_blocks; ++b) {
      auto& blk = w.blocks[static_cast<size_t>(b)];
      blk.block_idx = b;
      blk.is_mtp = (b >= a.n_blocks);
      const std::string p = "blk." + std::to_string(b) + ".";

      blk.hc_attn_read = opt(p + "hc_attn_read.weight");
      blk.hc_attn_write = opt(p + "hc_attn_write.weight");
      blk.hc_attn_mix = opt(p + "hc_attn_mix.weight");
      blk.hc_ffn_read = opt(p + "hc_ffn_read.weight");
      blk.hc_ffn_write = opt(p + "hc_ffn_write.weight");
      blk.hc_ffn_mix = opt(p + "hc_ffn_mix.weight");
      blk.hc_moe_read = opt(p + "hc_moe_read.weight");
      blk.has_wide_residual = (blk.hc_attn_read.data != nullptr);

      blk.attn_norm = req(p + "attn_norm.weight");
      blk.ffn_norm = opt(p + "ffn_norm.weight");
      blk.ffn_pre_exp_norm = opt(p + "ffn_pre_exp_norm.weight");
      blk.has_shortcut_moe = (blk.ffn_pre_exp_norm.data != nullptr);

      blk.attn_q = req(p + "attn_q.weight");
      blk.attn_k = req(p + "attn_k.weight");
      blk.attn_v = req(p + "attn_v.weight");
      blk.attn_out = opt_any({p + "ssm_out.weight", p + "attn_output.weight"});
      if (!blk.attn_out.data) {
        throw std::runtime_error("Missing attention output weight at block " + std::to_string(b));
      }

      blk.ssm_conv1d = opt(p + "ssm_conv1d.weight");
      blk.is_gdp = (blk.ssm_conv1d.data != nullptr);
      if (blk.is_gdp) {
        blk.ssm_a = opt_any({p + "ssm_a.weight", p + "ssm_a"});
        if (!blk.ssm_a.data) {
          throw std::runtime_error("Missing required NemoChonk tensor: " + p + "ssm_a[.weight]");
        }
        blk.ssm_dt_bias = opt_any({p + "ssm_dt.bias", p + "ssm_dt_bias"});
        blk.ssm_alpha = opt_any({p + "ssm_alpha.weight", p + "ssm_dt.weight"});
        blk.ssm_beta = req(p + "ssm_beta.weight");
        blk.attn_gate = opt_any({p + "attn_gate.weight", p + "ssm_gate.weight"});
        blk.ssm_norm = req(p + "ssm_norm.weight");
        // Infer num_householder from wk output dim: n_qk_heads * qk_head_dim * H
        const int32_t k_out = matrix_rows_ne1(blk.attn_k);
        const int32_t base_k = a.gdp_n_qk_heads * a.gdp_qk_head_dim;
        if (base_k > 0 && k_out >= base_k && (k_out % base_k) == 0) {
          a.gdp_num_householder = k_out / base_k;
        }
      } else {
        blk.idx_q_norm_w = opt(p + "indexer.q_norm.weight");
        blk.idx_q_norm_b = opt(p + "indexer.q_norm.bias");
        blk.idx_q_b = opt(p + "indexer.attn_q_b.weight");
        blk.idx_k = opt(p + "indexer.attn_k.weight");
        blk.idx_k_norm_w = opt(p + "indexer.k_norm.weight");
        blk.idx_k_norm_b = opt(p + "indexer.k_norm.bias");
        blk.idx_proj = opt(p + "indexer.proj.weight");
        blk.has_dsa_indexer = (blk.idx_q_b.data != nullptr && blk.idx_k.data != nullptr);
      }

      blk.ffn_up = opt(p + "ffn_up.weight");
      blk.ffn_down = opt(p + "ffn_down.weight");
      blk.has_dense_ffn = (blk.ffn_up.data != nullptr && blk.ffn_down.data != nullptr);
      if (blk.has_dense_ffn) {
        const int32_t d_rows = matrix_rows_ne1(blk.ffn_up);
        a.dense_ffn_dim = seen_ffn_dim ? std::max<int32_t>(a.dense_ffn_dim, d_rows) : d_rows;
        seen_ffn_dim = true;
      }

      blk.ffn_up_exps = opt(p + "ffn_up_exps.weight");
      blk.ffn_down_exps = opt(p + "ffn_down_exps.weight");
      blk.has_moe = (blk.ffn_up_exps.data != nullptr && blk.ffn_down_exps.data != nullptr);
      if (blk.has_moe) {
        blk.ffn_gate_inp = req(p + "ffn_gate_inp.weight");
        blk.ffn_exp_probs_b = opt_any({p + "exp_probs_b.bias", p + "ffn_exp_probs_b.bias",
                                       p + "exp_probs_b", p + "ffn_exp_probs_b"});
        blk.ffn_latent_down = req(p + "ffn_latent_down.weight");
        blk.ffn_routed_norm = req(p + "ffn_routed_norm.weight");
        blk.ffn_latent_up = req(p + "ffn_latent_up.weight");
        blk.ffn_up_shexp = req(p + "ffn_up_shexp.weight");
        blk.ffn_down_shexp = req(p + "ffn_down_shexp.weight");
        const int32_t sh_rows = matrix_rows_ne1(blk.ffn_up_shexp);
        a.dense_ffn_dim = seen_ffn_dim ? std::max<int32_t>(a.dense_ffn_dim, sh_rows) : sh_rows;
        seen_ffn_dim = true;
        const bool up_fm2e = is_fm2e_tensor(blk.ffn_up_exps);
        const bool dn_fm2e = is_fm2e_tensor(blk.ffn_down_exps);
        if (up_fm2e != dn_fm2e) {
          throw std::runtime_error("Mixed FM2E/non-FM2E MoE tensors at block " + std::to_string(b));
        }
        if (up_fm2e) {
          blk.is_fitq2_moe = true;
          uint32_t ne_up = 0, mr_up = 0, mc_up = 0;
          uint32_t ne_dn = 0, mr_dn = 0, mc_dn = 0;
          bool two_up = false, two_dn = false;
          if (!parse_fm2e_dims(blk.ffn_up_exps, ne_up, mr_up, mc_up, /*is_w1=*/true, nullptr, &two_up) ||
              !parse_fm2e_dims(blk.ffn_down_exps, ne_dn, mr_dn, mc_dn, /*is_w1=*/false, nullptr, &two_dn) ||
              two_up != two_dn) {
            throw std::runtime_error("Invalid FM2E FITQ2 MoE header at block " + std::to_string(b));
          }
          blk.fitq2_two_sided = two_up;
          if (ne_up != ne_dn || static_cast<int32_t>(ne_up) != a.n_experts || mc_up != mr_dn) {
            throw std::runtime_error("FM2E FITQ2 MoE shape/expert mismatch at block " + std::to_string(b));
          }
          a.moe_latent_dim = static_cast<int32_t>(mc_up);
          a.expert_hidden_dim = seen_fitq2_moe
              ? std::max<int32_t>(a.expert_hidden_dim, static_cast<int32_t>(mr_up))
              : static_cast<int32_t>(mr_up);
          seen_fitq2_moe = true;
        } else {
          a.expert_hidden_dim = static_cast<int32_t>(blk.ffn_up_exps.ne[1]);
          a.moe_latent_dim = static_cast<int32_t>(blk.ffn_up_exps.ne[0]);
        }
      }

      if (blk.is_mtp) {
        blk.nextn_eh_proj = req(p + "nextn.eh_proj.weight");
        blk.nextn_enorm = req(p + "nextn.enorm.weight");
        blk.nextn_hnorm = req(p + "nextn.hnorm.weight");
        blk.nextn_shared_head_norm = req(p + "nextn.shared_head_norm.weight");
      }
    }

    return w;
  }
};

}  // namespace kps::keel
