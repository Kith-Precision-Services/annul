// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Bidirectional Encoder Architecture & GGUF v3 Loader.
//
// One shared model representation covering:
//   - BERT / XLM-RoBERTa Post-LN encoders (e.g. bge-m3 dense CLS+L2)
//   - DistilBERT-MLM Post-LN encoders (e.g. opensearch-neural-sparse-v2 SPLADE)
//   - ModernBERT Pre-LN bias-free encoders (e.g. gte-reranker-modernbert-base
//     with alternating SWA/global NeoX RoPE, GeGLU, and mean-pool rank head)
//
// Reuses GgufDocument / GgufTensorView from vellum_gguf_loader.hpp.

#pragma once

#include "kps/keel/vellum_gguf_loader.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::encoder {

// ---------------------------------------------------------------------------
// Shared IEEE-754 half <-> float helpers (defined once for CPU loader/ref)
// ---------------------------------------------------------------------------

[[nodiscard]] inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      exp = 1u;
      while ((frac & 0x0400u) == 0u) {
        frac <<= 1u;
        --exp;
      }
      frac &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (frac << 13u);
  } else {
    bits = sign | ((exp + 112u) << 23u) | (frac << 13u);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

[[nodiscard]] inline uint16_t f32_to_f16(float x) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
  uint32_t frac = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    frac |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t round = (frac >> (shift - 1u)) & 1u;
    return static_cast<uint16_t>(sign | ((frac >> shift) + round));
  }
  if (exp >= 31) {
    if (((bits >> 23u) & 0xFFu) == 0xFFu && frac != 0u) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const uint32_t h = sign | (static_cast<uint32_t>(exp) << 10u) | (frac >> 13u);
  const uint32_t round_bit = (frac >> 12u) & 1u;
  const uint32_t sticky = (frac & 0x0FFFu) != 0u ? 1u : 0u;
  const uint32_t lsb = h & 1u;
  return static_cast<uint16_t>(h + (round_bit & (sticky | lsb)));
}

[[nodiscard]] inline float tensor_elem_f32(const GgufTensorView& t, size_t idx) noexcept {
  if (t.format == VellumQuantFormat::F16) {
    uint16_t bits = 0;
    std::memcpy(&bits, t.data + idx * 2u, 2u);
    return f16_to_f32(bits);
  }
  float v = 0.0f;
  std::memcpy(&v, t.data + idx * 4u, 4u);
  return v;
}

// ---------------------------------------------------------------------------
// Architecture & Pooling Contracts
// ---------------------------------------------------------------------------

enum class EncoderArchKind : uint8_t {
  Bert = 0,        // Post-LN (XLM-RoBERTa / DistilBERT / BERT)
  ModernBert = 1,  // Pre-LN bias-free, alternating SWA/global RoPE, GeGLU
};

enum class EncoderPoolingKind : uint8_t {
  Cls = 0,           // token[0], optionally L2-normalized (bge-m3)
  Mean = 1,          // mean across tokens, optionally L2-normalized
  SpladeMlm = 2,     // MLM head -> relu -> log1p -> max over tokens (no L2 norm)
  RankMeanGelu = 3,  // mean -> cls -> gelu -> cls_norm -> cls_output + bias (raw logit)
};

struct EncoderArchConfig {
  EncoderArchKind arch = EncoderArchKind::Bert;
  EncoderPoolingKind pooling = EncoderPoolingKind::Cls;
  std::string arch_name;
  std::string model_name;

  int32_t n_layers = 0;
  int32_t n_ctx = 512;
  int32_t hidden = 0;
  int32_t ffn_dim = 0;
  int32_t n_heads = 0;
  int32_t head_dim = 0;
  int32_t vocab_size = 0;
  int32_t n_cls_out = 1;

  float norm_eps = 1e-5f;
  bool norm_has_bias = true;

  // ModernBERT RoPE & SWA schedule
  int32_t sliding_window = 0;           // full window (e.g. 128 => half-window 64)
  int32_t sliding_window_pattern = 0;   // every Nth layer is global (e.g. 3)
  float rope_freq_base = 10000.0f;      // global layers
  float rope_freq_base_swa = 10000.0f;  // local SWA layers
  bool gelu_tanh_approx = false;        // BERT/DistilBERT MLM use exact erf; toggleable for parity

  bool has_pos_embd = false;
  bool has_token_types = false;
  bool has_output_norm = false;
  bool has_cls_proj = false;
  bool has_cls_norm = false;
  bool has_cls_out = false;
  bool has_output_bias = false;
  bool l2_normalize_default = false;

  [[nodiscard]] constexpr bool layer_is_global(int32_t layer) const noexcept {
    if (sliding_window <= 0 || sliding_window_pattern <= 0) return true;
    return (layer % sliding_window_pattern) == 0;
  }

  [[nodiscard]] constexpr int32_t layer_swa_half_window(int32_t layer) const noexcept {
    if (layer_is_global(layer)) return 0;
    return sliding_window / 2;
  }

  [[nodiscard]] constexpr float layer_rope_theta(int32_t layer) const noexcept {
    return layer_is_global(layer) ? rope_freq_base : rope_freq_base_swa;
  }

  [[nodiscard]] constexpr int32_t output_dim() const noexcept {
    if (pooling == EncoderPoolingKind::SpladeMlm) return vocab_size;
    if (pooling == EncoderPoolingKind::RankMeanGelu) return n_cls_out;
    return hidden;
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (n_layers <= 0 || n_ctx <= 0 || hidden <= 0 || ffn_dim <= 0) return false;
    if (n_heads <= 0 || head_dim <= 0 || n_heads * head_dim != hidden) return false;
    if (vocab_size <= 0 || !(norm_eps > 0.0f)) return false;
    return true;
  }
};

struct EncoderLayerWeights {
  // Pre-LN norm (ModernBERT blk.1..L-1; absent on blk.0)
  const GgufTensorView* attn_norm_w = nullptr;

  // Separate Q/K/V (BERT/DistilBERT) or fused QKV (ModernBERT)
  const GgufTensorView* attn_qkv_w = nullptr;
  const GgufTensorView* attn_q_w = nullptr;
  const GgufTensorView* attn_q_b = nullptr;
  const GgufTensorView* attn_k_w = nullptr;
  const GgufTensorView* attn_k_b = nullptr;
  const GgufTensorView* attn_v_w = nullptr;
  const GgufTensorView* attn_v_b = nullptr;

  const GgufTensorView* attn_o_w = nullptr;
  const GgufTensorView* attn_o_b = nullptr;

  // Post-LN attn residual norm (BERT/DistilBERT)
  const GgufTensorView* attn_out_norm_w = nullptr;
  const GgufTensorView* attn_out_norm_b = nullptr;

  // Pre-LN FFN norm (ModernBERT)
  const GgufTensorView* ffn_norm_w = nullptr;

  const GgufTensorView* ffn_up_w = nullptr;    // [hidden, ffn_dim] or [hidden, 2*ffn_dim] for GeGLU
  const GgufTensorView* ffn_up_b = nullptr;
  const GgufTensorView* ffn_down_w = nullptr;  // [ffn_dim, hidden]
  const GgufTensorView* ffn_down_b = nullptr;

  // Post-LN FFN output norm (BERT/DistilBERT)
  const GgufTensorView* layer_out_norm_w = nullptr;
  const GgufTensorView* layer_out_norm_b = nullptr;
};

struct EncoderModel {
  GgufDocument doc;
  EncoderArchConfig cfg;

  const GgufTensorView* token_embd = nullptr;
  const GgufTensorView* position_embd = nullptr;
  const GgufTensorView* token_types = nullptr;
  const GgufTensorView* token_embd_norm_w = nullptr;
  const GgufTensorView* token_embd_norm_b = nullptr;
  const GgufTensorView* output_norm_w = nullptr;

  // Optional MLM (SPLADE) or Classification (Rerank) head
  const GgufTensorView* cls_w = nullptr;
  const GgufTensorView* cls_b = nullptr;
  const GgufTensorView* cls_norm_w = nullptr;
  const GgufTensorView* cls_norm_b = nullptr;
  const GgufTensorView* cls_out_w = nullptr;
  const GgufTensorView* cls_out_b = nullptr;
  const GgufTensorView* output_b = nullptr;

  std::vector<EncoderLayerWeights> layers;
};

// ---------------------------------------------------------------------------
// Strict GGUF Binder (shared across all 3 encoder families)
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline bool require_f16_or_f32(
    const GgufTensorView* t, std::string_view label, std::string& err) {
  if (!t || !t->valid()) {
    err = "missing required tensor: " + std::string(label);
    return false;
  }
  if (t->format != VellumQuantFormat::F16 && t->format != VellumQuantFormat::F32) {
    err = "unsupported tensor format for " + std::string(label) +
          " (expected F16 or F32, raw_type=" + std::to_string(t->raw_type_id) + ")";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool check_dims_2d(
    const GgufTensorView* t, uint64_t ne0, uint64_t ne1,
    std::string_view label, std::string& err) {
  if (!require_f16_or_f32(t, label, err)) return false;
  if (t->ne[0] != ne0 || t->ne[1] != ne1) {
    err = "shape mismatch for " + std::string(label) + ": got [" +
          std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) + "], expected [" +
          std::to_string(ne0) + ", " + std::to_string(ne1) + "]";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool check_dims_1d(
    const GgufTensorView* t, uint64_t ne0,
    std::string_view label, std::string& err) {
  if (!require_f16_or_f32(t, label, err)) return false;
  if (t->ne[0] != ne0) {
    err = "shape mismatch for " + std::string(label) + ": got [" +
          std::to_string(t->ne[0]) + "], expected [" + std::to_string(ne0) + "]";
    return false;
  }
  return true;
}

[[nodiscard]] inline bool bind_encoder_doc(
    EncoderModel& out, std::string& err) {
  const auto& doc = out.doc;
  const auto arch_opt = doc.kv_string("general.architecture");
  if (!arch_opt.has_value()) {
    err = "GGUF missing general.architecture";
    return false;
  }
  const std::string arch(*arch_opt);
  out.cfg.arch_name = arch;
  if (const auto nm = doc.kv_string("general.name")) {
    out.cfg.model_name = std::string(*nm);
  }

  if (arch == "bert") {
    out.cfg.arch = EncoderArchKind::Bert;
    out.cfg.norm_has_bias = true;
    out.cfg.gelu_tanh_approx = false;
  } else if (arch == "modern-bert") {
    out.cfg.arch = EncoderArchKind::ModernBert;
    out.cfg.norm_has_bias = false;
    out.cfg.gelu_tanh_approx = true;
  } else {
    err = "unsupported encoder architecture '" + arch + "' (expected bert or modern-bert)";
    return false;
  }

  const std::string pfx = arch + ".";
  auto req_i32 = [&](std::string_view suffix, int32_t& dst) -> bool {
    const auto v = doc.kv_u64(pfx + std::string(suffix));
    if (!v.has_value() || *v == 0u || *v > 0x7FFFFFFFull) {
      err = "GGUF missing or invalid " + pfx + std::string(suffix);
      return false;
    }
    dst = static_cast<int32_t>(*v);
    return true;
  };

  if (!req_i32("block_count", out.cfg.n_layers) ||
      !req_i32("context_length", out.cfg.n_ctx) ||
      !req_i32("embedding_length", out.cfg.hidden) ||
      !req_i32("feed_forward_length", out.cfg.ffn_dim) ||
      !req_i32("attention.head_count", out.cfg.n_heads)) {
    return false;
  }
  if ((out.cfg.hidden % out.cfg.n_heads) != 0) {
    err = "embedding_length not divisible by attention.head_count";
    return false;
  }
  out.cfg.head_dim = out.cfg.hidden / out.cfg.n_heads;

  if (const auto eps = doc.kv_f64(pfx + "attention.layer_norm_epsilon")) {
    out.cfg.norm_eps = static_cast<float>(*eps);
  } else {
    out.cfg.norm_eps = 1e-5f;
  }
  if (const auto sw = doc.kv_u64(pfx + "attention.sliding_window")) {
    out.cfg.sliding_window = static_cast<int32_t>(*sw);
  }
  if (const auto sp = doc.kv_u64(pfx + "attention.sliding_window_pattern")) {
    out.cfg.sliding_window_pattern = static_cast<int32_t>(*sp);
  }
  if (const auto rf = doc.kv_f64(pfx + "rope.freq_base")) {
    out.cfg.rope_freq_base = static_cast<float>(*rf);
  }
  if (const auto rfs = doc.kv_f64(pfx + "rope.freq_base_swa")) {
    out.cfg.rope_freq_base_swa = static_cast<float>(*rfs);
  } else {
    out.cfg.rope_freq_base_swa = out.cfg.rope_freq_base;
  }

  out.token_embd = doc.find_tensor("token_embd.weight");
  if (!require_f16_or_f32(out.token_embd, "token_embd.weight", err)) return false;
  if (out.token_embd->ne[0] != static_cast<uint64_t>(out.cfg.hidden)) {
    err = "token_embd.weight dim[0] mismatch";
    return false;
  }
  out.cfg.vocab_size = static_cast<int32_t>(out.token_embd->ne[1]);

  out.token_embd_norm_w = doc.find_tensor("token_embd_norm.weight");
  if (!check_dims_1d(out.token_embd_norm_w, static_cast<uint64_t>(out.cfg.hidden),
                     "token_embd_norm.weight", err)) {
    return false;
  }
  out.token_embd_norm_b = doc.find_tensor("token_embd_norm.bias");
  if (out.cfg.norm_has_bias &&
      !check_dims_1d(out.token_embd_norm_b, static_cast<uint64_t>(out.cfg.hidden),
                     "token_embd_norm.bias", err)) {
    return false;
  }

  out.position_embd = doc.find_tensor("position_embd.weight");
  out.cfg.has_pos_embd = (out.position_embd != nullptr);
  if (out.cfg.has_pos_embd &&
      !check_dims_2d(out.position_embd, static_cast<uint64_t>(out.cfg.hidden),
                     static_cast<uint64_t>(out.cfg.n_ctx), "position_embd.weight", err)) {
    return false;
  }

  out.token_types = doc.find_tensor("token_types.weight");
  out.cfg.has_token_types = (out.token_types != nullptr);
  if (out.cfg.has_token_types &&
      !require_f16_or_f32(out.token_types, "token_types.weight", err)) {
    return false;
  }

  out.output_norm_w = doc.find_tensor("output_norm.weight");
  out.cfg.has_output_norm = (out.output_norm_w != nullptr);
  if (out.cfg.has_output_norm &&
      !check_dims_1d(out.output_norm_w, static_cast<uint64_t>(out.cfg.hidden),
                     "output_norm.weight", err)) {
    return false;
  }

  out.cls_w = doc.find_tensor("cls.weight");
  out.cls_b = doc.find_tensor("cls.bias");
  out.cls_norm_w = doc.find_tensor("cls.norm.weight");
  out.cls_norm_b = doc.find_tensor("cls.norm.bias");
  out.cls_out_w = doc.find_tensor("cls.output.weight");
  out.cls_out_b = doc.find_tensor("cls.output.bias");
  out.output_b = doc.find_tensor("output.bias");

  out.cfg.has_cls_proj = (out.cls_w != nullptr);
  out.cfg.has_cls_norm = (out.cls_norm_w != nullptr);
  out.cfg.has_cls_out = (out.cls_out_w != nullptr);
  out.cfg.has_output_bias = (out.output_b != nullptr);

  if (out.cfg.has_cls_proj &&
      !check_dims_2d(out.cls_w, static_cast<uint64_t>(out.cfg.hidden),
                     static_cast<uint64_t>(out.cfg.hidden), "cls.weight", err)) {
    return false;
  }
  if (out.cls_b && !check_dims_1d(out.cls_b, static_cast<uint64_t>(out.cfg.hidden),
                                  "cls.bias", err)) {
    return false;
  }
  if (out.cfg.has_cls_norm &&
      !check_dims_1d(out.cls_norm_w, static_cast<uint64_t>(out.cfg.hidden),
                     "cls.norm.weight", err)) {
    return false;
  }
  if (out.cls_norm_b && !check_dims_1d(out.cls_norm_b, static_cast<uint64_t>(out.cfg.hidden),
                                       "cls.norm.bias", err)) {
    return false;
  }
  if (out.cfg.has_cls_out) {
    if (!require_f16_or_f32(out.cls_out_w, "cls.output.weight", err)) return false;
    if (out.cls_out_w->ne[0] != static_cast<uint64_t>(out.cfg.hidden)) {
      err = "cls.output.weight dim[0] mismatch";
      return false;
    }
    out.cfg.n_cls_out = static_cast<int32_t>(out.cls_out_w->ne[1]);
  }
  if (out.cfg.has_output_bias &&
      !check_dims_1d(out.output_b, static_cast<uint64_t>(out.cfg.vocab_size),
                     "output.bias", err)) {
    return false;
  }

  // Bind per-layer tensors.
  const uint64_t d = static_cast<uint64_t>(out.cfg.hidden);
  const uint64_t ff = static_cast<uint64_t>(out.cfg.ffn_dim);
  out.layers.resize(static_cast<size_t>(out.cfg.n_layers));

  for (int32_t l = 0; l < out.cfg.n_layers; ++l) {
    auto& lw = out.layers[static_cast<size_t>(l)];
    const std::string bp = "blk." + std::to_string(l) + ".";

    if (out.cfg.arch == EncoderArchKind::Bert) {
      lw.attn_q_w = doc.find_tensor(bp + "attn_q.weight");
      lw.attn_q_b = doc.find_tensor(bp + "attn_q.bias");
      lw.attn_k_w = doc.find_tensor(bp + "attn_k.weight");
      lw.attn_k_b = doc.find_tensor(bp + "attn_k.bias");
      lw.attn_v_w = doc.find_tensor(bp + "attn_v.weight");
      lw.attn_v_b = doc.find_tensor(bp + "attn_v.bias");
      lw.attn_o_w = doc.find_tensor(bp + "attn_output.weight");
      lw.attn_o_b = doc.find_tensor(bp + "attn_output.bias");
      lw.attn_out_norm_w = doc.find_tensor(bp + "attn_output_norm.weight");
      lw.attn_out_norm_b = doc.find_tensor(bp + "attn_output_norm.bias");
      lw.ffn_up_w = doc.find_tensor(bp + "ffn_up.weight");
      lw.ffn_up_b = doc.find_tensor(bp + "ffn_up.bias");
      lw.ffn_down_w = doc.find_tensor(bp + "ffn_down.weight");
      lw.ffn_down_b = doc.find_tensor(bp + "ffn_down.bias");
      lw.layer_out_norm_w = doc.find_tensor(bp + "layer_output_norm.weight");
      lw.layer_out_norm_b = doc.find_tensor(bp + "layer_output_norm.bias");

      if (!check_dims_2d(lw.attn_q_w, d, d, bp + "attn_q.weight", err) ||
          !check_dims_2d(lw.attn_k_w, d, d, bp + "attn_k.weight", err) ||
          !check_dims_2d(lw.attn_v_w, d, d, bp + "attn_v.weight", err) ||
          !check_dims_2d(lw.attn_o_w, d, d, bp + "attn_output.weight", err) ||
          !check_dims_1d(lw.attn_out_norm_w, d, bp + "attn_output_norm.weight", err) ||
          !check_dims_1d(lw.attn_out_norm_b, d, bp + "attn_output_norm.bias", err) ||
          !check_dims_2d(lw.ffn_up_w, d, ff, bp + "ffn_up.weight", err) ||
          !check_dims_2d(lw.ffn_down_w, ff, d, bp + "ffn_down.weight", err) ||
          !check_dims_1d(lw.layer_out_norm_w, d, bp + "layer_output_norm.weight", err) ||
          !check_dims_1d(lw.layer_out_norm_b, d, bp + "layer_output_norm.bias", err)) {
        return false;
      }
      if (lw.attn_q_b && !check_dims_1d(lw.attn_q_b, d, bp + "attn_q.bias", err)) return false;
      if (lw.attn_k_b && !check_dims_1d(lw.attn_k_b, d, bp + "attn_k.bias", err)) return false;
      if (lw.attn_v_b && !check_dims_1d(lw.attn_v_b, d, bp + "attn_v.bias", err)) return false;
      if (lw.attn_o_b && !check_dims_1d(lw.attn_o_b, d, bp + "attn_output.bias", err)) return false;
      if (lw.ffn_up_b && !check_dims_1d(lw.ffn_up_b, ff, bp + "ffn_up.bias", err)) return false;
      if (lw.ffn_down_b && !check_dims_1d(lw.ffn_down_b, d, bp + "ffn_down.bias", err)) return false;
    } else {
      lw.attn_norm_w = doc.find_tensor(bp + "attn_norm.weight");
      if (l > 0 && !check_dims_1d(lw.attn_norm_w, d, bp + "attn_norm.weight", err)) {
        return false;
      }
      lw.attn_qkv_w = doc.find_tensor(bp + "attn_qkv.weight");
      lw.attn_o_w = doc.find_tensor(bp + "attn_output.weight");
      lw.ffn_norm_w = doc.find_tensor(bp + "ffn_norm.weight");
      lw.ffn_up_w = doc.find_tensor(bp + "ffn_up.weight");
      lw.ffn_down_w = doc.find_tensor(bp + "ffn_down.weight");

      if (!check_dims_2d(lw.attn_qkv_w, d, 3u * d, bp + "attn_qkv.weight", err) ||
          !check_dims_2d(lw.attn_o_w, d, d, bp + "attn_output.weight", err) ||
          !check_dims_1d(lw.ffn_norm_w, d, bp + "ffn_norm.weight", err) ||
          !check_dims_2d(lw.ffn_up_w, d, 2u * ff, bp + "ffn_up.weight", err) ||
          !check_dims_2d(lw.ffn_down_w, ff, d, bp + "ffn_down.weight", err)) {
        return false;
      }
    }
  }

  // Auto-detect default pooling mode from GGUF metadata & head tensors.
  if (out.cfg.arch == EncoderArchKind::ModernBert && out.cfg.has_cls_out) {
    out.cfg.pooling = EncoderPoolingKind::RankMeanGelu;
    out.cfg.l2_normalize_default = false;
  } else if (out.cfg.arch == EncoderArchKind::Bert && out.cfg.has_cls_proj &&
             out.cfg.has_output_bias) {
    out.cfg.pooling = EncoderPoolingKind::SpladeMlm;
    out.cfg.l2_normalize_default = false;
  } else {
    const auto pt = doc.kv_u64(pfx + "pooling_type");
    if (pt.has_value() && *pt == 1u) {
      out.cfg.pooling = EncoderPoolingKind::Mean;
    } else {
      out.cfg.pooling = EncoderPoolingKind::Cls;
    }
    out.cfg.l2_normalize_default = true;
  }

  if (!out.cfg.valid()) {
    err = "invalid encoder architecture config";
    return false;
  }
  return true;
}

}  // namespace detail

[[nodiscard]] inline bool load_encoder_gguf(
    const std::string& path, EncoderModel& out, std::string& err) {
  try {
    out = {};
    out.doc = GgufDocument::open(path);
    return detail::bind_encoder_doc(out, err);
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }
}

[[nodiscard]] inline bool load_encoder_from_memory(
    std::span<const uint8_t> bytes, EncoderModel& out, std::string& err) {
  try {
    out = {};
    out.doc = GgufDocument::from_memory(bytes);
    return detail::bind_encoder_doc(out, err);
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }
}

}  // namespace kps::keel::encoder
