// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Unified Bidirectional Encoder Engine.
//
// Composes EncoderModel + EncoderTokenizer + optional Catalyst-AQL gfx1151
// runtime (with exact FP32 CPU reference fallback/oracle) to execute:
//   - Dense CLS/Mean + L2-norm embeddings (e.g. bge-m3)
//   - Sparse SPLADE MLM embeddings (e.g. opensearch-neural-sparse-v2-mlm)
//   - Cross-encoder rerank logits (e.g. gte-reranker-modernbert-base)
//
// Entire forward pass submits as a single Catalyst-AQL burst + single doorbell.

#pragma once

#include "kps/keel/encoder_arch.hpp"
#include "kps/keel/encoder_tokenizer.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::encoder {

enum class EncoderDeviceMode : uint8_t {
  Auto = 0,
  Cpu = 1,
  Aql = 2,
};

struct EncoderEngineOptions {
  EncoderDeviceMode device = EncoderDeviceMode::Auto;
  uint32_t device_ordinal = 0;
  std::string hsaco_path;
  int32_t max_seq = 0;  // 0 => model context_length (clamped to <= 8192)
  // Optional overrides (-1 => auto-detect from GGUF).
  int32_t pooling_override = -1;
  int32_t l2_norm_override = -1;
  int32_t gelu_tanh_override = -1;
  int32_t swa_window_override = -1;
};

namespace detail {

[[nodiscard]] inline float cpu_gelu(float x, bool tanh_approx) noexcept {
  if (tanh_approx) {
    constexpr float k0 = 0.7978845608f;
    return 0.5f * x * (1.0f + std::tanh(k0 * (x + 0.044715f * x * x * x)));
  }
  return 0.5f * x * (1.0f + std::erf(x * 0.7071067812f));
}

inline void cpu_layernorm(
    const float* x, const float* residual,
    const GgufTensorView* gamma, const GgufTensorView* beta,
    float* out, int32_t seq_len, int32_t hidden, float eps) noexcept {
  for (int32_t t = 0; t < seq_len; ++t) {
    const int64_t off = static_cast<int64_t>(t) * hidden;
    double sum = 0.0;
    for (int32_t d = 0; d < hidden; ++d) {
      float v = x[off + d];
      if (residual) v += residual[off + d];
      out[off + d] = v;
      sum += static_cast<double>(v);
    }
    const double mean = sum / static_cast<double>(hidden);
    double sq = 0.0;
    for (int32_t d = 0; d < hidden; ++d) {
      const double diff = static_cast<double>(out[off + d]) - mean;
      sq += diff * diff;
    }
    const float inv_std =
        1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(hidden)) + eps);
    for (int32_t d = 0; d < hidden; ++d) {
      const float g = tensor_elem_f32(*gamma, static_cast<size_t>(d));
      float y = (out[off + d] - static_cast<float>(mean)) * inv_std * g;
      if (beta) y += tensor_elem_f32(*beta, static_cast<size_t>(d));
      out[off + d] = y;
    }
  }
}

inline void cpu_linear(
    const float* x, const GgufTensorView* w, const GgufTensorView* bias,
    float* y, int32_t m, int32_t k, int32_t n) noexcept {
  for (int32_t r = 0; r < m; ++r) {
    const float* xr = x + static_cast<int64_t>(r) * k;
    float* yr = y + static_cast<int64_t>(r) * n;
    for (int32_t c = 0; c < n; ++c) {
      const size_t woff = static_cast<size_t>(c) * static_cast<size_t>(k);
      float acc = bias ? tensor_elem_f32(*bias, static_cast<size_t>(c)) : 0.0f;
      if (w->format == VellumQuantFormat::F16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(w->data) + woff;
        for (int32_t i = 0; i < k; ++i) acc += xr[i] * f16_to_f32(wp[i]);
      } else {
        const float* wp = reinterpret_cast<const float*>(w->data) + woff;
        for (int32_t i = 0; i < k; ++i) acc += xr[i] * wp[i];
      }
      yr[c] = acc;
    }
  }
}

inline void cpu_rope_neox_qkv(
    float* qkv, int32_t seq_len, int32_t n_heads, int32_t head_dim, float theta) noexcept {
  const int32_t hidden = n_heads * head_dim;
  const int32_t half = head_dim / 2;
  for (int32_t t = 0; t < seq_len; ++t) {
    for (int32_t p = 0; p < half; ++p) {
      const float freq = static_cast<float>(t) *
                         std::pow(theta, -2.0f * static_cast<float>(p) / static_cast<float>(head_dim));
      const float c = std::cos(freq);
      const float s = std::sin(freq);
      for (int32_t h = 0; h < n_heads; ++h) {
        const int64_t base = static_cast<int64_t>(t) * (3 * hidden) + static_cast<int64_t>(h) * head_dim;
        for (int32_t part = 0; part < 2; ++part) {
          float* ptr = qkv + base + static_cast<int64_t>(part) * hidden;
          const float x0 = ptr[p];
          const float x1 = ptr[p + half];
          ptr[p] = x0 * c - x1 * s;
          ptr[p + half] = x0 * s + x1 * c;
        }
      }
    }
  }
}

inline void cpu_bidir_attn(
    const float* q, const float* k, const float* v, float* out,
    int32_t seq_len, int32_t n_heads, int32_t head_dim,
    int32_t qkv_stride, int32_t swa_half_window) noexcept {
  const int32_t hidden = n_heads * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(static_cast<size_t>(seq_len));
  for (int32_t qi = 0; qi < seq_len; ++qi) {
    const int32_t k_start = (swa_half_window > 0 && qi > swa_half_window)
                                ? (qi - swa_half_window)
                                : 0;
    const int32_t k_end = (swa_half_window > 0 && qi + swa_half_window + 1 < seq_len)
                              ? (qi + swa_half_window + 1)
                              : seq_len;
    for (int32_t h = 0; h < n_heads; ++h) {
      const int64_t hoff = static_cast<int64_t>(h) * head_dim;
      const float* qr = q + static_cast<int64_t>(qi) * qkv_stride + hoff;
      float m = -1e30f;
      for (int32_t ki = k_start; ki < k_end; ++ki) {
        const float* kr = k + static_cast<int64_t>(ki) * qkv_stride + hoff;
        float dot = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        const float sc = dot * scale;
        scores[static_cast<size_t>(ki)] = sc;
        if (sc > m) m = sc;
      }
      float l = 0.0f;
      for (int32_t ki = k_start; ki < k_end; ++ki) {
        const float e = std::exp(scores[static_cast<size_t>(ki)] - m);
        scores[static_cast<size_t>(ki)] = e;
        l += e;
      }
      float* orow = out + static_cast<int64_t>(qi) * hidden + hoff;
      std::fill(orow, orow + head_dim, 0.0f);
      const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
      for (int32_t ki = k_start; ki < k_end; ++ki) {
        const float p = scores[static_cast<size_t>(ki)] * inv_l;
        const float* vr = v + static_cast<int64_t>(ki) * qkv_stride + hoff;
        for (int32_t d = 0; d < head_dim; ++d) orow[d] += p * vr[d];
      }
    }
  }
}

inline void l2_normalize_inplace(std::vector<float>& v) noexcept {
  double sq = 0.0;
  for (float x : v) sq += static_cast<double>(x) * static_cast<double>(x);
  if (sq > 0.0) {
    const float inv = static_cast<float>(1.0 / std::sqrt(sq));
    for (float& x : v) x *= inv;
  }
}

}  // namespace detail

class EncoderEngine {
 public:
  EncoderEngine() = default;
  ~EncoderEngine() { shutdown(); }

  EncoderEngine(const EncoderEngine&) = delete;
  EncoderEngine& operator=(const EncoderEngine&) = delete;

  [[nodiscard]] bool load(
      const std::string& gguf_path,
      const EncoderEngineOptions& opts,
      std::string& err) {
    shutdown();
    opts_ = opts;
    if (!load_encoder_gguf(gguf_path, model_, err)) return false;
    if (!tokenizer_.load_from_gguf(gguf_path, err)) return false;

    apply_option_overrides();
    max_seq_ = (opts_.max_seq > 0)
                   ? std::min(opts_.max_seq, model_.cfg.n_ctx)
                   : std::min(model_.cfg.n_ctx, 8192);

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (opts_.device == EncoderDeviceMode::Aql ||
        (opts_.device == EncoderDeviceMode::Auto && !opts_.hsaco_path.empty())) {
      std::string aql_err;
      if (init_aql(aql_err)) {
        using_aql_ = true;
      } else if (opts_.device == EncoderDeviceMode::Aql) {
        err = "Catalyst-AQL init failed: " + aql_err;
        return false;
      }
    }
#else
    if (opts_.device == EncoderDeviceMode::Aql) {
      err = "binary built without ANNUL_BACKEND_CATALYST_AQL";
      return false;
    }
#endif
    loaded_ = true;
    return true;
  }

  // Test helper: load from an in-memory GGUF buffer (optionally with tokenizer).
  [[nodiscard]] bool load_model_from_memory(
      std::span<const uint8_t> bytes,
      const EncoderEngineOptions& opts,
      std::string& err,
      bool load_tokenizer = false) {
    shutdown();
    opts_ = opts;
    if (!load_encoder_from_memory(bytes, model_, err)) return false;
    if (load_tokenizer) {
      if (!tokenizer_.load_from_memory(bytes, err)) return false;
    }
    apply_option_overrides();
    max_seq_ = (opts_.max_seq > 0)
                   ? std::min(opts_.max_seq, model_.cfg.n_ctx)
                   : model_.cfg.n_ctx;
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (opts_.device == EncoderDeviceMode::Aql ||
        (opts_.device == EncoderDeviceMode::Auto && !opts_.hsaco_path.empty())) {
      std::string aql_err;
      if (init_aql(aql_err)) {
        using_aql_ = true;
      } else if (opts_.device == EncoderDeviceMode::Aql) {
        err = "Catalyst-AQL init failed: " + aql_err;
        return false;
      }
    }
#else
    if (opts_.device == EncoderDeviceMode::Aql) {
      err = "binary built without ANNUL_BACKEND_CATALYST_AQL";
      return false;
    }
#endif
    loaded_ = true;
    return true;
  }

  void shutdown() {
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
    if (aql_ready_) {
      for (auto& b : owned_bos_) kfd_->free_buffer(b);
      owned_bos_.clear();
      kfd_->unload_hsaco(hsaco_);
      kfd_->shutdown();
      kfd_.reset();
      aql_ready_ = false;
    }
#endif
    using_aql_ = false;
    loaded_ = false;
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool using_aql() const noexcept { return using_aql_; }
  [[nodiscard]] int32_t max_seq() const noexcept { return max_seq_; }
  [[nodiscard]] const EncoderArchConfig& config() const noexcept { return model_.cfg; }
  [[nodiscard]] const EncoderTokenizer& tokenizer() const noexcept { return tokenizer_; }

  [[nodiscard]] const char* device_name() const noexcept {
    return using_aql_ ? "catalyst-aql" : "cpu";
  }

  [[nodiscard]] static const char* pooling_name(EncoderPoolingKind p) noexcept {
    switch (p) {
      case EncoderPoolingKind::Cls: return "cls";
      case EncoderPoolingKind::Mean: return "mean";
      case EncoderPoolingKind::SpladeMlm: return "splade";
      case EncoderPoolingKind::RankMeanGelu: return "rank";
    }
    return "unknown";
  }

  [[nodiscard]] bool encode_text(
      std::string_view text,
      std::vector<float>& out,
      int32_t& out_tokens,
      std::string& err) {
    if (!loaded_ || !tokenizer_.loaded()) {
      err = "encoder/tokenizer not loaded";
      return false;
    }
    const auto ids = tokenizer_.encode_single(text, max_seq_);
    out_tokens = static_cast<int32_t>(ids.size());
    return forward_ids(ids, out, err);
  }

  [[nodiscard]] bool encode_batch(
      std::span<const std::string> texts,
      std::vector<std::vector<float>>& outs,
      int64_t& total_tokens,
      std::string& err) {
    if (!loaded_ || !tokenizer_.loaded()) {
      err = "encoder/tokenizer not loaded";
      return false;
    }
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(texts.size());
    total_tokens = 0;
    for (const auto& t : texts) {
      seqs.push_back(tokenizer_.encode_single(t, max_seq_));
      total_tokens += static_cast<int64_t>(seqs.back().size());
    }
    return forward_batch_ids(seqs, outs, err);
  }

  [[nodiscard]] bool score_pair(
      std::string_view query,
      std::string_view doc,
      float& out_logit,
      int32_t& out_tokens,
      std::string& err) {
    if (!loaded_ || !tokenizer_.loaded()) {
      err = "encoder/tokenizer not loaded";
      return false;
    }
    const auto ids = tokenizer_.encode_pair(query, doc, max_seq_);
    out_tokens = static_cast<int32_t>(ids.size());
    std::vector<float> out;
    if (!forward_ids(ids, out, err)) return false;
    if (out.empty()) {
      err = "empty rerank head output";
      return false;
    }
    out_logit = out[0];
    return true;
  }

  [[nodiscard]] bool score_batch(
      std::string_view query,
      std::span<const std::string> docs,
      std::vector<float>& out_logits,
      int64_t& total_tokens,
      std::string& err) {
    if (!loaded_ || !tokenizer_.loaded()) {
      err = "encoder/tokenizer not loaded";
      return false;
    }
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(docs.size());
    total_tokens = 0;
    for (const auto& d : docs) {
      seqs.push_back(tokenizer_.encode_pair(query, d, max_seq_));
      total_tokens += static_cast<int64_t>(seqs.back().size());
    }
    std::vector<std::vector<float>> outs;
    if (!forward_batch_ids(seqs, outs, err)) return false;
    out_logits.resize(docs.size(), 0.0f);
    for (size_t i = 0; i < docs.size(); ++i) {
      if (outs[i].empty()) {
        err = "empty rerank head output";
        return false;
      }
      out_logits[i] = outs[i][0];
    }
    return true;
  }

  [[nodiscard]] bool forward_batch_ids(
      std::span<const std::vector<int32_t>> seqs,
      std::vector<std::vector<float>>& outs,
      std::string& err) {
    if (using_aql_) return forward_batch_ids_aql(seqs, outs, err);
    outs.clear();
    outs.resize(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (!forward_ids_cpu(seqs[i], outs[i], err)) return false;
    }
    return true;
  }

  [[nodiscard]] bool forward_ids(
      std::span<const int32_t> ids,
      std::vector<float>& out,
      std::string& err) {
    if (using_aql_) return forward_ids_aql(ids, out, err);
    return forward_ids_cpu(ids, out, err);
  }

  // Exact FP32 CPU reference (always available for parity verification).
  [[nodiscard]] bool forward_ids_cpu(
      std::span<const int32_t> ids,
      std::vector<float>& out,
      std::string& err) const {
    if (ids.empty()) {
      err = "empty token sequence";
      return false;
    }
    const auto& cfg = model_.cfg;
    const int32_t seq = static_cast<int32_t>(ids.size());
    if (seq > cfg.n_ctx) {
      err = "sequence length " + std::to_string(seq) +
            " exceeds context_length " + std::to_string(cfg.n_ctx);
      return false;
    }
    const int32_t d = cfg.hidden;
    const int32_t ff = cfg.ffn_dim;
    const int32_t sd = seq * d;

    std::vector<float> h(static_cast<size_t>(sd));
    std::vector<float> tmp(static_cast<size_t>(sd));
    std::vector<float> norm_x(static_cast<size_t>(sd));
    std::vector<float> qkv(static_cast<size_t>(seq) * static_cast<size_t>(3 * d));
    std::vector<float> q(static_cast<size_t>(sd));
    std::vector<float> k(static_cast<size_t>(sd));
    std::vector<float> v(static_cast<size_t>(sd));
    std::vector<float> attn_out(static_cast<size_t>(sd));
    std::vector<float> ffn_up(static_cast<size_t>(seq) * static_cast<size_t>(2 * ff));
    std::vector<float> ffn_act(static_cast<size_t>(seq) * static_cast<size_t>(ff));

    // 1. Embeddings + token_embd_norm.
    for (int32_t t = 0; t < seq; ++t) {
      const int32_t id = ids[static_cast<size_t>(t)];
      if (id < 0 || id >= cfg.vocab_size) {
        err = "token id out of range: " + std::to_string(id);
        return false;
      }
      const size_t t_off = static_cast<size_t>(id) * static_cast<size_t>(d);
      const size_t p_off = static_cast<size_t>(t) * static_cast<size_t>(d);
      for (int32_t j = 0; j < d; ++j) {
        float val = tensor_elem_f32(*model_.token_embd, t_off + static_cast<size_t>(j));
        if (model_.position_embd) {
          val += tensor_elem_f32(*model_.position_embd, p_off + static_cast<size_t>(j));
        }
        if (model_.token_types) {
          val += tensor_elem_f32(*model_.token_types, static_cast<size_t>(j));
        }
        tmp[p_off + static_cast<size_t>(j)] = val;
      }
    }
    detail::cpu_layernorm(tmp.data(), nullptr, model_.token_embd_norm_w,
                          model_.token_embd_norm_b, h.data(), seq, d, cfg.norm_eps);

    // 2. Encoder layers.
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const auto& lw = model_.layers[static_cast<size_t>(l)];
      if (cfg.arch == EncoderArchKind::Bert) {
        // Post-LN BERT / XLM-RoBERTa / DistilBERT block.
        detail::cpu_linear(h.data(), lw.attn_q_w, lw.attn_q_b, q.data(), seq, d, d);
        detail::cpu_linear(h.data(), lw.attn_k_w, lw.attn_k_b, k.data(), seq, d, d);
        detail::cpu_linear(h.data(), lw.attn_v_w, lw.attn_v_b, v.data(), seq, d, d);
        detail::cpu_bidir_attn(q.data(), k.data(), v.data(), attn_out.data(),
                               seq, cfg.n_heads, cfg.head_dim, d, 0);
        detail::cpu_linear(attn_out.data(), lw.attn_o_w, lw.attn_o_b, tmp.data(), seq, d, d);
        detail::cpu_layernorm(tmp.data(), h.data(), lw.attn_out_norm_w,
                              lw.attn_out_norm_b, norm_x.data(), seq, d, cfg.norm_eps);

        detail::cpu_linear(norm_x.data(), lw.ffn_up_w, lw.ffn_up_b, ffn_act.data(), seq, d, ff);
        for (float& x : ffn_act) x = detail::cpu_gelu(x, cfg.gelu_tanh_approx);
        detail::cpu_linear(ffn_act.data(), lw.ffn_down_w, lw.ffn_down_b, tmp.data(), seq, ff, d);
        detail::cpu_layernorm(tmp.data(), norm_x.data(), lw.layer_out_norm_w,
                              lw.layer_out_norm_b, h.data(), seq, d, cfg.norm_eps);
      } else {
        // Pre-LN bias-free ModernBERT block.
        const float* attn_in = h.data();
        if (lw.attn_norm_w) {
          detail::cpu_layernorm(h.data(), nullptr, lw.attn_norm_w, nullptr,
                                norm_x.data(), seq, d, cfg.norm_eps);
          attn_in = norm_x.data();
        }
        detail::cpu_linear(attn_in, lw.attn_qkv_w, nullptr, qkv.data(), seq, d, 3 * d);
        detail::cpu_rope_neox_qkv(qkv.data(), seq, cfg.n_heads, cfg.head_dim,
                                  cfg.layer_rope_theta(l));
        const int32_t swa_half = (opts_.swa_window_override >= 0)
                                     ? (cfg.layer_is_global(l) ? 0 : opts_.swa_window_override / 2)
                                     : cfg.layer_swa_half_window(l);
        detail::cpu_bidir_attn(qkv.data(), qkv.data() + d, qkv.data() + 2 * d,
                               attn_out.data(), seq, cfg.n_heads, cfg.head_dim,
                               3 * d, swa_half);
        detail::cpu_linear(attn_out.data(), lw.attn_o_w, nullptr, tmp.data(), seq, d, d);
        for (int32_t i = 0; i < sd; ++i) h[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];

        detail::cpu_layernorm(h.data(), nullptr, lw.ffn_norm_w, nullptr,
                              norm_x.data(), seq, d, cfg.norm_eps);
        detail::cpu_linear(norm_x.data(), lw.ffn_up_w, nullptr, ffn_up.data(), seq, d, 2 * ff);
        for (int32_t t = 0; t < seq; ++t) {
          const int64_t in_row = static_cast<int64_t>(t) * (2 * ff);
          const int64_t out_row = static_cast<int64_t>(t) * ff;
          for (int32_t j = 0; j < ff; ++j) {
            ffn_act[static_cast<size_t>(out_row + j)] =
                detail::cpu_gelu(ffn_up[static_cast<size_t>(in_row + j)], cfg.gelu_tanh_approx) *
                ffn_up[static_cast<size_t>(in_row + ff + j)];
          }
        }
        detail::cpu_linear(ffn_act.data(), lw.ffn_down_w, nullptr, tmp.data(), seq, ff, d);
        for (int32_t i = 0; i < sd; ++i) h[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];
      }
    }

    if (model_.output_norm_w) {
      detail::cpu_layernorm(h.data(), nullptr, model_.output_norm_w, nullptr,
                            tmp.data(), seq, d, cfg.norm_eps);
      h.swap(tmp);
    }

    // 3. Pooling / MLM / Classification head.
    if (cfg.pooling == EncoderPoolingKind::SpladeMlm) {
      if (!model_.cls_w || !model_.cls_norm_w) {
        err = "SPLADE MLM head tensors missing";
        return false;
      }
      detail::cpu_linear(h.data(), model_.cls_w, model_.cls_b, tmp.data(), seq, d, d);
      for (float& x : tmp) x = detail::cpu_gelu(x, false);  // DistilBERT MLM uses gelu_erf
      detail::cpu_layernorm(tmp.data(), nullptr, model_.cls_norm_w, model_.cls_norm_b,
                            h.data(), seq, d, cfg.norm_eps);
      out.assign(static_cast<size_t>(cfg.vocab_size), 0.0f);
      for (int32_t vi = 0; vi < cfg.vocab_size; ++vi) {
        const float bv = model_.output_b
                             ? tensor_elem_f32(*model_.output_b, static_cast<size_t>(vi))
                             : 0.0f;
        const size_t e_off = static_cast<size_t>(vi) * static_cast<size_t>(d);
        float best = 0.0f;
        for (int32_t t = 0; t < seq; ++t) {
          const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(d);
          float dot = bv;
          for (int32_t j = 0; j < d; ++j) {
            dot += ht[j] * tensor_elem_f32(*model_.token_embd, e_off + static_cast<size_t>(j));
          }
          if (dot > 0.0f) {
            const float sp = std::log1p(dot);
            if (sp > best) best = sp;
          }
        }
        out[static_cast<size_t>(vi)] = best;
      }
      return true;
    }

    if (cfg.pooling == EncoderPoolingKind::RankMeanGelu) {
      if (!model_.cls_out_w) {
        err = "rerank cls.output.weight missing";
        return false;
      }
      std::vector<float> pooled(static_cast<size_t>(d), 0.0f);
      for (int32_t t = 0; t < seq; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(d);
        for (int32_t j = 0; j < d; ++j) pooled[static_cast<size_t>(j)] += ht[j];
      }
      const float inv_s = 1.0f / static_cast<float>(seq);
      for (float& x : pooled) x *= inv_s;

      std::vector<float> head_h = pooled;
      if (model_.cls_w) {
        head_h.assign(static_cast<size_t>(d), 0.0f);
        detail::cpu_linear(pooled.data(), model_.cls_w, model_.cls_b, head_h.data(), 1, d, d);
        for (float& x : head_h) x = detail::cpu_gelu(x, cfg.gelu_tanh_approx);
        if (model_.cls_norm_w) {
          std::vector<float> normed(static_cast<size_t>(d));
          detail::cpu_layernorm(head_h.data(), nullptr, model_.cls_norm_w, model_.cls_norm_b,
                                normed.data(), 1, d, cfg.norm_eps);
          head_h.swap(normed);
        }
      }
      out.assign(static_cast<size_t>(cfg.n_cls_out), 0.0f);
      detail::cpu_linear(head_h.data(), model_.cls_out_w, model_.cls_out_b,
                         out.data(), 1, d, cfg.n_cls_out);
      return true;
    }

    // CLS or Mean dense pooling.
    out.assign(static_cast<size_t>(d), 0.0f);
    if (cfg.pooling == EncoderPoolingKind::Cls) {
      std::memcpy(out.data(), h.data(), static_cast<size_t>(d) * sizeof(float));
    } else {
      for (int32_t t = 0; t < seq; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * static_cast<size_t>(d);
        for (int32_t j = 0; j < d; ++j) out[static_cast<size_t>(j)] += ht[j];
      }
      const float inv_s = 1.0f / static_cast<float>(seq);
      for (float& x : out) x *= inv_s;
    }
    if (do_l2_norm()) detail::l2_normalize_inplace(out);
    return true;
  }

  // Catalyst-AQL GFX1151 GPU path (single burst + single doorbell per forward).
  [[nodiscard]] bool forward_ids_aql(
      std::span<const int32_t> ids,
      std::vector<float>& out,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL)
    (void)ids; (void)out;
    err = "binary built without ANNUL_BACKEND_CATALYST_AQL";
    return false;
#else
    if (!aql_ready_) {
      err = "Catalyst-AQL runtime not initialized";
      return false;
    }
    if (ids.empty()) {
      err = "empty token sequence";
      return false;
    }
    const int32_t seq = static_cast<int32_t>(ids.size());
    if (seq > max_seq_) {
      err = "sequence length " + std::to_string(seq) +
            " exceeds allocated max_seq " + std::to_string(max_seq_);
      return false;
    }
    std::lock_guard<std::mutex> lock(aql_mutex_);
    std::memcpy(buf_ids_.cpu_ptr, ids.data(), static_cast<size_t>(seq) * sizeof(int32_t));
    const bool use_wmma_attn =
        (model_.cfg.head_dim == 64 && seq >= 16 && k_attn_wmma_ != nullptr);
    const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
    if (!submit_packed_aql_burst_locked(/*batch_b=*/1, /*total_tokens=*/seq,
                                        /*n_attn_blocks=*/static_cast<uint32_t>((static_cast<uint32_t>(seq) + attn_bq - 1u) / attn_bq),
                                        /*packed=*/false, use_wmma_attn, err)) {
      return false;
    }
    const int32_t out_len = model_.cfg.output_dim();
    out.resize(static_cast<size_t>(out_len));
    std::memcpy(out.data(), buf_out_.cpu_ptr, static_cast<size_t>(out_len) * sizeof(float));
    return true;
#endif
  }

  // Packed varlen Catalyst-AQL GPU batching: packs multiple sequences into one
  // contiguous [total_tokens, hidden] activation matrix and runs ONE GPU burst
  // per mega-batch (splitting cleanly if total_tokens > max_batch_tokens_ or
  // B > max_out_batch_).
  [[nodiscard]] bool forward_batch_ids_aql(
      std::span<const std::vector<int32_t>> seqs,
      std::vector<std::vector<float>>& outs,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL)
    (void)seqs; (void)outs;
    err = "binary built without ANNUL_BACKEND_CATALYST_AQL";
    return false;
#else
    if (!aql_ready_) {
      err = "Catalyst-AQL runtime not initialized";
      return false;
    }
    if (seqs.empty()) {
      outs.clear();
      return true;
    }
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (seqs[i].empty()) {
        err = "empty token sequence at batch index " + std::to_string(i);
        return false;
      }
      if (static_cast<int32_t>(seqs[i].size()) > max_seq_) {
        err = "sequence length " + std::to_string(seqs[i].size()) +
              " exceeds allocated max_seq " + std::to_string(max_seq_);
        return false;
      }
    }

    const int32_t out_len = model_.cfg.output_dim();
    outs.resize(seqs.size());

    if (seqs.size() == 1u) {
      return forward_ids_aql(seqs[0], outs[0], err);
    }

    std::lock_guard<std::mutex> lock(aql_mutex_);
    auto* ids_dst = static_cast<int32_t*>(buf_ids_.cpu_ptr);
    auto* pos_dst = static_cast<int32_t*>(buf_pos_.cpu_ptr);
    auto* offs_dst = static_cast<int32_t*>(buf_seq_offs_.cpu_ptr);
    auto* blk_seq_dst = static_cast<int32_t*>(buf_attn_blk_seq_.cpu_ptr);
    auto* blk_qoff_dst = static_cast<int32_t*>(buf_attn_blk_qoff_.cpu_ptr);
    const auto* out_src = static_cast<const float*>(buf_out_.cpu_ptr);

    size_t idx = 0;
    while (idx < seqs.size()) {
      int32_t total_tokens = 0;
      int32_t batch_b = 0;
      int32_t max_slen_in_batch = 0;
      const size_t start_idx = idx;

      // Pass 1: greedily determine which sequences fit in this mega-batch.
      size_t end_idx = idx;
      uint32_t worst_blks = 0;
      while (end_idx < seqs.size()) {
        const int32_t slen = static_cast<int32_t>(seqs[end_idx].size());
        const uint32_t seq_blks_8 = static_cast<uint32_t>((slen + 7) / 8);
        if (batch_b > 0 &&
            (total_tokens + slen > max_batch_tokens_ ||
             batch_b >= max_out_batch_ ||
             worst_blks + seq_blks_8 > max_attn_blocks_)) {
          break;
        }
        total_tokens += slen;
        worst_blks += seq_blks_8;
        if (slen > max_slen_in_batch) max_slen_in_batch = slen;
        ++batch_b;
        ++end_idx;
      }

      // Pass 2: pack tokens, positions, offsets, and attention block map.
      const bool use_wmma_attn =
          (model_.cfg.head_dim == 64 && max_slen_in_batch >= 16 && k_attn_wmma_ != nullptr);
      const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
      int32_t tok_cursor = 0;
      uint32_t n_attn_blocks = 0;
      for (int32_t b = 0; b < batch_b; ++b) {
        const auto& s = seqs[start_idx + static_cast<size_t>(b)];
        const int32_t slen = static_cast<int32_t>(s.size());
        const uint32_t seq_blks =
            static_cast<uint32_t>((static_cast<uint32_t>(slen) + attn_bq - 1u) / attn_bq);
        offs_dst[b] = tok_cursor;
        std::memcpy(ids_dst + tok_cursor, s.data(),
                    static_cast<size_t>(slen) * sizeof(int32_t));
        for (int32_t p = 0; p < slen; ++p) pos_dst[tok_cursor + p] = p;
        for (uint32_t qb = 0; qb < seq_blks; ++qb) {
          blk_seq_dst[n_attn_blocks + qb] = b;
          blk_qoff_dst[n_attn_blocks + qb] = static_cast<int32_t>(qb * attn_bq);
        }
        tok_cursor += slen;
        n_attn_blocks += seq_blks;
      }
      offs_dst[batch_b] = total_tokens;
      idx = end_idx;

      const bool packed = (batch_b > 1);
      if (!submit_packed_aql_burst_locked(batch_b, total_tokens, n_attn_blocks,
                                          packed, use_wmma_attn, err)) {
        return false;
      }
      for (int32_t b = 0; b < batch_b; ++b) {
        auto& dst = outs[start_idx + static_cast<size_t>(b)];
        dst.resize(static_cast<size_t>(out_len));
        std::memcpy(dst.data(),
                    out_src + static_cast<size_t>(b) * static_cast<size_t>(out_len),
                    static_cast<size_t>(out_len) * sizeof(float));
      }
    }
    return true;
#endif
  }

 private:
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  [[nodiscard]] bool submit_packed_aql_burst_locked(
      int32_t batch_b,
      int32_t total_tokens,
      uint32_t n_attn_blocks,
      bool packed,
      bool use_wmma_attn,
      std::string& err) {
    const auto& cfg = model_.cfg;
    pkts_scratch_.clear();
    size_t ka_slot = 0;
    const auto hctx = kfd_->hidden_kernarg_context();
    auto* ka_base = static_cast<uint8_t*>(buf_kernarg_.cpu_ptr);

    auto push_dispatch = [&](const catalyst::AqlKernelInfo* k,
                             uint32_t gx, uint32_t gy, uint32_t gz,
                             uint16_t bx, uint16_t by, uint16_t bz,
                             auto&& fill_fn) -> bool {
      if (!k) { err = "missing kernel in hsaco"; return false; }
      if (ka_slot >= max_kernarg_slots_) { err = "kernarg slab exhausted"; return false; }
      const size_t off = ka_slot * kKernargStride;
      catalyst::KernargPacker packer(*k, {ka_base + off, kKernargStride});
      if (!fill_fn(packer)) return false;
      if (!packer.finalize(gx, gy, gz, bx, by, bz, err, hctx)) return false;
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!kfd_->make_dispatch_packet(
              hsaco_, *k, buf_kernarg_.va + off, gx, gy, gz, bx, by, bz, pkt, err)) {
        return false;
      }
      pkts_scratch_.push_back(pkt);
      ++ka_slot;
      return true;
    };

    const int32_t d = cfg.hidden;
    const int32_t ff = cfg.ffn_dim;
    const int32_t sd = total_tokens * d;
    const uint64_t va_pos = packed ? buf_pos_.va : 0ull;
    const uint64_t va_offs = packed ? buf_seq_offs_.va : 0ull;
    const uint64_t va_bseq = packed ? buf_attn_blk_seq_.va : 0ull;
    const uint64_t va_bqoff = packed ? buf_attn_blk_qoff_.va : 0ull;
    const int32_t tanh_flag = cfg.gelu_tanh_approx ? 1 : 0;

    auto gemm_m = [&](uint64_t x_va, uint64_t w_va, uint64_t b_va, uint64_t y_va,
                      int32_t m_rows, int32_t k, int32_t n,
                      const GgufTensorView* w_tv, const GgufTensorView* b_tv) {
      const bool use_wmma_64x128 = (m_rows >= 48 && n >= 256 && k_gemm_wmma_64x128_ != nullptr);
      const bool use_wmma_64x64 = (!use_wmma_64x128 && m_rows >= 12 && k_gemm_wmma_ != nullptr);
      const catalyst::AqlKernelInfo* kern =
          use_wmma_64x128 ? k_gemm_wmma_64x128_
                          : (use_wmma_64x64 ? k_gemm_wmma_ : k_gemm_);
      const uint32_t gx = use_wmma_64x128 ? static_cast<uint32_t>((n + 127) / 128)
                                          : (use_wmma_64x64 ? static_cast<uint32_t>((n + 63) / 64)
                                                            : static_cast<uint32_t>((n + 7) / 8));
      const uint32_t gy = (use_wmma_64x128 || use_wmma_64x64)
                              ? static_cast<uint32_t>((m_rows + 63) / 64)
                              : static_cast<uint32_t>((m_rows + 3) / 4);
      return push_dispatch(kern, gx, gy, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(x_va, err) &&
                                    p.push_ptr(w_va, err) &&
                                    p.push_ptr(b_va, err) &&
                                    p.push_ptr(y_va, err) &&
                                    p.push<int32_t>(m_rows, err) &&
                                    p.push<int32_t>(k, err) &&
                                    p.push<int32_t>(n, err) &&
                                    p.push<int32_t>(is_f32(w_tv), err) &&
                                    p.push<int32_t>(is_f16(b_tv), err);
                           });
    };

    auto gemm = [&](uint64_t x_va, uint64_t w_va, uint64_t b_va, uint64_t y_va,
                    int32_t k, int32_t n,
                    const GgufTensorView* w_tv, const GgufTensorView* b_tv) {
      return gemm_m(x_va, w_va, b_va, y_va, total_tokens, k, n, w_tv, b_tv);
    };

    // 1. Embeddings + token_embd_norm.
    if (!push_dispatch(k_embed_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                       [&](catalyst::KernargPacker& p) {
                         return p.push_ptr(buf_ids_.va, err) &&
                                p.push_ptr(va_pos, err) &&
                                p.push_ptr(va_tok_embd_, err) &&
                                p.push_ptr(va_pos_embd_, err) &&
                                p.push_ptr(va_type_embd_, err) &&
                                p.push_ptr(buf_tmp_.va, err) &&
                                p.push<int32_t>(total_tokens, err) &&
                                p.push<int32_t>(d, err) &&
                                p.push<int32_t>(is_f32(model_.token_embd), err) &&
                                p.push<int32_t>(is_f16(model_.position_embd), err) &&
                                p.push<int32_t>(is_f16(model_.token_types), err);
                       })) return false;

    if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                       [&](catalyst::KernargPacker& p) {
                         return p.push_ptr(buf_tmp_.va, err) &&
                                p.push_ptr(0ull, err) &&
                                p.push_ptr(va_tok_norm_w_, err) &&
                                p.push_ptr(va_tok_norm_b_, err) &&
                                p.push_ptr(buf_h_.va, err) &&
                                p.push<int32_t>(total_tokens, err) &&
                                p.push<int32_t>(d, err) &&
                                p.push<float>(cfg.norm_eps, err) &&
                                p.push<int32_t>(is_f16(model_.token_embd_norm_w), err) &&
                                p.push<int32_t>(is_f16(model_.token_embd_norm_b), err);
                       })) return false;

    // 2. Encoder layers.
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const auto& lw = model_.layers[static_cast<size_t>(l)];
      const auto& dly = dev_layers_[static_cast<size_t>(l)];
      if (cfg.arch == EncoderArchKind::Bert) {
        if (!gemm(buf_h_.va, dly.q_w, dly.q_b, buf_q_.va, d, d, lw.attn_q_w, lw.attn_q_b) ||
            !gemm(buf_h_.va, dly.k_w, dly.k_b, buf_k_.va, d, d, lw.attn_k_w, lw.attn_k_b) ||
            !gemm(buf_h_.va, dly.v_w, dly.v_b, buf_v_.va, d, d, lw.attn_v_w, lw.attn_v_b)) {
          return false;
        }
        const catalyst::AqlKernelInfo* attn_kern = use_wmma_attn ? k_attn_wmma_ : k_attn_;
        const uint16_t attn_bx = use_wmma_attn ? 128u : 256u;
        if (!push_dispatch(attn_kern, n_attn_blocks,
                           static_cast<uint32_t>(cfg.n_heads), 1u, attn_bx, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_q_.va, err) &&
                                    p.push_ptr(buf_k_.va, err) &&
                                    p.push_ptr(buf_v_.va, err) &&
                                    p.push_ptr(buf_attn_.va, err) &&
                                    p.push_ptr(va_offs, err) &&
                                    p.push_ptr(va_bseq, err) &&
                                    p.push_ptr(va_bqoff, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(cfg.n_heads, err) &&
                                    p.push<int32_t>(cfg.head_dim, err) &&
                                    p.push<int32_t>(d, err) &&
                                    p.push<int32_t>(0, err);
                           })) return false;
        if (!gemm(buf_attn_.va, dly.o_w, dly.o_b, buf_tmp_.va, d, d, lw.attn_o_w, lw.attn_o_b)) {
          return false;
        }
        if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_tmp_.va, err) &&
                                    p.push_ptr(buf_h_.va, err) &&
                                    p.push_ptr(dly.attn_out_norm_w, err) &&
                                    p.push_ptr(dly.attn_out_norm_b, err) &&
                                    p.push_ptr(buf_norm_.va, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(d, err) &&
                                    p.push<float>(cfg.norm_eps, err) &&
                                    p.push<int32_t>(is_f16(lw.attn_out_norm_w), err) &&
                                    p.push<int32_t>(is_f16(lw.attn_out_norm_b), err);
                           })) return false;
        if (!gemm(buf_norm_.va, dly.ffn_up_w, dly.ffn_up_b, buf_ffn_act_.va,
                  d, ff, lw.ffn_up_w, lw.ffn_up_b)) return false;
        if (!push_dispatch(k_gelu_, static_cast<uint32_t>((total_tokens * ff + 255) / 256),
                           1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_ffn_act_.va, err) &&
                                    p.push<int32_t>(total_tokens * ff, err) &&
                                    p.push<int32_t>(tanh_flag, err);
                           })) return false;
        if (!gemm(buf_ffn_act_.va, dly.ffn_down_w, dly.ffn_down_b, buf_tmp_.va,
                  ff, d, lw.ffn_down_w, lw.ffn_down_b)) return false;
        if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_tmp_.va, err) &&
                                    p.push_ptr(buf_norm_.va, err) &&
                                    p.push_ptr(dly.layer_out_norm_w, err) &&
                                    p.push_ptr(dly.layer_out_norm_b, err) &&
                                    p.push_ptr(buf_h_.va, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(d, err) &&
                                    p.push<float>(cfg.norm_eps, err) &&
                                    p.push<int32_t>(is_f16(lw.layer_out_norm_w), err) &&
                                    p.push<int32_t>(is_f16(lw.layer_out_norm_b), err);
                           })) return false;
      } else {
        uint64_t attn_in_va = buf_h_.va;
        if (dly.attn_norm_w != 0ull) {
          if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                             [&](catalyst::KernargPacker& p) {
                               return p.push_ptr(buf_h_.va, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(dly.attn_norm_w, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(buf_norm_.va, err) &&
                                      p.push<int32_t>(total_tokens, err) &&
                                      p.push<int32_t>(d, err) &&
                                      p.push<float>(cfg.norm_eps, err) &&
                                      p.push<int32_t>(is_f16(lw.attn_norm_w), err) &&
                                      p.push<int32_t>(0, err);
                             })) return false;
          attn_in_va = buf_norm_.va;
        }
        if (!gemm(attn_in_va, dly.qkv_w, 0ull, buf_qkv_.va, d, 3 * d, lw.attn_qkv_w, nullptr)) {
          return false;
        }
        if (!push_dispatch(k_rope_, static_cast<uint32_t>(total_tokens),
                           static_cast<uint32_t>(cfg.n_heads), 1u, 64u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_qkv_.va, err) &&
                                    p.push_ptr(va_pos, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(cfg.n_heads, err) &&
                                    p.push<int32_t>(cfg.head_dim, err) &&
                                    p.push<float>(cfg.layer_rope_theta(l), err);
                           })) return false;
        const int32_t swa_half = (opts_.swa_window_override >= 0)
                                     ? (cfg.layer_is_global(l) ? 0 : opts_.swa_window_override / 2)
                                     : cfg.layer_swa_half_window(l);
        const catalyst::AqlKernelInfo* attn_kern = use_wmma_attn ? k_attn_wmma_ : k_attn_;
        const uint16_t attn_bx = use_wmma_attn ? 128u : 256u;
        if (!push_dispatch(attn_kern, n_attn_blocks,
                           static_cast<uint32_t>(cfg.n_heads), 1u, attn_bx, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_qkv_.va, err) &&
                                    p.push_ptr(buf_qkv_.va + static_cast<uint64_t>(d) * 4u, err) &&
                                    p.push_ptr(buf_qkv_.va + static_cast<uint64_t>(2 * d) * 4u, err) &&
                                    p.push_ptr(buf_attn_.va, err) &&
                                    p.push_ptr(va_offs, err) &&
                                    p.push_ptr(va_bseq, err) &&
                                    p.push_ptr(va_bqoff, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(cfg.n_heads, err) &&
                                    p.push<int32_t>(cfg.head_dim, err) &&
                                    p.push<int32_t>(3 * d, err) &&
                                    p.push<int32_t>(swa_half, err);
                           })) return false;
        if (!gemm(buf_attn_.va, dly.o_w, 0ull, buf_tmp_.va, d, d, lw.attn_o_w, nullptr)) {
          return false;
        }
        if (!push_dispatch(k_add_, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_h_.va, err) &&
                                    p.push_ptr(buf_tmp_.va, err) &&
                                    p.push_ptr(buf_h_.va, err) &&
                                    p.push<int32_t>(sd, err);
                           })) return false;
        if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_h_.va, err) &&
                                    p.push_ptr(0ull, err) &&
                                    p.push_ptr(dly.ffn_norm_w, err) &&
                                    p.push_ptr(0ull, err) &&
                                    p.push_ptr(buf_norm_.va, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(d, err) &&
                                    p.push<float>(cfg.norm_eps, err) &&
                                    p.push<int32_t>(is_f16(lw.ffn_norm_w), err) &&
                                    p.push<int32_t>(0, err);
                           })) return false;
        if (!gemm(buf_norm_.va, dly.ffn_up_w, 0ull, buf_ffn_up_.va,
                  d, 2 * ff, lw.ffn_up_w, nullptr)) return false;
        if (!push_dispatch(k_geglu_, static_cast<uint32_t>((ff + 255) / 256),
                           static_cast<uint32_t>(total_tokens), 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_ffn_up_.va, err) &&
                                    p.push_ptr(buf_ffn_act_.va, err) &&
                                    p.push<int32_t>(total_tokens, err) &&
                                    p.push<int32_t>(ff, err) &&
                                    p.push<int32_t>(tanh_flag, err);
                           })) return false;
        if (!gemm(buf_ffn_act_.va, dly.ffn_down_w, 0ull, buf_tmp_.va,
                  ff, d, lw.ffn_down_w, nullptr)) return false;
        if (!push_dispatch(k_add_, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_h_.va, err) &&
                                    p.push_ptr(buf_tmp_.va, err) &&
                                    p.push_ptr(buf_h_.va, err) &&
                                    p.push<int32_t>(sd, err);
                           })) return false;
      }
    }

    uint64_t final_h_va = buf_h_.va;
    if (va_out_norm_w_ != 0ull) {
      if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(buf_h_.va, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(va_out_norm_w_, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(buf_tmp_.va, err) &&
                                  p.push<int32_t>(total_tokens, err) &&
                                  p.push<int32_t>(d, err) &&
                                  p.push<float>(cfg.norm_eps, err) &&
                                  p.push<int32_t>(is_f16(model_.output_norm_w), err) &&
                                  p.push<int32_t>(0, err);
                         })) return false;
      final_h_va = buf_tmp_.va;
    }

    // 3. Pooling / MLM / Rank head — 100% inside the same AQL burst.
    if (cfg.pooling == EncoderPoolingKind::SpladeMlm) {
      if (!gemm(final_h_va, va_cls_w_, va_cls_b_, buf_norm_.va,
                d, d, model_.cls_w, model_.cls_b)) return false;
      if (!push_dispatch(k_gelu_, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(buf_norm_.va, err) &&
                                  p.push<int32_t>(sd, err) &&
                                  p.push<int32_t>(0, err);  // exact gelu_erf
                         })) return false;
      if (!push_dispatch(k_ln_, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(buf_norm_.va, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(va_cls_norm_w_, err) &&
                                  p.push_ptr(va_cls_norm_b_, err) &&
                                  p.push_ptr(buf_h_.va, err) &&
                                  p.push<int32_t>(total_tokens, err) &&
                                  p.push<int32_t>(d, err) &&
                                  p.push<float>(cfg.norm_eps, err) &&
                                  p.push<int32_t>(is_f16(model_.cls_norm_w), err) &&
                                  p.push<int32_t>(is_f16(model_.cls_norm_b), err);
                         })) return false;
      if (!push_dispatch(k_splade_, static_cast<uint32_t>((cfg.vocab_size + 7) / 8),
                         static_cast<uint32_t>(batch_b), 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(buf_h_.va, err) &&
                                  p.push_ptr(va_tok_embd_, err) &&
                                  p.push_ptr(va_out_b_, err) &&
                                  p.push_ptr(buf_out_.va, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.push<int32_t>(total_tokens, err) &&
                                  p.push<int32_t>(d, err) &&
                                  p.push<int32_t>(cfg.vocab_size, err) &&
                                  p.push<int32_t>(is_f32(model_.token_embd), err) &&
                                  p.push<int32_t>(is_f16(model_.output_b), err);
                         })) return false;
    } else if (cfg.pooling == EncoderPoolingKind::RankMeanGelu) {
      // Pool [total_tokens, d] -> [batch_b, d] into buf_norm_, then run the full
      // classification head (cls_w -> gelu -> cls_norm -> cls_out) on GPU in the
      // same burst with zero host round-trip!
      const uint64_t pool_dst = buf_norm_.va;
      if (!push_dispatch(k_pool_, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(final_h_va, err) &&
                                  p.push_ptr(pool_dst, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.push<int32_t>(total_tokens, err) &&
                                  p.push<int32_t>(d, err) &&
                                  p.push<int32_t>(1, err) &&  // mean pool
                                  p.push<int32_t>(0, err);
                         })) return false;
      uint64_t head_in_va = pool_dst;
      if (va_cls_w_ != 0ull) {
        if (!gemm_m(pool_dst, va_cls_w_, va_cls_b_, buf_attn_.va,
                    batch_b, d, d, model_.cls_w, model_.cls_b)) return false;
        if (!push_dispatch(k_gelu_, static_cast<uint32_t>((batch_b * d + 255) / 256),
                           1u, 1u, 256u, 1u, 1u,
                           [&](catalyst::KernargPacker& p) {
                             return p.push_ptr(buf_attn_.va, err) &&
                                    p.push<int32_t>(batch_b * d, err) &&
                                    p.push<int32_t>(tanh_flag, err);
                           })) return false;
        if (va_cls_norm_w_ != 0ull) {
          if (!push_dispatch(k_ln_, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                             [&](catalyst::KernargPacker& p) {
                               return p.push_ptr(buf_attn_.va, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(va_cls_norm_w_, err) &&
                                      p.push_ptr(va_cls_norm_b_, err) &&
                                      p.push_ptr(buf_h_.va, err) &&
                                      p.push<int32_t>(batch_b, err) &&
                                      p.push<int32_t>(d, err) &&
                                      p.push<float>(cfg.norm_eps, err) &&
                                      p.push<int32_t>(is_f16(model_.cls_norm_w), err) &&
                                      p.push<int32_t>(is_f16(model_.cls_norm_b), err);
                             })) return false;
          head_in_va = buf_h_.va;
        } else {
          head_in_va = buf_attn_.va;
        }
      }
      if (!gemm_m(head_in_va, va_cls_out_w_, va_cls_out_b_, buf_out_.va,
                  batch_b, d, cfg.n_cls_out, model_.cls_out_w, model_.cls_out_b)) return false;
    } else {
      const int32_t mode = (cfg.pooling == EncoderPoolingKind::Cls) ? 0 : 1;
      const int32_t l2 = do_l2_norm() ? 1 : 0;
      if (!push_dispatch(k_pool_, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                         [&](catalyst::KernargPacker& p) {
                           return p.push_ptr(final_h_va, err) &&
                                  p.push_ptr(buf_out_.va, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.push<int32_t>(total_tokens, err) &&
                                  p.push<int32_t>(d, err) &&
                                  p.push<int32_t>(mode, err) &&
                                  p.push<int32_t>(l2, err);
                         })) return false;
    }

    return kfd_->submit_raw_burst(pkts_scratch_, true, err);
  }
#endif
  void apply_option_overrides() {
    if (opts_.pooling_override >= 0 && opts_.pooling_override <= 3) {
      model_.cfg.pooling = static_cast<EncoderPoolingKind>(opts_.pooling_override);
    }
    if (opts_.gelu_tanh_override >= 0) {
      model_.cfg.gelu_tanh_approx = (opts_.gelu_tanh_override != 0);
    }
  }

  [[nodiscard]] bool do_l2_norm() const noexcept {
    if (opts_.l2_norm_override >= 0) return opts_.l2_norm_override != 0;
    return model_.cfg.l2_normalize_default;
  }

  [[nodiscard]] static int32_t is_f16(const GgufTensorView* t) noexcept {
    return (t && t->format == VellumQuantFormat::F16) ? 1 : 0;
  }
  [[nodiscard]] static int32_t is_f32(const GgufTensorView* t) noexcept {
    return (t && t->format == VellumQuantFormat::F32) ? 1 : 0;
  }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  static constexpr size_t kKernargStride = 256u;

  struct DevLayerVas {
    uint64_t attn_norm_w = 0;
    uint64_t qkv_w = 0;
    uint64_t q_w = 0, q_b = 0;
    uint64_t k_w = 0, k_b = 0;
    uint64_t v_w = 0, v_b = 0;
    uint64_t o_w = 0, o_b = 0;
    uint64_t attn_out_norm_w = 0, attn_out_norm_b = 0;
    uint64_t ffn_norm_w = 0;
    uint64_t ffn_up_w = 0, ffn_up_b = 0;
    uint64_t ffn_down_w = 0, ffn_down_b = 0;
    uint64_t layer_out_norm_w = 0, layer_out_norm_b = 0;
  };

  bool init_aql(std::string& err) {
    if (opts_.hsaco_path.empty()) {
      err = "--hsaco <encoder_gfx1151.hsaco> required for Catalyst-AQL";
      return false;
    }
    if (model_.cfg.head_dim > 128) {
      err = "Catalyst-AQL encoder attention requires head_dim <= 128, got " +
            std::to_string(model_.cfg.head_dim);
      return false;
    }
    catalyst::KfdRuntimeConfig rcfg{};
    rcfg.device_ordinal = opts_.device_ordinal;
    rcfg.queue_ring_packets = 4096;
    rcfg.first_answer_ms = catalyst::kFirstAnswerMs;
    kfd_ = std::make_unique<catalyst::KfdRuntime>(rcfg);
    if (!kfd_->init(err)) {
      kfd_.reset();
      return false;
    }
    if (!kfd_->load_hsaco_file(opts_.hsaco_path, hsaco_, err)) {
      kfd_->shutdown();
      kfd_.reset();
      return false;
    }
    aql_ready_ = true;

    k_embed_ = hsaco_.find_kernel("enc_embed_gather_f16_f32");
    k_ln_ = hsaco_.find_kernel("enc_layernorm_f32");
    k_add_ = hsaco_.find_kernel("enc_residual_add_f32");
    k_gemm_ = hsaco_.find_kernel("enc_gemm_f16_f32");
    k_gemm_wmma_ = hsaco_.find_kernel("enc_gemm_f16_f32_wmma");
    k_gemm_wmma_64x128_ = hsaco_.find_kernel("enc_gemm_f16_f32_wmma_64x128");
    k_rope_ = hsaco_.find_kernel("enc_rope_neox_qkv_f32");
    k_attn_ = hsaco_.find_kernel("enc_bidir_attn_f32");
    k_attn_wmma_ = hsaco_.find_kernel("enc_bidir_attn_f32_wmma");
    k_gelu_ = hsaco_.find_kernel("enc_gelu_f32");
    k_geglu_ = hsaco_.find_kernel("enc_geglu_f32");
    k_pool_ = hsaco_.find_kernel("enc_pool_f32");
    k_splade_ = hsaco_.find_kernel("enc_splade_pool_f32");
    if (!k_embed_ || !k_ln_ || !k_add_ || !k_gemm_ || !k_gemm_wmma_ || !k_rope_ ||
        !k_attn_ || !k_gelu_ || !k_geglu_ || !k_pool_ || !k_splade_) {
      err = "encoder_gfx1151.hsaco missing one or more required kernels";
      shutdown();
      return false;
    }

    // Pack all model weights into one contiguous 256B-aligned UMA slab.
    size_t total_w = 0;
    auto count_tv = [&](const GgufTensorView* t) {
      if (!t) return;
      total_w += (t->n_bytes + 255u) & ~size_t(255u);
    };
    count_tv(model_.token_embd);
    count_tv(model_.position_embd);
    count_tv(model_.token_types);
    count_tv(model_.token_embd_norm_w);
    count_tv(model_.token_embd_norm_b);
    count_tv(model_.output_norm_w);
    count_tv(model_.cls_w);
    count_tv(model_.cls_b);
    count_tv(model_.cls_norm_w);
    count_tv(model_.cls_norm_b);
    count_tv(model_.cls_out_w);
    count_tv(model_.cls_out_b);
    count_tv(model_.output_b);
    for (const auto& lw : model_.layers) {
      count_tv(lw.attn_norm_w);
      count_tv(lw.attn_qkv_w);
      count_tv(lw.attn_q_w); count_tv(lw.attn_q_b);
      count_tv(lw.attn_k_w); count_tv(lw.attn_k_b);
      count_tv(lw.attn_v_w); count_tv(lw.attn_v_b);
      count_tv(lw.attn_o_w); count_tv(lw.attn_o_b);
      count_tv(lw.attn_out_norm_w); count_tv(lw.attn_out_norm_b);
      count_tv(lw.ffn_norm_w);
      count_tv(lw.ffn_up_w); count_tv(lw.ffn_up_b);
      count_tv(lw.ffn_down_w); count_tv(lw.ffn_down_b);
      count_tv(lw.layer_out_norm_w); count_tv(lw.layer_out_norm_b);
    }

    auto alloc_uma = [&](size_t bytes, catalyst::KfdBuffer& bo) -> bool {
      const size_t sz = std::max<size_t>(4096u, (bytes + 4095u) & ~size_t(4095u));
      if (!kfd_->alloc_coherent_uma(sz, 4096u, bo, err)) return false;
      owned_bos_.push_back(bo);
      return true;
    };

    if (!alloc_uma(total_w, buf_weights_)) { shutdown(); return false; }
    size_t cursor = 0;
    auto upload = [&](const GgufTensorView* t) -> uint64_t {
      if (!t) return 0ull;
      std::memcpy(buf_weights_.cpu_bytes() + cursor, t->data, t->n_bytes);
      const uint64_t va = buf_weights_.va + cursor;
      cursor += (t->n_bytes + 255u) & ~size_t(255u);
      return va;
    };

    va_tok_embd_ = upload(model_.token_embd);
    va_pos_embd_ = upload(model_.position_embd);
    va_type_embd_ = upload(model_.token_types);
    va_tok_norm_w_ = upload(model_.token_embd_norm_w);
    va_tok_norm_b_ = upload(model_.token_embd_norm_b);
    va_out_norm_w_ = upload(model_.output_norm_w);
    va_cls_w_ = upload(model_.cls_w);
    va_cls_b_ = upload(model_.cls_b);
    va_cls_norm_w_ = upload(model_.cls_norm_w);
    va_cls_norm_b_ = upload(model_.cls_norm_b);
    va_cls_out_w_ = upload(model_.cls_out_w);
    va_cls_out_b_ = upload(model_.cls_out_b);
    va_out_b_ = upload(model_.output_b);

    dev_layers_.resize(model_.layers.size());
    for (size_t l = 0; l < model_.layers.size(); ++l) {
      const auto& lw = model_.layers[l];
      auto& dl = dev_layers_[l];
      dl.attn_norm_w = upload(lw.attn_norm_w);
      dl.qkv_w = upload(lw.attn_qkv_w);
      dl.q_w = upload(lw.attn_q_w); dl.q_b = upload(lw.attn_q_b);
      dl.k_w = upload(lw.attn_k_w); dl.k_b = upload(lw.attn_k_b);
      dl.v_w = upload(lw.attn_v_w); dl.v_b = upload(lw.attn_v_b);
      dl.o_w = upload(lw.attn_o_w); dl.o_b = upload(lw.attn_o_b);
      dl.attn_out_norm_w = upload(lw.attn_out_norm_w);
      dl.attn_out_norm_b = upload(lw.attn_out_norm_b);
      dl.ffn_norm_w = upload(lw.ffn_norm_w);
      dl.ffn_up_w = upload(lw.ffn_up_w); dl.ffn_up_b = upload(lw.ffn_up_b);
      dl.ffn_down_w = upload(lw.ffn_down_w); dl.ffn_down_b = upload(lw.ffn_down_b);
      dl.layer_out_norm_w = upload(lw.layer_out_norm_w);
      dl.layer_out_norm_b = upload(lw.layer_out_norm_b);
    }

    const size_t d = static_cast<size_t>(model_.cfg.hidden);
    const size_t ff = static_cast<size_t>(model_.cfg.ffn_dim);
    max_batch_tokens_ = std::max<int32_t>(max_seq_, std::min<int32_t>(8192, std::max<int32_t>(max_seq_, 2048)));
    if (model_.cfg.n_ctx >= 512) max_batch_tokens_ = std::max<int32_t>(max_seq_, 8192);
    const size_t mt = static_cast<size_t>(max_batch_tokens_);
    const int32_t out_dim = model_.cfg.output_dim();
    max_out_batch_ = (model_.cfg.pooling == EncoderPoolingKind::SpladeMlm) ? 32 : 256;
    max_attn_blocks_ = static_cast<uint32_t>(max_batch_tokens_ + max_out_batch_);
    const size_t out_floats = static_cast<size_t>(max_out_batch_) *
                              static_cast<size_t>(std::max(model_.cfg.hidden, out_dim));
    max_kernarg_slots_ = static_cast<size_t>(model_.cfg.n_layers) * 12u + 48u;
    pkts_scratch_.reserve(max_kernarg_slots_);

    const bool is_bert = (model_.cfg.arch == EncoderArchKind::Bert);
    if (!alloc_uma(mt * sizeof(int32_t), buf_ids_) ||
        !alloc_uma(mt * sizeof(int32_t), buf_pos_) ||
        !alloc_uma((static_cast<size_t>(max_out_batch_) + 1u) * sizeof(int32_t), buf_seq_offs_) ||
        !alloc_uma(static_cast<size_t>(max_attn_blocks_) * sizeof(int32_t), buf_attn_blk_seq_) ||
        !alloc_uma(static_cast<size_t>(max_attn_blocks_) * sizeof(int32_t), buf_attn_blk_qoff_) ||
        !alloc_uma(mt * d * sizeof(float), buf_h_) ||
        !alloc_uma(mt * d * sizeof(float), buf_tmp_) ||
        !alloc_uma(mt * d * sizeof(float), buf_norm_) ||
        !alloc_uma(mt * d * sizeof(float), buf_attn_) ||
        !alloc_uma(mt * ff * sizeof(float), buf_ffn_act_) ||
        !alloc_uma(out_floats * sizeof(float), buf_out_) ||
        !alloc_uma(max_kernarg_slots_ * kKernargStride, buf_kernarg_)) {
      shutdown();
      return false;
    }
    if (is_bert) {
      if (!alloc_uma(mt * d * sizeof(float), buf_q_) ||
          !alloc_uma(mt * d * sizeof(float), buf_k_) ||
          !alloc_uma(mt * d * sizeof(float), buf_v_)) {
        shutdown();
        return false;
      }
    } else {
      if (!alloc_uma(mt * 3u * d * sizeof(float), buf_qkv_) ||
          !alloc_uma(mt * 2u * ff * sizeof(float), buf_ffn_up_)) {
        shutdown();
        return false;
      }
    }
    return true;
  }

  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_;
  bool aql_ready_ = false;
  std::mutex aql_mutex_;
  std::vector<catalyst::KfdBuffer> owned_bos_;
  std::vector<catalyst::AqlKernelDispatchPacket> pkts_scratch_;
  size_t max_kernarg_slots_ = 0;
  int32_t max_batch_tokens_ = 0;
  int32_t max_out_batch_ = 0;
  uint32_t max_attn_blocks_ = 0;

  const catalyst::AqlKernelInfo* k_embed_ = nullptr;
  const catalyst::AqlKernelInfo* k_ln_ = nullptr;
  const catalyst::AqlKernelInfo* k_add_ = nullptr;
  const catalyst::AqlKernelInfo* k_gemm_ = nullptr;
  const catalyst::AqlKernelInfo* k_gemm_wmma_ = nullptr;
  const catalyst::AqlKernelInfo* k_gemm_wmma_64x128_ = nullptr;
  const catalyst::AqlKernelInfo* k_rope_ = nullptr;
  const catalyst::AqlKernelInfo* k_attn_ = nullptr;
  const catalyst::AqlKernelInfo* k_attn_wmma_ = nullptr;
  const catalyst::AqlKernelInfo* k_gelu_ = nullptr;
  const catalyst::AqlKernelInfo* k_geglu_ = nullptr;
  const catalyst::AqlKernelInfo* k_pool_ = nullptr;
  const catalyst::AqlKernelInfo* k_splade_ = nullptr;

  catalyst::KfdBuffer buf_weights_{};
  catalyst::KfdBuffer buf_ids_{}, buf_pos_{}, buf_seq_offs_{};
  catalyst::KfdBuffer buf_attn_blk_seq_{}, buf_attn_blk_qoff_{};
  catalyst::KfdBuffer buf_h_{}, buf_tmp_{}, buf_norm_{};
  catalyst::KfdBuffer buf_qkv_{}, buf_q_{}, buf_k_{}, buf_v_{}, buf_attn_{};
  catalyst::KfdBuffer buf_ffn_up_{}, buf_ffn_act_{}, buf_out_{}, buf_kernarg_{};

  uint64_t va_tok_embd_ = 0, va_pos_embd_ = 0, va_type_embd_ = 0;
  uint64_t va_tok_norm_w_ = 0, va_tok_norm_b_ = 0, va_out_norm_w_ = 0;
  uint64_t va_cls_w_ = 0, va_cls_b_ = 0, va_cls_norm_w_ = 0, va_cls_norm_b_ = 0;
  uint64_t va_cls_out_w_ = 0, va_cls_out_b_ = 0, va_out_b_ = 0;
  std::vector<DevLayerVas> dev_layers_;
#endif

  EncoderEngineOptions opts_{};
  EncoderModel model_{};
  EncoderTokenizer tokenizer_{};
  int32_t max_seq_ = 512;
  bool loaded_ = false;
  bool using_aql_ = false;
};

}  // namespace kps::keel::encoder
