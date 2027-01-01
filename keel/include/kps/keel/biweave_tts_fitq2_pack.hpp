// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Qwen3-TTS-12Hz-1.7B GGUF v3 Packer & Causal AR KLD Evaluator.
//
// Composes `kps/keel/dory2_fitq2_codec.hpp` (`quant_q8_0` / `dequant_q8_0` /
// `quantize_matrix_fitq2_host` / `dequantize_matrix_fitq2` / `GgufStreamingWriter` /
// `parse_gguf_header`) and `kps/keel/muse_glimmer_loader.hpp` (`MuseSafetensorsArchive`).
//
// Zero PyTorch / zero Python runtime dependencies; pure C++20 with Apple Accelerate BLAS
// (`cblas_sgemm`) when compiled on Apple Silicon with `ANNUL_HAS_ACCELERATE`.
//
// Preserves `speaker_encoder.*`, `talker.text_projection.*`, `talker.codec_head.*`,
// `codec_embedding` (audio), `code_predictor.lm_head.*`, norms, and biases in BF16/F32;
// quantizes `talker.model` 28 layers + `talker.model.text_embedding.weight` +
// `talker.code_predictor` 5 transformer layers into `q8_0` or FITQ2 (`t5p5`, etc.).

#pragma once

#include "kps/keel/dory2_fitq2_codec.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace kps::keel::biweave_tts_pack {

namespace df = kps::keel::dory2_fitq2;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// 1. Qwen3-TTS-12Hz-1.7B Architecture Config & JSON Parser
// ---------------------------------------------------------------------------

struct Qwen3TtsArchConfig {
  int32_t talker_hidden_size = 2048;
  int32_t talker_intermediate_size = 6144;
  int32_t talker_num_hidden_layers = 28;
  int32_t talker_num_attention_heads = 16;
  int32_t talker_num_key_value_heads = 8;
  int32_t talker_head_dim = 128;
  float talker_rms_norm_eps = 1e-6f;
  double talker_rope_theta = 1000000.0;
  int32_t text_vocab_size = 151936;
  int32_t text_hidden_size = 2048;
  int32_t codec_vocab_size = 3072;
  int32_t num_code_groups = 16;

  int32_t cp_hidden_size = 1024;
  int32_t cp_intermediate_size = 3072;
  int32_t cp_num_hidden_layers = 5;
  int32_t cp_num_attention_heads = 16;
  int32_t cp_num_key_value_heads = 8;
  int32_t cp_head_dim = 128;
  int32_t cp_vocab_size = 2048;
};

[[nodiscard]] inline bool parse_qwen3_tts_config_json(
    std::string_view json_src,
    Qwen3TtsArchConfig& out,
    std::string& err) {
  gemma4::JsonValue root;
  if (!gemma4::parse_json(json_src, root, err)) return false;

  const gemma4::JsonValue* tc_ptr = root.get("talker_config");
  const gemma4::JsonValue& tc = (tc_ptr && tc_ptr->as_object()) ? *tc_ptr : root;

  out = Qwen3TtsArchConfig{};
  if (auto v = tc.get_i64("hidden_size")) out.talker_hidden_size = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("intermediate_size")) out.talker_intermediate_size = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("num_hidden_layers")) out.talker_num_hidden_layers = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("num_attention_heads")) out.talker_num_attention_heads = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("num_key_value_heads")) out.talker_num_key_value_heads = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("head_dim")) {
    out.talker_head_dim = static_cast<int32_t>(*v);
  } else if (out.talker_num_attention_heads > 0) {
    out.talker_head_dim = out.talker_hidden_size / out.talker_num_attention_heads;
  }
  if (auto v = tc.get_f64("rms_norm_eps")) out.talker_rms_norm_eps = static_cast<float>(*v);
  if (const gemma4::JsonValue* rp = tc.get("rope_parameters"); rp && rp->as_object()) {
    if (auto v = rp->get_f64("rope_theta")) out.talker_rope_theta = *v;
  } else if (auto v = tc.get_f64("rope_theta")) {
    out.talker_rope_theta = *v;
  }
  if (auto v = tc.get_i64("text_vocab_size")) out.text_vocab_size = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("text_hidden_size")) {
    out.text_hidden_size = static_cast<int32_t>(*v);
  } else {
    out.text_hidden_size = out.talker_hidden_size;
  }
  if (auto v = tc.get_i64("vocab_size")) out.codec_vocab_size = static_cast<int32_t>(*v);
  if (auto v = tc.get_i64("num_code_groups")) out.num_code_groups = static_cast<int32_t>(*v);

  const gemma4::JsonValue* cp_ptr = tc.get("code_predictor_config");
  if (!cp_ptr) cp_ptr = root.get("code_predictor_config");
  if (cp_ptr && cp_ptr->as_object()) {
    const gemma4::JsonValue& cp = *cp_ptr;
    if (auto v = cp.get_i64("hidden_size")) out.cp_hidden_size = static_cast<int32_t>(*v);
    if (auto v = cp.get_i64("intermediate_size")) out.cp_intermediate_size = static_cast<int32_t>(*v);
    if (auto v = cp.get_i64("num_hidden_layers")) out.cp_num_hidden_layers = static_cast<int32_t>(*v);
    if (auto v = cp.get_i64("num_attention_heads")) out.cp_num_attention_heads = static_cast<int32_t>(*v);
    if (auto v = cp.get_i64("num_key_value_heads")) out.cp_num_key_value_heads = static_cast<int32_t>(*v);
    if (auto v = cp.get_i64("head_dim")) {
      out.cp_head_dim = static_cast<int32_t>(*v);
    } else if (out.cp_num_attention_heads > 0) {
      out.cp_head_dim = out.cp_hidden_size / out.cp_num_attention_heads;
    }
    if (auto v = cp.get_i64("vocab_size")) out.cp_vocab_size = static_cast<int32_t>(*v);
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. Host Matrix Quantizer Composer & Target Spec
// ---------------------------------------------------------------------------

enum class Qwen3TtsTargetKind : uint8_t {
  Bf16 = 0,
  Q8_0 = 1,
  Fitq2 = 2,
};

struct Qwen3TtsTargetSpec {
  std::string name;
  Qwen3TtsTargetKind kind = Qwen3TtsTargetKind::Q8_0;
  df::Fitq2Code fitq2_code = df::Fitq2Code::T5p5;
};

[[nodiscard]] inline bool parse_qwen3_tts_target(
    std::string_view raw,
    Qwen3TtsTargetSpec& out,
    std::string& err) {
  std::string low;
  low.reserve(raw.size());
  for (unsigned char c : raw) {
    low.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }
  if (low == "bf16") {
    out = Qwen3TtsTargetSpec{"bf16", Qwen3TtsTargetKind::Bf16, df::Fitq2Code::T5p5};
    return true;
  }
  if (low == "q8_0" || low == "q8") {
    out = Qwen3TtsTargetSpec{"q8_0", Qwen3TtsTargetKind::Q8_0, df::Fitq2Code::T5p5};
    return true;
  }
  if (auto code = df::fitq2_code_from_name(low); code.has_value()) {
    out = Qwen3TtsTargetSpec{df::fitq2_code_name(*code), Qwen3TtsTargetKind::Fitq2, *code};
    return true;
  }
  err = "unsupported Qwen3-TTS quantization target '" + std::string(raw) +
        "' (expected bf16, q8_0, t1p5, t2, t2p5, t3, t3p5, or t5p5)";
  return false;
}

// Thin composer over `kps::keel::dory2_fitq2::quant_q8_0`.
[[nodiscard]] inline bool quantize_matrix_q8_0_host(
    const float* w_f32,
    uint32_t rows,
    uint32_t cols,
    std::vector<uint8_t>& out_blob,
    std::string& err) {
  if (w_f32 == nullptr || rows == 0u || cols == 0u) {
    err = "quantize_matrix_q8_0_host received empty matrix";
    return false;
  }
  return df::quant_q8_0(
      w_f32, static_cast<size_t>(rows) * static_cast<size_t>(cols), out_blob, err);
}

[[nodiscard]] inline uint64_t fnv1a_seed_from_name(std::string_view name) noexcept {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : name) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ull;
  }
  return (h == 0ull) ? 0x9E3779B97F4A7C15ull : h;
}

// Decides whether a Safetensors tensor is quantized (`talker.model` layers + `text_embedding`
// + `talker.code_predictor` transformer layers) vs preserved in BF16/F32 (`speaker_encoder`,
// `text_projection`, `codec_head`, audio `codec_embedding`, `code_predictor.lm_head`, norms, biases).
[[nodiscard]] inline bool should_quantize_qwen3_tts_tensor(
    std::string_view name,
    const std::vector<int64_t>& shape) noexcept {
  if (shape.size() != 2u || shape[0] <= 0 || shape[1] <= 0) return false;
  if (name.ends_with(".bias")) return false;
  if (name.find("norm") != std::string_view::npos) return false;
  if (name.starts_with("speaker_encoder.")) return false;
  if (name.find("text_projection") != std::string_view::npos) return false;
  if (name.find("codec_head") != std::string_view::npos) return false;
  if (name.find("codec_embedding") != std::string_view::npos) return false;
  if (name.find("lm_head") != std::string_view::npos) return false;
  if (name.find("small_to_mtp_projection") != std::string_view::npos) return false;

  if (name == "talker.model.text_embedding.weight") return true;

  const bool in_talker_layers = name.starts_with("talker.model.layers.");
  const bool in_cp_layers =
      name.starts_with("talker.code_predictor.model.layers.") ||
      name.starts_with("talker.code_predictor.layers.");
  if ((in_talker_layers || in_cp_layers) && name.ends_with("_proj.weight")) {
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// 3. Tensor Conversion & BLAS / Causal AR Math Primitives
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline bool tensor_view_to_f32(
    const MuseTensorView& tv,
    std::vector<float>& out,
    std::string& err) {
  size_t nelem = 1u;
  for (int64_t d : tv.shape) {
    if (d <= 0) {
      err = "invalid non-positive shape dim in tensor " + tv.name;
      return false;
    }
    nelem *= static_cast<size_t>(d);
  }
  out.resize(nelem);
  if (tv.dtype == MuseTensorDtype::F32) {
    if (tv.n_bytes != nelem * 4u) {
      err = "F32 byte size mismatch for " + tv.name;
      return false;
    }
    std::memcpy(out.data(), tv.data, tv.n_bytes);
  } else if (tv.dtype == MuseTensorDtype::BF16) {
    if (tv.n_bytes != nelem * 2u) {
      err = "BF16 byte size mismatch for " + tv.name;
      return false;
    }
    for (size_t i = 0u; i < nelem; ++i) {
      uint16_t bits = 0u;
      std::memcpy(&bits, tv.data + i * 2u, 2u);
      out[i] = df::bf16_bits_to_f32(bits);
    }
  } else if (tv.dtype == MuseTensorDtype::F16) {
    if (tv.n_bytes != nelem * 2u) {
      err = "F16 byte size mismatch for " + tv.name;
      return false;
    }
    for (size_t i = 0u; i < nelem; ++i) {
      uint16_t bits = 0u;
      std::memcpy(&bits, tv.data + i * 2u, 2u);
      out[i] = df::f16_bits_to_f32(bits);
    }
  } else {
    err = "unsupported dtype for tensor " + tv.name;
    return false;
  }
  return true;
}

// Computes C[M, N] = A[M, K] @ B[N, K]^T in row-major FP32.
inline void sgemm_nt(
    const float* A,
    const float* B,
    float* C,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  cblas_sgemm(
      CblasRowMajor, CblasNoTrans, CblasTrans,
      M, N, K,
      1.0f, A, K,
      B, K,
      0.0f, C, N);
#else
  for (int32_t m = 0; m < M; ++m) {
    const float* a_row = A + static_cast<size_t>(m) * K;
    float* c_row = C + static_cast<size_t>(m) * N;
    for (int32_t n = 0; n < N; ++n) {
      const float* b_row = B + static_cast<size_t>(n) * K;
      float acc = 0.0f;
      for (int32_t k = 0; k < K; ++k) acc += a_row[k] * b_row[k];
      c_row[n] = acc;
    }
  }
#endif
}

inline void add_bias_rows(float* x, const float* bias, int32_t rows, int32_t cols) noexcept {
  if (bias == nullptr) return;
  for (int32_t r = 0; r < rows; ++r) {
    float* xr = x + static_cast<size_t>(r) * cols;
    for (int32_t c = 0; c < cols; ++c) xr[c] += bias[c];
  }
}

inline void rms_norm_rows(
    const float* x,
    const float* weight,
    float* y,
    int32_t rows,
    int32_t dim,
    float eps) noexcept {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double v = static_cast<double>(xr[c]);
      ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    if (weight != nullptr) {
      for (int32_t c = 0; c < dim; ++c) yr[c] = xr[c] * inv * weight[c];
    } else {
      for (int32_t c = 0; c < dim; ++c) yr[c] = xr[c] * inv;
    }
  }
}

inline void apply_qk_rmsnorm_inplace(
    float* x,
    const float* weight,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps) noexcept {
  if (weight == nullptr) return;
  const int32_t total_heads = seq_len * n_heads;
  for (int32_t h = 0; h < total_heads; ++h) {
    float* v = x + static_cast<size_t>(h) * head_dim;
    double ss = 0.0;
    for (int32_t d = 0; d < head_dim; ++d) {
      const double u = static_cast<double>(v[d]);
      ss += u * u;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(head_dim)) + eps);
    for (int32_t d = 0; d < head_dim; ++d) v[d] = v[d] * inv * weight[d];
  }
}

// NeoX half-split RoPE applied in place to `[seq_len, n_heads, head_dim]`.
inline void apply_rope_neox_inplace(
    float* x,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    double rope_theta) noexcept {
  const int32_t half = head_dim / 2;
  std::vector<double> inv_freq(static_cast<size_t>(half));
  for (int32_t i = 0; i < half; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        std::pow(rope_theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
  }
  for (int32_t t = 0; t < seq_len; ++t) {
    for (int32_t h = 0; h < n_heads; ++h) {
      float* v = x + (static_cast<size_t>(t) * n_heads + static_cast<size_t>(h)) * head_dim;
      for (int32_t i = 0; i < half; ++i) {
        const double ang = static_cast<double>(t) * inv_freq[static_cast<size_t>(i)];
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = v[i];
        const float x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x1 * cs + x0 * sn;
      }
    }
  }
}

inline void silu_inplace(float* x, size_t n) noexcept {
  for (size_t i = 0u; i < n; ++i) {
    const float v = x[i];
    x[i] = v / (1.0f + std::exp(-v));
  }
}

inline void causal_gqa_sdpa(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim) {
  const int32_t gqa = std::max<int32_t>(1, n_heads / std::max<int32_t>(1, n_kv_heads));
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(static_cast<size_t>(seq_len));

  for (int32_t t = 0; t < seq_len; ++t) {
    for (int32_t h = 0; h < n_heads; ++h) {
      const int32_t kvh = h / gqa;
      const float* qv = Q + (static_cast<size_t>(t) * n_heads + static_cast<size_t>(h)) * head_dim;
      float max_s = -std::numeric_limits<float>::infinity();
      for (int32_t s = 0; s <= t; ++s) {
        const float* kv = K + (static_cast<size_t>(s) * n_kv_heads + static_cast<size_t>(kvh)) * head_dim;
        float dot = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
        const float sc = dot * scale;
        scores[static_cast<size_t>(s)] = sc;
        if (sc > max_s) max_s = sc;
      }
      double sum_exp = 0.0;
      for (int32_t s = 0; s <= t; ++s) {
        const float e = std::exp(scores[static_cast<size_t>(s)] - max_s);
        scores[static_cast<size_t>(s)] = e;
        sum_exp += static_cast<double>(e);
      }
      const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
      float* ov = O + (static_cast<size_t>(t) * n_heads + static_cast<size_t>(h)) * head_dim;
      std::memset(ov, 0, static_cast<size_t>(head_dim) * sizeof(float));
      for (int32_t s = 0; s <= t; ++s) {
        const float p = scores[static_cast<size_t>(s)] * inv_sum;
        const float* vv = V + (static_cast<size_t>(s) * n_kv_heads + static_cast<size_t>(kvh)) * head_dim;
        for (int32_t d = 0; d < head_dim; ++d) ov[d] += p * vv[d];
      }
    }
  }
}

struct TalkerEvalSequence {
  std::vector<int32_t> text_ids;
  std::vector<int32_t> codec_ids;
};

[[nodiscard]] inline std::vector<TalkerEvalSequence> make_deterministic_eval_sequences(
    const Qwen3TtsArchConfig& cfg,
    int32_t num_seqs,
    int32_t seq_len,
    uint64_t seed = 0x5157454E33545453ull) {
  std::vector<TalkerEvalSequence> seqs;
  const int32_t n = std::max<int32_t>(1, num_seqs);
  const int32_t L = std::max<int32_t>(2, seq_len);
  const uint64_t tv = static_cast<uint64_t>(std::max<int32_t>(1, cfg.text_vocab_size));
  const uint64_t cv = static_cast<uint64_t>(std::max<int32_t>(1, cfg.codec_vocab_size));
  seqs.reserve(static_cast<size_t>(n));
  uint64_t st = seed;
  for (int32_t s = 0; s < n; ++s) {
    TalkerEvalSequence seq{};
    seq.text_ids.resize(static_cast<size_t>(L));
    seq.codec_ids.resize(static_cast<size_t>(L));
    for (int32_t t = 0; t < L; ++t) {
      seq.text_ids[static_cast<size_t>(t)] = static_cast<int32_t>(df::splitmix64_next(st) % tv);
      seq.codec_ids[static_cast<size_t>(t)] = static_cast<int32_t>(df::splitmix64_next(st) % cv);
    }
    seqs.push_back(std::move(seq));
  }
  return seqs;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 4. Causal AR Forward Pass on `talker.model` (Teacher vs Student)
// ---------------------------------------------------------------------------

struct TalkerWeightView {
  std::unordered_map<std::string, const std::vector<float>*> f32;
  std::unordered_map<std::string, std::vector<int64_t>> shapes;

  [[nodiscard]] const std::vector<float>* get(const std::string& name) const noexcept {
    auto it = f32.find(name);
    return (it == f32.end()) ? nullptr : it->second;
  }
};

[[nodiscard]] inline bool forward_talker_causal_ar(
    const TalkerWeightView& w,
    const Qwen3TtsArchConfig& cfg,
    const std::vector<int32_t>& text_ids,
    const std::vector<int32_t>& codec_ids,
    std::vector<float>& out_h_final,
    std::vector<float>& out_logits,
    std::string& err) {
  const int32_t T = static_cast<int32_t>(text_ids.size());
  if (T <= 0 || codec_ids.size() != text_ids.size()) {
    err = "forward_talker_causal_ar: empty or mismatched text/codec sequence lengths";
    return false;
  }

  const int32_t H = cfg.talker_hidden_size;
  const int32_t F = cfg.talker_intermediate_size;
  const int32_t L = cfg.talker_num_hidden_layers;
  const int32_t n_q = cfg.talker_num_attention_heads;
  const int32_t n_kv = cfg.talker_num_key_value_heads;
  const int32_t hd = cfg.talker_head_dim;
  const int32_t q_dim = n_q * hd;
  const int32_t kv_dim = n_kv * hd;

  const auto* text_emb = w.get("talker.model.text_embedding.weight");
  const auto* codec_emb = w.get("talker.model.codec_embedding.weight");
  const auto* codec_head = w.get("talker.codec_head.weight");
  const auto* final_norm = w.get("talker.model.norm.weight");
  if (!text_emb || !codec_head || !final_norm) {
    err = "forward_talker_causal_ar: missing required talker.model.text_embedding.weight, "
          "talker.codec_head.weight, or talker.model.norm.weight";
    return false;
  }

  const int32_t text_h = cfg.text_hidden_size;
  std::vector<float> e_text(static_cast<size_t>(T) * text_h, 0.0f);
  for (int32_t t = 0; t < T; ++t) {
    const int32_t tid = std::clamp<int32_t>(text_ids[static_cast<size_t>(t)], 0, cfg.text_vocab_size - 1);
    const float* src = text_emb->data() + static_cast<size_t>(tid) * text_h;
    std::memcpy(e_text.data() + static_cast<size_t>(t) * text_h, src, static_cast<size_t>(text_h) * sizeof(float));
  }

  std::vector<float> h(static_cast<size_t>(T) * H, 0.0f);
  const auto* tp_w1 = w.get("talker.text_projection.linear_fc1.weight");
  const auto* tp_b1 = w.get("talker.text_projection.linear_fc1.bias");
  const auto* tp_w2 = w.get("talker.text_projection.linear_fc2.weight");
  const auto* tp_b2 = w.get("talker.text_projection.linear_fc2.bias");
  if (tp_w1 && tp_w2) {
    const auto it_sh = w.shapes.find("talker.text_projection.linear_fc1.weight");
    const int32_t tp_mid = (it_sh != w.shapes.end() && it_sh->second.size() == 2u)
                               ? static_cast<int32_t>(it_sh->second[0])
                               : H;
    std::vector<float> tp_hidden(static_cast<size_t>(T) * tp_mid);
    detail::sgemm_nt(e_text.data(), tp_w1->data(), tp_hidden.data(), T, tp_mid, text_h);
    if (tp_b1) detail::add_bias_rows(tp_hidden.data(), tp_b1->data(), T, tp_mid);
    detail::silu_inplace(tp_hidden.data(), tp_hidden.size());
    detail::sgemm_nt(tp_hidden.data(), tp_w2->data(), h.data(), T, H, tp_mid);
    if (tp_b2) detail::add_bias_rows(h.data(), tp_b2->data(), T, H);
  } else if (text_h == H) {
    h = std::move(e_text);
  } else {
    err = "forward_talker_causal_ar: text_hidden_size != talker_hidden_size without text_projection";
    return false;
  }

  if (codec_emb) {
    for (int32_t t = 0; t < T; ++t) {
      const int32_t cid = std::clamp<int32_t>(codec_ids[static_cast<size_t>(t)], 0, cfg.codec_vocab_size - 1);
      const float* ce = codec_emb->data() + static_cast<size_t>(cid) * H;
      float* dst = h.data() + static_cast<size_t>(t) * H;
      for (int32_t c = 0; c < H; ++c) dst[c] += ce[c];
    }
  }

  std::vector<float> x_norm(static_cast<size_t>(T) * H);
  std::vector<float> Q(static_cast<size_t>(T) * q_dim);
  std::vector<float> K(static_cast<size_t>(T) * kv_dim);
  std::vector<float> V(static_cast<size_t>(T) * kv_dim);
  std::vector<float> attn_out(static_cast<size_t>(T) * q_dim);
  std::vector<float> proj_out(static_cast<size_t>(T) * H);
  std::vector<float> gate(static_cast<size_t>(T) * F);
  std::vector<float> up(static_cast<size_t>(T) * F);

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "talker.model.layers." + std::to_string(l) + ".";
    const auto* ln1 = w.get(pfx + "input_layernorm.weight");
    const auto* ln2 = w.get(pfx + "post_attention_layernorm.weight");
    const auto* wq = w.get(pfx + "self_attn.q_proj.weight");
    const auto* wk = w.get(pfx + "self_attn.k_proj.weight");
    const auto* wv = w.get(pfx + "self_attn.v_proj.weight");
    const auto* wo = w.get(pfx + "self_attn.o_proj.weight");
    const auto* wg = w.get(pfx + "mlp.gate_proj.weight");
    const auto* wu = w.get(pfx + "mlp.up_proj.weight");
    const auto* wd = w.get(pfx + "mlp.down_proj.weight");
    if (!ln1 || !ln2 || !wq || !wk || !wv || !wo || !wg || !wu || !wd) {
      err = "forward_talker_causal_ar: missing required weight in " + pfx;
      return false;
    }

    detail::rms_norm_rows(h.data(), ln1->data(), x_norm.data(), T, H, cfg.talker_rms_norm_eps);

    detail::sgemm_nt(x_norm.data(), wq->data(), Q.data(), T, q_dim, H);
    detail::sgemm_nt(x_norm.data(), wk->data(), K.data(), T, kv_dim, H);
    detail::sgemm_nt(x_norm.data(), wv->data(), V.data(), T, kv_dim, H);

    if (const auto* bq = w.get(pfx + "self_attn.q_proj.bias")) detail::add_bias_rows(Q.data(), bq->data(), T, q_dim);
    if (const auto* bk = w.get(pfx + "self_attn.k_proj.bias")) detail::add_bias_rows(K.data(), bk->data(), T, kv_dim);
    if (const auto* bv = w.get(pfx + "self_attn.v_proj.bias")) detail::add_bias_rows(V.data(), bv->data(), T, kv_dim);

    if (const auto* qn = w.get(pfx + "self_attn.q_norm.weight")) {
      detail::apply_qk_rmsnorm_inplace(Q.data(), qn->data(), T, n_q, hd, cfg.talker_rms_norm_eps);
    }
    if (const auto* kn = w.get(pfx + "self_attn.k_norm.weight")) {
      detail::apply_qk_rmsnorm_inplace(K.data(), kn->data(), T, n_kv, hd, cfg.talker_rms_norm_eps);
    }

    detail::apply_rope_neox_inplace(Q.data(), T, n_q, hd, cfg.talker_rope_theta);
    detail::apply_rope_neox_inplace(K.data(), T, n_kv, hd, cfg.talker_rope_theta);

    detail::causal_gqa_sdpa(Q.data(), K.data(), V.data(), attn_out.data(), T, n_q, n_kv, hd);

    detail::sgemm_nt(attn_out.data(), wo->data(), proj_out.data(), T, H, q_dim);
    if (const auto* bo = w.get(pfx + "self_attn.o_proj.bias")) detail::add_bias_rows(proj_out.data(), bo->data(), T, H);
    for (size_t i = 0u; i < h.size(); ++i) h[i] += proj_out[i];

    detail::rms_norm_rows(h.data(), ln2->data(), x_norm.data(), T, H, cfg.talker_rms_norm_eps);
    detail::sgemm_nt(x_norm.data(), wg->data(), gate.data(), T, F, H);
    detail::sgemm_nt(x_norm.data(), wu->data(), up.data(), T, F, H);
    detail::silu_inplace(gate.data(), gate.size());
    for (size_t i = 0u; i < gate.size(); ++i) gate[i] *= up[i];
    detail::sgemm_nt(gate.data(), wd->data(), proj_out.data(), T, H, F);
    for (size_t i = 0u; i < h.size(); ++i) h[i] += proj_out[i];
  }

  out_h_final.resize(static_cast<size_t>(T) * H);
  detail::rms_norm_rows(h.data(), final_norm->data(), out_h_final.data(), T, H, cfg.talker_rms_norm_eps);

  out_logits.resize(static_cast<size_t>(T) * cfg.codec_vocab_size);
  detail::sgemm_nt(out_h_final.data(), codec_head->data(), out_logits.data(), T, cfg.codec_vocab_size, H);
  return true;
}

// ---------------------------------------------------------------------------
// 5. Packing & Causal AR Evaluation Driver
// ---------------------------------------------------------------------------

struct Qwen3TtsPackOptions {
  fs::path model_path;
  std::vector<std::string> targets = {"q8_0", "t5p5"};
  fs::path out_dir;
  fs::path out_gguf;  // optional explicit output path when packing a single target
  uint32_t beam_width = 64u;
  int32_t num_threads = 0;  // 0 = hardware_concurrency
  int32_t eval_seqs = 4;
  int32_t eval_len = 16;
  uint64_t eval_seed = 0x5157454E33545453ull;
  bool verify_gguf = true;
  bool emit_csv = false;
};

struct Qwen3TtsTargetReport {
  std::string target;
  double mean_kld = 0.0;
  double top1_match_pct = 0.0;
  double mean_cos = 0.0;
  double size_mib = 0.0;
  double effective_bpw = 0.0;
  uint64_t gguf_bytes = 0u;
  uint64_t total_params = 0u;
  size_t quantized_tensors = 0u;
  size_t preserved_tensors = 0u;
  bool gguf_verified = false;
  fs::path written_gguf;
};

struct Qwen3TtsPackReport {
  Qwen3TtsArchConfig cfg;
  size_t total_tensors = 0u;
  uint64_t total_params = 0u;
  std::vector<Qwen3TtsTargetReport> rows;
};

namespace detail {

[[nodiscard]] inline bool verify_written_qwen3_tts_gguf(
    const fs::path& gguf_path,
    const std::vector<df::GgufTensorSpec>& expected_specs,
    const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& fitq2_dims,
    std::string& err) {
  df::GgufParsedFile parsed{};
  if (!df::parse_gguf_header(gguf_path.string(), parsed, err)) return false;
  if (parsed.tensors.size() != expected_specs.size()) {
    err = "GGUF verify tensor count mismatch: got " + std::to_string(parsed.tensors.size()) +
          ", expected " + std::to_string(expected_specs.size());
    return false;
  }
  std::ifstream in(gguf_path, std::ios::binary);
  if (!in) {
    err = "GGUF verify cannot reopen " + gguf_path.string();
    return false;
  }
  std::vector<uint8_t> raw;
  std::vector<float> dec;
  for (const auto& esp : expected_specs) {
    auto it = parsed.tensors.find(esp.name);
    if (it == parsed.tensors.end()) {
      err = "GGUF verify missing tensor " + esp.name;
      return false;
    }
    const auto& sp = it->second;
    if (sp.dtype != esp.dtype || sp.ne != esp.ne) {
      err = "GGUF verify dtype/shape mismatch for " + esp.name;
      return false;
    }
    raw.resize(static_cast<size_t>(esp.byte_size));
    in.seekg(static_cast<std::streamoff>(parsed.data_start + sp.offset), std::ios::beg);
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!in) {
      err = "GGUF verify truncated payload for " + esp.name;
      return false;
    }
    if (sp.dtype == df::kGgufTypeI8 && sp.ne.size() == 1u &&
        fitq2_dims.find(esp.name) != fitq2_dims.end()) {
      uint32_t r = 0u, c = 0u;
      if (!df::dequantize_matrix_fitq2(raw.data(), raw.size(), r, c, dec, err)) {
        err = "GGUF verify FITQ2 decode failed for " + esp.name + ": " + err;
        return false;
      }
      const auto [er, ec] = fitq2_dims.at(esp.name);
      if (r != er || c != ec) {
        err = "GGUF verify FITQ2 shape mismatch for " + esp.name;
        return false;
      }
      for (float v : dec) {
        if (!std::isfinite(v)) {
          err = "GGUF verify non-finite FITQ2 decoded value in " + esp.name;
          return false;
        }
      }
    } else if (sp.dtype == df::kGgufTypeQ8_0 && sp.ne.size() == 2u) {
      const size_t n = static_cast<size_t>(sp.ne[0] * sp.ne[1]);
      if (!df::dequant_q8_0(raw.data(), n, dec, err)) {
        err = "GGUF verify Q8_0 decode failed for " + esp.name + ": " + err;
        return false;
      }
      for (float v : dec) {
        if (!std::isfinite(v)) {
          err = "GGUF verify non-finite Q8_0 decoded value in " + esp.name;
          return false;
        }
      }
    }
  }
  return true;
}

inline void evaluate_teacher_vs_student(
    const std::vector<std::vector<float>>& teacher_h_list,
    const std::vector<std::vector<float>>& teacher_logits_list,
    const std::vector<std::vector<float>>& student_h_list,
    const std::vector<std::vector<float>>& student_logits_list,
    int32_t hidden_size,
    int32_t codec_vocab_size,
    double& out_mean_kld,
    double& out_top1_pct,
    double& out_mean_cos) {
  double sum_kld = 0.0;
  double sum_cos = 0.0;
  uint64_t matched = 0u;
  uint64_t total_pos = 0u;

  std::vector<double> log_p(static_cast<size_t>(codec_vocab_size));
  std::vector<double> log_q(static_cast<size_t>(codec_vocab_size));

  for (size_t s = 0u; s < teacher_logits_list.size(); ++s) {
    const auto& th = teacher_h_list[s];
    const auto& tl = teacher_logits_list[s];
    const auto& sh = student_h_list[s];
    const auto& sl = student_logits_list[s];
    const int32_t T = static_cast<int32_t>(tl.size() / static_cast<size_t>(codec_vocab_size));
    for (int32_t t = 0; t < T; ++t) {
      const float* tlp = tl.data() + static_cast<size_t>(t) * codec_vocab_size;
      const float* slp = sl.data() + static_cast<size_t>(t) * codec_vocab_size;

      double tmax = -std::numeric_limits<double>::infinity();
      double smax = -std::numeric_limits<double>::infinity();
      int32_t t_arg = 0, s_arg = 0;
      for (int32_t v = 0; v < codec_vocab_size; ++v) {
        const double tv = static_cast<double>(tlp[v]);
        const double sv = static_cast<double>(slp[v]);
        if (tv > tmax) { tmax = tv; t_arg = v; }
        if (sv > smax) { smax = sv; s_arg = v; }
      }
      if (t_arg == s_arg) ++matched;

      double t_sum = 0.0, s_sum = 0.0;
      for (int32_t v = 0; v < codec_vocab_size; ++v) {
        t_sum += std::exp(static_cast<double>(tlp[v]) - tmax);
        s_sum += std::exp(static_cast<double>(slp[v]) - smax);
      }
      const double t_lse = tmax + std::log(t_sum);
      const double s_lse = smax + std::log(s_sum);
      double kld = 0.0;
      for (int32_t v = 0; v < codec_vocab_size; ++v) {
        const double lp = static_cast<double>(tlp[v]) - t_lse;
        const double lq = static_cast<double>(slp[v]) - s_lse;
        const double p = std::exp(lp);
        kld += p * (lp - lq);
      }
      sum_kld += std::max(0.0, kld);

      const float* thp = th.data() + static_cast<size_t>(t) * hidden_size;
      const float* shp = sh.data() + static_cast<size_t>(t) * hidden_size;
      double dot = 0.0, nt = 0.0, ns = 0.0;
      for (int32_t c = 0; c < hidden_size; ++c) {
        const double a = static_cast<double>(thp[c]);
        const double b = static_cast<double>(shp[c]);
        dot += a * b;
        nt += a * a;
        ns += b * b;
      }
      const double denom = std::sqrt(nt * ns);
      sum_cos += (denom > 1e-30) ? (dot / denom) : 1.0;
      ++total_pos;
    }
  }

  out_mean_kld = (total_pos > 0u) ? (sum_kld / static_cast<double>(total_pos)) : 0.0;
  out_top1_pct = (total_pos > 0u) ? (100.0 * static_cast<double>(matched) / static_cast<double>(total_pos)) : 0.0;
  out_mean_cos = (total_pos > 0u) ? (sum_cos / static_cast<double>(total_pos)) : 0.0;
}

}  // namespace detail

[[nodiscard]] inline bool run_qwen3_tts_fitq2_pack(
    const Qwen3TtsPackOptions& opts,
    Qwen3TtsPackReport& report,
    std::string& err) {
  report = Qwen3TtsPackReport{};
  if (opts.model_path.empty()) {
    err = "--model path is required";
    return false;
  }
  if (opts.targets.empty()) {
    err = "at least one quantization target is required (e.g. --targets q8_0,t5p5)";
    return false;
  }

  std::vector<Qwen3TtsTargetSpec> parsed_targets;
  parsed_targets.reserve(opts.targets.size());
  for (const auto& ts : opts.targets) {
    Qwen3TtsTargetSpec spec{};
    if (!parse_qwen3_tts_target(ts, spec, err)) return false;
    parsed_targets.push_back(std::move(spec));
  }

  // 1. Open Safetensors archive and optional config.json.
  MuseSafetensorsArchive archive;
  fs::path model_dir;
  if (fs::is_directory(opts.model_path)) {
    model_dir = opts.model_path;
    if (!archive.open_directory(model_dir, err)) return false;
  } else if (fs::is_regular_file(opts.model_path)) {
    model_dir = opts.model_path.parent_path();
    if (!archive.add_file(opts.model_path, err)) return false;
  } else {
    err = "model path does not exist: " + opts.model_path.string();
    return false;
  }

  Qwen3TtsArchConfig cfg{};
  const fs::path cfg_path = model_dir / "config.json";
  if (fs::is_regular_file(cfg_path)) {
    std::ifstream cfs(cfg_path);
    std::ostringstream ss;
    ss << cfs.rdbuf();
    if (!parse_qwen3_tts_config_json(ss.str(), cfg, err)) return false;
  }

  // Reconcile dimensions against actual loaded tensors (handles synthetic or variant configs).
  if (const auto* tv = archive.find("talker.model.text_embedding.weight"); tv && tv->shape.size() == 2u) {
    cfg.text_vocab_size = static_cast<int32_t>(tv->shape[0]);
    cfg.text_hidden_size = static_cast<int32_t>(tv->shape[1]);
  }
  if (const auto* tv = archive.find("talker.codec_head.weight"); tv && tv->shape.size() == 2u) {
    cfg.codec_vocab_size = static_cast<int32_t>(tv->shape[0]);
    cfg.talker_hidden_size = static_cast<int32_t>(tv->shape[1]);
  }
  if (const auto* tv = archive.find("talker.model.layers.0.mlp.gate_proj.weight"); tv && tv->shape.size() == 2u) {
    cfg.talker_intermediate_size = static_cast<int32_t>(tv->shape[0]);
    cfg.talker_hidden_size = static_cast<int32_t>(tv->shape[1]);
  }
  if (const auto* tv = archive.find("talker.model.layers.0.self_attn.q_norm.weight"); tv && tv->shape.size() == 1u) {
    cfg.talker_head_dim = static_cast<int32_t>(tv->shape[0]);
  }
  if (const auto* tv = archive.find("talker.model.layers.0.self_attn.q_proj.weight"); tv && tv->shape.size() == 2u &&
      cfg.talker_head_dim > 0) {
    cfg.talker_num_attention_heads = static_cast<int32_t>(tv->shape[0]) / cfg.talker_head_dim;
  }
  if (const auto* tv = archive.find("talker.model.layers.0.self_attn.k_proj.weight"); tv && tv->shape.size() == 2u &&
      cfg.talker_head_dim > 0) {
    cfg.talker_num_key_value_heads = static_cast<int32_t>(tv->shape[0]) / cfg.talker_head_dim;
  }
  int32_t detected_talker_layers = 0;
  while (archive.find("talker.model.layers." + std::to_string(detected_talker_layers) + ".self_attn.q_proj.weight")) {
    ++detected_talker_layers;
  }
  if (detected_talker_layers > 0) cfg.talker_num_hidden_layers = detected_talker_layers;

  int32_t detected_cp_layers = 0;
  while (archive.find("talker.code_predictor.model.layers." + std::to_string(detected_cp_layers) +
                      ".self_attn.q_proj.weight")) {
    ++detected_cp_layers;
  }
  if (detected_cp_layers > 0) cfg.cp_num_hidden_layers = detected_cp_layers;

  // Deterministic sorted tensor enumeration.
  std::vector<std::string> tensor_names;
  tensor_names.reserve(archive.tensor_count());
  uint64_t total_params = 0u;
  for (const auto& [name, tv] : archive.tensors()) {
    tensor_names.push_back(name);
    uint64_t nelem = 1u;
    for (int64_t d : tv.shape) nelem *= static_cast<uint64_t>(d);
    total_params += nelem;
  }
  std::sort(tensor_names.begin(), tensor_names.end());
  if (tensor_names.empty()) {
    err = "Safetensors archive contains 0 tensors";
    return false;
  }

  report.cfg = cfg;
  report.total_tensors = tensor_names.size();
  report.total_params = total_params;

  // 2. Decode talker weights for Teacher BF16 causal AR forward pass.
  std::unordered_map<std::string, std::vector<float>> talker_teacher_bufs;
  TalkerWeightView teacher_view{};
  for (const auto& name : tensor_names) {
    const bool is_talker_eval_tensor =
        name == "talker.model.text_embedding.weight" ||
        name == "talker.model.codec_embedding.weight" ||
        name == "talker.codec_head.weight" ||
        name == "talker.model.norm.weight" ||
        name.starts_with("talker.text_projection.") ||
        name.starts_with("talker.model.layers.");
    if (!is_talker_eval_tensor) continue;
    const auto* tv = archive.find(name);
    std::vector<float> f32;
    if (!detail::tensor_view_to_f32(*tv, f32, err)) return false;
    auto [it, _] = talker_teacher_bufs.emplace(name, std::move(f32));
    teacher_view.f32[name] = &it->second;
    teacher_view.shapes[name] = tv->shape;
  }

  const auto eval_seqs = detail::make_deterministic_eval_sequences(
      cfg, opts.eval_seqs, opts.eval_len, opts.eval_seed);
  std::vector<std::vector<float>> teacher_h_list(eval_seqs.size());
  std::vector<std::vector<float>> teacher_logits_list(eval_seqs.size());
  for (size_t s = 0u; s < eval_seqs.size(); ++s) {
    if (!forward_talker_causal_ar(
            teacher_view, cfg, eval_seqs[s].text_ids, eval_seqs[s].codec_ids,
            teacher_h_list[s], teacher_logits_list[s], err)) {
      return false;
    }
  }

  if (!opts.out_dir.empty()) {
    std::error_code ec;
    fs::create_directories(opts.out_dir, ec);
    if (ec) {
      err = "cannot create --out-dir " + opts.out_dir.string() + ": " + ec.message();
      return false;
    }
  }

  const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
  const size_t n_threads = (opts.num_threads > 0) ? static_cast<size_t>(opts.num_threads) : hw;

  // 3. Process each target: quantize, evaluate causal AR KLD, write & verify GGUF v3.
  for (const auto& tspec : parsed_targets) {
    struct EncodedTensor {
      std::string name;
      df::GgufTensorSpec spec;
      std::vector<uint8_t> bytes;
      bool quantized = false;
      bool is_fitq2 = false;
      uint32_t rows = 0u;
      uint32_t cols = 0u;
    };

    std::vector<EncodedTensor> encoded(tensor_names.size());
    std::atomic<size_t> next_idx{0u};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string worker_err;

    auto worker = [&]() {
      while (true) {
        if (failed.load(std::memory_order_acquire)) break;
        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= tensor_names.size()) break;

        const std::string& name = tensor_names[idx];
        const auto* tv = archive.find(name);
        EncodedTensor et{};
        et.name = name;
        et.spec.name = name;

        const bool want_q = (tspec.kind != Qwen3TtsTargetKind::Bf16) &&
                            should_quantize_qwen3_tts_tensor(name, tv->shape);

        std::string local_err;
        bool ok = true;

        if (want_q) {
          const uint32_t rows = static_cast<uint32_t>(tv->shape[0]);
          const uint32_t cols = static_cast<uint32_t>(tv->shape[1]);
          std::vector<float> f32;
          ok = detail::tensor_view_to_f32(*tv, f32, local_err);
          if (ok) {
            const bool can_fitq2 = (tspec.kind == Qwen3TtsTargetKind::Fitq2) &&
                                   ((rows % 16u) == 0u) && ((cols % 128u) == 0u);
            const bool can_q8 = ((static_cast<size_t>(rows) * cols) % 32u) == 0u;
            if (can_fitq2) {
              df::Fitq2QuantOptions qopts{};
              qopts.beam_width = opts.beam_width;
              qopts.row_scale_refit = true;
              df::Fitq2QuantResult qres{};
              ok = df::quantize_matrix_fitq2_host(
                  f32.data(), rows, cols, tspec.fitq2_code,
                  fnv1a_seed_from_name(name), nullptr, qopts, qres, local_err);
              if (ok) {
                et.bytes = std::move(qres.blob);
                et.spec.dtype = df::kGgufTypeI8;
                et.spec.ne = {static_cast<uint64_t>(et.bytes.size())};
                et.spec.byte_size = static_cast<uint64_t>(et.bytes.size());
                et.quantized = true;
                et.is_fitq2 = true;
                et.rows = rows;
                et.cols = cols;
              }
            } else if (can_q8) {
              ok = quantize_matrix_q8_0_host(f32.data(), rows, cols, et.bytes, local_err);
              if (ok) {
                et.spec.dtype = df::kGgufTypeQ8_0;
                et.spec.ne = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
                et.spec.byte_size = static_cast<uint64_t>(et.bytes.size());
                et.quantized = true;
                et.rows = rows;
                et.cols = cols;
              }
            } else {
              // Preserve non-divisible fallback in BF16.
              et.bytes = df::encode_bf16_bytes(f32.data(), f32.size());
              et.spec.dtype = df::kGgufTypeBF16;
              et.spec.ne = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
              et.spec.byte_size = static_cast<uint64_t>(et.bytes.size());
            }
          }
        } else {
          // Preserve speaker_encoder, text_projection, codec_head, norms, biases in BF16/F32.
          et.spec.ne.reserve(tv->shape.size());
          for (auto it = tv->shape.rbegin(); it != tv->shape.rend(); ++it) {
            et.spec.ne.push_back(static_cast<uint64_t>(*it));
          }
          if (tv->dtype == MuseTensorDtype::F32) {
            et.spec.dtype = df::kGgufTypeF32;
            et.bytes.assign(tv->data, tv->data + tv->n_bytes);
          } else if (tv->dtype == MuseTensorDtype::BF16) {
            et.spec.dtype = df::kGgufTypeBF16;
            et.bytes.assign(tv->data, tv->data + tv->n_bytes);
          } else {
            std::vector<float> f32;
            ok = detail::tensor_view_to_f32(*tv, f32, local_err);
            if (ok) {
              et.spec.dtype = df::kGgufTypeBF16;
              et.bytes = df::encode_bf16_bytes(f32.data(), f32.size());
            }
          }
          et.spec.byte_size = static_cast<uint64_t>(et.bytes.size());
        }

        if (!ok) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (worker_err.empty()) worker_err = "failed encoding " + name + ": " + local_err;
          failed.store(true, std::memory_order_release);
          break;
        }
        encoded[idx] = std::move(et);
      }
    };

    const size_t nt = std::min<size_t>(n_threads, encoded.size());
    if (nt <= 1u) {
      worker();
    } else {
      std::vector<std::thread> pool;
      pool.reserve(nt);
      for (size_t t = 0u; t < nt; ++t) pool.emplace_back(worker);
      for (auto& th : pool) th.join();
    }
    if (failed.load(std::memory_order_acquire)) {
      err = worker_err;
      return false;
    }

    // Build student talker weights directly from the encoded payload bytes.
    std::unordered_map<std::string, std::vector<float>> student_bufs;
    TalkerWeightView student_view = teacher_view;
    size_t n_quant = 0u;
    size_t n_pres = 0u;
    uint64_t est_data_bytes = 0u;
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> fitq2_dims;

    for (const auto& et : encoded) {
      if (et.quantized) ++n_quant;
      else ++n_pres;
      est_data_bytes += df::gguf_align_up(et.spec.byte_size, df::kGgufAlignment);
      if (et.is_fitq2) {
        fitq2_dims[et.name] = {et.rows, et.cols};
      }
      if (et.quantized && teacher_view.f32.find(et.name) != teacher_view.f32.end()) {
        std::vector<float> dec;
        if (et.is_fitq2) {
          uint32_t dr = 0u, dc = 0u;
          if (!df::dequantize_matrix_fitq2(et.bytes.data(), et.bytes.size(), dr, dc, dec, err)) {
            return false;
          }
        } else if (et.spec.dtype == df::kGgufTypeQ8_0) {
          if (!df::dequant_q8_0(et.bytes.data(), static_cast<size_t>(et.rows) * et.cols, dec, err)) {
            return false;
          }
        }
        auto [it, _] = student_bufs.emplace(et.name, std::move(dec));
        student_view.f32[et.name] = &it->second;
      }
    }

    std::vector<std::vector<float>> student_h_list(eval_seqs.size());
    std::vector<std::vector<float>> student_logits_list(eval_seqs.size());
    for (size_t s = 0u; s < eval_seqs.size(); ++s) {
      if (!forward_talker_causal_ar(
              student_view, cfg, eval_seqs[s].text_ids, eval_seqs[s].codec_ids,
              student_h_list[s], student_logits_list[s], err)) {
        return false;
      }
    }

    Qwen3TtsTargetReport row{};
    row.target = tspec.name;
    row.total_params = total_params;
    row.quantized_tensors = n_quant;
    row.preserved_tensors = n_pres;
    detail::evaluate_teacher_vs_student(
        teacher_h_list, teacher_logits_list,
        student_h_list, student_logits_list,
        cfg.talker_hidden_size, cfg.codec_vocab_size,
        row.mean_kld, row.top1_match_pct, row.mean_cos);

    fs::path out_path;
    if (!opts.out_dir.empty()) {
      out_path = opts.out_dir / ("qwen3_tts_1b7_" + tspec.name + ".gguf");
    } else if (!opts.out_gguf.empty() && parsed_targets.size() == 1u) {
      out_path = opts.out_gguf;
    }

    if (!out_path.empty()) {
      std::vector<df::GgufKv> kvs;
      kvs.push_back(df::GgufKv::make_str("general.architecture", "qwen3_tts"));
      kvs.push_back(df::GgufKv::make_str("general.name", "Qwen3-TTS-12Hz-1.7B"));
      kvs.push_back(df::GgufKv::make_str("kps.biweave.format", "fitq2_qwen3_tts_v1"));
      kvs.push_back(df::GgufKv::make_str("kps.biweave.target", tspec.name));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.hidden_size", static_cast<uint32_t>(cfg.talker_hidden_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.intermediate_size", static_cast<uint32_t>(cfg.talker_intermediate_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.num_hidden_layers", static_cast<uint32_t>(cfg.talker_num_hidden_layers)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.num_attention_heads", static_cast<uint32_t>(cfg.talker_num_attention_heads)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.num_key_value_heads", static_cast<uint32_t>(cfg.talker_num_key_value_heads)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.head_dim", static_cast<uint32_t>(cfg.talker_head_dim)));
      kvs.push_back(df::GgufKv::make_f32("qwen3_tts.talker.rms_norm_eps", cfg.talker_rms_norm_eps));
      kvs.push_back(df::GgufKv::make_f32("qwen3_tts.talker.rope_theta", static_cast<float>(cfg.talker_rope_theta)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.text_vocab_size", static_cast<uint32_t>(cfg.text_vocab_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.codec_vocab_size", static_cast<uint32_t>(cfg.codec_vocab_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.talker.num_code_groups", static_cast<uint32_t>(cfg.num_code_groups)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.code_predictor.hidden_size", static_cast<uint32_t>(cfg.cp_hidden_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.code_predictor.intermediate_size", static_cast<uint32_t>(cfg.cp_intermediate_size)));
      kvs.push_back(df::GgufKv::make_u32("qwen3_tts.code_predictor.num_hidden_layers", static_cast<uint32_t>(cfg.cp_num_hidden_layers)));
      kvs.push_back(df::GgufKv::make_f32("kps.biweave.eval.mean_kld", static_cast<float>(row.mean_kld)));
      kvs.push_back(df::GgufKv::make_f32("kps.biweave.eval.top1_match_pct", static_cast<float>(row.top1_match_pct)));
      kvs.push_back(df::GgufKv::make_f32("kps.biweave.eval.mean_cos", static_cast<float>(row.mean_cos)));

      std::vector<df::GgufTensorSpec> specs;
      specs.reserve(encoded.size());
      for (const auto& et : encoded) specs.push_back(et.spec);

      df::GgufStreamingWriter writer;
      if (!writer.begin(out_path.string(), kvs, specs, err)) return false;
      for (const auto& et : encoded) {
        if (!writer.write_next_tensor(et.name, et.bytes.data(), et.bytes.size(), err)) return false;
      }
      if (!writer.finish(err)) return false;

      row.gguf_bytes = writer.bytes_written();
      row.written_gguf = out_path;

      if (opts.verify_gguf) {
        if (!detail::verify_written_qwen3_tts_gguf(out_path, specs, fitq2_dims, err)) {
          return false;
        }
        row.gguf_verified = true;
      }
    } else {
      row.gguf_bytes = est_data_bytes;
    }

    row.size_mib = static_cast<double>(row.gguf_bytes) / (1024.0 * 1024.0);
    row.effective_bpw = (total_params > 0u)
                            ? (8.0 * static_cast<double>(row.gguf_bytes) / static_cast<double>(total_params))
                            : 0.0;
    report.rows.push_back(std::move(row));
  }
  return true;
}

[[nodiscard]] inline std::string format_qwen3_tts_report_markdown(const Qwen3TtsPackReport& report) {
  std::ostringstream oss;
  oss << "| Target | mean_kld | top1_match % | mean_cos | size_mib | effective_bpw | Quant/Pres | Verified |\n"
      << "|---|---:|---:|---:|---:|---:|---:|---|\n";
  for (const auto& r : report.rows) {
    oss << "| " << r.target
        << " | " << std::scientific << std::setprecision(4) << r.mean_kld
        << " | " << std::fixed << std::setprecision(2) << r.top1_match_pct << "%"
        << " | " << std::fixed << std::setprecision(6) << r.mean_cos
        << " | " << std::fixed << std::setprecision(2) << r.size_mib
        << " | " << std::fixed << std::setprecision(3) << r.effective_bpw
        << " | " << r.quantized_tensors << "/" << r.preserved_tensors
        << " | " << (r.gguf_verified ? "yes" : (r.written_gguf.empty() ? "eval" : "no")) << " |\n";
  }
  return oss.str();
}

[[nodiscard]] inline std::string format_qwen3_tts_report_csv(const Qwen3TtsPackReport& report) {
  std::ostringstream oss;
  oss << "target,mean_kld,top1_match_pct,mean_cos,size_mib,effective_bpw,quantized_tensors,preserved_tensors,verified\n";
  for (const auto& r : report.rows) {
    oss << r.target << ","
        << std::scientific << std::setprecision(6) << r.mean_kld << ","
        << std::fixed << std::setprecision(4) << r.top1_match_pct << ","
        << std::fixed << std::setprecision(6) << r.mean_cos << ","
        << std::fixed << std::setprecision(3) << r.size_mib << ","
        << std::fixed << std::setprecision(4) << r.effective_bpw << ","
        << r.quantized_tensors << "," << r.preserved_tensors << ","
        << (r.gguf_verified ? 1 : 0) << "\n";
  }
  return oss.str();
}

}  // namespace kps::keel::biweave_tts_pack
