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

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL && \
defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
#error "EncoderEngine: enable ANNUL_BACKEND_CATALYST_AQL or ANNUL_BACKEND_CATALYST_CUDA, not both (buffer members would clash)"
#endif

#include "kps/keel/encoder_arch.hpp"
#include "kps/keel/encoder_tokenizer.hpp"

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
#include "kps/keel/catalyst_aql_runtime.hpp"
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
#include "kps/keel/catalyst_cuda_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/stat.h>
#endif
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
  Cuda = 3,
};

struct EncoderEngineOptions {
  EncoderDeviceMode device = EncoderDeviceMode::Auto;
  uint32_t device_ordinal = 0;
  std::string hsaco_path;
  std::string cubin_path;
  // CUDA device selector: numeric ordinal ("0") or PCIe bus id ("01:00.0" /
  // "0000:01:00.0"). Empty => device_ordinal. An unknown selector refuses;
  // it never falls back to card 0.
  std::string cuda_device_spec;
  int32_t max_seq = 0;  // 0 => model context_length (clamped to <= 8192)
  // Optional overrides (-1 => auto-detect from GGUF).
  int32_t pooling_override = -1;
  int32_t l2_norm_override = -1;
  int32_t gelu_tanh_override = -1;
  int32_t swa_window_override = -1;
};

// Shared CUDA runtime/cubin handed in by a host that owns one runtime for
// several engines (e.g. the serve). Empty => the engine makes its own.
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
struct SharedCuda {
  std::shared_ptr<catalyst_cuda::CudaRuntime> rt;
  const catalyst_cuda::CudaModule* cubin = nullptr;
};
#else
struct SharedCuda {};
#endif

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

// CUDA argument packer: collects each argument's bytes in a 8-aligned host
// buffer and hands launch_raw the void** array of argument storage it
// wants. Same push_ptr / push<T> shape as the AQL KernargPacker. Pure host
// code, so the parity test exercises it without a GPU.
struct CudaArgPacker {
  bool push_ptr(uint64_t ptr, std::string&) { return push_raw(ptr); }

  template <typename T>
  bool push(T value, std::string&) {
    return push_raw(value);
  }

  [[nodiscard]] std::vector<void*> arg_ptrs() const {
    std::vector<void*> out;
    out.reserve(offs_.size());
    for (size_t off : offs_) {
      out.push_back(const_cast<uint8_t*>(buf_.data()) + off);
    }
    return out;
  }

 private:
  template <typename T>
  bool push_raw(T value) {
    const size_t off = (buf_.size() + 7u) & ~size_t(7u);
    buf_.resize(off);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&value);
    buf_.insert(buf_.end(), bytes, bytes + sizeof(T));
    offs_.push_back(off);
    return true;
  }

  std::vector<uint8_t> buf_;
  std::vector<size_t> offs_;
};

class EncoderEngine {
 public:
  EncoderEngine() = default;
  ~EncoderEngine() { shutdown(); }

  EncoderEngine(const EncoderEngine&) = delete;
  EncoderEngine& operator=(const EncoderEngine&) = delete;

  // Upload piece arithmetic (pure, GPU-free): split n_bytes into pieces of at
  // most piece_max bytes, covering every byte exactly once.
  [[nodiscard]] static std::vector<std::pair<size_t, size_t>> upload_pieces(
      size_t n_bytes, size_t piece_max) noexcept {
    std::vector<std::pair<size_t, size_t>> out;
    if (piece_max == 0) piece_max = 1;
    for (size_t off = 0; off < n_bytes; off += piece_max) {
      out.emplace_back(off, std::min(piece_max, n_bytes - off));
    }
    return out;
  }

  // Whole pages fully inside [off, off + len) of a page_size-aligned mapping.
  // Returns (first_page_offset, page_count); a page straddling either edge is
  // never returned, so a neighbour still needing it keeps it.
  [[nodiscard]] static std::pair<size_t, size_t> whole_pages_inside(
      size_t off, size_t len, size_t page_size) noexcept {
    if (page_size == 0 || len == 0) return {off, 0};
    const size_t first = (off + page_size - 1) / page_size * page_size;
    const size_t end = off + len;
    if (first + page_size > end) return {first, 0};
    return {first, (end - first) / page_size};
  }

  // The CUDA card asked for: the selector, else the ordinal as one, so that a
  // number that does not exist is refused like an unknown address.
  [[nodiscard]] static std::string cuda_selector(uint32_t ordinal, const std::string& spec) {
    return spec.empty() ? std::to_string(ordinal) : spec;
  }

  static constexpr size_t kUploadPieceBytes = 32ull * 1024ull * 1024ull;
  [[nodiscard]] bool load(
      const std::string& gguf_path,
      const EncoderEngineOptions& opts,
      std::string& err) {
    return load_core(gguf_path, opts, err, SharedCuda{});
  }

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  // Load sharing one CudaRuntime (and optionally one loaded cubin) with other
  // engines. The engine then owns only its own buffers.
  [[nodiscard]] bool load_with_shared_cuda(
      const std::string& gguf_path,
      const EncoderEngineOptions& opts,
      std::string& err,
      std::shared_ptr<catalyst_cuda::CudaRuntime> shared_rt,
      const catalyst_cuda::CudaModule* shared_cubin) {
    SharedCuda shared;
    shared.rt = std::move(shared_rt);
    shared.cubin = shared_cubin;
    return load_core(gguf_path, opts, err, shared);
  }
#endif

  [[nodiscard]] bool load_core(
      const std::string& gguf_path,
      const EncoderEngineOptions& opts,
      std::string& err,
      const SharedCuda& shared) {
    shutdown();
    (void)shared;
    opts_ = opts;
    model_from_file_ = true;
    model_path_ = gguf_path;
    if (!load_encoder_gguf(gguf_path, model_, err)) return false;
    if (!tokenizer_.load_from_gguf(gguf_path, err)) return false;

    apply_option_overrides();
    if (!check_head_tensors(err)) return false;
    max_seq_ = (opts_.max_seq > 0)
                   ? std::min(opts_.max_seq, model_.cfg.n_ctx)
                   : std::min(model_.cfg.n_ctx, 8192);

    if (!init_backends(err, shared)) return false;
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
    model_from_file_ = false;
    if (!load_encoder_from_memory(bytes, model_, err)) return false;
    if (load_tokenizer) {
      if (!tokenizer_.load_from_memory(bytes, err)) return false;
    }
    apply_option_overrides();
    if (!check_head_tensors(err)) return false;
    max_seq_ = (opts_.max_seq > 0)
                   ? std::min(opts_.max_seq, model_.cfg.n_ctx)
                   : model_.cfg.n_ctx;
    if (!init_backends(err, SharedCuda{})) return false;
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
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (cuda_ready_) {
      // A shared runtime is not shut down here and a shared cubin is not
      // unloaded: only this engine's own buffers go away.
      for (auto& b : owned_cuda_dev_) cuda_rt_->free_device(b);
      owned_cuda_dev_.clear();
      for (auto& b : owned_cuda_host_) cuda_rt_->free_host_pinned(b);
      owned_cuda_host_.clear();
      if (!cuda_shared_cubin_) cuda_rt_->unload_module(cubin_);
      if (!cuda_shared_rt_) cuda_rt_->shutdown();
      cuda_ready_ = false;
    }
    cuda_rt_.reset();
    cubin_ = {};
    cuda_shared_rt_ = false;
    cuda_shared_cubin_ = false;
    cuda_addrs_ = {};
#endif
    // Nothing of one load survives into the next: a tensor the next model does
    // not have must read as address 0.
    aql_addrs_ = {};
    dev_layers_.clear();
    device_failed_ = false;
    using_aql_ = false;
    using_cuda_ = false;
    loaded_ = false;
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool using_aql() const noexcept { return using_aql_; }
  [[nodiscard]] bool using_cuda() const noexcept { return using_cuda_; }
  // A CUDA launch, copy or wait failed during a forward (not a refused input).
  // The serve answers that request with its error, stops every edge and ends
  // with exit code 3. Never set for AQL or CPU.
  [[nodiscard]] bool device_failed() const noexcept { return device_failed_; }
  // Test hook: mark the device failed without a GPU.
  void test_mark_device_failed() noexcept { device_failed_ = true; }
  [[nodiscard]] int32_t max_seq() const noexcept { return max_seq_; }
  [[nodiscard]] const EncoderArchConfig& config() const noexcept { return model_.cfg; }
  [[nodiscard]] const EncoderTokenizer& tokenizer() const noexcept { return tokenizer_; }

  [[nodiscard]] const char* device_name() const noexcept {
    if (using_cuda_) return "catalyst-cuda";
    return using_aql_ ? "catalyst-aql" : "cpu";
  }

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  // Device memory the engine currently holds (weights slab + activations).
  [[nodiscard]] size_t cuda_device_bytes() const noexcept {
    size_t total = 0;
    for (const auto& b : owned_cuda_dev_) total += b.size;
    return total;
  }
#endif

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
    if (using_cuda_) return forward_batch_ids_cuda(seqs, outs, err);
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
    if (using_cuda_) return forward_ids_cuda(ids, out, err);
    return forward_ids_cpu(ids, out, err);
  }

  // Layer probe: the hidden state after stage `stage` (0 = after the
  // embedding norm, 1..n_layers after that layer, n_layers+1 after the final
  // norm). `out` is [tokens * hidden] floats. The forward pass stays written
  // once: the stop stage is threaded through run_forward_locked and
  // forward_ids_cpu.
  [[nodiscard]] bool forward_hidden(
      std::span<const int32_t> ids,
      int32_t stage,
      std::vector<float>& out,
      std::string& err) {
    if (stage < 0 || stage > model_.cfg.n_layers + 1) {
      err = "probe stage " + std::to_string(stage) + " out of range [0, " +
            std::to_string(model_.cfg.n_layers + 1) + "]";
      return false;
    }
    if (using_aql_) return forward_hidden_aql(ids, stage, out, err);
    if (using_cuda_) return forward_hidden_cuda(ids, stage, out, err);
    return forward_ids_cpu(ids, out, err, stage);
  }
  // Exact FP32 CPU reference (always available for parity verification).
  [[nodiscard]] bool forward_ids_cpu(
      std::span<const int32_t> ids,
      std::vector<float>& out,
      std::string& err,
      int32_t stop_stage = -1) const {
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
    if (stop_stage == 0) {
      out.assign(h.begin(), h.end());
      return true;
    }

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
      if (stop_stage == l + 1) {
        out.assign(h.begin(), h.end());
        return true;
      }
    }

    if (model_.output_norm_w) {
      detail::cpu_layernorm(h.data(), nullptr, model_.output_norm_w, nullptr,
                            tmp.data(), seq, d, cfg.norm_eps);
      h.swap(tmp);
    }
    if (stop_stage == cfg.n_layers + 1) {
      out.assign(h.begin(), h.end());
      return true;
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
    AqlLauncher launcher(*this);
    const bool use_wmma_attn = launcher.attn_use_wmma(model_.cfg.head_dim, seq);
    const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
    if (!submit_packed_aql_burst_locked(
            launcher, /*batch_b=*/1, /*total_tokens=*/seq,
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
  // Layer probe on the AQL path: run the shared forward pass up to `stage`
  // and read back [tokens * hidden] floats from the buffer that held the state.
  [[nodiscard]] bool forward_hidden_aql(
      std::span<const int32_t> ids,
      int32_t stage,
      std::vector<float>& out,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL)
    (void)ids; (void)stage; (void)out;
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
    AqlLauncher launcher(*this);
    const bool use_wmma_attn = launcher.attn_use_wmma(model_.cfg.head_dim, seq);
    const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
    uint64_t probe_va = 0;
    if (!submit_packed_aql_burst_locked(
            launcher, /*batch_b=*/1, /*total_tokens=*/seq,
            /*n_attn_blocks=*/static_cast<uint32_t>((static_cast<uint32_t>(seq) + attn_bq - 1u) / attn_bq),
            /*packed=*/false, use_wmma_attn, err, stage, &probe_va)) {
      return false;
    }
    if (probe_va == 0) {
      err = "probe stage did not stop";
      return false;
    }
    const size_t floats = static_cast<size_t>(seq) * static_cast<size_t>(model_.cfg.hidden);
    out.resize(floats);
    // The probe buffer is UMA: read it back through the CPU window at its VA.
    // buf_h_ and buf_tmp_ are the only two probe sources; map VA -> CPU window.
    const uint8_t* cpu_base = (probe_va == buf_h_.va)
                                  ? static_cast<const uint8_t*>(buf_h_.cpu_ptr)
                                  : static_cast<const uint8_t*>(buf_tmp_.cpu_ptr);
    std::memcpy(out.data(), cpu_base, floats * sizeof(float));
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
    AqlLauncher launcher(*this);
    GpuBatchOps ops;
    ops.ids = static_cast<int32_t*>(buf_ids_.cpu_ptr);
    ops.pos = static_cast<int32_t*>(buf_pos_.cpu_ptr);
    ops.offs = static_cast<int32_t*>(buf_seq_offs_.cpu_ptr);
    ops.blk_seq = static_cast<int32_t*>(buf_attn_blk_seq_.cpu_ptr);
    ops.blk_qoff = static_cast<int32_t*>(buf_attn_blk_qoff_.cpu_ptr);
    ops.attn_use_wmma = [launcher](int32_t head_dim, int32_t max_slen) {
      return launcher.attn_use_wmma(head_dim, max_slen);
    };
    ops.run_burst = [this, &launcher](int32_t batch_b, int32_t total_tokens, uint32_t n_attn_blocks,
                                      bool use_wmma_attn, std::string& e) {
      return submit_packed_aql_burst_locked(launcher, batch_b, total_tokens, n_attn_blocks,
                                            batch_b > 1, use_wmma_attn, e);
    };
    ops.fetch_out = [this, out_len](int32_t batch_b, size_t start_idx,
                                    std::vector<std::vector<float>>& o, std::string&) {
      const auto* src = static_cast<const float*>(buf_out_.cpu_ptr);
      for (int32_t b = 0; b < batch_b; ++b) {
        auto& dst = o[start_idx + static_cast<size_t>(b)];
        dst.resize(static_cast<size_t>(out_len));
        std::memcpy(dst.data(),
                    src + static_cast<size_t>(b) * static_cast<size_t>(out_len),
                    static_cast<size_t>(out_len) * sizeof(float));
      }
      return true;
    };
    return forward_batch_ids_gpu(ops, seqs, outs, err);
#endif
  }
  // Catalyst-CUDA GPU path: stage ids from pinned host memory, run the shared
  // forward pass, and read back only the rows in use.
  [[nodiscard]] bool forward_ids_cuda(
      std::span<const int32_t> ids,
      std::vector<float>& out,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    (void)ids; (void)out;
    err = "binary built without ANNUL_BACKEND_CATALYST_CUDA";
    return false;
#else
    if (!cuda_ready_) {
      err = "Catalyst-CUDA runtime not initialized";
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
    std::lock_guard<std::mutex> lock(cuda_mutex_);
    if (card_is_lost(err)) return false;
    std::memcpy(buf_ids_host_.ptr, ids.data(), static_cast<size_t>(seq) * sizeof(int32_t));
    // Async staging on the runtime stream; the burst's submit waits once.
    if (!cuda_rt_->copy_h2d_async(buf_ids_.dev_void_ptr(), buf_ids_host_.ptr,
                                  static_cast<size_t>(seq) * sizeof(int32_t), err)) {
      device_failed_ = true;
      return false;
    }
    CudaLauncher launcher(*this);
    const bool use_wmma_attn = launcher.attn_use_wmma(model_.cfg.head_dim, seq);
    const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
    if (!submit_packed_cuda_burst_locked(
            launcher, /*batch_b=*/1, /*total_tokens=*/seq,
            /*n_attn_blocks=*/static_cast<uint32_t>((static_cast<uint32_t>(seq) + attn_bq - 1u) / attn_bq),
            /*packed=*/false, use_wmma_attn, err)) {
      device_failed_ = true;
      return false;
    }
    const int32_t out_len = model_.cfg.output_dim();
    out.resize(static_cast<size_t>(out_len));
    if (!cuda_rt_->copy_d2h(out.data(), buf_out_.dev_void_ptr(),
                            static_cast<size_t>(out_len) * sizeof(float), err)) {
      device_failed_ = true;
      return false;
    }
    return true;
#endif
  }
  // Layer probe on the CUDA path: stage ids from pinned host memory, run the
  // shared forward pass up to `stage`, and read back [tokens * hidden] floats.
  [[nodiscard]] bool forward_hidden_cuda(
      std::span<const int32_t> ids,
      int32_t stage,
      std::vector<float>& out,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    (void)ids; (void)stage; (void)out;
    err = "binary built without ANNUL_BACKEND_CATALYST_CUDA";
    return false;
#else
    if (!cuda_ready_) {
      err = "Catalyst-CUDA runtime not initialized";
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
    std::lock_guard<std::mutex> lock(cuda_mutex_);
    if (card_is_lost(err)) return false;
    std::memcpy(buf_ids_host_.ptr, ids.data(), static_cast<size_t>(seq) * sizeof(int32_t));
    if (!cuda_rt_->copy_h2d_async(buf_ids_.dev_void_ptr(), buf_ids_host_.ptr,
                                  static_cast<size_t>(seq) * sizeof(int32_t), err)) {
      device_failed_ = true;
      return false;
    }
    CudaLauncher launcher(*this);
    const bool use_wmma_attn = launcher.attn_use_wmma(model_.cfg.head_dim, seq);
    const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
    uint64_t probe_va = 0;
    if (!submit_packed_cuda_burst_locked(
            launcher, /*batch_b=*/1, /*total_tokens=*/seq,
            /*n_attn_blocks=*/static_cast<uint32_t>((static_cast<uint32_t>(seq) + attn_bq - 1u) / attn_bq),
            /*packed=*/false, use_wmma_attn, err, stage, &probe_va)) {
      device_failed_ = true;
      return false;
    }
    if (probe_va == 0) {
      err = "probe stage did not stop";
      return false;
    }
    const size_t floats = static_cast<size_t>(seq) * static_cast<size_t>(model_.cfg.hidden);
    out.resize(floats);
    // The probe state lives in buf_h_ or buf_tmp_; read it back by its VA.
    if (!cuda_rt_->copy_d2h(out.data(), reinterpret_cast<void*>(static_cast<uintptr_t>(probe_va)),
                            floats * sizeof(float), err)) {
      device_failed_ = true;
      return false;
    }
    return true;
#endif
  }

  // Packed varlen Catalyst-CUDA GPU batching: stage tokens/positions/offsets
  // and the attention block table from pinned host memory, run ONE shared
  // forward pass per mega-batch, and read back only batch_b * out_len floats.
  [[nodiscard]] bool forward_batch_ids_cuda(
      std::span<const std::vector<int32_t>> seqs,
      std::vector<std::vector<float>>& outs,
      std::string& err) {
#if !(defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA)
    (void)seqs; (void)outs;
    err = "binary built without ANNUL_BACKEND_CATALYST_CUDA";
    return false;
#else
    if (!cuda_ready_) {
      err = "Catalyst-CUDA runtime not initialized";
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
      return forward_ids_cuda(seqs[0], outs[0], err);
    }
    std::lock_guard<std::mutex> lock(cuda_mutex_);
    if (card_is_lost(err)) return false;
    CudaLauncher launcher(*this);
    GpuBatchOps ops;
    ops.ids = static_cast<int32_t*>(buf_ids_host_.ptr);
    ops.pos = static_cast<int32_t*>(buf_pos_host_.ptr);
    ops.offs = static_cast<int32_t*>(buf_seq_offs_host_.ptr);
    ops.blk_seq = static_cast<int32_t*>(buf_attn_blk_seq_host_.ptr);
    ops.blk_qoff = static_cast<int32_t*>(buf_attn_blk_qoff_host_.ptr);
    ops.attn_use_wmma = [launcher](int32_t head_dim, int32_t max_slen) {
      return launcher.attn_use_wmma(head_dim, max_slen);
    };
    ops.run_burst = [this, &launcher](int32_t batch_b, int32_t total_tokens, uint32_t n_attn_blocks,
                                      bool use_wmma_attn, std::string& e) {
      // ids, positions, offsets and block tables go up from pinned host
      // memory on the runtime stream (async, order kept); the burst's submit
      // waits once. After a failed copy nothing touches the pinned buffers
      // again: the engine refuses every later forward.
      const bool staged = cuda_rt_->copy_h2d_async(buf_ids_.dev_void_ptr(), buf_ids_host_.ptr,
                                                   static_cast<size_t>(total_tokens) * sizeof(int32_t), e);
      if (staged && batch_b > 1) {
        const bool ok = cuda_rt_->copy_h2d_async(buf_pos_.dev_void_ptr(), buf_pos_host_.ptr,
                                                 static_cast<size_t>(total_tokens) * sizeof(int32_t), e) &&
                        cuda_rt_->copy_h2d_async(buf_seq_offs_.dev_void_ptr(), buf_seq_offs_host_.ptr,
                                                 static_cast<size_t>(batch_b + 1) * sizeof(int32_t), e) &&
                        cuda_rt_->copy_h2d_async(buf_attn_blk_seq_.dev_void_ptr(), buf_attn_blk_seq_host_.ptr,
                                                 static_cast<size_t>(n_attn_blocks) * sizeof(int32_t), e) &&
                        cuda_rt_->copy_h2d_async(buf_attn_blk_qoff_.dev_void_ptr(), buf_attn_blk_qoff_host_.ptr,
                                                 static_cast<size_t>(n_attn_blocks) * sizeof(int32_t), e);
        if (!ok) {
          device_failed_ = true;
          return false;
        }
      } else if (!staged) {
        device_failed_ = true;
        return false;
      }
      if (!submit_packed_cuda_burst_locked(launcher, batch_b, total_tokens, n_attn_blocks,
                                           batch_b > 1, use_wmma_attn, e)) {
        device_failed_ = true;
        return false;
      }
      return true;
    };
    ops.fetch_out = [this, out_len](int32_t batch_b, size_t start_idx,
                                    std::vector<std::vector<float>>& o, std::string& e) {
      // Only the rows in use come back (batch_b * out_len floats); the
      // synchronous copy waits once for the burst that produced them.
      if (!cuda_rt_->copy_d2h(buf_out_host_.ptr, buf_out_.dev_void_ptr(),
                              static_cast<size_t>(batch_b) * static_cast<size_t>(out_len) * sizeof(float),
                              e)) {
        device_failed_ = true;
        return false;
      }
      const auto* src = static_cast<const float*>(buf_out_host_.ptr);
      for (int32_t b = 0; b < batch_b; ++b) {
        auto& dst = o[start_idx + static_cast<size_t>(b)];
        dst.resize(static_cast<size_t>(out_len));
        std::memcpy(dst.data(),
                    src + static_cast<size_t>(b) * static_cast<size_t>(out_len),
                    static_cast<size_t>(out_len) * sizeof(float));
      }
      return true;
    };
    return forward_batch_ids_gpu(ops, seqs, outs, err);
#endif
  }

 private:
  // A card that failed once is not asked again: a driver call to a card that
  // is gone may never return.
  [[nodiscard]] bool card_is_lost(std::string& err) const {
    if (!device_failed_) return false;
    err = "Catalyst-CUDA: the card is lost";
    return true;
  }

  // The head the chosen pooling needs must be in the model: on a GPU a missing
  // tensor would be read at address 0.
  [[nodiscard]] bool check_head_tensors(std::string& err) const {
    if (model_.cfg.pooling == EncoderPoolingKind::SpladeMlm &&
        (!model_.cls_w || !model_.cls_norm_w)) {
      err = "SPLADE MLM head tensors missing";
      return false;
    }
    if (model_.cfg.pooling == EncoderPoolingKind::RankMeanGelu && !model_.cls_out_w) {
      err = "rerank cls.output.weight missing";
      return false;
    }
    return true;
  }

  // Backend bring-up, written once: AQL when asked (or auto with an hsaco),
  // CUDA when asked (or auto with a cubin). A refused backend is an error;
  // a failed init is an error only when the caller asked for it.
  [[nodiscard]] bool init_backends(std::string& err, const SharedCuda& shared) {
    (void)shared;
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
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (opts_.device == EncoderDeviceMode::Cuda ||
        (opts_.device == EncoderDeviceMode::Auto && !opts_.cubin_path.empty())) {
      std::string cuda_err;
      if (init_cuda(cuda_err, shared)) {
        using_cuda_ = true;
      } else if (opts_.device == EncoderDeviceMode::Cuda) {
        err = "Catalyst-CUDA init failed: " + cuda_err;
        return false;
      }
    }
#else
    if (opts_.device == EncoderDeviceMode::Cuda) {
      err = "binary built without ANNUL_BACKEND_CATALYST_CUDA";
      return false;
    }
#endif
    return true;
  }
  // Backend staging for one packed varlen batch: host pointers the batch loop
  // writes into, plus the burst runner and output fetch the backend supplies.
  struct GpuBatchOps {
    int32_t* ids = nullptr;
    int32_t* pos = nullptr;
    int32_t* offs = nullptr;
    int32_t* blk_seq = nullptr;
    int32_t* blk_qoff = nullptr;
    // (head_dim, max_slen_in_batch) -> use the WMMA attention kernel
    std::function<bool(int32_t, int32_t)> attn_use_wmma;
    // (batch_b, total_tokens, n_attn_blocks, use_wmma_attn, err)
    std::function<bool(int32_t, int32_t, uint32_t, bool, std::string&)> run_burst;
    // (batch_b, start_idx, outs, err)
    std::function<bool(int32_t, size_t, std::vector<std::vector<float>>&, std::string&)> fetch_out;
  };

  // Shared packed varlen batching: packs multiple sequences into one
  // contiguous [total_tokens, hidden] activation matrix and runs one burst
  // per mega-batch (splitting cleanly if total_tokens > max_batch_tokens_ or
  // B > max_out_batch_). Caller has validated the sequences and resized outs.
  [[nodiscard]] bool forward_batch_ids_gpu(
      const GpuBatchOps& ops,
      std::span<const std::vector<int32_t>> seqs,
      std::vector<std::vector<float>>& outs,
      std::string& err) {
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
      const bool use_wmma_attn = ops.attn_use_wmma(model_.cfg.head_dim, max_slen_in_batch);
      const uint32_t attn_bq = use_wmma_attn ? 64u : 8u;
      int32_t tok_cursor = 0;
      uint32_t n_attn_blocks = 0;
      for (int32_t b = 0; b < batch_b; ++b) {
        const auto& s = seqs[start_idx + static_cast<size_t>(b)];
        const int32_t slen = static_cast<int32_t>(s.size());
        const uint32_t seq_blks =
            static_cast<uint32_t>((static_cast<uint32_t>(slen) + attn_bq - 1u) / attn_bq);
        ops.offs[b] = tok_cursor;
        std::memcpy(ops.ids + tok_cursor, s.data(),
                    static_cast<size_t>(slen) * sizeof(int32_t));
        for (int32_t p = 0; p < slen; ++p) ops.pos[tok_cursor + p] = p;
        for (uint32_t qb = 0; qb < seq_blks; ++qb) {
          ops.blk_seq[n_attn_blocks + qb] = b;
          ops.blk_qoff[n_attn_blocks + qb] = static_cast<int32_t>(qb * attn_bq);
        }
        tok_cursor += slen;
        n_attn_blocks += seq_blks;
      }
      ops.offs[batch_b] = total_tokens;
      idx = end_idx;

      if (!ops.run_burst(batch_b, total_tokens, n_attn_blocks, use_wmma_attn, err)) {
        return false;
      }
      if (!ops.fetch_out(batch_b, start_idx, outs, err)) return false;
    }
    return true;
  }

  // ---- Shared GPU forward pass ----------------------------------------------
  // One forward pass for every GPU backend, written once against a Launcher
  // (push_dispatch + submit) and a ForwardAddrs table of uint64_t device
  // addresses (AQL VA or CUDA CUdeviceptr). Weights, layer tables and scalars
  // are identical; only staging, submission and the kernel-selection rule
  // differ per backend (the launcher carries that rule).
  struct ForwardAddrs {
    uint64_t ids = 0, pos = 0, seq_offs = 0, blk_seq = 0, blk_qoff = 0;
    uint64_t h = 0, tmp = 0, norm = 0, qkv = 0, q = 0, k = 0, v = 0, attn = 0;
    uint64_t ffn_up = 0, ffn_act = 0, out = 0;
    uint64_t tok_embd = 0, pos_embd = 0, type_embd = 0;
    uint64_t tok_norm_w = 0, tok_norm_b = 0, out_norm_w = 0;
    uint64_t cls_w = 0, cls_b = 0, cls_norm_w = 0, cls_norm_b = 0;
    uint64_t cls_out_w = 0, cls_out_b = 0, out_b = 0;
  };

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

  template <typename Launcher>
  [[nodiscard]] bool run_forward_locked(
      Launcher& launcher, const ForwardAddrs& addrs,
      const std::vector<DevLayerVas>& dev_layers,
      int32_t batch_b, int32_t total_tokens, uint32_t n_attn_blocks,
      bool packed, bool use_wmma_attn, std::string& err,
      int32_t stop_stage = -1, uint64_t* probe_va = nullptr) {
    const auto& cfg = model_.cfg;
    const int32_t d = cfg.hidden;
    const int32_t ff = cfg.ffn_dim;
    const int32_t sd = total_tokens * d;
    const uint64_t va_pos = packed ? addrs.pos : 0ull;
    const uint64_t va_offs = packed ? addrs.seq_offs : 0ull;
    const uint64_t va_bseq = packed ? addrs.blk_seq : 0ull;
    const uint64_t va_bqoff = packed ? addrs.blk_qoff : 0ull;
    const int32_t tanh_flag = cfg.gelu_tanh_approx ? 1 : 0;

    auto gemm_m = [&](uint64_t x_va, uint64_t w_va, uint64_t b_va, uint64_t y_va,
                      int32_t m_rows, int32_t k, int32_t n,
                      const GgufTensorView* w_tv, const GgufTensorView* b_tv) {
      auto* kern = launcher.pick_gemm(m_rows, k, n);
      const bool use_wmma_64x128 = (kern == launcher.k_gemm_wmma_64x128);
      const bool use_wmma_64x64 = (!use_wmma_64x128 && kern == launcher.k_gemm_wmma);
      const uint32_t gx = use_wmma_64x128 ? static_cast<uint32_t>((n + 127) / 128)
                                          : (use_wmma_64x64 ? static_cast<uint32_t>((n + 63) / 64)
                                                            : static_cast<uint32_t>((n + 7) / 8));
      const uint32_t gy = (use_wmma_64x128 || use_wmma_64x64)
                              ? static_cast<uint32_t>((m_rows + 63) / 64)
                              : static_cast<uint32_t>((m_rows + 3) / 4);
      return launcher.push_dispatch(err, kern, gx, gy, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(x_va, err) &&
                                    p.push_ptr(w_va, err) &&
                                    p.push_ptr(b_va, err) &&
                                    p.push_ptr(y_va, err) &&
                                    p.template push<int32_t>(m_rows, err) &&
                                    p.template push<int32_t>(k, err) &&
                                    p.template push<int32_t>(n, err) &&
                                    p.template push<int32_t>(is_f32(w_tv), err) &&
                                    p.template push<int32_t>(is_f16(b_tv), err);
                           });
    };

    auto gemm = [&](uint64_t x_va, uint64_t w_va, uint64_t b_va, uint64_t y_va,
                    int32_t k, int32_t n,
                    const GgufTensorView* w_tv, const GgufTensorView* b_tv) {
      return gemm_m(x_va, w_va, b_va, y_va, total_tokens, k, n, w_tv, b_tv);
    };

    // 1. Embeddings + token_embd_norm.
    if (!launcher.push_dispatch(err, launcher.k_embed, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                       [&](auto& p) {
                         return p.push_ptr(addrs.ids, err) &&
                                p.push_ptr(va_pos, err) &&
                                p.push_ptr(addrs.tok_embd, err) &&
                                p.push_ptr(addrs.pos_embd, err) &&
                                p.push_ptr(addrs.type_embd, err) &&
                                p.push_ptr(addrs.tmp, err) &&
                                p.template push<int32_t>(total_tokens, err) &&
                                p.template push<int32_t>(d, err) &&
                                p.template push<int32_t>(is_f32(model_.token_embd), err) &&
                                p.template push<int32_t>(is_f16(model_.position_embd), err) &&
                                p.template push<int32_t>(is_f16(model_.token_types), err);
                       })) return false;

    if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                       [&](auto& p) {
                         return p.push_ptr(addrs.tmp, err) &&
                                p.push_ptr(0ull, err) &&
                                p.push_ptr(addrs.tok_norm_w, err) &&
                                p.push_ptr(addrs.tok_norm_b, err) &&
                                p.push_ptr(addrs.h, err) &&
                                p.template push<int32_t>(total_tokens, err) &&
                                p.template push<int32_t>(d, err) &&
                                p.template push<float>(cfg.norm_eps, err) &&
                                p.template push<int32_t>(is_f16(model_.token_embd_norm_w), err) &&
                                p.template push<int32_t>(is_f16(model_.token_embd_norm_b), err);
                       })) return false;
    if (stop_stage == 0) {
      if (probe_va) *probe_va = addrs.h;
      return launcher.submit(err);
    }

    // 2. Encoder layers.
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const auto& lw = model_.layers[static_cast<size_t>(l)];
      const auto& dly = dev_layers[static_cast<size_t>(l)];
      if (cfg.arch == EncoderArchKind::Bert) {
        if (!gemm(addrs.h, dly.q_w, dly.q_b, addrs.q, d, d, lw.attn_q_w, lw.attn_q_b) ||
            !gemm(addrs.h, dly.k_w, dly.k_b, addrs.k, d, d, lw.attn_k_w, lw.attn_k_b) ||
            !gemm(addrs.h, dly.v_w, dly.v_b, addrs.v, d, d, lw.attn_v_w, lw.attn_v_b)) {
          return false;
        }
        auto* attn_kern = use_wmma_attn ? launcher.k_attn_wmma : launcher.k_attn;
        const uint16_t attn_bx = use_wmma_attn ? 128u : 256u;
        if (!launcher.push_dispatch(err, attn_kern, n_attn_blocks,
                           static_cast<uint32_t>(cfg.n_heads), 1u, attn_bx, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.q, err) &&
                                    p.push_ptr(addrs.k, err) &&
                                    p.push_ptr(addrs.v, err) &&
                                    p.push_ptr(addrs.attn, err) &&
                                    p.push_ptr(va_offs, err) &&
                                    p.push_ptr(va_bseq, err) &&
                                    p.push_ptr(va_bqoff, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(cfg.n_heads, err) &&
                                    p.template push<int32_t>(cfg.head_dim, err) &&
                                    p.template push<int32_t>(d, err) &&
                                    p.template push<int32_t>(0, err);
                           })) return false;
        if (!gemm(addrs.attn, dly.o_w, dly.o_b, addrs.tmp, d, d, lw.attn_o_w, lw.attn_o_b)) {
          return false;
        }
        if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.tmp, err) &&
                                    p.push_ptr(addrs.h, err) &&
                                    p.push_ptr(dly.attn_out_norm_w, err) &&
                                    p.push_ptr(dly.attn_out_norm_b, err) &&
                                    p.push_ptr(addrs.norm, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(d, err) &&
                                    p.template push<float>(cfg.norm_eps, err) &&
                                    p.template push<int32_t>(is_f16(lw.attn_out_norm_w), err) &&
                                    p.template push<int32_t>(is_f16(lw.attn_out_norm_b), err);
                           })) return false;
        if (!gemm(addrs.norm, dly.ffn_up_w, dly.ffn_up_b, addrs.ffn_act,
                  d, ff, lw.ffn_up_w, lw.ffn_up_b)) return false;
        if (!launcher.push_dispatch(err, launcher.k_gelu, static_cast<uint32_t>((total_tokens * ff + 255) / 256),
                           1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.ffn_act, err) &&
                                    p.template push<int32_t>(total_tokens * ff, err) &&
                                    p.template push<int32_t>(tanh_flag, err);
                           })) return false;
        if (!gemm(addrs.ffn_act, dly.ffn_down_w, dly.ffn_down_b, addrs.tmp,
                  ff, d, lw.ffn_down_w, lw.ffn_down_b)) return false;
        if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.tmp, err) &&
                                    p.push_ptr(addrs.norm, err) &&
                                    p.push_ptr(dly.layer_out_norm_w, err) &&
                                    p.push_ptr(dly.layer_out_norm_b, err) &&
                                    p.push_ptr(addrs.h, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(d, err) &&
                                    p.template push<float>(cfg.norm_eps, err) &&
                                    p.template push<int32_t>(is_f16(lw.layer_out_norm_w), err) &&
                                    p.template push<int32_t>(is_f16(lw.layer_out_norm_b), err);
                           })) return false;
      } else {
        uint64_t attn_in_va = addrs.h;
        if (dly.attn_norm_w != 0ull) {
          if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                             [&](auto& p) {
                               return p.push_ptr(addrs.h, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(dly.attn_norm_w, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(addrs.norm, err) &&
                                      p.template push<int32_t>(total_tokens, err) &&
                                      p.template push<int32_t>(d, err) &&
                                      p.template push<float>(cfg.norm_eps, err) &&
                                      p.template push<int32_t>(is_f16(lw.attn_norm_w), err) &&
                                      p.template push<int32_t>(0, err);
                             })) return false;
          attn_in_va = addrs.norm;
        }
        if (!gemm(attn_in_va, dly.qkv_w, 0ull, addrs.qkv, d, 3 * d, lw.attn_qkv_w, nullptr)) {
          return false;
        }
        if (!launcher.push_dispatch(err, launcher.k_rope, static_cast<uint32_t>(total_tokens),
                           static_cast<uint32_t>(cfg.n_heads), 1u, 64u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.qkv, err) &&
                                    p.push_ptr(va_pos, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(cfg.n_heads, err) &&
                                    p.template push<int32_t>(cfg.head_dim, err) &&
                                    p.template push<float>(cfg.layer_rope_theta(l), err);
                           })) return false;
        const int32_t swa_half = (opts_.swa_window_override >= 0)
                                     ? (cfg.layer_is_global(l) ? 0 : opts_.swa_window_override / 2)
                                     : cfg.layer_swa_half_window(l);
        auto* attn_kern = use_wmma_attn ? launcher.k_attn_wmma : launcher.k_attn;
        const uint16_t attn_bx = use_wmma_attn ? 128u : 256u;
        if (!launcher.push_dispatch(err, attn_kern, n_attn_blocks,
                           static_cast<uint32_t>(cfg.n_heads), 1u, attn_bx, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.qkv, err) &&
                                    p.push_ptr(addrs.qkv + static_cast<uint64_t>(d) * 4u, err) &&
                                    p.push_ptr(addrs.qkv + static_cast<uint64_t>(2 * d) * 4u, err) &&
                                    p.push_ptr(addrs.attn, err) &&
                                    p.push_ptr(va_offs, err) &&
                                    p.push_ptr(va_bseq, err) &&
                                    p.push_ptr(va_bqoff, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(cfg.n_heads, err) &&
                                    p.template push<int32_t>(cfg.head_dim, err) &&
                                    p.template push<int32_t>(3 * d, err) &&
                                    p.template push<int32_t>(swa_half, err);
                           })) return false;
        if (!gemm(addrs.attn, dly.o_w, 0ull, addrs.tmp, d, d, lw.attn_o_w, nullptr)) {
          return false;
        }
        if (!launcher.push_dispatch(err, launcher.k_add, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.h, err) &&
                                    p.push_ptr(addrs.tmp, err) &&
                                    p.push_ptr(addrs.h, err) &&
                                    p.template push<int32_t>(sd, err);
                           })) return false;
        if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.h, err) &&
                                    p.push_ptr(0ull, err) &&
                                    p.push_ptr(dly.ffn_norm_w, err) &&
                                    p.push_ptr(0ull, err) &&
                                    p.push_ptr(addrs.norm, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(d, err) &&
                                    p.template push<float>(cfg.norm_eps, err) &&
                                    p.template push<int32_t>(is_f16(lw.ffn_norm_w), err) &&
                                    p.template push<int32_t>(0, err);
                           })) return false;
        if (!gemm(addrs.norm, dly.ffn_up_w, 0ull, addrs.ffn_up,
                  d, 2 * ff, lw.ffn_up_w, nullptr)) return false;
        if (!launcher.push_dispatch(err, launcher.k_geglu, static_cast<uint32_t>((ff + 255) / 256),
                           static_cast<uint32_t>(total_tokens), 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.ffn_up, err) &&
                                    p.push_ptr(addrs.ffn_act, err) &&
                                    p.template push<int32_t>(total_tokens, err) &&
                                    p.template push<int32_t>(ff, err) &&
                                    p.template push<int32_t>(tanh_flag, err);
                           })) return false;
        if (!gemm(addrs.ffn_act, dly.ffn_down_w, 0ull, addrs.tmp,
                  ff, d, lw.ffn_down_w, nullptr)) return false;
        if (!launcher.push_dispatch(err, launcher.k_add, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.h, err) &&
                                    p.push_ptr(addrs.tmp, err) &&
                                    p.push_ptr(addrs.h, err) &&
                                    p.template push<int32_t>(sd, err);
                           })) return false;
      }
      if (stop_stage == l + 1) {
        if (probe_va) *probe_va = addrs.h;
        return launcher.submit(err);
      }
    }

    uint64_t final_h_va = addrs.h;
    if (addrs.out_norm_w != 0ull) {
      if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(addrs.h, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(addrs.out_norm_w, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(addrs.tmp, err) &&
                                  p.template push<int32_t>(total_tokens, err) &&
                                  p.template push<int32_t>(d, err) &&
                                  p.template push<float>(cfg.norm_eps, err) &&
                                  p.template push<int32_t>(is_f16(model_.output_norm_w), err) &&
                                  p.template push<int32_t>(0, err);
                         })) return false;
      final_h_va = addrs.tmp;
    }
    if (stop_stage == cfg.n_layers + 1) {
      if (probe_va) *probe_va = final_h_va;
      return launcher.submit(err);
    }

    // 3. Pooling / MLM / Rank head — 100% inside the same AQL burst.
    if (cfg.pooling == EncoderPoolingKind::SpladeMlm) {
      if (!gemm(final_h_va, addrs.cls_w, addrs.cls_b, addrs.norm,
                d, d, model_.cls_w, model_.cls_b)) return false;
      if (!launcher.push_dispatch(err, launcher.k_gelu, static_cast<uint32_t>((sd + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(addrs.norm, err) &&
                                  p.template push<int32_t>(sd, err) &&
                                  p.template push<int32_t>(0, err);  // exact gelu_erf
                         })) return false;
      if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(addrs.norm, err) &&
                                  p.push_ptr(0ull, err) &&
                                  p.push_ptr(addrs.cls_norm_w, err) &&
                                  p.push_ptr(addrs.cls_norm_b, err) &&
                                  p.push_ptr(addrs.h, err) &&
                                  p.template push<int32_t>(total_tokens, err) &&
                                  p.template push<int32_t>(d, err) &&
                                  p.template push<float>(cfg.norm_eps, err) &&
                                  p.template push<int32_t>(is_f16(model_.cls_norm_w), err) &&
                                  p.template push<int32_t>(is_f16(model_.cls_norm_b), err);
                         })) return false;
      if (!launcher.push_dispatch(err, launcher.k_splade, static_cast<uint32_t>((cfg.vocab_size + 7) / 8),
                         static_cast<uint32_t>(batch_b), 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(addrs.h, err) &&
                                  p.push_ptr(addrs.tok_embd, err) &&
                                  p.push_ptr(addrs.out_b, err) &&
                                  p.push_ptr(addrs.out, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.template push<int32_t>(total_tokens, err) &&
                                  p.template push<int32_t>(d, err) &&
                                  p.template push<int32_t>(cfg.vocab_size, err) &&
                                  p.template push<int32_t>(is_f32(model_.token_embd), err) &&
                                  p.template push<int32_t>(is_f16(model_.output_b), err);
                         })) return false;
    } else if (cfg.pooling == EncoderPoolingKind::RankMeanGelu) {
      // Pool [total_tokens, d] -> [batch_b, d] into buf_norm_, then run the full
      // classification head (cls_w -> gelu -> cls_norm -> cls_out) on GPU in the
      // same burst with zero host round-trip!
      const uint64_t pool_dst = addrs.norm;
      if (!launcher.push_dispatch(err, launcher.k_pool, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(final_h_va, err) &&
                                  p.push_ptr(pool_dst, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.template push<int32_t>(total_tokens, err) &&
                                  p.template push<int32_t>(d, err) &&
                                  p.template push<int32_t>(1, err) &&  // mean pool
                                  p.template push<int32_t>(0, err);
                         })) return false;
      uint64_t head_in_va = pool_dst;
      if (addrs.cls_w != 0ull) {
        if (!gemm_m(pool_dst, addrs.cls_w, addrs.cls_b, addrs.attn,
                    batch_b, d, d, model_.cls_w, model_.cls_b)) return false;
        if (!launcher.push_dispatch(err, launcher.k_gelu, static_cast<uint32_t>((batch_b * d + 255) / 256),
                           1u, 1u, 256u, 1u, 1u,
                           [&](auto& p) {
                             return p.push_ptr(addrs.attn, err) &&
                                    p.template push<int32_t>(batch_b * d, err) &&
                                    p.template push<int32_t>(tanh_flag, err);
                           })) return false;
        if (addrs.cls_norm_w != 0ull) {
          if (!launcher.push_dispatch(err, launcher.k_ln, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                             [&](auto& p) {
                               return p.push_ptr(addrs.attn, err) &&
                                      p.push_ptr(0ull, err) &&
                                      p.push_ptr(addrs.cls_norm_w, err) &&
                                      p.push_ptr(addrs.cls_norm_b, err) &&
                                      p.push_ptr(addrs.h, err) &&
                                      p.template push<int32_t>(batch_b, err) &&
                                      p.template push<int32_t>(d, err) &&
                                      p.template push<float>(cfg.norm_eps, err) &&
                                      p.template push<int32_t>(is_f16(model_.cls_norm_w), err) &&
                                      p.template push<int32_t>(is_f16(model_.cls_norm_b), err);
                             })) return false;
          head_in_va = addrs.h;
        } else {
          head_in_va = addrs.attn;
        }
      }
      if (!gemm_m(head_in_va, addrs.cls_out_w, addrs.cls_out_b, addrs.out,
                  batch_b, d, cfg.n_cls_out, model_.cls_out_w, model_.cls_out_b)) return false;
    } else {
      const int32_t mode = (cfg.pooling == EncoderPoolingKind::Cls) ? 0 : 1;
      const int32_t l2 = do_l2_norm() ? 1 : 0;
      if (!launcher.push_dispatch(err, launcher.k_pool, static_cast<uint32_t>(batch_b), 1u, 1u, 256u, 1u, 1u,
                         [&](auto& p) {
                           return p.push_ptr(final_h_va, err) &&
                                  p.push_ptr(addrs.out, err) &&
                                  p.push_ptr(va_offs, err) &&
                                  p.template push<int32_t>(total_tokens, err) &&
                                  p.template push<int32_t>(d, err) &&
                                  p.template push<int32_t>(mode, err) &&
                                  p.template push<int32_t>(l2, err);
                         })) return false;
    }

    return launcher.submit(err);
  }

#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  // Catalyst-AQL launcher: packs each dispatch into the kernarg slab and
  // submits the whole burst as one doorbell. Kernel selection keeps the
  // live-verified AMD rule (rows + columns), because live numbers stand on it.
  struct AqlLauncher {
    EncoderEngine& eng;
    size_t ka_slot = 0;
    const catalyst::AqlKernelInfo* k_embed = nullptr;
    const catalyst::AqlKernelInfo* k_ln = nullptr;
    const catalyst::AqlKernelInfo* k_add = nullptr;
    const catalyst::AqlKernelInfo* k_gemm = nullptr;
    const catalyst::AqlKernelInfo* k_gemm_wmma = nullptr;
    const catalyst::AqlKernelInfo* k_gemm_wmma_64x128 = nullptr;
    const catalyst::AqlKernelInfo* k_rope = nullptr;
    const catalyst::AqlKernelInfo* k_attn = nullptr;
    const catalyst::AqlKernelInfo* k_attn_wmma = nullptr;
    const catalyst::AqlKernelInfo* k_gelu = nullptr;
    const catalyst::AqlKernelInfo* k_geglu = nullptr;
    const catalyst::AqlKernelInfo* k_pool = nullptr;
    const catalyst::AqlKernelInfo* k_splade = nullptr;

    // One launcher serves every burst of a request: each burst starts with an
    // empty packet list and the first argument slot.
    void begin_burst() {
      eng.pkts_scratch_.clear();
      ka_slot = 0;
    }

    explicit AqlLauncher(EncoderEngine& e) : eng(e) {
      k_embed = eng.k_embed_;
      k_ln = eng.k_ln_;
      k_add = eng.k_add_;
      k_gemm = eng.k_gemm_;
      k_gemm_wmma = eng.k_gemm_wmma_;
      k_gemm_wmma_64x128 = eng.k_gemm_wmma_64x128_;
      k_rope = eng.k_rope_;
      k_attn = eng.k_attn_;
      k_attn_wmma = eng.k_attn_wmma_;
      k_gelu = eng.k_gelu_;
      k_geglu = eng.k_geglu_;
      k_pool = eng.k_pool_;
      k_splade = eng.k_splade_;
    }

    // AMD rule, unchanged: rows and columns both matter.
    [[nodiscard]] const catalyst::AqlKernelInfo* pick_gemm(int32_t m_rows,
                                                            int32_t /*k*/,
                                                            int32_t n) const {
      if (m_rows >= 48 && n >= 256 && k_gemm_wmma_64x128) return k_gemm_wmma_64x128;
      if (m_rows >= 12 && k_gemm_wmma) return k_gemm_wmma;
      return k_gemm;
    }

    [[nodiscard]] bool attn_use_wmma(int32_t head_dim, int32_t seq_len) const {
      return head_dim == 64 && seq_len >= 16 && k_attn_wmma != nullptr;
    }

    template <typename Fill>
    bool push_dispatch(std::string& err, const catalyst::AqlKernelInfo* k,
                       uint32_t gx, uint32_t gy, uint32_t gz, uint16_t bx,
                       uint16_t by, uint16_t bz, Fill&& fill_fn) {
      if (!k) { err = "missing kernel in hsaco"; return false; }
      if (ka_slot >= eng.max_kernarg_slots_) {
        err = "kernarg slab exhausted";
        return false;
      }
      const size_t off = ka_slot * kKernargStride;
      catalyst::KernargPacker packer(
          *k, {static_cast<uint8_t*>(eng.buf_kernarg_.cpu_ptr) + off,
               kKernargStride});
      if (!fill_fn(packer)) return false;
      if (!packer.finalize(gx, gy, gz, bx, by, bz, err,
                           eng.kfd_->hidden_kernarg_context())) {
        return false;
      }
      catalyst::AqlKernelDispatchPacket pkt{};
      if (!eng.kfd_->make_dispatch_packet(
              eng.hsaco_, *k, eng.buf_kernarg_.va + off, gx, gy, gz, bx, by, bz,
              pkt, err)) {
        return false;
      }
      eng.pkts_scratch_.push_back(pkt);
      ++ka_slot;
      return true;
    }

    bool submit(std::string& err) {
      return eng.kfd_->submit_raw_burst(eng.pkts_scratch_, true, err);
    }
  };

  [[nodiscard]] bool submit_packed_aql_burst_locked(
      AqlLauncher& launcher, int32_t batch_b, int32_t total_tokens,
      uint32_t n_attn_blocks, bool packed, bool use_wmma_attn, std::string& err,
      int32_t stop_stage = -1, uint64_t* probe_va = nullptr) {
    launcher.begin_burst();
    ForwardAddrs a = aql_addrs_;
    a.ids = buf_ids_.va;
    a.pos = buf_pos_.va;
    a.seq_offs = buf_seq_offs_.va;
    a.blk_seq = buf_attn_blk_seq_.va;
    a.blk_qoff = buf_attn_blk_qoff_.va;
    a.h = buf_h_.va;
    a.tmp = buf_tmp_.va;
    a.norm = buf_norm_.va;
    a.qkv = buf_qkv_.va;
    a.q = buf_q_.va;
    a.k = buf_k_.va;
    a.v = buf_v_.va;
    a.attn = buf_attn_.va;
    a.ffn_up = buf_ffn_up_.va;
    a.ffn_act = buf_ffn_act_.va;
    a.out = buf_out_.va;
    return run_forward_locked(launcher, a, dev_layers_, batch_b, total_tokens,
                              n_attn_blocks, packed, use_wmma_attn, err, stop_stage,
                              probe_va);
  }
#endif

  #if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  // Catalyst-CUDA launcher: launches each kernel immediately on the runtime
  // stream; submit() drains the stream before the output is read back.
  // Kernel selection depends only on what does not change with company:
  // head_dim for attention, n (columns) for the matrix kernels. A short text
  // alone and in a batch take the same route, so its numbers do not move.
  struct CudaLauncher {
    EncoderEngine& eng;
    const catalyst_cuda::CudaKernelInfo* k_embed = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_ln = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_add = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_gemm = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_gemm_wmma = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_gemm_wmma_64x128 = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_rope = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_attn = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_attn_wmma = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_gelu = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_geglu = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_pool = nullptr;
    const catalyst_cuda::CudaKernelInfo* k_splade = nullptr;

    explicit CudaLauncher(EncoderEngine& e) : eng(e) {
      k_embed = eng.k_cuda_embed_;
      k_ln = eng.k_cuda_ln_;
      k_add = eng.k_cuda_add_;
      k_gemm = eng.k_cuda_gemm_;
      k_gemm_wmma = eng.k_cuda_gemm_wmma_;
      k_gemm_wmma_64x128 = eng.k_cuda_gemm_wmma_64x128_;
      k_rope = eng.k_cuda_rope_;
      k_attn = eng.k_cuda_attn_;
      k_attn_wmma = eng.k_cuda_attn_wmma_;
      k_gelu = eng.k_cuda_gelu_;
      k_geglu = eng.k_cuda_geglu_;
      k_pool = eng.k_cuda_pool_;
      k_splade = eng.k_cuda_splade_;
    }

    // CUDA rule: columns only (tile widths), never the row count.
    [[nodiscard]] const catalyst_cuda::CudaKernelInfo* pick_gemm(
        int32_t /*m_rows*/, int32_t /*k*/, int32_t n) const {
      if (n >= 256 && k_gemm_wmma_64x128) return k_gemm_wmma_64x128;
      if (n >= 64 && k_gemm_wmma) return k_gemm_wmma;
      return k_gemm;
    }

    [[nodiscard]] bool attn_use_wmma(int32_t head_dim, int32_t /*seq_len*/) const {
      return head_dim == 64 && k_attn_wmma != nullptr;
    }

    template <typename Fill>
    bool push_dispatch(std::string& err, const catalyst_cuda::CudaKernelInfo* k,
                       uint32_t gx, uint32_t gy, uint32_t gz, uint16_t bx,
                       uint16_t by, uint16_t bz, Fill&& fill_fn) {
      if (!k) { err = "missing kernel in cubin"; return false; }
      // The context must be current on the launching thread: a shared
      // runtime serves several engines from several threads, and cuLaunchKernel
      // runs against the calling thread's current context.
      if (!eng.cuda_rt_->ensure_context()) {
        err = "Catalyst-CUDA: failed to make context current";
        return false;
      }
      CudaArgPacker packer;
      if (!fill_fn(packer)) return false;
      std::vector<void*> arg_ptrs = packer.arg_ptrs();
      return eng.cuda_rt_->launch_raw(*k, gx, gy, gz, bx, by, bz,
                                      arg_ptrs.data(), err);
    }

    bool submit(std::string& err) { return eng.cuda_rt_->synchronize(err); }
  };

  [[nodiscard]] bool submit_packed_cuda_burst_locked(
      CudaLauncher& launcher, int32_t batch_b, int32_t total_tokens,
      uint32_t n_attn_blocks, bool packed, bool use_wmma_attn, std::string& err,
      int32_t stop_stage = -1, uint64_t* probe_va = nullptr) {
    return run_forward_locked(launcher, cuda_addrs_, dev_layers_, batch_b,
                              total_tokens, n_attn_blocks, packed, use_wmma_attn,
                              err, stop_stage, probe_va);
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
  #endif
  // ---- Shared init helpers ---------------------------------------------------
  // One visitor over the model's weights, in one fixed order, used by both
  // GPU backends. `slot` names the destination field (a ForwardAddrs field or
  // a DevLayerVas field); `layer` is -1 for global weights.
  enum class WeightSlot : uint8_t {
    TokEmbd, PosEmbd, TypeEmbd, TokNormW, TokNormB, OutNormW,
    ClsW, ClsB, ClsNormW, ClsNormB, ClsOutW, ClsOutB, OutB,
    LayerAttnNormW, LayerQkvW, LayerQW, LayerQB, LayerKW, LayerKB,
    LayerVW, LayerVB, LayerOW, LayerOB, LayerAttnOutNormW, LayerAttnOutNormB,
    LayerFfnNormW, LayerFfnUpW, LayerFfnUpB, LayerFfnDownW, LayerFfnDownB,
    LayerOutNormW, LayerOutNormB
  };

  template <typename F>
  void visit_weights(F&& f) const {
    f(model_.token_embd, WeightSlot::TokEmbd, -1);
    f(model_.position_embd, WeightSlot::PosEmbd, -1);
    f(model_.token_types, WeightSlot::TypeEmbd, -1);
    f(model_.token_embd_norm_w, WeightSlot::TokNormW, -1);
    f(model_.token_embd_norm_b, WeightSlot::TokNormB, -1);
    f(model_.output_norm_w, WeightSlot::OutNormW, -1);
    f(model_.cls_w, WeightSlot::ClsW, -1);
    f(model_.cls_b, WeightSlot::ClsB, -1);
    f(model_.cls_norm_w, WeightSlot::ClsNormW, -1);
    f(model_.cls_norm_b, WeightSlot::ClsNormB, -1);
    f(model_.cls_out_w, WeightSlot::ClsOutW, -1);
    f(model_.cls_out_b, WeightSlot::ClsOutB, -1);
    f(model_.output_b, WeightSlot::OutB, -1);
    for (int32_t l = 0; l < static_cast<int32_t>(model_.layers.size()); ++l) {
      const auto& lw = model_.layers[l];
      f(lw.attn_norm_w, WeightSlot::LayerAttnNormW, l);
      f(lw.attn_qkv_w, WeightSlot::LayerQkvW, l);
      f(lw.attn_q_w, WeightSlot::LayerQW, l);
      f(lw.attn_q_b, WeightSlot::LayerQB, l);
      f(lw.attn_k_w, WeightSlot::LayerKW, l);
      f(lw.attn_k_b, WeightSlot::LayerKB, l);
      f(lw.attn_v_w, WeightSlot::LayerVW, l);
      f(lw.attn_v_b, WeightSlot::LayerVB, l);
      f(lw.attn_o_w, WeightSlot::LayerOW, l);
      f(lw.attn_o_b, WeightSlot::LayerOB, l);
      f(lw.attn_out_norm_w, WeightSlot::LayerAttnOutNormW, l);
      f(lw.attn_out_norm_b, WeightSlot::LayerAttnOutNormB, l);
      f(lw.ffn_norm_w, WeightSlot::LayerFfnNormW, l);
      f(lw.ffn_up_w, WeightSlot::LayerFfnUpW, l);
      f(lw.ffn_up_b, WeightSlot::LayerFfnUpB, l);
      f(lw.ffn_down_w, WeightSlot::LayerFfnDownW, l);
      f(lw.ffn_down_b, WeightSlot::LayerFfnDownB, l);
      f(lw.layer_out_norm_w, WeightSlot::LayerOutNormW, l);
      f(lw.layer_out_norm_b, WeightSlot::LayerOutNormB, l);
    }
  }

  [[nodiscard]] uint64_t& slot_ref(ForwardAddrs& addrs, WeightSlot slot, int32_t layer) {
    switch (slot) {
      case WeightSlot::TokEmbd: return addrs.tok_embd;
      case WeightSlot::PosEmbd: return addrs.pos_embd;
      case WeightSlot::TypeEmbd: return addrs.type_embd;
      case WeightSlot::TokNormW: return addrs.tok_norm_w;
      case WeightSlot::TokNormB: return addrs.tok_norm_b;
      case WeightSlot::OutNormW: return addrs.out_norm_w;
      case WeightSlot::ClsW: return addrs.cls_w;
      case WeightSlot::ClsB: return addrs.cls_b;
      case WeightSlot::ClsNormW: return addrs.cls_norm_w;
      case WeightSlot::ClsNormB: return addrs.cls_norm_b;
      case WeightSlot::ClsOutW: return addrs.cls_out_w;
      case WeightSlot::ClsOutB: return addrs.cls_out_b;
      case WeightSlot::OutB: return addrs.out_b;
      case WeightSlot::LayerAttnNormW: return dev_layers_[layer].attn_norm_w;
      case WeightSlot::LayerQkvW: return dev_layers_[layer].qkv_w;
      case WeightSlot::LayerQW: return dev_layers_[layer].q_w;
      case WeightSlot::LayerQB: return dev_layers_[layer].q_b;
      case WeightSlot::LayerKW: return dev_layers_[layer].k_w;
      case WeightSlot::LayerKB: return dev_layers_[layer].k_b;
      case WeightSlot::LayerVW: return dev_layers_[layer].v_w;
      case WeightSlot::LayerVB: return dev_layers_[layer].v_b;
      case WeightSlot::LayerOW: return dev_layers_[layer].o_w;
      case WeightSlot::LayerOB: return dev_layers_[layer].o_b;
      case WeightSlot::LayerAttnOutNormW: return dev_layers_[layer].attn_out_norm_w;
      case WeightSlot::LayerAttnOutNormB: return dev_layers_[layer].attn_out_norm_b;
      case WeightSlot::LayerFfnNormW: return dev_layers_[layer].ffn_norm_w;
      case WeightSlot::LayerFfnUpW: return dev_layers_[layer].ffn_up_w;
      case WeightSlot::LayerFfnUpB: return dev_layers_[layer].ffn_up_b;
      case WeightSlot::LayerFfnDownW: return dev_layers_[layer].ffn_down_w;
      case WeightSlot::LayerFfnDownB: return dev_layers_[layer].ffn_down_b;
      case WeightSlot::LayerOutNormW: return dev_layers_[layer].layer_out_norm_w;
      case WeightSlot::LayerOutNormB: return dev_layers_[layer].layer_out_norm_b;
    }
    return addrs.tok_embd;
  }

  enum class BufKind : uint8_t {
    Ids, Pos, SeqOffs, BlkSeq, BlkQoff, H, Tmp, Norm, Attn, FfnAct, Out,
    Q, K, V, Qkv, FfnUp
  };

  struct BufSpec {
    BufKind kind;
    size_t bytes;
    bool host_staging;  // CUDA also keeps a pinned host copy
  };

  // One table of activation buffer sizes, in one order, used by both backends.
  // The AQL side ends with the same sizes and order as before.
  [[nodiscard]] static std::vector<BufSpec> gpu_buffer_specs(
      int32_t max_batch_tokens, int32_t max_out_batch, uint32_t max_attn_blocks,
      int32_t hidden, int32_t ffn_dim, int32_t out_dim, bool is_bert) {
    const size_t mt = static_cast<size_t>(max_batch_tokens);
    const size_t d = static_cast<size_t>(hidden);
    const size_t ff = static_cast<size_t>(ffn_dim);
    const size_t out_floats = static_cast<size_t>(max_out_batch) *
                              static_cast<size_t>(std::max(hidden, out_dim));
    std::vector<BufSpec> v;
    v.push_back({BufKind::Ids, mt * sizeof(int32_t), true});
    v.push_back({BufKind::Pos, mt * sizeof(int32_t), true});
    v.push_back({BufKind::SeqOffs, (static_cast<size_t>(max_out_batch) + 1u) * sizeof(int32_t), true});
    v.push_back({BufKind::BlkSeq, static_cast<size_t>(max_attn_blocks) * sizeof(int32_t), true});
    v.push_back({BufKind::BlkQoff, static_cast<size_t>(max_attn_blocks) * sizeof(int32_t), true});
    v.push_back({BufKind::H, mt * d * sizeof(float), false});
    v.push_back({BufKind::Tmp, mt * d * sizeof(float), false});
    v.push_back({BufKind::Norm, mt * d * sizeof(float), false});
    v.push_back({BufKind::Attn, mt * d * sizeof(float), false});
    v.push_back({BufKind::FfnAct, mt * ff * sizeof(float), false});
    v.push_back({BufKind::Out, out_floats * sizeof(float), true});
    if (is_bert) {
      v.push_back({BufKind::Q, mt * d * sizeof(float), false});
      v.push_back({BufKind::K, mt * d * sizeof(float), false});
      v.push_back({BufKind::V, mt * d * sizeof(float), false});
    } else {
      v.push_back({BufKind::Qkv, mt * 3u * d * sizeof(float), false});
      v.push_back({BufKind::FfnUp, mt * 2u * ff * sizeof(float), false});
    }
    return v;
  }

  void compute_batch_caps() {
    max_batch_tokens_ = std::max<int32_t>(max_seq_, std::min<int32_t>(8192, std::max<int32_t>(max_seq_, 2048)));
    if (model_.cfg.n_ctx >= 512) max_batch_tokens_ = std::max<int32_t>(max_seq_, 8192);
    max_out_batch_ = (model_.cfg.pooling == EncoderPoolingKind::SpladeMlm) ? 32 : 256;
    max_attn_blocks_ = static_cast<uint32_t>(max_batch_tokens_ + max_out_batch_);
  }

  // After a piece of a file-backed tensor is on the card, give its whole
  // pages back: madvise DONTNEED on pages fully inside the piece (never a
  // page a neighbour still needs) and posix_fadvise DONTNEED on the file
  // (Linux). The CPU reference still works afterwards: the pages fault in
  // again on demand.
  void release_uploaded_pages(const GgufTensorView* t, size_t piece_off, size_t piece_len, int fd) {
#if defined(__linux__) || defined(__APPLE__)
    const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    if (page > 0) {
      const auto [first, count] = whole_pages_inside(t->abs_offset + piece_off, piece_len, page);
      if (count > 0) {
        ::madvise(const_cast<uint8_t*>(t->data) + (first - t->abs_offset),
                  count * page, MADV_DONTNEED);
      }
    }
#endif
#if defined(__linux__)
    if (fd >= 0) {
      ::posix_fadvise(fd, static_cast<off_t>(t->abs_offset + piece_off),
                      static_cast<off_t>(piece_len), POSIX_FADV_DONTNEED);
    }
#endif
    (void)fd;
  }


  #if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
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

    // Pack all model weights into one contiguous 256B-aligned UMA slab,
    // visiting the weights in the one shared order.
    size_t total_w = 0;
    visit_weights([&](const GgufTensorView* t, WeightSlot, int32_t) {
      if (t) total_w += (t->n_bytes + 255u) & ~size_t(255u);
    });

    auto alloc_uma = [&](size_t bytes, catalyst::KfdBuffer& bo) -> bool {
      const size_t sz = std::max<size_t>(4096u, (bytes + 4095u) & ~size_t(4095u));
      if (!kfd_->alloc_coherent_uma(sz, 4096u, bo, err)) return false;
      owned_bos_.push_back(bo);
      return true;
    };

    if (!alloc_uma(total_w, buf_weights_)) { shutdown(); return false; }
    size_t cursor = 0;
    dev_layers_.resize(model_.layers.size());
    visit_weights([&](const GgufTensorView* t, WeightSlot slot, int32_t l) {
      if (!t) return;
      std::memcpy(buf_weights_.cpu_bytes() + cursor, t->data, t->n_bytes);
      slot_ref(aql_addrs_, slot, l) = buf_weights_.va + cursor;
      cursor += (t->n_bytes + 255u) & ~size_t(255u);
    });

    compute_batch_caps();
    const int32_t out_dim = model_.cfg.output_dim();
    const bool is_bert = (model_.cfg.arch == EncoderArchKind::Bert);
    max_kernarg_slots_ = static_cast<size_t>(model_.cfg.n_layers) * 12u + 48u;
    pkts_scratch_.reserve(max_kernarg_slots_);

    const auto specs = gpu_buffer_specs(max_batch_tokens_, max_out_batch_, max_attn_blocks_,
                                        model_.cfg.hidden, model_.cfg.ffn_dim, out_dim, is_bert);
    for (const auto& spec : specs) {
      catalyst::KfdBuffer* dst = nullptr;
      switch (spec.kind) {
        case BufKind::Ids: dst = &buf_ids_; break;
        case BufKind::Pos: dst = &buf_pos_; break;
        case BufKind::SeqOffs: dst = &buf_seq_offs_; break;
        case BufKind::BlkSeq: dst = &buf_attn_blk_seq_; break;
        case BufKind::BlkQoff: dst = &buf_attn_blk_qoff_; break;
        case BufKind::H: dst = &buf_h_; break;
        case BufKind::Tmp: dst = &buf_tmp_; break;
        case BufKind::Norm: dst = &buf_norm_; break;
        case BufKind::Attn: dst = &buf_attn_; break;
        case BufKind::FfnAct: dst = &buf_ffn_act_; break;
        case BufKind::Out: dst = &buf_out_; break;
        case BufKind::Q: dst = &buf_q_; break;
        case BufKind::K: dst = &buf_k_; break;
        case BufKind::V: dst = &buf_v_; break;
        case BufKind::Qkv: dst = &buf_qkv_; break;
        case BufKind::FfnUp: dst = &buf_ffn_up_; break;
      }
      if (!dst || !alloc_uma(spec.bytes, *dst)) { shutdown(); return false; }
      // The kernarg slab stays allocated right after Out, as before.
      if (spec.kind == BufKind::Out) {
        if (!alloc_uma(max_kernarg_slots_ * kKernargStride, buf_kernarg_)) {
          shutdown();
          return false;
        }
      }
    }
    return true;
  }
#endif

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  bool init_cuda(std::string& err, const SharedCuda& shared) {
    if (opts_.cubin_path.empty()) {
      err = "--cubin <encoder_sm86.cubin> required for Catalyst-CUDA";
      return false;
    }
    if (model_.cfg.head_dim > 128) {
      err = "Catalyst-CUDA encoder attention requires head_dim <= 128, got " +
            std::to_string(model_.cfg.head_dim);
      return false;
    }
    if (shared.rt) {
      // Share the owner's runtime (and optionally its loaded cubin); this
      // engine owns only its own buffers.
      cuda_rt_ = shared.rt;
      cuda_shared_rt_ = true;
      if (shared.cubin) {
        cubin_ = *shared.cubin;
        cuda_shared_cubin_ = true;
      } else if (!cuda_rt_->load_cubin_file(opts_.cubin_path, cubin_, err)) {
        return false;
      }
    } else {
      cuda_rt_ = std::make_shared<catalyst_cuda::CudaRuntime>();
      if (!cuda_rt_->init(opts_.device_ordinal, err,
                          cuda_selector(opts_.device_ordinal, opts_.cuda_device_spec))) {
        cuda_rt_.reset();
        return false;
      }
      if (!cuda_rt_->load_cubin_file(opts_.cubin_path, cubin_, err)) {
        cuda_rt_->shutdown();
        cuda_rt_.reset();
        return false;
      }
    }
    cuda_ready_ = true;

    auto find_kernel = [&](const char* name) -> const catalyst_cuda::CudaKernelInfo* {
      for (const auto& k : cubin_.kernels) {
        if (k.name == name) return &k;
      }
      return nullptr;
    };
    k_cuda_embed_ = find_kernel("enc_embed_gather_f16_f32");
    k_cuda_ln_ = find_kernel("enc_layernorm_f32");
    k_cuda_add_ = find_kernel("enc_residual_add_f32");
    k_cuda_gemm_ = find_kernel("enc_gemm_f16_f32");
    k_cuda_gemm_wmma_ = find_kernel("enc_gemm_f16_f32_wmma");
    k_cuda_gemm_wmma_64x128_ = find_kernel("enc_gemm_f16_f32_wmma_64x128");
    k_cuda_rope_ = find_kernel("enc_rope_neox_qkv_f32");
    k_cuda_attn_ = find_kernel("enc_bidir_attn_f32");
    k_cuda_attn_wmma_ = find_kernel("enc_bidir_attn_f32_wmma");
    k_cuda_gelu_ = find_kernel("enc_gelu_f32");
    k_cuda_geglu_ = find_kernel("enc_geglu_f32");
    k_cuda_pool_ = find_kernel("enc_pool_f32");
    k_cuda_splade_ = find_kernel("enc_splade_pool_f32");
    if (!k_cuda_embed_ || !k_cuda_ln_ || !k_cuda_add_ || !k_cuda_gemm_ ||
        !k_cuda_gemm_wmma_ || !k_cuda_rope_ || !k_cuda_attn_ || !k_cuda_gelu_ ||
        !k_cuda_geglu_ || !k_cuda_pool_ || !k_cuda_splade_) {
      err = "encoder_sm86.cubin missing one or more required kernels";
      shutdown();
      return false;
    }

    // Pack all model weights into one contiguous 256B-aligned device slab,
    // visiting the weights in the one shared order, uploaded in pieces of at
    // most 32 MiB so a file-backed model does not hold its pages hostage.
    size_t total_w = 0;
    visit_weights([&](const GgufTensorView* t, WeightSlot, int32_t) {
      if (t) total_w += (t->n_bytes + 255u) & ~size_t(255u);
    });

    auto alloc_dev = [&](size_t bytes, catalyst_cuda::CudaDeviceBuffer& bo) -> bool {
      if (!cuda_rt_->alloc_device(bytes, bo, err)) return false;
      owned_cuda_dev_.push_back(bo);
      return true;
    };
    auto alloc_host = [&](size_t bytes, catalyst_cuda::CudaHostBuffer& bo) -> bool {
      if (!cuda_rt_->alloc_host_pinned(bytes, bo, err)) return false;
      owned_cuda_host_.push_back(bo);
      return true;
    };

    if (!alloc_dev(total_w, buf_weights_)) { shutdown(); return false; }
    size_t cursor = 0;
    dev_layers_.resize(model_.layers.size());
    bool ok = true;
    int fd = -1;
    if (model_from_file_) {
#if defined(__linux__)
      fd = ::open(model_path_.c_str(), O_RDONLY | O_CLOEXEC);
#endif
    }
    visit_weights([&](const GgufTensorView* t, WeightSlot slot, int32_t l) {
      if (!t) return;
      const uint64_t base_va = buf_weights_.dptr + cursor;
      for (const auto& [off, len] : upload_pieces(t->n_bytes, kUploadPieceBytes)) {
        if (!cuda_rt_->copy_h2d(
                static_cast<uint8_t*>(buf_weights_.dev_void_ptr()) + cursor + off,
                t->data + off, len, err)) {
          ok = false;
          break;
        }
        if (model_from_file_) release_uploaded_pages(t, off, len, fd);
      }
      slot_ref(cuda_addrs_, slot, l) = base_va;
      cursor += (t->n_bytes + 255u) & ~size_t(255u);
    });
    if (fd >= 0) ::close(fd);
    if (!ok) { shutdown(); return false; }

    compute_batch_caps();
    const int32_t out_dim = model_.cfg.output_dim();
    const bool is_bert = (model_.cfg.arch == EncoderArchKind::Bert);
    const auto specs = gpu_buffer_specs(max_batch_tokens_, max_out_batch_, max_attn_blocks_,
                                        model_.cfg.hidden, model_.cfg.ffn_dim, out_dim, is_bert);
    for (const auto& spec : specs) {
      catalyst_cuda::CudaDeviceBuffer* dst = nullptr;
      catalyst_cuda::CudaHostBuffer* host_dst = nullptr;
      switch (spec.kind) {
        case BufKind::Ids: dst = &buf_ids_; host_dst = &buf_ids_host_; break;
        case BufKind::Pos: dst = &buf_pos_; host_dst = &buf_pos_host_; break;
        case BufKind::SeqOffs: dst = &buf_seq_offs_; host_dst = &buf_seq_offs_host_; break;
        case BufKind::BlkSeq: dst = &buf_attn_blk_seq_; host_dst = &buf_attn_blk_seq_host_; break;
        case BufKind::BlkQoff: dst = &buf_attn_blk_qoff_; host_dst = &buf_attn_blk_qoff_host_; break;
        case BufKind::H: dst = &buf_h_; break;
        case BufKind::Tmp: dst = &buf_tmp_; break;
        case BufKind::Norm: dst = &buf_norm_; break;
        case BufKind::Attn: dst = &buf_attn_; break;
        case BufKind::FfnAct: dst = &buf_ffn_act_; break;
        case BufKind::Out: dst = &buf_out_; host_dst = &buf_out_host_; break;
        case BufKind::Q: dst = &buf_q_; break;
        case BufKind::K: dst = &buf_k_; break;
        case BufKind::V: dst = &buf_v_; break;
        case BufKind::Qkv: dst = &buf_qkv_; break;
        case BufKind::FfnUp: dst = &buf_ffn_up_; break;
      }
      if (!dst || !alloc_dev(spec.bytes, *dst)) { shutdown(); return false; }
      if (spec.host_staging) {
        if (!host_dst || !alloc_host(spec.bytes, *host_dst)) { shutdown(); return false; }
      }
    }

    cuda_addrs_.ids = buf_ids_.dptr;
    cuda_addrs_.pos = buf_pos_.dptr;
    cuda_addrs_.seq_offs = buf_seq_offs_.dptr;
    cuda_addrs_.blk_seq = buf_attn_blk_seq_.dptr;
    cuda_addrs_.blk_qoff = buf_attn_blk_qoff_.dptr;
    cuda_addrs_.h = buf_h_.dptr;
    cuda_addrs_.tmp = buf_tmp_.dptr;
    cuda_addrs_.norm = buf_norm_.dptr;
    cuda_addrs_.qkv = buf_qkv_.dptr;
    cuda_addrs_.q = buf_q_.dptr;
    cuda_addrs_.k = buf_k_.dptr;
    cuda_addrs_.v = buf_v_.dptr;
    cuda_addrs_.attn = buf_attn_.dptr;
    cuda_addrs_.ffn_up = buf_ffn_up_.dptr;
    cuda_addrs_.ffn_act = buf_ffn_act_.dptr;
    cuda_addrs_.out = buf_out_.dptr;
    return true;
  }
#endif

  #if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  std::unique_ptr<catalyst::KfdRuntime> kfd_;
  catalyst::HsacoModule hsaco_;
  bool aql_ready_ = false;
  std::mutex aql_mutex_;
  std::vector<catalyst::KfdBuffer> owned_bos_;
  std::vector<catalyst::AqlKernelDispatchPacket> pkts_scratch_;
  size_t max_kernarg_slots_ = 0;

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

#endif
  ForwardAddrs aql_addrs_{};
  int32_t max_batch_tokens_ = 0;
  int32_t max_out_batch_ = 0;
  uint32_t max_attn_blocks_ = 0;
  std::vector<DevLayerVas> dev_layers_;

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  std::shared_ptr<catalyst_cuda::CudaRuntime> cuda_rt_;
  catalyst_cuda::CudaModule cubin_;
  bool cuda_ready_ = false;
  bool cuda_shared_rt_ = false;
  bool cuda_shared_cubin_ = false;
  std::mutex cuda_mutex_;
  std::vector<catalyst_cuda::CudaDeviceBuffer> owned_cuda_dev_;
  std::vector<catalyst_cuda::CudaHostBuffer> owned_cuda_host_;
  ForwardAddrs cuda_addrs_{};

  const catalyst_cuda::CudaKernelInfo* k_cuda_embed_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_ln_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_add_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_gemm_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_gemm_wmma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_gemm_wmma_64x128_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_rope_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_attn_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_attn_wmma_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_gelu_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_geglu_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_pool_ = nullptr;
  const catalyst_cuda::CudaKernelInfo* k_cuda_splade_ = nullptr;

  catalyst_cuda::CudaDeviceBuffer buf_weights_{};
  catalyst_cuda::CudaDeviceBuffer buf_ids_{}, buf_pos_{}, buf_seq_offs_{};
  catalyst_cuda::CudaDeviceBuffer buf_attn_blk_seq_{}, buf_attn_blk_qoff_{};
  catalyst_cuda::CudaDeviceBuffer buf_h_{}, buf_tmp_{}, buf_norm_{};
  catalyst_cuda::CudaDeviceBuffer buf_qkv_{}, buf_q_{}, buf_k_{}, buf_v_{}, buf_attn_{};
  catalyst_cuda::CudaDeviceBuffer buf_ffn_up_{}, buf_ffn_act_{}, buf_out_{};
  catalyst_cuda::CudaHostBuffer buf_ids_host_{}, buf_pos_host_{}, buf_seq_offs_host_{};
  catalyst_cuda::CudaHostBuffer buf_attn_blk_seq_host_{}, buf_attn_blk_qoff_host_{};
  catalyst_cuda::CudaHostBuffer buf_out_host_{};
#endif

  EncoderEngineOptions opts_{};
  EncoderModel model_{};
  EncoderTokenizer tokenizer_{};
  int32_t max_seq_ = 512;
  bool loaded_ = false;
  bool using_aql_ = false;
  bool using_cuda_ = false;
  std::atomic<bool> device_failed_{false};
  bool model_from_file_ = false;
  std::string model_path_;
};

}  // namespace kps::keel::encoder
