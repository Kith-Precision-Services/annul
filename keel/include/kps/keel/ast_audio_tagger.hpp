// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Audio Event Tagger Sidecar (CED-tiny + AST).
// Supports:
//   - Apache-2.0 `mispeech/ced-tiny` (5.5M, 22 MB, 48.1 AudioSet mAP, 64-mel HTK STFT ->
//     AmplitudeToDB(120) -> BatchNorm2d -> 12L ViT H=192 3-head -> mean pool -> 527 classes)
//   - Legacy AST safetensors / Biweave Q8_0 GGUF checkpoints (128-mel Kaldi fbank ->
//     12L DeiT-B H=768 12-head -> cls/dist pool -> 527 classes)
// Flat AudioSet class labels from config.json only — zero PyTorch/ONNX/pickle.
//
// Pipeline:
//   1. WAV (PCM16 / IEEE F32) or raw pcm_f32 decode + Lanczos-3 resample to 16 kHz mono
//   2. Kaldi-compatible 128-bin log-mel filterbank (frame_length=25ms, frame_shift=10ms,
//      periodic=false Hann window, per-frame DC removal, preemphasis=0.97, 512-pt FFT power
//      spectrum, Kaldi mel scale triangularized in mel space, floor=FLT_EPSILON, zero-pad
//      to max_length=1024 before normalization (x - mean) / (2 * std))
//   3. Exact DeiT-B AST forward: Conv2d(1, H, k=16, stride=10) on [F, T], prepend cls &
//      distillation tokens, add position_embeddings, L pre-LN Transformer layers (exact
//      erf GELU, LayerNorm eps=1e-12), final layernorm, 0.5*(cls+dist) pool, classifier
//      layernorm + dense -> sigmoid probabilities
//   4. Single-clip and windowed multi-segment top-K formatting with silence handling and
//      untrusted delimiter sanitization

#pragma once

#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace kps::keel::ast {

struct AstConfig {
  bool is_ced{false};
  std::string model_name{"ast"};
  int32_t hidden_size{768};
  int32_t num_hidden_layers{12};
  int32_t num_attention_heads{12};
  int32_t intermediate_size{3072};
  float layer_norm_eps{1e-12f};
  float head_layer_norm_eps{1e-12f};
  int32_t patch_size{16};
  int32_t frequency_stride{10};
  int32_t time_stride{10};
  int32_t max_length{1024};
  int32_t num_mel_bins{128};
  int32_t sampling_rate{16000};
  int32_t n_fft{512};
  int32_t win_length{512};
  int32_t hop_length{160};
  float f_min{0.0f};
  float f_max{8000.0f};
  bool center{true};
  bool pad_last{true};
  int32_t max_time_patches{63};
  bool do_normalize{true};
  float norm_mean{-4.2677393f};
  float norm_std{4.5689974f};
  int32_t num_labels{0};
  std::vector<std::string> id2label;

  [[nodiscard]] int32_t head_dim() const noexcept {
    return (num_attention_heads > 0) ? (hidden_size / num_attention_heads) : 0;
  }
  [[nodiscard]] int32_t freq_out() const noexcept {
    return (num_mel_bins >= patch_size && frequency_stride > 0)
               ? ((num_mel_bins - patch_size) / frequency_stride + 1)
               : 0;
  }
  [[nodiscard]] int32_t time_out() const noexcept {
    return (max_length >= patch_size && time_stride > 0)
               ? ((max_length - patch_size) / time_stride + 1)
               : 0;
  }
  [[nodiscard]] int32_t num_patches() const noexcept { return freq_out() * time_out(); }
  [[nodiscard]] int32_t seq_len() const noexcept {
    return is_ced ? num_patches() : (num_patches() + 2);
  }
};

struct AstTagOptions {
  float prob_threshold{0.12f};
  size_t top_k{5u};
  float silence_rms_threshold{1e-4f};
  float segment_seconds{5.0f};
  float multi_segment_min_seconds{5.0f};
};

struct AstTagEntry {
  int32_t class_id{0};
  std::string label;
  float prob{0.0f};
};

struct AstSegmentTags {
  float start_sec{0.0f};
  float end_sec{0.0f};
  float rms{0.0f};
  std::vector<AstTagEntry> tags;
};

struct AstTagResult {
  float duration_sec{0.0f};
  float rms{0.0f};
  AstSegmentTags overall;
  std::vector<AstSegmentTags> segments;
  std::string formatted;
};

namespace detail {

[[nodiscard]] inline bool read_text_file(const std::filesystem::path& path,
                                         std::string& out,
                                         std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "cannot open '" + path.string() + "'";
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    err = "failed reading '" + path.string() + "'";
    return false;
  }
  out = oss.str();
  return true;
}

[[nodiscard]] inline bool parse_strict_nonneg_int(std::string_view s, int64_t& out) noexcept {
  if (s.empty()) return false;
  int64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    if (v > (std::numeric_limits<int64_t>::max() - 9) / 10) return false;
    v = v * 10 + static_cast<int64_t>(c - '0');
  }
  out = v;
  return true;
}

[[nodiscard]] inline std::string format_sec_label(float sec) {
  const float r = std::round(sec);
  if (std::fabs(sec - r) < 0.05f) {
    return std::to_string(static_cast<int64_t>(std::max(0.0f, r)));
  }
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(1) << std::max(0.0f, sec);
  return oss.str();
}

[[nodiscard]] inline double kaldi_mel(double hz) noexcept {
  return 1127.0 * std::log(1.0 + hz / 700.0);
}

[[nodiscard]] inline double htk_mel(double hz) noexcept {
  return 2595.0 * std::log10(1.0 + hz / 700.0);
}

[[nodiscard]] inline double inv_htk_mel(double mel) noexcept {
  return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

[[nodiscard]] inline size_t reflect_index(int64_t idx, size_t len) noexcept {
  if (len <= 1u) return 0u;
  const int64_t period = static_cast<int64_t>(2u * (len - 1u));
  int64_t m = idx % period;
  if (m < 0) m += period;
  if (m >= static_cast<int64_t>(len)) m = period - m;
  return static_cast<size_t>(m);
}

// Double-precision power-of-2 real FFT power spectrum [0..n_fft/2] matching
// numpy.fft.rfft float64 accuracy so log-mel floors match ASTFeatureExtractor.
inline void fft_r2c_power_f64(const double* x,
                              uint32_t n_fft,
                              std::vector<double>& re,
                              std::vector<double>& im,
                              std::vector<double>& power_out) {
  re.assign(n_fft, 0.0);
  im.assign(n_fft, 0.0);
  for (uint32_t i = 0; i < n_fft; ++i) re[i] = x[i];

  for (uint32_t i = 1u, j = 0u; i < n_fft; ++i) {
    uint32_t bit = n_fft >> 1u;
    while (j & bit) {
      j ^= bit;
      bit >>= 1u;
    }
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (uint32_t len = 2u; len <= n_fft; len <<= 1u) {
    const double step = -kTwoPi / static_cast<double>(len);
    const uint32_t half = len >> 1u;
    for (uint32_t i = 0u; i < n_fft; i += len) {
      for (uint32_t j = 0u; j < half; ++j) {
        const double ang = step * static_cast<double>(j);
        const double wr = std::cos(ang);
        const double wi = std::sin(ang);
        const double ur = re[i + j];
        const double ui = im[i + j];
        const double vr = re[i + j + half] * wr - im[i + j + half] * wi;
        const double vi = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = ur + vr;
        im[i + j] = ui + vi;
        re[i + j + half] = ur - vr;
        im[i + j + half] = ui - vi;
      }
    }
  }

  const uint32_t n_bins = n_fft / 2u + 1u;
  power_out.resize(n_bins);
  for (uint32_t k = 0u; k < n_bins; ++k) {
    power_out[k] = re[k] * re[k] + im[k] * im[k];
  }
}

inline void layer_norm_f32(const float* x,
                           size_t rows,
                           size_t dim,
                           const float* weight,
                           const float* bias,
                           float eps,
                           float* y) noexcept {
  for (size_t r = 0u; r < rows; ++r) {
    const float* xr = x + r * dim;
    float* yr = y + r * dim;
    double sum = 0.0;
    for (size_t d = 0u; d < dim; ++d) sum += static_cast<double>(xr[d]);
    const double mean = sum / static_cast<double>(dim);
    double var = 0.0;
    for (size_t d = 0u; d < dim; ++d) {
      const double diff = static_cast<double>(xr[d]) - mean;
      var += diff * diff;
    }
    const double inv_std = 1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps));
    for (size_t d = 0u; d < dim; ++d) {
      const double norm = (static_cast<double>(xr[d]) - mean) * inv_std;
      yr[d] = static_cast<float>(norm * static_cast<double>(weight[d]) + static_cast<double>(bias[d]));
    }
  }
}

inline void gelu_exact_inplace(float* x, size_t n) noexcept {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  for (size_t i = 0u; i < n; ++i) {
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
  }
}

inline void add_inplace(float* dst, const float* src, size_t n) noexcept {
  for (size_t i = 0u; i < n; ++i) dst[i] += src[i];
}

// Computes C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (all row-major F32).
inline void linear_nt_f32(const float* A,
                          size_t M,
                          size_t K,
                          const float* B,
                          size_t N,
                          const float* bias,
                          float* C) noexcept {
  if (M == 0u || N == 0u) return;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              1.0f, A, static_cast<int>(K), B, static_cast<int>(K),
              0.0f, C, static_cast<int>(N));
  if (bias) {
    for (size_t r = 0u; r < M; ++r) {
      float* cr = C + r * N;
      for (size_t c = 0u; c < N; ++c) cr[c] += bias[c];
    }
  }
#else
  kps::keel::gemma4::MmTensorView wv;
  wv.data = reinterpret_cast<const uint8_t*>(B);
  wv.n_bytes = N * K * sizeof(float);
  wv.format = kps::keel::VellumQuantFormat::F32;
  wv.ndim = 2u;
  wv.dims = {N, K, 1u, 1u};
  kps::keel::gemma4::mm_ops::linear_f32(wv, A, M, K, N, C, bias);
#endif
}

inline void softmax_rows_inplace(float* x, size_t rows, size_t cols) noexcept {
  for (size_t r = 0u; r < rows; ++r) {
    float* xr = x + r * cols;
    float mx = xr[0];
    for (size_t c = 1u; c < cols; ++c) {
      if (xr[c] > mx) mx = xr[c];
    }
    double sum = 0.0;
    for (size_t c = 0u; c < cols; ++c) {
      const float e = std::exp(xr[c] - mx);
      xr[c] = e;
      sum += static_cast<double>(e);
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (size_t c = 0u; c < cols; ++c) xr[c] *= inv;
  }
}

[[nodiscard]] inline float sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

[[nodiscard]] inline float compute_rms(std::span<const float> wave) noexcept {
  if (wave.empty()) return 0.0f;
  double ss = 0.0;
  for (float s : wave) ss += static_cast<double>(s) * static_cast<double>(s);
  return static_cast<float>(std::sqrt(ss / static_cast<double>(wave.size())));
}

[[nodiscard]] inline bool validate_config(const AstConfig& cfg, std::string& err) {
  if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0 || cfg.num_attention_heads <= 0 ||
      cfg.intermediate_size <= 0 || cfg.patch_size <= 0 || cfg.frequency_stride <= 0 ||
      cfg.time_stride <= 0 || cfg.max_length <= 0 || cfg.num_mel_bins <= 0 ||
      cfg.sampling_rate <= 0 || cfg.num_labels <= 0) {
    err = "AST config has non-positive dimension";
    return false;
  }
  if ((cfg.hidden_size % cfg.num_attention_heads) != 0) {
    err = "AST config hidden_size must be divisible by num_attention_heads";
    return false;
  }
  if (cfg.num_mel_bins < cfg.patch_size || cfg.max_length < cfg.patch_size) {
    err = "AST config patch_size exceeds spectrogram dimensions";
    return false;
  }
  if (cfg.norm_std <= 0.0f || !std::isfinite(cfg.norm_std) || !std::isfinite(cfg.norm_mean)) {
    err = "AST config normalization mean/std invalid";
    return false;
  }
  if (cfg.layer_norm_eps <= 0.0f || !std::isfinite(cfg.layer_norm_eps)) {
    err = "AST config layer_norm_eps invalid";
    return false;
  }
  if (cfg.id2label.size() != static_cast<size_t>(cfg.num_labels)) {
    err = "AST config id2label count mismatch";
    return false;
  }
  if (cfg.freq_out() <= 0 || cfg.time_out() <= 0 || cfg.num_patches() <= 0) {
    err = "AST config yields empty patch grid";
    return false;
  }
  return true;
}

}  // namespace detail

class AstAudioTagger {
 public:
  AstAudioTagger() = default;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool is_q8_gguf() const noexcept { return is_q8_gguf_; }
  [[nodiscard]] bool is_ced() const noexcept { return cfg_.is_ced; }
  [[nodiscard]] const std::string& model_name() const noexcept { return cfg_.model_name; }
  [[nodiscard]] const AstConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const std::string& weights_sha256_hex() const noexcept { return weights_sha256_hex_; }
  [[nodiscard]] std::string weights_sha256_prefix(size_t n = 16u) const {
    return weights_sha256_hex_.substr(0u, std::min(n, weights_sha256_hex_.size()));
  }

  [[nodiscard]] bool load(const std::string& model_dir, std::string& err) {
    loaded_ = false;
    is_q8_gguf_ = false;
    mapped_.reset();
    gguf_archive_.reset();
    tensors_.clear();
    layers_.clear();
    ced_layers_.clear();
    q8_layers_.clear();
    gguf_f32_storage_.clear();
    mel_fb_.clear();
    hann_window_.clear();
    ced_bn_scale_.clear();
    ced_bn_shift_.clear();
    ced_freq_pos_embed_ = nullptr;
    ced_time_pos_embed_ = nullptr;
    cfg_ = AstConfig{};
    weights_sha256_hex_.clear();

    const std::filesystem::path p(model_dir);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
      if (biweave_q8::is_gguf_file(p)) {
        return load_gguf(p, err);
      }
      err = "AST model file is not a GGUF checkpoint: " + model_dir;
      return false;
    }
    if (!std::filesystem::is_directory(p, ec)) {
      err = "AST model directory or file does not exist: " + model_dir;
      return false;
    }
    for (const char* gguf_cand : {"ast_q8_0.gguf", "biweave_ast.gguf"}) {
      const std::filesystem::path gp = p / gguf_cand;
      if (biweave_q8::is_gguf_file(gp)) {
        return load_gguf(gp, err);
      }
    }

    if (!load_config_json(p / "config.json", err)) return false;
    const std::filesystem::path pre_path = p / "preprocessor_config.json";
    if (std::filesystem::is_regular_file(pre_path, ec)) {
      if (!load_preprocessor_json(pre_path, err)) return false;
    }
    if (!detail::validate_config(cfg_, err)) return false;

    const std::filesystem::path st_path = p / "model.safetensors";
    if (!open_safetensors(st_path, err)) return false;
    if (!bind_and_validate_weights(err)) return false;

    build_fbank_tables();
    loaded_ = true;
    return true;
  }

  // Extracts torchaudio-compatible HTK MelSpectrogram + AmplitudeToDB(top_db=120)
  // in [num_mel_bins, n_frames] row-major layout matching mispeech/ced-tiny CedFeatureExtractor.
  void extract_ced_features(std::span<const float> mono_wave,
                            std::vector<float>& out_mel_ft,
                            size_t& out_n_frames) const {
    const uint32_t n_fft = fft_size_;
    const uint32_t win_len = static_cast<uint32_t>(cfg_.win_length);
    const uint32_t hop = static_cast<uint32_t>(std::max<int32_t>(1, cfg_.hop_length));
    const uint32_t n_bins = n_fft / 2u + 1u;
    const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
    const int64_t pad = cfg_.center ? static_cast<int64_t>(n_fft / 2u) : 0;
    const int64_t padded_len = static_cast<int64_t>(mono_wave.size()) + 2 * pad;

    if (mono_wave.empty() || padded_len < static_cast<int64_t>(n_fft)) {
      out_n_frames = static_cast<size_t>(cfg_.patch_size);
      out_mel_ft.assign(n_mels * out_n_frames, -100.0f);
      return;
    }

    const size_t n_frames = static_cast<size_t>((padded_len - static_cast<int64_t>(n_fft)) / hop + 1);
    out_n_frames = n_frames;
    out_mel_ft.assign(n_mels * n_frames, 0.0f);

    std::vector<double> buf(n_fft, 0.0);
    std::vector<double> re, im, power;
    const uint32_t win_off = (n_fft > win_len) ? ((n_fft - win_len) / 2u) : 0u;
    constexpr double kAmin = 1e-10;
    float max_db = -std::numeric_limits<float>::infinity();

    for (size_t t = 0u; t < n_frames; ++t) {
      std::fill(buf.begin(), buf.end(), 0.0);
      const int64_t frame_start = static_cast<int64_t>(t * hop) - pad;
      for (uint32_t i = 0u; i < win_len; ++i) {
        const int64_t raw_idx = frame_start + static_cast<int64_t>(win_off + i);
        const size_t src_idx = detail::reflect_index(raw_idx, mono_wave.size());
        buf[win_off + i] = static_cast<double>(mono_wave[src_idx]) * hann_window_[i];
      }
      detail::fft_r2c_power_f64(buf.data(), n_fft, re, im, power);
      for (size_t m = 0u; m < n_mels; ++m) {
        const double* fb = mel_fb_.data() + m * n_bins;
        double e = 0.0;
        for (uint32_t k = 0u; k < n_bins; ++k) e += fb[k] * power[k];
        const float db = static_cast<float>(10.0 * std::log10(std::max(e, kAmin)));
        out_mel_ft[m * n_frames + t] = db;
        if (db > max_db) max_db = db;
      }
    }

    if (std::isfinite(max_db)) {
      const float floor_db = max_db - 120.0f;
      for (float& v : out_mel_ft) {
        if (v < floor_db) v = floor_db;
      }
    }
  }

  // Extracts features: CED returns [num_mel_bins, n_frames] dB mel-spectrogram;
  // AST returns Kaldi-compatible log-mel spectrogram [max_length, num_mel_bins].
  void extract_features(std::span<const float> mono_wave,
                        std::vector<float>& out_fbank) const {
    if (cfg_.is_ced) {
      size_t n_frames = 0u;
      extract_ced_features(mono_wave, out_fbank, n_frames);
      return;
    }
    const size_t max_len = static_cast<size_t>(cfg_.max_length);
    const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
    out_fbank.assign(max_len * n_mels, 0.0f);

    const uint32_t frame_len = static_cast<uint32_t>((cfg_.sampling_rate * 25) / 1000);  // 400
    const uint32_t frame_shift = static_cast<uint32_t>((cfg_.sampling_rate * 10) / 1000);  // 160
    const uint32_t n_fft = fft_size_;  // 512
    const uint32_t n_bins = n_fft / 2u + 1u;
    constexpr double kPreemph = 0.97;
    constexpr double kMelFloor = 1.192092955078125e-07;

    if (mono_wave.size() >= frame_len) {
      const size_t avail_frames = (mono_wave.size() - frame_len) / frame_shift + 1u;
      const size_t n_frames = std::min(max_len, avail_frames);

      std::vector<double> buf(n_fft, 0.0);
      std::vector<double> re, im, power;

      for (size_t t = 0u; t < n_frames; ++t) {
        const size_t base = t * frame_shift;
        double mean = 0.0;
        for (uint32_t i = 0u; i < frame_len; ++i) {
          const double v = static_cast<double>(mono_wave[base + i]);
          buf[i] = v;
          mean += v;
        }
        mean /= static_cast<double>(frame_len);
        for (uint32_t i = 0u; i < frame_len; ++i) buf[i] -= mean;
        for (uint32_t i = frame_len - 1u; i >= 1u; --i) {
          buf[i] -= kPreemph * buf[i - 1u];
        }
        buf[0] *= (1.0 - kPreemph);
        for (uint32_t i = 0u; i < frame_len; ++i) buf[i] *= hann_window_[i];
        std::fill(buf.begin() + frame_len, buf.end(), 0.0);

        detail::fft_r2c_power_f64(buf.data(), n_fft, re, im, power);

        float* row = out_fbank.data() + t * n_mels;
        for (size_t m = 0u; m < n_mels; ++m) {
          const double* fb = mel_fb_.data() + m * n_bins;
          double e = 0.0;
          for (uint32_t k = 0u; k < n_bins; ++k) e += fb[k] * power[k];
          row[m] = static_cast<float>(std::log(std::max(e, kMelFloor)));
        }
      }
    }

    if (cfg_.do_normalize) {
      const float mean = cfg_.norm_mean;
      const float inv_2std = 1.0f / (cfg_.norm_std * 2.0f);
      for (float& v : out_fbank) v = (v - mean) * inv_2std;
    }
  }

  // Runs full CED-tiny ViT forward on [num_mel_bins, n_frames] dB mel-spectrogram.
  [[nodiscard]] bool forward_ced_features(std::span<const float> mel_ft,
                                          size_t n_frames,
                                          std::vector<float>& out_logits,
                                          std::string& err) const {
    if (!loaded_ || !cfg_.is_ced) {
      err = "AstAudioTagger(ced) is not loaded";
      return false;
    }
    const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
    if (n_frames == 0u || mel_ft.size() != n_mels * n_frames) {
      err = "AstAudioTagger(ced): mel spectrogram size mismatch";
      return false;
    }

    const size_t H = static_cast<size_t>(cfg_.hidden_size);
    const size_t FFN = static_cast<size_t>(cfg_.intermediate_size);
    const size_t n_heads = static_cast<size_t>(cfg_.num_attention_heads);
    const size_t Dh = static_cast<size_t>(cfg_.head_dim());
    const size_t P = static_cast<size_t>(cfg_.patch_size);
    const size_t f_stride = static_cast<size_t>(cfg_.frequency_stride);
    const size_t t_stride = static_cast<size_t>(cfg_.time_stride);
    const size_t f_out = static_cast<size_t>(cfg_.freq_out());
    const size_t max_len = static_cast<size_t>(cfg_.max_length);
    const size_t max_t_patches = static_cast<size_t>(cfg_.max_time_patches);
    const size_t patch_dim = P * P;
    const size_t C = static_cast<size_t>(cfg_.num_labels);
    const float eps = cfg_.layer_norm_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

    // Apply init_bn across mel channels: y[m, t] = x[m, t] * scale[m] + shift[m].
    std::vector<float> bn_ft(n_mels * n_frames);
    for (size_t m = 0u; m < n_mels; ++m) {
      const float sc = ced_bn_scale_[m];
      const float sh = ced_bn_shift_[m];
      const float* src = mel_ft.data() + m * n_frames;
      float* dst = bn_ft.data() + m * n_frames;
      for (size_t t = 0u; t < n_frames; ++t) {
        dst[t] = src[t] * sc + sh;
      }
    }

    // Build chunks of width <= max_len (target_length=1012).
    struct ChunkRange {
      size_t start = 0u;
      size_t valid_len = 0u;
      size_t padded_len = 0u;
    };
    std::vector<ChunkRange> chunks;
    if (n_frames <= max_len) {
      chunks.push_back({0u, n_frames, std::max<size_t>(n_frames, P)});
    } else {
      for (size_t off = 0u; off < n_frames; off += max_len) {
        const size_t rem = std::min(max_len, n_frames - off);
        if (rem < max_len) {
          if (cfg_.pad_last) {
            chunks.push_back({off, rem, max_len});
          } else if (rem >= P) {
            chunks.push_back({off, rem, rem});
          }
        } else {
          chunks.push_back({off, rem, rem});
        }
      }
    }
    if (chunks.empty()) {
      err = "AstAudioTagger(ced): no valid spectrogram chunks";
      return false;
    }

    std::vector<double> pooled_sum(H, 0.0);
    size_t total_tokens = 0u;

    std::vector<float> chunk_buf;
    std::vector<float> patches;
    std::vector<float> hidden;
    std::vector<float> ln_buf;
    std::vector<float> qkv_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> ctx_buf;
    std::vector<float> attn_out;
    std::vector<float> scores;
    std::vector<float> inter;

    for (const auto& ch : chunks) {
      const size_t Tc = ch.padded_len;
      const size_t t_out = (Tc - P) / t_stride + 1u;
      if (t_out == 0u || t_out > max_t_patches) {
        err = "AstAudioTagger(ced): chunk time patches exceed time_pos_embed";
        return false;
      }
      const size_t S = f_out * t_out;

      chunk_buf.assign(n_mels * Tc, 0.0f);
      for (size_t m = 0u; m < n_mels; ++m) {
        std::memcpy(chunk_buf.data() + m * Tc,
                    bn_ft.data() + m * n_frames + ch.start,
                    ch.valid_len * sizeof(float));
      }

      patches.resize(S * patch_dim);
      for (size_t fi = 0u; fi < f_out; ++fi) {
        const size_t f0 = fi * f_stride;
        for (size_t ti = 0u; ti < t_out; ++ti) {
          const size_t t0 = ti * t_stride;
          float* dst = patches.data() + (fi * t_out + ti) * patch_dim;
          for (size_t df = 0u; df < P; ++df) {
            const float* src_row = chunk_buf.data() + (f0 + df) * Tc + t0;
            std::memcpy(dst + df * P, src_row, P * sizeof(float));
          }
        }
      }

      hidden.resize(S * H);
      detail::linear_nt_f32(patches.data(), S, patch_dim,
                            patch_proj_w_, H, patch_proj_b_, hidden.data());

      // Add freq_pos_embed [1, H, f_out, 1] + time_pos_embed [1, H, 1, max_t_patches].
      for (size_t fi = 0u; fi < f_out; ++fi) {
        for (size_t ti = 0u; ti < t_out; ++ti) {
          float* tok = hidden.data() + (fi * t_out + ti) * H;
          for (size_t c = 0u; c < H; ++c) {
            tok[c] += ced_freq_pos_embed_[c * f_out + fi] +
                      ced_time_pos_embed_[c * max_t_patches + ti];
          }
        }
      }

      ln_buf.resize(S * H);
      qkv_buf.resize(S * 3u * H);
      q_buf.resize(S * H);
      k_buf.resize(S * H);
      v_buf.resize(S * H);
      ctx_buf.resize(S * H);
      attn_out.resize(S * H);
      scores.resize(S * S);
      inter.resize(S * FFN);

      for (const auto& L : ced_layers_) {
        detail::layer_norm_f32(hidden.data(), S, H, L.norm1_w, L.norm1_b, eps, ln_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.qkv_w, 3u * H, L.qkv_b, qkv_buf.data());
        for (size_t s = 0u; s < S; ++s) {
          const float* row = qkv_buf.data() + s * 3u * H;
          std::memcpy(q_buf.data() + s * H, row, H * sizeof(float));
          std::memcpy(k_buf.data() + s * H, row + H, H * sizeof(float));
          std::memcpy(v_buf.data() + s * H, row + 2u * H, H * sizeof(float));
        }

        for (size_t h = 0u; h < n_heads; ++h) {
          const float* qh = q_buf.data() + h * Dh;
          const float* kh = k_buf.data() + h * Dh;
          const float* vh = v_buf.data() + h * Dh;
          float* ch_ptr = ctx_buf.data() + h * Dh;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                      static_cast<int>(S), static_cast<int>(S), static_cast<int>(Dh),
                      attn_scale, qh, static_cast<int>(H), kh, static_cast<int>(H),
                      0.0f, scores.data(), static_cast<int>(S));
          detail::softmax_rows_inplace(scores.data(), S, S);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                      static_cast<int>(S), static_cast<int>(Dh), static_cast<int>(S),
                      1.0f, scores.data(), static_cast<int>(S), vh, static_cast<int>(H),
                      0.0f, ch_ptr, static_cast<int>(H));
#else
          for (size_t qi = 0u; qi < S; ++qi) {
            const float* qr = qh + qi * H;
            float* sr = scores.data() + qi * S;
            for (size_t ki = 0u; ki < S; ++ki) {
              sr[ki] = kps::keel::gemma4::mm_ops::dot_f32_simd(qr, kh + ki * H, Dh) * attn_scale;
            }
          }
          detail::softmax_rows_inplace(scores.data(), S, S);
          for (size_t qi = 0u; qi < S; ++qi) {
            const float* sr = scores.data() + qi * S;
            float* cr = ch_ptr + qi * H;
            std::fill(cr, cr + Dh, 0.0f);
            for (size_t ki = 0u; ki < S; ++ki) {
              kps::keel::gemma4::mm_ops::axpy_f32_simd(cr, vh + ki * H, sr[ki], Dh);
            }
          }
#endif
        }

        detail::linear_nt_f32(ctx_buf.data(), S, H, L.proj_w, H, L.proj_b, attn_out.data());
        detail::add_inplace(hidden.data(), attn_out.data(), S * H);

        detail::layer_norm_f32(hidden.data(), S, H, L.norm2_w, L.norm2_b, eps, ln_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.fc1_w, FFN, L.fc1_b, inter.data());
        detail::gelu_exact_inplace(inter.data(), S * FFN);
        detail::linear_nt_f32(inter.data(), S, FFN, L.fc2_w, H, L.fc2_b, attn_out.data());
        detail::add_inplace(hidden.data(), attn_out.data(), S * H);
      }

      detail::layer_norm_f32(hidden.data(), S, H, final_ln_w_, final_ln_b_, eps, ln_buf.data());
      for (size_t s = 0u; s < S; ++s) {
        const float* row = ln_buf.data() + s * H;
        for (size_t d = 0u; d < H; ++d) pooled_sum[d] += static_cast<double>(row[d]);
      }
      total_tokens += S;
    }

    std::vector<float> pooled(H);
    const double inv_toks = 1.0 / static_cast<double>(total_tokens);
    for (size_t d = 0u; d < H; ++d) {
      pooled[d] = static_cast<float>(pooled_sum[d] * inv_toks);
    }
    std::vector<float> cls_in(H);
    detail::layer_norm_f32(
        pooled.data(), 1u, H, cls_ln_w_, cls_ln_b_, cfg_.head_layer_norm_eps, cls_in.data());

    out_logits.resize(C);
    detail::linear_nt_f32(cls_in.data(), 1u, H, cls_w_, C, cls_b_, out_logits.data());
    return true;
  }

  // Runs full AST DeiT-B or CED-tiny ViT forward on pre-extracted features.
  [[nodiscard]] bool forward_features(std::span<const float> fbank,
                                      std::vector<float>& out_logits,
                                      std::string& err) const {
    if (!loaded_) {
      err = "AstAudioTagger is not loaded";
      return false;
    }
    if (cfg_.is_ced) {
      const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
      if (n_mels == 0u || (fbank.size() % n_mels) != 0u) {
        err = "AstAudioTagger(ced): fbank size not divisible by num_mel_bins";
        return false;
      }
      return forward_ced_features(fbank, fbank.size() / n_mels, out_logits, err);
    }
    const size_t max_len = static_cast<size_t>(cfg_.max_length);
    const size_t n_mels = static_cast<size_t>(cfg_.num_mel_bins);
    if (fbank.size() != max_len * n_mels) {
      err = "AstAudioTagger: fbank size mismatch";
      return false;
    }

    const size_t H = static_cast<size_t>(cfg_.hidden_size);
    const size_t FFN = static_cast<size_t>(cfg_.intermediate_size);
    const size_t n_heads = static_cast<size_t>(cfg_.num_attention_heads);
    const size_t Dh = static_cast<size_t>(cfg_.head_dim());
    const size_t P = static_cast<size_t>(cfg_.patch_size);
    const size_t f_stride = static_cast<size_t>(cfg_.frequency_stride);
    const size_t t_stride = static_cast<size_t>(cfg_.time_stride);
    const size_t f_out = static_cast<size_t>(cfg_.freq_out());
    const size_t t_out = static_cast<size_t>(cfg_.time_out());
    const size_t n_patches = static_cast<size_t>(cfg_.num_patches());
    const size_t S = static_cast<size_t>(cfg_.seq_len());
    const size_t patch_dim = P * P;
    const size_t C = static_cast<size_t>(cfg_.num_labels);
    const float eps = cfg_.layer_norm_eps;

    // im2col patch extraction matching Conv2d(1, H, k=(P,P), stride=(f_stride, t_stride))
    // on input_values.unsqueeze(1).transpose(2, 3) => [1, F=n_mels, T=max_len].
    std::vector<float> patches(n_patches * patch_dim, 0.0f);
    for (size_t fi = 0u; fi < f_out; ++fi) {
      const size_t f0 = fi * f_stride;
      for (size_t ti = 0u; ti < t_out; ++ti) {
        const size_t t0 = ti * t_stride;
        float* dst = patches.data() + (fi * t_out + ti) * patch_dim;
        for (size_t df = 0u; df < P; ++df) {
          const size_t f_idx = f0 + df;
          for (size_t dt = 0u; dt < P; ++dt) {
            dst[df * P + dt] = fbank[(t0 + dt) * n_mels + f_idx];
          }
        }
      }
    }

    std::vector<float> hidden(S * H, 0.0f);
    std::memcpy(hidden.data(), cls_token_, H * sizeof(float));
    std::memcpy(hidden.data() + H, dist_token_, H * sizeof(float));
    detail::linear_nt_f32(patches.data(), n_patches, patch_dim,
                          patch_proj_w_, H, patch_proj_b_,
                          hidden.data() + 2u * H);
    detail::add_inplace(hidden.data(), pos_embed_, S * H);

    std::vector<float> ln_buf(S * H);
    std::vector<float> q_buf(S * H);
    std::vector<float> k_buf(S * H);
    std::vector<float> v_buf(S * H);
    std::vector<float> ctx_buf(S * H);
    std::vector<float> attn_out(S * H);
    std::vector<float> scores(S * S);
    std::vector<float> inter(S * FFN);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const std::array<int32_t, 2> full_cu = {0, static_cast<int32_t>(S)};

    if (is_q8_gguf_) {
      for (const auto& L : q8_layers_) {
        detail::layer_norm_f32(hidden.data(), S, H, L.ln_before_w.data(), L.ln_before_b.data(), eps, ln_buf.data());
        biweave_q8::q8_0_linear_cpu(ln_buf.data(), L.q_w, L.q_b.data(), static_cast<int32_t>(S), q_buf.data(), false);
        biweave_q8::q8_0_linear_cpu(ln_buf.data(), L.k_w, L.k_b.data(), static_cast<int32_t>(S), k_buf.data(), false);
        biweave_q8::q8_0_linear_cpu(ln_buf.data(), L.v_w, L.v_b.data(), static_cast<int32_t>(S), v_buf.data(), false);
        biweave_q8::segmented_sdpa_f32_cpu(
            q_buf.data(), k_buf.data(), v_buf.data(), full_cu,
            static_cast<int32_t>(S), static_cast<int32_t>(H),
            static_cast<int32_t>(n_heads), static_cast<int32_t>(Dh), ctx_buf.data());
        biweave_q8::q8_0_linear_cpu(ctx_buf.data(), L.o_w, L.o_b.data(), static_cast<int32_t>(S), hidden.data(), true);

        detail::layer_norm_f32(hidden.data(), S, H, L.ln_after_w.data(), L.ln_after_b.data(), eps, ln_buf.data());
        biweave_q8::q8_0_linear_cpu(ln_buf.data(), L.fc1_w, L.fc1_b.data(), static_cast<int32_t>(S), inter.data(), false);
        detail::gelu_exact_inplace(inter.data(), S * FFN);
        biweave_q8::q8_0_linear_cpu(inter.data(), L.fc2_w, L.fc2_b.data(), static_cast<int32_t>(S), hidden.data(), true);
      }
    } else {
      for (const auto& L : layers_) {
        detail::layer_norm_f32(hidden.data(), S, H, L.ln_before_w, L.ln_before_b, eps, ln_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.q_w, H, L.q_b, q_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.k_w, H, L.k_b, k_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.v_w, H, L.v_b, v_buf.data());

        for (size_t h = 0u; h < n_heads; ++h) {
          const float* qh = q_buf.data() + h * Dh;
          const float* kh = k_buf.data() + h * Dh;
          const float* vh = v_buf.data() + h * Dh;
          float* ch = ctx_buf.data() + h * Dh;
#if defined(__APPLE__) && defined(ANNUL_HAS_ACCELERATE)
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                      static_cast<int>(S), static_cast<int>(S), static_cast<int>(Dh),
                      attn_scale, qh, static_cast<int>(H), kh, static_cast<int>(H),
                      0.0f, scores.data(), static_cast<int>(S));
          detail::softmax_rows_inplace(scores.data(), S, S);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                      static_cast<int>(S), static_cast<int>(Dh), static_cast<int>(S),
                      1.0f, scores.data(), static_cast<int>(S), vh, static_cast<int>(H),
                      0.0f, ch, static_cast<int>(H));
#else
          for (size_t qi = 0u; qi < S; ++qi) {
            const float* qr = qh + qi * H;
            float* sr = scores.data() + qi * S;
            for (size_t ki = 0u; ki < S; ++ki) {
              sr[ki] = kps::keel::gemma4::mm_ops::dot_f32_simd(qr, kh + ki * H, Dh) * attn_scale;
            }
          }
          detail::softmax_rows_inplace(scores.data(), S, S);
          for (size_t qi = 0u; qi < S; ++qi) {
            const float* sr = scores.data() + qi * S;
            float* cr = ch + qi * H;
            std::fill(cr, cr + Dh, 0.0f);
            for (size_t ki = 0u; ki < S; ++ki) {
              kps::keel::gemma4::mm_ops::axpy_f32_simd(cr, vh + ki * H, sr[ki], Dh);
            }
          }
#endif
        }

        detail::linear_nt_f32(ctx_buf.data(), S, H, L.o_w, H, L.o_b, attn_out.data());
        detail::add_inplace(hidden.data(), attn_out.data(), S * H);

        detail::layer_norm_f32(hidden.data(), S, H, L.ln_after_w, L.ln_after_b, eps, ln_buf.data());
        detail::linear_nt_f32(ln_buf.data(), S, H, L.fc1_w, FFN, L.fc1_b, inter.data());
        detail::gelu_exact_inplace(inter.data(), S * FFN);
        detail::linear_nt_f32(inter.data(), S, FFN, L.fc2_w, H, L.fc2_b, attn_out.data());
        detail::add_inplace(hidden.data(), attn_out.data(), S * H);
      }
    }

    // Final layernorm only on tokens 0 (cls) and 1 (distillation), then average pool.
    std::vector<float> top2_norm(2u * H);
    detail::layer_norm_f32(hidden.data(), 2u, H, final_ln_w_, final_ln_b_, eps, top2_norm.data());
    std::vector<float> pooled(H);
    for (size_t d = 0u; d < H; ++d) {
      pooled[d] = 0.5f * (top2_norm[d] + top2_norm[H + d]);
    }
    std::vector<float> cls_in(H);
    detail::layer_norm_f32(pooled.data(), 1u, H, cls_ln_w_, cls_ln_b_, eps, cls_in.data());

    out_logits.resize(C);
    detail::linear_nt_f32(cls_in.data(), 1u, H, cls_w_, C, cls_b_, out_logits.data());
    return true;
  }

  [[nodiscard]] bool forward_waveform(std::span<const float> mono_wave,
                                      std::vector<float>& out_logits,
                                      std::vector<float>& out_probs,
                                      std::string& err) const {
    std::vector<float> fbank;
    extract_features(mono_wave, fbank);
    if (!forward_features(fbank, out_logits, err)) return false;
    out_probs.resize(out_logits.size());
    for (size_t i = 0u; i < out_logits.size(); ++i) {
      out_probs[i] = detail::sigmoid_f32(out_logits[i]);
    }
    return true;
  }

  // Tags a mono waveform (at sample_rate, resampled to cfg_.sampling_rate if needed).
  // Emits single-clip Overall tags for short clips and adds per-segment lines when
  // duration > opts.multi_segment_min_seconds.
  [[nodiscard]] bool tag_waveform(std::span<const float> mono_wave,
                                  uint32_t sample_rate,
                                  AstTagResult& out,
                                  std::string& err,
                                  const AstTagOptions& opts = AstTagOptions{}) const {
    out = AstTagResult{};
    if (!loaded_) {
      err = "AstAudioTagger is not loaded";
      return false;
    }
    if (mono_wave.empty() || sample_rate == 0u) {
      err = "AstAudioTagger: empty waveform or zero sample_rate";
      return false;
    }

    const std::vector<float> wave = kps::keel::gemma4::detail::resample_lanczos3(
        mono_wave, sample_rate, static_cast<uint32_t>(cfg_.sampling_rate));
    const float sr_f = static_cast<float>(cfg_.sampling_rate);
    const float dur_sec = static_cast<float>(wave.size()) / sr_f;
    const float total_rms = detail::compute_rms(wave);
    out.duration_sec = dur_sec;
    out.rms = total_rms;
    out.overall.start_sec = 0.0f;
    out.overall.end_sec = dur_sec;
    out.overall.rms = total_rms;

    if (total_rms < opts.silence_rms_threshold) {
      out.formatted = format_result(out);
      return true;
    }

    // Overall probabilities: cover full clip even when > max_length (~10.1-10.265s) by
    // max-pooling head and tail windows.
    const size_t max_win_samples = cfg_.is_ced
        ? static_cast<size_t>(cfg_.max_length - 1) * static_cast<size_t>(std::max<int32_t>(1, cfg_.hop_length))
        : (static_cast<size_t>(cfg_.max_length - 1) * static_cast<size_t>((cfg_.sampling_rate * 10) / 1000) +
           static_cast<size_t>((cfg_.sampling_rate * 25) / 1000));
    std::vector<float> overall_probs(static_cast<size_t>(cfg_.num_labels), 0.0f);
    if (wave.size() <= max_win_samples) {
      std::vector<float> logits;
      if (!forward_waveform(wave, logits, overall_probs, err)) return false;
    } else {
      std::vector<float> logits, probs_a, probs_b;
      if (!forward_waveform(std::span<const float>(wave.data(), max_win_samples),
                            logits, probs_a, err)) {
        return false;
      }
      const size_t tail_off = wave.size() - max_win_samples;
      if (!forward_waveform(std::span<const float>(wave.data() + tail_off, max_win_samples),
                            logits, probs_b, err)) {
        return false;
      }
      for (size_t i = 0u; i < overall_probs.size(); ++i) {
        overall_probs[i] = std::max(probs_a[i], probs_b[i]);
      }
    }
    out.overall.tags = select_top_tags(overall_probs, opts);

    // Optional windowed multi-segment breakdown for clips longer than 5 s.
    if (opts.segment_seconds > 0.0f && dur_sec > opts.multi_segment_min_seconds) {
      const size_t seg_samples = std::max<size_t>(
          1u, static_cast<size_t>(std::llround(opts.segment_seconds * sr_f)));
      size_t off = 0u;
      while (off < wave.size()) {
        size_t end = std::min(wave.size(), off + seg_samples);
        // Merge a tiny trailing sliver (< 1.0 s) into the previous segment if present.
        if (wave.size() - end > 0u && wave.size() - end < static_cast<size_t>(cfg_.sampling_rate)) {
          end = wave.size();
        }
        const std::span<const float> slice(wave.data() + off, end - off);
        AstSegmentTags seg;
        seg.start_sec = static_cast<float>(off) / sr_f;
        seg.end_sec = static_cast<float>(end) / sr_f;
        seg.rms = detail::compute_rms(slice);
        if (seg.rms >= opts.silence_rms_threshold) {
          std::vector<float> seg_logits, seg_probs;
          if (!forward_waveform(slice, seg_logits, seg_probs, err)) return false;
          seg.tags = select_top_tags(seg_probs, opts);
        }
        out.segments.push_back(std::move(seg));
        off = end;
      }
    }

    out.formatted = format_result(out);
    return true;
  }

  // Decodes a MediaInputPayload (wav or pcm_f32), validates bounds/codecs, computes the
  // content SHA-256 cache key, and tags audio events.
  [[nodiscard]] static bool decode_media_payload_to_wave(
      const kps::keel::gemma4::MediaInputPayload& in,
      kps::keel::gemma4::AudioBuffer& out_audio,
      std::array<uint8_t, 32>& out_sha256,
      int& http_status,
      std::string& err) {
    out_audio = kps::keel::gemma4::AudioBuffer{};
    if (in.kind != kps::keel::gemma4::MediaKind::Audio) {
      http_status = 400;
      err = "MediaInputPayload kind is not Audio";
      return false;
    }
    if (in.bytes.empty() || in.bytes.size() > kps::keel::gemma4::kMaxHttpMediaBytes) {
      http_status = 400;
      err = "invalid audio payload size";
      return false;
    }
    std::string fmt;
    fmt.reserve(in.format.size());
    for (unsigned char c : in.format) {
      fmt.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c));
    }
    if (fmt == "mp3" || fmt == "ogg" || fmt == "opus" || fmt == "flac" ||
        fmt == "aac" || fmt == "m4a" || fmt == "webm") {
      http_status = 400;
      err = "Unsupported Media Codec: " + fmt;
      return false;
    }
    if (fmt == "pcm_f32") {
      if ((in.bytes.size() % sizeof(float)) != 0u ||
          in.sample_rate < 4000u || in.sample_rate > 192000u) {
        http_status = 400;
        err = "invalid pcm_f32 audio length or sample_rate";
        return false;
      }
      const size_t n = in.bytes.size() / sizeof(float);
      if (n == 0u || n > static_cast<size_t>(in.sample_rate) * 16u) {
        http_status = 400;
        err = "invalid pcm_f32 audio duration";
        return false;
      }
      out_audio.sample_rate = in.sample_rate;
      out_audio.mono_f32.resize(n);
      for (size_t i = 0u; i < n; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, in.bytes.data() + i * 4u, 4u);
        const float v = std::bit_cast<float>(bits);
        if (!std::isfinite(v)) {
          http_status = 400;
          err = "pcm_f32 contains non-finite sample";
          return false;
        }
        out_audio.mono_f32[i] = v;
      }
    } else if (fmt == "wav" || fmt == "auto" || fmt.empty()) {
      if (!kps::keel::gemma4::decode_wav(in.bytes, out_audio, http_status, err)) return false;
    } else {
      http_status = 400;
      err = "Unsupported Media Codec: " + fmt;
      return false;
    }

    kps::keel::gemma4::Sha256Hasher h;
    h.update(in.bytes);
    if (fmt == "pcm_f32") {
      h.update_u32_le(in.sample_rate);
      h.update_str(fmt);
    }
    out_sha256 = h.finalize();
    http_status = 200;
    return true;
  }

  // True when the overall clip is dominated by plain speech (AudioSet speech-core labels)
  // with no notable non-speech acoustic/music event, so speech-native conformers
  // stay unpolluted by noisy speech sub-labels (e.g. "Speech synthesizer").
  [[nodiscard]] static bool is_speech_core_label(std::string_view lbl) noexcept {
    return lbl == "Speech" ||
           lbl == "Male speech, man speaking" || lbl == "Male speech" ||
           lbl == "Female speech, woman speaking" || lbl == "Female speech" ||
           lbl == "Child speech, kid speaking" || lbl == "Child speech" ||
           lbl == "Conversation" ||
           lbl == "Narration, monologue" || lbl == "Narration" ||
           lbl == "Babbling" || lbl == "Speech synthesizer";
  }

  [[nodiscard]] static bool is_pure_speech_only(
      std::span<const AstTagEntry> tags,
      float min_speech_prob = 0.50f,
      float max_non_speech_prob = 0.25f) noexcept {
    float max_speech = 0.0f;
    float max_other = 0.0f;
    for (const auto& t : tags) {
      if (is_speech_core_label(t.label)) {
        if (t.prob > max_speech) max_speech = t.prob;
      } else if (t.prob > max_other) {
        max_other = t.prob;
      }
    }
    return (max_speech >= min_speech_prob) && (max_other < max_non_speech_prob);
  }

  // Always neutralizes multimodal/turn delimiters so labels can never spoof prompt structure.
  [[nodiscard]] static std::string sanitize_and_format_tags(std::span<const AstTagEntry> tags) {
    if (tags.empty()) return "silence / low acoustic energy";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    for (size_t i = 0u; i < tags.size(); ++i) {
      if (i > 0u) oss << ", ";
      const std::string clean_lbl =
          kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(tags[i].label);
      oss << clean_lbl << " (" << tags[i].prob << ")";
    }
    return oss.str();
  }

  [[nodiscard]] static std::string format_result(const AstTagResult& res) {
    std::string out = "[AUDIO EVENTS]\nOverall: " + sanitize_and_format_tags(res.overall.tags);
    if (!res.segments.empty()) {
      out.push_back('\n');
      for (size_t i = 0u; i < res.segments.size(); ++i) {
        if (i > 0u) out += " | ";
        out += detail::format_sec_label(res.segments[i].start_sec) + "-" +
               detail::format_sec_label(res.segments[i].end_sec) + "s: " +
               sanitize_and_format_tags(res.segments[i].tags);
      }
    }
    return kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(out);
  }

  [[nodiscard]] std::vector<AstTagEntry> select_top_tags(std::span<const float> probs,
                                                         const AstTagOptions& opts) const {
    std::vector<AstTagEntry> out;
    if (probs.empty() || opts.top_k == 0u) return out;
    for (size_t i = 0u; i < probs.size() && i < cfg_.id2label.size(); ++i) {
      if (std::isfinite(probs[i]) && probs[i] >= opts.prob_threshold) {
        out.push_back({static_cast<int32_t>(i), cfg_.id2label[i], probs[i]});
      }
    }
    std::sort(out.begin(), out.end(), [](const AstTagEntry& a, const AstTagEntry& b) {
      if (a.prob != b.prob) return a.prob > b.prob;
      return a.class_id < b.class_id;
    });
    if (out.size() > opts.top_k) out.resize(opts.top_k);
    return out;
  }

 private:
  struct TensorSlice {
    const float* data{nullptr};
    std::vector<uint64_t> shape;
  };

  struct LayerWeights {
    const float* ln_before_w{nullptr};
    const float* ln_before_b{nullptr};
    const float* q_w{nullptr};
    const float* q_b{nullptr};
    const float* k_w{nullptr};
    const float* k_b{nullptr};
    const float* v_w{nullptr};
    const float* v_b{nullptr};
    const float* o_w{nullptr};
    const float* o_b{nullptr};
    const float* ln_after_w{nullptr};
    const float* ln_after_b{nullptr};
    const float* fc1_w{nullptr};
    const float* fc1_b{nullptr};
    const float* fc2_w{nullptr};
    const float* fc2_b{nullptr};
  };

  struct CedLayerWeights {
    const float* norm1_w{nullptr};
    const float* norm1_b{nullptr};
    const float* qkv_w{nullptr};
    const float* qkv_b{nullptr};
    const float* proj_w{nullptr};
    const float* proj_b{nullptr};
    const float* norm2_w{nullptr};
    const float* norm2_b{nullptr};
    const float* fc1_w{nullptr};
    const float* fc1_b{nullptr};
    const float* fc2_w{nullptr};
    const float* fc2_b{nullptr};
  };

  struct Q8LayerWeights {
    std::vector<float> ln_before_w, ln_before_b;
    biweave_q8::Q8MatrixView q_w, k_w, v_w, o_w;
    std::vector<float> q_b, k_b, v_b, o_b;
    std::vector<float> ln_after_w, ln_after_b;
    biweave_q8::Q8MatrixView fc1_w, fc2_w;
    std::vector<float> fc1_b, fc2_b;
  };

  [[nodiscard]] bool load_gguf(const std::filesystem::path& gguf_path, std::string& err) {
    gguf_archive_ = std::make_shared<biweave_q8::BiweaveGgufArchive>();
    if (!gguf_archive_->open(gguf_path, err)) return false;
    if (!gguf_archive_->validate_biweave_header(biweave_q8::BiweaveArchKind::Ast, err)) return false;

    const auto& ar = *gguf_archive_;
    if (auto v = ar.get_u32("biweave.hidden_size")) cfg_.hidden_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_hidden_layers")) cfg_.num_hidden_layers = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_attention_heads")) cfg_.num_attention_heads = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.intermediate_size")) cfg_.intermediate_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.patch_size")) cfg_.patch_size = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.frequency_stride")) cfg_.frequency_stride = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.time_stride")) cfg_.time_stride = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.max_length")) cfg_.max_length = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_mel_bins")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
    if (auto v = ar.get_u32("biweave.num_labels")) cfg_.num_labels = static_cast<int32_t>(*v);
    if (auto v = ar.get_f32("biweave.layer_norm_eps")) {
      cfg_.layer_norm_eps = *v;
      cfg_.head_layer_norm_eps = *v;
    }
    if (auto v = ar.get_f32("biweave.norm_mean")) cfg_.norm_mean = *v;
    if (auto v = ar.get_f32("biweave.norm_std")) cfg_.norm_std = *v;
    if (const auto* labels = ar.get_str_array("biweave.id2label")) {
      cfg_.id2label = *labels;
      if (cfg_.num_labels <= 0) cfg_.num_labels = static_cast<int32_t>(cfg_.id2label.size());
    }
    if (!detail::validate_config(cfg_, err)) return false;

    const int32_t H = cfg_.hidden_size;
    const int32_t FFN = cfg_.intermediate_size;
    const int32_t P = cfg_.patch_size;
    const int32_t S = cfg_.seq_len();
    const int32_t C = cfg_.num_labels;

    gguf_f32_storage_.clear();
    gguf_f32_storage_.reserve(16u);
    auto load_pinned = [&](const std::string& name, size_t elems, const float*& dst_ptr) -> bool {
      gguf_f32_storage_.emplace_back();
      if (!ar.read_tensor_f32(name, elems, gguf_f32_storage_.back(), err)) return false;
      dst_ptr = gguf_f32_storage_.back().data();
      return true;
    };

    const std::string emb = "audio_spectrogram_transformer.embeddings.";
    if (!load_pinned(emb + "cls_token", static_cast<size_t>(H), cls_token_) ||
        !load_pinned(emb + "distillation_token", static_cast<size_t>(H), dist_token_) ||
        !load_pinned(emb + "patch_embeddings.projection.weight", static_cast<size_t>(H) * static_cast<size_t>(P) * static_cast<size_t>(P), patch_proj_w_) ||
        !load_pinned(emb + "patch_embeddings.projection.bias", static_cast<size_t>(H), patch_proj_b_) ||
        !load_pinned(emb + "position_embeddings", static_cast<size_t>(S) * static_cast<size_t>(H), pos_embed_) ||
        !load_pinned("audio_spectrogram_transformer.layernorm.weight", static_cast<size_t>(H), final_ln_w_) ||
        !load_pinned("audio_spectrogram_transformer.layernorm.bias", static_cast<size_t>(H), final_ln_b_) ||
        !load_pinned("classifier.layernorm.weight", static_cast<size_t>(H), cls_ln_w_) ||
        !load_pinned("classifier.layernorm.bias", static_cast<size_t>(H), cls_ln_b_) ||
        !load_pinned("classifier.dense.weight", static_cast<size_t>(C) * static_cast<size_t>(H), cls_w_) ||
        !load_pinned("classifier.dense.bias", static_cast<size_t>(C), cls_b_)) {
      return false;
    }

    q8_layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(i) + ".";
      auto& L = q8_layers_[static_cast<size_t>(i)];
      if (!ar.read_tensor_f32(pfx + "layernorm_before.weight", static_cast<size_t>(H), L.ln_before_w, err) ||
          !ar.read_tensor_f32(pfx + "layernorm_before.bias", static_cast<size_t>(H), L.ln_before_b, err) ||
          !ar.require_q8_matrix(pfx + "attention.attention.query.weight", H, H, L.q_w, err) ||
          !ar.read_tensor_f32(pfx + "attention.attention.query.bias", static_cast<size_t>(H), L.q_b, err) ||
          !ar.require_q8_matrix(pfx + "attention.attention.key.weight", H, H, L.k_w, err) ||
          !ar.read_tensor_f32(pfx + "attention.attention.key.bias", static_cast<size_t>(H), L.k_b, err) ||
          !ar.require_q8_matrix(pfx + "attention.attention.value.weight", H, H, L.v_w, err) ||
          !ar.read_tensor_f32(pfx + "attention.attention.value.bias", static_cast<size_t>(H), L.v_b, err) ||
          !ar.require_q8_matrix(pfx + "attention.output.dense.weight", H, H, L.o_w, err) ||
          !ar.read_tensor_f32(pfx + "attention.output.dense.bias", static_cast<size_t>(H), L.o_b, err) ||
          !ar.read_tensor_f32(pfx + "layernorm_after.weight", static_cast<size_t>(H), L.ln_after_w, err) ||
          !ar.read_tensor_f32(pfx + "layernorm_after.bias", static_cast<size_t>(H), L.ln_after_b, err) ||
          !ar.require_q8_matrix(pfx + "intermediate.dense.weight", FFN, H, L.fc1_w, err) ||
          !ar.read_tensor_f32(pfx + "intermediate.dense.bias", static_cast<size_t>(FFN), L.fc1_b, err) ||
          !ar.require_q8_matrix(pfx + "output.dense.weight", H, FFN, L.fc2_w, err) ||
          !ar.read_tensor_f32(pfx + "output.dense.bias", static_cast<size_t>(H), L.fc2_b, err)) {
        return false;
      }
    }

    kps::keel::gemma4::Sha256 h;
    const uint64_t fsz = ar.file_bytes();
    h.update(&fsz, sizeof(fsz));
    h.update(gguf_path.filename().string());
    weights_sha256_hex_ = h.finish_hex();

    build_fbank_tables();
    is_q8_gguf_ = true;
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool load_config_json(const std::filesystem::path& path, std::string& err) {
    std::string raw;
    if (!detail::read_text_file(path, raw, err)) return false;
    kps::keel::gemma4::JsonValue root;
    if (!kps::keel::gemma4::parse_json(raw, root, err) || !root.as_object()) {
      err = "AST config.json invalid JSON: " + err;
      return false;
    }

    const auto mt = root.get_str("model_type");
    if (mt && *mt == "ced") {
      cfg_.is_ced = true;
      cfg_.model_name = "ced";
      if (const auto s = root.get_str("name"); s && !s->empty()) cfg_.model_name = *s;
      cfg_.hidden_size = 192;
      cfg_.num_hidden_layers = 12;
      cfg_.num_attention_heads = 3;
      double mlp_ratio = 4.0;
      cfg_.layer_norm_eps = 1e-6f;
      cfg_.head_layer_norm_eps = 1e-5f;
      cfg_.patch_size = 16;
      cfg_.frequency_stride = 16;
      cfg_.time_stride = 16;
      cfg_.max_length = 1012;
      cfg_.num_mel_bins = 64;
      cfg_.sampling_rate = 16000;
      cfg_.n_fft = 512;
      cfg_.win_length = 512;
      cfg_.hop_length = 160;
      cfg_.f_min = 0.0f;
      cfg_.f_max = 8000.0f;
      cfg_.center = true;
      cfg_.pad_last = true;
      cfg_.do_normalize = false;

      if (const auto v = root.get_i64("embed_dim")) cfg_.hidden_size = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("depth")) cfg_.num_hidden_layers = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("num_heads")) cfg_.num_attention_heads = static_cast<int32_t>(*v);
      if (const auto v = root.get_f64("mlp_ratio")) mlp_ratio = *v;
      cfg_.intermediate_size = static_cast<int32_t>(std::llround(static_cast<double>(cfg_.hidden_size) * mlp_ratio));
      if (const auto v = root.get_i64("patch_size")) cfg_.patch_size = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("patch_stride")) {
        cfg_.frequency_stride = static_cast<int32_t>(*v);
        cfg_.time_stride = static_cast<int32_t>(*v);
      }
      if (const auto v = root.get_i64("target_length")) cfg_.max_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("n_mels")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("n_fft")) cfg_.n_fft = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("win_size")) cfg_.win_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("hop_size")) cfg_.hop_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_f64("f_min")) cfg_.f_min = static_cast<float>(*v);
      if (const auto v = root.get_f64("f_max")) cfg_.f_max = static_cast<float>(*v);
      if (const auto v = root.get_bool("center")) cfg_.center = *v;
      if (const auto v = root.get_bool("pad_last")) cfg_.pad_last = *v;
      cfg_.max_time_patches = cfg_.time_out();
    } else {
      cfg_.is_ced = false;
      cfg_.model_name = "ast";
      if (const auto v = root.get_i64("hidden_size")) cfg_.hidden_size = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("num_hidden_layers")) {
        cfg_.num_hidden_layers = static_cast<int32_t>(*v);
      }
      if (const auto v = root.get_i64("num_attention_heads")) {
        cfg_.num_attention_heads = static_cast<int32_t>(*v);
      }
      if (const auto v = root.get_i64("intermediate_size")) {
        cfg_.intermediate_size = static_cast<int32_t>(*v);
      }
      if (const auto v = root.get_f64("layer_norm_eps")) cfg_.layer_norm_eps = static_cast<float>(*v);
      cfg_.head_layer_norm_eps = cfg_.layer_norm_eps;
      if (const auto v = root.get_i64("patch_size")) cfg_.patch_size = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("frequency_stride")) {
        cfg_.frequency_stride = static_cast<int32_t>(*v);
      }
      if (const auto v = root.get_i64("time_stride")) cfg_.time_stride = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("max_length")) cfg_.max_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("num_mel_bins")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
    }

    const auto* id2lbl = root.get("id2label");
    if (!id2lbl || !id2lbl->as_object() || id2lbl->as_object()->empty()) {
      err = "AST config.json missing non-empty 'id2label' map";
      return false;
    }
    std::map<int64_t, std::string> ordered;
    for (const auto& [k, v] : *id2lbl->as_object()) {
      int64_t idx = -1;
      if (!detail::parse_strict_nonneg_int(k, idx)) {
        err = "AST config.json id2label has non-integer key: " + k;
        return false;
      }
      const auto* s = v.as_string();
      if (!s) {
        err = "AST config.json id2label value is not a string for index " + k;
        return false;
      }
      ordered[idx] = *s;
    }
    cfg_.id2label.resize(ordered.size());
    int64_t expected = 0;
    for (const auto& [idx, lbl] : ordered) {
      if (idx != expected) {
        err = "AST config.json id2label indices must be contiguous starting at 0";
        return false;
      }
      cfg_.id2label[static_cast<size_t>(idx)] = lbl;
      ++expected;
    }
    cfg_.num_labels = static_cast<int32_t>(cfg_.id2label.size());
    if (const auto v = root.get_i64("outputdim")) {
      if (static_cast<int32_t>(*v) != cfg_.num_labels) {
        err = "CED config.json outputdim does not match id2label size";
        return false;
      }
    }
    if (const auto v = root.get_i64("num_labels")) {
      if (static_cast<int32_t>(*v) != cfg_.num_labels) {
        err = "AST config.json num_labels does not match id2label size";
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool load_preprocessor_json(const std::filesystem::path& path, std::string& err) {
    std::string raw;
    if (!detail::read_text_file(path, raw, err)) return false;
    kps::keel::gemma4::JsonValue root;
    if (!kps::keel::gemma4::parse_json(raw, root, err) || !root.as_object()) {
      err = "AST preprocessor_config.json invalid JSON: " + err;
      return false;
    }
    if (const auto v = root.get_i64("sampling_rate")) {
      cfg_.sampling_rate = static_cast<int32_t>(*v);
    }
    if (cfg_.is_ced) {
      if (const auto v = root.get_i64("feature_size")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("n_fft")) cfg_.n_fft = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("win_size")) cfg_.win_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_i64("hop_size")) cfg_.hop_length = static_cast<int32_t>(*v);
      if (const auto v = root.get_f64("f_min")) cfg_.f_min = static_cast<float>(*v);
      if (const auto v = root.get_f64("f_max")) cfg_.f_max = static_cast<float>(*v);
      if (const auto v = root.get_bool("center")) cfg_.center = *v;
      cfg_.max_time_patches = cfg_.time_out();
      return true;
    }
    if (const auto v = root.get_i64("num_mel_bins")) cfg_.num_mel_bins = static_cast<int32_t>(*v);
    if (const auto v = root.get_i64("max_length")) cfg_.max_length = static_cast<int32_t>(*v);
    if (const auto v = root.get_bool("do_normalize")) cfg_.do_normalize = *v;
    if (const auto v = root.get_f64("mean")) cfg_.norm_mean = static_cast<float>(*v);
    if (const auto v = root.get_f64("std")) cfg_.norm_std = static_cast<float>(*v);
    return true;
  }

  [[nodiscard]] bool open_safetensors(const std::filesystem::path& st_path, std::string& err) {
    if (!mapped_.open(st_path.string(), err)) return false;
    if (mapped_.size() < 8u) {
      err = "AST safetensors smaller than 8-byte header length";
      return false;
    }
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, mapped_.data(), 8u);
    if (hdr_len == 0u || hdr_len > mapped_.size() - 8u || hdr_len > (64ull << 20u)) {
      err = "AST safetensors invalid header length";
      return false;
    }
    const std::string_view hdr_sv(reinterpret_cast<const char*>(mapped_.data() + 8u),
                                  static_cast<size_t>(hdr_len));
    kps::keel::gemma4::JsonValue hdr;
    if (!kps::keel::gemma4::parse_json(hdr_sv, hdr, err) || !hdr.as_object()) {
      err = "AST safetensors header JSON invalid: " + err;
      return false;
    }
    const size_t data_base = 8u + static_cast<size_t>(hdr_len);
    const size_t payload_avail = mapped_.size() - data_base;

    for (const auto& [name, meta] : *hdr.as_object()) {
      if (name == "__metadata__") continue;
      const auto dt = meta.get_str("dtype");
      const auto* shape_jv = meta.get("shape");
      const auto* off_jv = meta.get("data_offsets");
      if (cfg_.is_ced && dt && *dt == "I64" &&
          name.size() >= 20u &&
          name.compare(name.size() - 20u, 20u, ".num_batches_tracked") == 0) {
        continue;
      }
      if (!dt || *dt != "F32") {
        err = "AST safetensors requires F32 dtype on tensor: " + name;
        return false;
      }
      const auto* shape_arr = shape_jv ? shape_jv->as_array() : nullptr;
      const auto* off_arr = off_jv ? off_jv->as_array() : nullptr;
      if (!shape_arr || !off_arr || off_arr->size() != 2u) {
        err = "AST safetensors invalid shape/offsets on tensor: " + name;
        return false;
      }
      const auto* b0 = (*off_arr)[0].as_number();
      const auto* b1 = (*off_arr)[1].as_number();
      if (!b0 || !b1 || !std::isfinite(*b0) || !std::isfinite(*b1) ||
          *b0 < 0.0 || *b1 < *b0) {
        err = "AST safetensors invalid data_offsets on tensor: " + name;
        return false;
      }
      const uint64_t begin = static_cast<uint64_t>(std::llround(*b0));
      const uint64_t end = static_cast<uint64_t>(std::llround(*b1));
      if (end > payload_avail) {
        err = "AST safetensors tensor out of bounds: " + name;
        return false;
      }
      TensorSlice ts;
      uint64_t elems = 1u;
      for (const auto& d : *shape_arr) {
        const auto* dn = d.as_number();
        if (!dn || !std::isfinite(*dn) || *dn <= 0.0 || std::floor(*dn) != *dn) {
          err = "AST safetensors invalid shape dim on tensor: " + name;
          return false;
        }
        const uint64_t du = static_cast<uint64_t>(std::llround(*dn));
        if (elems > std::numeric_limits<uint64_t>::max() / du) {
          err = "AST safetensors shape overflow on tensor: " + name;
          return false;
        }
        elems *= du;
        ts.shape.push_back(du);
      }
      if (elems > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
          end - begin != elems * sizeof(float)) {
        err = "AST safetensors byte count mismatch on tensor: " + name;
        return false;
      }
      const uint8_t* ptr = mapped_.data() + data_base + static_cast<size_t>(begin);
      if ((reinterpret_cast<uintptr_t>(ptr) % alignof(float)) != 0u) {
        // Fallback aligned copy would be unexpected for safetensors; fail closed cleanly.
        err = "AST safetensors tensor is not 4-byte aligned: " + name;
        return false;
      }
      ts.data = reinterpret_cast<const float*>(ptr);
      tensors_.emplace(name, std::move(ts));
    }

    kps::keel::gemma4::Sha256 h;
    const uint64_t fsz = mapped_.size();
    h.update(&fsz, sizeof(fsz));
    h.update(hdr_sv);
    weights_sha256_hex_ = h.finish_hex();
    return true;
  }

  [[nodiscard]] const float* require_tensor(const std::string& name,
                                            std::initializer_list<uint64_t> expect_shape,
                                            std::string& err) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      err = "AST missing tensor: " + name;
      return nullptr;
    }
    const auto& s = it->second.shape;
    if (s.size() != expect_shape.size()) {
      err = "AST rank mismatch on tensor: " + name;
      return nullptr;
    }
    size_t i = 0u;
    for (uint64_t d : expect_shape) {
      if (s[i++] != d) {
        err = "AST shape mismatch on tensor: " + name;
        return nullptr;
      }
    }
    return it->second.data;
  }

  [[nodiscard]] bool bind_and_validate_ced_weights(std::string& err) {
    const uint64_t M = static_cast<uint64_t>(cfg_.num_mel_bins);
    const uint64_t H = static_cast<uint64_t>(cfg_.hidden_size);
    const uint64_t FFN = static_cast<uint64_t>(cfg_.intermediate_size);
    const uint64_t P = static_cast<uint64_t>(cfg_.patch_size);
    const uint64_t FO = static_cast<uint64_t>(cfg_.freq_out());
    const uint64_t TO = static_cast<uint64_t>(cfg_.max_time_patches);
    const uint64_t C = static_cast<uint64_t>(cfg_.num_labels);

    const float* bn_w = require_tensor("encoder.init_bn.weight", {M}, err);
    if (!bn_w) return false;
    const float* bn_b = require_tensor("encoder.init_bn.bias", {M}, err);
    if (!bn_b) return false;
    const float* bn_mean = require_tensor("encoder.init_bn.running_mean", {M}, err);
    if (!bn_mean) return false;
    const float* bn_var = require_tensor("encoder.init_bn.running_var", {M}, err);
    if (!bn_var) return false;
    ced_bn_scale_.resize(static_cast<size_t>(M));
    ced_bn_shift_.resize(static_cast<size_t>(M));
    for (size_t m = 0u; m < static_cast<size_t>(M); ++m) {
      const double inv_std = 1.0 / std::sqrt(static_cast<double>(bn_var[m]) + 1e-5);
      const double sc = static_cast<double>(bn_w[m]) * inv_std;
      ced_bn_scale_[m] = static_cast<float>(sc);
      ced_bn_shift_[m] = static_cast<float>(static_cast<double>(bn_b[m]) - static_cast<double>(bn_mean[m]) * sc);
    }

    patch_proj_w_ = require_tensor("encoder.patch_embed.proj.weight", {H, 1u, P, P}, err);
    if (!patch_proj_w_) return false;
    patch_proj_b_ = require_tensor("encoder.patch_embed.proj.bias", {H}, err);
    if (!patch_proj_b_) return false;
    ced_freq_pos_embed_ = require_tensor("encoder.freq_pos_embed", {1u, H, FO, 1u}, err);
    if (!ced_freq_pos_embed_) return false;
    ced_time_pos_embed_ = require_tensor("encoder.time_pos_embed", {1u, H, 1u, TO}, err);
    if (!ced_time_pos_embed_) return false;

    ced_layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      const std::string pfx = "encoder.blocks." + std::to_string(i) + ".";
      auto& L = ced_layers_[static_cast<size_t>(i)];
      L.norm1_w = require_tensor(pfx + "norm1.weight", {H}, err);
      if (!L.norm1_w) return false;
      L.norm1_b = require_tensor(pfx + "norm1.bias", {H}, err);
      if (!L.norm1_b) return false;
      L.qkv_w = require_tensor(pfx + "attn.qkv.weight", {3u * H, H}, err);
      if (!L.qkv_w) return false;
      L.qkv_b = require_tensor(pfx + "attn.qkv.bias", {3u * H}, err);
      if (!L.qkv_b) return false;
      L.proj_w = require_tensor(pfx + "attn.proj.weight", {H, H}, err);
      if (!L.proj_w) return false;
      L.proj_b = require_tensor(pfx + "attn.proj.bias", {H}, err);
      if (!L.proj_b) return false;
      L.norm2_w = require_tensor(pfx + "norm2.weight", {H}, err);
      if (!L.norm2_w) return false;
      L.norm2_b = require_tensor(pfx + "norm2.bias", {H}, err);
      if (!L.norm2_b) return false;
      L.fc1_w = require_tensor(pfx + "mlp.fc1.weight", {FFN, H}, err);
      if (!L.fc1_w) return false;
      L.fc1_b = require_tensor(pfx + "mlp.fc1.bias", {FFN}, err);
      if (!L.fc1_b) return false;
      L.fc2_w = require_tensor(pfx + "mlp.fc2.weight", {H, FFN}, err);
      if (!L.fc2_w) return false;
      L.fc2_b = require_tensor(pfx + "mlp.fc2.bias", {H}, err);
      if (!L.fc2_b) return false;
    }

    final_ln_w_ = require_tensor("encoder.norm.weight", {H}, err);
    if (!final_ln_w_) return false;
    final_ln_b_ = require_tensor("encoder.norm.bias", {H}, err);
    if (!final_ln_b_) return false;
    cls_ln_w_ = require_tensor("outputlayer.0.weight", {H}, err);
    if (!cls_ln_w_) return false;
    cls_ln_b_ = require_tensor("outputlayer.0.bias", {H}, err);
    if (!cls_ln_b_) return false;
    cls_w_ = require_tensor("outputlayer.1.weight", {C, H}, err);
    if (!cls_w_) return false;
    cls_b_ = require_tensor("outputlayer.1.bias", {C}, err);
    return cls_b_ != nullptr;
  }

  [[nodiscard]] bool bind_and_validate_weights(std::string& err) {
    if (cfg_.is_ced) return bind_and_validate_ced_weights(err);
    const uint64_t H = static_cast<uint64_t>(cfg_.hidden_size);
    const uint64_t FFN = static_cast<uint64_t>(cfg_.intermediate_size);
    const uint64_t P = static_cast<uint64_t>(cfg_.patch_size);
    const uint64_t S = static_cast<uint64_t>(cfg_.seq_len());
    const uint64_t C = static_cast<uint64_t>(cfg_.num_labels);

    const std::string emb = "audio_spectrogram_transformer.embeddings.";
    cls_token_ = require_tensor(emb + "cls_token", {1u, 1u, H}, err);
    dist_token_ = cls_token_ ? require_tensor(emb + "distillation_token", {1u, 1u, H}, err) : nullptr;
    patch_proj_w_ = dist_token_ ? require_tensor(emb + "patch_embeddings.projection.weight", {H, 1u, P, P}, err) : nullptr;
    patch_proj_b_ = patch_proj_w_ ? require_tensor(emb + "patch_embeddings.projection.bias", {H}, err) : nullptr;
    pos_embed_ = patch_proj_b_ ? require_tensor(emb + "position_embeddings", {1u, S, H}, err) : nullptr;
    if (!pos_embed_) return false;

    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
      const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(i) + ".";
      auto& L = layers_[static_cast<size_t>(i)];
      L.ln_before_w = require_tensor(pfx + "layernorm_before.weight", {H}, err);
      if (!L.ln_before_w) return false;
      L.ln_before_b = require_tensor(pfx + "layernorm_before.bias", {H}, err);
      if (!L.ln_before_b) return false;
      L.q_w = require_tensor(pfx + "attention.attention.query.weight", {H, H}, err);
      if (!L.q_w) return false;
      L.q_b = require_tensor(pfx + "attention.attention.query.bias", {H}, err);
      if (!L.q_b) return false;
      L.k_w = require_tensor(pfx + "attention.attention.key.weight", {H, H}, err);
      if (!L.k_w) return false;
      L.k_b = require_tensor(pfx + "attention.attention.key.bias", {H}, err);
      if (!L.k_b) return false;
      L.v_w = require_tensor(pfx + "attention.attention.value.weight", {H, H}, err);
      if (!L.v_w) return false;
      L.v_b = require_tensor(pfx + "attention.attention.value.bias", {H}, err);
      if (!L.v_b) return false;
      L.o_w = require_tensor(pfx + "attention.output.dense.weight", {H, H}, err);
      if (!L.o_w) return false;
      L.o_b = require_tensor(pfx + "attention.output.dense.bias", {H}, err);
      if (!L.o_b) return false;
      L.ln_after_w = require_tensor(pfx + "layernorm_after.weight", {H}, err);
      if (!L.ln_after_w) return false;
      L.ln_after_b = require_tensor(pfx + "layernorm_after.bias", {H}, err);
      if (!L.ln_after_b) return false;
      L.fc1_w = require_tensor(pfx + "intermediate.dense.weight", {FFN, H}, err);
      if (!L.fc1_w) return false;
      L.fc1_b = require_tensor(pfx + "intermediate.dense.bias", {FFN}, err);
      if (!L.fc1_b) return false;
      L.fc2_w = require_tensor(pfx + "output.dense.weight", {H, FFN}, err);
      if (!L.fc2_w) return false;
      L.fc2_b = require_tensor(pfx + "output.dense.bias", {H}, err);
      if (!L.fc2_b) return false;
    }

    final_ln_w_ = require_tensor("audio_spectrogram_transformer.layernorm.weight", {H}, err);
    if (!final_ln_w_) return false;
    final_ln_b_ = require_tensor("audio_spectrogram_transformer.layernorm.bias", {H}, err);
    if (!final_ln_b_) return false;
    cls_ln_w_ = require_tensor("classifier.layernorm.weight", {H}, err);
    if (!cls_ln_w_) return false;
    cls_ln_b_ = require_tensor("classifier.layernorm.bias", {H}, err);
    if (!cls_ln_b_) return false;
    cls_w_ = require_tensor("classifier.dense.weight", {C, H}, err);
    if (!cls_w_) return false;
    cls_b_ = require_tensor("classifier.dense.bias", {C}, err);
    return cls_b_ != nullptr;
  }

  void build_fbank_tables() {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const uint32_t n_mels = static_cast<uint32_t>(cfg_.num_mel_bins);

    if (cfg_.is_ced) {
      fft_size_ = 1u;
      const uint32_t req_fft = static_cast<uint32_t>(std::max<int32_t>(16, cfg_.n_fft));
      while (fft_size_ < req_fft) fft_size_ <<= 1u;
      const uint32_t win_len = static_cast<uint32_t>(std::clamp<int32_t>(cfg_.win_length, 1, static_cast<int32_t>(fft_size_)));
      const uint32_t n_bins = fft_size_ / 2u + 1u;

      // Periodic=true Hann window (matches torch.hann_window(win_length)).
      hann_window_.assign(win_len, 0.0);
      for (uint32_t i = 0u; i < win_len; ++i) {
        hann_window_[i] = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(win_len));
      }

      // torchaudio.functional.melscale_fbanks(mel_scale="htk", norm=None):
      // HTK mel spacing, triangularized in Hz space.
      const double sr = static_cast<double>(cfg_.sampling_rate);
      const double f_min = static_cast<double>(std::max(0.0f, cfg_.f_min));
      const double f_max = (cfg_.f_max > 0.0f) ? static_cast<double>(cfg_.f_max) : (0.5 * sr);
      const double m_min = detail::htk_mel(f_min);
      const double m_max = detail::htk_mel(f_max);
      std::vector<double> f_pts(n_mels + 2u, 0.0);
      for (uint32_t j = 0u; j < n_mels + 2u; ++j) {
        const double m = m_min + (m_max - m_min) * static_cast<double>(j) / static_cast<double>(n_mels + 1u);
        f_pts[j] = detail::inv_htk_mel(m);
      }
      std::vector<double> all_freqs(n_bins, 0.0);
      for (uint32_t k = 0u; k < n_bins; ++k) {
        all_freqs[k] = (0.5 * sr) * static_cast<double>(k) / static_cast<double>(n_bins - 1u);
      }
      mel_fb_.assign(static_cast<size_t>(n_mels) * n_bins, 0.0);
      for (uint32_t m = 0u; m < n_mels; ++m) {
        const double f_left = f_pts[m];
        const double f_center = f_pts[m + 1u];
        const double f_right = f_pts[m + 2u];
        const double down_den = std::max(1e-12, f_center - f_left);
        const double up_den = std::max(1e-12, f_right - f_center);
        double* row = mel_fb_.data() + static_cast<size_t>(m) * n_bins;
        for (uint32_t k = 0u; k < n_bins; ++k) {
          const double down = (all_freqs[k] - f_left) / down_den;
          const double up = (f_right - all_freqs[k]) / up_den;
          row[k] = std::max(0.0, std::min(down, up));
        }
      }
      return;
    }

    const uint32_t frame_len = static_cast<uint32_t>((cfg_.sampling_rate * 25) / 1000);
    fft_size_ = 1u;
    while (fft_size_ < frame_len) fft_size_ <<= 1u;
    const uint32_t n_bins = fft_size_ / 2u + 1u;

    // Periodic=false Hann window (matches torchaudio.compliance.kaldi hanning).
    hann_window_.assign(frame_len, 0.0);
    const double denom = static_cast<double>(std::max<uint32_t>(1u, frame_len - 1u));
    for (uint32_t i = 0u; i < frame_len; ++i) {
      hann_window_[i] = 0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(i) / denom);
    }

    // Kaldi mel filterbank triangularized in mel space, norm=None.
    const double mel_min = detail::kaldi_mel(20.0);
    const double mel_max = detail::kaldi_mel(0.5 * static_cast<double>(cfg_.sampling_rate));
    const double mel_step = (mel_max - mel_min) / static_cast<double>(n_mels + 1u);
    const double fft_bin_width = static_cast<double>(cfg_.sampling_rate) /
                                 static_cast<double>(fft_size_);

    std::vector<double> bin_mel(n_bins, 0.0);
    for (uint32_t k = 0u; k < n_bins; ++k) {
      bin_mel[k] = detail::kaldi_mel(fft_bin_width * static_cast<double>(k));
    }
    mel_fb_.assign(static_cast<size_t>(n_mels) * n_bins, 0.0);
    for (uint32_t m = 0u; m < n_mels; ++m) {
      const double f_left = mel_min + static_cast<double>(m) * mel_step;
      const double f_center = mel_min + static_cast<double>(m + 1u) * mel_step;
      const double f_right = mel_min + static_cast<double>(m + 2u) * mel_step;
      const double up_den = std::max(1e-12, f_center - f_left);
      const double dn_den = std::max(1e-12, f_right - f_center);
      double* row = mel_fb_.data() + static_cast<size_t>(m) * n_bins;
      for (uint32_t k = 0u; k < n_bins; ++k) {
        const double up = (bin_mel[k] - f_left) / up_den;
        const double dn = (f_right - bin_mel[k]) / dn_den;
        row[k] = std::max(0.0, std::min(up, dn));
      }
    }
  }

  bool loaded_{false};
  bool is_q8_gguf_{false};
  AstConfig cfg_{};
  uint32_t fft_size_{512u};
  std::vector<double> hann_window_;
  std::vector<double> mel_fb_;

  kps::keel::gemma4::Gemma4MappedFile mapped_;
  std::shared_ptr<biweave_q8::BiweaveGgufArchive> gguf_archive_;
  std::unordered_map<std::string, TensorSlice> tensors_;
  std::vector<std::vector<float>> gguf_f32_storage_;
  std::string weights_sha256_hex_;

  const float* cls_token_{nullptr};
  const float* dist_token_{nullptr};
  const float* patch_proj_w_{nullptr};
  const float* patch_proj_b_{nullptr};
  const float* pos_embed_{nullptr};
  std::vector<float> ced_bn_scale_;
  std::vector<float> ced_bn_shift_;
  const float* ced_freq_pos_embed_{nullptr};
  const float* ced_time_pos_embed_{nullptr};
  std::vector<LayerWeights> layers_;
  std::vector<CedLayerWeights> ced_layers_;
  std::vector<Q8LayerWeights> q8_layers_;
  const float* final_ln_w_{nullptr};
  const float* final_ln_b_{nullptr};
  const float* cls_ln_w_{nullptr};
  const float* cls_ln_b_{nullptr};
  const float* cls_w_{nullptr};
  const float* cls_b_{nullptr};
};

}  // namespace kps::keel::ast
