// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Track-2 Shared Audio Trunk Configuration,
// Whisper-128 Log-Mel Extractor, SinusoidsPositionEmbedding, and Chunk/Window
// Schedule Builder (`Qwen/Qwen3-ASR-1.7B` `qwen3_asr_audio_encoder` AuT).
//
// Canonical architecture contracts (verified against Qwen/Qwen3-ASR-1.7B):
//   - Input: 16 kHz mono PCM -> 128-bin Whisper log-mel spectrogram (n_fft=400, hop=160, 100 Hz).
//   - Chunking: split mel frames into chunks of `2 * n_window = 100` frames (1.0s per chunk).
//   - 3x Conv2d(k=3, stride=2, pad=1) + exact erf GELU:
//       * conv2d1: [1   -> 480], (F=128, T=100) -> (64, 50)
//       * conv2d2: [480 -> 480], (64, 50)       -> (32, 25)
//       * conv2d3: [480 -> 480], (32, 25)       -> (16, 13)
//     Output length formula (exact match to upstream `_get_feat_extract_output_lengths`):
//       full_chunks * 13 + conv3_len(rem_mel)  (8.0s = 800 mel -> 8 * 13 = 104 tokens).
//   - Flatten: `(b, t, c * f)` (c outer 0..479, f inner 0..15 -> 7680) -> `conv_out [1024, 7680]` (no bias).
//   - Positional embedding: Whisper `SinusoidsPositionEmbedding(max_source_positions=1500, d_model=1024)`,
//     applied PER CHUNK (`t = 0 .. chunk_out_len - 1`) before unpadding valid tokens.
//   - Attention windowing: `n_window_infer = 800` -> `window_aftercnn = max_chunk_out * (800 / 100) = 104`
//     bidirectional self-attention blocks (`cu_seqlens`).
//   - 24 Pre-LN Transformer encoder layers (`d_model=1024, heads=16, head_dim=64, ffn=4096`,
//     exact erf GELU, LayerNorm eps=1e-5 with bias) + final `ln_post` (LayerNorm eps=1e-5).
//   - Frozen trunk output: `[N_tokens, 1024]` (ignores native `proj1/proj2` so per-LLM
//     `audio_proj` Linear(1024 -> llm_hidden) -> erf GELU -> Linear -> RMSNorm replaces them).

#pragma once

#include "kps/keel/biweave_qwen4_vision_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace kps::keel::biweave_audio {

using kps::keel::biweave_vision::BiweaveAdapterNormMode;

struct BiweaveQwen3AudioConfig {
  int32_t num_mel_bins = 128;
  int32_t downsample_hidden_size = 480;
  int32_t d_model = 1024;
  int32_t encoder_layers = 24;
  int32_t encoder_attention_heads = 16;
  int32_t encoder_ffn_dim = 4096;
  int32_t max_source_positions = 1500;
  int32_t n_window = 50;          // conv chunk = 2 * n_window = 100 mel frames
  int32_t n_window_infer = 800;   // attention window = 800 mel frames (= 8 conv chunks = 104 tokens)
  int32_t conv_chunksize = 500;
  int32_t sample_rate_hz = 16000;
  int32_t n_fft = 400;
  int32_t hop_length = 160;
  float layer_norm_eps = 1e-5f;
  float max_timescale = 10000.0f;
  bool scale_embedding = false;

  // Target LLM adapter defaults
  int32_t text_hidden_size = 6656;
  BiweaveAdapterNormMode adapter_norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float adapter_norm_eps = 1e-5f;
  float adapter_gamma_init = 1.0f;

  [[nodiscard]] int32_t head_dim() const noexcept {
    return d_model / encoder_attention_heads;  // 64
  }
  [[nodiscard]] int32_t conv_chunk_mel_frames() const noexcept {
    return n_window * 2;  // 100
  }
  [[nodiscard]] static int32_t conv2d_stride2_len(int32_t n) noexcept {
    return n <= 0 ? 0 : (n - 1) / 2 + 1;
  }
  [[nodiscard]] static int32_t conv3_chunk_out_len(int32_t chunk_mel) noexcept {
    if (chunk_mel <= 0) return 0;
    const int32_t s1 = conv2d_stride2_len(chunk_mel);
    const int32_t s2 = conv2d_stride2_len(s1);
    return conv2d_stride2_len(s2);
  }
  [[nodiscard]] int32_t mel_bins_after_cnn() const noexcept {
    return conv3_chunk_out_len(num_mel_bins);  // 128 -> 64 -> 32 -> 16
  }
  [[nodiscard]] int32_t conv_out_in_features() const noexcept {
    return downsample_hidden_size * mel_bins_after_cnn();  // 480 * 16 = 7680
  }
  [[nodiscard]] int32_t feat_extract_output_length(int32_t mel_frames) const noexcept {
    if (mel_frames <= 0) return 0;
    const int32_t chunk = conv_chunk_mel_frames();
    const int32_t per_full = conv3_chunk_out_len(chunk);  // 13
    const int32_t full_chunks = mel_frames / chunk;
    const int32_t rem = mel_frames % chunk;
    return full_chunks * per_full + conv3_chunk_out_len(rem);
  }
  [[nodiscard]] int32_t mel_frames_for_pcm_samples(size_t n_samples) const noexcept {
    if (n_samples == 0) return 0;
    const int64_t pad = static_cast<int64_t>(n_fft / 2);
    const int64_t numer = static_cast<int64_t>(n_samples) + 2 * pad - static_cast<int64_t>(n_fft);
    if (numer < 0 || hop_length <= 0) return 1;
    return static_cast<int32_t>(std::max<int64_t>(1, numer / static_cast<int64_t>(hop_length)));
  }
  [[nodiscard]] int32_t output_tokens_for_pcm_samples(size_t n_samples) const noexcept {
    return feat_extract_output_length(mel_frames_for_pcm_samples(n_samples));
  }

  static BiweaveQwen3AudioConfig ForMuseGlimmer15() noexcept {
    BiweaveQwen3AudioConfig c;
    c.text_hidden_size = 6656;
    c.adapter_norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 1.0f;
    return c;
  }

  static BiweaveQwen3AudioConfig ForOss120b(int32_t text_hidden_size = 2880) noexcept {
    BiweaveQwen3AudioConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 2880;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 1.750f;
    return c;
  }

  static BiweaveQwen3AudioConfig ForDory2(int32_t text_hidden_size = 3072) noexcept {
    BiweaveQwen3AudioConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 3072;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 0.020f;
    return c;
  }

  static BiweaveQwen3AudioConfig ForMistralNano(int32_t text_hidden_size = 3072) noexcept {
    BiweaveQwen3AudioConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 3072;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 0.040f;
    return c;
  }

  // Canonical NemoChonk-Nano-95B-A7B alias (H=3072, measured token_embd Q8_0 p50 RMS=0.01915,
  // LearnedGammaRmsNorm eps=1e-5).
  static BiweaveQwen3AudioConfig ForNemoChonkNano(int32_t text_hidden_size = 3072) noexcept {
    return ForMistralNano(text_hidden_size);
  }
};

struct BiweaveAudioChunkPlan {
  int32_t mel_frames = 0;
  int32_t num_chunks = 0;
  int32_t max_chunk_mel = 0;
  int32_t max_chunk_out = 0;
  int32_t total_out_tokens = 0;
  std::vector<int32_t> chunk_mel_lens;
  std::vector<int32_t> chunk_out_lens;
  std::vector<int32_t> cu_seqlens;
};

[[nodiscard]] inline BiweaveAudioChunkPlan build_biweave_audio_chunk_plan(
    int32_t mel_frames,
    const BiweaveQwen3AudioConfig& cfg) {
  BiweaveAudioChunkPlan plan;
  if (mel_frames <= 0) return plan;
  plan.mel_frames = mel_frames;
  const int32_t chunk_sz = cfg.conv_chunk_mel_frames();
  plan.num_chunks = (mel_frames + chunk_sz - 1) / chunk_sz;
  plan.chunk_mel_lens.resize(static_cast<size_t>(plan.num_chunks), chunk_sz);
  const int32_t tail = mel_frames % chunk_sz;
  if (tail != 0) {
    plan.chunk_mel_lens.back() = tail;
  }
  plan.chunk_out_lens.resize(static_cast<size_t>(plan.num_chunks), 0);
  int32_t max_m = 0;
  int32_t max_o = 0;
  int32_t total_o = 0;
  for (int32_t i = 0; i < plan.num_chunks; ++i) {
    const int32_t ml = plan.chunk_mel_lens[static_cast<size_t>(i)];
    const int32_t ol = BiweaveQwen3AudioConfig::conv3_chunk_out_len(ml);
    plan.chunk_out_lens[static_cast<size_t>(i)] = ol;
    max_m = std::max(max_m, ml);
    max_o = std::max(max_o, ol);
    total_o += ol;
  }
  plan.max_chunk_mel = max_m;
  plan.max_chunk_out = max_o;
  plan.total_out_tokens = total_o;

  const int32_t chunks_per_win = std::max<int32_t>(1, cfg.n_window_infer / chunk_sz);
  const int32_t win_aftercnn = std::max<int32_t>(1, max_o * chunks_per_win);
  plan.cu_seqlens.push_back(0);
  int32_t acc = 0;
  int32_t rem = total_o;
  while (rem > 0) {
    const int32_t step = std::min(win_aftercnn, rem);
    acc += step;
    plan.cu_seqlens.push_back(acc);
    rem -= step;
  }
  return plan;
}

// Exact Whisper / Qwen3-ASR SinusoidsPositionEmbedding table: [length, channels].
[[nodiscard]] inline std::vector<float> build_sinusoids_pos_embed(
    int32_t length,
    int32_t channels,
    float max_timescale = 10000.0f) {
  std::vector<float> out(static_cast<size_t>(length) * static_cast<size_t>(channels), 0.0f);
  if (length <= 0 || channels <= 0 || (channels % 2) != 0) return out;
  const int32_t half = channels / 2;
  const double log_inc = std::log(static_cast<double>(max_timescale)) /
                         static_cast<double>(std::max<int32_t>(1, half - 1));
  std::vector<double> inv_ts(static_cast<size_t>(half), 0.0);
  for (int32_t k = 0; k < half; ++k) {
    inv_ts[static_cast<size_t>(k)] = std::exp(-log_inc * static_cast<double>(k));
  }
  for (int32_t t = 0; t < length; ++t) {
    float* row = out.data() + static_cast<size_t>(t) * static_cast<size_t>(channels);
    for (int32_t k = 0; k < half; ++k) {
      const double angle = static_cast<double>(t) * inv_ts[static_cast<size_t>(k)];
      row[k] = static_cast<float>(std::sin(angle));
      row[half + k] = static_cast<float>(std::cos(angle));
    }
  }
  return out;
}

namespace mel_detail {

[[nodiscard]] inline double hz_to_mel_slaney(double freq_hz) noexcept {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (freq_hz >= min_log_hz) {
    return min_log_mel + std::log(freq_hz / min_log_hz) / logstep;
  }
  return freq_hz / f_sp;
}

[[nodiscard]] inline double mel_to_hz_slaney(double mel) noexcept {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (mel >= min_log_mel) {
    return min_log_hz * std::exp(logstep * (mel - min_log_mel));
  }
  return f_sp * mel;
}

// Builds Slaney-normalized Whisper mel filterbank [num_mel_bins, n_fft/2 + 1].
[[nodiscard]] inline std::vector<float> build_whisper_mel_filters(
    int32_t num_mel_bins = 128,
    int32_t n_fft = 400,
    int32_t sample_rate_hz = 16000) {
  const int32_t n_freqs = n_fft / 2 + 1;
  std::vector<float> filters(static_cast<size_t>(num_mel_bins) * static_cast<size_t>(n_freqs), 0.0f);
  const double f_min = 0.0;
  const double f_max = static_cast<double>(sample_rate_hz) * 0.5;
  const double mel_min = hz_to_mel_slaney(f_min);
  const double mel_max = hz_to_mel_slaney(f_max);

  std::vector<double> filter_freqs(static_cast<size_t>(num_mel_bins) + 2u, 0.0);
  for (int32_t i = 0; i < num_mel_bins + 2; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(num_mel_bins + 1);
    filter_freqs[static_cast<size_t>(i)] = mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min));
  }

  std::vector<double> fft_freqs(static_cast<size_t>(n_freqs), 0.0);
  for (int32_t k = 0; k < n_freqs; ++k) {
    fft_freqs[static_cast<size_t>(k)] =
        (static_cast<double>(sample_rate_hz) * 0.5) *
        (static_cast<double>(k) / static_cast<double>(n_freqs - 1));
  }

  for (int32_t m = 0; m < num_mel_bins; ++m) {
    const double f_left = filter_freqs[static_cast<size_t>(m)];
    const double f_center = filter_freqs[static_cast<size_t>(m + 1)];
    const double f_right = filter_freqs[static_cast<size_t>(m + 2)];
    const double enorm = 2.0 / std::max(1e-12, f_right - f_left);
    float* row = filters.data() + static_cast<size_t>(m) * static_cast<size_t>(n_freqs);
    for (int32_t k = 0; k < n_freqs; ++k) {
      const double f = fft_freqs[static_cast<size_t>(k)];
      const double down = (f - f_left) / std::max(1e-12, f_center - f_left);
      const double up = (f_right - f) / std::max(1e-12, f_right - f_center);
      const double w = std::max(0.0, std::min(down, up)) * enorm;
      row[k] = static_cast<float>(w);
    }
  }
  return filters;
}

}  // namespace mel_detail

struct BiweaveLogMelSpectrogram {
  int32_t num_mel_bins = 128;
  int32_t num_frames = 0;
  // Layout: [num_mel_bins, num_frames] row-major (mel bin outer, time frame inner)
  std::vector<float> data;
};

// Pure-C++20 WhisperFeatureExtractor-compatible 128-bin log-mel extractor for 16 kHz mono PCM.
[[nodiscard]] inline BiweaveLogMelSpectrogram compute_whisper_log_mel_128(
    std::span<const float> pcm_16khz,
    const BiweaveQwen3AudioConfig& cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
  BiweaveLogMelSpectrogram out;
  out.num_mel_bins = cfg.num_mel_bins;
  if (pcm_16khz.empty()) return out;

  const int32_t n_fft = cfg.n_fft;        // 400
  const int32_t hop = cfg.hop_length;     // 160
  const int32_t pad = n_fft / 2;          // 200
  const int32_t n_freqs = n_fft / 2 + 1;  // 201
  const int32_t n_samples = static_cast<int32_t>(pcm_16khz.size());

  // Reflect-pad signal on both sides by n_fft/2 (matching torch.stft center=True)
  std::vector<float> padded(static_cast<size_t>(n_samples + 2 * pad), 0.0f);
  auto reflect_idx = [n_samples](int32_t idx) noexcept -> int32_t {
    if (n_samples <= 1) return 0;
    while (idx < 0 || idx >= n_samples) {
      if (idx < 0) idx = -idx;
      if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
    }
    return idx;
  };
  for (int32_t i = 0; i < n_samples + 2 * pad; ++i) {
    padded[static_cast<size_t>(i)] = pcm_16khz[static_cast<size_t>(reflect_idx(i - pad))];
  }

  // Whisper drops the final frame (matches stft[..., :-1])
  const int32_t total_frames = std::max<int32_t>(1, ((n_samples + 2 * pad - n_fft) / hop));
  out.num_frames = total_frames;
  out.data.assign(static_cast<size_t>(cfg.num_mel_bins) * static_cast<size_t>(total_frames), 0.0f);

  // Periodic Hann window (matching torch.hann_window(n_fft, periodic=True))
  constexpr double kTwoPi = 6.28318530717958647692;
  std::vector<float> hann(static_cast<size_t>(n_fft), 0.0f);
  for (int32_t n = 0; n < n_fft; ++n) {
    hann[static_cast<size_t>(n)] =
        static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft)));
  }

  // Precompute DFT trig table [n_freqs, n_fft] (201 * 400 = 80k floats, ~320 KB)
  std::vector<float> cos_tab(static_cast<size_t>(n_freqs) * static_cast<size_t>(n_fft), 0.0f);
  std::vector<float> sin_tab(static_cast<size_t>(n_freqs) * static_cast<size_t>(n_fft), 0.0f);
  for (int32_t k = 0; k < n_freqs; ++k) {
    const double base = kTwoPi * static_cast<double>(k) / static_cast<double>(n_fft);
    float* cr = cos_tab.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
    float* sr = sin_tab.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
    for (int32_t n = 0; n < n_fft; ++n) {
      const double a = base * static_cast<double>(n);
      cr[n] = static_cast<float>(std::cos(a));
      sr[n] = static_cast<float>(std::sin(a));
    }
  }

  const auto filters = mel_detail::build_whisper_mel_filters(cfg.num_mel_bins, n_fft, cfg.sample_rate_hz);
  std::vector<float> frame_buf(static_cast<size_t>(n_fft), 0.0f);
  std::vector<float> mag2(static_cast<size_t>(n_freqs), 0.0f);
  float max_log_mel = -1e30f;

  for (int32_t t = 0; t < total_frames; ++t) {
    const int32_t off = t * hop;
    for (int32_t n = 0; n < n_fft; ++n) {
      frame_buf[static_cast<size_t>(n)] =
          padded[static_cast<size_t>(off + n)] * hann[static_cast<size_t>(n)];
    }
    for (int32_t k = 0; k < n_freqs; ++k) {
      const float* cr = cos_tab.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
      const float* sr = sin_tab.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
      float re = 0.0f;
      float im = 0.0f;
      for (int32_t n = 0; n < n_fft; ++n) {
        const float x = frame_buf[static_cast<size_t>(n)];
        re += x * cr[n];
        im -= x * sr[n];
      }
      mag2[static_cast<size_t>(k)] = re * re + im * im;
    }
    for (int32_t m = 0; m < cfg.num_mel_bins; ++m) {
      const float* frow = filters.data() + static_cast<size_t>(m) * static_cast<size_t>(n_freqs);
      float e = 0.0f;
      for (int32_t k = 0; k < n_freqs; ++k) {
        e += frow[k] * mag2[static_cast<size_t>(k)];
      }
      const float lm = std::log10(std::max(1e-10f, e));
      out.data[static_cast<size_t>(m) * static_cast<size_t>(total_frames) + static_cast<size_t>(t)] = lm;
      if (lm > max_log_mel) max_log_mel = lm;
    }
  }

  const float floor_val = max_log_mel - 8.0f;
  for (float& v : out.data) {
    v = (std::max(v, floor_val) + 4.0f) * 0.25f;
  }
  return out;
}

// Precomputed 16 kHz periodic-Hann DFT + Slaney-128 Mel tables for GPU STFT+Mel slabs.
struct WhisperStftTablesF32 {
  int32_t n_fft = 400;
  int32_t hop_length = 160;
  int32_t n_freqs = 201;
  int32_t num_mel_bins = 128;
  std::vector<float> w_cos;        // [201, 400] hann[n] * cos(2*pi*k*n/400)
  std::vector<float> w_sin;        // [201, 400] -hann[n] * sin(2*pi*k*n/400)
  std::vector<float> mel_filters;  // [128, 201] Slaney mel weights
};

[[nodiscard]] inline WhisperStftTablesF32 build_whisper_stft_tables_f32(
    const BiweaveQwen3AudioConfig& cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
  WhisperStftTablesF32 out;
  out.n_fft = cfg.n_fft;
  out.hop_length = cfg.hop_length;
  out.n_freqs = cfg.n_fft / 2 + 1;
  out.num_mel_bins = cfg.num_mel_bins;

  constexpr double kTwoPi = 6.28318530717958647692;
  std::vector<double> hann(static_cast<size_t>(out.n_fft), 0.0);
  for (int32_t n = 0; n < out.n_fft; ++n) {
    hann[static_cast<size_t>(n)] =
        0.5 - 0.5 * std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(out.n_fft));
  }

  out.w_cos.assign(static_cast<size_t>(out.n_freqs) * static_cast<size_t>(out.n_fft), 0.0f);
  out.w_sin.assign(static_cast<size_t>(out.n_freqs) * static_cast<size_t>(out.n_fft), 0.0f);
  for (int32_t k = 0; k < out.n_freqs; ++k) {
    const double base = kTwoPi * static_cast<double>(k) / static_cast<double>(out.n_fft);
    float* cr = out.w_cos.data() + static_cast<size_t>(k) * static_cast<size_t>(out.n_fft);
    float* sr = out.w_sin.data() + static_cast<size_t>(k) * static_cast<size_t>(out.n_fft);
    for (int32_t n = 0; n < out.n_fft; ++n) {
      const double a = base * static_cast<double>(n);
      const double hn = hann[static_cast<size_t>(n)];
      cr[n] = static_cast<float>(hn * std::cos(a));
      sr[n] = static_cast<float>(-hn * std::sin(a));
    }
  }
  out.mel_filters =
      mel_detail::build_whisper_mel_filters(out.num_mel_bins, out.n_fft, cfg.sample_rate_hz);
  return out;
}

}  // namespace kps::keel::biweave_audio
