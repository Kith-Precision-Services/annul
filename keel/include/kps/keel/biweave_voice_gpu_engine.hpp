// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Native GPU Biweave Voice Engine
// (Qwen3-TTS-12Hz-1.7B Talker 28L + Code Predictor 5L + 12.5 Hz Streaming Causal Codec Decoder).
//
// Runs 100% natively on Catalyst-CUDA (`sm_86`) and Catalyst-AQL (`gfx1151`/`gfx1201`)
// via `biweave_gpu::detail::DiscreteGpuDriver` with zero `libcudart`/`libcublas`/HIP runtime
// dependencies, zero CPU fallback on hot paths, and static graph capture (`CUgraph` /
// `PrebakedAqlSequence`) for 1-token Talker + 15-step Code Predictor decode.

#pragma once

#include "kps/keel/biweave_gpu_engine.hpp"
#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_voice_shelf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::biweave_voice {

struct BiweaveVoiceOptions {
  std::string talker_gguf_path;
  std::string codec_gguf_path;
  std::string vocab_dir;          // directory holding vocab.json and merges.txt
  std::string voice_shelf_dir;    // directory holding *.voice shelf files
  std::string voice_module_path;  // biweave_voice_sm86.cubin / biweave_voice_gfx1151.hsaco
  biweave_gpu::BiweaveGpuOptions gpu{};
};

struct VoiceSynthesizeRequest {
  std::string input;
  std::string voice = "anna";
  std::string language = "english";
  VoiceManner manner{};
  VoiceReading reading{};
  bool apply_bright = true;
  bool apply_edges = true;
  bool apply_even = true;
  bool split_breaths = true;
  bool greedy = false;  // when true, forces temperature = 0.0 on first & rest
};

struct VoiceSynthesizeResult {
  std::vector<float> pcm_f32;
  std::vector<VoiceFrame> frames;
  double ttfa_ms = 0.0;
  double first_audio_ms = 0.0;
  double total_ms = 0.0;
  double prompt_ms = 0.0;
  double prefill_ms = 0.0;
  double talker_ms = 0.0;
  double cp_ms = 0.0;
  double codec_ms = 0.0;
  double audio_seconds = 0.0;
  double rtf = 0.0;
  uint32_t breaths = 0u;
  uint32_t retries = 0u;
};

#if defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)

class BiweaveVoiceGpuEngine {
 public:
  // Talker (28L) & Code Predictor (5L) geometry
  static constexpr int32_t kTalkerLayers = 28;
  static constexpr int32_t kTalkerHidden = 2048;
  static constexpr int32_t kTalkerInner = 6144;
  static constexpr int32_t kTalkerHeads = 16;
  static constexpr int32_t kTalkerKvHeads = 8;
  static constexpr int32_t kTalkerHeadDim = 128;
  static constexpr float kTalkerEps = 1e-6f;
  static constexpr double kTalkerTheta = 1000000.0;
  static constexpr int32_t kTalkerKvCap = 1024;
  static constexpr int32_t kTalkerMaxPrefillChunk = 256;

  static constexpr int32_t kTextVocab = 151936;
  static constexpr int32_t kSoundVocab = 3072;
  static constexpr int32_t kSoundPad = 2148;
  static constexpr int32_t kSoundBos = 2149;
  static constexpr int32_t kSoundEos = 2150;
  static constexpr int32_t kThink = 2154;
  static constexpr int32_t kNoThink = 2155;
  static constexpr int32_t kThinkBos = 2156;
  static constexpr int32_t kThinkEos = 2157;

  static constexpr uint32_t kTokImStart = 151644u;
  static constexpr uint32_t kTokImEnd = 151645u;
  static constexpr uint32_t kTokAssistant = 77091u;
  static constexpr uint32_t kTokNewline = 198u;
  static constexpr uint32_t kTokUser = 872u;
  static constexpr uint32_t kTokTtsPad = 151671u;
  static constexpr uint32_t kTokTtsBos = 151672u;
  static constexpr uint32_t kTokTtsEos = 151673u;

  static constexpr int32_t kCpLayers = 5;
  static constexpr int32_t kCpHidden = 1024;
  static constexpr int32_t kCpInner = 3072;
  static constexpr int32_t kCpHeads = 16;
  static constexpr int32_t kCpKvHeads = 8;
  static constexpr int32_t kCpHeadDim = 128;
  static constexpr int32_t kCpKvCap = 32;

  // Codec Decoder (12.5 Hz -> 24 kHz) geometry
  static constexpr int32_t kBookDim = 256;
  static constexpr int32_t kCodecSmall = 512;
  static constexpr int32_t kCodecLatent = 1024;
  static constexpr int32_t kCodecWide = 1536;
  static constexpr int32_t kPtLayers = 8;
  static constexpr int32_t kPtHeads = 16;
  static constexpr int32_t kPtHeadDim = 64;
  static constexpr int32_t kPtInner = 1024;
  static constexpr int32_t kPtWindow = 72;
  static constexpr int32_t kPtKvCap = 128;  // ring buffer >= 72 + 32
  static constexpr float kPtEps = 1e-5f;
  static constexpr double kPtTheta = 10000.0;
  static constexpr int32_t kCodecMaxChunk = 8;  // <= 8 frames per GPU push

  BiweaveVoiceGpuEngine() = default;
  ~BiweaveVoiceGpuEngine() { shutdown(); }

  BiweaveVoiceGpuEngine(const BiweaveVoiceGpuEngine&) = delete;
  BiweaveVoiceGpuEngine& operator=(const BiweaveVoiceGpuEngine&) = delete;

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] bool gpu_active() const noexcept { return loaded_ && drv_.ready(); }
  [[nodiscard]] const char* active_backend_name() const noexcept {
    return biweave_gpu::biweave_gpu_backend_name(drv_.backend());
  }
  [[nodiscard]] const std::string& device_name() const noexcept { return drv_.device_name(); }
  [[nodiscard]] const VoiceShelf& shelf() const noexcept { return shelf_; }
  [[nodiscard]] bool graphs_enabled() const noexcept { return graphs_active_; }

  void shutdown() noexcept {
    if (drv_.ready()) {
      drv_.destroy_graph(talker_decode_graph_);
      for (auto& g : cp_step_graphs_) drv_.destroy_graph(g);
      for (auto& g : codec_chunk_graphs_) drv_.destroy_graph(g);
      drv_.free_buf(talker_w_buf_);
      drv_.free_buf(talker_kv_buf_);
      drv_.free_buf(talker_scratch_buf_);
      drv_.free_buf(cp_kv_buf_);
      drv_.free_buf(cp_scratch_buf_);
      drv_.free_buf(codec_w_buf_);
      drv_.free_buf(codec_state_buf_);
      drv_.free_buf(codec_scratch_buf_);
      drv_.shutdown();
    }
    talker_gguf_.reset();
    codec_gguf_.reset();
    warm_codec_cache_.clear();
    loaded_ = false;
    graphs_active_ = false;
  }

  [[nodiscard]] bool load(const BiweaveVoiceOptions& opts, std::string& err) {
    shutdown();
    if (opts.talker_gguf_path.empty() || opts.codec_gguf_path.empty()) {
      err = "BiweaveVoiceGpuEngine: talker_gguf_path and codec_gguf_path are required";
      return false;
    }

    // 1. Load optional voice shelf & BPE tokenizer
    if (!opts.voice_shelf_dir.empty()) {
      if (!shelf_.load_dir(opts.voice_shelf_dir, err)) return false;
    }
    if (!opts.vocab_dir.empty()) {
      if (!load_qwen2_bpe_from_dir(opts.vocab_dir, tokenizer_, err)) return false;
    }

    // 2. Initialize GPU driver with dedicated voice kernel module
    biweave_gpu::BiweaveGpuBackend target = opts.gpu.backend;
    if (target == biweave_gpu::BiweaveGpuBackend::Auto) {
      target = biweave_gpu::default_compiled_biweave_gpu_backend();
    }
    biweave_gpu::BiweaveGpuOptions vopts = opts.gpu;
    if (!opts.voice_module_path.empty()) {
      vopts.module_path = opts.voice_module_path;
    }
    if (!drv_.init(target, vopts, err)) {
      return false;
    }

    // 3. Load Talker + Code Predictor GGUF
    if (!load_talker_gguf(opts.talker_gguf_path, err)) {
      shutdown();
      return false;
    }

    // 4. Load Codec Decoder GGUF
    if (!load_codec_gguf(opts.codec_gguf_path, err)) {
      shutdown();
      return false;
    }

    // 5. Capture static Talker decode (M=1) and Code Predictor (n=0..14) graphs
    if (biweave_gpu::detail::biweave_graphs_enabled(opts.gpu.enable_graphs)) {
      std::string gerr;
      if (build_decode_graphs(gerr)) {
        graphs_active_ = true;
      } else {
        // Fall back cleanly to eager GPU dispatch if graph capture fails
        drv_.destroy_graph(talker_decode_graph_);
        for (auto& g : cp_step_graphs_) drv_.destroy_graph(g);
        graphs_active_ = false;
      }
    }

    loaded_ = true;
    return true;
  }

  // -------------------------------------------------------------------------
  // Direct Codec Decoder API (for exact parity testing: same codes -> same WAV)
  // -------------------------------------------------------------------------
  struct CodecStreamSnapshot {
    int32_t pt_pos = 0;
    std::vector<uint8_t> state_bytes;
  };

  [[nodiscard]] CodecStreamSnapshot make_empty_codec_stream() const {
    CodecStreamSnapshot snap;
    snap.pt_pos = 0;
    snap.state_bytes.assign(codec_state_bytes_, 0u);
    return snap;
  }

  [[nodiscard]] bool codec_push(
      CodecStreamSnapshot& stream,
      std::span<const VoiceFrame> frames,
      std::vector<float>& out_samples,
      std::string& err) {
    out_samples.clear();
    if (!loaded_) {
      err = "BiweaveVoiceGpuEngine: not loaded";
      return false;
    }
    if (frames.empty()) return true;

    // Upload current stream state to GPU once, run in chunks <= kCodecMaxChunk, download updated state.
    if (stream.state_bytes.size() != codec_state_bytes_) {
      stream.state_bytes.assign(codec_state_bytes_, 0u);
    }
    if (!drv_.copy_h2d(codec_state_buf_.va, codec_state_buf_, 0u,
                       stream.state_bytes.data(), codec_state_bytes_, err)) {
      return false;
    }

    out_samples.reserve(frames.size() * kVoiceHop);
    for (size_t off = 0u; off < frames.size(); off += static_cast<size_t>(kCodecMaxChunk)) {
      const size_t n = std::min(static_cast<size_t>(kCodecMaxChunk), frames.size() - off);
      std::vector<float> chunk_wav;
      if (!codec_push_on_gpu(stream.pt_pos, frames.subspan(off, n), chunk_wav, err)) {
        return false;
      }
      out_samples.insert(out_samples.end(), chunk_wav.begin(), chunk_wav.end());
    }

    if (!drv_.copy_d2h(stream.state_bytes.data(), codec_state_buf_.va, codec_state_buf_, 0u,
                       codec_state_bytes_, err)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool decode_frames(
      std::span<const VoiceFrame> frames,
      std::vector<float>& out_samples,
      std::string& err,
      bool apply_bright = false) {
    auto st = make_empty_codec_stream();
    if (!codec_push(st, frames, out_samples, err)) return false;
    if (apply_bright) {
      VoiceBright br;
      br.push(out_samples);
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // End-to-End Speech Synthesis (Telling loop: breaths + retry + Bright + Edges + Even)
  // -------------------------------------------------------------------------
  [[nodiscard]] bool synthesize(
      const VoiceSynthesizeRequest& req,
      VoiceSynthesizeResult& out,
      std::string& err) {
    out = VoiceSynthesizeResult{};
    if (!loaded_) {
      err = "BiweaveVoiceGpuEngine: not loaded";
      return false;
    }
    if (!tokenizer_.encode_ready) {
      err = "BiweaveVoiceGpuEngine: BPE tokenizer not loaded (pass --biweave-voice-vocab)";
      return false;
    }

    VoiceProfile voice;
    if (!shelf_.resolve(req.voice, voice, err)) return false;

    const auto t_start = std::chrono::steady_clock::now();
    bool ttfa_recorded = false;
    bool first_audio_recorded = false;

    // 1. Obtain or compute warmed codec stream state for this voice's reference clip
    CodecStreamSnapshot warm_stream;
    if (!voice.said_frames.empty()) {
      auto it = warm_codec_cache_.find(voice.sha256);
      if (it != warm_codec_cache_.end()) {
        warm_stream = it->second;
      } else {
        warm_stream = make_empty_codec_stream();
        std::vector<float> discard;
        const auto tc0 = std::chrono::steady_clock::now();
        if (!codec_push(warm_stream, voice.said_frames, discard, err)) return false;
        out.codec_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tc0)
                            .count();
        if (!voice.sha256.empty()) {
          warm_codec_cache_[voice.sha256] = warm_stream;
        }
      }
    } else {
      warm_stream = make_empty_codec_stream();
    }

    // 2. Apply reading rules (`read.rs` b5c5fc2bb) and split into breaths (`breath.rs`)
    const std::string spoken_text = normalize_voice_reading(req.input, req.language, req.reading);
    const bool use_even = req.apply_even && req.reading.loudness;
    std::vector<VoiceBreath> breath_list;
    if (req.split_breaths) {
      breath_list = split_voice_breaths(spoken_text);
    } else {
      std::string trimmed = detail::trim_str(spoken_text);
      if (!trimmed.empty()) breath_list.push_back(VoiceBreath{std::move(trimmed), 0.0});
    }
    if (breath_list.empty()) {
      err = "voice: nothing to say";
      return false;
    }
    out.breaths = static_cast<uint32_t>(breath_list.size());

    VoiceEven even_cur{};
    VoiceEven even_saved{};

    for (uint64_t nth = 0u; nth < breath_list.size(); ++nth) {
      const auto& b = breath_list[static_cast<size_t>(nth)];
      const VoiceBounds bounds = VoiceBounds::of(b.text);
      bool breath_done = false;
      std::string last_why;

      for (uint64_t tries = 0u; tries < kVoiceMaxTries; ++tries) {
        VoiceManner manner = req.manner;
        if (req.greedy) {
          manner.first.temperature = 0.0f;
          manner.rest.temperature = 0.0f;
        }
        manner.seed = req.manner.seed + nth * 1000003ull + tries * 0x9e3779b97f4a7c15ull;

        std::vector<float> prompt_rows;
        std::vector<std::vector<float>> ahead_words;
        const auto tp0 = std::chrono::steady_clock::now();
        if (!build_prompt(b.text, voice, req.language, prompt_rows, ahead_words, err)) {
          return false;
        }
        out.prompt_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - tp0)
                             .count();

        // Prefill talker prompt on GPU
        const auto tt0 = std::chrono::steady_clock::now();
        int32_t kv_pos = 0;
        std::vector<float> logits(static_cast<size_t>(kSoundVocab));
        if (!talker_prefill(prompt_rows, kv_pos, logits, err)) return false;
        out.prefill_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - tt0)
                              .count();

        ChaCha20Rng rng(manner.seed);
        std::vector<bool> used(kVoiceCodes, false);
        std::vector<VoiceFrame> b_frames;
        std::vector<float> b_pcm;
        VoiceBright bright{};
        VoiceEdges edges{};
        even_cur = even_saved;
        size_t sent = 0u;
        size_t ahead_idx = 0u;

        // Upload warmed codec state for this breath
        int32_t pt_pos = warm_stream.pt_pos;
        if (!drv_.copy_h2d(codec_state_buf_.va, codec_state_buf_, 0u,
                           warm_stream.state_bytes.data(), codec_state_bytes_, err)) {
          return false;
        }

        bool lost_breath = false;
        while (true) {
          // Sample first code (exact talk.rs::first_codes)
          for (size_t c = 0u; c < kVoiceCodes; ++c) {
            if (used[c]) {
              logits[c] = (logits[c] < 0.0f) ? (logits[c] * manner.repeat) : (logits[c] / manner.repeat);
            }
          }
          const float end_logit = (b_frames.size() < 2u) ? -std::numeric_limits<float>::infinity()
                                                         : logits[static_cast<size_t>(kSoundEos)];
          for (size_t c = kVoiceCodes; c < static_cast<size_t>(kSoundVocab); ++c) {
            logits[c] = -std::numeric_limits<float>::infinity();
          }
          logits[static_cast<size_t>(kSoundEos)] = end_logit;
          const size_t first = voice_draw(logits, manner.first, rng);
          const bool ended = (first == static_cast<size_t>(kSoundEos));

          if (!ended) {
            if (b_frames.size() >= manner.max_frames) {
              lost_breath = true;
              last_why = "exceeded max_frames";
              break;
            }
            used[first] = true;
            VoiceFrame f{};
            f[0] = static_cast<uint16_t>(first);

            // Run 15 Code Predictor sub-steps on GPU
            const auto tcp0 = std::chrono::steady_clock::now();
            if (!run_code_predictor(f, manner.rest, rng, err)) return false;
            const auto tcp1 = std::chrono::steady_clock::now();
            out.cp_ms += std::chrono::duration<double, std::milli>(tcp1 - tcp0).count();

            // Build next Talker input row: word_row + sum(16 code embeddings)
            std::vector<float> next_row = (ahead_idx < ahead_words.size())
                                              ? ahead_words[ahead_idx++]
                                              : pad_word_row_;
            add_frame_embeddings_host(f, next_row);

            // Run 1 Talker decode step on GPU (updates hidden -> cp_x[0] & computes next logits)
            if (kv_pos >= kTalkerKvCap) {
              lost_breath = true;
              last_why = "talker KV cap reached";
              break;
            }
            const auto tdec0 = std::chrono::steady_clock::now();
            if (!talker_decode_step(next_row, kv_pos, logits, err)) return false;
            out.talker_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tdec0)
                                 .count();
            b_frames.push_back(f);
          }

          // Check Bounds / circling (only when split_breaths enabled)
          if (req.split_breaths) {
            if (const char* why = bounds.lost(b_frames, ended)) {
              lost_breath = true;
              last_why = why;
              break;
            }
          }

          // Decode waiting frames in streaming chunks (exact run_after ramp!)
          if (ended || (b_frames.size() - sent) >= voice_run_after(sent)) {
            if (sent < b_frames.size()) {
              const auto tc0 = std::chrono::steady_clock::now();
              std::vector<float> x_wav;
              const size_t total_wait = b_frames.size() - sent;
              for (size_t off = 0u; off < total_wait; off += static_cast<size_t>(kCodecMaxChunk)) {
                const size_t n = std::min(static_cast<size_t>(kCodecMaxChunk), total_wait - off);
                std::vector<float> part;
                if (!codec_push_on_gpu(
                        pt_pos,
                        std::span<const VoiceFrame>(b_frames.data() + sent + off, n),
                        part, err)) {
                  return false;
                }
                x_wav.insert(x_wav.end(), part.begin(), part.end());
              }
              out.codec_ms += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - tc0)
                                  .count();
              if (req.apply_bright) bright.push(x_wav);
              if (!first_audio_recorded && !x_wav.empty()) {
                out.first_audio_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - t_start)
                                         .count();
                first_audio_recorded = true;
              }
              sent = b_frames.size();
              std::vector<float> clean = req.apply_edges ? edges.push(x_wav) : std::move(x_wav);
              if (use_even && !clean.empty()) even_cur.push(clean);
              if (!ttfa_recorded && !clean.empty()) {
                out.ttfa_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
                ttfa_recorded = true;
              }
              b_pcm.insert(b_pcm.end(), clean.begin(), clean.end());
            }
          }

          if (ended) {
            if (req.apply_edges) {
              std::vector<float> tail = edges.end(b.rest_s);
              if (use_even && !tail.empty()) even_cur.push(tail);
              b_pcm.insert(b_pcm.end(), tail.begin(), tail.end());
            }
            out.frames.insert(out.frames.end(), b_frames.begin(), b_frames.end());
            out.pcm_f32.insert(out.pcm_f32.end(), b_pcm.begin(), b_pcm.end());
            even_saved = even_cur;
            breath_done = true;
            break;
          }
        }

        if (breath_done) break;
        if (lost_breath) ++out.retries;
      }

      if (!breath_done) {
        err = "voice: breath failed after retries: " + last_why;
        return false;
      }
    }

    out.total_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_start)
                       .count();
    if (!ttfa_recorded) out.ttfa_ms = out.total_ms;
    out.audio_seconds = static_cast<double>(out.pcm_f32.size()) / static_cast<double>(kVoiceSampleRate);
    out.rtf = (out.audio_seconds > 1e-6) ? ((out.total_ms / 1000.0) / out.audio_seconds) : 0.0;
    return true;
  }

 private:
  using GpuPtr = biweave_gpu::detail::GpuPtr;
  using DiscreteGpuAlloc = biweave_gpu::detail::DiscreteGpuAlloc;
  using DiscreteGpuDriver = biweave_gpu::detail::DiscreteGpuDriver;
  using DiscretePrebakedGraph = biweave_gpu::detail::DiscretePrebakedGraph;

  struct LayerWeightsGpu {
    uint64_t norm_in = 0ull;
    uint64_t q = 0ull, k = 0ull, v = 0ull, o = 0ull;
    uint64_t q_norm = 0ull, k_norm = 0ull;
    uint64_t norm_mid = 0ull;
    uint64_t gate = 0ull, up = 0ull, down = 0ull;
    uint64_t scale_attn = 0ull, scale_mlp = 0ull;  // codec pre_transformer only
  };

  struct ConvWeightsGpu {
    uint64_t w = 0ull;
    uint64_t b = 0ull;
    int32_t inp = 0;
    int32_t out = 0;
    int32_t taps = 0;
    int32_t dilation = 1;
    int32_t up = 1;
    int32_t reach = 0;
    size_t past_off = 0u;  // byte offset inside codec_state_buf_
  };

  struct SnakeWeightsGpu {
    uint64_t a = 0ull;
    uint64_t depth = 0ull;
    int32_t dim = 0;
  };

  struct LiftWeightsGpu {
    ConvWeightsGpu up{};
    uint64_t dw_w = 0ull, dw_b = 0ull;
    size_t dw_past_off = 0u;
    uint64_t ln_w = 0ull, ln_b = 0ull;
    uint64_t pw1_w = 0ull, pw1_b = 0ull;
    uint64_t pw2_w = 0ull, pw2_b = 0ull;
    uint64_t gamma = 0ull;
  };

  struct ResidualWeightsGpu {
    SnakeWeightsGpu act1{};
    ConvWeightsGpu conv1{};
    SnakeWeightsGpu act2{};
    ConvWeightsGpu conv2{};
  };

  struct RiseWeightsGpu {
    SnakeWeightsGpu act{};
    ConvWeightsGpu up{};
    std::array<ResidualWeightsGpu, 3> units{};
  };

  // --- Host-side embedding/projection helpers ---
  static void bf16_row_add_host(const uint16_t* table, int32_t cols, size_t row, float* dst) noexcept {
    const uint16_t* src = table + row * static_cast<size_t>(cols);
    for (int32_t c = 0; c < cols; ++c) {
      dst[c] += biweave_q8::bf16_to_f32(src[c]);
    }
  }

  static void q8_row_dequant_host(const uint8_t* table, int32_t cols, size_t row, float* dst) noexcept {
    const size_t nblk = static_cast<size_t>(cols) / 32u;
    const uint8_t* rp = table + row * nblk * 34u;
    for (size_t b = 0u; b < nblk; ++b) {
      const uint8_t* bp = rp + b * 34u;
      const float d = biweave_q8::f16_to_f32(biweave_q8::load_le16(bp));
      for (size_t j = 0u; j < 32u; ++j) {
        dst[b * 32u + j] = d * static_cast<float>(static_cast<int8_t>(bp[2u + j]));
      }
    }
  }

  static void bf16_matvec_bias_host(
      const uint16_t* W, const uint16_t* bias, int32_t out_d, int32_t in_d,
      const float* x, float* y) noexcept {
    for (int32_t r = 0; r < out_d; ++r) {
      const uint16_t* wr = W + static_cast<size_t>(r) * static_cast<size_t>(in_d);
      float acc = bias ? biweave_q8::bf16_to_f32(bias[r]) : 0.0f;
      for (int32_t c = 0; c < in_d; ++c) {
        acc += biweave_q8::bf16_to_f32(wr[c]) * x[c];
      }
      y[r] = acc;
    }
  }

  [[nodiscard]] std::vector<std::vector<float>> project_word_ids(std::span<const uint32_t> ids) const {
    std::vector<std::vector<float>> out(ids.size(), std::vector<float>(kTalkerHidden, 0.0f));
    std::vector<float> tmp_in(kTalkerHidden, 0.0f);
    std::vector<float> tmp_mid(kTalkerHidden, 0.0f);
    for (size_t i = 0u; i < ids.size(); ++i) {
      q8_row_dequant_host(host_text_emb_q8_, kTalkerHidden, ids[i], tmp_in.data());
      bf16_matvec_bias_host(host_tp_fc1_w_, host_tp_fc1_b_, kTalkerHidden, kTalkerHidden,
                            tmp_in.data(), tmp_mid.data());
      for (float& v : tmp_mid) v = v / (1.0f + std::exp(-v));
      bf16_matvec_bias_host(host_tp_fc2_w_, host_tp_fc2_b_, kTalkerHidden, kTalkerHidden,
                            tmp_mid.data(), out[i].data());
    }
    return out;
  }

  void add_frame_embeddings_host(const VoiceFrame& f, std::span<float> row) const noexcept {
    bf16_row_add_host(host_sound_emb_bf16_, kTalkerHidden, f[0], row.data());
    for (size_t n = 0u; n < kVoiceBooks - 1u; ++n) {
      bf16_row_add_host(host_cp_emb_bf16_[n], kTalkerHidden, f[n + 1u], row.data());
    }
  }

  [[nodiscard]] bool project_word_ids_gpu(
      std::span<const uint32_t> ids,
      std::vector<std::vector<float>>& out,
      std::string& err) {
    const int32_t M = static_cast<int32_t>(ids.size());
    out.assign(ids.size(), std::vector<float>(kTalkerHidden, 0.0f));
    if (M == 0) return true;

    const auto ceil_div = biweave_gpu::detail::ceil_div_u32;
    const uint64_t sb = talker_scratch_buf_.va;
    std::vector<float> chunk_buf(static_cast<size_t>(std::min(M, kTalkerMaxPrefillChunk)) * kTalkerHidden);

    for (int32_t off = 0; off < M; off += kTalkerMaxPrefillChunk) {
      const int32_t m = std::min(kTalkerMaxPrefillChunk, M - off);
      for (int32_t i = 0; i < m; ++i) {
        q8_row_dequant_host(host_text_emb_q8_, kTalkerHidden, ids[static_cast<size_t>(off + i)],
                            chunk_buf.data() + static_cast<size_t>(i) * kTalkerHidden);
      }
      const size_t bytes = static_cast<size_t>(m) * kTalkerHidden * sizeof(float);
      if (!drv_.copy_h2d(sb + ts_x_off_, talker_scratch_buf_, ts_x_off_, chunk_buf.data(), bytes, err)) {
        return false;
      }
      auto emit_tp = [&](auto& builder) -> bool {
        return builder.launch("k_voice_bf16_gemm_f32",
                              ceil_div(kTalkerHidden, 64), ceil_div(m, 64), 1u, 256u, 1u, 1u, true, err,
                              GpuPtr{sb + ts_x_off_}, GpuPtr{tp_fc1_w_va_}, GpuPtr{tp_fc1_b_va_},
                              GpuPtr{sb + ts_a_off_}, m, kTalkerHidden, kTalkerHidden, 1) &&
               builder.launch("k_voice_bf16_gemm_f32",
                              ceil_div(kTalkerHidden, 64), ceil_div(m, 64), 1u, 256u, 1u, 1u, true, err,
                              GpuPtr{sb + ts_a_off_}, GpuPtr{tp_fc2_w_va_}, GpuPtr{tp_fc2_b_va_},
                              GpuPtr{sb + ts_x_off_}, m, kTalkerHidden, kTalkerHidden, 0);
      };
      if (graphs_active_) {
        DiscretePrebakedGraph pg{};
        DiscreteGpuDriver::GraphBuilder gb(drv_, pg);
        const bool ok = gb.begin(err) && emit_tp(gb) && gb.finalize(err) && drv_.replay_graph(pg, err);
        drv_.destroy_graph(pg);
        if (!ok) return false;
      } else {
        DiscreteGpuDriver::EagerBuilder eb(drv_);
        if (!emit_tp(eb)) return false;
      }
      if (!drv_.copy_d2h(chunk_buf.data(), sb + ts_x_off_, talker_scratch_buf_, ts_x_off_, bytes, err)) {
        return false;
      }
      for (int32_t i = 0; i < m; ++i) {
        std::memcpy(out[static_cast<size_t>(off + i)].data(),
                    chunk_buf.data() + static_cast<size_t>(i) * kTalkerHidden,
                    kTalkerHidden * sizeof(float));
      }
    }
    return true;
  }

  [[nodiscard]] bool build_prompt(
      std::string_view text,
      const VoiceProfile& voice,
      std::string_view language,
      std::vector<float>& out_x,
      std::vector<std::vector<float>>& out_ahead,
      std::string& err) {
    out_x.clear();
    out_ahead.clear();
    const std::string trimmed = detail::trim_str(text);
    const auto text_u64 = kps::keel::tokenize(tokenizer_, trimmed, /*add_special=*/false, /*parse_special=*/false);
    if (text_u64.empty()) {
      err = "voice: nothing to say (0 tokens)";
      return false;
    }

    std::vector<uint32_t> ids;
    if (!voice.said_words.empty()) {
      const auto ref_u64 = kps::keel::tokenize(tokenizer_, detail::trim_str(voice.said_words), false, false);
      ids.reserve(ref_u64.size() + text_u64.size());
      for (uint64_t id : ref_u64) ids.push_back(static_cast<uint32_t>(id));
    }
    for (uint64_t id : text_u64) ids.push_back(static_cast<uint32_t>(id));

    const auto& special = cached_special_word_rows_;
    const auto& pad = special[3];
    const auto& bos = special[4];
    const auto& eos = special[5];

    // Role: IM_START, ASSISTANT, NEWLINE
    for (size_t i = 0u; i < 3u; ++i) {
      out_x.insert(out_x.end(), special[i].begin(), special[i].end());
    }

    // Language tag
    std::string lang_low;
    for (unsigned char c : language) lang_low.push_back(static_cast<char>(std::tolower(c)));
    std::vector<int32_t> tag;
    if (lang_low.empty() || lang_low == "auto") {
      tag = {kNoThink, kThinkBos, kThinkEos};
    } else {
      static constexpr std::array<std::pair<std::string_view, int32_t>, 10> kLangs = {{
          {"english", 2050}, {"german", 2053}, {"spanish", 2054}, {"chinese", 2055},
          {"japanese", 2058}, {"french", 2061}, {"korean", 2064}, {"russian", 2069},
          {"italian", 2070}, {"portuguese", 2071},
      }};
      int32_t lid = -1;
      for (const auto& [k, v] : kLangs) {
        if (lang_low == k) { lid = v; break; }
      }
      if (lid < 0) {
        err = "voice: unknown language '" + std::string(language) + "'";
        return false;
      }
      tag = {kThink, kThinkBos, lid, kThinkEos};
    }

    const size_t who = voice.speaker.empty() ? std::numeric_limits<size_t>::max() : tag.size();
    if (who == tag.size()) tag.push_back(0);
    tag.push_back(kSoundPad);

    for (size_t i = 0u; i < tag.size(); ++i) {
      std::vector<float> row = (i + 1u < tag.size()) ? pad : bos;
      if (i == who) {
        for (size_t c = 0u; c < kTalkerHidden; ++c) row[c] += voice.speaker[c];
      } else {
        bf16_row_add_host(host_sound_emb_bf16_, kTalkerHidden, static_cast<size_t>(tag[i]), row.data());
      }
      out_x.insert(out_x.end(), row.begin(), row.end());
    }

    // Sound track (SOUND_BOS + said_frames) beside words (Track::Beside)
    std::vector<std::vector<float>> words;
    if (!project_word_ids_gpu(ids, words, err)) return false;
    words.push_back(eos);

    const size_t n_sound = 1u + voice.said_frames.size();
    size_t w_cursor = 0u;
    for (size_t s = 0u; s < n_sound; ++s) {
      std::vector<float> row(kTalkerHidden, 0.0f);
      if (s == 0u) {
        bf16_row_add_host(host_sound_emb_bf16_, kTalkerHidden, kSoundBos, row.data());
      } else {
        add_frame_embeddings_host(voice.said_frames[s - 1u], row);
      }
      const auto& wrow = (w_cursor < words.size()) ? words[w_cursor++] : pad;
      for (size_t c = 0u; c < kTalkerHidden; ++c) row[c] += wrow[c];
      out_x.insert(out_x.end(), row.begin(), row.end());
    }
    while (w_cursor < words.size()) {
      out_ahead.push_back(std::move(words[w_cursor++]));
    }
    return true;
  }

  // --- GGUF Loading ---
  [[nodiscard]] bool load_talker_gguf(const std::string& path, std::string& err) {
    if (!talker_gguf_.open(path, err)) return false;

    auto req_t = [&](const std::string& name, uint32_t want_dt) -> const biweave_q8::GgufTensorInfo* {
      const auto* ti = talker_gguf_.find_tensor(name);
      if (!ti) {
        err = "BiweaveVoice(talker): missing tensor '" + name + "'";
        return nullptr;
      }
      if (ti->dtype != want_dt) {
        err = "BiweaveVoice(talker): tensor '" + name + "' has unexpected dtype " + std::to_string(ti->dtype);
        return nullptr;
      }
      return ti;
    };

    // Host mmap pointers
    const auto* te = req_t("talker.model.text_embedding.weight", biweave_q8::kGgufTypeQ8_0);
    const auto* fc1_w = req_t("talker.text_projection.linear_fc1.weight", biweave_q8::kGgufTypeBF16);
    const auto* fc1_b = req_t("talker.text_projection.linear_fc1.bias", biweave_q8::kGgufTypeBF16);
    const auto* fc2_w = req_t("talker.text_projection.linear_fc2.weight", biweave_q8::kGgufTypeBF16);
    const auto* fc2_b = req_t("talker.text_projection.linear_fc2.bias", biweave_q8::kGgufTypeBF16);
    const auto* se = req_t("talker.model.codec_embedding.weight", biweave_q8::kGgufTypeBF16);
    if (!te || !fc1_w || !fc1_b || !fc2_w || !fc2_b || !se) return false;

    host_text_emb_q8_ = te->data;
    host_tp_fc1_w_ = reinterpret_cast<const uint16_t*>(fc1_w->data);
    host_tp_fc1_b_ = reinterpret_cast<const uint16_t*>(fc1_b->data);
    host_tp_fc2_w_ = reinterpret_cast<const uint16_t*>(fc2_w->data);
    host_tp_fc2_b_ = reinterpret_cast<const uint16_t*>(fc2_b->data);
    host_sound_emb_bf16_ = reinterpret_cast<const uint16_t*>(se->data);

    for (size_t n = 0u; n < kVoiceBooks - 1u; ++n) {
      const auto* cpe = req_t("talker.code_predictor.model.codec_embedding." + std::to_string(n) + ".weight",
                              biweave_q8::kGgufTypeBF16);
      if (!cpe) return false;
      host_cp_emb_bf16_[n] = reinterpret_cast<const uint16_t*>(cpe->data);
    }

    // Precompute special + pad word rows once at load time
    const std::array<uint32_t, 6> spec_ids = {
        kTokImStart, kTokAssistant, kTokNewline, kTokTtsPad, kTokTtsBos, kTokTtsEos};
    cached_special_word_rows_ = project_word_ids(spec_ids);
    pad_word_row_ = cached_special_word_rows_[3];

    // Plan single contiguous GPU weight slab for Talker (28L) + CP (5L) + heads + inv_freq
    struct UploadItem {
      const void* src;
      size_t bytes;
      uint64_t* dst_va;
    };
    std::vector<UploadItem> items;
    size_t total_bytes = 0u;
    auto add_item = [&](const void* src, size_t bytes, uint64_t* dst_va) {
      total_bytes = biweave_gpu::detail::align256(total_bytes);
      items.push_back({src, bytes, dst_va});
      *dst_va = total_bytes;  // temporary offset
      total_bytes += bytes;
    };
    auto add_tensor = [&](const std::string& name, uint32_t want_dt, uint64_t* dst_va) -> bool {
      const auto* ti = req_t(name, want_dt);
      if (!ti) return false;
      add_item(ti->data, ti->byte_size, dst_va);
      return true;
    };

    for (int32_t l = 0; l < kTalkerLayers; ++l) {
      const std::string p = "talker.model.layers." + std::to_string(l) + ".";
      auto& lw = talker_layers_[static_cast<size_t>(l)];
      if (!add_tensor(p + "input_layernorm.weight", biweave_q8::kGgufTypeBF16, &lw.norm_in) ||
          !add_tensor(p + "self_attn.q_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.q) ||
          !add_tensor(p + "self_attn.k_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.k) ||
          !add_tensor(p + "self_attn.v_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.v) ||
          !add_tensor(p + "self_attn.o_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.o) ||
          !add_tensor(p + "self_attn.q_norm.weight", biweave_q8::kGgufTypeBF16, &lw.q_norm) ||
          !add_tensor(p + "self_attn.k_norm.weight", biweave_q8::kGgufTypeBF16, &lw.k_norm) ||
          !add_tensor(p + "post_attention_layernorm.weight", biweave_q8::kGgufTypeBF16, &lw.norm_mid) ||
          !add_tensor(p + "mlp.gate_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.gate) ||
          !add_tensor(p + "mlp.up_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.up) ||
          !add_tensor(p + "mlp.down_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.down)) {
        return false;
      }
    }
    if (!add_tensor("talker.model.norm.weight", biweave_q8::kGgufTypeBF16, &talker_final_norm_va_) ||
        !add_tensor("talker.codec_head.weight", biweave_q8::kGgufTypeBF16, &talker_head_va_) ||
        !add_tensor("talker.text_projection.linear_fc1.weight", biweave_q8::kGgufTypeBF16, &tp_fc1_w_va_) ||
        !add_tensor("talker.text_projection.linear_fc1.bias", biweave_q8::kGgufTypeBF16, &tp_fc1_b_va_) ||
        !add_tensor("talker.text_projection.linear_fc2.weight", biweave_q8::kGgufTypeBF16, &tp_fc2_w_va_) ||
        !add_tensor("talker.text_projection.linear_fc2.bias", biweave_q8::kGgufTypeBF16, &tp_fc2_b_va_)) {
      return false;
    }

    for (int32_t l = 0; l < kCpLayers; ++l) {
      const std::string p = "talker.code_predictor.model.layers." + std::to_string(l) + ".";
      auto& lw = cp_layers_[static_cast<size_t>(l)];
      if (!add_tensor(p + "input_layernorm.weight", biweave_q8::kGgufTypeBF16, &lw.norm_in) ||
          !add_tensor(p + "self_attn.q_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.q) ||
          !add_tensor(p + "self_attn.k_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.k) ||
          !add_tensor(p + "self_attn.v_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.v) ||
          !add_tensor(p + "self_attn.o_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.o) ||
          !add_tensor(p + "self_attn.q_norm.weight", biweave_q8::kGgufTypeBF16, &lw.q_norm) ||
          !add_tensor(p + "self_attn.k_norm.weight", biweave_q8::kGgufTypeBF16, &lw.k_norm) ||
          !add_tensor(p + "post_attention_layernorm.weight", biweave_q8::kGgufTypeBF16, &lw.norm_mid) ||
          !add_tensor(p + "mlp.gate_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.gate) ||
          !add_tensor(p + "mlp.up_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.up) ||
          !add_tensor(p + "mlp.down_proj.weight", biweave_q8::kGgufTypeQ8_0, &lw.down)) {
        return false;
      }
    }
    if (!add_tensor("talker.code_predictor.model.norm.weight", biweave_q8::kGgufTypeBF16, &cp_final_norm_va_) ||
        !add_tensor("talker.code_predictor.small_to_mtp_projection.weight", biweave_q8::kGgufTypeBF16, &cp_proj_w_va_) ||
        !add_tensor("talker.code_predictor.small_to_mtp_projection.bias", biweave_q8::kGgufTypeBF16, &cp_proj_b_va_)) {
      return false;
    }
    for (size_t n = 0u; n < kVoiceBooks - 1u; ++n) {
      if (!add_tensor("talker.code_predictor.lm_head." + std::to_string(n) + ".weight",
                      biweave_q8::kGgufTypeBF16, &cp_head_va_[n])) {
        return false;
      }
    }

    std::array<float, kTalkerHeadDim / 2> inv_freq{};
    for (int32_t i = 0; i < kTalkerHeadDim / 2; ++i) {
      inv_freq[static_cast<size_t>(i)] = static_cast<float>(
          std::pow(kTalkerTheta, -2.0 * static_cast<double>(i) / static_cast<double>(kTalkerHeadDim)));
    }
    add_item(inv_freq.data(), inv_freq.size() * sizeof(float), &talker_inv_freq_va_);

    if (!drv_.alloc(total_bytes, talker_w_buf_, err)) return false;
    for (auto& it : items) {
      const size_t off = static_cast<size_t>(*it.dst_va);
      *it.dst_va = talker_w_buf_.va + off;
      if (!drv_.copy_h2d(*it.dst_va, talker_w_buf_, off, it.src, it.bytes, err)) return false;
    }

    // Allocate Talker KV cache: [28, 2, 8, kTalkerKvCap, 128] F32
    const size_t t_kv_layer_floats = static_cast<size_t>(kTalkerKvHeads) *
                                     static_cast<size_t>(kTalkerKvCap) *
                                     static_cast<size_t>(kTalkerHeadDim);
    talker_kv_layer_bytes_ = t_kv_layer_floats * sizeof(float);
    if (!drv_.alloc(static_cast<size_t>(kTalkerLayers) * 2u * talker_kv_layer_bytes_,
                    talker_kv_buf_, err)) {
      return false;
    }

    // Allocate Talker scratch for up to kTalkerMaxPrefillChunk rows
    const size_t M = static_cast<size_t>(kTalkerMaxPrefillChunk);
    size_t s_off = 0u;
    auto alloc_s = [&](size_t bytes, size_t& out_off) {
      s_off = biweave_gpu::detail::align256(s_off);
      out_off = s_off;
      s_off += bytes;
    };
    alloc_s(M * kTalkerHidden * sizeof(float), ts_x_off_);
    alloc_s(M * kTalkerHidden * sizeof(float), ts_a_off_);
    alloc_s(M * kTalkerHeads * kTalkerHeadDim * sizeof(float), ts_q_off_);
    alloc_s(M * kTalkerKvHeads * kTalkerHeadDim * sizeof(float), ts_k_off_);
    alloc_s(M * kTalkerKvHeads * kTalkerHeadDim * sizeof(float), ts_v_off_);
    alloc_s(M * kTalkerHeads * kTalkerHeadDim * sizeof(float), ts_attn_off_);
    alloc_s(M * kTalkerInner * sizeof(float), ts_gate_off_);
    alloc_s(M * kTalkerInner * sizeof(float), ts_up_off_);
    alloc_s(static_cast<size_t>(kSoundVocab) * sizeof(float), ts_logits_off_);
    alloc_s(256u, ts_pos_off_);
    if (!drv_.alloc(s_off, talker_scratch_buf_, err)) return false;

    // Allocate CP KV cache: [5, 2, 8, kCpKvCap, 128] F32
    cp_kv_layer_bytes_ = static_cast<size_t>(kCpKvHeads) * static_cast<size_t>(kCpKvCap) *
                         static_cast<size_t>(kCpHeadDim) * sizeof(float);
    if (!drv_.alloc(static_cast<size_t>(kCpLayers) * 2u * cp_kv_layer_bytes_, cp_kv_buf_, err)) {
      return false;
    }

    // Allocate CP scratch (M <= 2)
    size_t c_off = 0u;
    auto alloc_c = [&](size_t bytes, size_t& out_off) {
      c_off = biweave_gpu::detail::align256(c_off);
      out_off = c_off;
      c_off += bytes;
    };
    alloc_c(2u * kTalkerHidden * sizeof(float), cs_xin_off_);
    alloc_c(2u * kCpHidden * sizeof(float), cs_x_off_);
    alloc_c(2u * kCpHidden * sizeof(float), cs_a_off_);
    alloc_c(2u * kCpHeads * kCpHeadDim * sizeof(float), cs_q_off_);
    alloc_c(2u * kCpKvHeads * kCpHeadDim * sizeof(float), cs_k_off_);
    alloc_c(2u * kCpKvHeads * kCpHeadDim * sizeof(float), cs_v_off_);
    alloc_c(2u * kCpHeads * kCpHeadDim * sizeof(float), cs_attn_off_);
    alloc_c(2u * kCpInner * sizeof(float), cs_gate_off_);
    alloc_c(2u * kCpInner * sizeof(float), cs_up_off_);
    alloc_c(kVoiceCodes * sizeof(float), cs_logits_off_);
    if (!drv_.alloc(c_off, cp_scratch_buf_, err)) return false;

    return true;
  }

  [[nodiscard]] bool load_codec_gguf(const std::string& path, std::string& err) {
    if (!codec_gguf_.open(path, err)) return false;

    auto read_f32 = [&](const std::string& name, size_t expected_elems, std::vector<float>& dst) -> bool {
      const auto* ti = codec_gguf_.find_tensor(name);
      if (!ti) {
        err = "BiweaveVoice(codec): missing tensor '" + name + "'";
        return false;
      }
      if (ti->dtype != biweave_q8::kGgufTypeF32 || ti->numel() != expected_elems) {
        err = "BiweaveVoice(codec): tensor '" + name + "' shape/dtype mismatch";
        return false;
      }
      dst.resize(expected_elems);
      std::memcpy(dst.data(), ti->data, expected_elems * sizeof(float));
      return true;
    };

    // 1. Pre-project all 16 codebooks onto host (exact codec.rs:149-155)
    for (size_t i = 0u; i < kVoiceBooks; ++i) {
      const std::string part = (i == 0u) ? "rvq_first" : "rvq_rest";
      const size_t n = (i == 0u) ? 0u : (i - 1u);
      const std::string cb = "decoder.quantizer." + part + ".vq.layers." + std::to_string(n) + "._codebook";
      std::vector<float> esum, usage, proj;
      if (!read_f32(cb + ".embedding_sum", kVoiceCodes * kBookDim, esum) ||
          !read_f32(cb + ".cluster_usage", kVoiceCodes, usage) ||
          !read_f32("decoder.quantizer." + part + ".output_proj.weight",
                    static_cast<size_t>(kCodecSmall) * static_cast<size_t>(kBookDim), proj)) {
        return false;
      }
      for (size_t c = 0u; c < kVoiceCodes; ++c) {
        const float denom = std::max(usage[c], 1e-5f);
        for (int32_t d = 0; d < kBookDim; ++d) {
          esum[c * kBookDim + static_cast<size_t>(d)] /= denom;
        }
      }
      auto& book_out = host_codec_books_[i];
      book_out.assign(kVoiceCodes * static_cast<size_t>(kCodecSmall), 0.0f);
      // proj is [out=512, in=256]
      for (size_t c = 0u; c < kVoiceCodes; ++c) {
        const float* raw_row = esum.data() + c * kBookDim;
        float* dst_row = book_out.data() + c * static_cast<size_t>(kCodecSmall);
        for (int32_t o = 0; o < kCodecSmall; ++o) {
          const float* pr = proj.data() + static_cast<size_t>(o) * static_cast<size_t>(kBookDim);
          float acc = 0.0f;
          for (int32_t d = 0; d < kBookDim; ++d) acc += pr[d] * raw_row[d];
          dst_row[o] = acc;
        }
      }
    }

    // 2. Gather & pre-transpose all GPU codec decoder weights into a staging host blob
    std::vector<std::vector<float>> owned_blobs;
    struct UploadItem {
      const float* src;
      size_t count;
      uint64_t* dst_va;
    };
    std::vector<UploadItem> items;
    size_t total_bytes = 0u;
    size_t state_off = 0u;

    // Reserve pre_transformer KV ring state at offset 0 of codec_state_buf_
    pt_kv_layer_bytes_ = static_cast<size_t>(kPtHeads) * static_cast<size_t>(kPtKvCap) *
                         static_cast<size_t>(kPtHeadDim) * sizeof(float);
    state_off = biweave_gpu::detail::align256(static_cast<size_t>(kPtLayers) * 2u * pt_kv_layer_bytes_);

    auto push_vec = [&](std::vector<float>&& v, uint64_t* dst_va) {
      total_bytes = biweave_gpu::detail::align256(total_bytes);
      *dst_va = total_bytes;
      const size_t cnt = v.size();
      owned_blobs.push_back(std::move(v));
      items.push_back({owned_blobs.back().data(), cnt, dst_va});
      total_bytes += cnt * sizeof(float);
    };

    auto load_f32_gpu = [&](const std::string& name, size_t n, uint64_t* dst_va) -> bool {
      std::vector<float> v;
      if (!read_f32(name, n, v)) return false;
      push_vec(std::move(v), dst_va);
      return true;
    };

    auto load_conv = [&](const std::string& name, int32_t inp, int32_t out_c,
                         int32_t taps, int32_t dil, ConvWeightsGpu& dst) -> bool {
      std::vector<float> raw;
      if (!read_f32(name + ".weight", static_cast<size_t>(out_c) * inp * taps, raw)) return false;
      // Transpose [out, in, tap] -> [out, tap, in] (exact conv.rs:26-34)
      std::vector<float> w(raw.size(), 0.0f);
      for (int32_t o = 0; o < out_c; ++o) {
        for (int32_t i = 0; i < inp; ++i) {
          for (int32_t k = 0; k < taps; ++k) {
            w[(static_cast<size_t>(o) * taps + k) * inp + i] =
                raw[(static_cast<size_t>(o) * inp + i) * taps + k];
          }
        }
      }
      push_vec(std::move(w), &dst.w);
      if (codec_gguf_.find_tensor(name + ".bias") != nullptr) {
        if (!load_f32_gpu(name + ".bias", static_cast<size_t>(out_c), &dst.b)) return false;
      } else {
        dst.b = 0ull;
      }
      dst.inp = inp;
      dst.out = out_c;
      dst.taps = taps;
      dst.dilation = dil;
      dst.up = 1;
      dst.reach = (taps - 1) * dil;
      if (dst.reach > 0) {
        state_off = biweave_gpu::detail::align256(state_off);
        dst.past_off = state_off;
        state_off += static_cast<size_t>(dst.reach) * static_cast<size_t>(inp) * sizeof(float);
      }
      return true;
    };

    auto load_conv_t = [&](const std::string& name, int32_t inp, int32_t out_c,
                           int32_t kernel, int32_t up, ConvWeightsGpu& dst) -> bool {
      std::vector<float> raw;
      if (!read_f32(name + ".weight", static_cast<size_t>(inp) * out_c * kernel, raw)) return false;
      const int32_t taps = kernel / up;
      // Transpose [in, out, kernel] -> [up * out, taps * in] (exact conv.rs:45-53)
      std::vector<float> w(raw.size(), 0.0f);
      for (int32_t p = 0; p < up; ++p) {
        for (int32_t o = 0; o < out_c; ++o) {
          for (int32_t back = 0; back < taps; ++back) {
            for (int32_t i = 0; i < inp; ++i) {
              w[((static_cast<size_t>(p) * out_c + o) * taps + (taps - 1 - back)) * inp + i] =
                  raw[(static_cast<size_t>(i) * out_c + o) * kernel + back * up + p];
            }
          }
        }
      }
      push_vec(std::move(w), &dst.w);
      if (codec_gguf_.find_tensor(name + ".bias") != nullptr) {
        if (!load_f32_gpu(name + ".bias", static_cast<size_t>(out_c), &dst.b)) return false;
      } else {
        dst.b = 0ull;
      }
      dst.inp = inp;
      dst.out = out_c;
      dst.taps = taps;
      dst.dilation = 1;
      dst.up = up;
      dst.reach = taps - 1;
      if (dst.reach > 0) {
        state_off = biweave_gpu::detail::align256(state_off);
        dst.past_off = state_off;
        state_off += static_cast<size_t>(dst.reach) * static_cast<size_t>(inp) * sizeof(float);
      }
      return true;
    };

    auto load_snake = [&](const std::string& name, int32_t d, SnakeWeightsGpu& dst) -> bool {
      std::vector<float> alpha, beta;
      if (!read_f32(name + ".alpha", static_cast<size_t>(d), alpha) ||
          !read_f32(name + ".beta", static_cast<size_t>(d), beta)) {
        return false;
      }
      for (float& v : alpha) v = std::exp(v);
      for (float& v : beta) v = 1.0f / (std::exp(v) + 1e-9f);
      push_vec(std::move(alpha), &dst.a);
      push_vec(std::move(beta), &dst.depth);
      dst.dim = d;
      return true;
    };

    // pre_conv + pre_transformer
    if (!load_conv("decoder.pre_conv.conv", kCodecSmall, kCodecLatent, 3, 1, codec_pre_conv_) ||
        !load_f32_gpu("decoder.pre_transformer.input_proj.weight", kCodecSmall * kCodecLatent, &pt_in_w_va_) ||
        !load_f32_gpu("decoder.pre_transformer.input_proj.bias", kCodecSmall, &pt_in_b_va_) ||
        !load_f32_gpu("decoder.pre_transformer.output_proj.weight", kCodecLatent * kCodecSmall, &pt_out_w_va_) ||
        !load_f32_gpu("decoder.pre_transformer.output_proj.bias", kCodecLatent, &pt_out_b_va_) ||
        !load_f32_gpu("decoder.pre_transformer.norm.weight", kCodecSmall, &pt_final_norm_va_)) {
      return false;
    }

    for (int32_t l = 0; l < kPtLayers; ++l) {
      const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
      auto& lw = pt_layers_[static_cast<size_t>(l)];
      if (!load_f32_gpu(p + "input_layernorm.weight", kCodecSmall, &lw.norm_in) ||
          !load_f32_gpu(p + "self_attn.q_proj.weight", kPtHeads * kPtHeadDim * kCodecSmall, &lw.q) ||
          !load_f32_gpu(p + "self_attn.k_proj.weight", kPtHeads * kPtHeadDim * kCodecSmall, &lw.k) ||
          !load_f32_gpu(p + "self_attn.v_proj.weight", kPtHeads * kPtHeadDim * kCodecSmall, &lw.v) ||
          !load_f32_gpu(p + "self_attn.o_proj.weight", kCodecSmall * kPtHeads * kPtHeadDim, &lw.o) ||
          !load_f32_gpu(p + "self_attn_layer_scale.scale", kCodecSmall, &lw.scale_attn) ||
          !load_f32_gpu(p + "post_attention_layernorm.weight", kCodecSmall, &lw.norm_mid) ||
          !load_f32_gpu(p + "mlp.gate_proj.weight", kPtInner * kCodecSmall, &lw.gate) ||
          !load_f32_gpu(p + "mlp.up_proj.weight", kPtInner * kCodecSmall, &lw.up) ||
          !load_f32_gpu(p + "mlp.down_proj.weight", kCodecSmall * kPtInner, &lw.down) ||
          !load_f32_gpu(p + "mlp_layer_scale.scale", kCodecSmall, &lw.scale_mlp)) {
        return false;
      }
    }

    std::vector<float> pt_inv_freq(kPtHeadDim / 2);
    for (int32_t i = 0; i < kPtHeadDim / 2; ++i) {
      pt_inv_freq[static_cast<size_t>(i)] = static_cast<float>(
          std::pow(kPtTheta, -2.0 * static_cast<double>(i) / static_cast<double>(kPtHeadDim)));
    }
    push_vec(std::move(pt_inv_freq), &pt_inv_freq_va_);

    // Lifts [2, 2]
    for (size_t i = 0u; i < 2u; ++i) {
      const std::string at = "decoder.upsample." + std::to_string(i);
      auto& lf = codec_lifts_[i];
      if (!load_conv_t(at + ".0.conv", kCodecLatent, kCodecLatent, 2, 2, lf.up)) return false;
      std::vector<float> dw_raw;
      if (!read_f32(at + ".1.dwconv.conv.weight", kCodecLatent * 7u, dw_raw)) return false;
      // Transpose [d, 1, 7] -> [7, d]
      std::vector<float> dw_t(dw_raw.size(), 0.0f);
      for (int32_t k = 0; k < 7; ++k) {
        for (int32_t c = 0; c < kCodecLatent; ++c) {
          dw_t[static_cast<size_t>(k) * kCodecLatent + c] = dw_raw[static_cast<size_t>(c) * 7u + k];
        }
      }
      push_vec(std::move(dw_t), &lf.dw_w);
      state_off = biweave_gpu::detail::align256(state_off);
      lf.dw_past_off = state_off;
      state_off += 6u * static_cast<size_t>(kCodecLatent) * sizeof(float);

      if (!load_f32_gpu(at + ".1.dwconv.conv.bias", kCodecLatent, &lf.dw_b) ||
          !load_f32_gpu(at + ".1.norm.weight", kCodecLatent, &lf.ln_w) ||
          !load_f32_gpu(at + ".1.norm.bias", kCodecLatent, &lf.ln_b) ||
          !load_f32_gpu(at + ".1.pwconv1.weight", 4u * kCodecLatent * kCodecLatent, &lf.pw1_w) ||
          !load_f32_gpu(at + ".1.pwconv1.bias", 4u * kCodecLatent, &lf.pw1_b) ||
          !load_f32_gpu(at + ".1.pwconv2.weight", kCodecLatent * 4u * kCodecLatent, &lf.pw2_w) ||
          !load_f32_gpu(at + ".1.pwconv2.bias", kCodecLatent, &lf.pw2_b) ||
          !load_f32_gpu(at + ".1.gamma", kCodecLatent, &lf.gamma)) {
        return false;
      }
    }

    // first Conv1d + 4 Rises [8, 5, 4, 3] + last Snake + last Conv1d
    if (!load_conv("decoder.decoder.0.conv", kCodecLatent, kCodecWide, 7, 1, codec_first_conv_)) {
      return false;
    }
    static constexpr std::array<int32_t, 4> kWaveUps = {8, 5, 4, 3};
    static constexpr std::array<int32_t, 3> kResDils = {1, 3, 9};
    for (size_t i = 0u; i < 4u; ++i) {
      const int32_t up = kWaveUps[i];
      const int32_t d_in = kCodecWide >> i;
      const int32_t d = kCodecWide >> (i + 1u);
      const std::string at = "decoder.decoder." + std::to_string(i + 1u) + ".block";
      auto& r = codec_rises_[i];
      if (!load_snake(at + ".0", d_in, r.act) ||
          !load_conv_t(at + ".1.conv", d_in, d, 2 * up, up, r.up)) {
        return false;
      }
      for (size_t u = 0u; u < 3u; ++u) {
        const std::string uat = at + "." + std::to_string(u + 2u);
        auto& ru = r.units[u];
        if (!load_snake(uat + ".act1", d, ru.act1) ||
            !load_conv(uat + ".conv1.conv", d, d, 7, kResDils[u], ru.conv1) ||
            !load_snake(uat + ".act2", d, ru.act2) ||
            !load_conv(uat + ".conv2.conv", d, d, 1, 1, ru.conv2)) {
          return false;
        }
      }
    }
    const int32_t narrow = kCodecWide >> 4;  // 96
    if (!load_snake("decoder.decoder.5", narrow, codec_last_act_) ||
        !load_conv("decoder.decoder.6.conv", narrow, 1, 7, 1, codec_last_conv_)) {
      return false;
    }

    // Allocate and upload GPU codec weight slab
    if (!drv_.alloc(total_bytes, codec_w_buf_, err)) return false;
    for (auto& it : items) {
      const size_t off = static_cast<size_t>(*it.dst_va);
      *it.dst_va = codec_w_buf_.va + off;
      if (!drv_.copy_h2d(*it.dst_va, codec_w_buf_, off, it.src, it.count * sizeof(float), err)) {
        return false;
      }
    }

    // Allocate GPU codec streaming state buffer
    codec_state_bytes_ = biweave_gpu::detail::align256(state_off);
    if (!drv_.alloc(codec_state_bytes_, codec_state_buf_, err)) return false;

    // Allocate GPU codec scratch buffer (sized for kCodecMaxChunk = 8 frames)
    const size_t max_wave_t = static_cast<size_t>(kCodecMaxChunk) * kVoiceHop;  // 15,360
    const size_t max_act_floats = max_wave_t * 96u;                             // 1,474,560 (~5.9 MiB)
    const size_t max_col_floats = max_wave_t * 7u * 96u;                        // 10,321,920 (~41.3 MiB)
    const size_t max_past_floats = 54u * 768u;                                  // 41,472 (~166 KiB)
    const size_t pt_buf_floats = static_cast<size_t>(kCodecMaxChunk) * 1024u;
    size_t cs_off = 0u;
    auto alloc_cs = [&](size_t bytes, size_t& out_off) {
      cs_off = biweave_gpu::detail::align256(cs_off);
      out_off = cs_off;
      cs_off += bytes;
    };
    alloc_cs(max_act_floats * sizeof(float), csc_a_off_);
    alloc_cs(max_act_floats * sizeof(float), csc_b_off_);
    alloc_cs(max_act_floats * sizeof(float), csc_res_off_);
    alloc_cs(max_col_floats * sizeof(float), csc_col_off_);
    alloc_cs(max_past_floats * sizeof(float), csc_past_tmp_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_q_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_k_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_v_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_attn_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_gate_off_);
    alloc_cs(pt_buf_floats * sizeof(float), csc_pt_up_off_);
    alloc_cs(256u, csc_pt_pos_off_);
    if (!drv_.alloc(cs_off, codec_scratch_buf_, err)) return false;

    return true;
  }

  // --- Talker & Code Predictor Graph Builders ---
  template <typename Builder>
  [[nodiscard]] bool emit_qwen3_stack(
      Builder& b,
      const LayerWeightsGpu* layers, int32_t n_layers,
      uint64_t final_norm_va, uint64_t inv_freq_va,
      uint64_t kv_base_va, size_t kv_layer_bytes,
      uint64_t x_va, uint64_t a_va, uint64_t q_va, uint64_t k_va, uint64_t v_va,
      uint64_t attn_va, uint64_t gate_va, uint64_t up_va,
      uint64_t pos_ptr_va, int32_t pos_val,
      int32_t M, int32_t H, int32_t I, int32_t heads, int32_t kv_heads, int32_t D, int32_t cap,
      std::string& err) {
    const int32_t q_dim = heads * D;
    const int32_t kv_dim = kv_heads * D;
    const auto ceil_div = biweave_gpu::detail::ceil_div_u32;

    auto emit_q8_lin = [&](uint64_t in_va, uint64_t w_va, uint64_t out_va,
                           int32_t N, int32_t K, int32_t add_res, bool bar) -> bool {
      if (M == 1 && N > 1024) {
        return b.launch("k_voice_q8_gemv_m1_f32",
                        ceil_div(N, 8), 1u, 1u, 128u, 1u, 1u, bar, err,
                        GpuPtr{in_va}, GpuPtr{w_va}, GpuPtr{0ull}, GpuPtr{out_va},
                        N, K, add_res);
      }
      if (M <= 4) {
        return b.launch("k_voice_q8_gemv_f32",
                        ceil_div(N, 4), 1u, 1u, 128u, 1u, 1u, bar, err,
                        GpuPtr{in_va}, GpuPtr{w_va}, GpuPtr{0ull}, GpuPtr{out_va},
                        M, N, K, add_res);
      }
      return b.launch("k_voice_q8_gemm_f32",
                      ceil_div(N, 64), ceil_div(M, 64), 1u, 256u, 1u, 1u, bar, err,
                      GpuPtr{in_va}, GpuPtr{w_va}, GpuPtr{0ull}, GpuPtr{out_va},
                      M, N, K, add_res);
    };

    for (int32_t l = 0; l < n_layers; ++l) {
      const auto& lw = layers[l];
      const uint64_t k_cache_va = kv_base_va + static_cast<size_t>(l) * 2u * kv_layer_bytes;
      const uint64_t v_cache_va = k_cache_va + kv_layer_bytes;

      if (!b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{x_va}, GpuPtr{lw.norm_in}, GpuPtr{0ull}, GpuPtr{a_va},
                    M, H, kTalkerEps)) {
        return false;
      }
      if (!emit_q8_lin(a_va, lw.q, q_va, q_dim, H, 0, true) ||
          !emit_q8_lin(a_va, lw.k, k_va, kv_dim, H, 0, false) ||
          !emit_q8_lin(a_va, lw.v, v_va, kv_dim, H, 0, false)) {
        return false;
      }
      if (!b.launch("k_voice_qk_norm_rope_kv_f32",
                    static_cast<uint32_t>(M * heads), 1u, 1u, 128u, 1u, 1u, true, err,
                    GpuPtr{q_va}, GpuPtr{k_va}, GpuPtr{v_va},
                    GpuPtr{lw.q_norm}, GpuPtr{lw.k_norm}, GpuPtr{inv_freq_va},
                    GpuPtr{k_cache_va}, GpuPtr{v_cache_va},
                    GpuPtr{pos_ptr_va}, pos_val, M, heads, kv_heads, D, cap, 0, kTalkerEps)) {
        return false;
      }
      if (!b.launch("k_voice_gqa_attn_f32",
                    static_cast<uint32_t>(M * heads), 1u, 1u, 128u, 1u, 1u, true, err,
                    GpuPtr{q_va}, GpuPtr{k_cache_va}, GpuPtr{v_cache_va}, GpuPtr{attn_va},
                    GpuPtr{pos_ptr_va}, pos_val, M, heads, kv_heads, D, cap, 0, 0)) {
        return false;
      }
      if (!emit_q8_lin(attn_va, lw.o, x_va, H, q_dim, 1, true)) return false;

      if (!b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{x_va}, GpuPtr{lw.norm_mid}, GpuPtr{0ull}, GpuPtr{a_va},
                    M, H, kTalkerEps)) {
        return false;
      }
      if (!emit_q8_lin(a_va, lw.gate, gate_va, I, H, 0, true) ||
          !emit_q8_lin(a_va, lw.up, up_va, I, H, 0, false)) {
        return false;
      }
      if (!b.launch("k_voice_swiglu_f32", ceil_div(M * I, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{up_va}, GpuPtr{gate_va}, M * I)) {
        return false;
      }
      if (!emit_q8_lin(up_va, lw.down, x_va, H, I, 1, true)) return false;
    }

    return b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(M), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{x_va}, GpuPtr{final_norm_va}, GpuPtr{0ull}, GpuPtr{x_va},
                    M, H, kTalkerEps);
  }

  template <typename Builder>
  [[nodiscard]] bool emit_talker_decode_m1(Builder& b, std::string& err) {
    const uint64_t sb = talker_scratch_buf_.va;
    if (!emit_qwen3_stack(
            b, talker_layers_.data(), kTalkerLayers,
            talker_final_norm_va_, talker_inv_freq_va_,
            talker_kv_buf_.va, talker_kv_layer_bytes_,
            sb + ts_x_off_, sb + ts_a_off_, sb + ts_q_off_, sb + ts_k_off_, sb + ts_v_off_,
            sb + ts_attn_off_, sb + ts_gate_off_, sb + ts_up_off_,
            sb + ts_pos_off_, 0,
            1, kTalkerHidden, kTalkerInner, kTalkerHeads, kTalkerKvHeads, kTalkerHeadDim, kTalkerKvCap,
            err)) {
      return false;
    }
    // Copy talker hidden state directly into cp_x_in[0] on GPU (zero host roundtrip!)
    if (!b.launch("k_voice_copy_f32",
                  biweave_gpu::detail::ceil_div_u32(kTalkerHidden, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                  GpuPtr{sb + ts_x_off_}, GpuPtr{cp_scratch_buf_.va + cs_xin_off_}, kTalkerHidden)) {
      return false;
    }
    // codec_head BF16 GEMV [3072, 2048]
    return b.launch("k_voice_bf16_gemv_f32",
                    biweave_gpu::detail::ceil_div_u32(kSoundVocab, 4), 1u, 1u, 128u, 1u, 1u, false, err,
                    GpuPtr{sb + ts_x_off_}, GpuPtr{talker_head_va_}, GpuPtr{0ull}, GpuPtr{sb + ts_logits_off_},
                    1, kSoundVocab, kTalkerHidden, 0);
  }

  template <typename Builder>
  [[nodiscard]] bool emit_cp_substep(Builder& b, size_t n, std::string& err) {
    const uint64_t cb = cp_scratch_buf_.va;
    const int32_t M = (n == 0u) ? 2 : 1;
    const int32_t pos_val = (n == 0u) ? 0 : static_cast<int32_t>(n + 1u);
    // small_to_mtp_projection [1024, 2048] + bias
    if (!b.launch("k_voice_bf16_gemv_f32",
                  biweave_gpu::detail::ceil_div_u32(kCpHidden, 4), 1u, 1u, 128u, 1u, 1u, true, err,
                  GpuPtr{cb + cs_xin_off_}, GpuPtr{cp_proj_w_va_}, GpuPtr{cp_proj_b_va_},
                  GpuPtr{cb + cs_x_off_}, M, kCpHidden, kTalkerHidden, 0)) {
      return false;
    }
    if (!emit_qwen3_stack(
            b, cp_layers_.data(), kCpLayers,
            cp_final_norm_va_, talker_inv_freq_va_,
            cp_kv_buf_.va, cp_kv_layer_bytes_,
            cb + cs_x_off_, cb + cs_a_off_, cb + cs_q_off_, cb + cs_k_off_, cb + cs_v_off_,
            cb + cs_attn_off_, cb + cs_gate_off_, cb + cs_up_off_,
            0ull, pos_val,
            M, kCpHidden, kCpInner, kCpHeads, kCpKvHeads, kCpHeadDim, kCpKvCap,
            err)) {
      return false;
    }
    const uint64_t last_h_va = cb + cs_x_off_ + static_cast<size_t>(M - 1) * kCpHidden * sizeof(float);
    return b.launch("k_voice_bf16_gemv_f32",
                    biweave_gpu::detail::ceil_div_u32(static_cast<int32_t>(kVoiceCodes), 4), 1u, 1u, 128u, 1u, 1u,
                    true, err,
                    GpuPtr{last_h_va}, GpuPtr{cp_head_va_[n]}, GpuPtr{0ull}, GpuPtr{cb + cs_logits_off_},
                    1, static_cast<int32_t>(kVoiceCodes), kCpHidden, 0);
  }

  [[nodiscard]] bool build_decode_graphs(std::string& err) {
    {
      DiscreteGpuDriver::GraphBuilder gb(drv_, talker_decode_graph_);
      if (!gb.begin(err) || !emit_talker_decode_m1(gb, err) || !gb.finalize(err)) return false;
    }
    for (size_t n = 0u; n < kVoiceBooks - 1u; ++n) {
      DiscreteGpuDriver::GraphBuilder gb(drv_, cp_step_graphs_[n]);
      if (!gb.begin(err) || !emit_cp_substep(gb, n, err) || !gb.finalize(err)) return false;
    }
    return true;
  }

  [[nodiscard]] bool talker_prefill(
      std::span<const float> prompt_rows,
      int32_t& kv_pos,
      std::vector<float>& out_logits,
      std::string& err) {
    const int32_t total_steps = static_cast<int32_t>(prompt_rows.size() / kTalkerHidden);
    if (total_steps <= 0 || total_steps > kTalkerKvCap) {
      err = "BiweaveVoice: prompt length out of range (" + std::to_string(total_steps) + ")";
      return false;
    }
    kv_pos = 0;
    const uint64_t sb = talker_scratch_buf_.va;
    DiscreteGpuDriver::EagerBuilder eb(drv_);

    for (int32_t off = 0; off < total_steps; off += kTalkerMaxPrefillChunk) {
      const int32_t m = std::min(kTalkerMaxPrefillChunk, total_steps - off);
      const bool is_last_chunk = (kv_pos + m == total_steps);
      if (!drv_.copy_h2d(sb + ts_x_off_, talker_scratch_buf_, ts_x_off_,
                         prompt_rows.data() + static_cast<size_t>(off) * kTalkerHidden,
                         static_cast<size_t>(m) * kTalkerHidden * sizeof(float), err)) {
        return false;
      }
      auto emit_chunk = [&](auto& builder) -> bool {
        if (!emit_qwen3_stack(
                builder, talker_layers_.data(), kTalkerLayers,
                talker_final_norm_va_, talker_inv_freq_va_,
                talker_kv_buf_.va, talker_kv_layer_bytes_,
                sb + ts_x_off_, sb + ts_a_off_, sb + ts_q_off_, sb + ts_k_off_, sb + ts_v_off_,
                sb + ts_attn_off_, sb + ts_gate_off_, sb + ts_up_off_,
                0ull, kv_pos,
                m, kTalkerHidden, kTalkerInner, kTalkerHeads, kTalkerKvHeads, kTalkerHeadDim, kTalkerKvCap,
                err)) {
          return false;
        }
        if (is_last_chunk) {
          const uint64_t last_va = sb + ts_x_off_ + static_cast<size_t>(m - 1) * kTalkerHidden * sizeof(float);
          if (!builder.launch("k_voice_copy_f32",
                              biweave_gpu::detail::ceil_div_u32(kTalkerHidden, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                              GpuPtr{last_va}, GpuPtr{cp_scratch_buf_.va + cs_xin_off_}, kTalkerHidden)) {
            return false;
          }
          if (!builder.launch("k_voice_bf16_gemv_f32",
                              biweave_gpu::detail::ceil_div_u32(kSoundVocab, 4), 1u, 1u, 128u, 1u, 1u, false, err,
                              GpuPtr{last_va}, GpuPtr{talker_head_va_}, GpuPtr{0ull}, GpuPtr{sb + ts_logits_off_},
                              1, kSoundVocab, kTalkerHidden, 0)) {
            return false;
          }
        }
        return true;
      };

      if (graphs_active_) {
        DiscretePrebakedGraph pg{};
        DiscreteGpuDriver::GraphBuilder gb(drv_, pg);
        const bool ok = gb.begin(err) && emit_chunk(gb) && gb.finalize(err) && drv_.replay_graph(pg, err);
        drv_.destroy_graph(pg);
        if (!ok) return false;
      } else {
        if (!emit_chunk(eb)) return false;
      }
      kv_pos += m;
    }

    out_logits.resize(static_cast<size_t>(kSoundVocab));
    return drv_.copy_d2h(out_logits.data(), sb + ts_logits_off_, talker_scratch_buf_, ts_logits_off_,
                         out_logits.size() * sizeof(float), err);
  }

  [[nodiscard]] bool talker_decode_step(
      std::span<const float> next_row,
      int32_t& kv_pos,
      std::vector<float>& out_logits,
      std::string& err) {
    const uint64_t sb = talker_scratch_buf_.va;
    if (!drv_.copy_h2d(sb + ts_x_off_, talker_scratch_buf_, ts_x_off_,
                       next_row.data(), kTalkerHidden * sizeof(float), err) ||
        !drv_.copy_h2d(sb + ts_pos_off_, talker_scratch_buf_, ts_pos_off_,
                       &kv_pos, sizeof(int32_t), err)) {
      return false;
    }
    if (graphs_active_) {
      if (!drv_.replay_graph(talker_decode_graph_, err)) return false;
    } else {
      DiscreteGpuDriver::EagerBuilder eb(drv_);
      if (!emit_talker_decode_m1(eb, err)) return false;
    }
    ++kv_pos;
    out_logits.resize(static_cast<size_t>(kSoundVocab));
    return drv_.copy_d2h(out_logits.data(), sb + ts_logits_off_, talker_scratch_buf_, ts_logits_off_,
                         out_logits.size() * sizeof(float), err);
  }

  [[nodiscard]] bool run_code_predictor(
      VoiceFrame& frame,
      const VoiceDraw& draw_cfg,
      ChaCha20Rng& rng,
      std::string& err) {
    const uint64_t cb = cp_scratch_buf_.va;
    std::vector<float> row(kTalkerHidden, 0.0f);
    std::vector<float> logits(kVoiceCodes, 0.0f);

    for (size_t n = 0u; n < kVoiceBooks - 1u; ++n) {
      std::fill(row.begin(), row.end(), 0.0f);
      if (n == 0u) {
        // cp_x_in[0] already holds talker_hidden on GPU; upload sound_embed[f[0]] to cp_x_in[1]
        bf16_row_add_host(host_sound_emb_bf16_, kTalkerHidden, frame[0], row.data());
        const size_t off = cs_xin_off_ + static_cast<size_t>(kTalkerHidden) * sizeof(float);
        if (!drv_.copy_h2d(cb + off, cp_scratch_buf_, off, row.data(), kTalkerHidden * sizeof(float), err)) {
          return false;
        }
      } else {
        bf16_row_add_host(host_cp_emb_bf16_[n - 1u], kTalkerHidden, frame[n], row.data());
        if (!drv_.copy_h2d(cb + cs_xin_off_, cp_scratch_buf_, cs_xin_off_,
                           row.data(), kTalkerHidden * sizeof(float), err)) {
          return false;
        }
      }

      if (graphs_active_) {
        if (!drv_.replay_graph(cp_step_graphs_[n], err)) return false;
      } else {
        DiscreteGpuDriver::EagerBuilder eb(drv_);
        if (!emit_cp_substep(eb, n, err)) return false;
      }

      if (!drv_.copy_d2h(logits.data(), cb + cs_logits_off_, cp_scratch_buf_, cs_logits_off_,
                         logits.size() * sizeof(float), err)) {
        return false;
      }
      frame[n + 1u] = static_cast<uint16_t>(voice_draw(logits, draw_cfg, rng));
    }
    return true;
  }

  // --- Codec Decoder GPU Execution (templated over GraphBuilder / EagerBuilder) ---
  template <typename Builder>
  [[nodiscard]] bool emit_codec_conv(
      Builder& b,
      const ConvWeightsGpu& c,
      uint64_t x_va, uint64_t y_va, int32_t T,
      int32_t add_res, std::string& err) {
    const auto ceil_div = biweave_gpu::detail::ceil_div_u32;
    const int32_t K = c.taps * c.inp;
    const int32_t N = c.up * c.out;
    uint64_t mat_in_va = x_va;

    if (c.reach > 0) {
      const uint64_t past_va = codec_state_buf_.va + c.past_off;
      const uint64_t col_va = codec_scratch_buf_.va + csc_col_off_;
      const uint64_t ptmp_va = codec_scratch_buf_.va + csc_past_tmp_off_;
      const size_t col_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
      const size_t past_elems = static_cast<size_t>(c.reach) * static_cast<size_t>(c.inp);

      if (!b.launch("k_voice_conv1d_im2col_f32",
                    static_cast<uint32_t>((col_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{past_va}, GpuPtr{x_va}, GpuPtr{col_va},
                    T, c.inp, c.taps, c.dilation, c.reach)) {
        return false;
      }
      if (T >= c.reach) {
        if (!b.launch("k_voice_conv1d_save_past_f32",
                      static_cast<uint32_t>((past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{past_va}, GpuPtr{x_va}, GpuPtr{past_va}, T, c.inp, c.reach)) {
          return false;
        }
      } else {
        if (!b.launch("k_voice_conv1d_save_past_f32",
                      static_cast<uint32_t>((past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{past_va}, GpuPtr{x_va}, GpuPtr{ptmp_va}, T, c.inp, c.reach) ||
            !b.launch("k_voice_copy_f32",
                      static_cast<uint32_t>((past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{ptmp_va}, GpuPtr{past_va}, static_cast<int32_t>(past_elems))) {
          return false;
        }
      }
      mat_in_va = col_va;
    }

    const int32_t bias_mod = (c.up > 1) ? c.out : 0;
    if (T <= 4) {
      return b.launch("k_voice_f32_gemv_f32",
                      ceil_div(N, 4), 1u, 1u, 128u, 1u, 1u, true, err,
                      GpuPtr{mat_in_va}, GpuPtr{c.w}, GpuPtr{c.b}, GpuPtr{y_va},
                      T, N, K, bias_mod, add_res);
    }
    return b.launch("k_voice_f32_gemm_f32",
                    ceil_div(N, 64), ceil_div(T, 64), 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{mat_in_va}, GpuPtr{c.w}, GpuPtr{c.b}, GpuPtr{y_va},
                    T, N, K, bias_mod, add_res);
  }

  template <typename Builder>
  [[nodiscard]] bool emit_f32_lin(
      Builder& b,
      uint64_t x_va, uint64_t w_va, uint64_t b_va, uint64_t y_va,
      int32_t M, int32_t N, int32_t K, int32_t add_res, bool bar, std::string& err) {
    const auto ceil_div = biweave_gpu::detail::ceil_div_u32;
    if (M <= 4) {
      return b.launch("k_voice_f32_gemv_f32",
                      ceil_div(N, 4), 1u, 1u, 128u, 1u, 1u, bar, err,
                      GpuPtr{x_va}, GpuPtr{w_va}, GpuPtr{b_va}, GpuPtr{y_va},
                      M, N, K, 0, add_res);
    }
    return b.launch("k_voice_f32_gemm_f32",
                    ceil_div(N, 64), ceil_div(M, 64), 1u, 256u, 1u, 1u, bar, err,
                    GpuPtr{x_va}, GpuPtr{w_va}, GpuPtr{b_va}, GpuPtr{y_va},
                    M, N, K, 0, add_res);
  }

  template <typename Builder>
  [[nodiscard]] bool emit_codec_chunk(
      Builder& b, int32_t T0, uint64_t& out_va, int32_t& out_T, std::string& err) {
    const auto ceil_div = biweave_gpu::detail::ceil_div_u32;
    const uint64_t a_va = codec_scratch_buf_.va + csc_a_off_;
    const uint64_t b_va = codec_scratch_buf_.va + csc_b_off_;
    const uint64_t res_va = codec_scratch_buf_.va + csc_res_off_;
    const uint64_t pt_pos_va = codec_scratch_buf_.va + csc_pt_pos_off_;

    // 2. pre_conv (512 -> 1024, k=3): a -> b
    if (!emit_codec_conv(b, codec_pre_conv_, a_va, b_va, T0, 0, err)) return false;

    // 3. pre_transformer: input_proj (1024 -> 512): b -> a
    if (!emit_f32_lin(b, b_va, pt_in_w_va_, pt_in_b_va_, a_va, T0, kCodecSmall, kCodecLatent, 0, true, err)) {
      return false;
    }

    const uint64_t pt_q = codec_scratch_buf_.va + csc_pt_q_off_;
    const uint64_t pt_k = codec_scratch_buf_.va + csc_pt_k_off_;
    const uint64_t pt_v = codec_scratch_buf_.va + csc_pt_v_off_;
    const uint64_t pt_attn = codec_scratch_buf_.va + csc_pt_attn_off_;
    const uint64_t pt_gate = codec_scratch_buf_.va + csc_pt_gate_off_;
    const uint64_t pt_up = codec_scratch_buf_.va + csc_pt_up_off_;
    const int32_t qdim = kPtHeads * kPtHeadDim;  // 1024

    for (int32_t l = 0; l < kPtLayers; ++l) {
      const auto& lw = pt_layers_[static_cast<size_t>(l)];
      const uint64_t kc_va = codec_state_buf_.va + static_cast<size_t>(l) * 2u * pt_kv_layer_bytes_;
      const uint64_t vc_va = kc_va + pt_kv_layer_bytes_;

      if (!b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(T0), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{a_va}, GpuPtr{0ull}, GpuPtr{lw.norm_in}, GpuPtr{b_va}, T0, kCodecSmall, kPtEps) ||
          !emit_f32_lin(b, b_va, lw.q, 0ull, pt_q, T0, qdim, kCodecSmall, 0, true, err) ||
          !emit_f32_lin(b, b_va, lw.k, 0ull, pt_k, T0, qdim, kCodecSmall, 0, false, err) ||
          !emit_f32_lin(b, b_va, lw.v, 0ull, pt_v, T0, qdim, kCodecSmall, 0, false, err) ||
          !b.launch("k_voice_qk_norm_rope_kv_f32",
                    static_cast<uint32_t>(T0 * kPtHeads), 1u, 1u, 128u, 1u, 1u, true, err,
                    GpuPtr{pt_q}, GpuPtr{pt_k}, GpuPtr{pt_v},
                    GpuPtr{0ull}, GpuPtr{0ull}, GpuPtr{pt_inv_freq_va_},
                    GpuPtr{kc_va}, GpuPtr{vc_va},
                    GpuPtr{pt_pos_va}, 0, T0, kPtHeads, kPtHeads, kPtHeadDim, kPtKvCap, 1, kPtEps) ||
          !b.launch("k_voice_gqa_attn_f32",
                    static_cast<uint32_t>(T0 * kPtHeads), 1u, 1u, 128u, 1u, 1u, true, err,
                    GpuPtr{pt_q}, GpuPtr{kc_va}, GpuPtr{vc_va}, GpuPtr{pt_attn},
                    GpuPtr{pt_pos_va}, 0, T0, kPtHeads, kPtHeads, kPtHeadDim, kPtKvCap, kPtWindow, 1) ||
          !emit_f32_lin(b, pt_attn, lw.o, 0ull, b_va, T0, kCodecSmall, qdim, 0, true, err) ||
          !b.launch("k_voice_res_scale_add_f32",
                    ceil_div(T0 * kCodecSmall, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{a_va}, GpuPtr{b_va}, GpuPtr{lw.scale_attn}, T0, kCodecSmall)) {
        return false;
      }

      if (!b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(T0), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{a_va}, GpuPtr{0ull}, GpuPtr{lw.norm_mid}, GpuPtr{b_va}, T0, kCodecSmall, kPtEps) ||
          !emit_f32_lin(b, b_va, lw.gate, 0ull, pt_gate, T0, kPtInner, kCodecSmall, 0, true, err) ||
          !emit_f32_lin(b, b_va, lw.up, 0ull, pt_up, T0, kPtInner, kCodecSmall, 0, false, err) ||
          !b.launch("k_voice_swiglu_f32", ceil_div(T0 * kPtInner, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{pt_up}, GpuPtr{pt_gate}, T0 * kPtInner) ||
          !emit_f32_lin(b, pt_up, lw.down, 0ull, b_va, T0, kCodecSmall, kPtInner, 0, true, err) ||
          !b.launch("k_voice_res_scale_add_f32",
                    ceil_div(T0 * kCodecSmall, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{a_va}, GpuPtr{b_va}, GpuPtr{lw.scale_mlp}, T0, kCodecSmall)) {
        return false;
      }
    }

    if (!b.launch("k_voice_rms_norm_f32", static_cast<uint32_t>(T0), 1u, 1u, 256u, 1u, 1u, true, err,
                  GpuPtr{a_va}, GpuPtr{0ull}, GpuPtr{pt_final_norm_va_}, GpuPtr{a_va}, T0, kCodecSmall, kPtEps) ||
        !emit_f32_lin(b, a_va, pt_out_w_va_, pt_out_b_va_, b_va, T0, kCodecLatent, kCodecSmall, 0, true, err)) {
      return false;
    }

    uint64_t cur_va = b_va;
    uint64_t alt_va = a_va;
    int32_t T = T0;

    // 4. Two ConvNeXt Lift blocks (up=2 each -> T *= 4)
    for (size_t i = 0u; i < 2u; ++i) {
      const auto& lf = codec_lifts_[i];
      if (!emit_codec_conv(b, lf.up, cur_va, alt_va, T, 0, err)) return false;
      std::swap(cur_va, alt_va);
      T *= 2;

      const uint64_t dw_past = codec_state_buf_.va + lf.dw_past_off;
      const uint64_t ptmp = codec_scratch_buf_.va + csc_past_tmp_off_;
      const int32_t dw_reach = 6;
      const size_t dw_past_elems = static_cast<size_t>(dw_reach) * kCodecLatent;

      if (!b.launch("k_voice_dwconv1d_causal_f32",
                    ceil_div(kCodecLatent, 256), static_cast<uint32_t>(T), 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{dw_past}, GpuPtr{cur_va}, GpuPtr{lf.dw_w}, GpuPtr{lf.dw_b}, GpuPtr{alt_va},
                    T, kCodecLatent, 7)) {
        return false;
      }
      if (T >= dw_reach) {
        if (!b.launch("k_voice_conv1d_save_past_f32",
                      static_cast<uint32_t>((dw_past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{dw_past}, GpuPtr{cur_va}, GpuPtr{dw_past}, T, kCodecLatent, dw_reach)) {
          return false;
        }
      } else {
        if (!b.launch("k_voice_conv1d_save_past_f32",
                      static_cast<uint32_t>((dw_past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{dw_past}, GpuPtr{cur_va}, GpuPtr{ptmp}, T, kCodecLatent, dw_reach) ||
            !b.launch("k_voice_copy_f32",
                      static_cast<uint32_t>((dw_past_elems + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{ptmp}, GpuPtr{dw_past}, static_cast<int32_t>(dw_past_elems))) {
          return false;
        }
      }

      if (!b.launch("k_voice_layer_norm_f32", static_cast<uint32_t>(T), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{alt_va}, GpuPtr{lf.ln_w}, GpuPtr{lf.ln_b}, T, kCodecLatent, 1e-6f) ||
          !emit_f32_lin(b, alt_va, lf.pw1_w, lf.pw1_b, res_va, T, 4 * kCodecLatent, kCodecLatent, 0, true, err) ||
          !b.launch("k_voice_gelu_erf_f32", ceil_div(T * 4 * kCodecLatent, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{res_va}, T * 4 * kCodecLatent) ||
          !emit_f32_lin(b, res_va, lf.pw2_w, lf.pw2_b, alt_va, T, kCodecLatent, 4 * kCodecLatent, 0, true, err) ||
          !b.launch("k_voice_res_scale_add_f32",
                    ceil_div(T * kCodecLatent, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{cur_va}, GpuPtr{alt_va}, GpuPtr{lf.gamma}, T, kCodecLatent)) {
        return false;
      }
    }

    // 5. first Conv1d (1024 -> 1536, k=7): cur -> alt
    if (!emit_codec_conv(b, codec_first_conv_, cur_va, alt_va, T, 0, err)) return false;
    std::swap(cur_va, alt_va);

    // 6. Four Rise stages [8, 5, 4, 3]
    for (size_t i = 0u; i < 4u; ++i) {
      const auto& r = codec_rises_[i];
      if (!b.launch("k_voice_snake_f32", ceil_div(T * r.act.dim, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                    GpuPtr{cur_va}, GpuPtr{r.act.a}, GpuPtr{r.act.depth}, T, r.act.dim) ||
          !emit_codec_conv(b, r.up, cur_va, alt_va, T, 0, err)) {
        return false;
      }
      std::swap(cur_va, alt_va);
      T *= r.up.up;

      const int32_t d = r.up.out;
      for (size_t u = 0u; u < 3u; ++u) {
        const auto& ru = r.units[u];
        if (!b.launch("k_voice_copy_f32", ceil_div(T * d, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{cur_va}, GpuPtr{res_va}, T * d) ||
            !b.launch("k_voice_snake_f32", ceil_div(T * d, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{res_va}, GpuPtr{ru.act1.a}, GpuPtr{ru.act1.depth}, T, d) ||
            !emit_codec_conv(b, ru.conv1, res_va, alt_va, T, 0, err) ||
            !b.launch("k_voice_snake_f32", ceil_div(T * d, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                      GpuPtr{alt_va}, GpuPtr{ru.act2.a}, GpuPtr{ru.act2.depth}, T, d) ||
            !emit_codec_conv(b, ru.conv2, alt_va, cur_va, T, 1, err)) {
          return false;
        }
      }
    }

    // 7. last_act Snake(96) -> last Conv1d(96 -> 1, k=7) -> clamp(-1, 1)
    if (!b.launch("k_voice_snake_f32",
                  ceil_div(T * codec_last_act_.dim, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                  GpuPtr{cur_va}, GpuPtr{codec_last_act_.a}, GpuPtr{codec_last_act_.depth},
                  T, codec_last_act_.dim) ||
        !emit_codec_conv(b, codec_last_conv_, cur_va, alt_va, T, 0, err) ||
        !b.launch("k_voice_clamp_f32", ceil_div(T, 256), 1u, 1u, 256u, 1u, 1u, true, err,
                  GpuPtr{alt_va}, T)) {
      return false;
    }

    out_va = alt_va;
    out_T = T;
    return true;
  }

  [[nodiscard]] bool codec_push_on_gpu(
      int32_t& pt_pos,
      std::span<const VoiceFrame> frames,
      std::vector<float>& out_samples,
      std::string& err) {
    const int32_t T0 = static_cast<int32_t>(frames.size());
    if (T0 <= 0 || T0 > kCodecMaxChunk) {
      err = "BiweaveVoice(codec): invalid chunk length";
      return false;
    }

    // 1. Sum 16 pre-projected codebook rows on host -> upload [T0, 512] to csc_a + pt_pos
    std::vector<float> x0(static_cast<size_t>(T0) * kCodecSmall, 0.0f);
    for (int32_t t = 0; t < T0; ++t) {
      float* dst = x0.data() + static_cast<size_t>(t) * kCodecSmall;
      for (size_t b = 0u; b < kVoiceBooks; ++b) {
        const uint16_t code = frames[static_cast<size_t>(t)][b];
        if (code >= kVoiceCodes) {
          err = "BiweaveVoice(codec): code >= 2048";
          return false;
        }
        const float* src = host_codec_books_[b].data() + static_cast<size_t>(code) * kCodecSmall;
        for (int32_t d = 0; d < kCodecSmall; ++d) dst[d] += src[d];
      }
    }

    const uint64_t a_va = codec_scratch_buf_.va + csc_a_off_;
    const uint64_t pos_va = codec_scratch_buf_.va + csc_pt_pos_off_;
    if (!drv_.copy_h2d(a_va, codec_scratch_buf_, csc_a_off_, x0.data(), x0.size() * sizeof(float), err) ||
        !drv_.copy_h2d(pos_va, codec_scratch_buf_, csc_pt_pos_off_, &pt_pos, sizeof(int32_t), err)) {
      return false;
    }

    uint64_t out_va = 0ull;
    int32_t out_T = T0 * static_cast<int32_t>(kVoiceHop);
    if (graphs_active_) {
      auto& g = codec_chunk_graphs_[static_cast<size_t>(T0 - 1)];
      if (!g.valid()) {
        DiscreteGpuDriver::GraphBuilder gb(drv_, g);
        if (!gb.begin(err) || !emit_codec_chunk(gb, T0, out_va, out_T, err) || !gb.finalize(err)) {
          drv_.destroy_graph(g);
          return false;
        }
        codec_chunk_out_va_[static_cast<size_t>(T0 - 1)] = out_va;
      }
      out_va = codec_chunk_out_va_[static_cast<size_t>(T0 - 1)];
      if (!drv_.replay_graph(g, err)) return false;
    } else {
      DiscreteGpuDriver::EagerBuilder eb(drv_);
      if (!emit_codec_chunk(eb, T0, out_va, out_T, err)) return false;
    }
    pt_pos += T0;

    out_samples.resize(static_cast<size_t>(out_T));
    const size_t out_off = (out_va == a_va) ? csc_a_off_ : csc_b_off_;
    return drv_.copy_d2h(out_samples.data(), out_va, codec_scratch_buf_, out_off,
                         static_cast<size_t>(out_T) * sizeof(float), err);
  }

  // --- Members ---
  bool loaded_ = false;
  bool graphs_active_ = false;
  DiscreteGpuDriver drv_{};
  VoiceShelf shelf_{};
  kps::keel::TokenizerTable tokenizer_{};
  biweave_q8::BiweaveGgufArchive talker_gguf_{};
  biweave_q8::BiweaveGgufArchive codec_gguf_{};

  // Host mmap pointers into talker_gguf_
  const uint8_t* host_text_emb_q8_ = nullptr;
  const uint16_t* host_tp_fc1_w_ = nullptr;
  const uint16_t* host_tp_fc1_b_ = nullptr;
  const uint16_t* host_tp_fc2_w_ = nullptr;
  const uint16_t* host_tp_fc2_b_ = nullptr;
  const uint16_t* host_sound_emb_bf16_ = nullptr;
  std::array<const uint16_t*, kVoiceBooks - 1u> host_cp_emb_bf16_{};
  std::vector<std::vector<float>> cached_special_word_rows_;
  std::vector<float> pad_word_row_;

  // Host pre-projected codec books [16][2048 * 512]
  std::array<std::vector<float>, kVoiceBooks> host_codec_books_{};

  // GPU Talker + Code Predictor weights & buffers
  DiscreteGpuAlloc talker_w_buf_{};
  DiscreteGpuAlloc talker_kv_buf_{};
  DiscreteGpuAlloc talker_scratch_buf_{};
  DiscreteGpuAlloc cp_kv_buf_{};
  DiscreteGpuAlloc cp_scratch_buf_{};

  std::array<LayerWeightsGpu, kTalkerLayers> talker_layers_{};
  uint64_t talker_final_norm_va_ = 0ull;
  uint64_t talker_head_va_ = 0ull;
  uint64_t talker_inv_freq_va_ = 0ull;
  uint64_t tp_fc1_w_va_ = 0ull, tp_fc1_b_va_ = 0ull;
  uint64_t tp_fc2_w_va_ = 0ull, tp_fc2_b_va_ = 0ull;
  size_t talker_kv_layer_bytes_ = 0u;

  std::array<LayerWeightsGpu, kCpLayers> cp_layers_{};
  uint64_t cp_final_norm_va_ = 0ull;
  uint64_t cp_proj_w_va_ = 0ull;
  uint64_t cp_proj_b_va_ = 0ull;
  std::array<uint64_t, kVoiceBooks - 1u> cp_head_va_{};
  size_t cp_kv_layer_bytes_ = 0u;

  size_t ts_x_off_ = 0u, ts_a_off_ = 0u, ts_q_off_ = 0u, ts_k_off_ = 0u, ts_v_off_ = 0u;
  size_t ts_attn_off_ = 0u, ts_gate_off_ = 0u, ts_up_off_ = 0u, ts_logits_off_ = 0u, ts_pos_off_ = 0u;
  size_t cs_xin_off_ = 0u, cs_x_off_ = 0u, cs_a_off_ = 0u, cs_q_off_ = 0u, cs_k_off_ = 0u, cs_v_off_ = 0u;
  size_t cs_attn_off_ = 0u, cs_gate_off_ = 0u, cs_up_off_ = 0u, cs_logits_off_ = 0u;

  DiscretePrebakedGraph talker_decode_graph_{};
  std::array<DiscretePrebakedGraph, kVoiceBooks - 1u> cp_step_graphs_{};

  // GPU Codec Decoder weights & buffers
  DiscreteGpuAlloc codec_w_buf_{};
  DiscreteGpuAlloc codec_state_buf_{};
  DiscreteGpuAlloc codec_scratch_buf_{};
  size_t codec_state_bytes_ = 0u;
  size_t pt_kv_layer_bytes_ = 0u;

  ConvWeightsGpu codec_pre_conv_{};
  uint64_t pt_in_w_va_ = 0ull, pt_in_b_va_ = 0ull;
  uint64_t pt_out_w_va_ = 0ull, pt_out_b_va_ = 0ull;
  uint64_t pt_final_norm_va_ = 0ull, pt_inv_freq_va_ = 0ull;
  std::array<LayerWeightsGpu, kPtLayers> pt_layers_{};
  std::array<LiftWeightsGpu, 2> codec_lifts_{};
  ConvWeightsGpu codec_first_conv_{};
  std::array<RiseWeightsGpu, 4> codec_rises_{};
  SnakeWeightsGpu codec_last_act_{};
  ConvWeightsGpu codec_last_conv_{};

  size_t csc_a_off_ = 0u, csc_b_off_ = 0u, csc_res_off_ = 0u, csc_col_off_ = 0u, csc_past_tmp_off_ = 0u;
  size_t csc_pt_q_off_ = 0u, csc_pt_k_off_ = 0u, csc_pt_v_off_ = 0u, csc_pt_attn_off_ = 0u;
  size_t csc_pt_gate_off_ = 0u, csc_pt_up_off_ = 0u, csc_pt_pos_off_ = 0u;
  std::array<DiscretePrebakedGraph, kCodecMaxChunk> codec_chunk_graphs_{};
  std::array<uint64_t, kCodecMaxChunk> codec_chunk_out_va_{};

  std::unordered_map<std::string, CodecStreamSnapshot> warm_codec_cache_;
};

#endif  // ANNUL_HAS_CATALYST_CUDA || ANNUL_HAS_CATALYST_AQL || ANNUL_HAS_CATALYST_ZE

}  // namespace kps::keel::biweave_voice
