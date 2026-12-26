// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Gemma-4 Multimodal & Text Architecture Contract.
//
// Defines explicit per-layer geometry (layer_types, kv_producer_layer, head_dim_per_layer),
// dual RoPE schedules (default sliding vs proportional full), vision/audio encoder config,
// upper-layer latent loop-depth dial config, special token IDs, and VRAM budget layouts.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace kps::keel::gemma4 {

inline constexpr int32_t kGemma4E2BNumLayers = 35;
inline constexpr int32_t kGemma4E2BFirstKvSharedLayer = 15;
inline constexpr int32_t kGemma4E2BNumKvSharedLayers = 20;
inline constexpr int32_t kGemma4DefaultSlidingWindow = 512;
inline constexpr int32_t kGemma4SlidingRingTokens = 576;  // 9 pages * 64 tokens
inline constexpr int32_t kGemma4KvPageTokens = 64;
inline constexpr uint32_t kGemma4DefaultPreprocVersion = 1u;
inline constexpr uint32_t kGemma4MaxDecodePixels = 4096u;
inline constexpr int32_t kGemma4MaxAudioMelFrames = 1500;

enum class Gemma4LayerType : uint8_t {
  SlidingAttention = 0,
  FullAttention = 1,
};

enum class Gemma4RopeType : uint8_t {
  Default = 0,
  Proportional = 1,
};

enum class Gemma4VramProfile : uint8_t {
  ProfileA_Bf16 = 0,
  ProfileB_HybridQ8 = 1,
};

struct Gemma4RopeConfig {
  Gemma4RopeType type = Gemma4RopeType::Default;
  double theta = 10000.0;
  double partial_rotary_factor = 1.0;
};

struct Gemma4VisionConfig {
  int32_t hidden_size = 768;
  int32_t intermediate_size = 3072;
  int32_t num_hidden_layers = 16;
  int32_t num_attention_heads = 12;
  int32_t num_key_value_heads = 12;
  int32_t head_dim = 64;
  int32_t patch_size = 16;
  int32_t pooling_kernel_size = 3;
  int32_t default_output_length = 280;
  int32_t position_embedding_size = 10240;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 100.0;
  bool use_clipped_linears = true;
  bool standardize = false;

  [[nodiscard]] constexpr int32_t max_patches() const noexcept {
    return default_output_length * pooling_kernel_size * pooling_kernel_size;
  }
};

struct Gemma4AudioConfig {
  int32_t hidden_size = 1024;
  int32_t intermediate_size = 4096;
  int32_t num_hidden_layers = 12;
  int32_t num_attention_heads = 8;
  int32_t head_dim = 128;
  int32_t output_proj_dims = 1536;
  int32_t conv_kernel_size = 5;
  std::array<int32_t, 2> subsampling_conv_channels{128, 32};
  int32_t attention_chunk_size = 12;
  int32_t attention_context_left = 13;
  int32_t attention_context_right = 0;
  float attention_logit_cap = 50.0f;
  float attention_invalid_logits_value = -1e9f;
  float residual_weight = 0.5f;
  float rms_norm_eps = 1e-6f;
  bool use_clipped_linears = true;
  int32_t mel_bins = 128;
  int32_t max_audio_frames = kGemma4MaxAudioMelFrames;
};

struct Gemma4UpperLoopConfig {
  int32_t start_layer = kGemma4E2BFirstKvSharedLayer;
  int32_t end_layer = kGemma4E2BNumLayers;
  int32_t default_passes = 1;
  int32_t max_passes = 4;
  float damping_alpha = 0.25f;
  bool has_trained_g_res = false;
};

struct Gemma4SpecialTokens {
  uint32_t pad_token_id = 0u;
  uint32_t eos_token_id = 1u;
  uint32_t bos_token_id = 2u;
  uint32_t unk_token_id = 3u;
  uint32_t boi_token_id = 255999u;
  uint32_t boa_token_id = 256000u;
  uint32_t image_token_id = 258880u;
  uint32_t audio_token_id = 258881u;
  uint32_t eoi_token_id = 258882u;
  uint32_t eoa_token_id = 258883u;
  uint32_t video_token_id = 258884u;
};

struct Gemma4ClippableBounds {
  float input_min = -std::numeric_limits<float>::infinity();
  float input_max = std::numeric_limits<float>::infinity();
  float output_min = -std::numeric_limits<float>::infinity();
  float output_max = std::numeric_limits<float>::infinity();
};

struct Gemma4ArchConfig {
  uint32_t vocab_size = 262144u;
  uint32_t vocab_size_per_layer_input = 262144u;
  int32_t hidden_size = 1536;
  int32_t num_hidden_layers = kGemma4E2BNumLayers;
  int32_t num_attention_heads = 8;
  int32_t num_key_value_heads = 1;
  int32_t head_dim = 256;
  int32_t global_head_dim = 512;
  int32_t num_global_key_value_heads = 0;  // 0 => same as num_key_value_heads (e.g., 4 on Gemma-4-31B)
  int32_t intermediate_size = 6144;
  int32_t ple_dim = 256;
  int32_t sliding_window = kGemma4DefaultSlidingWindow;
  int32_t num_kv_shared_layers = kGemma4E2BNumKvSharedLayers;
  int32_t max_position_embeddings = 131072;
  bool use_double_wide_mlp = true;
  bool bidirectional_full = false;
  bool tie_word_embeddings = true;
  bool attention_bias = false;
  bool attention_k_eq_v = false;
  bool source_bf16 = true;
  float rms_norm_eps = 1e-6f;
  float final_logit_softcapping = 30.0f;
  float attention_scale = 1.0f;
  uint32_t preproc_version = kGemma4DefaultPreprocVersion;
  std::string model_revision = "433813a669639fd7eaa83155828e9000ed357d53";

  std::vector<Gemma4LayerType> layer_types;
  std::vector<int32_t> kv_producer_layer;
  std::vector<int32_t> head_dim_per_layer;

  Gemma4RopeConfig sliding_rope{Gemma4RopeType::Default, 10000.0, 1.0};
  Gemma4RopeConfig full_rope{Gemma4RopeType::Proportional, 1000000.0, 0.25};
  Gemma4VisionConfig vision{};
  Gemma4AudioConfig audio{};
  Gemma4UpperLoopConfig upper_loop{};
  Gemma4SpecialTokens tokens{};

  int32_t engram_version = 0;
  int32_t engram_slice_dim = 0;
  std::vector<int32_t> engram_layers;

  [[nodiscard]] int32_t first_kv_shared_layer() const noexcept {
    return num_hidden_layers - num_kv_shared_layers;
  }

  [[nodiscard]] bool is_kv_shared(int32_t layer) const noexcept {
    return layer >= first_kv_shared_layer();
  }

  [[nodiscard]] bool is_full_layer(int32_t layer) const noexcept {
    if (layer < 0 || static_cast<size_t>(layer) >= layer_types.size()) return false;
    return layer_types[static_cast<size_t>(layer)] == Gemma4LayerType::FullAttention;
  }

  [[nodiscard]] int32_t full_kv_heads() const noexcept {
    return (num_global_key_value_heads > 0) ? num_global_key_value_heads : num_key_value_heads;
  }

  [[nodiscard]] int32_t kv_heads_for_layer(int32_t layer) const noexcept {
    return is_full_layer(layer) ? full_kv_heads() : num_key_value_heads;
  }

  [[nodiscard]] int32_t head_dim_for_layer(int32_t layer) const noexcept {
    if (layer >= 0 && static_cast<size_t>(layer) < head_dim_per_layer.size() &&
        head_dim_per_layer[static_cast<size_t>(layer)] > 0) {
      return head_dim_per_layer[static_cast<size_t>(layer)];
    }
    return is_full_layer(layer) ? global_head_dim : head_dim;
  }

  [[nodiscard]] int32_t mlp_dim_for_layer(int32_t layer) const noexcept {
    return (use_double_wide_mlp && is_kv_shared(layer)) ? (intermediate_size * 2)
                                                        : intermediate_size;
  }

  [[nodiscard]] int32_t producer_for_layer(int32_t layer) const noexcept {
    if (layer < 0 || layer >= num_hidden_layers) return -1;
    if (static_cast<size_t>(layer) < kv_producer_layer.size()) {
      const int32_t p = kv_producer_layer[static_cast<size_t>(layer)];
      if (p >= 0) return p;
    }
    return is_kv_shared(layer) ? -1 : layer;
  }

  [[nodiscard]] std::vector<int32_t> sliding_producer_layers() const {
    std::vector<int32_t> out;
    const int32_t first_shared = first_kv_shared_layer();
    for (int32_t i = 0; i < first_shared; ++i) {
      if (!is_full_layer(i)) out.push_back(i);
    }
    return out;
  }

  [[nodiscard]] std::vector<int32_t> full_producer_layers() const {
    std::vector<int32_t> out;
    const int32_t first_shared = first_kv_shared_layer();
    for (int32_t i = 0; i < first_shared; ++i) {
      if (is_full_layer(i)) out.push_back(i);
    }
    return out;
  }

  [[nodiscard]] int32_t last_full_producer_layer() const noexcept {
    const int32_t first_shared = first_kv_shared_layer();
    for (int32_t i = first_shared - 1; i >= 0; --i) {
      if (is_full_layer(i)) return i;
    }
    return -1;
  }

  [[nodiscard]] std::vector<int32_t> upper_full_layers() const {
    std::vector<int32_t> out;
    const int32_t first_shared = first_kv_shared_layer();
    for (int32_t i = first_shared; i < num_hidden_layers; ++i) {
      if (is_full_layer(i)) out.push_back(i);
    }
    return out;
  }

  [[nodiscard]] float embed_scale() const noexcept {
    const float exact = std::sqrt(static_cast<float>(hidden_size));
    return source_bf16 ? quant::bf16_to_f32(quant::f32_to_bf16(exact)) : exact;
  }

  [[nodiscard]] float ple_embed_scale() const noexcept {
    if (ple_dim <= 0) return 1.0f;
    const float exact = std::sqrt(static_cast<float>(ple_dim));
    return source_bf16 ? quant::bf16_to_f32(quant::f32_to_bf16(exact)) : exact;
  }

  void populate_default_kv_maps() {
    layer_types.resize(static_cast<size_t>(num_hidden_layers), Gemma4LayerType::SlidingAttention);
    for (int32_t i = 0; i < num_hidden_layers; ++i) {
      // Every 5th layer (4, 9, 14, 19, 24, 29, 34) is full attention on E2B.
      if ((i % 5) == 4) {
        layer_types[static_cast<size_t>(i)] = Gemma4LayerType::FullAttention;
      }
    }
    recompute_kv_producer_and_head_dims();
  }

  void recompute_kv_producer_and_head_dims() {
    const int32_t n = num_hidden_layers;
    const int32_t first_shared = first_kv_shared_layer();
    kv_producer_layer.resize(static_cast<size_t>(n), -1);
    head_dim_per_layer.resize(static_cast<size_t>(n), head_dim);

    int32_t last_slide = -1;
    int32_t last_full = -1;
    for (int32_t i = 0; i < n; ++i) {
      const bool full = is_full_layer(i);
      head_dim_per_layer[static_cast<size_t>(i)] = full ? global_head_dim : head_dim;
      if (i < first_shared) {
        kv_producer_layer[static_cast<size_t>(i)] = i;
        if (full) {
          last_full = i;
        } else {
          last_slide = i;
        }
      } else {
        kv_producer_layer[static_cast<size_t>(i)] = full ? last_full : last_slide;
      }
    }
  }

  [[nodiscard]] static Gemma4ArchConfig default_e2b() {
    Gemma4ArchConfig cfg;
    cfg.populate_default_kv_maps();
    return cfg;
  }

  [[nodiscard]] bool validate(std::string& err, bool check_upper_loop_damping = true) const {
    if (vocab_size == 0u || hidden_size <= 0 || num_hidden_layers <= 0 ||
        num_attention_heads <= 0 || num_key_value_heads <= 0 ||
        (num_attention_heads % num_key_value_heads) != 0) {
      err = "Gemma4ArchConfig: invalid core text dimensions";
      return false;
    }
    if (head_dim <= 0 || (head_dim % 128) != 0 || global_head_dim <= 0 ||
        (global_head_dim % 128) != 0) {
      err = "Gemma4ArchConfig: head_dim and global_head_dim must be positive multiples of 128";
      return false;
    }
    if (intermediate_size <= 0 || sliding_window <= 0) {
      err = "Gemma4ArchConfig: intermediate_size and sliding_window must be > 0";
      return false;
    }
    if (num_kv_shared_layers < 0 || num_kv_shared_layers >= num_hidden_layers) {
      err = "Gemma4ArchConfig: num_kv_shared_layers out of range";
      return false;
    }
    if (layer_types.size() != static_cast<size_t>(num_hidden_layers)) {
      err = "Gemma4ArchConfig: layer_types size mismatch";
      return false;
    }
    if (kv_producer_layer.size() != static_cast<size_t>(num_hidden_layers)) {
      err = "Gemma4ArchConfig: kv_producer_layer size mismatch";
      return false;
    }
    if (head_dim_per_layer.size() != static_cast<size_t>(num_hidden_layers)) {
      err = "Gemma4ArchConfig: head_dim_per_layer size mismatch";
      return false;
    }

    const int32_t first_shared = first_kv_shared_layer();
    for (int32_t i = 0; i < num_hidden_layers; ++i) {
      const auto lt = layer_types[static_cast<size_t>(i)];
      const int32_t expected_hd =
          (lt == Gemma4LayerType::FullAttention) ? global_head_dim : head_dim;
      const int32_t hd = head_dim_per_layer[static_cast<size_t>(i)];
      if (hd != expected_hd || (hd % 128) != 0) {
        err = "Gemma4ArchConfig: head_dim_per_layer[" + std::to_string(i) +
              "] mismatches layer type";
        return false;
      }
      const int32_t prod = kv_producer_layer[static_cast<size_t>(i)];
      if (i < first_shared) {
        if (prod != -1 && prod != i) {
          err = "Gemma4ArchConfig: producing layer " + std::to_string(i) +
                " has invalid kv_producer_layer";
          return false;
        }
      } else {
        if (prod < 0 || prod >= first_shared) {
          err = "Gemma4ArchConfig: shared layer " + std::to_string(i) +
                " kv_producer_layer out of bounds [0, " + std::to_string(first_shared) + ")";
          return false;
        }
        if (layer_types[static_cast<size_t>(prod)] != lt) {
          err = "Gemma4ArchConfig: shared layer " + std::to_string(i) +
                " producer " + std::to_string(prod) + " has mismatched layer_type";
          return false;
        }
      }
    }

    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f) {
      err = "Gemma4ArchConfig: rms_norm_eps must be finite > 0";
      return false;
    }
    if (!std::isfinite(sliding_rope.theta) || sliding_rope.theta <= 0.0 ||
        !std::isfinite(full_rope.theta) || full_rope.theta <= 0.0 ||
        full_rope.partial_rotary_factor <= 0.0 || full_rope.partial_rotary_factor > 1.0) {
      err = "Gemma4ArchConfig: invalid RoPE configuration";
      return false;
    }
    if (upper_loop.default_passes <= 0 || upper_loop.max_passes < upper_loop.default_passes) {
      err = "Gemma4ArchConfig: invalid upper_loop passes";
      return false;
    }
    if (num_kv_shared_layers > 0 || upper_loop.max_passes > 1) {
      if (upper_loop.start_layer < first_shared ||
          upper_loop.end_layer > num_hidden_layers ||
          upper_loop.start_layer >= upper_loop.end_layer) {
        err = "Gemma4ArchConfig: upper_loop layer bounds must lie within KV-shared layers";
        return false;
      }
    }
    if (check_upper_loop_damping && upper_loop.max_passes > 1 && !upper_loop.has_trained_g_res &&
        (!std::isfinite(upper_loop.damping_alpha) ||
         upper_loop.damping_alpha <= 0.0f ||
         upper_loop.damping_alpha > 1.0f)) {
      err = "Gemma4ArchConfig: upper_loop damping_alpha must be in (0, 1] when max_passes > 1";
      return false;
    }
    return true;
  }
};

struct Gemma4KvPoolLayout {
  tq_kv::VellumKvQuantMode mode = tq_kv::VellumKvQuantMode::FP16;
  int32_t page_tokens = kGemma4KvPageTokens;
  int32_t n_kv_heads = 1;
  int32_t n_sliding_producers = 12;
  int32_t n_full_producers = 3;
  int32_t sliding_head_dim = 256;
  int32_t full_head_dim = 512;
  int32_t sliding_ring_tokens = kGemma4SlidingRingTokens;

  [[nodiscard]] constexpr size_t sliding_token_head_bytes() const noexcept {
    return tq_kv::kv_head_total_bytes(mode, sliding_head_dim);
  }
  [[nodiscard]] constexpr size_t full_token_head_bytes() const noexcept {
    return tq_kv::kv_head_total_bytes(mode, full_head_dim);
  }
  [[nodiscard]] constexpr size_t sliding_page_bytes_per_layer() const noexcept {
    const size_t raw = 2u * static_cast<size_t>(page_tokens) *
                       static_cast<size_t>(n_kv_heads) * sliding_token_head_bytes();
    return (raw + 255u) & ~size_t(255u);
  }
  [[nodiscard]] constexpr size_t full_page_bytes_per_layer() const noexcept {
    const size_t raw = 2u * static_cast<size_t>(page_tokens) *
                       static_cast<size_t>(n_kv_heads) * full_token_head_bytes();
    return (raw + 255u) & ~size_t(255u);
  }
  [[nodiscard]] constexpr size_t kv_bytes_for_slot(int32_t max_full_ctx) const noexcept {
    const size_t s_pages = static_cast<size_t>(
        (sliding_ring_tokens + page_tokens - 1) / page_tokens);
    const size_t f_pages = static_cast<size_t>(
        (max_full_ctx + page_tokens - 1) / page_tokens);
    return static_cast<size_t>(n_sliding_producers) * s_pages * sliding_page_bytes_per_layer() +
           static_cast<size_t>(n_full_producers) * f_pages * full_page_bytes_per_layer();
  }
};

struct Gemma4VramUsage {
  uint64_t host_mapped_bytes = 0;    // mmap virtual footprint (embed_tokens + embed_tokens_per_layer)
  uint64_t host_resident_bytes = 0;  // active host working buffers / RSS estimate
  uint64_t host_staging_bytes = 0;   // host-side staging & tiled lm_head buffers
  uint64_t device_text_bytes = 0;    // text weights resident on GPU (BF16 or Q8_0+BF16)
  uint64_t device_choice_bytes = 0;  // choice_lm + optional LoRA
  uint64_t device_vision_bytes = 0;  // vision_tower + embed_vision (when loaded)
  uint64_t device_audio_bytes = 0;   // audio_tower + embed_audio (when loaded)
  uint64_t device_kv_bytes = 0;      // sliding ring + global full KV pools
  uint64_t device_scratch_bytes = 0; // prefill/decode/tiled lm_head/encoder arena
  uint64_t media_scratch_bytes = 0;  // vision/audio encoder transient arena
  uint64_t device_alloc_bytes = 0;   // actual total GPU buffer allocations (single-counted on UMA)
  bool unified_memory = false;       // true on Apple UMA (no host/device double-counting)

  [[nodiscard]] uint64_t total_device_active_bytes() const noexcept {
    if (device_alloc_bytes > 0u) return device_alloc_bytes;
    return device_text_bytes + device_choice_bytes + device_vision_bytes +
           device_audio_bytes + device_kv_bytes + device_scratch_bytes;
  }
};

}  // namespace kps::keel::gemma4
