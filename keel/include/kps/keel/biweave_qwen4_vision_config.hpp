// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Shared Vision Trunk Configuration,
// Preprocessing & Axial-2D-RoPE / Bilinear-PosEmbed Schedule Builder
// (`Qwen/Qwen4-35B-A3B` `qwen4_moe_vision` ViT).
//
// Canonical architecture contracts (verified against Qwen/Qwen4-35B-A3B):
//   - 27 full-attention layers (no window attention), hidden=1152, heads=16, head_dim=72,
//     intermediate=4304, activation=gelu_pytorch_tanh, LayerNorm(eps=1e-6) with bias.
//   - Patch embedder: Conv3d(3 -> 1152, k=[2,16,16], stride=[2,16,16], bias=True).
//     Single-image / identical-pair fast path uses FP32-summed Conv2d kernel `w_sum_f32`
//     (`max_abs_err < 1e-5` vs duplicated-frame Conv3d; BF16 re-rounding fails `< 1e-3`).
//   - Position table: `pos_embed [2304, 1152]` (48x48), bilinearly interpolated with
//     `align_corners=true` (no `ln_pre`).
//   - Axial 2D RoPE: 0-indexed (ph, pw), spatial_dim=36 (18 H freqs, 18 W freqs),
//     recomposed as [H, W, H, W] (72), theta=10000.0, applied in FP32 with rotate_half.
//   - Per-temporal-slice attention: `cu_seqlens = {0, S, 2*S, ..., T*S}` so each frame pair
//     attends strictly within its own spatial slice.
//   - Patch order: block-grouped `(t, bh, bw, mh, mw)` so post-`merger.norm(eps=1e-6)` 2x2
//     spatial merge is contiguous subpatch-major `yrow[k * 1152 + c]` (k = mh * 2 + mw) -> 4608.
//   - Per-LLM adapter (`vision_proj`): Linear(4608 -> llm_hidden) -> exact erf GELU ->
//     Linear(llm_hidden -> llm_hidden) + target-specific output RMSNorm calibration
//     (weightless RMS=1.0 for Muse Glimmer 1.5 H=6656; learned-gamma RMSNorm for oss120b H=2880).

#pragma once

#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/muse_vision_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kps::keel::biweave_vision {

enum class BiweaveAdapterNormMode : uint8_t {
  // Muse Glimmer 1.5 (H=6656): text tokens undergo weightless RMSNorm (RMS=1.0, eps=1e-5)
  // before layer 0; vision rows scatter after embed_norm, so vision_proj ends with
  // weightless RMSNorm(eps=1e-5).
  WeightlessRmsNorm = 0,
  // oss120b / Hearth (H=2880): raw Q8_0 token_embd enters layer 0 with NO embedding RMSNorm
  // (empirical RMS ~0.04-0.12). vision_proj ends with RMSNorm(eps=1e-5) * learned_gamma
  // initialized to mean_tok_rms(token_embd.weight).
  LearnedGammaRmsNorm = 1,
};

struct BiweaveQwen4VisionConfig {
  int32_t hidden_size = 1152;
  int32_t num_heads = 16;
  int32_t head_dim = 72;
  int32_t intermediate_size = 4304;
  int32_t num_layers = 27;
  int32_t in_channels = 3;
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;
  int32_t spatial_merge_size = 2;
  int32_t num_position_embeddings = 2304;  // 48 x 48
  int32_t pos_grid_size = 48;
  float layer_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
  std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};
  int64_t image_min_pixels = 65536;
  int64_t image_max_pixels = 16777216;
  int64_t video_min_pixels = 4096;
  int64_t video_max_pixels = 25165824;

  // Target LLM adapter defaults (overridden per target LLM)
  int32_t text_hidden_size = 6656;
  BiweaveAdapterNormMode adapter_norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float adapter_norm_eps = 1e-5f;
  float adapter_gamma_init = 1.0f;

  [[nodiscard]] int32_t spatial_unit_px() const noexcept {
    return patch_size * spatial_merge_size;  // 32 px
  }
  [[nodiscard]] int32_t merge_area() const noexcept {
    return spatial_merge_size * spatial_merge_size;  // 4
  }
  [[nodiscard]] int32_t merged_hidden_size() const noexcept {
    return hidden_size * merge_area();  // 4608
  }
  [[nodiscard]] int32_t patch_dim_2d() const noexcept {
    return in_channels * patch_size * patch_size;  // 768
  }
  [[nodiscard]] int32_t patch_dim_3d() const noexcept {
    return in_channels * temporal_patch_size * patch_size * patch_size;  // 1536
  }

  static BiweaveQwen4VisionConfig ForMuseGlimmer15() noexcept {
    BiweaveQwen4VisionConfig c;
    c.text_hidden_size = 6656;
    c.adapter_norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 1.0f;
    return c;
  }

  static BiweaveQwen4VisionConfig ForOss120b(int32_t text_hidden_size = 2880) noexcept {
    BiweaveQwen4VisionConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 2880;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 1.750f;
    return c;
  }

  static BiweaveQwen4VisionConfig ForDory2(int32_t text_hidden_size = 3072) noexcept {
    BiweaveQwen4VisionConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 3072;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 0.020f;
    return c;
  }

  static BiweaveQwen4VisionConfig ForMistralNano(int32_t text_hidden_size = 3072) noexcept {
    BiweaveQwen4VisionConfig c;
    c.text_hidden_size = (text_hidden_size > 0) ? text_hidden_size : 3072;
    c.adapter_norm_mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
    c.adapter_norm_eps = 1e-5f;
    c.adapter_gamma_init = 0.040f;
    return c;
  }

  // Canonical NemoChonk-Nano-95B-A7B alias (H=3072, measured token_embd Q8_0 p50 RMS=0.01915,
  // native Pixtral vision adapter output RMS=0.06564, LearnedGammaRmsNorm eps=1e-5).
  static BiweaveQwen4VisionConfig ForNemoChonkNano(int32_t text_hidden_size = 3072) noexcept {
    return ForMistralNano(text_hidden_size);
  }
};

// Matches upstream Qwen2VL / Qwen4VL smart_resize: rounds (height, width) to multiples
// of `factor` (= patch_size * spatial_merge_size = 32) preserving aspect ratio while keeping
// total pixels inside [min_pixels, max_pixels].
[[nodiscard]] inline std::pair<int32_t, int32_t> smart_resize_qwen4(
    int32_t height,
    int32_t width,
    int32_t factor = 32,
    int64_t min_pixels = 65536,
    int64_t max_pixels = 16777216) noexcept {
  const int32_t f = std::max<int32_t>(1, factor);
  const int64_t h = std::max<int64_t>(f, height);
  const int64_t w = std::max<int64_t>(f, width);
  const int64_t min_px = std::max<int64_t>(static_cast<int64_t>(f) * f, min_pixels);
  const int64_t max_px = std::max<int64_t>(min_px, max_pixels);

  int64_t h_bar = std::max<int64_t>(f, static_cast<int64_t>(std::llround(static_cast<double>(h) / f)) * f);
  int64_t w_bar = std::max<int64_t>(f, static_cast<int64_t>(std::llround(static_cast<double>(w) / f)) * f);

  if (h_bar * w_bar > max_px) {
    const double beta = std::sqrt(static_cast<double>(h * w) / static_cast<double>(max_px));
    h_bar = std::max<int64_t>(f, static_cast<int64_t>(std::floor(static_cast<double>(h) / beta / f)) * f);
    w_bar = std::max<int64_t>(f, static_cast<int64_t>(std::floor(static_cast<double>(w) / beta / f)) * f);
  } else if (h_bar * w_bar < min_px) {
    const double beta = std::sqrt(static_cast<double>(min_px) / static_cast<double>(h * w));
    h_bar = std::max<int64_t>(f, static_cast<int64_t>(std::ceil(static_cast<double>(h) * beta / f)) * f);
    w_bar = std::max<int64_t>(f, static_cast<int64_t>(std::ceil(static_cast<double>(w) * beta / f)) * f);
  }

  // Clamp defensively if ceil pushed above max_px.
  while (h_bar * w_bar > max_px && (h_bar > f || w_bar > f)) {
    if (w_bar >= h_bar && w_bar > f) w_bar -= f;
    else if (h_bar > f) h_bar -= f;
  }
  return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

struct PreprocessedBiweaveClip {
  int32_t grid_t = 0;            // Number of temporal frame pairs (>= 1)
  int32_t grid_h = 0;            // Patch rows per frame (multiple of spatial_merge_size)
  int32_t grid_w = 0;            // Patch cols per frame (multiple of spatial_merge_size)
  int32_t merged_h = 0;          // grid_h / 2
  int32_t merged_w = 0;          // grid_w / 2
  int32_t num_patches = 0;       // grid_t * grid_h * grid_w
  int32_t num_merged_tokens = 0; // grid_t * merged_h * merged_w
  int32_t source_frames = 0;     // Original input frame count (1 for image)
  bool odd_tail_duplicated = false;
  bool is_single_image_fast_path = false;
  uint64_t content_hash = 0;

  // When is_single_image_fast_path == true:
  //   patches_2d_f32 has shape [num_patches, 3 * 16 * 16] in (c, py, px) layout,
  //   patch row order = (bh, bw, mh, mw) for zero-copy 2x2 spatial merge.
  // Otherwise (video with distinct paired frames):
  //   patches_3d_f32 has shape [num_patches, 3 * 2 * 16 * 16] in (c, t_local, py, px) layout,
  //   patch row order = (t, bh, bw, mh, mw).
  std::vector<float> patches_2d_f32;
  std::vector<float> patches_3d_f32;

  // Zero-CPU GPU deferred RGB payload: populated by HTTP / Stage-0 ingest when a GPU
  // vision pipeline (Metal, CUDA, AQL, or Level-Zero) is active so Catmull-Rom bicubic
  // resize + normalization + block-ordered patchify run 100% on GPU without CPU resize.
  gemma4::ImageBuffer deferred_gpu_rgb{};
  int64_t deferred_max_pixels = 0;
  int64_t deferred_min_pixels = 0;

  [[nodiscard]] bool has_deferred_gpu_rgb() const noexcept {
    return deferred_gpu_rgb.width > 0u && deferred_gpu_rgb.height > 0u &&
           deferred_gpu_rgb.rgb_f32.size() ==
               static_cast<size_t>(deferred_gpu_rgb.width) *
                   static_cast<size_t>(deferred_gpu_rgb.height) * 3u;
  }
};

namespace detail {

inline void pack_frame_pair_block_ordered(
    const float* rgb0,
    const float* rgb1,  // nullptr => single-image 2D fast path
    int32_t target_h,
    int32_t target_w,
    const BiweaveQwen4VisionConfig& cfg,
    float* dst_out) noexcept {
  const int32_t p = cfg.patch_size;
  const int32_t ms = cfg.spatial_merge_size;
  const int32_t grid_h = target_h / p;
  const int32_t grid_w = target_w / p;
  const int32_t merged_h = grid_h / ms;
  const int32_t merged_w = grid_w / ms;
  const int32_t plane = p * p;
  const int32_t stride_c = (rgb1 != nullptr) ? (cfg.temporal_patch_size * plane) : plane;
  const int32_t row_dim = cfg.in_channels * stride_c;
  const std::array<float, 3> inv_std = {
      1.0f / cfg.image_std[0], 1.0f / cfg.image_std[1], 1.0f / cfg.image_std[2]};

  int32_t patch_idx = 0;
  for (int32_t bh = 0; bh < merged_h; ++bh) {
    for (int32_t bw = 0; bw < merged_w; ++bw) {
      for (int32_t mh = 0; mh < ms; ++mh) {
        const int32_t gy = bh * ms + mh;
        for (int32_t mw = 0; mw < ms; ++mw) {
          const int32_t gx = bw * ms + mw;
          float* dst = dst_out + static_cast<size_t>(patch_idx++) * static_cast<size_t>(row_dim);
          for (int32_t py = 0; py < p; ++py) {
            const int32_t y = gy * p + py;
            const size_t y_base = static_cast<size_t>(y) * static_cast<size_t>(target_w);
            for (int32_t px = 0; px < p; ++px) {
              const int32_t x = gx * p + px;
              const size_t off3 = (y_base + static_cast<size_t>(x)) * 3u;
              const int32_t pp = py * p + px;
              for (int32_t c = 0; c < 3; ++c) {
                const float v0 = (rgb0[off3 + static_cast<size_t>(c)] - cfg.image_mean[static_cast<size_t>(c)]) *
                                 inv_std[static_cast<size_t>(c)];
                if (rgb1 == nullptr) {
                  dst[c * plane + pp] = v0;
                } else {
                  const float v1 = (rgb1[off3 + static_cast<size_t>(c)] - cfg.image_mean[static_cast<size_t>(c)]) *
                                   inv_std[static_cast<size_t>(c)];
                  dst[c * stride_c + pp] = v0;
                  dst[c * stride_c + plane + pp] = v1;
                }
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace detail

// Preprocess a single RGB image using the single-image Conv2d fast path (`w_sum_f32`).
[[nodiscard]] inline PreprocessedBiweaveClip preprocess_biweave_image(
    const gemma4::ImageBuffer& src,
    const BiweaveQwen4VisionConfig& cfg,
    int64_t max_pixels_override = 0,
    int64_t min_pixels_override = 0) {
  PreprocessedBiweaveClip out;
  const int64_t min_px = (min_pixels_override > 0) ? min_pixels_override : cfg.image_min_pixels;
  const int64_t max_px = (max_pixels_override > 0) ? max_pixels_override : cfg.image_max_pixels;
  const auto [target_h, target_w] = smart_resize_qwen4(
      static_cast<int32_t>(src.height), static_cast<int32_t>(src.width),
      cfg.spatial_unit_px(), min_px, max_px);

  std::vector<float> resized_rgb;
  gemma4::detail::resize_rgb_image(
      src, static_cast<uint32_t>(target_w), static_cast<uint32_t>(target_h),
      gemma4::ResizeInterpolation::Bicubic, /*antialias=*/true, resized_rgb);

  out.grid_t = 1;
  out.grid_h = target_h / cfg.patch_size;
  out.grid_w = target_w / cfg.patch_size;
  out.merged_h = out.grid_h / cfg.spatial_merge_size;
  out.merged_w = out.grid_w / cfg.spatial_merge_size;
  out.num_patches = out.grid_h * out.grid_w;
  out.num_merged_tokens = out.merged_h * out.merged_w;
  out.source_frames = 1;
  out.odd_tail_duplicated = false;
  out.is_single_image_fast_path = true;

  uint64_t h = 14695981039346656037ull;
  h = muse_vision::fnv1a_update(h, &target_h, sizeof(target_h));
  h = muse_vision::fnv1a_update(h, &target_w, sizeof(target_w));
  h = muse_vision::fnv1a_update(h, resized_rgb.data(), resized_rgb.size() * sizeof(float));
  out.content_hash = h;

  out.patches_2d_f32.resize(static_cast<size_t>(out.num_patches) * static_cast<size_t>(cfg.patch_dim_2d()));
  detail::pack_frame_pair_block_ordered(
      resized_rgb.data(), nullptr, target_h, target_w, cfg, out.patches_2d_f32.data());
  return out;
}

// Construct an O(1)-metadata Zero-CPU deferred image clip without running CPU Catmull-Rom
// resize or patchify. GPU engines consume `deferred_gpu_rgb` directly via hardware resize+patchify;
// CPU callers materialize `patches_2d_f32` lazily via `materialize_biweave_clip_for_cpu()`.
[[nodiscard]] inline PreprocessedBiweaveClip make_deferred_biweave_image_clip(
    gemma4::ImageBuffer src,
    const BiweaveQwen4VisionConfig& cfg,
    int64_t max_pixels_override = 0,
    int64_t min_pixels_override = 0) {
  PreprocessedBiweaveClip out;
  if (src.width == 0u || src.height == 0u ||
      src.rgb_f32.size() != static_cast<size_t>(src.width) * static_cast<size_t>(src.height) * 3u) {
    return out;
  }
  const int64_t min_px = (min_pixels_override > 0) ? min_pixels_override : cfg.image_min_pixels;
  const int64_t max_px = (max_pixels_override > 0) ? max_pixels_override : cfg.image_max_pixels;
  const auto [target_h, target_w] = smart_resize_qwen4(
      static_cast<int32_t>(src.height), static_cast<int32_t>(src.width),
      cfg.spatial_unit_px(), min_px, max_px);

  out.grid_t = 1;
  out.grid_h = target_h / cfg.patch_size;
  out.grid_w = target_w / cfg.patch_size;
  out.merged_h = out.grid_h / cfg.spatial_merge_size;
  out.merged_w = out.grid_w / cfg.spatial_merge_size;
  out.num_patches = out.grid_h * out.grid_w;
  out.num_merged_tokens = out.merged_h * out.merged_w;
  out.source_frames = 1;
  out.odd_tail_duplicated = false;
  out.is_single_image_fast_path = true;

  uint64_t h = 14695981039346656037ull;
  const uint32_t sw = src.width;
  const uint32_t sh = src.height;
  h = muse_vision::fnv1a_update(h, &target_h, sizeof(target_h));
  h = muse_vision::fnv1a_update(h, &target_w, sizeof(target_w));
  h = muse_vision::fnv1a_update(h, &sw, sizeof(sw));
  h = muse_vision::fnv1a_update(h, &sh, sizeof(sh));
  h = muse_vision::fnv1a_update(h, src.rgb_f32.data(), src.rgb_f32.size() * sizeof(float));
  out.content_hash = h;

  out.deferred_gpu_rgb = std::move(src);
  out.deferred_max_pixels = max_px;
  out.deferred_min_pixels = min_px;
  return out;
}

[[nodiscard]] inline PreprocessedBiweaveClip materialize_biweave_clip_for_cpu(
    const PreprocessedBiweaveClip& clip,
    const BiweaveQwen4VisionConfig& cfg) {
  if (!clip.patches_2d_f32.empty() || !clip.patches_3d_f32.empty() ||
      !clip.has_deferred_gpu_rgb()) {
    return clip;
  }
  auto mat = preprocess_biweave_image(
      clip.deferred_gpu_rgb, cfg, clip.deferred_max_pixels, clip.deferred_min_pixels);
  mat.content_hash = clip.content_hash;
  return mat;
}

// Preprocess a sequence of RGB video frames with uniform per-clip (target_h, target_w),
// temporal frame pairing `(frame[2p], frame[2p+1])`, and odd-frame tail duplication
// `(frame[F-1], frame[F-1])` matching upstream Qwen-VL video semantics.
[[nodiscard]] inline PreprocessedBiweaveClip preprocess_biweave_video_frames(
    std::span<const gemma4::ImageBuffer> frames,
    const BiweaveQwen4VisionConfig& cfg,
    int64_t max_pixels_per_frame_override = 0,
    int64_t min_pixels_per_frame_override = 0) {
  PreprocessedBiweaveClip out;
  if (frames.empty()) return out;
  if (frames.size() == 1u) {
    return preprocess_biweave_image(
        frames[0], cfg,
        (max_pixels_per_frame_override > 0) ? max_pixels_per_frame_override : cfg.image_max_pixels,
        (min_pixels_per_frame_override > 0) ? min_pixels_per_frame_override : cfg.video_min_pixels);
  }

  const int32_t f_count = static_cast<int32_t>(frames.size());
  const int32_t t_pairs = (f_count + 1) / 2;
  const int64_t min_px = (min_pixels_per_frame_override > 0) ? min_pixels_per_frame_override : cfg.video_min_pixels;
  const int64_t default_max_per_frame = std::max<int64_t>(min_px, cfg.video_max_pixels / std::max<int32_t>(1, f_count));
  const int64_t max_px = (max_pixels_per_frame_override > 0) ? max_pixels_per_frame_override : default_max_per_frame;

  const auto [target_h, target_w] = smart_resize_qwen4(
      static_cast<int32_t>(frames[0].height), static_cast<int32_t>(frames[0].width),
      cfg.spatial_unit_px(), min_px, max_px);

  std::vector<std::vector<float>> resized(static_cast<size_t>(f_count));
  uint64_t h = 14695981039346656037ull;
  h = muse_vision::fnv1a_update(h, &f_count, sizeof(f_count));
  h = muse_vision::fnv1a_update(h, &target_h, sizeof(target_h));
  h = muse_vision::fnv1a_update(h, &target_w, sizeof(target_w));
  for (int32_t i = 0; i < f_count; ++i) {
    gemma4::detail::resize_rgb_image(
        frames[static_cast<size_t>(i)],
        static_cast<uint32_t>(target_w), static_cast<uint32_t>(target_h),
        gemma4::ResizeInterpolation::Bicubic, /*antialias=*/true, resized[static_cast<size_t>(i)]);
    h = muse_vision::fnv1a_update(
        h, resized[static_cast<size_t>(i)].data(),
        resized[static_cast<size_t>(i)].size() * sizeof(float));
  }

  out.grid_t = t_pairs;
  out.grid_h = target_h / cfg.patch_size;
  out.grid_w = target_w / cfg.patch_size;
  out.merged_h = out.grid_h / cfg.spatial_merge_size;
  out.merged_w = out.grid_w / cfg.spatial_merge_size;
  const int32_t patches_per_pair = out.grid_h * out.grid_w;
  out.num_patches = out.grid_t * patches_per_pair;
  out.num_merged_tokens = out.grid_t * out.merged_h * out.merged_w;
  out.source_frames = f_count;
  out.odd_tail_duplicated = ((f_count & 1) != 0);
  out.is_single_image_fast_path = false;
  out.content_hash = h;

  const size_t pdim3 = static_cast<size_t>(cfg.patch_dim_3d());
  out.patches_3d_f32.resize(static_cast<size_t>(out.num_patches) * pdim3);
  for (int32_t p = 0; p < t_pairs; ++p) {
    const int32_t idx0 = p * 2;
    const int32_t idx1 = std::min(idx0 + 1, f_count - 1);  // odd tail duplicates last frame
    float* dst = out.patches_3d_f32.data() +
                 static_cast<size_t>(p) * static_cast<size_t>(patches_per_pair) * pdim3;
    detail::pack_frame_pair_block_ordered(
        resized[static_cast<size_t>(idx0)].data(),
        resized[static_cast<size_t>(idx1)].data(),
        target_h, target_w, cfg, dst);
  }
  return out;
}

struct BiweaveVisionSchedule {
  int32_t grid_t = 0;
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t num_patches = 0;
  int32_t num_merged_tokens = 0;

  // Per-temporal-slice attention segment boundaries: {0, S, 2*S, ..., grid_t*S}
  std::vector<int32_t> cu_seqlens;

  // Bilinear align_corners=true pos_embed lookup indices & weights: [num_patches * 4]
  std::vector<int32_t> pos_idx;
  std::vector<float> pos_w;

  // Axial 2D RoPE cos/sin tables in [H_0..17, W_0..17, H_0..17, W_0..17] layout: [num_patches * head_dim]
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
};

[[nodiscard]] inline BiweaveVisionSchedule build_biweave_vision_schedule(
    int32_t grid_t,
    int32_t grid_h,
    int32_t grid_w,
    const BiweaveQwen4VisionConfig& cfg) {
  BiweaveVisionSchedule sched;
  const int32_t ms = cfg.spatial_merge_size;
  const int32_t merged_h = grid_h / ms;
  const int32_t merged_w = grid_w / ms;
  const int32_t patches_per_pair = grid_h * grid_w;
  const int32_t S = grid_t * patches_per_pair;

  sched.grid_t = grid_t;
  sched.grid_h = grid_h;
  sched.grid_w = grid_w;
  sched.num_patches = S;
  sched.num_merged_tokens = grid_t * merged_h * merged_w;

  // Per-temporal-slice attention boundaries (zero cross-frame RoPE collisions).
  sched.cu_seqlens.resize(static_cast<size_t>(grid_t) + 1u);
  for (int32_t t = 0; t <= grid_t; ++t) {
    sched.cu_seqlens[static_cast<size_t>(t)] = t * patches_per_pair;
  }

  // Bilinear align_corners=true interpolation coordinates over 48x48 pos_embed grid.
  const int32_t G = cfg.pos_grid_size;
  std::vector<int32_t> hy0(static_cast<size_t>(grid_h)), hy1(static_cast<size_t>(grid_h));
  std::vector<float> wy0(static_cast<size_t>(grid_h)), wy1(static_cast<size_t>(grid_h));
  for (int32_t y = 0; y < grid_h; ++y) {
    const double src = (grid_h > 1)
                           ? (static_cast<double>(y) * static_cast<double>(G - 1) / static_cast<double>(grid_h - 1))
                           : 0.0;
    const int32_t i0 = std::clamp(static_cast<int32_t>(std::floor(src)), 0, G - 1);
    const int32_t i1 = std::min(i0 + 1, G - 1);
    const float f1 = static_cast<float>(src - static_cast<double>(i0));
    hy0[static_cast<size_t>(y)] = i0;
    hy1[static_cast<size_t>(y)] = i1;
    wy1[static_cast<size_t>(y)] = f1;
    wy0[static_cast<size_t>(y)] = 1.0f - f1;
  }

  std::vector<int32_t> wx_i0(static_cast<size_t>(grid_w)), wx_i1(static_cast<size_t>(grid_w));
  std::vector<float> wx0(static_cast<size_t>(grid_w)), wx1(static_cast<size_t>(grid_w));
  for (int32_t x = 0; x < grid_w; ++x) {
    const double src = (grid_w > 1)
                           ? (static_cast<double>(x) * static_cast<double>(G - 1) / static_cast<double>(grid_w - 1))
                           : 0.0;
    const int32_t i0 = std::clamp(static_cast<int32_t>(std::floor(src)), 0, G - 1);
    const int32_t i1 = std::min(i0 + 1, G - 1);
    const float f1 = static_cast<float>(src - static_cast<double>(i0));
    wx_i0[static_cast<size_t>(x)] = i0;
    wx_i1[static_cast<size_t>(x)] = i1;
    wx1[static_cast<size_t>(x)] = f1;
    wx0[static_cast<size_t>(x)] = 1.0f - f1;
  }

  // Axial 2D RoPE inverse frequencies: spatial_dim = head_dim / 2 = 36 -> 18 freqs per axis.
  const int32_t hd = cfg.head_dim;
  const int32_t spatial_dim = hd / 2;
  const int32_t q_hd = spatial_dim / 2;  // 18
  std::vector<double> inv_freq(static_cast<size_t>(q_hd));
  for (int32_t k = 0; k < q_hd; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                       static_cast<double>(2 * k) / static_cast<double>(spatial_dim));
  }

  sched.pos_idx.resize(static_cast<size_t>(S) * 4u);
  sched.pos_w.resize(static_cast<size_t>(S) * 4u);
  sched.rope_cos.resize(static_cast<size_t>(S) * static_cast<size_t>(hd));
  sched.rope_sin.resize(static_cast<size_t>(S) * static_cast<size_t>(hd));

  // Emit in locked block-grouped `(t, bh, bw, mh, mw)` order.
  int32_t row = 0;
  for (int32_t t = 0; t < grid_t; ++t) {
    for (int32_t bh = 0; bh < merged_h; ++bh) {
      for (int32_t bw = 0; bw < merged_w; ++bw) {
        for (int32_t mh = 0; mh < ms; ++mh) {
          const int32_t gy = bh * ms + mh;
          const int32_t y0 = hy0[static_cast<size_t>(gy)];
          const int32_t y1 = hy1[static_cast<size_t>(gy)];
          const float fy0 = wy0[static_cast<size_t>(gy)];
          const float fy1 = wy1[static_cast<size_t>(gy)];
          for (int32_t mw = 0; mw < ms; ++mw) {
            const int32_t gx = bw * ms + mw;
            const int32_t x0 = wx_i0[static_cast<size_t>(gx)];
            const int32_t x1 = wx_i1[static_cast<size_t>(gx)];
            const float fx0 = wx0[static_cast<size_t>(gx)];
            const float fx1 = wx1[static_cast<size_t>(gx)];

            const size_t pbase = static_cast<size_t>(row) * 4u;
            sched.pos_idx[pbase + 0u] = y0 * G + x0;
            sched.pos_idx[pbase + 1u] = y0 * G + x1;
            sched.pos_idx[pbase + 2u] = y1 * G + x0;
            sched.pos_idx[pbase + 3u] = y1 * G + x1;
            sched.pos_w[pbase + 0u] = fy0 * fx0;
            sched.pos_w[pbase + 1u] = fy0 * fx1;
            sched.pos_w[pbase + 2u] = fy1 * fx0;
            sched.pos_w[pbase + 3u] = fy1 * fx1;

            // 0-indexed [H, W, H, W] axial 2D RoPE recomposition.
            float* c_dst = sched.rope_cos.data() + static_cast<size_t>(row) * static_cast<size_t>(hd);
            float* s_dst = sched.rope_sin.data() + static_cast<size_t>(row) * static_cast<size_t>(hd);
            for (int32_t k = 0; k < q_hd; ++k) {
              const double ang_h = static_cast<double>(gy) * inv_freq[static_cast<size_t>(k)];
              const double ang_w = static_cast<double>(gx) * inv_freq[static_cast<size_t>(k)];
              const float ch = static_cast<float>(std::cos(ang_h));
              const float sh = static_cast<float>(std::sin(ang_h));
              const float cw = static_cast<float>(std::cos(ang_w));
              const float sw = static_cast<float>(std::sin(ang_w));
              c_dst[k] = ch;
              s_dst[k] = sh;
              c_dst[q_hd + k] = cw;
              s_dst[q_hd + k] = sw;
              c_dst[spatial_dim + k] = ch;
              s_dst[spatial_dim + k] = sh;
              c_dst[spatial_dim + q_hd + k] = cw;
              s_dst[spatial_dim + q_hd + k] = sw;
            }
            ++row;
          }
        }
      }
    }
  }
  return sched;
}

}  // namespace kps::keel::biweave_vision
