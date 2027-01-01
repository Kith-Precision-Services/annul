// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Pixtral Vision Configuration, Preprocessing &
// 2D Axial RoPE / Patch-Merge Schedule Builder (Mistral 5 NemoChonk-Nano).
//
// Composes existing shared helpers from muse_vision_config.hpp (image decode,
// BF16 rounding, FNV-1a hashing, aspect-preserving alignment) and
// gemma4_preproc.hpp (antialiased Catmull-Rom bicubic resize, RFC 4648 base64).
//
// Matches PixtralVisionModel + Mistral3PatchMerger + PixtralImageProcessor:
//   - 30-layer ViT (hidden=2048, heads=16, head_dim=128, ffn=6144, SwiGLU)
//   - CLIP mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
//   - 2D axial RoPE (0-indexed h/w, freqs[::2] for h, freqs[1::2] for w, [fh, fw, fh, fw])
//   - RMSNorm (eps=1e-5, no bias) on ln_pre, attention_norm, ffn_norm, pre_mm_projector_norm
//   - 2x2 spatial patch merge in F.unfold channel-major order (d, kh, kw) -> [2048, 8192]
//   - Adapter MLP: w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072] (no bias)
//   - Special token grid: ([IMG]*merged_w + [IMG_BREAK])*(merged_h-1) + [IMG]*merged_w + [IMG_END]

#pragma once

#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/muse_vision_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::keel::pixtral_vision {

inline constexpr int32_t kPixtralImageTokenId = 10;       // [IMG]
inline constexpr int32_t kPixtralImageBreakTokenId = 12;  // [IMG_BREAK]
inline constexpr int32_t kPixtralImageEndTokenId = 13;    // [IMG_END]
inline constexpr int32_t kNemoChonkAudioTokenId = 24;       // [AUDIO]
inline constexpr int32_t kNemoChonkBeginAudioTokenId = 25;  // [BEGIN_AUDIO]
inline constexpr size_t kPixtralMaxEncodedBytes = 20ull << 20;

inline constexpr std::array<float, 3> kClipImageMean = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr std::array<float, 3> kClipImageStd = {0.26862954f, 0.26130258f, 0.27577711f};

struct PixtralVisionConfig {
  int32_t hidden_size = 2048;
  int32_t num_heads = 16;
  int32_t head_dim = 128;
  int32_t intermediate_size = 6144;
  int32_t num_layers = 30;
  int32_t num_channels = 3;
  int32_t image_size = 1540;
  int32_t patch_size = 14;
  int32_t spatial_merge_size = 2;
  int32_t text_hidden_size = 3072;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  float projector_norm_eps = 1e-5f;
  int32_t max_image_tokens = 1024;
  int32_t image_token_id = kPixtralImageTokenId;
  int32_t image_break_token_id = kPixtralImageBreakTokenId;
  int32_t image_end_token_id = kPixtralImageEndTokenId;

  [[nodiscard]] int32_t patch_dim() const noexcept {
    return num_channels * patch_size * patch_size;
  }
  [[nodiscard]] int32_t merge_area() const noexcept {
    return spatial_merge_size * spatial_merge_size;
  }
  [[nodiscard]] int32_t merged_hidden_size() const noexcept {
    return hidden_size * merge_area();
  }
  [[nodiscard]] int32_t max_patches_per_side() const noexcept {
    return image_size / patch_size;
  }

  static PixtralVisionConfig DefaultNemoChonkNano() noexcept { return PixtralVisionConfig{}; }
};

// Picks integer (target_h, target_w) aligned to (patch_size * spatial_merge_size),
// preserving aspect ratio with longest side <= image_size and merged tokens <= max_tokens.
[[nodiscard]] inline std::pair<int32_t, int32_t> smart_resize_pixtral(
    int32_t height,
    int32_t width,
    const PixtralVisionConfig& cfg,
    int32_t max_tokens_override = 0) noexcept {
  const int32_t unit = std::max<int32_t>(1, cfg.patch_size * cfg.spatial_merge_size);
  const int32_t max_side_units = std::max<int32_t>(1, cfg.image_size / unit);
  const int32_t max_grid_tokens = max_side_units * max_side_units;
  const int32_t cap = std::min(
      max_grid_tokens,
      (max_tokens_override > 0) ? max_tokens_override : cfg.max_image_tokens);

  int32_t sh = std::max<int32_t>(1, height);
  int32_t sw = std::max<int32_t>(1, width);
  const int32_t longest = std::max(sh, sw);
  if (longest > cfg.image_size) {
    const double scale = static_cast<double>(cfg.image_size) / static_cast<double>(longest);
    sh = std::max<int32_t>(1, static_cast<int32_t>(std::floor(static_cast<double>(sh) * scale)));
    sw = std::max<int32_t>(1, static_cast<int32_t>(std::floor(static_cast<double>(sw) * scale)));
  }

  auto [th, tw] = muse_vision::smart_resize_muse(sh, sw, cfg.patch_size, cfg.spatial_merge_size, cap);
  const int32_t max_px = max_side_units * unit;
  if (th > max_px || tw > max_px) {
    const double scale = static_cast<double>(max_px) / static_cast<double>(std::max(th, tw));
    th = std::max<int32_t>(unit, (static_cast<int32_t>(std::floor(th * scale)) / unit) * unit);
    tw = std::max<int32_t>(unit, (static_cast<int32_t>(std::floor(tw * scale)) / unit) * unit);
  }
  return {th, tw};
}

struct PreprocessedPixtralImage {
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t merged_h = 0;
  int32_t merged_w = 0;
  int32_t num_patches = 0;        // grid_h * grid_w
  int32_t num_merged_tokens = 0;  // merged_h * merged_w
  uint64_t content_hash = 0;
  std::vector<uint16_t> pixel_values_bf16;  // [num_patches, 3 * p * p] in (c, py, px) layout
};

[[nodiscard]] inline PreprocessedPixtralImage preprocess_pixtral_image(
    const gemma4::ImageBuffer& src,
    const PixtralVisionConfig& cfg,
    int32_t max_tokens_override = 0) {
  PreprocessedPixtralImage out;
  const auto [target_h, target_w] = smart_resize_pixtral(
      static_cast<int32_t>(src.height), static_cast<int32_t>(src.width), cfg, max_tokens_override);

  std::vector<float> resized_rgb;
  gemma4::detail::resize_rgb_image(
      src, static_cast<uint32_t>(target_w), static_cast<uint32_t>(target_h),
      gemma4::ResizeInterpolation::Bicubic, /*antialias=*/true, resized_rgb);

  out.grid_h = target_h / cfg.patch_size;
  out.grid_w = target_w / cfg.patch_size;
  out.merged_h = out.grid_h / cfg.spatial_merge_size;
  out.merged_w = out.grid_w / cfg.spatial_merge_size;
  out.num_patches = out.grid_h * out.grid_w;
  out.num_merged_tokens = out.merged_h * out.merged_w;

  uint64_t h = 14695981039346656037ull;
  h = muse_vision::fnv1a_update(h, &src.width, sizeof(src.width));
  h = muse_vision::fnv1a_update(h, &src.height, sizeof(src.height));
  h = muse_vision::fnv1a_update(h, resized_rgb.data(), resized_rgb.size() * sizeof(float));
  out.content_hash = h;

  const int32_t p = cfg.patch_size;
  const int32_t plane = p * p;
  const int32_t pdim = cfg.patch_dim();
  const std::array<float, 3> inv_std = {
      1.0f / kClipImageStd[0], 1.0f / kClipImageStd[1], 1.0f / kClipImageStd[2]};
  out.pixel_values_bf16.resize(static_cast<size_t>(out.num_patches) * static_cast<size_t>(pdim));

  for (int32_t gy = 0; gy < out.grid_h; ++gy) {
    for (int32_t gx = 0; gx < out.grid_w; ++gx) {
      const int32_t patch_idx = gy * out.grid_w + gx;
      uint16_t* dst = out.pixel_values_bf16.data() + static_cast<size_t>(patch_idx) * static_cast<size_t>(pdim);
      for (int32_t py = 0; py < p; ++py) {
        const uint32_t img_y = static_cast<uint32_t>(gy * p + py);
        for (int32_t px = 0; px < p; ++px) {
          const uint32_t img_x = static_cast<uint32_t>(gx * p + px);
          const float* rgb = resized_rgb.data() + (static_cast<size_t>(img_y) * target_w + img_x) * 3u;
          const int32_t spatial = py * p + px;
          for (int32_t c = 0; c < 3; ++c) {
            const float norm_v = (rgb[c] - kClipImageMean[c]) * inv_std[c];
            dst[c * plane + spatial] = muse_vision::f32_to_bf16_rn(norm_v);
          }
        }
      }
    }
  }
  return out;
}

// Exact native Mistral Pixtral precompute_freqs_cis_2d (interleaved complex pairs):
//   freqs = 1 / theta^(arange(0, head_dim, 2) / head_dim)
//   freqs_h = outer(h, freqs[::2]), freqs_w = outer(w, freqs[1::2]), 0-indexed (h, w)
//   Output shape: [S, head_dim / 2] for interleaved pairs (2*i, 2*i+1).
inline void build_pixtral_rope_tables(
    int32_t grid_h,
    int32_t grid_w,
    const PixtralVisionConfig& cfg,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin) {
  const int32_t S = grid_h * grid_w;
  const int32_t hd = cfg.head_dim;
  const int32_t half_hd = hd / 2;
  const int32_t q_hd = hd / 4;

  std::vector<float> freq_h(static_cast<size_t>(q_hd), 0.0f);
  std::vector<float> freq_w(static_cast<size_t>(q_hd), 0.0f);
  for (int32_t k = 0; k < q_hd; ++k) {
    freq_h[static_cast<size_t>(k)] =
        1.0f / std::pow(cfg.rope_theta, static_cast<float>(4 * k) / static_cast<float>(hd));
    freq_w[static_cast<size_t>(k)] =
        1.0f / std::pow(cfg.rope_theta, static_cast<float>(4 * k + 2) / static_cast<float>(hd));
  }

  out_cos.assign(static_cast<size_t>(S) * static_cast<size_t>(half_hd), 0.0f);
  out_sin.assign(static_cast<size_t>(S) * static_cast<size_t>(half_hd), 0.0f);
  for (int32_t y = 0; y < grid_h; ++y) {
    const float fy = static_cast<float>(y);
    for (int32_t x = 0; x < grid_w; ++x) {
      const float fx = static_cast<float>(x);
      const size_t base = static_cast<size_t>(y * grid_w + x) * static_cast<size_t>(half_hd);
      float* c = out_cos.data() + base;
      float* s = out_sin.data() + base;
      for (int32_t k = 0; k < q_hd; ++k) {
        const float ah = fy * freq_h[static_cast<size_t>(k)];
        const float aw = fx * freq_w[static_cast<size_t>(k)];
        c[k] = std::cos(ah);
        s[k] = std::sin(ah);
        c[q_hd + k] = std::cos(aw);
        s[q_hd + k] = std::sin(aw);
      }
    }
  }
}

// Builds raster gather indices [merged_h * merged_w * merge * merge] matching
// F.unfold(image_grid[1, D, H, W], kernel_size=merge, stride=merge).view(D*merge^2, -1).T.
[[nodiscard]] inline std::vector<int32_t> build_pixtral_patch_merge_src_indices(
    int32_t grid_h,
    int32_t grid_w,
    int32_t merge = 2) {
  const int32_t mh = grid_h / merge;
  const int32_t mw = grid_w / merge;
  const int32_t area = merge * merge;
  std::vector<int32_t> out(static_cast<size_t>(mh) * static_cast<size_t>(mw) * static_cast<size_t>(area), 0);
  for (int32_t by = 0; by < mh; ++by) {
    for (int32_t bx = 0; bx < mw; ++bx) {
      const size_t base = static_cast<size_t>(by * mw + bx) * static_cast<size_t>(area);
      for (int32_t my = 0; my < merge; ++my) {
        for (int32_t mx = 0; mx < merge; ++mx) {
          out[base + static_cast<size_t>(my * merge + mx)] =
              (by * merge + my) * grid_w + (bx * merge + mx);
        }
      }
    }
  }
  return out;
}

// Emits ([IMG]*merged_w + [IMG_BREAK])*(merged_h-1) + [IMG]*merged_w + [IMG_END].
[[nodiscard]] inline std::string build_pixtral_image_token_markers(
    int32_t merged_h,
    int32_t merged_w) {
  if (merged_h <= 0 || merged_w <= 0) return {};
  std::string out;
  const size_t est = static_cast<size_t>(merged_h) * (static_cast<size_t>(merged_w) * 5u + 11u);
  out.reserve(est);
  for (int32_t r = 0; r < merged_h; ++r) {
    for (int32_t c = 0; c < merged_w; ++c) out.append("[IMG]");
    out.append((r + 1 < merged_h) ? "[IMG_BREAK]" : "[IMG_END]");
  }
  return out;
}

[[nodiscard]] inline bool parse_pixtral_data_uri(
    std::string_view url,
    std::vector<uint8_t>& out_raw_bytes,
    std::string& err) {
  if (url.empty() || url.rfind("data:", 0) != 0) {
    err = "image_url must be a base64 data: URI";
    return false;
  }
  const size_t comma = url.find(',');
  if (comma == std::string_view::npos || url.substr(0, comma).find(";base64") == std::string_view::npos) {
    err = "image_url data URI must specify ;base64,";
    return false;
  }
  if (!gemma4::decode_base64(url.substr(comma + 1), out_raw_bytes, err, kPixtralMaxEncodedBytes)) {
    err = "invalid image_url base64: " + err;
    return false;
  }
  return true;
}

}  // namespace kps::keel::pixtral_vision
