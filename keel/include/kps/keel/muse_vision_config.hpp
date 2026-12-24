// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Muse Glimmer 1.5 Vision Configuration, Preprocessing,
// Image Decoding & Attention/Permutation Schedule Builder.
//
// Matches MuseGlimmerVisionConfig + MuseGlimmerImageProcessor contracts:
//   - 50-layer ViT-G/14 (hidden=1536, heads=16, head_dim=96, mlp=8960, GELU exact)
//   - Window attention (window_size = pos_emb_height * patch_size = 448 -> 32x32 patches)
//     interleaved 3:1 with full attention + final layer full attention
//   - Bilinear position table interpolation (align_corners=False, padding=zeros)
//   - 2D axial RoPE (theta=10000.0, position_ids.flip(-1)+1, [w, h, w, h])
//   - 2x2 pixel shuffle folding channels [dim, 4] -> vision_adapter [6144->4096->4096]
//     with dual exact GELU -> vision_projection [4096->6656] -> weightless RMSNorm.

#pragma once

#include "kps/keel/gemma4_preproc.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace kps::keel::muse_vision {

inline constexpr int32_t kImageStartTokenId = 200080;
inline constexpr int32_t kImageEndTokenId = 200081;
inline constexpr int32_t kImageTokenId = 200092;  // <|patch|>

struct MuseVisionConfig {
  int32_t hidden_size = 1536;
  int32_t num_heads = 16;
  int32_t head_dim = 96;
  int32_t intermediate_size = 8960;
  int32_t num_layers = 50;
  int32_t patch_size = 14;
  int32_t patch_temporal = 2;
  int32_t merge_size = 2;
  int32_t pos_emb_height = 32;
  int32_t pos_emb_width = 32;
  int32_t out_hidden_size = 6144;        // hidden_size * merge_size * merge_size
  int32_t projector_hidden_size = 4096;
  int32_t text_hidden_size = 6656;
  float layer_norm_eps = 1e-5f;
  float text_rms_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  int32_t max_image_tokens = 4096;
  std::vector<uint8_t> is_full_layer;

  [[nodiscard]] int32_t patch_dim() const noexcept {
    return patch_temporal * 3 * patch_size * patch_size;
  }
  [[nodiscard]] int32_t window_patches() const noexcept {
    return pos_emb_height;  // window_size = pos_emb_height * patch_size, spatial_merge_size = 1
  }

  static MuseVisionConfig DefaultGlimmer15() {
    MuseVisionConfig c;
    c.is_full_layer.resize(static_cast<size_t>(c.num_layers), 0u);
    for (int32_t i = 0; i < c.num_layers; ++i) {
      if ((i % 4) == 3 || i == c.num_layers - 1) {
        c.is_full_layer[static_cast<size_t>(i)] = 1u;
      }
    }
    return c;
  }
};

[[nodiscard]] inline uint16_t f32_to_bf16_rn(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4u);
  const uint32_t exp = bits & 0x7f800000u;
  if (exp == 0x7f800000u) {
    if ((bits & 0x007fffffu) != 0u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

[[nodiscard]] inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

// Picks integer (target_h, target_w) in pixels aligned to (patch_size * merge_size),
// closest to input aspect ratio with (target_h / unit) * (target_w / unit) <= max_tokens.
[[nodiscard]] inline std::pair<int32_t, int32_t> smart_resize_muse(
    int32_t height,
    int32_t width,
    int32_t patch_size,
    int32_t merge_size,
    int32_t max_tokens) noexcept {
  const int32_t unit = std::max<int32_t>(1, patch_size * merge_size);
  const int32_t cap = std::max<int32_t>(1, max_tokens);
  const int32_t h = std::max<int32_t>(1, height);
  const int32_t w = std::max<int32_t>(1, width);
  double ideal_h = static_cast<double>(h) / static_cast<double>(unit);
  double ideal_w = static_cast<double>(w) / static_cast<double>(unit);
  const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(cap)) {
    ideal_h = std::sqrt(static_cast<double>(cap) / std::max(ratio, 1e-9));
    ideal_w = ideal_h * ratio;
  }
  const int32_t hs[2] = {
      static_cast<int32_t>(std::floor(ideal_h)),
      static_cast<int32_t>(std::ceil(ideal_h))};
  const int32_t ws[2] = {
      static_cast<int32_t>(std::floor(ideal_w)),
      static_cast<int32_t>(std::ceil(ideal_w))};
  const double target_ar = static_cast<double>(h) / static_cast<double>(w);
  int32_t best_h = 0;
  int32_t best_w = 0;
  double best_err = std::numeric_limits<double>::infinity();
  for (int32_t ph : hs) {
    for (int32_t pw : ws) {
      if (ph >= 1 && pw >= 1 && static_cast<int64_t>(ph) * pw <= cap) {
        const double err = std::abs(static_cast<double>(ph) / static_cast<double>(pw) - target_ar);
        if (err < best_err) {
          best_err = err;
          best_h = ph;
          best_w = pw;
        }
      }
    }
  }
  if (best_h == 0 || best_w == 0) {
    best_h = std::max<int32_t>(1, static_cast<int32_t>(std::llround(ideal_h)));
    best_w = std::max<int32_t>(1, static_cast<int32_t>(std::llround(ideal_w)));
    while (static_cast<int64_t>(best_h) * best_w > cap && (best_h > 1 || best_w > 1)) {
      if (best_w >= best_h && best_w > 1) --best_w;
      else if (best_h > 1) --best_h;
    }
  }
  return {best_h * unit, best_w * unit};
}

namespace detail {

[[nodiscard]] inline double lanczos3_kernel(double x) noexcept {
  constexpr double kPi = 3.14159265358979323846;
  const double ax = std::abs(x);
  if (ax >= 3.0) return 0.0;
  if (ax < 1e-8) return 1.0;
  const double px = kPi * ax;
  return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}

struct AxisFilter {
  std::vector<int32_t> start;
  std::vector<int32_t> count;
  std::vector<float> weights;
  int32_t stride = 0;
};

[[nodiscard]] inline AxisFilter build_lanczos3_filter(int32_t src_len, int32_t dst_len) {
  AxisFilter f;
  const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
  const double fscale = std::max(1.0, scale);
  const double support = 3.0 * fscale;
  f.stride = static_cast<int32_t>(std::ceil(2.0 * support)) + 2;
  f.start.resize(static_cast<size_t>(dst_len));
  f.count.resize(static_cast<size_t>(dst_len));
  f.weights.assign(static_cast<size_t>(dst_len) * static_cast<size_t>(f.stride), 0.0f);
  for (int32_t i = 0; i < dst_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale;
    const int32_t lo = std::max<int32_t>(0, static_cast<int32_t>(std::floor(center - support + 0.5)));
    const int32_t hi = std::min<int32_t>(src_len, static_cast<int32_t>(std::floor(center + support + 0.5)));
    f.start[static_cast<size_t>(i)] = lo;
    const int32_t cnt = std::min<int32_t>(f.stride, std::max<int32_t>(1, hi - lo));
    f.count[static_cast<size_t>(i)] = cnt;
    double sum = 0.0;
    float* wrow = f.weights.data() + static_cast<size_t>(i) * static_cast<size_t>(f.stride);
    for (int32_t k = 0; k < cnt; ++k) {
      const double d = (static_cast<double>(lo + k) + 0.5 - center) / fscale;
      const double w = lanczos3_kernel(d);
      wrow[k] = static_cast<float>(w);
      sum += w;
    }
    if (std::abs(sum) > 1e-12) {
      const float inv = static_cast<float>(1.0 / sum);
      for (int32_t k = 0; k < cnt; ++k) wrow[k] *= inv;
    } else {
      wrow[0] = 1.0f;
    }
  }
  return f;
}

}  // namespace detail

// Antialiased separable Lanczos-3 resize matching PILImageResampling.LANCZOS.
inline void resize_lanczos3_rgb(const gemma4::ImageBuffer& src,
                                uint32_t dst_h,
                                uint32_t dst_w,
                                gemma4::ImageBuffer& dst) {
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgb_f32.assign(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u, 0.0f);
  if (src.width == dst_w && src.height == dst_h) {
    dst.rgb_f32 = src.rgb_f32;
    return;
  }
  const auto fx = detail::build_lanczos3_filter(static_cast<int32_t>(src.width), static_cast<int32_t>(dst_w));
  const auto fy = detail::build_lanczos3_filter(static_cast<int32_t>(src.height), static_cast<int32_t>(dst_h));

  std::vector<float> tmp(static_cast<size_t>(src.height) * static_cast<size_t>(dst_w) * 3u, 0.0f);
  for (uint32_t y = 0; y < src.height; ++y) {
    const float* srow = src.rgb_f32.data() + static_cast<size_t>(y) * src.width * 3u;
    float* trow = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
    for (uint32_t x = 0; x < dst_w; ++x) {
      const int32_t x0 = fx.start[x];
      const int32_t cnt = fx.count[x];
      const float* wrow = fx.weights.data() + static_cast<size_t>(x) * fx.stride;
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int32_t k = 0; k < cnt; ++k) {
        const float wt = wrow[k];
        const float* p = srow + static_cast<size_t>(x0 + k) * 3u;
        r += wt * p[0];
        g += wt * p[1];
        b += wt * p[2];
      }
      trow[x * 3u + 0] = r;
      trow[x * 3u + 1] = g;
      trow[x * 3u + 2] = b;
    }
  }
  for (uint32_t y = 0; y < dst_h; ++y) {
    const int32_t y0 = fy.start[y];
    const int32_t cnt = fy.count[y];
    const float* wrow = fy.weights.data() + static_cast<size_t>(y) * fy.stride;
    float* drow = dst.rgb_f32.data() + static_cast<size_t>(y) * dst_w * 3u;
    for (uint32_t x = 0; x < dst_w; ++x) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int32_t k = 0; k < cnt; ++k) {
        const float wt = wrow[k];
        const float* p = tmp.data() + (static_cast<size_t>(y0 + k) * dst_w + x) * 3u;
        r += wt * p[0];
        g += wt * p[1];
        b += wt * p[2];
      }
      drow[x * 3u + 0] = std::clamp(r, 0.0f, 1.0f);
      drow[x * 3u + 1] = std::clamp(g, 0.0f, 1.0f);
      drow[x * 3u + 2] = std::clamp(b, 0.0f, 1.0f);
    }
  }
}

struct PreprocessedMuseImage {
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t num_patches = 0;       // grid_h * grid_w
  int32_t num_merged_tokens = 0; // (grid_h / merge) * (grid_w / merge)
  uint64_t content_hash = 0;
  std::vector<uint16_t> pixel_values_bf16;  // [num_patches, patch_dim] in (t, c, py, px) layout
};

[[nodiscard]] inline PreprocessedMuseImage preprocess_muse_image(
    const gemma4::ImageBuffer& src,
    const MuseVisionConfig& cfg,
    int32_t max_image_tokens_override = 0) {
  PreprocessedMuseImage out;
  const int32_t cap = (max_image_tokens_override > 0)
                          ? std::min(max_image_tokens_override, cfg.max_image_tokens)
                          : cfg.max_image_tokens;
  const auto [target_h, target_w] = smart_resize_muse(
      static_cast<int32_t>(src.height), static_cast<int32_t>(src.width),
      cfg.patch_size, cfg.merge_size, cap);

  gemma4::ImageBuffer resized;
  resize_lanczos3_rgb(src, static_cast<uint32_t>(target_h), static_cast<uint32_t>(target_w), resized);

  out.grid_h = target_h / cfg.patch_size;
  out.grid_w = target_w / cfg.patch_size;
  out.num_patches = out.grid_h * out.grid_w;
  out.num_merged_tokens = (out.grid_h / cfg.merge_size) * (out.grid_w / cfg.merge_size);

  uint64_t h = 14695981039346656037ull;
  h = fnv1a_update(h, &src.width, sizeof(src.width));
  h = fnv1a_update(h, &src.height, sizeof(src.height));
  h = fnv1a_update(h, resized.rgb_f32.data(), resized.rgb_f32.size() * sizeof(float));
  out.content_hash = h;

  const int32_t p = cfg.patch_size;
  const int32_t tsz = cfg.patch_temporal;
  const int32_t pdim = cfg.patch_dim();
  const int32_t plane = p * p;
  out.pixel_values_bf16.resize(static_cast<size_t>(out.num_patches) * static_cast<size_t>(pdim));

  for (int32_t gy = 0; gy < out.grid_h; ++gy) {
    for (int32_t gx = 0; gx < out.grid_w; ++gx) {
      const int32_t patch_idx = gy * out.grid_w + gx;
      uint16_t* dst = out.pixel_values_bf16.data() + static_cast<size_t>(patch_idx) * static_cast<size_t>(pdim);
      for (int32_t py = 0; py < p; ++py) {
        const uint32_t img_y = static_cast<uint32_t>(gy * p + py);
        for (int32_t px = 0; px < p; ++px) {
          const uint32_t img_x = static_cast<uint32_t>(gx * p + px);
          const float* rgb = resized.rgb_f32.data() + (static_cast<size_t>(img_y) * target_w + img_x) * 3u;
          const int32_t spatial = py * p + px;
          for (int32_t c = 0; c < 3; ++c) {
            // mean=0.5, std=0.5 -> (x - 0.5) / 0.5 = 2*x - 1
            const uint16_t bval = f32_to_bf16_rn(rgb[c] * 2.0f - 1.0f);
            for (int32_t t = 0; t < tsz; ++t) {
              dst[(t * 3 + c) * plane + spatial] = bval;
            }
          }
        }
      }
    }
  }
  return out;
}

struct MuseVisionSchedule {
  int32_t num_patches = 0;
  int32_t num_merged = 0;
  int32_t max_win_seg_len = 0;
  std::vector<int32_t> window_index;        // [num_patches]: out[dst] = in[window_index[dst]]
  std::vector<int32_t> inv_window_index;    // [num_patches]: orig[i] = win[inv_window_index[i]]
  std::vector<int32_t> merged_src_indices;  // [num_merged * 4]: inv_window_index[pixel_shuffle_idx[k]]
  std::vector<int32_t> cu_window_seqlens;   // [n_win_segs + 1]
  std::vector<int32_t> cu_full_seqlens;     // {0, num_patches}
  std::vector<int32_t> pos_interp_idx;      // [num_patches * 4]
  std::vector<float> pos_interp_w;          // [num_patches * 4]
  std::vector<float> rope_cos;              // [num_patches * head_dim] in window order
  std::vector<float> rope_sin;              // [num_patches * head_dim] in window order
};

[[nodiscard]] inline MuseVisionSchedule build_muse_vision_schedule(
    int32_t grid_h,
    int32_t grid_w,
    const MuseVisionConfig& cfg) {
  MuseVisionSchedule sc;
  const int32_t S = grid_h * grid_w;
  const int32_t merge = cfg.merge_size;
  const int32_t win = cfg.window_patches();
  const int32_t side = cfg.pos_emb_height;
  const int32_t hd = cfg.head_dim;
  const int32_t half_hd = hd / 2;
  const int32_t q_hd = hd / 4;

  sc.num_patches = S;
  sc.num_merged = (grid_h / merge) * (grid_w / merge);
  sc.cu_full_seqlens = {0, S};

  // 1. Non-overlapping window partition (matches spatial_merge_size=1, window_size=pos_emb*patch_size).
  const int32_t num_wh = (grid_h + win - 1) / win;
  const int32_t num_ww = (grid_w + win - 1) / win;
  sc.window_index.reserve(static_cast<size_t>(S));
  sc.cu_window_seqlens.push_back(0);
  for (int32_t wh = 0; wh < num_wh; ++wh) {
    const int32_t y0 = wh * win;
    const int32_t y1 = std::min(grid_h, y0 + win);
    for (int32_t ww = 0; ww < num_ww; ++ww) {
      const int32_t x0 = ww * win;
      const int32_t x1 = std::min(grid_w, x0 + win);
      const int32_t seg = (y1 - y0) * (x1 - x0);
      if (seg <= 0) continue;
      for (int32_t y = y0; y < y1; ++y) {
        for (int32_t x = x0; x < x1; ++x) {
          sc.window_index.push_back(y * grid_w + x);
        }
      }
      sc.cu_window_seqlens.push_back(sc.cu_window_seqlens.back() + seg);
      sc.max_win_seg_len = std::max(sc.max_win_seg_len, seg);
    }
  }

  sc.inv_window_index.resize(static_cast<size_t>(S), 0);
  for (int32_t dst = 0; dst < S; ++dst) {
    sc.inv_window_index[static_cast<size_t>(sc.window_index[static_cast<size_t>(dst)])] = dst;
  }

  // 2. Compose pixel_shuffle_index with inv_window_index:
  //    each merged token (by, bx) gathers (2*by+my, 2*bx+mx) directly from window-ordered buffer.
  sc.merged_src_indices.resize(static_cast<size_t>(sc.num_merged) * static_cast<size_t>(merge * merge));
  const int32_t blocks_w = grid_w / merge;
  for (int32_t by = 0; by < grid_h / merge; ++by) {
    for (int32_t bx = 0; bx < blocks_w; ++bx) {
      const int32_t m = by * blocks_w + bx;
      for (int32_t my = 0; my < merge; ++my) {
        for (int32_t mx = 0; mx < merge; ++mx) {
          const int32_t orig = (by * merge + my) * grid_w + (bx * merge + mx);
          const int32_t k = my * merge + mx;
          sc.merged_src_indices[static_cast<size_t>(m) * (merge * merge) + k] =
              sc.inv_window_index[static_cast<size_t>(orig)];
        }
      }
    }
  }

  // 3. Bilinear position embedding interpolation (align_corners=False, padding=zeros).
  //    Note: pos_interp_* is indexed in raster patch order (applied before window_index gather).
  sc.pos_interp_idx.resize(static_cast<size_t>(S) * 4u, 0);
  sc.pos_interp_w.resize(static_cast<size_t>(S) * 4u, 0.0f);
  auto axis_taps = [side](int32_t idx, int32_t size, int32_t taps[2], float wts[2]) {
    const float src = (static_cast<float>(idx) + 0.5f) * static_cast<float>(side) /
                          static_cast<float>(size) -
                      0.5f;
    const float fl = std::floor(src);
    const int32_t i0 = static_cast<int32_t>(fl);
    for (int32_t t = 0; t < 2; ++t) {
      const int32_t raw = i0 + t;
      taps[t] = std::clamp(raw, 0, side - 1);
      const float dist = std::abs(src - fl - static_cast<float>(t));
      float w = std::max(0.0f, 1.0f - dist);
      if (raw < 0 || raw >= side) w = 0.0f;
      wts[t] = w;
    }
  };
  for (int32_t y = 0; y < grid_h; ++y) {
    int32_t ht[2];
    float hw[2];
    axis_taps(y, grid_h, ht, hw);
    for (int32_t x = 0; x < grid_w; ++x) {
      int32_t wt[2];
      float ww[2];
      axis_taps(x, grid_w, wt, ww);
      const size_t base = static_cast<size_t>(y * grid_w + x) * 4u;
      for (int32_t a = 0; a < 2; ++a) {
        for (int32_t b = 0; b < 2; ++b) {
          sc.pos_interp_idx[base + a * 2 + b] = ht[a] * side + wt[b];
          sc.pos_interp_w[base + a * 2 + b] = hw[a] * ww[b];
        }
      }
    }
  }

  // 4. 2D axial RoPE in window order: position_ids = (x + 1, y + 1), [fw, fh, fw, fh].
  std::vector<float> inv_freq(static_cast<size_t>(q_hd), 0.0f);
  for (int32_t k = 0; k < q_hd; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * k) / static_cast<float>(half_hd));
  }
  sc.rope_cos.resize(static_cast<size_t>(S) * static_cast<size_t>(hd), 0.0f);
  sc.rope_sin.resize(static_cast<size_t>(S) * static_cast<size_t>(hd), 0.0f);
  for (int32_t dst = 0; dst < S; ++dst) {
    const int32_t orig = sc.window_index[static_cast<size_t>(dst)];
    const float pw = static_cast<float>((orig % grid_w) + 1);
    const float ph = static_cast<float>((orig / grid_w) + 1);
    float* c = sc.rope_cos.data() + static_cast<size_t>(dst) * static_cast<size_t>(hd);
    float* s = sc.rope_sin.data() + static_cast<size_t>(dst) * static_cast<size_t>(hd);
    for (int32_t k = 0; k < q_hd; ++k) {
      const float aw = pw * inv_freq[static_cast<size_t>(k)];
      const float ah = ph * inv_freq[static_cast<size_t>(k)];
      const float cw = std::cos(aw), sw = std::sin(aw);
      const float ch = std::cos(ah), sh = std::sin(ah);
      c[k] = cw;
      s[k] = sw;
      c[q_hd + k] = ch;
      s[q_hd + k] = sh;
      c[half_hd + k] = cw;
      s[half_hd + k] = sw;
      c[half_hd + q_hd + k] = ch;
      s[half_hd + q_hd + k] = sh;
    }
  }
  return sc;
}

namespace detail {

[[nodiscard]] inline bool parse_ppm_p6(std::span<const uint8_t> data,
                                       gemma4::ImageBuffer& out,
                                       std::string& err) {
  size_t i = 0;
  auto skip_ws_comments = [&]() {
    while (i < data.size()) {
      const uint8_t c = data[i];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++i;
      } else if (c == '#') {
        while (i < data.size() && data[i] != '\n') ++i;
      } else {
        break;
      }
    }
  };
  auto read_u32 = [&](uint32_t& val) -> bool {
    skip_ws_comments();
    if (i >= data.size() || data[i] < '0' || data[i] > '9') return false;
    uint64_t acc = 0;
    while (i < data.size() && data[i] >= '0' && data[i] <= '9') {
      acc = acc * 10u + (data[i] - '0');
      if (acc > 65536u) return false;
      ++i;
    }
    val = static_cast<uint32_t>(acc);
    return true;
  };
  if (data.size() < 4u || data[0] != 'P' || data[1] != '6') {
    err = "decoder output is not PPM P6";
    return false;
  }
  i = 2;
  uint32_t w = 0, h = 0, maxv = 0;
  if (!read_u32(w) || !read_u32(h) || !read_u32(maxv) || w == 0 || h == 0 || maxv != 255u) {
    err = "invalid PPM P6 header";
    return false;
  }
  if (i >= data.size() || (data[i] != ' ' && data[i] != '\t' && data[i] != '\r' && data[i] != '\n')) {
    err = "missing PPM whitespace separator";
    return false;
  }
  ++i;
  const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
  if (data.size() - i < need) {
    err = "truncated PPM P6 pixel data";
    return false;
  }
  out.width = w;
  out.height = h;
  out.rgb_f32.resize(need);
  const float inv = 1.0f / 255.0f;
  for (size_t p = 0; p < need; ++p) out.rgb_f32[p] = static_cast<float>(data[i + p]) * inv;
  return true;
}

#if defined(__linux__) || defined(__APPLE__)
// Zero-shell fork/exec image decode via stdin->stdout PPM P6 (handles JPEG/WebP/GIF cleanly).
[[nodiscard]] inline bool exec_decode_to_ppm(const char* prog,
                                             const char* const argv[],
                                             std::span<const uint8_t> in_bytes,
                                             std::vector<uint8_t>& out_ppm,
                                             size_t max_out_bytes) {
  int in_pipe[2]{-1, -1};
  int out_pipe[2]{-1, -1};
  if (::pipe(in_pipe) != 0) return false;
  if (::pipe(out_pipe) != 0) {
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    return false;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    return false;
  }
  if (pid == 0) {
    ::dup2(in_pipe[0], STDIN_FILENO);
    ::dup2(out_pipe[1], STDOUT_FILENO);
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    ::execvp(prog, const_cast<char* const*>(argv));
    _exit(127);
  }
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);

  // Write input bytes in a non-blocking manner interleaved with stdout draining so pipes cannot deadlock.
  int fl_in = ::fcntl(in_pipe[1], F_GETFL, 0);
  if (fl_in >= 0) ::fcntl(in_pipe[1], F_SETFL, fl_in | O_NONBLOCK);
  int fl_out = ::fcntl(out_pipe[0], F_GETFL, 0);
  if (fl_out >= 0) ::fcntl(out_pipe[0], F_SETFL, fl_out | O_NONBLOCK);

  size_t woff = 0;
  bool in_open = true;
  bool out_open = true;
  bool overflow = false;
  bool timed_out = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
  out_ppm.clear();
  uint8_t buf[16384];
  while (in_open || out_open) {
    if (std::chrono::steady_clock::now() >= deadline) {
      timed_out = true;
      break;
    }
    bool progressed = false;
    if (in_open) {
      if (woff >= in_bytes.size()) {
        ::close(in_pipe[1]);
        in_open = false;
      } else {
        const ssize_t n = ::write(in_pipe[1], in_bytes.data() + woff, std::min<size_t>(16384u, in_bytes.size() - woff));
        if (n > 0) {
          woff += static_cast<size_t>(n);
          progressed = true;
        } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          ::close(in_pipe[1]);
          in_open = false;
        }
      }
    }
    if (out_open) {
      const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
      if (n > 0) {
        if (out_ppm.size() + static_cast<size_t>(n) > max_out_bytes) {
          overflow = true;
          ::close(out_pipe[0]);
          out_open = false;
          if (in_open) {
            ::close(in_pipe[1]);
            in_open = false;
          }
          break;
        }
        out_ppm.insert(out_ppm.end(), buf, buf + n);
        progressed = true;
      } else if (n == 0) {
        ::close(out_pipe[0]);
        out_open = false;
      } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        ::close(out_pipe[0]);
        out_open = false;
      }
    }
    if (!progressed) ::usleep(200);
  }
  if (in_open) ::close(in_pipe[1]);
  if (out_open) ::close(out_pipe[0]);
  if (overflow || timed_out) ::kill(pid, SIGKILL);
  int status = 0;
  ::waitpid(pid, &status, 0);
  return !overflow && !timed_out && WIFEXITED(status) && WEXITSTATUS(status) == 0 && !out_ppm.empty();
}
#endif

}  // namespace detail

// Decodes PNG natively via gemma4::decode_png_rgb, with zero-shell python3-PIL / ffmpeg
// fallback for JPEG/WebP/GIF/BMP.
[[nodiscard]] inline bool decode_image_bytes_muse(std::span<const uint8_t> raw,
                                                  gemma4::ImageBuffer& out,
                                                  std::string& err) {
  static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4eu, 0x47u, 0x0du, 0x0au, 0x1au, 0x0au};
  if (raw.size() >= 8u && std::memcmp(raw.data(), kPngSig, 8u) == 0) {
    int st = 0;
    if (gemma4::decode_png_rgb(raw, out, st, err)) return true;
  }
#if defined(__linux__) || defined(__APPLE__)
  std::vector<uint8_t> ppm;
  constexpr size_t kMaxPpmBytes = 64ull << 20;
  const char* const pil_argv[] = {
      "python3", "-c",
      "import io,sys; from PIL import Image; Image.MAX_IMAGE_PIXELS=40_000_000; "
      "im=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('RGB'); "
      "b=im.tobytes(); sys.stdout.buffer.write(f'P6\\n{im.width} {im.height}\\n255\\n'.encode()+b)",
      nullptr};
  if (detail::exec_decode_to_ppm("python3", pil_argv, raw, ppm, kMaxPpmBytes) &&
      detail::parse_ppm_p6(ppm, out, err)) {
    return true;
  }
  const char* const ff_argv[] = {
      "ffmpeg", "-v", "error", "-i", "pipe:0", "-frames:v", "1",
      "-f", "image2pipe", "-vcodec", "ppm", "pipe:1", nullptr};
  if (detail::exec_decode_to_ppm("ffmpeg", ff_argv, raw, ppm, kMaxPpmBytes) &&
      detail::parse_ppm_p6(ppm, out, err)) {
    return true;
  }
#endif
  if (err.empty()) err = "unsupported or unreadable image format";
  return false;
}

}  // namespace kps::keel::muse_vision
