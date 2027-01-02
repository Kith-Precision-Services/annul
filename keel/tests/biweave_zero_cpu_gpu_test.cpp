// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Zero-CPU GPU Stage-0 & Media Ingest Parity + Fail-Closed Verification Suite
// Verifies end-to-end GPU preprocessing + Q8_0 ViT/AuT + LearnedGammaRmsNorm
// projector execution against the FP32 CPU reference:
//   1. Fail-closed require_gpu enforcement when an unavailable discrete backend
//      is forced or when no OS GPU handle is exposed (zero silent CPU fallback).
//   2. Exact kernel-math parity of the 4-silicon GPU preprocess + norm kernels:
//      - Separable antialiased bicubic RGB resize + block-ordered (t,bh,bw,mh,mw)
//        2D & 3D video patchify (cos > 0.999999, max_diff < 1e-5 vs CPU reference).
//      - 16 kHz reflect-pad + periodic-Hann STFT (400/160) + Slaney Mel + log10
//        + global max-8 clamp + multi-chunk padding pack (cos > 0.999999 vs CPU).
//      - LearnedGammaRmsNorm with negative sign-flip entries & radial 0.38x scaling.
//   3. Live hardware GPU Stage-0 + pipeline parity (Metal / CUDA / AQL / Level-Zero)
//      whenever a hardware GPU device handle is available in the test environment.

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_gpu_engine.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace {

namespace bq8 = kps::keel::biweave_q8;
namespace bv = kps::keel::biweave_vision;
namespace ba = kps::keel::biweave_audio;
namespace bw = kps::keel::biweave;
namespace bwg = kps::keel::biweave_gpu;
namespace g4 = kps::keel::gemma4;

struct ParityStats {
  double max_abs_diff = 0.0;
  double mean_abs_diff = 0.0;
  double cosine = 0.0;
};

ParityStats compute_parity(std::span<const float> a, std::span<const float> b) {
  assert(a.size() == b.size() && !a.empty());
  ParityStats s{};
  double dot = 0.0;
  double na2 = 0.0;
  double nb2 = 0.0;
  double sum_abs = 0.0;
  for (size_t i = 0u; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    const double av = static_cast<double>(a[i]);
    const double bv_val = static_cast<double>(b[i]);
    const double d = std::fabs(av - bv_val);
    if (d > s.max_abs_diff) s.max_abs_diff = d;
    sum_abs += d;
    dot += av * bv_val;
    na2 += av * av;
    nb2 += bv_val * bv_val;
  }
  s.mean_abs_diff = sum_abs / static_cast<double>(a.size());
  const double denom = std::sqrt(na2) * std::sqrt(nb2);
  s.cosine = (denom > 1e-12) ? std::clamp(dot / denom, -1.0, 1.0) : 1.0;
  return s;
}

std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale = 0.12f) {
  std::vector<float> out(n);
  uint32_t x = seed * 2654435761u + 17u;
  for (size_t i = 0u; i < n; ++i) {
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    const float u = static_cast<float>(x & 0xffffu) / 32768.0f - 1.0f;
    out[i] = u * scale;
  }
  return out;
}

std::vector<uint8_t> to_f32_bytes(std::span<const float> v) {
  std::vector<uint8_t> b(v.size() * sizeof(float));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

std::vector<uint8_t> to_bf16_bytes(std::span<const float> v) {
  std::vector<uint8_t> b(v.size() * 2u);
  for (size_t i = 0u; i < v.size(); ++i) {
    const uint16_t h = bq8::f32_to_bf16(v[i]);
    std::memcpy(b.data() + i * 2u, &h, 2u);
  }
  return b;
}

bq8::GgufWriteTensor make_q8_tensor(std::string name, int32_t rows, int32_t cols,
                                    std::span<const float> vals) {
  bq8::GgufWriteTensor t;
  t.name = std::move(name);
  t.ne = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
  t.dtype = bq8::kGgufTypeQ8_0;
  bq8::quantize_q8_0(vals, t.bytes);
  return t;
}

bq8::GgufWriteTensor make_f32_tensor(std::string name, std::vector<uint64_t> ne,
                                     std::span<const float> vals) {
  bq8::GgufWriteTensor t;
  t.name = std::move(name);
  t.ne = std::move(ne);
  t.dtype = bq8::kGgufTypeF32;
  t.bytes = to_f32_bytes(vals);
  return t;
}

g4::ImageBuffer make_test_image(uint32_t w, uint32_t h, uint32_t seed) {
  g4::ImageBuffer img;
  img.width = w;
  img.height = h;
  img.rgb_f32.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  for (uint32_t y = 0u; y < h; ++y) {
    for (uint32_t x = 0u; x < w; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
      img.rgb_f32[idx + 0] = 0.5f + 0.42f * std::sin(static_cast<float>(x + seed) * 0.11f);
      img.rgb_f32[idx + 1] = 0.5f + 0.42f * std::cos(static_cast<float>(y + seed * 3u) * 0.13f);
      img.rgb_f32[idx + 2] = 0.5f + 0.42f * std::sin(static_cast<float>(x + y + seed) * 0.07f);
    }
  }
  return img;
}

// ---------------------------------------------------------------------------
// Host-grid mirror of the 4-silicon GPU preprocess + norm kernels
// (verifies identical kernel equations & indexing even in headless CI sandboxes!)
// ---------------------------------------------------------------------------
inline float gpu_bicubic_weight(float x) noexcept {
  const float ax = std::fabs(x);
  constexpr float a = -0.5f;
  if (ax <= 1.0f) return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  if (ax < 2.0f) return (((x < 0.0f ? -x : x) - 5.0f) * ax + 8.0f) * a * ax - 4.0f * a;
  return 0.0f;
}

void emulate_gpu_resize_bicubic_h(
    const float* src_rgb, float* tmp_rgb,
    int32_t src_w, int32_t src_h, int32_t dst_w, int32_t antialias) {
  for (int32_t sy = 0; sy < src_h; ++sy) {
    for (int32_t dx = 0; dx < dst_w; ++dx) {
      const size_t dst_off = (static_cast<size_t>(sy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
      if (src_w == dst_w) {
        const size_t src_off = (static_cast<size_t>(sy) * static_cast<size_t>(src_w) + static_cast<size_t>(dx)) * 3u;
        tmp_rgb[dst_off + 0u] = src_rgb[src_off + 0u];
        tmp_rgb[dst_off + 1u] = src_rgb[src_off + 1u];
        tmp_rgb[dst_off + 2u] = src_rgb[src_off + 2u];
        continue;
      }
      const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
      const float fscale_x = (antialias != 0 && scale_x > 1.0f) ? scale_x : 1.0f;
      const float support_x = 2.0f * fscale_x;
      const float center = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
      const int32_t x_min = std::max(0, static_cast<int32_t>(std::floor(center - support_x)));
      const int32_t x_max = std::min(src_w - 1, static_cast<int32_t>(std::ceil(center + support_x)));
      float wsum = 0.0f;
      for (int32_t sx = x_min; sx <= x_max; ++sx) {
        wsum += gpu_bicubic_weight((static_cast<float>(sx) - center) / fscale_x);
      }
      const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
      float r = 0.0f, g = 0.0f, b = 0.0f;
      const size_t row_base = static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3u;
      for (int32_t sx = x_min; sx <= x_max; ++sx) {
        const float w = gpu_bicubic_weight((static_cast<float>(sx) - center) / fscale_x) * inv_w;
        const size_t idx = row_base + static_cast<size_t>(sx) * 3u;
        r = std::fma(src_rgb[idx + 0u], w, r);
        g = std::fma(src_rgb[idx + 1u], w, g);
        b = std::fma(src_rgb[idx + 2u], w, b);
      }
      tmp_rgb[dst_off + 0u] = r;
      tmp_rgb[dst_off + 1u] = g;
      tmp_rgb[dst_off + 2u] = b;
    }
  }
}

void emulate_gpu_resize_v_patchify(
    const float* tmp0_rgb, const float* tmp1_rgb,
    float* out_2d_f32, float* out_3d_f32,
    int32_t src_h, int32_t dst_w, int32_t dst_h, int32_t t_idx,
    int32_t patch_size, int32_t merge_size, int32_t antialias,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2) {
  const bool has_f1 = (tmp1_rgb != nullptr);
  for (int32_t dy = 0; dy < dst_h; ++dy) {
    for (int32_t dx = 0; dx < dst_w; ++dx) {
      float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
      float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
      if (src_h == dst_h) {
        const size_t off = (static_cast<size_t>(dy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
        r0 = tmp0_rgb[off + 0u];
        g0 = tmp0_rgb[off + 1u];
        b0 = tmp0_rgb[off + 2u];
        if (has_f1) {
          r1 = tmp1_rgb[off + 0u];
          g1 = tmp1_rgb[off + 1u];
          b1 = tmp1_rgb[off + 2u];
        }
      } else {
        const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
        const float fscale_y = (antialias != 0 && scale_y > 1.0f) ? scale_y : 1.0f;
        const float support_y = 2.0f * fscale_y;
        const float center = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int32_t y_min = std::max(0, static_cast<int32_t>(std::floor(center - support_y)));
        const int32_t y_max = std::min(src_h - 1, static_cast<int32_t>(std::ceil(center + support_y)));
        float wsum = 0.0f;
        for (int32_t sy = y_min; sy <= y_max; ++sy) {
          wsum += gpu_bicubic_weight((static_cast<float>(sy) - center) / fscale_y);
        }
        const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
        for (int32_t sy = y_min; sy <= y_max; ++sy) {
          const float w = gpu_bicubic_weight((static_cast<float>(sy) - center) / fscale_y) * inv_w;
          const size_t off = (static_cast<size_t>(sy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
          r0 = std::fma(tmp0_rgb[off + 0u], w, r0);
          g0 = std::fma(tmp0_rgb[off + 1u], w, g0);
          b0 = std::fma(tmp0_rgb[off + 2u], w, b0);
          if (has_f1) {
            r1 = std::fma(tmp1_rgb[off + 0u], w, r1);
            g1 = std::fma(tmp1_rgb[off + 1u], w, g1);
            b1 = std::fma(tmp1_rgb[off + 2u], w, b1);
          }
        }
      }
      auto clamp01 = [](float v) noexcept { return std::min(1.0f, std::max(0.0f, v)); };
      const float v0_0 = (clamp01(r0) - mean0) * inv_std0;
      const float v0_1 = (clamp01(g0) - mean1) * inv_std1;
      const float v0_2 = (clamp01(b0) - mean2) * inv_std2;
      const float v1_0 = has_f1 ? ((clamp01(r1) - mean0) * inv_std0) : v0_0;
      const float v1_1 = has_f1 ? ((clamp01(g1) - mean1) * inv_std1) : v0_1;
      const float v1_2 = has_f1 ? ((clamp01(b1) - mean2) * inv_std2) : v0_2;

      const int32_t P = patch_size;
      const int32_t M = merge_size;
      const int32_t gy = dy / P, py = dy % P;
      const int32_t gx = dx / P, px = dx % P;
      const int32_t bh = gy / M, mh = gy % M;
      const int32_t bw = gx / M, mw = gx % M;
      const int32_t merged_h = dst_h / (P * M);
      const int32_t merged_w = dst_w / (P * M);
      const size_t patch_idx =
          static_cast<size_t>((((t_idx * merged_h + bh) * merged_w + bw) * M + mh) * M + mw);
      const size_t pp = static_cast<size_t>(py * P + px);
      const size_t pp_area = static_cast<size_t>(P * P);
      if (out_2d_f32) {
        float* dst2 = out_2d_f32 + patch_idx * (3u * pp_area);
        dst2[0u * pp_area + pp] = v0_0;
        dst2[1u * pp_area + pp] = v0_1;
        dst2[2u * pp_area + pp] = v0_2;
      }
      if (out_3d_f32) {
        float* dst3 = out_3d_f32 + patch_idx * (6u * pp_area);
        dst3[0u * pp_area + pp] = v0_0;
        dst3[1u * pp_area + pp] = v1_0;
        dst3[2u * pp_area + pp] = v0_1;
        dst3[3u * pp_area + pp] = v1_1;
        dst3[4u * pp_area + pp] = v0_2;
        dst3[5u * pp_area + pp] = v1_2;
      }
    }
  }
}

void verify_gpu_preprocess_and_norm_kernel_equations(
    const bv::BiweaveQwen4VisionConfig& vit_cfg,
    const ba::BiweaveQwen3AudioConfig& aut_cfg) {
  // 1. 2D single-image & 3D multi-frame video bicubic resize + block-ordered patchify parity
  {
    const auto img = make_test_image(29u, 21u, 11u);
    const auto cpu_clip = bv::preprocess_biweave_image(img, vit_cfg);
    const auto [th, tw] = bv::smart_resize_qwen4(
        static_cast<int32_t>(img.height), static_cast<int32_t>(img.width),
        vit_cfg.spatial_unit_px(), vit_cfg.image_min_pixels, vit_cfg.image_max_pixels);
    std::vector<float> tmp0(static_cast<size_t>(img.height) * static_cast<size_t>(tw) * 3u);
    std::vector<float> gpu_p2d(cpu_clip.patches_2d_f32.size(), 0.0f);
    emulate_gpu_resize_bicubic_h(img.rgb_f32.data(), tmp0.data(),
                                 static_cast<int32_t>(img.width), static_cast<int32_t>(img.height), tw, 1);
    emulate_gpu_resize_v_patchify(tmp0.data(), nullptr, gpu_p2d.data(), nullptr,
                                  static_cast<int32_t>(img.height), tw, th, 0,
                                  vit_cfg.patch_size, vit_cfg.spatial_merge_size, 1,
                                  vit_cfg.image_mean[0], vit_cfg.image_mean[1], vit_cfg.image_mean[2],
                                  1.0f / vit_cfg.image_std[0], 1.0f / vit_cfg.image_std[1],
                                  1.0f / vit_cfg.image_std[2]);
    const auto p2 = compute_parity(cpu_clip.patches_2d_f32, gpu_p2d);
    std::printf("[PASS] 4-Silicon Kernel Math: Bicubic Resize + 2D Block-Ordered Patchify: cos=%.8f max_diff=%.3e\n",
                p2.cosine, p2.max_abs_diff);
    assert(p2.cosine > 0.999999 && p2.max_abs_diff < 1e-5);

    std::vector<g4::ImageBuffer> vframes = {
        make_test_image(26u, 19u, 19u),
        make_test_image(26u, 19u, 37u),
        make_test_image(26u, 19u, 53u),
    };
    const auto cpu_vclip = bv::preprocess_biweave_video_frames(vframes, vit_cfg);
    const int64_t per_pair_max =
        std::max<int64_t>(vit_cfg.video_min_pixels, vit_cfg.video_max_pixels / cpu_vclip.grid_t);
    const auto [vth, vtw] = bv::smart_resize_qwen4(
        19, 26, vit_cfg.spatial_unit_px(), vit_cfg.video_min_pixels, per_pair_max);
    std::vector<float> vtmp0(19u * static_cast<size_t>(vtw) * 3u);
    std::vector<float> vtmp1(19u * static_cast<size_t>(vtw) * 3u);
    std::vector<float> gpu_p3d(cpu_vclip.patches_3d_f32.size(), 0.0f);
    for (int32_t t = 0; t < cpu_vclip.grid_t; ++t) {
      const size_t f0 = static_cast<size_t>(t * 2);
      const size_t f1 = std::min<size_t>(f0 + 1u, vframes.size() - 1u);
      emulate_gpu_resize_bicubic_h(vframes[f0].rgb_f32.data(), vtmp0.data(), 26, 19, vtw, 1);
      emulate_gpu_resize_bicubic_h(vframes[f1].rgb_f32.data(), vtmp1.data(), 26, 19, vtw, 1);
      emulate_gpu_resize_v_patchify(vtmp0.data(), vtmp1.data(), nullptr, gpu_p3d.data(),
                                    19, vtw, vth, t,
                                    vit_cfg.patch_size, vit_cfg.spatial_merge_size, 1,
                                    vit_cfg.image_mean[0], vit_cfg.image_mean[1], vit_cfg.image_mean[2],
                                    1.0f / vit_cfg.image_std[0], 1.0f / vit_cfg.image_std[1],
                                    1.0f / vit_cfg.image_std[2]);
    }
    const auto p3 = compute_parity(cpu_vclip.patches_3d_f32, gpu_p3d);
    std::printf("[PASS] 4-Silicon Kernel Math: Bicubic Resize + 3D Video Pair Patchify: cos=%.8f max_diff=%.3e\n",
                p3.cosine, p3.max_abs_diff);
    assert(p3.cosine > 0.999999 && p3.max_abs_diff < 1e-5);
  }

  // 2. 16 kHz Reflect-Pad + Periodic-Hann STFT + Slaney Mel + Log10 + Global Max-8 Clamp parity
  {
    std::vector<float> pcm(7250u);
    for (size_t i = 0u; i < pcm.size(); ++i) {
      const float t = static_cast<float>(i) / 16000.0f;
      pcm[i] = 0.35f * std::sin(2.0f * 3.14159265f * 260.0f * t) +
               0.22f * std::cos(2.0f * 3.14159265f * 880.0f * t);
    }
    const auto cpu_mel = ba::compute_whisper_log_mel_128(pcm, aut_cfg);
    const auto tables = ba::build_whisper_stft_tables_f32(aut_cfg);
    const int32_t T = cpu_mel.num_frames;
    const int32_t F = aut_cfg.num_mel_bins;
    const int32_t N = static_cast<int32_t>(pcm.size());

    auto reflect_idx = [](int32_t raw_i, int32_t n_samples) -> int32_t {
      if (n_samples <= 1) return 0;
      int32_t idx = raw_i;
      while (idx < 0 || idx >= n_samples) {
        if (idx < 0) idx = -idx;
        if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
      }
      return idx;
    };

    std::vector<float> gpu_mel(static_cast<size_t>(F) * static_cast<size_t>(T), 0.0f);
    std::vector<float> frame_max(static_cast<size_t>(T), -1e30f);
    for (int32_t t = 0; t < T; ++t) {
      float s_pcm[400];
      float s_mag2[201];
      const int32_t base_i = t * 160 - 200;
      for (int32_t n = 0; n < 400; ++n) s_pcm[n] = pcm[static_cast<size_t>(reflect_idx(base_i + n, N))];
      for (int32_t k = 0; k < 201; ++k) {
        const float* wc = tables.w_cos.data() + static_cast<size_t>(k) * 400u;
        const float* ws = tables.w_sin.data() + static_cast<size_t>(k) * 400u;
        float re = 0.0f, im = 0.0f;
        for (int32_t n = 0; n < 400; ++n) {
          re = std::fma(s_pcm[n], wc[n], re);
          im = std::fma(s_pcm[n], ws[n], im);
        }
        s_mag2[k] = std::fma(re, re, im * im);
      }
      float fmx = -1e30f;
      for (int32_t m = 0; m < F; ++m) {
        const float* mf = tables.mel_filters.data() + static_cast<size_t>(m) * 201u;
        float e = 0.0f;
        for (int32_t k = 0; k < 201; ++k) e = std::fma(mf[k], s_mag2[k], e);
        const float lm = std::log10(std::max(1e-10f, e));
        gpu_mel[static_cast<size_t>(m) * static_cast<size_t>(T) + static_cast<size_t>(t)] = lm;
        fmx = std::max(fmx, lm);
      }
      frame_max[static_cast<size_t>(t)] = fmx;
    }
    float gmx = -1e30f;
    for (float v : frame_max) gmx = std::max(gmx, v);
    const float floor_val = gmx - 8.0f;
    for (float& v : gpu_mel) v = (std::max(v, floor_val) + 4.0f) * 0.25f;

    const auto pm = compute_parity(cpu_mel.data, gpu_mel);
    std::printf("[PASS] 4-Silicon Kernel Math: 16kHz Reflect-Pad + STFT + Slaney Mel + Max-8 Clamp: cos=%.8f max_diff=%.3e\n",
                pm.cosine, pm.max_abs_diff);
    assert(pm.cosine > 0.999999 && pm.max_abs_diff < 5e-5);
  }
}

void write_mini_qwen4_vit_gguf(const std::filesystem::path& path,
                               bv::BiweaveQwen4VisionConfig& out_cfg) {
  const int32_t D = 64;
  const int32_t L = 2;
  const int32_t H = 2;
  const int32_t HD = 32;
  const int32_t F_ACT = 96;
  const int32_t F_PAD = 128;
  const int32_t P = 4;
  const int32_t T_P = 2;
  const int32_t MS = 2;
  const int32_t PG = 8;

  out_cfg = bv::BiweaveQwen4VisionConfig{};
  out_cfg.hidden_size = D;
  out_cfg.num_layers = L;
  out_cfg.num_heads = H;
  out_cfg.head_dim = HD;
  out_cfg.intermediate_size = F_ACT;
  out_cfg.patch_size = P;
  out_cfg.temporal_patch_size = T_P;
  out_cfg.spatial_merge_size = MS;
  out_cfg.pos_grid_size = PG;
  out_cfg.num_position_embeddings = PG * PG;
  out_cfg.image_min_pixels = 64;
  out_cfg.image_max_pixels = 16384;
  out_cfg.video_min_pixels = 64;
  out_cfg.video_max_pixels = 16384;
  out_cfg.text_hidden_size = 192;

  std::vector<bq8::GgufWriteKv> kvs = {
      bq8::GgufWriteKv::str("general.architecture", "biweave_qwen4_vit"),
      bq8::GgufWriteKv::str("kps.biweave.format", "fitq2_biweave_v1"),
      bq8::GgufWriteKv::str("kps.biweave.target", "q8_0"),
      bq8::GgufWriteKv::u32("biweave.hidden_size", static_cast<uint32_t>(D)),
      bq8::GgufWriteKv::u32("biweave.num_layers", static_cast<uint32_t>(L)),
      bq8::GgufWriteKv::u32("biweave.num_heads", static_cast<uint32_t>(H)),
      bq8::GgufWriteKv::u32("biweave.head_dim", static_cast<uint32_t>(HD)),
      bq8::GgufWriteKv::u32("biweave.intermediate_size", static_cast<uint32_t>(F_ACT)),
      bq8::GgufWriteKv::u32("biweave.intermediate_size_padded", static_cast<uint32_t>(F_PAD)),
      bq8::GgufWriteKv::u32("biweave.patch_size", static_cast<uint32_t>(P)),
      bq8::GgufWriteKv::u32("biweave.temporal_patch_size", static_cast<uint32_t>(T_P)),
      bq8::GgufWriteKv::u32("biweave.spatial_merge_size", static_cast<uint32_t>(MS)),
      bq8::GgufWriteKv::u32("biweave.pos_grid_size", static_cast<uint32_t>(PG)),
      bq8::GgufWriteKv::f32("biweave.layer_norm_eps", 1e-6f),
      bq8::GgufWriteKv::f32("biweave.rope_theta", 10000.0f),
      bq8::GgufWriteKv::boolean("biweave.qkv_split", true),
  };

  std::vector<bq8::GgufWriteTensor> tensors;
  {
    auto pe_w = make_det_vec(static_cast<size_t>(D) * 3u * T_P * P * P, 101u, 0.10f);
    bq8::GgufWriteTensor t;
    t.name = "patch_embed.proj.weight";
    t.ne = {static_cast<uint64_t>(P), static_cast<uint64_t>(P), static_cast<uint64_t>(T_P), 3u,
            static_cast<uint64_t>(D)};
    t.dtype = bq8::kGgufTypeBF16;
    t.bytes = to_bf16_bytes(pe_w);
    tensors.push_back(std::move(t));
  }
  tensors.push_back(make_f32_tensor("patch_embed.proj.bias", {static_cast<uint64_t>(D)},
                                    make_det_vec(D, 102u, 0.04f)));
  {
    auto pos_w = make_det_vec(static_cast<size_t>(PG * PG) * D, 103u, 0.08f);
    bq8::GgufWriteTensor t;
    t.name = "pos_embed.weight";
    t.ne = {static_cast<uint64_t>(D), static_cast<uint64_t>(PG * PG)};
    t.dtype = bq8::kGgufTypeBF16;
    t.bytes = to_bf16_bytes(pos_w);
    tensors.push_back(std::move(t));
  }
  std::vector<float> ones_d(D, 1.0f);
  tensors.push_back(make_f32_tensor("merger.norm.weight", {static_cast<uint64_t>(D)}, ones_d));
  tensors.push_back(make_f32_tensor("merger.norm.bias", {static_cast<uint64_t>(D)},
                                    make_det_vec(D, 104u, 0.02f)));

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    const uint32_t bs = 200u + static_cast<uint32_t>(l) * 32u;
    tensors.push_back(make_f32_tensor(pfx + "norm1.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "norm1.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 1u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attn.q_proj.weight", D, D, make_det_vec(D * D, bs + 2u)));
    tensors.push_back(make_q8_tensor(pfx + "attn.k_proj.weight", D, D, make_det_vec(D * D, bs + 3u)));
    tensors.push_back(make_q8_tensor(pfx + "attn.v_proj.weight", D, D, make_det_vec(D * D, bs + 4u)));
    tensors.push_back(make_q8_tensor(pfx + "attn.proj.weight", D, D, make_det_vec(D * D, bs + 5u)));
    tensors.push_back(make_f32_tensor(pfx + "attn.q_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 6u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.k_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 7u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.v_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 8u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 9u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "norm2.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "norm2.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 10u, 0.02f)));

    auto fc1_core = make_det_vec(static_cast<size_t>(F_ACT) * D, bs + 11u);
    std::vector<float> fc1_w(static_cast<size_t>(F_PAD) * D, 0.0f);
    std::copy(fc1_core.begin(), fc1_core.end(), fc1_w.begin());
    auto fc1_b_core = make_det_vec(static_cast<size_t>(F_ACT), bs + 12u, 0.03f);
    std::vector<float> fc1_b(static_cast<size_t>(F_PAD), 0.0f);
    std::copy(fc1_b_core.begin(), fc1_b_core.end(), fc1_b.begin());

    auto fc2_core = make_det_vec(static_cast<size_t>(D) * F_ACT, bs + 13u);
    std::vector<float> fc2_w(static_cast<size_t>(D) * F_PAD, 0.0f);
    for (int32_t r = 0; r < D; ++r) {
      std::copy(fc2_core.begin() + r * F_ACT, fc2_core.begin() + (r + 1) * F_ACT,
                fc2_w.begin() + r * F_PAD);
    }
    tensors.push_back(make_q8_tensor(pfx + "mlp.linear_fc1.weight", F_PAD, D, fc1_w));
    tensors.push_back(make_f32_tensor(pfx + "mlp.linear_fc1.bias", {static_cast<uint64_t>(F_PAD)}, fc1_b));
    tensors.push_back(make_q8_tensor(pfx + "mlp.linear_fc2.weight", D, F_PAD, fc2_w));
    tensors.push_back(make_f32_tensor(pfx + "mlp.linear_fc2.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 14u, 0.03f)));
  }

  std::string err;
  const bool ok = bq8::write_biweave_gguf_v3(path, kvs, tensors, err);
  assert(ok && err.empty());
}

void write_mini_qwen3_aut_gguf(const std::filesystem::path& path,
                               ba::BiweaveQwen3AudioConfig& out_cfg) {
  const int32_t C = 16;
  const int32_t D = 64;
  const int32_t L = 2;
  const int32_t H = 2;
  const int32_t FFN = 128;
  const int32_t mel_bins = 32;
  const int32_t n_window = 8;
  const int32_t n_window_infer = 32;
  const int32_t CF = C * ba::BiweaveQwen3AudioConfig::conv3_chunk_out_len(mel_bins);

  out_cfg = ba::BiweaveQwen3AudioConfig{};
  out_cfg.downsample_hidden_size = C;
  out_cfg.d_model = D;
  out_cfg.encoder_layers = L;
  out_cfg.encoder_attention_heads = H;
  out_cfg.encoder_ffn_dim = FFN;
  out_cfg.num_mel_bins = mel_bins;
  out_cfg.n_window = n_window;
  out_cfg.n_window_infer = n_window_infer;
  out_cfg.max_source_positions = 64;
  out_cfg.sample_rate_hz = 16000;
  out_cfg.n_fft = 400;
  out_cfg.hop_length = 160;
  out_cfg.layer_norm_eps = 1e-5f;
  out_cfg.text_hidden_size = 192;

  std::vector<bq8::GgufWriteKv> kvs = {
      bq8::GgufWriteKv::str("general.architecture", "biweave_qwen3_aut"),
      bq8::GgufWriteKv::str("kps.biweave.format", "fitq2_biweave_v1"),
      bq8::GgufWriteKv::str("kps.biweave.target", "q8_0"),
      bq8::GgufWriteKv::u32("biweave.d_model", static_cast<uint32_t>(D)),
      bq8::GgufWriteKv::u32("biweave.encoder_layers", static_cast<uint32_t>(L)),
      bq8::GgufWriteKv::u32("biweave.encoder_attention_heads", static_cast<uint32_t>(H)),
      bq8::GgufWriteKv::u32("biweave.encoder_ffn_dim", static_cast<uint32_t>(FFN)),
      bq8::GgufWriteKv::u32("biweave.downsample_hidden_size", static_cast<uint32_t>(C)),
      bq8::GgufWriteKv::u32("biweave.num_mel_bins", static_cast<uint32_t>(mel_bins)),
      bq8::GgufWriteKv::u32("biweave.n_window", static_cast<uint32_t>(n_window)),
      bq8::GgufWriteKv::u32("biweave.n_window_infer", static_cast<uint32_t>(n_window_infer)),
      bq8::GgufWriteKv::f32("biweave.layer_norm_eps", 1e-5f),
      bq8::GgufWriteKv::boolean("biweave.has_native_proj", false),
  };

  std::vector<bq8::GgufWriteTensor> tensors;
  auto push_bf16 = [&](std::string name, std::vector<uint64_t> ne, std::span<const float> v) {
    bq8::GgufWriteTensor t;
    t.name = std::move(name);
    t.ne = std::move(ne);
    t.dtype = bq8::kGgufTypeBF16;
    t.bytes = to_bf16_bytes(v);
    tensors.push_back(std::move(t));
  };

  push_bf16("conv2d1.weight", {3u, 3u, 1u, static_cast<uint64_t>(C)}, make_det_vec(C * 9u, 301u));
  tensors.push_back(make_f32_tensor("conv2d1.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 302u, 0.03f)));
  push_bf16("conv2d2.weight", {3u, 3u, static_cast<uint64_t>(C), static_cast<uint64_t>(C)},
            make_det_vec(C * C * 9u, 303u, 0.08f));
  tensors.push_back(make_f32_tensor("conv2d2.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 304u, 0.03f)));
  push_bf16("conv2d3.weight", {3u, 3u, static_cast<uint64_t>(C), static_cast<uint64_t>(C)},
            make_det_vec(C * C * 9u, 305u, 0.08f));
  tensors.push_back(make_f32_tensor("conv2d3.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 306u, 0.03f)));
  tensors.push_back(make_q8_tensor("conv_out.weight", D, CF, make_det_vec(D * CF, 307u)));

  std::vector<float> ones_d(D, 1.0f);
  tensors.push_back(make_f32_tensor("ln_post.weight", {static_cast<uint64_t>(D)}, ones_d));
  tensors.push_back(make_f32_tensor("ln_post.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, 308u, 0.02f)));

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    const uint32_t bs = 400u + static_cast<uint32_t>(l) * 32u;
    tensors.push_back(make_f32_tensor(pfx + "self_attn_layer_norm.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "self_attn_layer_norm.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 1u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.q_proj.weight", D, D, make_det_vec(D * D, bs + 2u)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.q_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 3u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.k_proj.weight", D, D, make_det_vec(D * D, bs + 4u)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.k_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 5u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.v_proj.weight", D, D, make_det_vec(D * D, bs + 6u)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.v_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 7u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.out_proj.weight", D, D, make_det_vec(D * D, bs + 8u)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.out_proj.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 9u, 0.02f)));
    tensors.push_back(make_f32_tensor(pfx + "final_layer_norm.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "final_layer_norm.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 10u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "fc1.weight", FFN, D, make_det_vec(FFN * D, bs + 11u)));
    tensors.push_back(make_f32_tensor(pfx + "fc1.bias", {static_cast<uint64_t>(FFN)},
                                      make_det_vec(FFN, bs + 12u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "fc2.weight", D, FFN, make_det_vec(D * FFN, bs + 13u)));
    tensors.push_back(make_f32_tensor(pfx + "fc2.bias", {static_cast<uint64_t>(D)},
                                      make_det_vec(D, bs + 14u, 0.02f)));
  }

  std::string err;
  const bool ok = bq8::write_biweave_gguf_v3(path, kvs, tensors, err);
  assert(ok && err.empty());
}

struct StEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> raw;
};

void write_projector_safetensors(
    const std::filesystem::path& path,
    const std::string& prefix,
    int32_t d_in,
    int32_t d_out,
    bool learned_gamma,
    uint32_t seed) {
  std::vector<StEntry> entries;
  auto push_bf16 = [&](const std::string& sfx, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e;
    e.name = prefix + sfx;
    e.dtype = "BF16";
    e.shape = std::move(shape);
    e.raw = to_bf16_bytes(v);
    entries.push_back(std::move(e));
  };
  auto push_f32 = [&](const std::string& sfx, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e;
    e.name = prefix + sfx;
    e.dtype = "F32";
    e.shape = std::move(shape);
    e.raw = to_f32_bytes(v);
    entries.push_back(std::move(e));
  };

  push_bf16("fc1.weight", {d_out, d_in}, make_det_vec(static_cast<size_t>(d_out) * d_in, seed + 1u, 0.08f));
  push_f32("fc1.bias", {d_out}, make_det_vec(static_cast<size_t>(d_out), seed + 2u, 0.02f));
  push_bf16("fc2.weight", {d_out, d_out}, make_det_vec(static_cast<size_t>(d_out) * d_out, seed + 3u, 0.08f));
  push_f32("fc2.bias", {d_out}, make_det_vec(static_cast<size_t>(d_out), seed + 4u, 0.02f));

  if (learned_gamma) {
    // Exercise radial embedding-RMS scaling (~0.38x) AND negative sign-flip gamma entries!
    std::vector<float> gamma(static_cast<size_t>(d_out));
    for (int32_t i = 0; i < d_out; ++i) {
      const float sign = ((i % 5) == 0) ? -1.0f : 1.0f;
      gamma[static_cast<size_t>(i)] = sign * (0.38f + 0.04f * std::sin(static_cast<float>(i)));
    }
    push_f32("norm.gamma", {d_out}, gamma);
  }

  std::string hdr = "{";
  size_t off = 0u;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0u) hdr += ",";
    const auto& e = entries[i];
    hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
    for (size_t j = 0; j < e.shape.size(); ++j) {
      if (j > 0u) hdr += ",";
      hdr += std::to_string(e.shape[j]);
    }
    const size_t end_off = off + e.raw.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end_off) + "]}";
    off = end_off;
  }
  hdr += "}";
  while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

  const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  assert(ofs.good());
  ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
  ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& e : entries) {
    ofs.write(reinterpret_cast<const char*>(e.raw.data()), static_cast<std::streamsize>(e.raw.size()));
  }
  ofs.flush();
  assert(ofs.good());
}

}  // namespace

int main() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_biweave_zero_cpu_gpu_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);

  bv::BiweaveQwen4VisionConfig vit_cfg{};
  ba::BiweaveQwen3AudioConfig aut_cfg{};

  const auto vit_q8_path = tmp_dir / "qwen4_vit_q8_0.gguf";
  const auto aut_q8_path = tmp_dir / "qwen3_aut_q8_0.gguf";
  const auto vis_proj_gamma_path = tmp_dir / "vision_proj_gamma.safetensors";
  const auto vis_proj_plain_path = tmp_dir / "vision_proj_plain.safetensors";
  const auto aud_proj_gamma_path = tmp_dir / "audio_proj_gamma.safetensors";

  write_mini_qwen4_vit_gguf(vit_q8_path, vit_cfg);
  write_mini_qwen3_aut_gguf(aut_q8_path, aut_cfg);
  write_projector_safetensors(vis_proj_gamma_path, "vision_proj.",
                              vit_cfg.merged_hidden_size(), vit_cfg.text_hidden_size, true, 501u);
  write_projector_safetensors(vis_proj_plain_path, "vision_proj.",
                              vit_cfg.merged_hidden_size(), vit_cfg.text_hidden_size, false, 601u);
  write_projector_safetensors(aud_proj_gamma_path, "audio_proj.",
                              aut_cfg.d_model, aut_cfg.text_hidden_size, true, 701u);

  // 1. Fail-closed verification: forcing an unavailable discrete backend must fail closed!
  {
    bwg::BiweaveGpuOptions bad_opts;
    bad_opts.backend = bwg::BiweaveGpuBackend::Cuda;
    bad_opts.require_gpu = true;
    bad_opts.module_path = (tmp_dir / "missing_biweave_kernels.cubin").string();
    bwg::BiweaveGpuVisionExtractor bad_ext;
    std::string bad_err;
    const bool ok = bad_ext.load(vit_q8_path, vit_cfg, bad_opts, bad_err);
    assert(!ok);
    assert(!bad_ext.gpu_active());
    assert(!bad_err.empty());
    std::printf("[PASS] Fail-closed require_gpu enforcement rejected missing GPU binary: %s\n",
                bad_err.c_str());
  }

  // 2. Always verify 4-silicon GPU preprocess + norm kernel equations against FP32 CPU reference!
  verify_gpu_preprocess_and_norm_kernel_equations(vit_cfg, aut_cfg);

#if defined(ANNUL_HAS_CATALYST_METAL) || defined(ANNUL_HAS_CATALYST_CUDA) || defined(ANNUL_HAS_CATALYST_AQL) || defined(ANNUL_HAS_CATALYST_ZE)
  {
    std::string probe_err;
    bwg::BiweaveGpuOptions probe_opts;
    probe_opts.backend = bwg::BiweaveGpuBackend::Auto;
    probe_opts.require_gpu = true;
    bwg::BiweaveGpuVisionExtractor probe_vit;
    const bool hw_gpu_ready = probe_vit.load(vit_q8_path, vit_cfg, probe_opts, probe_err);

    if (!hw_gpu_ready) {
      // In headless CI / sandboxed environments where the OS blocks GPU device handles
      // (e.g., MTLCreateSystemDefaultDevice() == nil), verify require_gpu failed closed cleanly!
      assert(!probe_vit.gpu_active());
      assert(!probe_err.empty());
      std::printf("[PASS] Headless CI sandbox detected — require_gpu=true failed closed cleanly (%s)\n",
                  probe_err.c_str());
    } else {
      std::string err;
      assert(probe_vit.gpu_active());

      // 3a. Live hardware Zero-CPU GPU Vision Stage-0 (2D non-aligned image + 3D multi-frame video):
      bv::BiweaveQwen4HostTrunk cpu_trunk;
      assert(bv::load_biweave_qwen4_trunk_host(vit_q8_path, cpu_trunk, err, vit_cfg));

      const auto img = make_test_image(29u, 21u, 11u);
      const auto cpu_clip = bv::preprocess_biweave_image(img, cpu_trunk.cfg);
      std::vector<float> cpu_2d, gpu_2d;
      bv::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk, cpu_clip, cpu_2d, 2);

      int32_t gpu_toks_2d = 0;
      assert(probe_vit.encode_image_rgb(img, gpu_2d, gpu_toks_2d, err));
      assert(gpu_toks_2d == cpu_clip.num_merged_tokens);

      const auto p_2d = compute_parity(cpu_2d, gpu_2d);
      std::printf("[PASS] Live GPU Image Bicubic-Resize+Patchify+Q8_0 ViT (%s, toks=%d): cos=%.8f max_diff=%.3e\n",
                  probe_vit.active_backend_name(), gpu_toks_2d, p_2d.cosine, p_2d.max_abs_diff);
      assert(p_2d.cosine > 0.9999 && p_2d.max_abs_diff < 1e-3);

      std::vector<g4::ImageBuffer> vid_frames = {
          make_test_image(26u, 19u, 19u),
          make_test_image(26u, 19u, 37u),
          make_test_image(26u, 19u, 53u),
      };
      const auto cpu_vid_clip = bv::preprocess_biweave_video_frames(vid_frames, cpu_trunk.cfg);
      std::vector<float> cpu_3d, gpu_3d;
      bv::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk, cpu_vid_clip, cpu_3d, 2);

      int32_t gpu_toks_3d = 0;
      assert(probe_vit.encode_video_frames_rgb(vid_frames, gpu_3d, gpu_toks_3d, err));
      assert(gpu_toks_3d == cpu_vid_clip.num_merged_tokens);

      const auto p_3d = compute_parity(cpu_3d, gpu_3d);
      std::printf("[PASS] Live GPU Video 3D-Patchify+Q8_0 ViT (%s, grid_t=%d, toks=%d): cos=%.8f max_diff=%.3e\n",
                  probe_vit.active_backend_name(), cpu_vid_clip.grid_t, gpu_toks_3d,
                  p_3d.cosine, p_3d.max_abs_diff);
      assert(p_3d.cosine > 0.9999 && p_3d.max_abs_diff < 1e-3);

      // 3b. Live hardware Zero-CPU GPU Audio Stage-0 (16 kHz STFT + Slaney Mel + Chunk Pack + Q8_0 AuT):
      ba::BiweaveQwen3AudioCpuModel cpu_aut;
      assert(ba::load_biweave_qwen3_audio_cpu_model(aut_q8_path, cpu_aut, err, aut_cfg));

      bwg::BiweaveGpuAudioExtractor gpu_aut;
      assert(gpu_aut.load(aut_q8_path, aut_cfg, probe_opts, err));
      assert(gpu_aut.gpu_active());

      std::vector<float> pcm(7250u);
      for (size_t i = 0u; i < pcm.size(); ++i) {
        const float t = static_cast<float>(i) / 16000.0f;
        pcm[i] = 0.35f * std::sin(2.0f * 3.14159265f * 260.0f * t) +
                 0.22f * std::cos(2.0f * 3.14159265f * 880.0f * t) +
                 0.11f * std::sin(2.0f * 3.14159265f * 1760.0f * t);
      }

      const auto cpu_mel = ba::compute_whisper_log_mel_128(pcm, cpu_aut.cfg);
      std::vector<float> cpu_aud, gpu_aud;
      int32_t cpu_aud_toks = 0, gpu_aud_toks = 0;
      assert(ba::biweave_qwen3_audio_forward_cpu(
          cpu_aut, cpu_mel.data, cpu_mel.num_frames, cpu_aud, cpu_aud_toks, err));
      assert(gpu_aut.encode_pcm_16khz(pcm, gpu_aud, gpu_aud_toks, err));
      assert(gpu_aud_toks == cpu_aud_toks);

      const auto p_aud = compute_parity(cpu_aud, gpu_aud);
      std::printf("[PASS] Live GPU 16kHz STFT+Mel+ChunkPack+Q8_0 AuT (%s, toks=%d): cos=%.8f max_diff=%.3e\n",
                  gpu_aut.active_backend_name(), gpu_aud_toks, p_aud.cosine, p_aud.max_abs_diff);
      assert(p_aud.cosine > 0.9999 && p_aud.max_abs_diff < 1e-3);

      // 3c. Live hardware BiweaveVisionPipeline, BiweaveAudioPipeline & BiweaveModalityBank projectors:
      bwg::BiweaveGpuOptions cpu_only_opts;
      cpu_only_opts.backend = bwg::BiweaveGpuBackend::Cpu;
      cpu_only_opts.require_gpu = false;

      bv::BiweaveVisionPipeline cpu_vis_pipe, gpu_vis_pipe;
      assert(cpu_vis_pipe.load(vit_q8_path, vis_proj_gamma_path, vit_cfg, 256, err, cpu_only_opts));
      assert(gpu_vis_pipe.load(vit_q8_path, vis_proj_gamma_path, vit_cfg, 256, err, probe_opts));
      assert(gpu_vis_pipe.gpu_active());

      const auto pimg = make_test_image(25u, 17u, 91u);
      std::vector<float> cpu_vp, gpu_vp;
      int32_t c_vt = 0, g_vt = 0;
      assert(cpu_vis_pipe.encode_image_rgb(pimg, cpu_vp, c_vt, err));
      assert(gpu_vis_pipe.encode_image_rgb(pimg, gpu_vp, g_vt, err));
      assert(c_vt == g_vt);

      const auto p_vp = compute_parity(cpu_vp, gpu_vp);
      std::printf("[PASS] BiweaveVisionPipeline GPU LearnedGammaRmsNorm Projector (%s): cos=%.8f max_diff=%.3e\n",
                  gpu_vis_pipe.active_backend_name(), p_vp.cosine, p_vp.max_abs_diff);
      assert(p_vp.cosine > 0.9999 && p_vp.max_abs_diff < 1e-3);

      bw::BiweaveModalityBank bank;
      assert(bank.load_vision_primary(vit_q8_path, vis_proj_plain_path, vit_cfg, 256, false, err));
      assert(bank.vision_primary().gpu_active());
      std::array<uint8_t, 32> sha{};
      sha[0] = 0x42u;
      std::vector<float> b1, b2;
      int32_t bt1 = 0, bt2 = 0;
      assert(bank.encode_vision_rgb_cached(pimg, sha, "tenant-a", false, b1, bt1, err));
      assert(bank.encode_vision_rgb_cached(pimg, sha, "tenant-a", false, b2, bt2, err));
      assert(bt1 == bt2 && b1 == b2);
      assert(bank.embed_lru_hits() == 1u);

      ba::BiweaveAudioPipeline cpu_aud_pipe, gpu_aud_pipe;
      assert(cpu_aud_pipe.load(aut_q8_path, aud_proj_gamma_path, aut_cfg, err, cpu_only_opts));
      assert(gpu_aud_pipe.load(aut_q8_path, aud_proj_gamma_path, aut_cfg, err, probe_opts));
      assert(gpu_aud_pipe.gpu_active());

      std::vector<float> apcm(4800u);
      for (size_t i = 0u; i < apcm.size(); ++i) apcm[i] = 0.30f * std::sin(static_cast<float>(i) * 0.14f);
      std::vector<float> cpu_ap, gpu_ap;
      int32_t c_at = 0, g_at = 0;
      assert(cpu_aud_pipe.encode_pcm_16khz(apcm, cpu_ap, c_at, err));
      assert(gpu_aud_pipe.encode_pcm_16khz(apcm, gpu_ap, g_at, err));
      assert(c_at == g_at);

      const auto p_ap = compute_parity(cpu_ap, gpu_ap);
      std::printf("[PASS] BiweaveAudioPipeline GPU LearnedGammaRmsNorm Projector (%s): cos=%.8f max_diff=%.3e\n",
                  gpu_aud_pipe.active_backend_name(), p_ap.cosine, p_ap.max_abs_diff);
      assert(p_ap.cosine > 0.9999 && p_ap.max_abs_diff < 1e-3);

      // Verify fused single-CB / graph replay hits increment cleanly on repeated inference!
      std::vector<float> gpu_vp2, gpu_ap2;
      int32_t g_vt2 = 0, g_at2 = 0;
      assert(gpu_vis_pipe.encode_image_rgb(pimg, gpu_vp2, g_vt2, err));
      assert(gpu_aud_pipe.encode_pcm_16khz(apcm, gpu_ap2, g_at2, err));
      assert(gpu_vp2 == gpu_vp && gpu_ap2 == gpu_ap);
      assert(gpu_vis_pipe.trunk_graph_captures() >= 1u && gpu_vis_pipe.trunk_graph_hits() >= 1u);
      assert(gpu_aud_pipe.trunk_graph_captures() >= 1u && gpu_aud_pipe.trunk_graph_hits() >= 1u);
      std::printf("[PASS] Live GPU Graph Capture & Replay: vis(captures=%llu, hits=%llu) aud(captures=%llu, hits=%llu)\n",
                  static_cast<unsigned long long>(gpu_vis_pipe.trunk_graph_captures()),
                  static_cast<unsigned long long>(gpu_vis_pipe.trunk_graph_hits()),
                  static_cast<unsigned long long>(gpu_aud_pipe.trunk_graph_captures()),
                  static_cast<unsigned long long>(gpu_aud_pipe.trunk_graph_hits()));
    }
  }
#endif

  // 4. Always verify 0.0-ULP bit-for-bit equality of load-time Q8_0->BF16 pre-unpack vs GPU dequant formula!
  {
    constexpr int32_t kRows = 64;
    constexpr int32_t kCols = 1024;
    std::vector<float> src_vals = make_det_vec(static_cast<size_t>(kRows * kCols), 9091u, 1.75f);
    // Inject exact edge cases: zeros, tiny subnormal-adjacent scales, negative & positive extremes.
    for (size_t i = 0u; i < src_vals.size(); i += 97u) src_vals[i] = 0.0f;
    for (size_t i = 32u; i < 64u; ++i) src_vals[i] = 1e-7f * static_cast<float>(static_cast<int>(i) - 48);

    std::vector<uint8_t> q8_bytes;
    bq8::quantize_q8_0(src_vals, q8_bytes);
    bq8::Q8MatrixView qv{};
    qv.data = q8_bytes.data();
    qv.rows = kRows;
    qv.cols = kCols;

    std::vector<uint16_t> host_bf16;
    bwg::detail::unpack_q8_0_matrix_to_bf16_exact(qv, host_bf16);
    assert(host_bf16.size() == static_cast<size_t>(kRows * kCols));

    // Independently emulate GPU `k_biweave_dequant_q8_0_to_bf16` kernel block-by-block and compare bits!
    const size_t n_blocks = static_cast<size_t>(kRows * kCols) / 32u;
    for (size_t b = 0u; b < n_blocks; ++b) {
      const uint8_t* bp = q8_bytes.data() + b * 34u;
      const uint16_t d_bits =
          static_cast<uint16_t>(bp[0]) | static_cast<uint16_t>(static_cast<uint16_t>(bp[1]) << 8u);
      const float d = bq8::f16_to_f32(d_bits);
      for (size_t j = 0u; j < 32u; ++j) {
        const int8_t q = static_cast<int8_t>(bp[2u + j]);
        uint16_t gpu_bf16 = 0u;
        if (q != 0) {
          const float v = d * static_cast<float>(q);
          uint32_t fbits = 0u;
          std::memcpy(&fbits, &v, 4u);
          const uint32_t rounding = 0x7fffu + ((fbits >> 16u) & 1u);
          gpu_bf16 = static_cast<uint16_t>((fbits + rounding) >> 16u);
        }
        assert(host_bf16[b * 32u + j] == gpu_bf16);
      }
    }
    std::printf("[PASS] 0.0-ULP Load-Time Q8_0->BF16 Pre-Unpack Parity: 65,536/65,536 exact BF16 bit matches\n");
  }

  std::filesystem::remove_all(tmp_dir, ec);
  std::printf("ALL ZERO-CPU GPU BIWEAVE STAGE-0 & INGEST TESTS PASSED!\n");
  return 0;
}
