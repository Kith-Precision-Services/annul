// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Biweave v0.2.0 Qwen4-35B-A3B Shared Vision Trunk Unit & Live Real-Weight Parity Tests.

#include "kps/keel/biweave_qwen4_vision_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace bv = kps::keel::biweave_vision;
namespace g4 = kps::keel::gemma4;

static g4::ImageBuffer make_gradient_rgb(uint32_t w, uint32_t h, uint8_t seed = 0) {
  g4::ImageBuffer img;
  img.width = w;
  img.height = h;
  img.rgb_f32.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
      img.rgb_f32[idx + 0] = static_cast<float>((x * 255u / std::max(1u, w - 1u) + seed) & 0xffu) / 255.0f;
      img.rgb_f32[idx + 1] = static_cast<float>((y * 255u / std::max(1u, h - 1u) + seed * 3u) & 0xffu) / 255.0f;
      img.rgb_f32[idx + 2] = static_cast<float>(((x + y) * 127u / std::max(1u, w + h - 2u) + seed * 7u) & 0xffu) / 255.0f;
    }
  }
  return img;
}

static void test_smart_resize_and_aspects() {
  // Square, ultrawide GUI screenshot (3440x1440), and 16:9 video (1920x1080)
  auto [h_sq, w_sq] = bv::smart_resize_qwen4(64, 64, 32, 4096, 16777216);
  assert(h_sq == 64 && w_sq == 64);

  auto [h_uw, w_uw] = bv::smart_resize_qwen4(1440, 3440, 32, 65536, 16777216);
  assert(h_uw % 32 == 0 && w_uw % 32 == 0);
  assert(static_cast<int64_t>(h_uw) * w_uw >= 65536 && static_cast<int64_t>(h_uw) * w_uw <= 16777216);
  const double ar_in = 3440.0 / 1440.0;
  const double ar_out = static_cast<double>(w_uw) / static_cast<double>(h_uw);
  assert(std::abs(ar_in - ar_out) < 0.05);

  auto [h_hd, w_hd] = bv::smart_resize_qwen4(1080, 1920, 32, 65536, 16777216);
  assert(h_hd % 32 == 0 && w_hd % 32 == 0);
  assert(static_cast<int64_t>(h_hd) * w_hd <= 16777216);
  std::puts("[PASS] smart_resize_qwen4 across square, ultrawide GUI, and 16:9");
}

static void test_schedule_align_corners_rope_and_seqlens() {
  const auto cfg = bv::BiweaveQwen4VisionConfig::ForMuseGlimmer15();
  // 2 temporal pairs, 4x4 patch grid -> 2x2 merged grid, 32 patches total
  const auto sched = bv::build_biweave_vision_schedule(2, 4, 4, cfg);
  assert(sched.num_patches == 32);
  assert(sched.num_merged_tokens == 8);

  // Per-temporal-slice cu_seqlens: {0, 16, 32} (zero cross-frame attention)
  assert(sched.cu_seqlens.size() == 3u);
  assert(sched.cu_seqlens[0] == 0 && sched.cu_seqlens[1] == 16 && sched.cu_seqlens[2] == 32);

  // Block-grouped order (t=0, bh=0, bw=0, mh=0, mw=0) -> (gy=0, gx=0): exact corner (0,0) weight=1.0
  assert(sched.pos_idx[0] == 0);
  assert(std::abs(sched.pos_w[0] - 1.0f) < 1e-6f);

  // Last patch of frame 0: (t=0, bh=1, bw=1, mh=1, mw=1) -> (gy=3, gx=3): align_corners=true maps
  // exactly to bottom-right corner (47, 47) -> idx = 47*48 + 47 = 2303 with weight 1.0!
  const int32_t last_f0 = 15;
  assert(sched.pos_idx[last_f0 * 4 + 0] == 2303);
  assert(std::abs(sched.pos_w[last_f0 * 4 + 0] - 1.0f) < 1e-6f);

  // Verify 0-indexed [H, W, H, W] axial 2D RoPE on (gy=0, gx=0) => cos=1, sin=0 everywhere
  for (int32_t d = 0; d < 72; ++d) {
    assert(std::abs(sched.rope_cos[d] - 1.0f) < 1e-6f);
    assert(std::abs(sched.rope_sin[d]) < 1e-6f);
  }
  // Verify patch 1 = (bh=0, bw=0, mh=0, mw=1) => (gy=0, gx=1): H freqs (0..17, 36..53) have angle 0,
  // W freqs (18..35, 54..71) have angle = 1 * inv_freq[k], and cos[k+36]==cos[k].
  const float* c1 = sched.rope_cos.data() + 72;
  const float* s1 = sched.rope_sin.data() + 72;
  for (int32_t k = 0; k < 18; ++k) {
    assert(std::abs(c1[k] - 1.0f) < 1e-6f);
    assert(std::abs(s1[k]) < 1e-6f);
    assert(std::abs(c1[k] - c1[36 + k]) < 1e-6f);
    assert(std::abs(c1[18 + k] - c1[54 + k]) < 1e-6f);
    assert(std::abs(s1[18 + k] - s1[54 + k]) < 1e-6f);
  }
  // First W frequency at k=0 has inv_freq=1.0 -> cos(1.0), sin(1.0)
  assert(std::abs(c1[18] - std::cos(1.0f)) < 1e-5f);
  assert(std::abs(s1[18] - std::sin(1.0f)) < 1e-5f);
  std::puts("[PASS] align_corners=true pos_embed, 0-indexed [H,W,H,W] RoPE, per-t cu_seqlens");
}

static void test_odd_frame_duplication_and_conv3d_conv2d_parity() {
  const auto cfg = bv::BiweaveQwen4VisionConfig::ForMuseGlimmer15();
  std::vector<g4::ImageBuffer> frames = {
      make_gradient_rgb(64, 64, 1),
      make_gradient_rgb(64, 64, 40),
      make_gradient_rgb(64, 64, 99),
  };
  const auto clip = bv::preprocess_biweave_video_frames(frames, cfg, 4096, 4096);
  assert(clip.grid_t == 2);
  assert(clip.source_frames == 3);
  assert(clip.odd_tail_duplicated == true);
  assert(clip.num_patches == 32);
  assert(clip.num_merged_tokens == 8);

  // Pair 1 (patches 16..31) must duplicate frame[2] across t_local=0 and t_local=1!
  const int32_t plane = 16 * 16;
  const int32_t stride_c = 2 * plane;
  const float* p16 = clip.patches_3d_f32.data() + static_cast<size_t>(16) * cfg.patch_dim_3d();
  for (int32_t c = 0; c < 3; ++c) {
    for (int32_t i = 0; i < plane; ++i) {
      assert(p16[c * stride_c + i] == p16[c * stride_c + plane + i]);
    }
  }

  // Verify single-image fast path (patches_2d_f32) matches duplicated-frame Conv3d exactly via w_sum_f32
  std::vector<g4::ImageBuffer> dup_frames = {frames[0], frames[0]};
  const auto clip_3d = bv::preprocess_biweave_video_frames(dup_frames, cfg, 4096, 4096);
  const auto clip_2d = bv::preprocess_biweave_image(frames[0], cfg, 4096, 4096);
  assert(clip_3d.num_patches == clip_2d.num_patches);

  // Synthetic BF16 Conv3d weight [4, 3, 2, 16, 16]
  const int32_t out_ch = 4;
  std::vector<uint16_t> w3d_bf16(static_cast<size_t>(out_ch) * cfg.patch_dim_3d());
  for (size_t i = 0; i < w3d_bf16.size(); ++i) {
    const float v = std::sin(static_cast<float>(i) * 0.017f) * 0.25f;
    w3d_bf16[i] = kps::keel::muse_vision::f32_to_bf16_rn(v);
  }
  std::vector<float> w2d_f32(static_cast<size_t>(out_ch) * cfg.patch_dim_2d());
  bv::detail::build_conv2d_sum_f32(
      reinterpret_cast<const uint8_t*>(w3d_bf16.data()), out_ch, 3, 16, 16, w2d_f32.data());

  std::vector<float> y3d(static_cast<size_t>(clip_3d.num_patches) * out_ch);
  std::vector<float> y2d(static_cast<size_t>(clip_2d.num_patches) * out_ch);
  bv::cpu_ops::linear_bf16_mt(
      clip_3d.patches_3d_f32.data(), reinterpret_cast<const uint8_t*>(w3d_bf16.data()),
      nullptr, clip_3d.num_patches, out_ch, cfg.patch_dim_3d(), y3d.data(), 1);
  bv::cpu_ops::linear_f32_mt(
      clip_2d.patches_2d_f32.data(), w2d_f32.data(),
      nullptr, clip_2d.num_patches, out_ch, cfg.patch_dim_2d(), y2d.data());

  float max_err = 0.0f;
  for (size_t i = 0; i < y3d.size(); ++i) {
    max_err = std::max(max_err, std::abs(y3d[i] - y2d[i]));
  }
  std::printf("[INFO] synthetic Conv3d->Conv2d w_sum_f32 max_err=%.6e\n", max_err);
  assert(max_err < 1e-4f);
  std::printf("[PASS] odd-frame duplication & Conv3d->Conv2d w_sum_f32 parity (max_err=%.3e)\n", max_err);
}

static void test_projector_scale_calibration() {
  // Muse (WeightlessRmsNorm -> RMS = 1.0) vs oss120b (LearnedGammaRmsNorm -> RMS = sigma_emb)
  auto rms_of = [](const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(s / static_cast<double>(v.size()));
  };

  std::vector<float> x(16, 0.7f);
  bv::BiweaveVisionProjector proj_muse;
  proj_muse.in_dim = 16;
  proj_muse.out_dim = 32;
  proj_muse.norm_mode = bv::BiweaveAdapterNormMode::WeightlessRmsNorm;
  proj_muse.fc1_w.assign(32 * 16, 0.1f);
  proj_muse.fc2_w.assign(32 * 32, 0.2f);
  std::vector<float> y_muse;
  proj_muse.forward(x, 1, y_muse);
  assert(std::abs(rms_of(y_muse) - 1.0) < 1e-3);

  bv::BiweaveVisionProjector proj_oss = proj_muse;
  proj_oss.norm_mode = bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm;
  proj_oss.norm_gamma.assign(32, 0.075f);  // calibrated to oss120b empirical token_embd RMS
  std::vector<float> y_oss;
  proj_oss.forward(x, 1, y_oss);
  assert(std::abs(rms_of(y_oss) - 0.075) < 1e-4);
  std::puts("[PASS] projector norm calibration (Muse RMS=1.0 vs oss120b learned-gamma RMS=0.075)");
}

static void test_sdpa_short_seq_multithread_parity() {
  // Regression test for L < 16 multi-threaded SDPA (previously left queries q1..L-1 zeroed when
  // nt_sdpa > 1 because nt_use > 1 while if (nt_use <= 1 || L < 16) only ran sdpa_worker(0)).
  bv::BiweaveQwen4HostTrunk trunk;
  trunk.cfg.hidden_size = 16;
  trunk.cfg.intermediate_size = 32;
  trunk.cfg.num_heads = 2;
  trunk.cfg.head_dim = 8;
  trunk.cfg.num_layers = 1;
  trunk.cfg.pos_grid_size = 4;
  trunk.cfg.num_position_embeddings = 16;
  trunk.cfg.patch_size = 16;
  trunk.cfg.spatial_merge_size = 2;
  trunk.cfg.temporal_patch_size = 2;
  trunk.cfg.layer_norm_eps = 1e-6f;

  auto fill_bf16 = [](std::vector<uint16_t>& buf, size_t n, float scale, float offset, int seed) {
    buf.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const float v = offset + scale * std::sin(static_cast<float>(i + 1u) * 0.137f + static_cast<float>(seed));
      buf[i] = kps::keel::muse_vision::f32_to_bf16_rn(v);
    }
  };
  auto as_bytes = [](const std::vector<uint16_t>& buf) -> const uint8_t* {
    return reinterpret_cast<const uint8_t*>(buf.data());
  };

  const int32_t D = trunk.cfg.hidden_size;
  const int32_t F = trunk.cfg.intermediate_size;
  std::vector<uint16_t> pe3d, peb, posw, mnw, mnb;
  std::vector<uint16_t> n1w, n1b, qkvw, qkvb, prjw, prjb, n2w, n2b, fc1w, fc1b, fc2w, fc2b;
  fill_bf16(pe3d, static_cast<size_t>(D) * trunk.cfg.patch_dim_3d(), 0.05f, 0.0f, 1);
  fill_bf16(peb, static_cast<size_t>(D), 0.05f, 0.0f, 2);
  fill_bf16(posw, static_cast<size_t>(trunk.cfg.num_position_embeddings) * D, 0.1f, 0.0f, 3);
  fill_bf16(mnw, static_cast<size_t>(D), 0.05f, 1.0f, 4);
  fill_bf16(mnb, static_cast<size_t>(D), 0.02f, 0.0f, 5);
  fill_bf16(n1w, static_cast<size_t>(D), 0.05f, 1.0f, 6);
  fill_bf16(n1b, static_cast<size_t>(D), 0.02f, 0.0f, 7);
  fill_bf16(qkvw, static_cast<size_t>(3 * D) * D, 0.15f, 0.0f, 8);
  fill_bf16(qkvb, static_cast<size_t>(3 * D), 0.05f, 0.0f, 9);
  fill_bf16(prjw, static_cast<size_t>(D) * D, 0.15f, 0.0f, 10);
  fill_bf16(prjb, static_cast<size_t>(D), 0.05f, 0.0f, 11);
  fill_bf16(n2w, static_cast<size_t>(D), 0.05f, 1.0f, 12);
  fill_bf16(n2b, static_cast<size_t>(D), 0.02f, 0.0f, 13);
  fill_bf16(fc1w, static_cast<size_t>(F) * D, 0.12f, 0.0f, 14);
  fill_bf16(fc1b, static_cast<size_t>(F), 0.04f, 0.0f, 15);
  fill_bf16(fc2w, static_cast<size_t>(D) * F, 0.12f, 0.0f, 16);
  fill_bf16(fc2b, static_cast<size_t>(D), 0.04f, 0.0f, 17);

  trunk.patch_embed_3d_w = as_bytes(pe3d);
  trunk.patch_embed_b = as_bytes(peb);
  trunk.pos_embed_w = as_bytes(posw);
  trunk.merger_norm_w = as_bytes(mnw);
  trunk.merger_norm_b = as_bytes(mnb);
  trunk.patch_embed_2d_f32.resize(static_cast<size_t>(D) * trunk.cfg.patch_dim_2d());
  bv::detail::build_conv2d_sum_f32(
      trunk.patch_embed_3d_w, D, 3, trunk.cfg.patch_size, trunk.cfg.patch_size,
      trunk.patch_embed_2d_f32.data());
  trunk.layers.resize(1);
  auto& lp = trunk.layers[0];
  lp.norm1_w = as_bytes(n1w);
  lp.norm1_b = as_bytes(n1b);
  lp.qkv_w = as_bytes(qkvw);
  lp.qkv_b = as_bytes(qkvb);
  lp.proj_w = as_bytes(prjw);
  lp.proj_b = as_bytes(prjb);
  lp.norm2_w = as_bytes(n2w);
  lp.norm2_b = as_bytes(n2b);
  lp.fc1_w = as_bytes(fc1w);
  lp.fc1_b = as_bytes(fc1b);
  lp.fc2_w = as_bytes(fc2w);
  lp.fc2_b = as_bytes(fc2b);

  // Test L=4 (32x32), L=8 (64x32), and L=16 (64x64) comparing num_threads=1 vs num_threads=4
  const struct { uint32_t w; uint32_t h; int32_t expected_L; } cases[] = {
      {32, 32, 4},
      {64, 32, 8},
      {64, 64, 16},
  };
  for (const auto& tc : cases) {
    const auto img = make_gradient_rgb(tc.w, tc.h, static_cast<uint8_t>(tc.expected_L));
    const int64_t px = static_cast<int64_t>(tc.w) * static_cast<int64_t>(tc.h);
    const auto clip = bv::preprocess_biweave_image(img, trunk.cfg, px, px);
    assert(clip.num_patches == tc.expected_L);
    std::vector<float> out_t1, out_t4;
    bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip, out_t1, /*num_threads=*/1);
    bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip, out_t4, /*num_threads=*/4);
    assert(out_t1.size() == out_t4.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_t1.size(); ++i) {
      assert(std::isfinite(out_t1[i]) && std::isfinite(out_t4[i]));
      max_diff = std::max(max_diff, std::abs(out_t1[i] - out_t4[i]));
    }
    assert(max_diff < 1e-5f);
    std::printf("[PASS] SDPA MT parity L=%d (num_threads=1 vs 4): max_diff=%.3e\n", tc.expected_L, max_diff);
  }
}

static void test_live_canonical_qwen4_trunk_if_present() {
  const char* env_path = std::getenv("BIWEAVE_QWEN4_TRUNK_PATH");
  if (!env_path || env_path[0] == '\0') {
    std::puts("[SKIP] BIWEAVE_QWEN4_TRUNK_PATH not set — skipping live 851 MiB Qwen4 trunk test");
    return;
  }
  bv::BiweaveQwen4HostTrunk trunk;
  std::string err;
  const bool ok = bv::load_biweave_qwen4_trunk_host(env_path, trunk, err);
  if (!ok) {
    std::fprintf(stderr, "Live load failed: %s\n", err.c_str());
    assert(ok);
  }
  assert(trunk.bound_tensor_count == 329u);
  assert(trunk.ignored_native_merger_count == 4u);
  // Check BF16 trunk footprint stays well under 1.0 GB (< 850 MiB without native merger MLPs)
  const double trunk_mib = static_cast<double>(trunk.trunk_bf16_bytes) / (1024.0 * 1024.0);
  assert(trunk_mib < 900.0);
  std::printf("[LIVE] Bound %zu trunk tensors (%.2f MiB BF16), ignored %zu native merger tensors\n",
              trunk.bound_tensor_count, trunk_mib, trunk.ignored_native_merger_count);

  // 1) Square 64x64: compare single-image w_sum_f32 fast path vs duplicated-frame Conv3d full 27-layer forward!
  const auto img_sq = make_gradient_rgb(64, 64, 7);
  const auto clip_sq_2d = bv::preprocess_biweave_image(img_sq, trunk.cfg, 4096, 4096);
  std::vector<g4::ImageBuffer> dup_sq = {img_sq, img_sq};
  const auto clip_sq_3d = bv::preprocess_biweave_video_frames(dup_sq, trunk.cfg, 4096, 4096);
  std::vector<float> out_sq_2d, out_sq_3d;
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip_sq_2d, out_sq_2d);
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip_sq_3d, out_sq_3d);
  assert(out_sq_2d.size() == static_cast<size_t>(clip_sq_2d.num_merged_tokens) * 4608u);
  float max_2d_3d_err = 0.0f;
  for (size_t i = 0; i < out_sq_2d.size(); ++i) {
    assert(std::isfinite(out_sq_2d[i]) && std::isfinite(out_sq_3d[i]));
    max_2d_3d_err = std::max(max_2d_3d_err, std::abs(out_sq_2d[i] - out_sq_3d[i]));
  }
  assert(max_2d_3d_err < 1e-4f);
  std::printf("[LIVE PASS] Square 64x64 (4 merged tokens x 4608): full 27L Conv2d vs Conv3d max_err=%.3e\n",
              max_2d_3d_err);

  // Optional independent golden reference check (raw float32 [4 * 4608] from independent NumPy/PyTorch ref)
  if (const char* golden_path = std::getenv("BIWEAVE_QWEN4_GOLDEN_BIN");
      golden_path && golden_path[0] != '\0') {
    std::ifstream gfs(golden_path, std::ios::binary);
    assert(gfs.good());
    std::vector<float> ref(out_sq_2d.size());
    gfs.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
    assert(gfs.gcount() == static_cast<std::streamsize>(ref.size() * sizeof(float)));
    float max_golden_err = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_golden_err = std::max(max_golden_err, std::abs(out_sq_2d[i] - ref[i]));
      dot += static_cast<double>(out_sq_2d[i]) * static_cast<double>(ref[i]);
      na += static_cast<double>(out_sq_2d[i]) * static_cast<double>(out_sq_2d[i]);
      nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    std::printf("[LIVE GOLDEN] C++ 27L vs Independent Ref: max_abs_err=%.3e  cos_sim=%.9f\n",
                max_golden_err, cos_sim);
    assert(max_golden_err < 1e-4f);
    assert(cos_sim > 0.9999999);
  }

  // Verify GPU slab loader layout (329 bound + 4 ignored, QKV split, w_sum_f32, 256B alignment)
  {
    bv::BiweaveQwen4WeightsLayout slab_layout;
    size_t alloc_bytes = 0;
    size_t copied_bytes = 0;
    const uint64_t kFakeBase = 0x100000000ull;
    const bool slab_ok = bv::load_biweave_qwen4_weights_to_slab(
        env_path, slab_layout,
        [&](size_t bytes, uint64_t* va_out, std::string&) {
          alloc_bytes = bytes;
          *va_out = kFakeBase;
          return true;
        },
        [&](uint64_t dst_va, const void*, size_t n_bytes, std::string&) {
          assert(dst_va >= kFakeBase);
          assert((dst_va - kFakeBase) % 256u == 0u);
          assert((dst_va - kFakeBase) + n_bytes <= alloc_bytes);
          copied_bytes += n_bytes;
          return true;
        },
        err);
    assert(slab_ok);
    assert(slab_layout.bound_tensor_count == 329u);
    assert(slab_layout.ignored_native_merger_count == 4u);
    assert(slab_layout.patch_embed_2d_f32 >= kFakeBase);
    assert(slab_layout.layers[0].q_w < slab_layout.layers[0].k_w &&
           slab_layout.layers[0].k_w < slab_layout.layers[0].v_w);
    std::printf("[LIVE PASS] GPU slab loader: %.2f MiB slab, %.2f MiB copied, 329 bound + QKV split + w_sum_f32\n",
                static_cast<double>(alloc_bytes) / (1024.0 * 1024.0),
                static_cast<double>(copied_bytes) / (1024.0 * 1024.0));
  }

  // 2) Ultrawide GUI aspect (256x64 -> 4:1 ultrawide, 16 merged tokens x 4608)
  const auto img_uw = make_gradient_rgb(256, 64, 19);
  const auto clip_uw = bv::preprocess_biweave_image(img_uw, trunk.cfg, 16384, 16384);
  std::vector<float> out_uw;
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip_uw, out_uw);
  assert(out_uw.size() == static_cast<size_t>(clip_uw.num_merged_tokens) * 4608u);
  for (float v : out_uw) assert(std::isfinite(v));
  std::printf("[LIVE PASS] Ultrawide GUI 256x64 (%d merged tokens x 4608): finite, 0 NaN/Inf\n",
              clip_uw.num_merged_tokens);

  // 3) 16:9 Video clip (3 frames at 128x64 -> odd tail duplicate -> grid_t=2, 16 merged tokens x 4608)
  std::vector<g4::ImageBuffer> vid_frames = {
      make_gradient_rgb(128, 64, 3),
      make_gradient_rgb(128, 64, 55),
      make_gradient_rgb(128, 64, 111),
  };
  const auto clip_vid = bv::preprocess_biweave_video_frames(vid_frames, trunk.cfg, 8192, 8192);
  assert(clip_vid.grid_t == 2 && clip_vid.odd_tail_duplicated);
  std::vector<float> out_vid;
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk, clip_vid, out_vid);
  assert(out_vid.size() == static_cast<size_t>(clip_vid.num_merged_tokens) * 4608u);
  for (float v : out_vid) assert(std::isfinite(v));
  std::printf("[LIVE PASS] 16:9 3-frame Video 128x64 (grid_t=%d, %d merged tokens x 4608): finite, 0 NaN/Inf\n",
              clip_vid.grid_t, clip_vid.num_merged_tokens);
}

int main() {
  test_smart_resize_and_aspects();
  test_schedule_align_corners_rope_and_seqlens();
  test_odd_frame_duplication_and_conv3d_conv2d_parity();
  test_projector_scale_calibration();
  test_sdpa_short_seq_multithread_parity();
  test_live_canonical_qwen4_trunk_if_present();
  std::puts("ALL BIWEAVE QWEN4 VISION TESTS PASSED");
  return 0;
}
