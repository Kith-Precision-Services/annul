// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Biweave Lean Q8_0 GGUF Runtime Loader, CPU GEMM & Native Apple Metal GPU Engine
// Unit Tests, Parity Checks, and Live Real-Weight Latency Benchmarks.

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"

#if defined(ANNUL_HAS_CATALYST_METAL)
#include "kps/keel/biweave_metal_q8_engine.hpp"
#endif

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace bq8 = kps::keel::biweave_q8;
namespace bv = kps::keel::biweave_vision;
namespace ba = kps::keel::biweave_audio;
namespace ast = kps::keel::ast;
namespace g4 = kps::keel::gemma4;

namespace {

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

std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale = 0.15f) {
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
      img.rgb_f32[idx + 0] = 0.5f + 0.4f * std::sin(static_cast<float>(x + seed) * 0.07f);
      img.rgb_f32[idx + 1] = 0.5f + 0.4f * std::cos(static_cast<float>(y + seed * 3u) * 0.09f);
      img.rgb_f32[idx + 2] = 0.5f + 0.4f * std::sin(static_cast<float>(x + y + seed) * 0.05f);
    }
  }
  return img;
}

std::vector<float> make_test_pcm(size_t n_samples, float sample_rate = 16000.0f) {
  std::vector<float> pcm(n_samples);
  for (size_t i = 0u; i < n_samples; ++i) {
    const float t = static_cast<float>(i) / sample_rate;
    pcm[i] = 0.35f * std::sin(2.0f * 3.14159265f * 220.0f * t) +
             0.20f * std::sin(2.0f * 3.14159265f * 660.0f * t) +
             0.10f * std::cos(2.0f * 3.14159265f * 1320.0f * t);
  }
  return pcm;
}

// ---------------------------------------------------------------------------
// Synthetic Test 1: Qwen4 ViT Q8_0 GGUF, K_pad invariance, split QKV, CPU vs Metal
// ---------------------------------------------------------------------------

void write_synthetic_qwen4_vit_gguf(const std::filesystem::path& path,
                                    int32_t f_actual,
                                    int32_t f_pad,
                                    bool poison_fc2_pad_cols) {
  const int32_t D = 64;
  const int32_t L = 2;
  const int32_t H = 2;
  const int32_t HD = 32;
  const int32_t P = 4;
  const int32_t T_P = 2;
  const int32_t MS = 2;
  const int32_t PG = 4;  // 4x4 = 16 pos entries

  std::vector<bq8::GgufWriteKv> kvs = {
      bq8::GgufWriteKv::str("general.architecture", "biweave_qwen4_vit"),
      bq8::GgufWriteKv::str("kps.biweave.format", "fitq2_biweave_v1"),
      bq8::GgufWriteKv::str("kps.biweave.target", "q8_0"),
      bq8::GgufWriteKv::u32("biweave.hidden_size", static_cast<uint32_t>(D)),
      bq8::GgufWriteKv::u32("biweave.num_layers", static_cast<uint32_t>(L)),
      bq8::GgufWriteKv::u32("biweave.num_heads", static_cast<uint32_t>(H)),
      bq8::GgufWriteKv::u32("biweave.head_dim", static_cast<uint32_t>(HD)),
      bq8::GgufWriteKv::u32("biweave.intermediate_size", static_cast<uint32_t>(f_actual)),
      bq8::GgufWriteKv::u32("biweave.intermediate_size_padded", static_cast<uint32_t>(f_pad)),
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
    auto pe_w = make_det_vec(static_cast<size_t>(D) * 3u * T_P * P * P, 101u, 0.1f);
    bq8::GgufWriteTensor t;
    t.name = "patch_embed.proj.weight";
    t.ne = {static_cast<uint64_t>(P), static_cast<uint64_t>(P), static_cast<uint64_t>(T_P), 3u, static_cast<uint64_t>(D)};
    t.dtype = bq8::kGgufTypeBF16;
    t.bytes = to_bf16_bytes(pe_w);
    tensors.push_back(std::move(t));
  }
  tensors.push_back(make_f32_tensor("patch_embed.proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, 102u, 0.05f)));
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
  tensors.push_back(make_f32_tensor("merger.norm.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, 104u, 0.02f)));

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    const uint32_t base_s = 200u + static_cast<uint32_t>(l) * 32u;
    tensors.push_back(make_f32_tensor(pfx + "norm1.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "norm1.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 1u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attn.q_proj.weight", D, D, make_det_vec(D * D, base_s + 2u, 0.12f)));
    tensors.push_back(make_q8_tensor(pfx + "attn.k_proj.weight", D, D, make_det_vec(D * D, base_s + 3u, 0.12f)));
    tensors.push_back(make_q8_tensor(pfx + "attn.v_proj.weight", D, D, make_det_vec(D * D, base_s + 4u, 0.12f)));
    tensors.push_back(make_q8_tensor(pfx + "attn.proj.weight", D, D, make_det_vec(D * D, base_s + 5u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.q_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 6u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.k_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 7u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.v_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 8u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "attn.proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 9u, 0.03f)));
    tensors.push_back(make_f32_tensor(pfx + "norm2.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "norm2.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 10u, 0.02f)));

    // Exact zero-padded fc1 [f_pad, D] and fc1.bias [f_pad]; fc2 [D, f_pad] with optional poison in padded cols.
    auto fc1_core = make_det_vec(static_cast<size_t>(f_actual) * D, base_s + 11u, 0.12f);
    std::vector<float> fc1_w(static_cast<size_t>(f_pad) * D, 0.0f);
    std::copy(fc1_core.begin(), fc1_core.end(), fc1_w.begin());
    auto fc1_b_core = make_det_vec(static_cast<size_t>(f_actual), base_s + 12u, 0.03f);
    std::vector<float> fc1_b(static_cast<size_t>(f_pad), 0.0f);
    std::copy(fc1_b_core.begin(), fc1_b_core.end(), fc1_b.begin());
    if (poison_fc2_pad_cols && f_pad > f_actual) {
      // Poison fc1 padded tail lanes too (half-split 32-wide block test, mirroring 4304 = 134*32 + 16):
      // explicit zero-tail clamp [f_actual..f_pad) in CPU & Metal epilogue must zero these lanes!
      for (int32_t r = f_actual; r < f_pad; ++r) {
        fc1_b[static_cast<size_t>(r)] = 7.5f;
        for (int32_t c = 0; c < D; ++c) {
          fc1_w[static_cast<size_t>(r) * D + c] = 0.77f;
        }
      }
    }

    auto fc2_core = make_det_vec(static_cast<size_t>(D) * f_actual, base_s + 13u, 0.12f);
    std::vector<float> fc2_w(static_cast<size_t>(D) * f_pad, 0.0f);
    for (int32_t r = 0; r < D; ++r) {
      std::copy(fc2_core.begin() + r * f_actual, fc2_core.begin() + (r + 1) * f_actual,
                fc2_w.begin() + r * f_pad);
      if (f_pad > f_actual) {
        // Fill padded fc2 cols with non-zero values (same magnitude on both clean & poisoned
        // when f_actual % 32 != 0 so shared Q8_0 block scale on [96..112) is identical).
        const float tail_v = ((f_actual % 32) != 0) ? 0.08f : (poison_fc2_pad_cols ? 0.99f : 0.0f);
        for (int32_t c = f_actual; c < f_pad; ++c) {
          fc2_w[static_cast<size_t>(r) * f_pad + c] = tail_v;
        }
      }
    }
    tensors.push_back(make_q8_tensor(pfx + "mlp.linear_fc1.weight", f_pad, D, fc1_w));
    tensors.push_back(make_f32_tensor(pfx + "mlp.linear_fc1.bias", {static_cast<uint64_t>(f_pad)}, fc1_b));
    tensors.push_back(make_q8_tensor(pfx + "mlp.linear_fc2.weight", D, f_pad, fc2_w));
    tensors.push_back(make_f32_tensor(pfx + "mlp.linear_fc2.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, base_s + 14u, 0.03f)));
  }

  std::string err;
  const bool ok = bq8::write_biweave_gguf_v3(path, kvs, tensors, err);
  assert(ok && err.empty());
}

void test_synthetic_qwen4_vit(const std::filesystem::path& tmp_dir
#if defined(ANNUL_HAS_CATALYST_METAL)
                              , kps::keel::biweave_metal::BiweaveMetalContext& mctx
#endif
) {
  const auto vit_dir = tmp_dir / "vit_auto";
  std::filesystem::create_directories(vit_dir);
  const auto path_pad = vit_dir / "qwen4_vit_q8_0.gguf";
  const auto path_unpad = tmp_dir / "qwen4_vit_unpad.gguf";

  write_synthetic_qwen4_vit_gguf(path_pad, /*f_actual=*/96, /*f_pad=*/128, /*poison_fc2_pad_cols=*/true);
  write_synthetic_qwen4_vit_gguf(path_unpad, /*f_actual=*/96, /*f_pad=*/96, /*poison_fc2_pad_cols=*/false);

  // Auto-detect via directory path!
  bv::BiweaveQwen4HostTrunk trunk_pad, trunk_unpad;
  std::string err;
  assert(bv::load_biweave_qwen4_trunk_host(vit_dir, trunk_pad, err));
  assert(trunk_pad.is_q8_gguf);
  assert(trunk_pad.intermediate_size_padded == 128);
  assert(bv::load_biweave_qwen4_trunk_host(path_unpad, trunk_unpad, err));
  assert(trunk_unpad.intermediate_size_padded == 96);

  // Fail-closed on nonexistent path
  bv::BiweaveQwen4HostTrunk bad_trunk;
  std::string bad_err;
  assert(!bv::load_biweave_qwen4_trunk_host(tmp_dir / "does_not_exist.gguf", bad_trunk, bad_err));
  assert(!bad_trunk.is_q8_gguf);

  const auto img = make_test_image(16, 16, 7u);
  const auto clip_2d = bv::preprocess_biweave_image(img, trunk_pad.cfg, 256, 256);
  std::vector<g4::ImageBuffer> vid_frames = {make_test_image(16, 16, 7u), make_test_image(16, 16, 23u)};
  const auto clip_3d = bv::preprocess_biweave_video_frames(vid_frames, trunk_pad.cfg, 256, 256);

  std::vector<float> out_pad_2d, out_unpad_2d, out_pad_3d;
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk_pad, clip_2d, out_pad_2d, 2);
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk_unpad, clip_2d, out_unpad_2d, 2);
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk_pad, clip_3d, out_pad_3d, 2);

  // Verify K_pad invariance even with poisoned fc2 padded columns!
  const auto kpad_par = compute_parity(out_pad_2d, out_unpad_2d);
  std::printf("[PASS] synthetic Qwen4 ViT K_pad=128 vs 96 invariance: max_diff=%.3e cos=%.8f\n",
              kpad_par.max_abs_diff, kpad_par.cosine);
  assert(kpad_par.max_abs_diff < 1e-6);
  assert(kpad_par.cosine > 0.999999);

  // Also test half-split 32-wide block zero-tail (f_actual=112 = 3*32+16, f_pad=128 — mirroring 4304/4352 Block 134!)
  const auto path_half_poison = tmp_dir / "qwen4_vit_half_block_poison.gguf";
  const auto path_half_clean = tmp_dir / "qwen4_vit_half_block_clean.gguf";
  write_synthetic_qwen4_vit_gguf(path_half_poison, /*f_actual=*/112, /*f_pad=*/128, /*poison_fc2_pad_cols=*/true);
  write_synthetic_qwen4_vit_gguf(path_half_clean, /*f_actual=*/112, /*f_pad=*/128, /*poison_fc2_pad_cols=*/false);
  bv::BiweaveQwen4HostTrunk trunk_hp, trunk_hc;
  assert(bv::load_biweave_qwen4_trunk_host(path_half_poison, trunk_hp, err));
  assert(bv::load_biweave_qwen4_trunk_host(path_half_clean, trunk_hc, err));
  std::vector<float> out_hp, out_hc;
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk_hp, clip_2d, out_hp, 2);
  bv::BiweaveQwen4CpuEngine::encode_trunk(trunk_hc, clip_2d, out_hc, 2);
  const auto half_cpu_par = compute_parity(out_hp, out_hc);
  assert(half_cpu_par.max_abs_diff < 1e-6);
  std::printf("[PASS] synthetic Qwen4 ViT half-split block (112/128) zero-tail CPU guard: max_diff=%.3e\n",
              half_cpu_par.max_abs_diff);

#if defined(ANNUL_HAS_CATALYST_METAL)
  kps::keel::biweave_metal::BiweaveQwen4MetalQ8Engine gpu;
  assert(gpu.load(mctx, vit_dir, err));
  std::vector<float> gpu_2d, gpu_3d;
  assert(gpu.encode_trunk(clip_2d, gpu_2d, err));
  assert(gpu.encode_trunk(clip_3d, gpu_3d, err));
  const auto par_2d = compute_parity(out_pad_2d, gpu_2d);
  const auto par_3d = compute_parity(out_pad_3d, gpu_3d);
  std::printf("[PASS] synthetic Qwen4 ViT CPU vs Metal 2D: max_diff=%.3e cos=%.8f\n",
              par_2d.max_abs_diff, par_2d.cosine);
  std::printf("[PASS] synthetic Qwen4 ViT CPU vs Metal 3D: max_diff=%.3e cos=%.8f\n",
              par_3d.max_abs_diff, par_3d.cosine);
  assert(par_2d.max_abs_diff < 1e-3 && par_2d.cosine > 0.9999);
  assert(par_3d.max_abs_diff < 1e-3 && par_3d.cosine > 0.9999);

  kps::keel::biweave_metal::BiweaveQwen4MetalQ8Engine gpu_hp, gpu_hc;
  assert(gpu_hp.load(mctx, path_half_poison, err));
  assert(gpu_hc.load(mctx, path_half_clean, err));
  std::vector<float> gpu_out_hp, gpu_out_hc;
  assert(gpu_hp.encode_trunk(clip_2d, gpu_out_hp, err));
  assert(gpu_hc.encode_trunk(clip_2d, gpu_out_hc, err));
  const auto half_gpu_par = compute_parity(gpu_out_hp, gpu_out_hc);
  assert(half_gpu_par.max_abs_diff < 1e-6);
  std::printf("[PASS] synthetic Qwen4 ViT half-split block (112/128) zero-tail Metal guard: max_diff=%.3e\n",
              half_gpu_par.max_abs_diff);
#endif
}

// ---------------------------------------------------------------------------
// Synthetic Test 2: Qwen3-ASR AuT Q8_0 GGUF (with & without optional proj1/proj2)
// ---------------------------------------------------------------------------

void write_synthetic_qwen3_aut_gguf(const std::filesystem::path& path, bool include_native_proj) {
  const int32_t C = 16;
  const int32_t D = 64;
  const int32_t L = 2;
  const int32_t H = 2;
  const int32_t FFN = 128;
  const int32_t mel_bins = 32;  // 32 -> 16 -> 8 -> 4 => CF = 16 * 4 = 64
  const int32_t n_window = 8;   // chunk = 16 mel frames
  const int32_t n_window_infer = 32;
  const int32_t CF = C * ba::BiweaveQwen3AudioConfig::conv3_chunk_out_len(mel_bins);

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
      bq8::GgufWriteKv::boolean("biweave.has_native_proj", include_native_proj),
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

  push_bf16("conv2d1.weight", {3u, 3u, 1u, static_cast<uint64_t>(C)}, make_det_vec(C * 9u, 301u, 0.12f));
  tensors.push_back(make_f32_tensor("conv2d1.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 302u, 0.03f)));
  push_bf16("conv2d2.weight", {3u, 3u, static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, make_det_vec(C * C * 9u, 303u, 0.08f));
  tensors.push_back(make_f32_tensor("conv2d2.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 304u, 0.03f)));
  push_bf16("conv2d3.weight", {3u, 3u, static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, make_det_vec(C * C * 9u, 305u, 0.08f));
  tensors.push_back(make_f32_tensor("conv2d3.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 306u, 0.03f)));
  tensors.push_back(make_q8_tensor("conv_out.weight", D, CF, make_det_vec(D * CF, 307u, 0.12f)));

  std::vector<float> ones_d(D, 1.0f);
  tensors.push_back(make_f32_tensor("ln_post.weight", {static_cast<uint64_t>(D)}, ones_d));
  tensors.push_back(make_f32_tensor("ln_post.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, 308u, 0.02f)));

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    const uint32_t bs = 400u + static_cast<uint32_t>(l) * 32u;
    tensors.push_back(make_f32_tensor(pfx + "self_attn_layer_norm.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "self_attn_layer_norm.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 1u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.q_proj.weight", D, D, make_det_vec(D * D, bs + 2u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.q_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 3u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.k_proj.weight", D, D, make_det_vec(D * D, bs + 4u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.k_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 5u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.v_proj.weight", D, D, make_det_vec(D * D, bs + 6u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.v_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 7u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "self_attn.out_proj.weight", D, D, make_det_vec(D * D, bs + 8u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "self_attn.out_proj.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 9u, 0.02f)));
    tensors.push_back(make_f32_tensor(pfx + "final_layer_norm.weight", {static_cast<uint64_t>(D)}, ones_d));
    tensors.push_back(make_f32_tensor(pfx + "final_layer_norm.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 10u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "fc1.weight", FFN, D, make_det_vec(FFN * D, bs + 11u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "fc1.bias", {static_cast<uint64_t>(FFN)}, make_det_vec(FFN, bs + 12u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "fc2.weight", D, FFN, make_det_vec(D * FFN, bs + 13u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "fc2.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, bs + 14u, 0.02f)));
  }

  if (include_native_proj) {
    tensors.push_back(make_q8_tensor("proj1.weight", D, D, make_det_vec(D * D, 490u, 0.1f)));
    tensors.push_back(make_f32_tensor("proj1.bias", {static_cast<uint64_t>(D)}, make_det_vec(D, 491u, 0.02f)));
    tensors.push_back(make_q8_tensor("proj2.weight", 2 * D, D, make_det_vec(2 * D * D, 492u, 0.1f)));
    tensors.push_back(make_f32_tensor("proj2.bias", {static_cast<uint64_t>(2 * D)}, make_det_vec(2 * D, 493u, 0.02f)));
  }

  std::string err;
  const bool ok = bq8::write_biweave_gguf_v3(path, kvs, tensors, err);
  assert(ok && err.empty());
}

void test_synthetic_qwen3_aut(const std::filesystem::path& tmp_dir
#if defined(ANNUL_HAS_CATALYST_METAL)
                              , kps::keel::biweave_metal::BiweaveMetalContext& mctx
#endif
) {
  const auto p_with = tmp_dir / "qwen3_aut_with_proj.gguf";
  const auto p_clean = tmp_dir / "qwen3_aut_clean.gguf";
  write_synthetic_qwen3_aut_gguf(p_with, true);
  write_synthetic_qwen3_aut_gguf(p_clean, false);

  ba::BiweaveQwen3AudioCpuModel m_with, m_clean;
  std::string err;
  assert(ba::load_biweave_qwen3_audio_cpu_model(p_with, m_with, err));
  assert(m_with.is_q8_gguf && m_with.ignored_native_proj_count == 4u);
  assert(ba::load_biweave_qwen3_audio_cpu_model(p_clean, m_clean, err));
  assert(m_clean.is_q8_gguf && m_clean.ignored_native_proj_count == 0u);

  const int32_t mel_frames = 40;  // 2 full chunks (16+16) + 1 partial chunk (8)
  const auto mel = make_det_vec(static_cast<size_t>(m_clean.cfg.num_mel_bins) * mel_frames, 555u, 0.8f);
  std::vector<float> out_with, out_clean;
  int32_t n_with = 0, n_clean = 0;
  assert(ba::biweave_qwen3_audio_forward_cpu(m_with, mel, mel_frames, out_with, n_with, err));
  assert(ba::biweave_qwen3_audio_forward_cpu(m_clean, mel, mel_frames, out_clean, n_clean, err));
  assert(n_with == n_clean && n_clean > 0);
  const auto proj_par = compute_parity(out_with, out_clean);
  assert(proj_par.max_abs_diff == 0.0);
  std::printf("[PASS] synthetic Qwen3 AuT strict trunk (with vs without optional proj1/proj2): exact 0.0 diff\n");

#if defined(ANNUL_HAS_CATALYST_METAL)
  kps::keel::biweave_metal::BiweaveQwen3AudioMetalQ8Engine gpu;
  assert(gpu.load(mctx, p_clean, err));
  std::vector<float> gpu_out;
  int32_t n_gpu = 0;
  assert(gpu.forward(mel, mel_frames, gpu_out, n_gpu, err));
  assert(n_gpu == n_clean);
  const auto par = compute_parity(out_clean, gpu_out);
  std::printf("[PASS] synthetic Qwen3 AuT CPU vs Metal: max_diff=%.3e cos=%.8f\n",
              par.max_abs_diff, par.cosine);
  assert(par.max_abs_diff < 1e-3 && par.cosine > 0.9999);
#endif
}

// ---------------------------------------------------------------------------
// Synthetic Test 3: AST AudioSet Q8_0 GGUF (embedded id2label, CPU vs Metal)
// ---------------------------------------------------------------------------

void test_synthetic_ast(const std::filesystem::path& tmp_dir
#if defined(ANNUL_HAS_CATALYST_METAL)
                        , kps::keel::biweave_metal::BiweaveMetalContext& mctx
#endif
) {
  const auto ast_dir = tmp_dir / "ast_auto";
  std::filesystem::create_directories(ast_dir);
  const auto p_ast = ast_dir / "ast_q8_0.gguf";

  const int32_t H = 64;
  const int32_t L = 2;
  const int32_t heads = 2;
  const int32_t FFN = 128;
  const int32_t P = 4;
  const int32_t f_stride = 4;
  const int32_t t_stride = 4;
  const int32_t max_len = 16;
  const int32_t mel_bins = 16;
  const int32_t C = 8;
  const int32_t S = (mel_bins / P) * (max_len / P) + 2;  // 4*4 + 2 = 18

  std::vector<std::string> labels = {"Speech", "Music", "Dog", "Cat", "Car", "Rain", "Bell", "Wind"};
  std::vector<bq8::GgufWriteKv> kvs = {
      bq8::GgufWriteKv::str("general.architecture", "biweave_ast"),
      bq8::GgufWriteKv::str("kps.biweave.format", "fitq2_biweave_v1"),
      bq8::GgufWriteKv::str("kps.biweave.target", "q8_0"),
      bq8::GgufWriteKv::u32("biweave.hidden_size", static_cast<uint32_t>(H)),
      bq8::GgufWriteKv::u32("biweave.num_hidden_layers", static_cast<uint32_t>(L)),
      bq8::GgufWriteKv::u32("biweave.num_attention_heads", static_cast<uint32_t>(heads)),
      bq8::GgufWriteKv::u32("biweave.intermediate_size", static_cast<uint32_t>(FFN)),
      bq8::GgufWriteKv::u32("biweave.patch_size", static_cast<uint32_t>(P)),
      bq8::GgufWriteKv::u32("biweave.frequency_stride", static_cast<uint32_t>(f_stride)),
      bq8::GgufWriteKv::u32("biweave.time_stride", static_cast<uint32_t>(t_stride)),
      bq8::GgufWriteKv::u32("biweave.max_length", static_cast<uint32_t>(max_len)),
      bq8::GgufWriteKv::u32("biweave.num_mel_bins", static_cast<uint32_t>(mel_bins)),
      bq8::GgufWriteKv::u32("biweave.num_labels", static_cast<uint32_t>(C)),
      bq8::GgufWriteKv::f32("biweave.layer_norm_eps", 1e-12f),
      bq8::GgufWriteKv::f32("biweave.norm_mean", -4.2677393f),
      bq8::GgufWriteKv::f32("biweave.norm_std", 4.5689974f),
      bq8::GgufWriteKv::str_arr("biweave.id2label", labels),
  };

  std::vector<bq8::GgufWriteTensor> tensors;
  std::vector<float> ones_h(H, 1.0f);
  const std::string emb = "audio_spectrogram_transformer.embeddings.";
  tensors.push_back(make_f32_tensor(emb + "cls_token", {static_cast<uint64_t>(H), 1u, 1u}, make_det_vec(H, 601u, 0.1f)));
  tensors.push_back(make_f32_tensor(emb + "distillation_token", {static_cast<uint64_t>(H), 1u, 1u}, make_det_vec(H, 602u, 0.1f)));
  tensors.push_back(make_f32_tensor(emb + "patch_embeddings.projection.weight",
                                    {static_cast<uint64_t>(P), static_cast<uint64_t>(P), 1u, static_cast<uint64_t>(H)},
                                    make_det_vec(static_cast<size_t>(H) * P * P, 603u, 0.1f)));
  tensors.push_back(make_f32_tensor(emb + "patch_embeddings.projection.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, 604u, 0.02f)));
  tensors.push_back(make_f32_tensor(emb + "position_embeddings", {static_cast<uint64_t>(H), static_cast<uint64_t>(S), 1u}, make_det_vec(static_cast<size_t>(S) * H, 605u, 0.05f)));
  tensors.push_back(make_f32_tensor("audio_spectrogram_transformer.layernorm.weight", {static_cast<uint64_t>(H)}, ones_h));
  tensors.push_back(make_f32_tensor("audio_spectrogram_transformer.layernorm.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, 606u, 0.02f)));
  tensors.push_back(make_f32_tensor("classifier.layernorm.weight", {static_cast<uint64_t>(H)}, ones_h));
  tensors.push_back(make_f32_tensor("classifier.layernorm.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, 607u, 0.02f)));
  tensors.push_back(make_f32_tensor("classifier.dense.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(C)}, make_det_vec(static_cast<size_t>(C) * H, 608u, 0.12f)));
  tensors.push_back(make_f32_tensor("classifier.dense.bias", {static_cast<uint64_t>(C)}, make_det_vec(C, 609u, 0.02f)));

  for (int32_t l = 0; l < L; ++l) {
    const std::string pfx = "audio_spectrogram_transformer.encoder.layer." + std::to_string(l) + ".";
    const uint32_t bs = 700u + static_cast<uint32_t>(l) * 32u;
    tensors.push_back(make_f32_tensor(pfx + "layernorm_before.weight", {static_cast<uint64_t>(H)}, ones_h));
    tensors.push_back(make_f32_tensor(pfx + "layernorm_before.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 1u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attention.attention.query.weight", H, H, make_det_vec(H * H, bs + 2u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "attention.attention.query.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 3u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attention.attention.key.weight", H, H, make_det_vec(H * H, bs + 4u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "attention.attention.key.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 5u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attention.attention.value.weight", H, H, make_det_vec(H * H, bs + 6u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "attention.attention.value.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 7u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "attention.output.dense.weight", H, H, make_det_vec(H * H, bs + 8u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "attention.output.dense.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 9u, 0.02f)));
    tensors.push_back(make_f32_tensor(pfx + "layernorm_after.weight", {static_cast<uint64_t>(H)}, ones_h));
    tensors.push_back(make_f32_tensor(pfx + "layernorm_after.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 10u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "intermediate.dense.weight", FFN, H, make_det_vec(FFN * H, bs + 11u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "intermediate.dense.bias", {static_cast<uint64_t>(FFN)}, make_det_vec(FFN, bs + 12u, 0.02f)));
    tensors.push_back(make_q8_tensor(pfx + "output.dense.weight", H, FFN, make_det_vec(H * FFN, bs + 13u, 0.12f)));
    tensors.push_back(make_f32_tensor(pfx + "output.dense.bias", {static_cast<uint64_t>(H)}, make_det_vec(H, bs + 14u, 0.02f)));
  }

  std::string err;
  assert(bq8::write_biweave_gguf_v3(p_ast, kvs, tensors, err));

  ast::AstAudioTagger tagger;
  assert(tagger.load(ast_dir.string(), err));
  assert(tagger.loaded() && tagger.is_q8_gguf());
  assert(tagger.config().num_labels == C && tagger.config().id2label[0] == "Speech");

  const auto fbank = make_det_vec(static_cast<size_t>(max_len) * mel_bins, 888u, 0.5f);
  std::vector<float> cpu_logits;
  assert(tagger.forward_features(fbank, cpu_logits, err));

#if defined(ANNUL_HAS_CATALYST_METAL)
  kps::keel::biweave_metal::BiweaveAstMetalQ8Engine gpu;
  assert(gpu.load(mctx, ast_dir, err));
  std::vector<float> gpu_logits;
  assert(gpu.forward_features(fbank, gpu_logits, err));
  const auto par = compute_parity(cpu_logits, gpu_logits);
  std::printf("[PASS] synthetic AST CPU vs Metal: max_diff=%.3e cos=%.8f\n",
              par.max_abs_diff, par.cosine);
  assert(par.max_abs_diff < 1e-3 && par.cosine > 0.9999);
#endif
}

// ---------------------------------------------------------------------------
// Real-Weight Parity & Latency Benchmark (when /tmp/biweave-local/q8_0 exists)
// ---------------------------------------------------------------------------

void run_real_weight_benchmarks(
#if defined(ANNUL_HAS_CATALYST_METAL)
    kps::keel::biweave_metal::BiweaveMetalContext& mctx
#endif
) {
  const char* env_dir = std::getenv("ANNUL_BIWEAVE_Q8_DIR");
  const std::filesystem::path base = (env_dir && *env_dir) ? std::filesystem::path(env_dir)
                                                           : std::filesystem::path("/tmp/biweave-local/q8_0");
  const auto vit_path = base / "qwen4_vit_q8_0.gguf";
  const auto aut_path = base / "qwen3_aut_q8_0.gguf";
  const auto ast_path = base / "ast_q8_0.gguf";

  std::error_code ec;
  if (!std::filesystem::is_regular_file(vit_path, ec) &&
      !std::filesystem::is_regular_file(aut_path, ec) &&
      !std::filesystem::is_regular_file(ast_path, ec)) {
    std::printf("[SKIP] real-weight Q8_0 GGUF benchmark (%s not present)\n", base.string().c_str());
    return;
  }

  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  std::printf("\n=== Biweave Lean Q8_0 Real-Weight Parity & Latency Benchmark ===\n");
#if defined(ANNUL_HAS_CATALYST_METAL)
  std::printf("Metal Device: %s\n", mctx.device_name().c_str());
#endif

  // 1. Qwen4 ViT (144-tok = 384x384 & 384-tok = 512x768)
  if (std::filesystem::is_regular_file(vit_path, ec)) {
    std::string err;
    bv::BiweaveQwen4HostTrunk cpu_trunk;
    assert(bv::load_biweave_qwen4_trunk_host(vit_path, cpu_trunk, err));
    assert(cpu_trunk.is_q8_gguf && cpu_trunk.intermediate_size_padded == 4352);

#if defined(ANNUL_HAS_CATALYST_METAL)
    kps::keel::biweave_metal::BiweaveQwen4MetalQ8Engine gpu_vit;
    assert(gpu_vit.load(mctx, vit_path, err));
#endif

    struct VitCase {
      const char* label;
      uint32_t w;
      uint32_t h;
      int32_t expect_toks;
    };
    const VitCase cases[] = {
        {"144-tok (384x384, S=576)", 384u, 384u, 144},
        {"384-tok (768x512, S=1536)", 768u, 512u, 384},
    };
    for (const auto& tc : cases) {
      const auto img = make_test_image(tc.w, tc.h, 42u);
      const int64_t px = static_cast<int64_t>(tc.w) * tc.h;
      const auto clip = bv::preprocess_biweave_image(img, cpu_trunk.cfg, px, px);
      assert(clip.num_merged_tokens == tc.expect_toks);

      std::vector<float> cpu_out;
      const auto t_c0 = std::chrono::steady_clock::now();
      bv::BiweaveQwen4CpuEngine::encode_trunk(cpu_trunk, clip, cpu_out, 0);
      const double cpu_ms = ms_since(t_c0);

#if defined(ANNUL_HAS_CATALYST_METAL)
      std::vector<float> gpu_out;
      assert(gpu_vit.encode_trunk(clip, gpu_out, err));  // warmup
      constexpr int kIters = 3;
      const auto t_g0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kIters; ++i) {
        assert(gpu_vit.encode_trunk(clip, gpu_out, err));
      }
      const double gpu_ms = ms_since(t_g0) / static_cast<double>(kIters);
      const auto par = compute_parity(cpu_out, gpu_out);
      std::printf("[REAL] Qwen4 ViT %-26s | CPU=%7.2f ms | Metal=%6.2f ms (%.2fx) | max_diff=%.3e | cos=%.7f\n",
                  tc.label, cpu_ms, gpu_ms, cpu_ms / std::max(0.01, gpu_ms), par.max_abs_diff, par.cosine);
      assert(par.cosine > 0.9999);
#else
      std::printf("[REAL] Qwen4 ViT %-26s | CPU=%7.2f ms\n", tc.label, cpu_ms);
#endif
    }
  }

  // 2. Qwen3-ASR AuT (8.0s / 800 mel frames / 104 tokens)
  if (std::filesystem::is_regular_file(aut_path, ec)) {
    std::string err;
    ba::BiweaveQwen3AudioCpuModel cpu_aut;
    assert(ba::load_biweave_qwen3_audio_cpu_model(aut_path, cpu_aut, err));
    assert(cpu_aut.is_q8_gguf);
    assert(cpu_aut.bound_tensor_count == 393u);

    const auto pcm = make_test_pcm(8u * 16000u + 160u);
    auto mel = ba::compute_whisper_log_mel_128(pcm, cpu_aut.cfg);
    // Pin exact 800 mel frames = 8.0s = 104 tokens
    const int32_t target_frames = 800;
    std::vector<float> mel_800(static_cast<size_t>(cpu_aut.cfg.num_mel_bins) * target_frames, 0.0f);
    const int32_t copy_f = std::min(mel.num_frames, target_frames);
    for (int32_t f = 0; f < cpu_aut.cfg.num_mel_bins; ++f) {
      std::memcpy(mel_800.data() + static_cast<size_t>(f) * target_frames,
                  mel.data.data() + static_cast<size_t>(f) * mel.num_frames,
                  static_cast<size_t>(copy_f) * sizeof(float));
    }

    std::vector<float> cpu_out;
    int32_t n_cpu = 0;
    const auto t_c0 = std::chrono::steady_clock::now();
    assert(ba::biweave_qwen3_audio_forward_cpu(cpu_aut, mel_800, target_frames, cpu_out, n_cpu, err));
    const double cpu_ms = ms_since(t_c0);
    assert(n_cpu == 104);

#if defined(ANNUL_HAS_CATALYST_METAL)
    kps::keel::biweave_metal::BiweaveQwen3AudioMetalQ8Engine gpu_aut;
    assert(gpu_aut.load(mctx, aut_path, err));
    std::vector<float> gpu_out;
    int32_t n_gpu = 0;
    assert(gpu_aut.forward(mel_800, target_frames, gpu_out, n_gpu, err));  // warmup
    constexpr int kIters = 3;
    const auto t_g0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      assert(gpu_aut.forward(mel_800, target_frames, gpu_out, n_gpu, err));
    }
    const double gpu_ms = ms_since(t_g0) / static_cast<double>(kIters);
    assert(n_gpu == 104);
    const auto par = compute_parity(cpu_out, gpu_out);
    std::printf("[REAL] Qwen3 AuT 8.0s (800 mel -> 104 tok)   | CPU=%7.2f ms | Metal=%6.2f ms (%.2fx) | max_diff=%.3e | cos=%.7f\n",
                cpu_ms, gpu_ms, cpu_ms / std::max(0.01, gpu_ms), par.max_abs_diff, par.cosine);
    assert(par.cosine > 0.9999);
#else
    std::printf("[REAL] Qwen3 AuT 8.0s (800 mel -> 104 tok)   | CPU=%7.2f ms\n", cpu_ms);
#endif
  }

  // 3. AST AudioSet (10.0s clip -> 1024 mel frames -> 527 logits)
  if (std::filesystem::is_regular_file(ast_path, ec)) {
    std::string err;
    ast::AstAudioTagger cpu_ast;
    assert(cpu_ast.load(ast_path.string(), err));
    assert(cpu_ast.loaded() && cpu_ast.is_q8_gguf());
    assert(cpu_ast.config().num_labels == 527);

    const auto pcm = make_test_pcm(10u * 16000u);
    std::vector<float> fbank;
    cpu_ast.extract_features(pcm, fbank);

    std::vector<float> cpu_logits;
    const auto t_c0 = std::chrono::steady_clock::now();
    assert(cpu_ast.forward_features(fbank, cpu_logits, err));
    const double cpu_ms = ms_since(t_c0);

#if defined(ANNUL_HAS_CATALYST_METAL)
    kps::keel::biweave_metal::BiweaveAstMetalQ8Engine gpu_ast;
    assert(gpu_ast.load(mctx, ast_path, err));
    std::vector<float> gpu_logits;
    assert(gpu_ast.forward_features(fbank, gpu_logits, err));  // warmup
    constexpr int kIters = 3;
    const auto t_g0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      assert(gpu_ast.forward_features(fbank, gpu_logits, err));
    }
    const double gpu_ms = ms_since(t_g0) / static_cast<double>(kIters);
    const auto par = compute_parity(cpu_logits, gpu_logits);
    std::printf("[REAL] AST AudioSet 10s (S=1214 -> 527 cls)  | CPU=%7.2f ms | Metal=%6.2f ms (%.2fx) | max_diff=%.3e | cos=%.7f\n",
                cpu_ms, gpu_ms, cpu_ms / std::max(0.01, gpu_ms), par.max_abs_diff, par.cosine);
    assert(par.cosine > 0.9999);
#else
    std::printf("[REAL] AST AudioSet 10s (S=1214 -> 527 cls)  | CPU=%7.2f ms\n", cpu_ms);
#endif
  }
}

}  // namespace

int main() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_biweave_q8_runtime_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);

#if defined(ANNUL_HAS_CATALYST_METAL)
  kps::keel::biweave_metal::BiweaveMetalContext mctx;
  std::string merr;
  assert(mctx.init(merr));
  std::printf("[PASS] BiweaveMetalContext initialized on %s\n", mctx.device_name().c_str());

  // Also verify metal_biweave_q8.metal compiles cleanly with the entire keel/src/metal directory!
  {
    kps::keel::catalyst_metal::MetalModule full_mod;
    assert(full_mod.load_default_directory(mctx.device(), merr));
    assert(full_mod.find("k_metal_bw_q8_gemm_wmma") != nullptr);
    std::printf("[PASS] MetalModule::load_default_directory compiled %zu kernels cleanly\n",
                full_mod.kernel_count());
  }

  test_synthetic_qwen4_vit(tmp_dir, mctx);
  test_synthetic_qwen3_aut(tmp_dir, mctx);
  test_synthetic_ast(tmp_dir, mctx);
  run_real_weight_benchmarks(mctx);
#else
  test_synthetic_qwen4_vit(tmp_dir);
  test_synthetic_qwen3_aut(tmp_dir);
  test_synthetic_ast(tmp_dir);
  run_real_weight_benchmarks();
#endif

  std::filesystem::remove_all(tmp_dir, ec);
  std::puts("\nALL BIWEAVE Q8 RUNTIME TESTS PASSED.");
  return 0;
}
