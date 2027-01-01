// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Track-2 Shared Audio Trunk Loader,
// GPU Slab Layout, Clean-Room CPU Reference Engine, and Per-LLM Audio Projector (`audio_proj`).
//
// Strict 393-tensor trunk contract (`Qwen/Qwen3-ASR-1.7B` `thinker.audio_tower.*`):
//   - Binds 393 canonical BF16 tensors (~599.6 MiB):
//       * conv2d1.{weight [480,1,3,3], bias [480]}
//       * conv2d2.{weight [480,480,3,3], bias [480]}
//       * conv2d3.{weight [480,480,3,3], bias [480]}
//       * conv_out.weight [1024, 7680] (no bias)
//       * 24 x 16 block tensors: self_attn_layer_norm.{w,b}, self_attn.{q,k,v,out}_proj.{w,b},
//         final_layer_norm.{w,b}, fc1.{w,b}, fc2.{w,b}
//       * ln_post.{weight [1024], bias [1024]}
//   - Explicitly ignores the 4 native Qwen3-ASR `proj{1,2}.{weight,bias}` tensors so
//     per-LLM `audio_proj` (`Linear(1024 -> llm_hidden) -> erf GELU -> Linear -> RMSNorm`)
//     replaces them cleanly across Muse Glimmer 1.5 (H=6656) and oss120b (H=2880).

#pragma once

#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_qwen3_audio_config.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace kps::keel::biweave_audio {

using kps::keel::biweave_vision::detail::bf16_to_f32;
using kps::keel::biweave_vision::detail::gelu_exact_erf;
using kps::keel::biweave_vision::detail::load_le16;

struct BiweaveQwen3AudioLayerPtrs {
  uint64_t ln1_w = 0, ln1_b = 0;
  uint64_t q_w = 0, q_b = 0;
  uint64_t k_w = 0, k_b = 0;
  uint64_t v_w = 0, v_b = 0;
  uint64_t o_w = 0, o_b = 0;
  uint64_t ln2_w = 0, ln2_b = 0;
  uint64_t fc1_w = 0, fc1_b = 0;
  uint64_t fc2_w = 0, fc2_b = 0;
};

struct BiweaveQwen3AudioWeightsLayout {
  BiweaveQwen3AudioConfig cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15();
  uint64_t slab_base_va = 0;
  size_t total_bytes = 0;
  size_t bound_tensor_count = 0;
  size_t ignored_native_proj_count = 0;

  uint64_t conv1_w = 0, conv1_b = 0;
  uint64_t conv2_w = 0, conv2_b = 0;
  uint64_t conv3_w = 0, conv3_b = 0;
  uint64_t conv_out_w = 0;
  uint64_t ln_post_w = 0, ln_post_b = 0;
  std::array<BiweaveQwen3AudioLayerPtrs, 24> layers{};
};

namespace audio_detail {

inline const MuseTensorView* find_audio_tensor(
    const MuseSafetensorsArchive& archive,
    std::string_view bare_name) {
  std::string full = "thinker.audio_tower.";
  full.append(bare_name);
  if (const auto* tv = archive.find(full)) return tv;
  return archive.find(bare_name);
}

inline bool expect_bf16_shape(
    const MuseTensorView* tv,
    std::string_view name,
    std::initializer_list<int64_t> expected,
    std::string& err) {
  if (tv == nullptr || tv->data == nullptr) {
    err = "BiweaveQwen3Audio: missing tensor `" + std::string(name) + "`";
    return false;
  }
  if (tv->dtype != MuseTensorDtype::BF16) {
    err = "BiweaveQwen3Audio: expected BF16 for `" + std::string(name) + "`";
    return false;
  }
  if (tv->shape.size() != expected.size()) {
    err = "BiweaveQwen3Audio: rank mismatch on `" + std::string(name) + "`";
    return false;
  }
  size_t i = 0;
  size_t elems = 1;
  for (int64_t d : expected) {
    if (tv->shape[i++] != d) {
      err = "BiweaveQwen3Audio: shape mismatch on `" + std::string(name) + "`";
      return false;
    }
    elems *= static_cast<size_t>(d);
  }
  if (tv->n_bytes != elems * 2u) {
    err = "BiweaveQwen3Audio: byte size mismatch on `" + std::string(name) + "`";
    return false;
  }
  return true;
}

inline void load_bf16_vec(const MuseTensorView* tv, std::vector<float>& out) {
  const size_t n = tv->n_bytes / 2u;
  out.resize(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = bf16_to_f32(load_le16(tv->data + i * 2u));
  }
}

inline void layer_norm_rows(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double sum = 0.0;
    for (int32_t c = 0; c < dim; ++c) sum += static_cast<double>(xr[c]);
    const double mean = sum / static_cast<double>(dim);
    double var = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double d = static_cast<double>(xr[c]) - mean;
      var += d * d;
    }
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps)));
    const float mf = static_cast<float>(mean);
    for (int32_t c = 0; c < dim; ++c) {
      yr[c] = (xr[c] - mf) * inv_std * w[c] + b[c];
    }
  }
}

inline void linear_f32(
    const float* x,   // [N, K]
    const float* w,   // [M, K]
    const float* b,   // [M] or nullptr
    float* y,         // [N, M]
    int32_t N,
    int32_t M,
    int32_t K) {
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const unsigned n_threads = std::min<unsigned>(hw, static_cast<unsigned>(std::max<int32_t>(1, N)));
  auto worker = [&](int32_t r0, int32_t r1) {
    for (int32_t r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(K);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(M);
      for (int32_t m = 0; m < M; ++m) {
        const float* wm = w + static_cast<size_t>(m) * static_cast<size_t>(K);
        float acc = (b != nullptr) ? b[m] : 0.0f;
        int32_t k = 0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (; k + 4 <= K; k += 4) {
          a0 += xr[k] * wm[k];
          a1 += xr[k + 1] * wm[k + 1];
          a2 += xr[k + 2] * wm[k + 2];
          a3 += xr[k + 3] * wm[k + 3];
        }
        acc += (a0 + a1) + (a2 + a3);
        for (; k < K; ++k) acc += xr[k] * wm[k];
        yr[m] = acc;
      }
    }
  };
  if (n_threads <= 1u || static_cast<int64_t>(N) * static_cast<int64_t>(M) * static_cast<int64_t>(K) < 500000) {
    worker(0, N);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(n_threads);
  const int32_t chunk = (N + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
  for (unsigned t = 0; t < n_threads; ++t) {
    const int32_t r0 = static_cast<int32_t>(t) * chunk;
    const int32_t r1 = std::min(N, r0 + chunk);
    if (r0 < r1) pool.emplace_back(worker, r0, r1);
  }
  for (auto& th : pool) th.join();
}

// Conv2d(k=3, stride=2, pad=1) + exact erf GELU on [B, C_in, H_in, W_in] -> [B, C_out, H_out, W_out].
inline void conv2d_k3_s2_p1_gelu(
    const float* x,
    const float* w,  // [C_out, C_in, 3, 3]
    const float* b,  // [C_out]
    float* y,
    int32_t B,
    int32_t C_in,
    int32_t C_out,
    int32_t H_in,
    int32_t W_in) {
  const int32_t H_out = (H_in - 1) / 2 + 1;
  const int32_t W_out = (W_in - 1) / 2 + 1;
  const size_t in_hw = static_cast<size_t>(H_in) * static_cast<size_t>(W_in);
  const size_t out_hw = static_cast<size_t>(H_out) * static_cast<size_t>(W_out);
  const size_t w_stride_oc = static_cast<size_t>(C_in) * 9u;

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const unsigned n_threads = std::min<unsigned>(hw, static_cast<unsigned>(std::max<int32_t>(1, C_out)));

  auto worker = [&](int32_t oc0, int32_t oc1) {
    for (int32_t n = 0; n < B; ++n) {
      const float* xn = x + static_cast<size_t>(n) * static_cast<size_t>(C_in) * in_hw;
      float* yn = y + static_cast<size_t>(n) * static_cast<size_t>(C_out) * out_hw;
      for (int32_t oc = oc0; oc < oc1; ++oc) {
        const float* woc = w + static_cast<size_t>(oc) * w_stride_oc;
        float* yoc = yn + static_cast<size_t>(oc) * out_hw;
        const float bias = b[oc];
        for (int32_t oh = 0; oh < H_out; ++oh) {
          const int32_t ih_base = oh * 2 - 1;
          for (int32_t ow = 0; ow < W_out; ++ow) {
            const int32_t iw_base = ow * 2 - 1;
            float acc = bias;
            for (int32_t ic = 0; ic < C_in; ++ic) {
              const float* xic = xn + static_cast<size_t>(ic) * in_hw;
              const float* wic = woc + static_cast<size_t>(ic) * 9u;
              for (int32_t kh = 0; kh < 3; ++kh) {
                const int32_t ih = ih_base + kh;
                if (ih < 0 || ih >= H_in) continue;
                const float* xrow = xic + static_cast<size_t>(ih) * static_cast<size_t>(W_in);
                const float* wrow = wic + static_cast<size_t>(kh) * 3u;
                for (int32_t kw = 0; kw < 3; ++kw) {
                  const int32_t iw = iw_base + kw;
                  if (iw < 0 || iw >= W_in) continue;
                  acc += xrow[iw] * wrow[kw];
                }
              }
            }
            yoc[static_cast<size_t>(oh) * static_cast<size_t>(W_out) + static_cast<size_t>(ow)] =
                gelu_exact_erf(acc);
          }
        }
      }
    }
  };

  if (n_threads <= 1u) {
    worker(0, C_out);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(n_threads);
  const int32_t chunk = (C_out + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
  for (unsigned t = 0; t < n_threads; ++t) {
    const int32_t oc0 = static_cast<int32_t>(t) * chunk;
    const int32_t oc1 = std::min(C_out, oc0 + chunk);
    if (oc0 < oc1) pool.emplace_back(worker, oc0, oc1);
  }
  for (auto& th : pool) th.join();
}

}  // namespace audio_detail

// Validates all 393 canonical BF16 tensors and computes contiguous 256B-aligned GPU slab layout.
[[nodiscard]] inline bool plan_biweave_qwen3_audio_weights(
    const MuseSafetensorsArchive& archive,
    uint64_t slab_base_va,
    BiweaveQwen3AudioWeightsLayout& out,
    std::string& err,
    const BiweaveQwen3AudioConfig& cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
  out = BiweaveQwen3AudioWeightsLayout{};
  out.cfg = cfg;
  out.slab_base_va = slab_base_va;
  size_t cur = 0;
  auto align256 = [](size_t v) noexcept -> size_t { return (v + 255u) & ~size_t{255u}; };

  auto bind = [&](std::string_view bare, std::initializer_list<int64_t> shape, uint64_t& dst_va) -> bool {
    const auto* tv = audio_detail::find_audio_tensor(archive, bare);
    if (!audio_detail::expect_bf16_shape(tv, bare, shape, err)) return false;
    dst_va = slab_base_va + static_cast<uint64_t>(cur);
    cur = align256(cur + tv->n_bytes);
    out.bound_tensor_count += 1;
    return true;
  };

  const int64_t C = cfg.downsample_hidden_size;
  const int64_t D = cfg.d_model;
  const int64_t F = cfg.encoder_ffn_dim;
  const int64_t ConvIn = cfg.conv_out_in_features();

  if (!bind("conv2d1.weight", {C, 1, 3, 3}, out.conv1_w)) return false;
  if (!bind("conv2d1.bias", {C}, out.conv1_b)) return false;
  if (!bind("conv2d2.weight", {C, C, 3, 3}, out.conv2_w)) return false;
  if (!bind("conv2d2.bias", {C}, out.conv2_b)) return false;
  if (!bind("conv2d3.weight", {C, C, 3, 3}, out.conv3_w)) return false;
  if (!bind("conv2d3.bias", {C}, out.conv3_b)) return false;
  if (!bind("conv_out.weight", {D, ConvIn}, out.conv_out_w)) return false;

  for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
    auto& lp = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";
    if (!bind(pfx + "self_attn_layer_norm.weight", {D}, lp.ln1_w)) return false;
    if (!bind(pfx + "self_attn_layer_norm.bias", {D}, lp.ln1_b)) return false;
    if (!bind(pfx + "self_attn.q_proj.weight", {D, D}, lp.q_w)) return false;
    if (!bind(pfx + "self_attn.q_proj.bias", {D}, lp.q_b)) return false;
    if (!bind(pfx + "self_attn.k_proj.weight", {D, D}, lp.k_w)) return false;
    if (!bind(pfx + "self_attn.k_proj.bias", {D}, lp.k_b)) return false;
    if (!bind(pfx + "self_attn.v_proj.weight", {D, D}, lp.v_w)) return false;
    if (!bind(pfx + "self_attn.v_proj.bias", {D}, lp.v_b)) return false;
    if (!bind(pfx + "self_attn.out_proj.weight", {D, D}, lp.o_w)) return false;
    if (!bind(pfx + "self_attn.out_proj.bias", {D}, lp.o_b)) return false;
    if (!bind(pfx + "final_layer_norm.weight", {D}, lp.ln2_w)) return false;
    if (!bind(pfx + "final_layer_norm.bias", {D}, lp.ln2_b)) return false;
    if (!bind(pfx + "fc1.weight", {F, D}, lp.fc1_w)) return false;
    if (!bind(pfx + "fc1.bias", {F}, lp.fc1_b)) return false;
    if (!bind(pfx + "fc2.weight", {D, F}, lp.fc2_w)) return false;
    if (!bind(pfx + "fc2.bias", {D}, lp.fc2_b)) return false;
  }

  if (!bind("ln_post.weight", {D}, out.ln_post_w)) return false;
  if (!bind("ln_post.bias", {D}, out.ln_post_b)) return false;

  for (const char* native : {"proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias"}) {
    if (audio_detail::find_audio_tensor(archive, native) != nullptr) {
      out.ignored_native_proj_count += 1;
    }
  }

  out.total_bytes = cur;
  if (out.bound_tensor_count != 393u) {
    err = "BiweaveQwen3Audio: expected 393 bound tensors, got " + std::to_string(out.bound_tensor_count);
    return false;
  }
  return true;
}

struct BiweaveQwen3AudioCpuLayer {
  std::vector<float> ln1_w, ln1_b;
  std::vector<float> q_w, q_b;
  std::vector<float> k_w, k_b;
  std::vector<float> v_w, v_b;
  std::vector<float> o_w, o_b;
  std::vector<float> ln2_w, ln2_b;
  std::vector<float> fc1_w, fc1_b;
  std::vector<float> fc2_w, fc2_b;
};

struct BiweaveQwen3AudioQ8Layer {
  std::vector<float> ln1_w, ln1_b;
  biweave_q8::Q8MatrixView q_w, k_w, v_w, o_w;
  std::vector<float> q_b, k_b, v_b, o_b;
  std::vector<float> ln2_w, ln2_b;
  biweave_q8::Q8MatrixView fc1_w, fc2_w;
  std::vector<float> fc1_b, fc2_b;
};

struct BiweaveQwen3AudioCpuModel {
  BiweaveQwen3AudioConfig cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15();
  std::shared_ptr<biweave_q8::BiweaveGgufArchive> gguf_archive;
  bool is_q8_gguf = false;
  std::vector<float> conv1_w, conv1_b;
  std::vector<float> conv2_w, conv2_b;
  std::vector<float> conv3_w, conv3_b;
  std::vector<float> conv_out_w;
  biweave_q8::Q8MatrixView conv_out_q8;
  std::vector<float> ln_post_w, ln_post_b;
  std::vector<float> pos_embed_table;  // [max_source_positions, d_model]
  std::vector<BiweaveQwen3AudioCpuLayer> layers;
  std::vector<BiweaveQwen3AudioQ8Layer> q8_layers;
  size_t bound_tensor_count = 0;
  size_t ignored_native_proj_count = 0;
  size_t trunk_bf16_bytes = 0;
};

[[nodiscard]] inline std::filesystem::path resolve_biweave_audio_trunk_path(
    const std::filesystem::path& path) {
  return biweave_q8::resolve_biweave_path(
      path,
      {
          "qwen3_aut_q8_0.gguf",
          "biweave_qwen3_audio_trunk.gguf",
          "biweave_qwen3_audio_trunk.safetensors",
          "model.safetensors",
      });
}

[[nodiscard]] inline bool load_biweave_qwen3_audio_cpu_gguf(
    const std::filesystem::path& gguf_path,
    BiweaveQwen3AudioCpuModel& out,
    std::string& err,
    const BiweaveQwen3AudioConfig& cfg_in = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
  out = BiweaveQwen3AudioCpuModel{};
  out.cfg = cfg_in;
  out.gguf_archive = std::make_shared<biweave_q8::BiweaveGgufArchive>();
  if (!out.gguf_archive->open(gguf_path, err)) return false;
  if (!out.gguf_archive->validate_biweave_header(biweave_q8::BiweaveArchKind::Qwen3Aut, err)) {
    return false;
  }

  const auto& ar = *out.gguf_archive;
  auto& cfg = out.cfg;
  if (auto v = ar.get_u32("biweave.d_model")) cfg.d_model = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.encoder_layers")) cfg.encoder_layers = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.encoder_attention_heads")) {
    cfg.encoder_attention_heads = static_cast<int32_t>(*v);
  }
  if (auto v = ar.get_u32("biweave.encoder_ffn_dim")) cfg.encoder_ffn_dim = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.downsample_hidden_size")) {
    cfg.downsample_hidden_size = static_cast<int32_t>(*v);
  }
  if (auto v = ar.get_u32("biweave.num_mel_bins")) cfg.num_mel_bins = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.n_window")) cfg.n_window = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.n_window_infer")) cfg.n_window_infer = static_cast<int32_t>(*v);
  if (auto v = ar.get_f32("biweave.layer_norm_eps")) cfg.layer_norm_eps = *v;

  const int32_t C = cfg.downsample_hidden_size;
  const int32_t D = cfg.d_model;
  const int32_t F = cfg.encoder_ffn_dim;
  const int32_t ConvIn = cfg.conv_out_in_features();

  if (!ar.read_tensor_f32("conv2d1.weight", static_cast<size_t>(C) * 9u, out.conv1_w, err) ||
      !ar.read_tensor_f32("conv2d1.bias", static_cast<size_t>(C), out.conv1_b, err) ||
      !ar.read_tensor_f32("conv2d2.weight", static_cast<size_t>(C) * static_cast<size_t>(C) * 9u, out.conv2_w, err) ||
      !ar.read_tensor_f32("conv2d2.bias", static_cast<size_t>(C), out.conv2_b, err) ||
      !ar.read_tensor_f32("conv2d3.weight", static_cast<size_t>(C) * static_cast<size_t>(C) * 9u, out.conv3_w, err) ||
      !ar.read_tensor_f32("conv2d3.bias", static_cast<size_t>(C), out.conv3_b, err) ||
      !ar.require_q8_matrix("conv_out.weight", D, ConvIn, out.conv_out_q8, err) ||
      !ar.read_tensor_f32("ln_post.weight", static_cast<size_t>(D), out.ln_post_w, err) ||
      !ar.read_tensor_f32("ln_post.bias", static_cast<size_t>(D), out.ln_post_b, err)) {
    return false;
  }

  out.q8_layers.resize(static_cast<size_t>(cfg.encoder_layers));
  for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
    auto& ly = out.q8_layers[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";
    if (!ar.read_tensor_f32(pfx + "self_attn_layer_norm.weight", static_cast<size_t>(D), ly.ln1_w, err) ||
        !ar.read_tensor_f32(pfx + "self_attn_layer_norm.bias", static_cast<size_t>(D), ly.ln1_b, err) ||
        !ar.require_q8_matrix(pfx + "self_attn.q_proj.weight", D, D, ly.q_w, err) ||
        !ar.require_q8_matrix(pfx + "self_attn.k_proj.weight", D, D, ly.k_w, err) ||
        !ar.require_q8_matrix(pfx + "self_attn.v_proj.weight", D, D, ly.v_w, err) ||
        !ar.require_q8_matrix(pfx + "self_attn.out_proj.weight", D, D, ly.o_w, err) ||
        !ar.read_tensor_f32(pfx + "self_attn.q_proj.bias", static_cast<size_t>(D), ly.q_b, err) ||
        !ar.read_tensor_f32(pfx + "self_attn.k_proj.bias", static_cast<size_t>(D), ly.k_b, err) ||
        !ar.read_tensor_f32(pfx + "self_attn.v_proj.bias", static_cast<size_t>(D), ly.v_b, err) ||
        !ar.read_tensor_f32(pfx + "self_attn.out_proj.bias", static_cast<size_t>(D), ly.o_b, err) ||
        !ar.read_tensor_f32(pfx + "final_layer_norm.weight", static_cast<size_t>(D), ly.ln2_w, err) ||
        !ar.read_tensor_f32(pfx + "final_layer_norm.bias", static_cast<size_t>(D), ly.ln2_b, err) ||
        !ar.require_q8_matrix(pfx + "fc1.weight", F, D, ly.fc1_w, err) ||
        !ar.read_tensor_f32(pfx + "fc1.bias", static_cast<size_t>(F), ly.fc1_b, err) ||
        !ar.require_q8_matrix(pfx + "fc2.weight", D, F, ly.fc2_w, err) ||
        !ar.read_tensor_f32(pfx + "fc2.bias", static_cast<size_t>(D), ly.fc2_b, err)) {
      return false;
    }
  }

  for (const char* native : {"proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias"}) {
    if (ar.find_tensor(native) != nullptr) out.ignored_native_proj_count += 1u;
  }

  const size_t expected_trunk_tensors = 9u + static_cast<size_t>(cfg.encoder_layers) * 16u;
  out.bound_tensor_count = ar.tensor_count() - out.ignored_native_proj_count;
  if (out.bound_tensor_count != expected_trunk_tensors) {
    out = BiweaveQwen3AudioCpuModel{};
    err = "BiweaveQwen3Audio GGUF: expected " + std::to_string(expected_trunk_tensors) +
          " trunk tensors (stopping at ln_post), got " + std::to_string(ar.tensor_count());
    return false;
  }

  out.pos_embed_table = build_sinusoids_pos_embed(cfg.max_source_positions, cfg.d_model, cfg.max_timescale);
  out.is_q8_gguf = true;
  out.trunk_bf16_bytes = ar.file_bytes();
  return true;
}

[[nodiscard]] inline bool load_biweave_qwen3_audio_cpu_model(
    const std::filesystem::path& model_path,
    BiweaveQwen3AudioCpuModel& out,
    std::string& err,
    const BiweaveQwen3AudioConfig& cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15()) {
  const std::filesystem::path resolved = resolve_biweave_audio_trunk_path(model_path);
  if (resolved.empty()) {
    err = "BiweaveQwen3Audio: no audio trunk safetensors or gguf found at " + model_path.string();
    return false;
  }
  if (biweave_q8::is_gguf_file(resolved)) {
    return load_biweave_qwen3_audio_cpu_gguf(resolved, out, err, cfg);
  }
  MuseSafetensorsArchive archive;
  if (!archive.add_file(resolved, err)) return false;

  BiweaveQwen3AudioWeightsLayout layout;
  if (!plan_biweave_qwen3_audio_weights(archive, 0x1000u, layout, err, cfg)) return false;

  out = BiweaveQwen3AudioCpuModel{};
  out.cfg = cfg;
  out.bound_tensor_count = layout.bound_tensor_count;
  out.ignored_native_proj_count = layout.ignored_native_proj_count;
  out.trunk_bf16_bytes = layout.total_bytes;
  out.pos_embed_table = build_sinusoids_pos_embed(cfg.max_source_positions, cfg.d_model, cfg.max_timescale);

  auto load = [&](std::string_view bare, std::vector<float>& dst) {
    audio_detail::load_bf16_vec(audio_detail::find_audio_tensor(archive, bare), dst);
  };
  load("conv2d1.weight", out.conv1_w);
  load("conv2d1.bias", out.conv1_b);
  load("conv2d2.weight", out.conv2_w);
  load("conv2d2.bias", out.conv2_b);
  load("conv2d3.weight", out.conv3_w);
  load("conv2d3.bias", out.conv3_b);
  load("conv_out.weight", out.conv_out_w);
  load("ln_post.weight", out.ln_post_w);
  load("ln_post.bias", out.ln_post_b);

  out.layers.resize(static_cast<size_t>(cfg.encoder_layers));
  for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
    auto& dst = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "layers." + std::to_string(l) + ".";
    load(pfx + "self_attn_layer_norm.weight", dst.ln1_w);
    load(pfx + "self_attn_layer_norm.bias", dst.ln1_b);
    load(pfx + "self_attn.q_proj.weight", dst.q_w);
    load(pfx + "self_attn.q_proj.bias", dst.q_b);
    load(pfx + "self_attn.k_proj.weight", dst.k_w);
    load(pfx + "self_attn.k_proj.bias", dst.k_b);
    load(pfx + "self_attn.v_proj.weight", dst.v_w);
    load(pfx + "self_attn.v_proj.bias", dst.v_b);
    load(pfx + "self_attn.out_proj.weight", dst.o_w);
    load(pfx + "self_attn.out_proj.bias", dst.o_b);
    load(pfx + "final_layer_norm.weight", dst.ln2_w);
    load(pfx + "final_layer_norm.bias", dst.ln2_b);
    load(pfx + "fc1.weight", dst.fc1_w);
    load(pfx + "fc1.bias", dst.fc1_b);
    load(pfx + "fc2.weight", dst.fc2_w);
    load(pfx + "fc2.bias", dst.fc2_b);
  }
  return true;
}

// Forward pass from [num_mel_bins=128, mel_frames] log-mel -> frozen trunk [total_out_tokens, 1024].
[[nodiscard]] inline bool biweave_qwen3_audio_forward_cpu(
    const BiweaveQwen3AudioCpuModel& model,
    std::span<const float> log_mel_128_by_t,
    int32_t mel_frames,
    std::vector<float>& out_tokens_1024,
    int32_t& out_num_tokens,
    std::string& err) {
  const auto& cfg = model.cfg;
  if (mel_frames <= 0) {
    err = "BiweaveQwen3Audio: empty mel spectrogram";
    return false;
  }
  if (log_mel_128_by_t.size() !=
      static_cast<size_t>(cfg.num_mel_bins) * static_cast<size_t>(mel_frames)) {
    err = "BiweaveQwen3Audio: mel spectrogram size mismatch";
    return false;
  }

  const auto plan = build_biweave_audio_chunk_plan(mel_frames, cfg);
  const int32_t B = plan.num_chunks;
  const int32_t F0 = cfg.num_mel_bins;    // 128
  const int32_t T0 = plan.max_chunk_mel;  // <= 100
  const int32_t C = cfg.downsample_hidden_size;  // 480

  // 1. Pack mel chunks into [B, 1, F0, T0] with right zero-padding
  std::vector<float> x0(static_cast<size_t>(B) * static_cast<size_t>(F0) * static_cast<size_t>(T0), 0.0f);
  int32_t frame_cursor = 0;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t clen = plan.chunk_mel_lens[static_cast<size_t>(b)];
    float* xb = x0.data() + static_cast<size_t>(b) * static_cast<size_t>(F0) * static_cast<size_t>(T0);
    for (int32_t f = 0; f < F0; ++f) {
      const float* src = log_mel_128_by_t.data() +
                         static_cast<size_t>(f) * static_cast<size_t>(mel_frames) +
                         static_cast<size_t>(frame_cursor);
      std::memcpy(xb + static_cast<size_t>(f) * static_cast<size_t>(T0),
                  src,
                  static_cast<size_t>(clen) * sizeof(float));
    }
    frame_cursor += clen;
  }

  // 2. Three stride-2 Conv2d + exact erf GELU stages (8x downsample in F and T)
  const int32_t F1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F0);
  const int32_t T1 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T0);
  std::vector<float> c1(static_cast<size_t>(B) * static_cast<size_t>(C) * static_cast<size_t>(F1) * static_cast<size_t>(T1), 0.0f);
  biweave_q8::conv2d_k3_s2_p1_gelu_fast(x0.data(), model.conv1_w.data(), model.conv1_b.data(), c1.data(), B, 1, C, F0, T0);

  const int32_t F2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F1);
  const int32_t T2 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T1);
  std::vector<float> c2(static_cast<size_t>(B) * static_cast<size_t>(C) * static_cast<size_t>(F2) * static_cast<size_t>(T2), 0.0f);
  biweave_q8::conv2d_k3_s2_p1_gelu_fast(c1.data(), model.conv2_w.data(), model.conv2_b.data(), c2.data(), B, C, C, F1, T1);
  c1.clear();
  c1.shrink_to_fit();

  const int32_t F3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(F2);
  const int32_t T3 = BiweaveQwen3AudioConfig::conv2d_stride2_len(T2);
  std::vector<float> c3(static_cast<size_t>(B) * static_cast<size_t>(C) * static_cast<size_t>(F3) * static_cast<size_t>(T3), 0.0f);
  biweave_q8::conv2d_k3_s2_p1_gelu_fast(c2.data(), model.conv3_w.data(), model.conv3_b.data(), c3.data(), B, C, C, F2, T2);
  c2.clear();
  c2.shrink_to_fit();

  // 3. Permute (b, c, f, t) -> (b, t, c * f) and unpad only valid positions BEFORE conv_out
  //    (exact equivalence to conv_out + pos_embed + mask since conv_out & pos_embed are pointwise in t!)
  const int32_t CF = C * F3;  // 7680
  const int32_t N = plan.total_out_tokens;
  const int32_t D = cfg.d_model;
  std::vector<float> flat_valid(static_cast<size_t>(N) * static_cast<size_t>(CF), 0.0f);
  std::vector<int32_t> token_pos_in_chunk(static_cast<size_t>(N), 0);

  int32_t out_row = 0;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t valid_t = plan.chunk_out_lens[static_cast<size_t>(b)];
    const float* cb = c3.data() + static_cast<size_t>(b) * static_cast<size_t>(C) *
                                  static_cast<size_t>(F3) * static_cast<size_t>(T3);
    for (int32_t t = 0; t < valid_t; ++t) {
      float* dst = flat_valid.data() + static_cast<size_t>(out_row) * static_cast<size_t>(CF);
      for (int32_t c = 0; c < C; ++c) {
        const float* cc = cb + static_cast<size_t>(c) * static_cast<size_t>(F3) * static_cast<size_t>(T3);
        for (int32_t f = 0; f < F3; ++f) {
          dst[static_cast<size_t>(c) * static_cast<size_t>(F3) + static_cast<size_t>(f)] =
              cc[static_cast<size_t>(f) * static_cast<size_t>(T3) + static_cast<size_t>(t)];
        }
      }
      token_pos_in_chunk[static_cast<size_t>(out_row)] = t;
      ++out_row;
    }
  }
  c3.clear();
  c3.shrink_to_fit();

  // 4. conv_out [N, 7680] -> [N, 1024] + per-chunk SinusoidsPositionEmbedding
  std::vector<float> hidden(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  if (model.is_q8_gguf) {
    biweave_q8::q8_0_linear_cpu(flat_valid.data(), model.conv_out_q8, nullptr, N, hidden.data(), false);
  } else {
    audio_detail::linear_f32(flat_valid.data(), model.conv_out_w.data(), nullptr, hidden.data(), N, D, CF);
  }
  flat_valid.clear();
  flat_valid.shrink_to_fit();

  for (int32_t i = 0; i < N; ++i) {
    const int32_t pt = token_pos_in_chunk[static_cast<size_t>(i)];
    if (pt >= cfg.max_source_positions) {
      err = "BiweaveQwen3Audio: chunk pos exceeds max_source_positions";
      return false;
    }
    const float* pe = model.pos_embed_table.data() + static_cast<size_t>(pt) * static_cast<size_t>(D);
    float* hr = hidden.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) hr[d] += pe[d];
  }

  // 5. 24 Pre-LN bidirectional windowed Transformer encoder layers (cu_seqlens blocks)
  const int32_t H = cfg.encoder_attention_heads;  // 16
  const int32_t HD = cfg.head_dim();              // 64
  const int32_t FFN = cfg.encoder_ffn_dim;        // 4096

  std::vector<float> norm_buf(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> q(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> k(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> v(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> attn_ctx(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> proj_out(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
  std::vector<float> ffn_mid(static_cast<size_t>(N) * static_cast<size_t>(FFN), 0.0f);

  if (model.is_q8_gguf) {
    for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
      const auto& ly = model.q8_layers[static_cast<size_t>(l)];
      biweave_q8::layernorm_f32_cpu(hidden.data(), ly.ln1_w.data(), ly.ln1_b.data(), N, D, cfg.layer_norm_eps, norm_buf.data());
      biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.q_w, ly.q_b.data(), N, q.data(), false);
      biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.k_w, ly.k_b.data(), N, k.data(), false);
      biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.v_w, ly.v_b.data(), N, v.data(), false);
      biweave_q8::segmented_sdpa_f32_cpu(q.data(), k.data(), v.data(), plan.cu_seqlens, N, D, H, HD, attn_ctx.data());
      biweave_q8::q8_0_linear_cpu(attn_ctx.data(), ly.o_w, ly.o_b.data(), N, hidden.data(), true);

      biweave_q8::layernorm_f32_cpu(hidden.data(), ly.ln2_w.data(), ly.ln2_b.data(), N, D, cfg.layer_norm_eps, norm_buf.data());
      biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.fc1_w, ly.fc1_b.data(), N, ffn_mid.data(), false);
      for (float& x : ffn_mid) x = gelu_exact_erf(x);
      biweave_q8::q8_0_linear_cpu(ffn_mid.data(), ly.fc2_w, ly.fc2_b.data(), N, hidden.data(), true);
    }
  } else {
    for (int32_t l = 0; l < cfg.encoder_layers; ++l) {
      const auto& ly = model.layers[static_cast<size_t>(l)];
      biweave_q8::layernorm_f32_cpu(hidden.data(), ly.ln1_w.data(), ly.ln1_b.data(), N, D, cfg.layer_norm_eps, norm_buf.data());
      audio_detail::linear_f32(norm_buf.data(), ly.q_w.data(), ly.q_b.data(), q.data(), N, D, D);
      audio_detail::linear_f32(norm_buf.data(), ly.k_w.data(), ly.k_b.data(), k.data(), N, D, D);
      audio_detail::linear_f32(norm_buf.data(), ly.v_w.data(), ly.v_b.data(), v.data(), N, D, D);
      biweave_q8::segmented_sdpa_f32_cpu(q.data(), k.data(), v.data(), plan.cu_seqlens, N, D, H, HD, attn_ctx.data());

      audio_detail::linear_f32(attn_ctx.data(), ly.o_w.data(), ly.o_b.data(), proj_out.data(), N, D, D);
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

      biweave_q8::layernorm_f32_cpu(hidden.data(), ly.ln2_w.data(), ly.ln2_b.data(), N, D, cfg.layer_norm_eps, norm_buf.data());
      audio_detail::linear_f32(norm_buf.data(), ly.fc1_w.data(), ly.fc1_b.data(), ffn_mid.data(), N, FFN, D);
      for (float& x : ffn_mid) x = gelu_exact_erf(x);
      audio_detail::linear_f32(ffn_mid.data(), ly.fc2_w.data(), ly.fc2_b.data(), proj_out.data(), N, D, FFN);
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];
    }
  }

  // 6. Final ln_post -> frozen Biweave Audio Trunk output [N, 1024]
  out_tokens_1024.resize(static_cast<size_t>(N) * static_cast<size_t>(D));
  audio_detail::layer_norm_rows(hidden.data(), model.ln_post_w.data(), model.ln_post_b.data(), out_tokens_1024.data(), N, D, cfg.layer_norm_eps);
  out_num_tokens = N;
  return true;
}

}  // namespace kps::keel::biweave_audio
