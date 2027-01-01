// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Shared Vision Trunk Loader, GPU Slab Layout,
// Clean-Room CPU Reference Engine, and Per-LLM Vision Projector (`vision_proj`).
//
// Strict 329-tensor trunk contract (`Qwen/Qwen4-35B-A3B` `model.visual.*`):
//   - Binds 329 canonical BF16 tensors:
//       * patch_embed.proj.{weight [1152,3,2,16,16], bias [1152]}
//       * pos_embed.weight [2304, 1152]
//       * 27 x 12 block tensors: norm1/norm2 {w,b}, attn.qkv {w,b}, attn.proj {w,b},
//         mlp.linear_fc1/fc2 {w,b}
//       * frozen merger.norm.{weight, bias} [1152] (LayerNorm eps=1e-6 BEFORE 2x2 merge)
//   - Explicitly ignores the 4 unused native Qwen4 `merger.linear_fc{1,2}.{weight,bias}`
//     tensors (~76 MiB) so per-LLM `vision_proj` replaces them cleanly.
//   - Splits fused `attn.qkv.{weight,bias}` into 3 contiguous Q/K/V buffers at load time.
//   - Pre-computes FP32 single-image summed Conv2d kernel `w_sum_f32 [1152, 768]` (3.38 MiB)
//     so single images match duplicated-frame Conv3d within `< 1e-5` max abs error.

#pragma once

#include "kps/keel/biweave_q8_gguf.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"

#include <algorithm>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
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

namespace kps::keel::biweave_vision {

struct BiweaveQwen4LayerPtrs {
  uint64_t norm1_w = 0, norm1_b = 0;
  uint64_t q_w = 0, q_b = 0;
  uint64_t k_w = 0, k_b = 0;
  uint64_t v_w = 0, v_b = 0;
  uint64_t proj_w = 0, proj_b = 0;
  uint64_t norm2_w = 0, norm2_b = 0;
  uint64_t fc1_w = 0, fc1_b = 0;
  uint64_t fc2_w = 0, fc2_b = 0;
};

struct BiweaveQwen4WeightsLayout {
  BiweaveQwen4VisionConfig cfg = BiweaveQwen4VisionConfig::ForMuseGlimmer15();
  bool is_q8_gguf = false;
  int32_t intermediate_size_padded = 0;
  uint64_t slab_base_va = 0;
  size_t total_bytes = 0;
  size_t bound_tensor_count = 0;
  size_t ignored_native_merger_count = 0;

  uint64_t patch_embed_3d_w = 0;   // BF16 [1152, 1536]
  uint64_t patch_embed_2d_f32 = 0; // F32  [1152, 768] (pre-summed single-image fast path, 3.38 MiB)
  uint64_t patch_embed_b = 0;      // BF16 [1152]
  uint64_t pos_embed_w = 0;        // BF16 [2304, 1152]
  uint64_t merger_norm_w = 0;      // BF16 [1152]
  uint64_t merger_norm_b = 0;      // BF16 [1152]
  std::array<BiweaveQwen4LayerPtrs, 27> layers{};

  // Contiguous slice spans for host-offloaded GPU streaming (0 MiB idle VRAM).
  size_t pre_off = 0;
  size_t pre_bytes = 0;
  std::array<size_t, 27> layer_offs{};
  std::array<size_t, 27> layer_bytes{};
  size_t post_off = 0;
  size_t post_bytes = 0;

  [[nodiscard]] size_t stage_buffer_bytes() const noexcept {
    size_t m = std::max(pre_bytes, post_bytes);
    for (int32_t l = 0; l < cfg.num_layers && l < static_cast<int32_t>(layer_bytes.size()); ++l) {
      m = std::max(m, layer_bytes[static_cast<size_t>(l)]);
    }
    return m;
  }

  [[nodiscard]] uint64_t rebase_pre(uint64_t va, uint64_t stage_va) const noexcept {
    return stage_va + (va - slab_base_va - pre_off);
  }

  [[nodiscard]] uint64_t rebase_post(uint64_t va, uint64_t stage_va) const noexcept {
    return stage_va + (va - slab_base_va - post_off);
  }

  [[nodiscard]] BiweaveQwen4LayerPtrs rebased_layer(int32_t l, uint64_t stage_va) const noexcept {
    const auto& src = layers[static_cast<size_t>(l)];
    const size_t loff = layer_offs[static_cast<size_t>(l)];
    auto r = [&](uint64_t va) noexcept -> uint64_t {
      return stage_va + (va - slab_base_va - loff);
    };
    BiweaveQwen4LayerPtrs dst{};
    dst.norm1_w = r(src.norm1_w);
    dst.norm1_b = r(src.norm1_b);
    dst.q_w = r(src.q_w);
    dst.q_b = r(src.q_b);
    dst.k_w = r(src.k_w);
    dst.k_b = r(src.k_b);
    dst.v_w = r(src.v_w);
    dst.v_b = r(src.v_b);
    dst.proj_w = r(src.proj_w);
    dst.proj_b = r(src.proj_b);
    dst.norm2_w = r(src.norm2_w);
    dst.norm2_b = r(src.norm2_b);
    dst.fc1_w = r(src.fc1_w);
    dst.fc1_b = r(src.fc1_b);
    dst.fc2_w = r(src.fc2_w);
    dst.fc2_b = r(src.fc2_b);
    return dst;
  }
};

struct BiweaveQwen4ScratchLayout {
  int32_t cap_patches = 0;
  size_t total_bytes = 0;
  size_t pixel_f32_off = 0;
  size_t hidden_f32_off = 0;
  size_t norm_bf16_off = 0;
  size_t q_f32_off = 0;
  size_t k_f32_off = 0;
  size_t v_f32_off = 0;
  size_t mlp_bf16_off = 0;
  size_t merged_f32_off = 0;
  size_t pos_idx_off = 0;
  size_t pos_w_off = 0;
  size_t rope_cos_off = 0;
  size_t rope_sin_off = 0;
  size_t cu_seqlens_off = 0;

  static size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t{255u}; }

  static BiweaveQwen4ScratchLayout Build(
      int32_t max_patches,
      int32_t max_temporal_slices,
      const BiweaveQwen4VisionConfig& cfg) noexcept {
    BiweaveQwen4ScratchLayout l;
    const int32_t S = std::max<int32_t>(16, max_patches);
    const int32_t T = std::max<int32_t>(1, max_temporal_slices);
    const int32_t N = (S + cfg.merge_area() - 1) / cfg.merge_area();
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    l.cap_patches = S;
    size_t cur = 0;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = align256(cur + bytes);
      return o;
    };
    l.pixel_f32_off = push(static_cast<size_t>(S) * static_cast<size_t>(cfg.patch_dim_3d()) * 4u);
    l.hidden_f32_off = push(static_cast<size_t>(S) * static_cast<size_t>(D) * 4u);
    l.norm_bf16_off = push(static_cast<size_t>(S) * static_cast<size_t>(D) * 2u);
    l.q_f32_off = push(static_cast<size_t>(S) * static_cast<size_t>(D) * 4u);
    l.k_f32_off = push(static_cast<size_t>(S) * static_cast<size_t>(D) * 4u);
    l.v_f32_off = push(static_cast<size_t>(S) * static_cast<size_t>(D) * 4u);
    l.mlp_bf16_off = push(static_cast<size_t>(S) * static_cast<size_t>(F) * 2u);
    l.merged_f32_off = push(static_cast<size_t>(N) * static_cast<size_t>(cfg.merged_hidden_size()) * 4u);
    l.pos_idx_off = push(static_cast<size_t>(S) * 4u * sizeof(int32_t));
    l.pos_w_off = push(static_cast<size_t>(S) * 4u * sizeof(float));
    l.rope_cos_off = push(static_cast<size_t>(S) * static_cast<size_t>(cfg.head_dim) * sizeof(float));
    l.rope_sin_off = push(static_cast<size_t>(S) * static_cast<size_t>(cfg.head_dim) * sizeof(float));
    l.cu_seqlens_off = push((static_cast<size_t>(T) + 1u) * sizeof(int32_t));
    l.total_bytes = cur;
    return l;
  }
};

namespace detail {

[[nodiscard]] inline float bf16_to_f32(uint16_t raw) noexcept {
  uint32_t u = static_cast<uint32_t>(raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

[[nodiscard]] inline uint16_t f32_to_bf16_rn(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16u) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

[[nodiscard]] inline uint16_t load_le16(const uint8_t* p) noexcept {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(uint16_t));
  return v;
}

[[nodiscard]] inline float gelu_pytorch_tanh(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x3)));
}

[[nodiscard]] inline float gelu_exact_erf(float x) noexcept {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

// Compute w_sum_f32 [out_ch, C * H * W] from Conv3d BF16 weight [out_ch, C, 2, H, W].
inline void build_conv2d_sum_f32(
    const uint8_t* conv3d_bf16,
    int32_t out_ch,
    int32_t in_ch,
    int32_t patch_h,
    int32_t patch_w,
    float* dst_f32) noexcept {
  const size_t plane = static_cast<size_t>(patch_h) * static_cast<size_t>(patch_w);
  const size_t stride_c_3d = 2u * plane;
  const size_t row_3d = static_cast<size_t>(in_ch) * stride_c_3d;
  const size_t row_2d = static_cast<size_t>(in_ch) * plane;
  for (int32_t o = 0; o < out_ch; ++o) {
    const uint8_t* src_row = conv3d_bf16 + static_cast<size_t>(o) * row_3d * 2u;
    float* dst_row = dst_f32 + static_cast<size_t>(o) * row_2d;
    for (int32_t c = 0; c < in_ch; ++c) {
      const uint8_t* slice0 = src_row + (static_cast<size_t>(c) * stride_c_3d) * 2u;
      const uint8_t* slice1 = slice0 + plane * 2u;
      float* dst_c = dst_row + static_cast<size_t>(c) * plane;
      for (size_t i = 0; i < plane; ++i) {
        dst_c[i] = bf16_to_f32(load_le16(slice0 + i * 2u)) +
                   bf16_to_f32(load_le16(slice1 + i * 2u));
      }
    }
  }
}

[[nodiscard]] inline const MuseTensorView* find_prefixed_or_bare(
    const MuseSafetensorsArchive& arch,
    std::string_view bare_name) noexcept {
  std::string full = "model.visual.";
  full.append(bare_name);
  if (const auto* tv = arch.find(full)) return tv;
  return arch.find(bare_name);
}

[[nodiscard]] inline bool validate_bf16_shape(
    const MuseTensorView* tv,
    std::string_view name,
    std::initializer_list<int64_t> expect_shape,
    std::string& err) {
  if (!tv || !tv->valid()) {
    err = "BiweaveQwen4Vision: missing required tensor " + std::string(name);
    return false;
  }
  if (tv->dtype != MuseTensorDtype::BF16) {
    err = "BiweaveQwen4Vision: expected BF16 tensor " + std::string(name);
    return false;
  }
  if (tv->shape.size() != expect_shape.size()) {
    err = "BiweaveQwen4Vision: rank mismatch on " + std::string(name);
    return false;
  }
  size_t idx = 0;
  for (int64_t d : expect_shape) {
    if (tv->shape[idx++] != d) {
      err = "BiweaveQwen4Vision: shape mismatch on " + std::string(name);
      return false;
    }
  }
  return true;
}

inline size_t count_ignored_native_mergers(const MuseSafetensorsArchive& arch) noexcept {
  constexpr std::array<std::string_view, 4> kNativeMerger = {
      "merger.linear_fc1.weight",
      "merger.linear_fc1.bias",
      "merger.linear_fc2.weight",
      "merger.linear_fc2.bias",
  };
  size_t n = 0;
  for (std::string_view name : kNativeMerger) {
    if (find_prefixed_or_bare(arch, name) != nullptr) ++n;
  }
  return n;
}

}  // namespace detail

[[nodiscard]] inline std::filesystem::path resolve_biweave_trunk_path(
    const std::filesystem::path& path) {
  return biweave_q8::resolve_biweave_path(
      path,
      {
          "qwen4_vit_q8_0.gguf",
          "biweave_qwen4_vision_trunk.gguf",
          "biweave_qwen4_vision_trunk.safetensors",
          "model.safetensors",
      });
}

// Loads all 329 canonical Qwen4-35B-A3B ViT trunk tensors into a single contiguous GPU slab,
// splitting fused QKV into contiguous Q/K/V buffers and appending the 3.38 MiB FP32 summed
// single-image Conv2d kernel (`w_sum_f32`). Explicitly ignores the 4 native Qwen4 merger MLPs.
template <typename AllocFn, typename H2dFn>
[[nodiscard]] inline bool load_biweave_qwen4_weights_to_slab(
    const std::filesystem::path& path,
    BiweaveQwen4WeightsLayout& out,
    AllocFn&& alloc_slab,
    H2dFn&& h2d_slab,
    std::string& err,
    const BiweaveQwen4VisionConfig& cfg = BiweaveQwen4VisionConfig::ForMuseGlimmer15()) {
  const std::filesystem::path resolved = resolve_biweave_trunk_path(path);
  if (resolved.empty()) {
    err = "BiweaveQwen4Vision: no trunk safetensors found at " + path.string();
    return false;
  }
  MuseSafetensorsArchive arch;
  if (!arch.add_file(resolved, err)) return false;

  struct CopyOp {
    const uint8_t* src = nullptr;
    size_t n_bytes = 0;
    uint64_t* dst_va = nullptr;
    size_t off = 0;
  };
  std::vector<CopyOp> ops;
  ops.reserve(400);
  size_t total = 0;
  auto align256 = [](size_t v) noexcept { return (v + 255u) & ~size_t{255u}; };

  out = BiweaveQwen4WeightsLayout{};
  out.cfg = cfg;
  out.ignored_native_merger_count = detail::count_ignored_native_mergers(arch);

  const int64_t D = cfg.hidden_size;
  const int64_t F = cfg.intermediate_size;
  const int64_t P = cfg.patch_size;

  auto push_bytes = [&](const uint8_t* src, size_t n_bytes, uint64_t* dst_va) {
    const size_t off = align256(total);
    total = off + n_bytes;
    ops.push_back(CopyOp{src, n_bytes, dst_va, off});
  };

  auto req = [&](std::string_view bare, uint64_t* dst_va,
                 std::initializer_list<int64_t> expect_shape) -> const MuseTensorView* {
    const auto* tv = detail::find_prefixed_or_bare(arch, bare);
    if (!detail::validate_bf16_shape(tv, bare, expect_shape, err)) return nullptr;
    ++out.bound_tensor_count;
    if (dst_va != nullptr) push_bytes(tv->data, tv->n_bytes, dst_va);
    return tv;
  };

  out.pre_off = 0u;
  const auto* pe_w = req("patch_embed.proj.weight", &out.patch_embed_3d_w,
                         {D, cfg.in_channels, cfg.temporal_patch_size, P, P});
  if (!pe_w) return false;
  if (!req("patch_embed.proj.bias", &out.patch_embed_b, {D})) return false;
  if (!req("pos_embed.weight", &out.pos_embed_w, {cfg.num_position_embeddings, D})) return false;

  // Pre-sum Conv3d temporal slices into FP32 Conv2d fast-path weight (3.38 MiB).
  std::vector<float> w_sum_f32(static_cast<size_t>(D) * static_cast<size_t>(cfg.patch_dim_2d()));
  detail::build_conv2d_sum_f32(pe_w->data, cfg.hidden_size, cfg.in_channels,
                               cfg.patch_size, cfg.patch_size, w_sum_f32.data());
  push_bytes(reinterpret_cast<const uint8_t*>(w_sum_f32.data()),
             w_sum_f32.size() * sizeof(float), &out.patch_embed_2d_f32);
  total = align256(total);
  out.pre_bytes = total - out.pre_off;

  for (int32_t l = 0; l < cfg.num_layers; ++l) {
    out.layer_offs[static_cast<size_t>(l)] = total;
    auto& lp = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    if (!req(pfx + "norm1.weight", &lp.norm1_w, {D}) ||
        !req(pfx + "norm1.bias", &lp.norm1_b, {D})) return false;

    const auto* qkv_w = req(pfx + "attn.qkv.weight", nullptr, {3 * D, D});
    const auto* qkv_b = req(pfx + "attn.qkv.bias", nullptr, {3 * D});
    if (!qkv_w || !qkv_b) return false;
    const size_t one_w_bytes = static_cast<size_t>(D) * static_cast<size_t>(D) * 2u;
    const size_t one_b_bytes = static_cast<size_t>(D) * 2u;
    push_bytes(qkv_w->data + 0u * one_w_bytes, one_w_bytes, &lp.q_w);
    push_bytes(qkv_w->data + 1u * one_w_bytes, one_w_bytes, &lp.k_w);
    push_bytes(qkv_w->data + 2u * one_w_bytes, one_w_bytes, &lp.v_w);
    push_bytes(qkv_b->data + 0u * one_b_bytes, one_b_bytes, &lp.q_b);
    push_bytes(qkv_b->data + 1u * one_b_bytes, one_b_bytes, &lp.k_b);
    push_bytes(qkv_b->data + 2u * one_b_bytes, one_b_bytes, &lp.v_b);

    if (!req(pfx + "attn.proj.weight", &lp.proj_w, {D, D}) ||
        !req(pfx + "attn.proj.bias", &lp.proj_b, {D}) ||
        !req(pfx + "norm2.weight", &lp.norm2_w, {D}) ||
        !req(pfx + "norm2.bias", &lp.norm2_b, {D}) ||
        !req(pfx + "mlp.linear_fc1.weight", &lp.fc1_w, {F, D}) ||
        !req(pfx + "mlp.linear_fc1.bias", &lp.fc1_b, {F}) ||
        !req(pfx + "mlp.linear_fc2.weight", &lp.fc2_w, {D, F}) ||
        !req(pfx + "mlp.linear_fc2.bias", &lp.fc2_b, {D})) {
      return false;
    }
    total = align256(total);
    out.layer_bytes[static_cast<size_t>(l)] = total - out.layer_offs[static_cast<size_t>(l)];
  }

  // Frozen trunk final norm (LayerNorm eps=1e-6 applied BEFORE 2x2 merge).
  out.post_off = total;
  if (!req("merger.norm.weight", &out.merger_norm_w, {D}) ||
      !req("merger.norm.bias", &out.merger_norm_b, {D})) {
    return false;
  }

  total = align256(total);
  out.post_bytes = total - out.post_off;
  uint64_t slab_va = 0;
  if (!alloc_slab(total, &slab_va, err)) return false;
  out.slab_base_va = slab_va;
  out.total_bytes = total;
  for (const auto& op : ops) {
    if (!h2d_slab(slab_va + op.off, op.src, op.n_bytes, err)) return false;
    *op.dst_va = slab_va + op.off;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Clean-Room Host Trunk + Reference CPU Engine + Per-LLM Projector
// ---------------------------------------------------------------------------

struct BiweaveHostLayer {
  const uint8_t* norm1_w = nullptr;
  const uint8_t* norm1_b = nullptr;
  const uint8_t* qkv_w = nullptr;  // [3*D, D] BF16 (contiguous Q, K, V)
  const uint8_t* qkv_b = nullptr;  // [3*D] BF16
  const uint8_t* proj_w = nullptr;
  const uint8_t* proj_b = nullptr;
  const uint8_t* norm2_w = nullptr;
  const uint8_t* norm2_b = nullptr;
  const uint8_t* fc1_w = nullptr;
  const uint8_t* fc1_b = nullptr;
  const uint8_t* fc2_w = nullptr;
  const uint8_t* fc2_b = nullptr;
};

struct BiweaveHostQ8Layer {
  std::vector<float> norm1_w, norm1_b;
  biweave_q8::Q8MatrixView q_w, k_w, v_w, proj_w;
  std::vector<float> q_b, k_b, v_b, proj_b;
  std::vector<float> norm2_w, norm2_b;
  biweave_q8::Q8MatrixView fc1_w, fc2_w;
  std::vector<float> fc1_b, fc2_b;
};

struct BiweaveQwen4HostTrunk {
  BiweaveQwen4VisionConfig cfg;
  MuseSafetensorsArchive archive;  // owns mmap backing (BF16 safetensors)
  std::shared_ptr<biweave_q8::BiweaveGgufArchive> gguf_archive;  // owns mmap backing (Q8_0 GGUF)
  bool is_q8_gguf = false;
  int32_t intermediate_size_padded = 0;
  size_t bound_tensor_count = 0;
  size_t ignored_native_merger_count = 0;
  size_t trunk_bf16_bytes = 0;

  const uint8_t* patch_embed_3d_w = nullptr;
  const uint8_t* patch_embed_b = nullptr;
  const uint8_t* pos_embed_w = nullptr;
  const uint8_t* merger_norm_w = nullptr;
  const uint8_t* merger_norm_b = nullptr;
  std::vector<float> patch_embed_b_f32;
  std::vector<float> merger_norm_w_f32;
  std::vector<float> merger_norm_b_f32;
  std::vector<float> patch_embed_2d_f32;  // [D, 768] FP32 summed single-image fast path
  std::vector<BiweaveHostLayer> layers;
  std::vector<BiweaveHostQ8Layer> q8_layers;
};

[[nodiscard]] inline bool load_biweave_qwen4_trunk_gguf(
    const std::filesystem::path& gguf_path,
    BiweaveQwen4HostTrunk& out,
    std::string& err,
    const BiweaveQwen4VisionConfig& cfg_in = BiweaveQwen4VisionConfig::ForMuseGlimmer15()) {
  out = BiweaveQwen4HostTrunk{};
  out.cfg = cfg_in;
  out.gguf_archive = std::make_shared<biweave_q8::BiweaveGgufArchive>();
  if (!out.gguf_archive->open(gguf_path, err)) return false;
  if (!out.gguf_archive->validate_biweave_header(biweave_q8::BiweaveArchKind::Qwen4Vit, err)) {
    return false;
  }

  const auto& ar = *out.gguf_archive;
  auto& cfg = out.cfg;
  if (auto v = ar.get_u32("biweave.hidden_size")) cfg.hidden_size = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.num_layers")) cfg.num_layers = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.num_heads")) cfg.num_heads = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.head_dim")) cfg.head_dim = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.intermediate_size")) cfg.intermediate_size = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.patch_size")) cfg.patch_size = static_cast<int32_t>(*v);
  if (auto v = ar.get_u32("biweave.temporal_patch_size")) {
    cfg.temporal_patch_size = static_cast<int32_t>(*v);
  }
  if (auto v = ar.get_u32("biweave.spatial_merge_size")) {
    cfg.spatial_merge_size = static_cast<int32_t>(*v);
  }
  if (auto v = ar.get_u32("biweave.pos_grid_size")) {
    cfg.pos_grid_size = static_cast<int32_t>(*v);
    cfg.num_position_embeddings = cfg.pos_grid_size * cfg.pos_grid_size;
  }
  if (auto v = ar.get_f32("biweave.layer_norm_eps")) cfg.layer_norm_eps = *v;
  if (auto v = ar.get_f32("biweave.rope_theta")) cfg.rope_theta = *v;

  int32_t f_pad = cfg.intermediate_size;
  if (auto v = ar.get_u32("biweave.intermediate_size_padded")) {
    f_pad = static_cast<int32_t>(*v);
  }
  if (f_pad < cfg.intermediate_size || (f_pad % 32) != 0) {
    err = "BiweaveQwen4Vision GGUF: invalid intermediate_size_padded=" + std::to_string(f_pad);
    return false;
  }
  out.intermediate_size_padded = f_pad;

  const int32_t D = cfg.hidden_size;
  const size_t pe3d_elems = static_cast<size_t>(D) * static_cast<size_t>(cfg.patch_dim_3d());
  const auto* pe_w = ar.find_tensor("patch_embed.proj.weight");
  if (!pe_w || pe_w->dtype != biweave_q8::kGgufTypeBF16 || pe_w->numel() != pe3d_elems) {
    err = "BiweaveQwen4Vision GGUF: missing or invalid BF16 patch_embed.proj.weight";
    return false;
  }
  out.patch_embed_3d_w = pe_w->data;
  if (!ar.read_tensor_f32("patch_embed.proj.bias", static_cast<size_t>(D), out.patch_embed_b_f32, err)) {
    return false;
  }

  const size_t pos_elems = static_cast<size_t>(cfg.num_position_embeddings) * static_cast<size_t>(D);
  const auto* pos_w = ar.find_tensor("pos_embed.weight");
  if (!pos_w || pos_w->dtype != biweave_q8::kGgufTypeBF16 || pos_w->numel() != pos_elems) {
    err = "BiweaveQwen4Vision GGUF: missing or invalid BF16 pos_embed.weight";
    return false;
  }
  out.pos_embed_w = pos_w->data;

  out.patch_embed_2d_f32.resize(static_cast<size_t>(D) * static_cast<size_t>(cfg.patch_dim_2d()));
  detail::build_conv2d_sum_f32(out.patch_embed_3d_w, cfg.hidden_size, cfg.in_channels,
                               cfg.patch_size, cfg.patch_size, out.patch_embed_2d_f32.data());

  if (!ar.read_tensor_f32("merger.norm.weight", static_cast<size_t>(D), out.merger_norm_w_f32, err) ||
      !ar.read_tensor_f32("merger.norm.bias", static_cast<size_t>(D), out.merger_norm_b_f32, err)) {
    return false;
  }

  out.q8_layers.resize(static_cast<size_t>(cfg.num_layers));
  for (int32_t l = 0; l < cfg.num_layers; ++l) {
    auto& ly = out.q8_layers[static_cast<size_t>(l)];
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    if (!ar.read_tensor_f32(pfx + "norm1.weight", static_cast<size_t>(D), ly.norm1_w, err) ||
        !ar.read_tensor_f32(pfx + "norm1.bias", static_cast<size_t>(D), ly.norm1_b, err) ||
        !ar.require_q8_matrix(pfx + "attn.q_proj.weight", D, D, ly.q_w, err) ||
        !ar.require_q8_matrix(pfx + "attn.k_proj.weight", D, D, ly.k_w, err) ||
        !ar.require_q8_matrix(pfx + "attn.v_proj.weight", D, D, ly.v_w, err) ||
        !ar.require_q8_matrix(pfx + "attn.proj.weight", D, D, ly.proj_w, err) ||
        !ar.read_tensor_f32(pfx + "attn.q_proj.bias", static_cast<size_t>(D), ly.q_b, err) ||
        !ar.read_tensor_f32(pfx + "attn.k_proj.bias", static_cast<size_t>(D), ly.k_b, err) ||
        !ar.read_tensor_f32(pfx + "attn.v_proj.bias", static_cast<size_t>(D), ly.v_b, err) ||
        !ar.read_tensor_f32(pfx + "attn.proj.bias", static_cast<size_t>(D), ly.proj_b, err) ||
        !ar.read_tensor_f32(pfx + "norm2.weight", static_cast<size_t>(D), ly.norm2_w, err) ||
        !ar.read_tensor_f32(pfx + "norm2.bias", static_cast<size_t>(D), ly.norm2_b, err) ||
        !ar.require_q8_matrix(pfx + "mlp.linear_fc1.weight", f_pad, D, ly.fc1_w, err) ||
        !ar.read_tensor_f32(pfx + "mlp.linear_fc1.bias", static_cast<size_t>(f_pad), ly.fc1_b, err) ||
        !ar.require_q8_matrix(pfx + "mlp.linear_fc2.weight", D, f_pad, ly.fc2_w, err) ||
        !ar.read_tensor_f32(pfx + "mlp.linear_fc2.bias", static_cast<size_t>(D), ly.fc2_b, err)) {
      return false;
    }
  }

  out.is_q8_gguf = true;
  out.bound_tensor_count = ar.tensor_count();
  out.trunk_bf16_bytes = ar.file_bytes();
  return true;
}

// Loads a Q8_0 GGUF Qwen4-35B-A3B ViT trunk into a single contiguous GPU slab (or host-offload
// streaming buffer): Q8_0 linear weights are stored raw for on-the-fly `k_biweave_dequant_q8_0_to_bf16`
// into an L2/MALL scratch tile, while norms/biases/patch_embed/pos_embed are packed in BF16 so all
// existing GPU vision kernels run unchanged.
template <typename AllocFn, typename H2dFn>
[[nodiscard]] inline bool load_biweave_qwen4_q8_weights_to_slab(
    const std::filesystem::path& path,
    BiweaveQwen4WeightsLayout& out,
    AllocFn&& alloc_slab,
    H2dFn&& h2d_slab,
    std::string& err,
    const BiweaveQwen4VisionConfig& cfg = BiweaveQwen4VisionConfig::ForMuseGlimmer15()) {
  const std::filesystem::path resolved = resolve_biweave_trunk_path(path);
  if (resolved.empty() || !biweave_q8::is_gguf_file(resolved)) {
    err = "BiweaveQwen4Vision: Q8_0 GGUF trunk not found at " + path.string();
    return false;
  }
  BiweaveQwen4HostTrunk host;
  if (!load_biweave_qwen4_trunk_gguf(resolved, host, err, cfg)) return false;
  if (host.cfg.num_layers <= 0 ||
      host.cfg.num_layers > static_cast<int32_t>(out.layers.size())) {
    err = "BiweaveQwen4Vision GGUF: unsupported num_layers=" + std::to_string(host.cfg.num_layers);
    return false;
  }

  struct CopyOp {
    const uint8_t* src = nullptr;
    size_t n_bytes = 0;
    uint64_t* dst_va = nullptr;
    size_t off = 0;
  };
  std::vector<CopyOp> ops;
  ops.reserve(460);
  std::vector<std::vector<uint16_t>> bf16_owned;
  bf16_owned.reserve(320);
  size_t total = 0;
  auto align256 = [](size_t v) noexcept { return (v + 255u) & ~size_t{255u}; };

  out = BiweaveQwen4WeightsLayout{};
  out.cfg = host.cfg;
  out.is_q8_gguf = true;
  out.intermediate_size_padded = host.intermediate_size_padded;
  out.bound_tensor_count = host.bound_tensor_count;

  auto push_bytes = [&](const uint8_t* src, size_t n_bytes, uint64_t* dst_va) {
    const size_t off = align256(total);
    total = off + n_bytes;
    ops.push_back(CopyOp{src, n_bytes, dst_va, off});
  };
  auto push_f32_as_bf16 = [&](const std::vector<float>& vals, uint64_t* dst_va) {
    std::vector<uint16_t> buf(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) buf[i] = detail::f32_to_bf16_rn(vals[i]);
    bf16_owned.push_back(std::move(buf));
    const auto& stored = bf16_owned.back();
    push_bytes(reinterpret_cast<const uint8_t*>(stored.data()), stored.size() * 2u, dst_va);
  };

  const size_t pe3d_bytes = static_cast<size_t>(host.cfg.hidden_size) *
                            static_cast<size_t>(host.cfg.patch_dim_3d()) * 2u;
  const size_t pos_bytes = static_cast<size_t>(host.cfg.num_position_embeddings) *
                           static_cast<size_t>(host.cfg.hidden_size) * 2u;

  out.pre_off = 0u;
  push_bytes(host.patch_embed_3d_w, pe3d_bytes, &out.patch_embed_3d_w);
  push_f32_as_bf16(host.patch_embed_b_f32, &out.patch_embed_b);
  push_bytes(host.pos_embed_w, pos_bytes, &out.pos_embed_w);
  push_bytes(reinterpret_cast<const uint8_t*>(host.patch_embed_2d_f32.data()),
             host.patch_embed_2d_f32.size() * sizeof(float), &out.patch_embed_2d_f32);
  total = align256(total);
  out.pre_bytes = total - out.pre_off;

  for (int32_t l = 0; l < host.cfg.num_layers; ++l) {
    out.layer_offs[static_cast<size_t>(l)] = total;
    const auto& src = host.q8_layers[static_cast<size_t>(l)];
    auto& dst = out.layers[static_cast<size_t>(l)];
    push_f32_as_bf16(src.norm1_w, &dst.norm1_w);
    push_f32_as_bf16(src.norm1_b, &dst.norm1_b);
    push_bytes(src.q_w.data, src.q_w.byte_size, &dst.q_w);
    push_bytes(src.k_w.data, src.k_w.byte_size, &dst.k_w);
    push_bytes(src.v_w.data, src.v_w.byte_size, &dst.v_w);
    push_f32_as_bf16(src.q_b, &dst.q_b);
    push_f32_as_bf16(src.k_b, &dst.k_b);
    push_f32_as_bf16(src.v_b, &dst.v_b);
    push_bytes(src.proj_w.data, src.proj_w.byte_size, &dst.proj_w);
    push_f32_as_bf16(src.proj_b, &dst.proj_b);
    push_f32_as_bf16(src.norm2_w, &dst.norm2_w);
    push_f32_as_bf16(src.norm2_b, &dst.norm2_b);
    push_bytes(src.fc1_w.data, src.fc1_w.byte_size, &dst.fc1_w);
    push_f32_as_bf16(src.fc1_b, &dst.fc1_b);
    push_bytes(src.fc2_w.data, src.fc2_w.byte_size, &dst.fc2_w);
    push_f32_as_bf16(src.fc2_b, &dst.fc2_b);
    total = align256(total);
    out.layer_bytes[static_cast<size_t>(l)] = total - out.layer_offs[static_cast<size_t>(l)];
  }

  out.post_off = total;
  push_f32_as_bf16(host.merger_norm_w_f32, &out.merger_norm_w);
  push_f32_as_bf16(host.merger_norm_b_f32, &out.merger_norm_b);
  total = align256(total);
  out.post_bytes = total - out.post_off;

  uint64_t slab_va = 0;
  if (!alloc_slab(total, &slab_va, err)) return false;
  out.slab_base_va = slab_va;
  out.total_bytes = total;
  for (const auto& op : ops) {
    if (!h2d_slab(slab_va + op.off, op.src, op.n_bytes, err)) return false;
    *op.dst_va = slab_va + op.off;
  }
  return true;
}

[[nodiscard]] inline bool load_biweave_qwen4_trunk_host(
    const std::filesystem::path& path,
    BiweaveQwen4HostTrunk& out,
    std::string& err,
    const BiweaveQwen4VisionConfig& cfg = BiweaveQwen4VisionConfig::ForMuseGlimmer15()) {
  const std::filesystem::path resolved = resolve_biweave_trunk_path(path);
  if (resolved.empty()) {
    err = "BiweaveQwen4Vision: no trunk safetensors or gguf found at " + path.string();
    return false;
  }
  if (biweave_q8::is_gguf_file(resolved)) {
    return load_biweave_qwen4_trunk_gguf(resolved, out, err, cfg);
  }
  out = BiweaveQwen4HostTrunk{};
  out.cfg = cfg;
  if (!out.archive.add_file(resolved, err)) return false;
  out.ignored_native_merger_count = detail::count_ignored_native_mergers(out.archive);

  const int64_t D = cfg.hidden_size;
  const int64_t F = cfg.intermediate_size;
  const int64_t P = cfg.patch_size;

  auto req = [&](std::string_view bare, std::initializer_list<int64_t> shape) -> const uint8_t* {
    const auto* tv = detail::find_prefixed_or_bare(out.archive, bare);
    if (!detail::validate_bf16_shape(tv, bare, shape, err)) return nullptr;
    ++out.bound_tensor_count;
    out.trunk_bf16_bytes += tv->n_bytes;
    return tv->data;
  };

  out.patch_embed_3d_w = req("patch_embed.proj.weight", {D, cfg.in_channels, cfg.temporal_patch_size, P, P});
  out.patch_embed_b = req("patch_embed.proj.bias", {D});
  out.pos_embed_w = req("pos_embed.weight", {cfg.num_position_embeddings, D});
  if (!out.patch_embed_3d_w || !out.patch_embed_b || !out.pos_embed_w) return false;

  out.patch_embed_2d_f32.resize(static_cast<size_t>(D) * static_cast<size_t>(cfg.patch_dim_2d()));
  detail::build_conv2d_sum_f32(out.patch_embed_3d_w, cfg.hidden_size, cfg.in_channels,
                               cfg.patch_size, cfg.patch_size, out.patch_embed_2d_f32.data());

  out.layers.resize(static_cast<size_t>(cfg.num_layers));
  for (int32_t l = 0; l < cfg.num_layers; ++l) {
    auto& lp = out.layers[static_cast<size_t>(l)];
    const std::string pfx = "blocks." + std::to_string(l) + ".";
    lp.norm1_w = req(pfx + "norm1.weight", {D});
    lp.norm1_b = req(pfx + "norm1.bias", {D});
    lp.qkv_w = req(pfx + "attn.qkv.weight", {3 * D, D});
    lp.qkv_b = req(pfx + "attn.qkv.bias", {3 * D});
    lp.proj_w = req(pfx + "attn.proj.weight", {D, D});
    lp.proj_b = req(pfx + "attn.proj.bias", {D});
    lp.norm2_w = req(pfx + "norm2.weight", {D});
    lp.norm2_b = req(pfx + "norm2.bias", {D});
    lp.fc1_w = req(pfx + "mlp.linear_fc1.weight", {F, D});
    lp.fc1_b = req(pfx + "mlp.linear_fc1.bias", {F});
    lp.fc2_w = req(pfx + "mlp.linear_fc2.weight", {D, F});
    lp.fc2_b = req(pfx + "mlp.linear_fc2.bias", {D});
    if (!lp.norm1_w || !lp.norm1_b || !lp.qkv_w || !lp.qkv_b ||
        !lp.proj_w || !lp.proj_b || !lp.norm2_w || !lp.norm2_b ||
        !lp.fc1_w || !lp.fc1_b || !lp.fc2_w || !lp.fc2_b) {
      return false;
    }
  }

  out.merger_norm_w = req("merger.norm.weight", {D});
  out.merger_norm_b = req("merger.norm.bias", {D});
  if (!out.merger_norm_w || !out.merger_norm_b) return false;
  return true;
}

// Per-LLM Vision Projector:
//   x [N_merged, 4608] -> Linear(4608, llm_hidden) -> exact erf GELU -> Linear(llm_hidden, llm_hidden)
//   -> WeightlessRmsNorm (Muse Glimmer 1.5, RMS=1.0) OR LearnedGammaRmsNorm (oss120b, RMS=gamma)
namespace cpu_ops {

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline float dot_f32_fast(const float* a, const float* b, size_t K) noexcept {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  size_t k = 0;
  for (; k + 15u < K; k += 16u) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; k + 7u < K; k += 8u) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
  }
  float sum = hsum256_ps(acc0);
  for (; k < K; ++k) sum += a[k] * b[k];
  return sum;
}

inline void axpy_f32_fast(float* dst, const float* src, float w, size_t K) noexcept {
  __m256 wv = _mm256_set1_ps(w);
  size_t k = 0;
  for (; k + 7u < K; k += 8u) {
    __m256 dv = _mm256_loadu_ps(dst + k);
    __m256 sv = _mm256_loadu_ps(src + k);
    _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(wv, sv, dv));
  }
  for (; k < K; ++k) dst[k] += w * src[k];
}

inline void gemm_2x4_block(
    const float* x,
    int32_t M,
    int32_t K,
    const float* w0,
    const float* w1,
    const float* w2,
    const float* w3,
    float b0,
    float b1,
    float b2,
    float b3,
    float* y,
    int32_t N,
    int32_t n) noexcept {
  const size_t Ku = static_cast<size_t>(K);
  const size_t Nu = static_cast<size_t>(N);
  int32_t m = 0;
  for (; m + 1 < M; m += 2) {
    const float* xm0 = x + static_cast<size_t>(m) * Ku;
    const float* xm1 = xm0 + Ku;
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
    int32_t k = 0;
    for (; k + 7 < K; k += 8) {
      __m256 x0 = _mm256_loadu_ps(xm0 + k);
      __m256 x1 = _mm256_loadu_ps(xm1 + k);
      __m256 v0 = _mm256_loadu_ps(w0 + k);
      __m256 v1 = _mm256_loadu_ps(w1 + k);
      __m256 v2 = _mm256_loadu_ps(w2 + k);
      __m256 v3 = _mm256_loadu_ps(w3 + k);
      c00 = _mm256_fmadd_ps(x0, v0, c00);
      c10 = _mm256_fmadd_ps(x1, v0, c10);
      c01 = _mm256_fmadd_ps(x0, v1, c01);
      c11 = _mm256_fmadd_ps(x1, v1, c11);
      c02 = _mm256_fmadd_ps(x0, v2, c02);
      c12 = _mm256_fmadd_ps(x1, v2, c12);
      c03 = _mm256_fmadd_ps(x0, v3, c03);
      c13 = _mm256_fmadd_ps(x1, v3, c13);
    }
    float s00 = b0 + hsum256_ps(c00), s01 = b1 + hsum256_ps(c01);
    float s02 = b2 + hsum256_ps(c02), s03 = b3 + hsum256_ps(c03);
    float s10 = b0 + hsum256_ps(c10), s11 = b1 + hsum256_ps(c11);
    float s12 = b2 + hsum256_ps(c12), s13 = b3 + hsum256_ps(c13);
    for (; k < K; ++k) {
      s00 += xm0[k] * w0[k];
      s01 += xm0[k] * w1[k];
      s02 += xm0[k] * w2[k];
      s03 += xm0[k] * w3[k];
      s10 += xm1[k] * w0[k];
      s11 += xm1[k] * w1[k];
      s12 += xm1[k] * w2[k];
      s13 += xm1[k] * w3[k];
    }
    float* ym0 = y + static_cast<size_t>(m) * Nu + static_cast<size_t>(n);
    float* ym1 = ym0 + Nu;
    ym0[0] = s00;
    ym0[1] = s01;
    ym0[2] = s02;
    ym0[3] = s03;
    ym1[0] = s10;
    ym1[1] = s11;
    ym1[2] = s12;
    ym1[3] = s13;
  }
  for (; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * Ku;
    float* ym = y + static_cast<size_t>(m) * Nu + static_cast<size_t>(n);
    ym[0] = b0 + dot_f32_fast(xm, w0, Ku);
    ym[1] = b1 + dot_f32_fast(xm, w1, Ku);
    ym[2] = b2 + dot_f32_fast(xm, w2, Ku);
    ym[3] = b3 + dot_f32_fast(xm, w3, Ku);
  }
}
#else
inline float dot_f32_fast(const float* a, const float* b, size_t K) noexcept {
  float sum = 0.0f;
  for (size_t k = 0; k < K; ++k) sum += a[k] * b[k];
  return sum;
}

inline void axpy_f32_fast(float* dst, const float* src, float w, size_t K) noexcept {
  for (size_t k = 0; k < K; ++k) dst[k] += w * src[k];
}
#endif

}  // namespace cpu_ops

struct BiweaveVisionProjector {
  int32_t in_dim = 4608;
  int32_t out_dim = 6656;
  BiweaveAdapterNormMode norm_mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  float norm_eps = 1e-5f;

  // Row-major F32 weights: fc1_w [out_dim, in_dim], fc1_b [out_dim],
  //                        fc2_w [out_dim, out_dim], fc2_b [out_dim],
  //                        norm_gamma [out_dim] (used when LearnedGammaRmsNorm).
  std::vector<float> fc1_w;
  std::vector<float> fc1_b;
  std::vector<float> fc2_w;
  std::vector<float> fc2_b;
  std::vector<float> norm_gamma;

  void forward(
      std::span<const float> merged_4608,
      int32_t n_tokens,
      std::vector<float>& out_hidden,
      int32_t num_threads = 0) const {
    const size_t N = static_cast<size_t>(n_tokens);
    const size_t I = static_cast<size_t>(in_dim);
    const size_t O = static_cast<size_t>(out_dim);
    out_hidden.resize(N * O);
    if (N == 0) return;

    const size_t hw = static_cast<size_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const size_t raw_nt = std::clamp<size_t>((num_threads > 0) ? static_cast<size_t>(num_threads) : hw, 1u, N);
    const size_t nt = (N * O * (I + O) < 262144u) ? 1u : raw_nt;

    auto worker = [&](size_t tid) {
      const size_t t0 = (N * tid) / nt;
      const size_t t1 = (N * (tid + 1u)) / nt;
      std::vector<float> mid(O);
      for (size_t t = t0; t < t1; ++t) {
        const float* x = merged_4608.data() + t * I;
        for (size_t r = 0; r < O; ++r) {
          const float* wr = fc1_w.data() + r * I;
          const float bias = fc1_b.empty() ? 0.0f : fc1_b[r];
          mid[r] = detail::gelu_exact_erf(bias + cpu_ops::dot_f32_fast(x, wr, I));
        }
        float* y = out_hidden.data() + t * O;
        double sum_sq = 0.0;
        for (size_t r = 0; r < O; ++r) {
          const float* wr = fc2_w.data() + r * O;
          const float bias = fc2_b.empty() ? 0.0f : fc2_b[r];
          const float acc = bias + cpu_ops::dot_f32_fast(mid.data(), wr, O);
          y[r] = acc;
          sum_sq += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(O) + static_cast<double>(norm_eps)));
        if (norm_mode == BiweaveAdapterNormMode::WeightlessRmsNorm) {
          for (size_t r = 0; r < O; ++r) y[r] *= inv_rms;
        } else {
          for (size_t r = 0; r < O; ++r) {
            const float g = (r < norm_gamma.size()) ? norm_gamma[r] : 1.0f;
            y[r] = (y[r] * inv_rms) * g;
          }
        }
      }
    };

    if (nt <= 1u) {
      worker(0);
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
  }
};

namespace cpu_ops {

inline void layernorm_bf16_params(
    const float* x,
    const uint8_t* w_bf16,
    const uint8_t* b_bf16,
    int32_t rows,
    int32_t dim,
    float eps,
    float* out) noexcept {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double mean = 0.0;
    for (int32_t c = 0; c < dim; ++c) mean += static_cast<double>(xr[c]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double d = static_cast<double>(xr[c]) - mean;
      var += d * d;
    }
    var /= static_cast<double>(dim);
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
    const float mean_f = static_cast<float>(mean);
    for (int32_t c = 0; c < dim; ++c) {
      const float w = detail::bf16_to_f32(detail::load_le16(w_bf16 + static_cast<size_t>(c) * 2u));
      const float b = detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(c) * 2u));
      yr[c] = (xr[c] - mean_f) * inv_std * w + b;
    }
  }
}

inline void linear_bf16_mt(
    const float* x,         // [M, K]
    const uint8_t* w_bf16,  // [N, K]
    const uint8_t* b_bf16,  // [N] (nullable)
    int32_t M,
    int32_t N,
    int32_t K,
    float* y,               // [M, N]
    int32_t num_threads = 0) {
  const int32_t hw = static_cast<int32_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  const int32_t raw_nt = std::clamp((num_threads > 0) ? num_threads : hw, 1, std::max<int32_t>(1, N));
  const int32_t nt = (static_cast<int64_t>(M) * N * K < 262144) ? 1 : raw_nt;
  auto worker = [&](int32_t tid) {
    const int32_t n0 = (N * tid) / nt;
    const int32_t n1 = (N * (tid + 1)) / nt;
    const size_t Ku = static_cast<size_t>(K);
#if defined(__AVX2__) && defined(__FMA__)
    std::vector<float> wblk(4u * Ku);
#else
    std::vector<float> wblk(Ku);
#endif
    auto unpack_row = [&](int32_t row_idx, float* dst) {
      const uint8_t* wp = w_bf16 + static_cast<size_t>(row_idx) * Ku * 2u;
      for (int32_t k = 0; k < K; ++k) {
        dst[static_cast<size_t>(k)] =
            detail::bf16_to_f32(detail::load_le16(wp + static_cast<size_t>(k) * 2u));
      }
    };
    int32_t n = n0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; n + 3 < n1; n += 4) {
      float* w0 = wblk.data() + 0u * Ku;
      float* w1 = wblk.data() + 1u * Ku;
      float* w2 = wblk.data() + 2u * Ku;
      float* w3 = wblk.data() + 3u * Ku;
      unpack_row(n + 0, w0);
      unpack_row(n + 1, w1);
      unpack_row(n + 2, w2);
      unpack_row(n + 3, w3);
      const float b0 = b_bf16 ? detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n + 0) * 2u)) : 0.0f;
      const float b1 = b_bf16 ? detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n + 1) * 2u)) : 0.0f;
      const float b2 = b_bf16 ? detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n + 2) * 2u)) : 0.0f;
      const float b3 = b_bf16 ? detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n + 3) * 2u)) : 0.0f;
      gemm_2x4_block(x, M, K, w0, w1, w2, w3, b0, b1, b2, b3, y, N, n);
    }
#endif
    for (; n < n1; ++n) {
      unpack_row(n, wblk.data());
      const float bias = b_bf16 ? detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n) * 2u)) : 0.0f;
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * Ku;
        y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            bias + dot_f32_fast(xm, wblk.data(), Ku);
      }
    }
  };
  if (nt <= 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
}

inline void linear_f32_mt_bias_f32(
    const float* x,      // [M, K]
    const float* w_f32,  // [N, K]
    const float* b_f32,  // [N] (nullable)
    int32_t M,
    int32_t N,
    int32_t K,
    float* y,            // [M, N]
    int32_t num_threads = 0) {
  const int32_t hw = static_cast<int32_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  const int32_t raw_nt = std::clamp((num_threads > 0) ? num_threads : hw, 1, std::max<int32_t>(1, N));
  const int32_t nt = (static_cast<int64_t>(M) * N * K < 262144) ? 1 : raw_nt;
  auto worker = [&](int32_t tid) {
    const int32_t n0 = (N * tid) / nt;
    const int32_t n1 = (N * (tid + 1)) / nt;
    const size_t Ku = static_cast<size_t>(K);
    int32_t n = n0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; n + 3 < n1; n += 4) {
      const float* w0 = w_f32 + static_cast<size_t>(n + 0) * Ku;
      const float* w1 = w_f32 + static_cast<size_t>(n + 1) * Ku;
      const float* w2 = w_f32 + static_cast<size_t>(n + 2) * Ku;
      const float* w3 = w_f32 + static_cast<size_t>(n + 3) * Ku;
      const float b0 = b_f32 ? b_f32[n + 0] : 0.0f;
      const float b1 = b_f32 ? b_f32[n + 1] : 0.0f;
      const float b2 = b_f32 ? b_f32[n + 2] : 0.0f;
      const float b3 = b_f32 ? b_f32[n + 3] : 0.0f;
      gemm_2x4_block(x, M, K, w0, w1, w2, w3, b0, b1, b2, b3, y, N, n);
    }
#endif
    for (; n < n1; ++n) {
      const float* wn = w_f32 + static_cast<size_t>(n) * Ku;
      const float bias = b_f32 ? b_f32[n] : 0.0f;
      for (int32_t m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * Ku;
        y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            bias + dot_f32_fast(xm, wn, Ku);
      }
    }
  };
  if (nt <= 1) {
    worker(0);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  for (int32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
}

inline void linear_f32_mt(
    const float* x,         // [M, K]
    const float* w_f32,     // [N, K]
    const uint8_t* b_bf16,  // [N] (nullable)
    int32_t M,
    int32_t N,
    int32_t K,
    float* y,
    int32_t num_threads = 0) {
  std::vector<float> b_f32;
  const float* bp = nullptr;
  if (b_bf16) {
    b_f32.resize(static_cast<size_t>(N));
    for (int32_t n = 0; n < N; ++n) {
      b_f32[static_cast<size_t>(n)] =
          detail::bf16_to_f32(detail::load_le16(b_bf16 + static_cast<size_t>(n) * 2u));
    }
    bp = b_f32.data();
  }
  linear_f32_mt_bias_f32(x, w_f32, bp, M, N, K, y, num_threads);
}

inline void apply_rope_rotate_half(
    float* qk,          // [S, num_heads * head_dim]
    const float* cos_t, // [S, head_dim]
    const float* sin_t, // [S, head_dim]
    int32_t S,
    int32_t num_heads,
    int32_t head_dim) noexcept {
  const int32_t half = head_dim / 2;
  const int32_t D = num_heads * head_dim;
  for (int32_t s = 0; s < S; ++s) {
    const float* cs = cos_t + static_cast<size_t>(s) * static_cast<size_t>(head_dim);
    const float* sn = sin_t + static_cast<size_t>(s) * static_cast<size_t>(head_dim);
    float* row = qk + static_cast<size_t>(s) * static_cast<size_t>(D);
    for (int32_t h = 0; h < num_heads; ++h) {
      float* vh = row + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
      for (int32_t d = 0; d < half; ++d) {
        const float x1 = vh[d];
        const float x2 = vh[d + half];
        vh[d] = x1 * cs[d] - x2 * sn[d];
        vh[d + half] = x2 * cs[d + half] + x1 * sn[d + half];
      }
    }
  }
}

}  // namespace cpu_ops

// Clean-room reference CPU forward pass for Biweave Qwen4 ViT trunk.
// Outputs post-`merger.norm` 2x2 spatial-merged features `[num_merged_tokens, 4608]`
// in locked subpatch-major `yrow[k * 1152 + c]` order (ready for any LLM's `vision_proj`).
class BiweaveQwen4CpuEngine {
 public:
  static void encode_trunk(
      const BiweaveQwen4HostTrunk& trunk,
      const PreprocessedBiweaveClip& clip,
      std::vector<float>& out_merged_4608,
      int32_t num_threads = 0) {
    const auto& cfg = trunk.cfg;
    const int32_t S = clip.num_patches;
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    const int32_t H = cfg.num_heads;
    const int32_t HD = cfg.head_dim;

    const BiweaveVisionSchedule sched =
        build_biweave_vision_schedule(clip.grid_t, clip.grid_h, clip.grid_w, cfg);

    // 1. Patch embedding: FP32-summed Conv2d fast path for single images, Conv3d for video pairs.
    std::vector<float> hidden(static_cast<size_t>(S) * static_cast<size_t>(D));
    if (trunk.is_q8_gguf) {
      if (clip.is_single_image_fast_path) {
        biweave_q8::linear_f32_cpu(
            clip.patches_2d_f32.data(), trunk.patch_embed_2d_f32.data(),
            trunk.patch_embed_b_f32.data(), S, D, cfg.patch_dim_2d(), hidden.data(), num_threads);
      } else {
        cpu_ops::linear_bf16_mt(
            clip.patches_3d_f32.data(), trunk.patch_embed_3d_w,
            nullptr, S, D, cfg.patch_dim_3d(), hidden.data(), num_threads);
        for (int32_t s = 0; s < S; ++s) {
          float* dst = hidden.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
          for (int32_t c = 0; c < D; ++c) dst[c] += trunk.patch_embed_b_f32[static_cast<size_t>(c)];
        }
      }
    } else if (clip.is_single_image_fast_path) {
      cpu_ops::linear_f32_mt(
          clip.patches_2d_f32.data(), trunk.patch_embed_2d_f32.data(),
          trunk.patch_embed_b, S, D, cfg.patch_dim_2d(), hidden.data(), num_threads);
    } else {
      cpu_ops::linear_bf16_mt(
          clip.patches_3d_f32.data(), trunk.patch_embed_3d_w,
          trunk.patch_embed_b, S, D, cfg.patch_dim_3d(), hidden.data(), num_threads);
    }

    // 2. Add bilinearly interpolated align_corners=true 48x48 pos_embed (no ln_pre).
    for (int32_t s = 0; s < S; ++s) {
      float* dst = hidden.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
      for (int32_t corner = 0; corner < 4; ++corner) {
        const int32_t idx = sched.pos_idx[static_cast<size_t>(s) * 4u + static_cast<size_t>(corner)];
        const float w = sched.pos_w[static_cast<size_t>(s) * 4u + static_cast<size_t>(corner)];
        const uint8_t* prow = trunk.pos_embed_w + static_cast<size_t>(idx) * static_cast<size_t>(D) * 2u;
        for (int32_t c = 0; c < D; ++c) {
          dst[c] += w * detail::bf16_to_f32(detail::load_le16(prow + static_cast<size_t>(c) * 2u));
        }
      }
    }

    // 3. Q8_0 GGUF fast CPU path (pre-split Q/K/V, K_pad=4352 exact zero-padded MLP).
    if (trunk.is_q8_gguf) {
      const int32_t F_pad = trunk.intermediate_size_padded;
      std::vector<float> norm_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
      std::vector<float> q_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
      std::vector<float> k_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
      std::vector<float> v_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
      std::vector<float> attn_ctx(static_cast<size_t>(S) * static_cast<size_t>(D));
      std::vector<float> mlp_mid(static_cast<size_t>(S) * static_cast<size_t>(F_pad));

      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& ly = trunk.q8_layers[static_cast<size_t>(l)];
        biweave_q8::layernorm_f32_cpu(
            hidden.data(), ly.norm1_w.data(), ly.norm1_b.data(), S, D, cfg.layer_norm_eps, norm_buf.data());
        biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.q_w, ly.q_b.data(), S, q_buf.data(), false, num_threads);
        biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.k_w, ly.k_b.data(), S, k_buf.data(), false, num_threads);
        biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.v_w, ly.v_b.data(), S, v_buf.data(), false, num_threads);
        cpu_ops::apply_rope_rotate_half(q_buf.data(), sched.rope_cos.data(), sched.rope_sin.data(), S, H, HD);
        cpu_ops::apply_rope_rotate_half(k_buf.data(), sched.rope_cos.data(), sched.rope_sin.data(), S, H, HD);
        biweave_q8::segmented_sdpa_f32_cpu(
            q_buf.data(), k_buf.data(), v_buf.data(), sched.cu_seqlens, S, D, H, HD, attn_ctx.data());
        biweave_q8::q8_0_linear_cpu(attn_ctx.data(), ly.proj_w, ly.proj_b.data(), S, hidden.data(), true, num_threads);

        biweave_q8::layernorm_f32_cpu(
            hidden.data(), ly.norm2_w.data(), ly.norm2_b.data(), S, D, cfg.layer_norm_eps, norm_buf.data());
        biweave_q8::q8_0_linear_cpu(norm_buf.data(), ly.fc1_w, ly.fc1_b.data(), S, mlp_mid.data(), false, num_threads);
        for (int32_t s = 0; s < S; ++s) {
          float* row = mlp_mid.data() + static_cast<size_t>(s) * static_cast<size_t>(F_pad);
          for (int32_t c = 0; c < F; ++c) row[c] = detail::gelu_pytorch_tanh(row[c]);
          // Block-134 zero-tail invariant: explicitly zero padded lanes [F .. F_pad) so
          // half-split 32-wide blocks (e.g. 4304 = 134*32 + 16) never carry stale/non-zero tail lanes.
          for (int32_t c = F; c < F_pad; ++c) row[c] = 0.0f;
        }
        biweave_q8::q8_0_linear_cpu(mlp_mid.data(), ly.fc2_w, ly.fc2_b.data(), S, hidden.data(), true, num_threads);
      }

      out_merged_4608.resize(static_cast<size_t>(S) * static_cast<size_t>(D));
      biweave_q8::layernorm_f32_cpu(
          hidden.data(), trunk.merger_norm_w_f32.data(), trunk.merger_norm_b_f32.data(),
          S, D, cfg.layer_norm_eps, out_merged_4608.data());
      return;
    }

    // 3b. BF16 safetensors path: 27 full-attention pre-norm ViT layers with per-temporal-slice cu_seqlens.
    std::vector<float> norm_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> qkv_buf(static_cast<size_t>(S) * static_cast<size_t>(3 * D));
    std::vector<float> q_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> k_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> v_buf(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> attn_ctx(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> proj_out(static_cast<size_t>(S) * static_cast<size_t>(D));
    std::vector<float> mlp_mid(static_cast<size_t>(S) * static_cast<size_t>(F));
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& lp = trunk.layers[static_cast<size_t>(l)];

      // LayerNorm1 (eps=1e-6) -> fused QKV -> unpack [S, 3, D] -> Q, K, V
      cpu_ops::layernorm_bf16_params(
          hidden.data(), lp.norm1_w, lp.norm1_b, S, D, cfg.layer_norm_eps, norm_buf.data());
      cpu_ops::linear_bf16_mt(
          norm_buf.data(), lp.qkv_w, lp.qkv_b, S, 3 * D, D, qkv_buf.data(), num_threads);
      for (int32_t s = 0; s < S; ++s) {
        const float* src = qkv_buf.data() + static_cast<size_t>(s) * static_cast<size_t>(3 * D);
        std::memcpy(q_buf.data() + static_cast<size_t>(s) * static_cast<size_t>(D), src + 0 * D, static_cast<size_t>(D) * 4u);
        std::memcpy(k_buf.data() + static_cast<size_t>(s) * static_cast<size_t>(D), src + 1 * D, static_cast<size_t>(D) * 4u);
        std::memcpy(v_buf.data() + static_cast<size_t>(s) * static_cast<size_t>(D), src + 2 * D, static_cast<size_t>(D) * 4u);
      }

      // Axial 2D RoPE on Q and K in FP32
      cpu_ops::apply_rope_rotate_half(q_buf.data(), sched.rope_cos.data(), sched.rope_sin.data(), S, H, HD);
      cpu_ops::apply_rope_rotate_half(k_buf.data(), sched.rope_cos.data(), sched.rope_sin.data(), S, H, HD);

      // Bidirectional per-temporal-slice SDPA (strictly within each cu_seqlens segment, MT + SIMD)
      const size_t n_segs = sched.cu_seqlens.size() - 1u;
      const int32_t hw_sdpa = static_cast<int32_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
      const int32_t nt_sdpa = (num_threads > 0) ? num_threads : hw_sdpa;
      const size_t HDu = static_cast<size_t>(HD);
      for (size_t seg = 0; seg < n_segs; ++seg) {
        const int32_t seg_start = sched.cu_seqlens[seg];
        const int32_t seg_end = sched.cu_seqlens[seg + 1u];
        const int32_t L = seg_end - seg_start;
        if (L <= 0) continue;
        const int32_t nt_use = (L < 16) ? 1 : std::clamp(nt_sdpa, 1, L);
        auto sdpa_worker = [&](int32_t tid) {
          const int32_t q0 = (L * tid) / nt_use;
          const int32_t q1 = (L * (tid + 1)) / nt_use;
          std::vector<float> scores(static_cast<size_t>(L));
          for (int32_t qi = q0; qi < q1; ++qi) {
            const int32_t gs = seg_start + qi;
            for (int32_t h = 0; h < H; ++h) {
              const float* qh = q_buf.data() + static_cast<size_t>(gs) * static_cast<size_t>(D) +
                                static_cast<size_t>(h) * HDu;
              float max_s = -std::numeric_limits<float>::infinity();
              for (int32_t ki = 0; ki < L; ++ki) {
                const float* kh = k_buf.data() + static_cast<size_t>(seg_start + ki) * static_cast<size_t>(D) +
                                  static_cast<size_t>(h) * HDu;
                const float s_val = cpu_ops::dot_f32_fast(qh, kh, HDu) * scale;
                scores[static_cast<size_t>(ki)] = s_val;
                if (s_val > max_s) max_s = s_val;
              }
              double denom = 0.0;
              for (int32_t ki = 0; ki < L; ++ki) {
                const float e = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                scores[static_cast<size_t>(ki)] = e;
                denom += static_cast<double>(e);
              }
              const float inv_denom = static_cast<float>(1.0 / denom);
              float* out_h = attn_ctx.data() + static_cast<size_t>(gs) * static_cast<size_t>(D) +
                             static_cast<size_t>(h) * HDu;
              std::fill(out_h, out_h + HD, 0.0f);
              for (int32_t ki = 0; ki < L; ++ki) {
                const float w = scores[static_cast<size_t>(ki)] * inv_denom;
                const float* vh = v_buf.data() + static_cast<size_t>(seg_start + ki) * static_cast<size_t>(D) +
                                  static_cast<size_t>(h) * HDu;
                cpu_ops::axpy_f32_fast(out_h, vh, w, HDu);
              }
            }
          }
        };
        if (nt_use <= 1) {
          sdpa_worker(0);
        } else {
          std::vector<std::thread> pool;
          pool.reserve(static_cast<size_t>(nt_use));
          for (int32_t t = 0; t < nt_use; ++t) pool.emplace_back(sdpa_worker, t);
          for (auto& th : pool) th.join();
        }
      }

      // Attn output projection + residual
      cpu_ops::linear_bf16_mt(
          attn_ctx.data(), lp.proj_w, lp.proj_b, S, D, D, proj_out.data(), num_threads);
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

      // LayerNorm2 (eps=1e-6) -> MLP (gelu_pytorch_tanh) + residual
      cpu_ops::layernorm_bf16_params(
          hidden.data(), lp.norm2_w, lp.norm2_b, S, D, cfg.layer_norm_eps, norm_buf.data());
      cpu_ops::linear_bf16_mt(
          norm_buf.data(), lp.fc1_w, lp.fc1_b, S, F, D, mlp_mid.data(), num_threads);
      for (float& v : mlp_mid) v = detail::gelu_pytorch_tanh(v);
      cpu_ops::linear_bf16_mt(
          mlp_mid.data(), lp.fc2_w, lp.fc2_b, S, D, F, proj_out.data(), num_threads);
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];
    }

    // 4. Frozen trunk `merger.norm` (LayerNorm eps=1e-6) BEFORE 2x2 spatial concat.
    // Because patches are already in locked `(t, bh, bw, mh, mw)` block order, the
    // normalized `[S, 1152]` buffer IS already contiguous subpatch-major `[N_merged, 4608]`!
    out_merged_4608.resize(static_cast<size_t>(S) * static_cast<size_t>(D));
    cpu_ops::layernorm_bf16_params(
        hidden.data(), trunk.merger_norm_w, trunk.merger_norm_b,
        S, D, cfg.layer_norm_eps, out_merged_4608.data());
  }
};

}  // namespace kps::keel::biweave_vision
