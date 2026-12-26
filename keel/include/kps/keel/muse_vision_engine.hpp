// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Muse Glimmer 1.5 Vision Tower Loader & GPU Runner.
//
// Loads the 809 BF16 `model.vision_*` tensors from a single safetensors file
// (either extracted `muse_vision.safetensors` or `model-00012-of-00012.safetensors`)
// into one contiguous GPU slab (zero quantization loss, ~3.67 GiB), and encodes
// PreprocessedMuseImage buffers through all 50 ViT-G/14 layers + 2x2 pixel shuffle
// + dual-GELU vision_adapter + vision_projection + weightless perception_emb_norm.

#pragma once

#include "kps/keel/muse_glimmer_loader.hpp"
#include "kps/keel/muse_vision_config.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::muse_vision {

struct VisionLayerPtrs {
  uint64_t norm1_w = 0, norm1_b = 0;
  uint64_t q_w = 0, q_b = 0;
  uint64_t k_w = 0, k_b = 0;
  uint64_t v_w = 0, v_b = 0;
  uint64_t o_w = 0, o_b = 0;
  uint64_t norm2_w = 0, norm2_b = 0;
  uint64_t fc1_w = 0, fc1_b = 0;
  uint64_t fc2_w = 0, fc2_b = 0;
};

struct VisionWeightsLayout {
  MuseVisionConfig cfg = MuseVisionConfig::DefaultGlimmer15();
  uint64_t slab_base_va = 0;
  size_t total_bytes = 0;
  size_t pre_off = 0;
  size_t pre_bytes = 0;
  size_t post_off = 0;
  size_t post_bytes = 0;
  size_t max_layer_bytes = 0;
  std::array<size_t, 50> layer_offs{};
  std::array<size_t, 50> layer_bytes{};
  uint64_t patch_embed_w = 0;
  uint64_t pos_emb_table = 0;
  uint64_t ln_pre_w = 0, ln_pre_b = 0;
  uint64_t ln_post_w = 0, ln_post_b = 0;
  uint64_t adapter_fc1_w = 0;
  uint64_t adapter_fc2_w = 0;
  uint64_t vision_proj_w = 0;
  std::array<VisionLayerPtrs, 50> layers{};

  [[nodiscard]] size_t stage_buffer_bytes() const noexcept {
    return std::max({pre_bytes, max_layer_bytes, post_bytes});
  }

  [[nodiscard]] uint64_t rebase_pre(uint64_t va, uint64_t stage_base_va) const noexcept {
    return stage_base_va + (va - (slab_base_va + static_cast<uint64_t>(pre_off)));
  }

  [[nodiscard]] uint64_t rebase_post(uint64_t va, uint64_t stage_base_va) const noexcept {
    return stage_base_va + (va - (slab_base_va + static_cast<uint64_t>(post_off)));
  }

  [[nodiscard]] VisionLayerPtrs rebased_layer(int32_t l, uint64_t stage_base_va) const noexcept {
    const auto& src = layers[static_cast<size_t>(l)];
    const uint64_t base_va = slab_base_va + static_cast<uint64_t>(layer_offs[static_cast<size_t>(l)]);
    auto r = [&](uint64_t va) noexcept -> uint64_t { return stage_base_va + (va - base_va); };
    VisionLayerPtrs out{};
    out.norm1_w = r(src.norm1_w); out.norm1_b = r(src.norm1_b);
    out.q_w = r(src.q_w); out.q_b = r(src.q_b);
    out.k_w = r(src.k_w); out.k_b = r(src.k_b);
    out.v_w = r(src.v_w); out.v_b = r(src.v_b);
    out.o_w = r(src.o_w); out.o_b = r(src.o_b);
    out.norm2_w = r(src.norm2_w); out.norm2_b = r(src.norm2_b);
    out.fc1_w = r(src.fc1_w); out.fc1_b = r(src.fc1_b);
    out.fc2_w = r(src.fc2_w); out.fc2_b = r(src.fc2_b);
    return out;
  }
};

struct VisionScratchLayout {
  int32_t cap_patches = 0;
  size_t total_bytes = 0;
  size_t pixel_bf16_off = 0;
  size_t hidden_f32_off = 0;
  size_t norm_bf16_off = 0;  // reused for attn_bf16
  size_t q_f32_off = 0;      // reused for patch_f32
  size_t k_f32_off = 0;
  size_t v_f32_off = 0;
  size_t mlp_bf16_off = 0;
  size_t merged_bf16_off = 0;
  size_t ad1_bf16_off = 0;
  size_t ad2_bf16_off = 0;
  size_t out_f32_off = 0;
  size_t win_idx_off = 0;
  size_t merged_src_off = 0;
  size_t cu_win_off = 0;
  size_t cu_full_off = 0;
  size_t pos_idx_off = 0;
  size_t pos_w_off = 0;
  size_t rope_cos_off = 0;
  size_t rope_sin_off = 0;

  static size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t{255u}; }

  static VisionScratchLayout Build(int32_t max_patches, const MuseVisionConfig& cfg) noexcept {
    VisionScratchLayout l;
    const int32_t S = std::max<int32_t>(16, max_patches);
    const int32_t N = (S + 3) / 4;
    l.cap_patches = S;
    size_t cur = 0;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = align256(cur + bytes);
      return o;
    };
    l.pixel_bf16_off = push(static_cast<size_t>(S) * cfg.patch_dim() * 2u);
    l.hidden_f32_off = push(static_cast<size_t>(S) * cfg.hidden_size * 4u);
    l.norm_bf16_off = push(static_cast<size_t>(S) * cfg.hidden_size * 2u);
    l.q_f32_off = push(static_cast<size_t>(S) * cfg.hidden_size * 4u);
    l.k_f32_off = push(static_cast<size_t>(S) * cfg.hidden_size * 4u);
    l.v_f32_off = push(static_cast<size_t>(S) * cfg.hidden_size * 4u);
    l.mlp_bf16_off = push(static_cast<size_t>(S) * cfg.intermediate_size * 2u);
    l.merged_bf16_off = push(static_cast<size_t>(N) * cfg.out_hidden_size * 2u);
    l.ad1_bf16_off = push(static_cast<size_t>(N) * cfg.projector_hidden_size * 2u);
    l.ad2_bf16_off = push(static_cast<size_t>(N) * cfg.projector_hidden_size * 2u);
    l.out_f32_off = push(static_cast<size_t>(N) * cfg.text_hidden_size * 4u);
    l.win_idx_off = push(static_cast<size_t>(S) * 4u);
    l.merged_src_off = push(static_cast<size_t>(N) * 16u);
    l.cu_win_off = push(static_cast<size_t>(S + 4) * 4u);
    l.cu_full_off = push(16u);
    l.pos_idx_off = push(static_cast<size_t>(S) * 16u);
    l.pos_w_off = push(static_cast<size_t>(S) * 16u);
    l.rope_cos_off = push(static_cast<size_t>(S) * cfg.head_dim * 4u);
    l.rope_sin_off = push(static_cast<size_t>(S) * cfg.head_dim * 4u);
    l.total_bytes = cur;
    return l;
  }
};

struct VisionKernelTable {
  const void* bf16_wmma64 = nullptr;
  const void* pos_ln_gather_bf16 = nullptr;
  const void* layernorm_bf16 = nullptr;
  const void* rope2d_f32 = nullptr;
  const void* attn_f32 = nullptr;
  const void* unperm_ln_shuffle_bf16 = nullptr;
  const void* rmsnorm_f32 = nullptr;
  const void* scatter_rows_f32 = nullptr;

  [[nodiscard]] bool ready() const noexcept {
    return bf16_wmma64 && pos_ln_gather_bf16 && layernorm_bf16 && rope2d_f32 &&
           attn_f32 && unperm_ln_shuffle_bf16 && rmsnorm_f32 && scatter_rows_f32;
  }
};

// Resolves a vision safetensors path (either a file or a model dir containing
// muse_vision.safetensors or model-00012-of-00012.safetensors).
[[nodiscard]] inline std::filesystem::path resolve_vision_safetensors_path(
    const std::filesystem::path& path) {
  namespace fs = std::filesystem;
  if (fs::is_regular_file(path)) return path;
  if (fs::is_directory(path)) {
    const fs::path compact = path / "muse_vision.safetensors";
    if (fs::is_regular_file(compact)) return compact;
    const fs::path shard12 = path / "model-00012-of-00012.safetensors";
    if (fs::is_regular_file(shard12)) return shard12;
  }
  return {};
}

template <typename AllocFn, typename H2dFn>
[[nodiscard]] inline bool load_vision_weights_to_slab(
    const std::filesystem::path& path,
    VisionWeightsLayout& out,
    AllocFn&& alloc_slab,
    H2dFn&& h2d_slab,
    std::string& err) {
  const std::filesystem::path resolved = resolve_vision_safetensors_path(path);
  if (resolved.empty()) {
    err = "MuseVision: no muse_vision.safetensors or model-00012-of-00012.safetensors at " +
          path.string();
    return false;
  }
  MuseSafetensorsArchive arch;
  if (!arch.add_file(resolved, err)) return false;

  struct CopyEntry {
    const MuseTensorView* tv = nullptr;
    uint64_t* dst_va = nullptr;
    size_t off = 0;
  };
  std::vector<CopyEntry> entries;
  entries.reserve(820);
  size_t total = 0;
  auto align256 = [](size_t v) noexcept { return (v + 255u) & ~size_t{255u}; };

  out = VisionWeightsLayout{};
  auto req = [&](std::string_view name, uint64_t* dst_va,
                 std::initializer_list<int64_t> expect_shape) -> bool {
    const MuseTensorView* tv = arch.find(name);
    if (!tv || !tv->valid()) {
      err = "MuseVision: missing tensor " + std::string(name);
      return false;
    }
    if (tv->dtype != MuseTensorDtype::BF16) {
      err = "MuseVision: expected BF16 tensor " + std::string(name);
      return false;
    }
    if (tv->shape.size() != expect_shape.size()) {
      err = "MuseVision: rank mismatch on " + std::string(name);
      return false;
    }
    size_t idx = 0;
    for (int64_t d : expect_shape) {
      if (tv->shape[idx++] != d) {
        err = "MuseVision: shape mismatch on " + std::string(name);
        return false;
      }
    }
    const size_t off = total;
    total = align256(total + tv->n_bytes);
    entries.push_back({tv, dst_va, off});
    return true;
  };

  const auto& c = out.cfg;
  out.pre_off = total;
  if (!req("model.vision_tower.patch_embedder.patch_embedding.weight", &out.patch_embed_w,
           {c.hidden_size, c.patch_dim()}) ||
      !req("model.vision_tower.patch_embedder.position_embedding_table.weight", &out.pos_emb_table,
           {c.pos_emb_height * c.pos_emb_width, c.hidden_size}) ||
      !req("model.vision_tower.ln_pre.weight", &out.ln_pre_w, {c.hidden_size}) ||
      !req("model.vision_tower.ln_pre.bias", &out.ln_pre_b, {c.hidden_size})) {
    return false;
  }
  out.pre_bytes = total - out.pre_off;

  for (int32_t l = 0; l < c.num_layers; ++l) {
    const std::string pfx = "model.vision_tower.layers." + std::to_string(l) + ".";
    auto& lp = out.layers[static_cast<size_t>(l)];
    out.layer_offs[static_cast<size_t>(l)] = total;
    if (!req(pfx + "norm1.weight", &lp.norm1_w, {c.hidden_size}) ||
        !req(pfx + "norm1.bias", &lp.norm1_b, {c.hidden_size}) ||
        !req(pfx + "attn.q_proj.weight", &lp.q_w, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attn.q_proj.bias", &lp.q_b, {c.hidden_size}) ||
        !req(pfx + "attn.k_proj.weight", &lp.k_w, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attn.k_proj.bias", &lp.k_b, {c.hidden_size}) ||
        !req(pfx + "attn.v_proj.weight", &lp.v_w, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attn.v_proj.bias", &lp.v_b, {c.hidden_size}) ||
        !req(pfx + "attn.proj.weight", &lp.o_w, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attn.proj.bias", &lp.o_b, {c.hidden_size}) ||
        !req(pfx + "norm2.weight", &lp.norm2_w, {c.hidden_size}) ||
        !req(pfx + "norm2.bias", &lp.norm2_b, {c.hidden_size}) ||
        !req(pfx + "mlp.fc1.weight", &lp.fc1_w, {c.intermediate_size, c.hidden_size}) ||
        !req(pfx + "mlp.fc1.bias", &lp.fc1_b, {c.intermediate_size}) ||
        !req(pfx + "mlp.fc2.weight", &lp.fc2_w, {c.hidden_size, c.intermediate_size}) ||
        !req(pfx + "mlp.fc2.bias", &lp.fc2_b, {c.hidden_size})) {
      return false;
    }
    const size_t lbytes = total - out.layer_offs[static_cast<size_t>(l)];
    out.layer_bytes[static_cast<size_t>(l)] = lbytes;
    out.max_layer_bytes = std::max(out.max_layer_bytes, lbytes);
  }

  out.post_off = total;
  if (!req("model.vision_tower.ln_post.weight", &out.ln_post_w, {c.hidden_size}) ||
      !req("model.vision_tower.ln_post.bias", &out.ln_post_b, {c.hidden_size}) ||
      !req("model.vision_adapter.fc1.weight", &out.adapter_fc1_w,
           {c.projector_hidden_size, c.out_hidden_size}) ||
      !req("model.vision_adapter.fc2.weight", &out.adapter_fc2_w,
           {c.projector_hidden_size, c.projector_hidden_size}) ||
      !req("model.vision_projection.weight", &out.vision_proj_w,
           {c.text_hidden_size, c.projector_hidden_size})) {
    return false;
  }
  out.post_bytes = total - out.post_off;

  uint64_t base_va = 0;
  if (!alloc_slab(total, base_va, err)) return false;
  out.slab_base_va = base_va;
  out.total_bytes = total;
  for (const auto& e : entries) {
    if (!h2d_slab(e.off, e.tv->data, e.tv->n_bytes, err)) return false;
    *e.dst_va = base_va + e.off;
  }
  arch.advise_dontneed_all();
  return true;
}

}  // namespace kps::keel::muse_vision
