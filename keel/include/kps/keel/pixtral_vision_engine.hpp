// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Pixtral Vision Tower Loader & Scratch Layout
// for Mistral 5 NemoChonk-Nano (`nemochonk_vision.safetensors`, 276 BF16 tensors).

#pragma once

#include "kps/keel/muse_glimmer_loader.hpp"
#include "kps/keel/pixtral_vision_config.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::pixtral_vision {

struct PixtralLayerPtrs {
  uint64_t attn_norm_w = 0;
  uint64_t wq = 0, wk = 0, wv = 0, wo = 0;
  uint64_t ffn_norm_w = 0;
  uint64_t w1 = 0, w2 = 0, w3 = 0;
};

struct PixtralWeightsLayout {
  PixtralVisionConfig cfg = PixtralVisionConfig::DefaultNemoChonkNano();
  uint64_t slab_base_va = 0;
  size_t total_bytes = 0;
  uint64_t patch_conv_w = 0;
  uint64_t ln_pre_w = 0;
  uint64_t pre_mm_projector_norm_w = 0;
  uint64_t merging_layer_w = 0;
  uint64_t adapter_w_in = 0;
  uint64_t adapter_w_out = 0;
  std::array<PixtralLayerPtrs, 30> layers{};
};

struct PixtralScratchLayout {
  int32_t cap_patches = 0;
  size_t total_bytes = 0;
  size_t pixel_bf16_off = 0;
  size_t hidden_f32_off = 0;
  size_t norm_bf16_off = 0;     // reused for attn_bf16
  size_t q_f32_off = 0;         // [S, 2048] f32; aliased as up_f32 [S, 6144] (with k/v) during MLP
  size_t k_f32_off = 0;
  size_t v_f32_off = 0;
  size_t gate_f32_off = 0;      // [S, 6144] f32; reused for upd_f32 [S, 2048]
  size_t mlp_bf16_off = 0;      // [S, 6144] bf16
  size_t merged_bf16_off = 0;   // [N, 8192] bf16
  size_t proj_bf16_off = 0;     // [N, 2048] bf16
  size_t ad1_f32_off = 0;       // [N, text_hidden_size] f32
  size_t ad1_bf16_off = 0;      // [N, text_hidden_size] bf16
  size_t out_f32_off = 0;       // [N, text_hidden_size] f32
  size_t merge_src_idx_off = 0; // [N * 4] int32
  size_t rope_cos_off = 0;      // [S * 128] f32
  size_t rope_sin_off = 0;      // [S * 128] f32

  static size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t{255u}; }

  static PixtralScratchLayout Build(int32_t max_patches, const PixtralVisionConfig& cfg) noexcept {
    PixtralScratchLayout l;
    const int32_t S = std::max<int32_t>(16, max_patches);
    const int32_t area = cfg.merge_area();
    const int32_t N = (S + area - 1) / area;
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    const int32_t TD = cfg.text_hidden_size;
    l.cap_patches = S;
    size_t cur = 0;
    auto push = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = align256(cur + bytes);
      return o;
    };
    l.pixel_bf16_off = push(static_cast<size_t>(S) * cfg.patch_dim() * 2u);
    l.hidden_f32_off = push(static_cast<size_t>(S) * D * 4u);
    l.norm_bf16_off = push(static_cast<size_t>(S) * D * 2u);
    // Keep q/k/v contiguous so [q_f32_off .. q_f32_off + S*3*D*4) holds up_f32 [S, F] cleanly.
    const size_t qkv_one_bytes = static_cast<size_t>(S) * D * 4u;
    const size_t up_bytes = static_cast<size_t>(S) * F * 4u;
    l.q_f32_off = push(std::max(3u * qkv_one_bytes, up_bytes));
    l.k_f32_off = l.q_f32_off + qkv_one_bytes;
    l.v_f32_off = l.q_f32_off + 2u * qkv_one_bytes;
    l.gate_f32_off = push(std::max(static_cast<size_t>(S) * D * 4u, up_bytes));
    l.mlp_bf16_off = push(static_cast<size_t>(S) * F * 2u);
    l.merged_bf16_off = push(static_cast<size_t>(N) * cfg.merged_hidden_size() * 2u);
    l.proj_bf16_off = push(static_cast<size_t>(N) * D * 2u);
    l.ad1_f32_off = push(static_cast<size_t>(N) * TD * 4u);
    l.ad1_bf16_off = push(static_cast<size_t>(N) * TD * 2u);
    l.out_f32_off = push(static_cast<size_t>(N) * TD * 4u);
    l.merge_src_idx_off = push(static_cast<size_t>(N) * area * 4u);
    l.rope_cos_off = push(static_cast<size_t>(S) * cfg.head_dim * 4u);
    l.rope_sin_off = push(static_cast<size_t>(S) * cfg.head_dim * 4u);
    l.total_bytes = cur;
    return l;
  }
};

// The files that hold the vision tower: a safetensors file, a folder's compact one, or those shards
// of a whole checkpoint whose index places a vision tensor in them.
[[nodiscard]] inline std::set<std::filesystem::path> resolve_pixtral_safetensors_paths(
    const std::filesystem::path& path) {
  namespace fs = std::filesystem;
  if (fs::is_regular_file(path)) return {path};
  const fs::path compact = path / "nemochonk_vision.safetensors";
  if (fs::is_regular_file(compact)) return {compact};
  std::set<fs::path> shards;
  gemma4::Gemma4MappedFile index;
  std::string err;
  gemma4::JsonValue root;
  const fs::path index_path = path / "model.safetensors.index.json";
  if (!fs::is_regular_file(index_path) || !index.open(index_path.string(), err) ||
      !gemma4::parse_json({reinterpret_cast<const char*>(index.data()), index.size()}, root, err)) {
    return {};
  }
  const gemma4::JsonValue* map = root.get("weight_map");
  const auto* entries = map ? map->as_object() : nullptr;
  if (!entries) return {};
  for (const auto& [name, file] : *entries) {
    const auto* f = file.as_string();
    if (f && f->find('/') == std::string::npos &&
        (name.rfind("vision_", 0) == 0 || name.rfind("patch_merger.", 0) == 0 ||
         name.rfind("pre_mm_projector_norm.", 0) == 0)) {
      shards.insert(path / *f);
    }
  }
  return shards;
}

template <typename AllocFn, typename H2dFn>
[[nodiscard]] inline bool load_pixtral_weights_to_slab(
    const std::filesystem::path& path,
    PixtralWeightsLayout& out,
    AllocFn&& alloc_slab,
    H2dFn&& h2d_slab,
    std::string& err) {
  const auto files = resolve_pixtral_safetensors_paths(path);
  if (files.empty()) {
    err = "PixtralVision: no nemochonk_vision.safetensors and no indexed vision tensors at " + path.string();
    return false;
  }
  MuseSafetensorsArchive arch;
  for (const auto& f : files) {
    if (!arch.add_file(f, err)) return false;
  }

  struct CopyEntry {
    const MuseTensorView* tv = nullptr;
    uint64_t* dst_va = nullptr;
    size_t off = 0;
  };
  std::vector<CopyEntry> entries;
  entries.reserve(280);
  size_t total = 0;
  auto align256 = [](size_t v) noexcept { return (v + 255u) & ~size_t{255u}; };

  out = PixtralWeightsLayout{};
  if (const MuseTensorView* w_in = arch.find("vision_language_adapter.w_in.weight"); w_in && !w_in->shape.empty()) {
    out.cfg.text_hidden_size = static_cast<int32_t>(w_in->shape[0]);  // the caller checks it against its model
  }
  auto req = [&](std::string_view name, uint64_t* dst_va,
                 std::initializer_list<int64_t> expect_shape) -> bool {
    const MuseTensorView* tv = arch.find(name);
    if (!tv || !tv->valid()) {
      err = "PixtralVision: missing tensor " + std::string(name);
      return false;
    }
    if (tv->dtype != MuseTensorDtype::BF16) {
      err = "PixtralVision: expected BF16 tensor " + std::string(name);
      return false;
    }
    if (tv->shape.size() != expect_shape.size()) {
      err = "PixtralVision: rank mismatch on " + std::string(name);
      return false;
    }
    size_t idx = 0;
    for (int64_t d : expect_shape) {
      if (tv->shape[idx++] != d) {
        err = "PixtralVision: shape mismatch on " + std::string(name);
        return false;
      }
    }
    const size_t off = total;
    total = align256(total + tv->n_bytes);
    entries.push_back({tv, dst_va, off});
    return true;
  };

  const auto& c = out.cfg;
  if (!req("vision_encoder.patch_conv.weight", &out.patch_conv_w,
           {c.hidden_size, c.num_channels, c.patch_size, c.patch_size}) ||
      !req("vision_encoder.ln_pre.weight", &out.ln_pre_w, {c.hidden_size}) ||
      !req("pre_mm_projector_norm.weight", &out.pre_mm_projector_norm_w, {c.hidden_size}) ||
      !req("patch_merger.merging_layer.weight", &out.merging_layer_w,
           {c.hidden_size, c.merged_hidden_size()}) ||
      !req("vision_language_adapter.w_in.weight", &out.adapter_w_in,
           {c.text_hidden_size, c.hidden_size}) ||
      !req("vision_language_adapter.w_out.weight", &out.adapter_w_out,
           {c.text_hidden_size, c.text_hidden_size})) {
    return false;
  }

  for (int32_t l = 0; l < c.num_layers; ++l) {
    const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
    auto& lp = out.layers[static_cast<size_t>(l)];
    if (!req(pfx + "attention_norm.weight", &lp.attn_norm_w, {c.hidden_size}) ||
        !req(pfx + "attention.wq.weight", &lp.wq, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attention.wk.weight", &lp.wk, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attention.wv.weight", &lp.wv, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "attention.wo.weight", &lp.wo, {c.hidden_size, c.hidden_size}) ||
        !req(pfx + "ffn_norm.weight", &lp.ffn_norm_w, {c.hidden_size}) ||
        !req(pfx + "feed_forward.w1.weight", &lp.w1, {c.intermediate_size, c.hidden_size}) ||
        !req(pfx + "feed_forward.w2.weight", &lp.w2, {c.hidden_size, c.intermediate_size}) ||
        !req(pfx + "feed_forward.w3.weight", &lp.w3, {c.intermediate_size, c.hidden_size})) {
      return false;
    }
  }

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

}  // namespace kps::keel::pixtral_vision
