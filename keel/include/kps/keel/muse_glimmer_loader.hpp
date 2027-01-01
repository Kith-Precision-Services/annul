// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Muse Glimmer 1.5 Safetensors, Config & Tokenizer Loader.
//
// Reads Meta's Apache-2.0 Muse-Glimmer-1.5-30B multi-shard BF16 Safetensors
// archive, config.json, tokenizer.json, and optional Muse-Glimmer-1.5-30B-assistant
// (DFlash-2) Safetensors directly via read-only mmap with MADV_DONTNEED hygiene.
// Also supports single-buffer in-memory Safetensors for self-contained unit tests.

#pragma once

#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace kps::keel {

struct MuseGlimmerArchConfig {
  int32_t dim = 6656;
  int32_t intermediate_size = 19968;
  int32_t n_layers = 52;
  int32_t n_heads = 32;
  int32_t n_kv_heads = 2;
  int32_t head_dim = 128;
  int32_t vocab_size = 202048;
  int32_t max_position_embeddings = 1048576;
  int32_t sliding_window = 2048;

  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float qk_scale_factor = 3.87f;
  float output_multiplier = 0.19611613513818404f;
  float final_logit_softcapping = 20.0f;
  float default_rope_theta = 500000.0f;

  int32_t bos_token_id = 200000;
  int32_t eos_token_id = 200001;
  int32_t eom_token_id = 200007;
  int32_t eot_token_id = 200008;
  int32_t pad_token_id = 200018;
  int32_t image_token_id = 200092;

  std::vector<bool> is_sliding;       // size = n_layers (true = SWA, false = full attention)
  std::vector<float> layer_rope_theta;  // size = n_layers (0.0f = NoPE)

  int32_t n_swa_layers() const noexcept {
    int32_t c = 0;
    for (bool s : is_sliding) if (s) ++c;
    return c;
  }
  int32_t n_full_layers() const noexcept {
    return n_layers - n_swa_layers();
  }
};

struct MuseDFlash2Config {
  bool loaded = false;
  int32_t dim = 6656;
  int32_t intermediate_size = 19968;
  int32_t n_layers = 5;
  int32_t n_heads = 32;
  int32_t n_kv_heads = 8;
  int32_t head_dim = 128;
  int32_t vocab_size = 202048;
  int32_t sliding_window = 2048;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 500000.0f;

  int32_t block_size = 16;
  int32_t mask_token_id = 201818;
  int32_t conv_kernel_size = 2;
  int32_t conv_group_size = 16;
  int32_t selector_rank = 256;
  int32_t selector_top_k = 16;
  bool is_causal = false;
  int32_t num_target_layers = 0;
  std::string tap_mode;
  std::vector<int32_t> target_layer_ids = {1, 13, 25, 37, 49};
};

enum class MuseTensorDtype : uint8_t {
  BF16 = 0,
  F16 = 1,
  F32 = 2,
};

struct MuseTensorView {
  std::string name;
  MuseTensorDtype dtype = MuseTensorDtype::BF16;
  std::vector<int64_t> shape;  // HF row-major shape: [rows, cols] for 2D weights
  const uint8_t* data = nullptr;
  size_t n_bytes = 0;

  [[nodiscard]] bool valid() const noexcept { return data != nullptr && n_bytes > 0; }
  [[nodiscard]] int64_t rows() const noexcept { return shape.empty() ? 0 : shape[0]; }
  [[nodiscard]] int64_t cols() const noexcept { return shape.size() < 2 ? 1 : shape[1]; }
  [[nodiscard]] size_t numel() const noexcept {
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
  }
};

struct MuseLayerWeights {
  MuseTensorView input_layernorm;
  MuseTensorView q_proj;
  MuseTensorView k_proj;
  MuseTensorView v_proj;
  MuseTensorView gate_proj;  // self_attn.gate_proj [4096, 6656]
  MuseTensorView o_proj;
  MuseTensorView post_attention_layernorm;
  MuseTensorView pre_feedforward_layernorm;
  MuseTensorView mlp_gate_proj;
  MuseTensorView mlp_up_proj;
  MuseTensorView mlp_down_proj;
  MuseTensorView post_feedforward_layernorm;
};

struct MuseDFlash2LayerWeights {
  MuseTensorView input_layernorm;
  MuseTensorView post_attention_layernorm;
  MuseTensorView q_proj;
  MuseTensorView k_proj;
  MuseTensorView v_proj;
  MuseTensorView o_proj;
  MuseTensorView q_norm;
  MuseTensorView k_norm;
  MuseTensorView attn_conv_base;
  MuseTensorView attn_conv_proj;
  MuseTensorView mlp_gate_proj;
  MuseTensorView mlp_up_proj;
  MuseTensorView mlp_down_proj;
  MuseTensorView mlp_conv_base;
  MuseTensorView mlp_conv_proj;
};

struct MuseDFlash2Weights {
  MuseDFlash2Config cfg;
  MuseTensorView fc;
  MuseTensorView hidden_norm;
  MuseTensorView norm;
  MuseTensorView selector_hidden_proj;
  MuseTensorView selector_pred_cb;
  MuseTensorView selector_succ_cb;
  std::vector<MuseDFlash2LayerWeights> layers;
};

struct MuseModelWeights {
  MuseGlimmerArchConfig arch;
  MuseTensorView embed_tokens;
  MuseTensorView final_norm;
  MuseTensorView lm_head;
  std::vector<MuseLayerWeights> layers;
  MuseDFlash2Weights dflash;
};

// Multi-shard Safetensors bundle owning mmap'd shard files (or in-memory buffers).
class MuseSafetensorsArchive {
 public:
  MuseSafetensorsArchive() = default;
  ~MuseSafetensorsArchive() = default;
  MuseSafetensorsArchive(const MuseSafetensorsArchive&) = delete;
  MuseSafetensorsArchive& operator=(const MuseSafetensorsArchive&) = delete;
  MuseSafetensorsArchive(MuseSafetensorsArchive&&) noexcept = default;
  MuseSafetensorsArchive& operator=(MuseSafetensorsArchive&&) noexcept = default;

  bool add_file(const std::filesystem::path& path, std::string& err) {
    auto mf = std::make_unique<gemma4::Gemma4MappedFile>();
    if (!mf->open(path.string(), err)) return false;
    const uint8_t* base = mf->data();
    const size_t sz = mf->size();
    if (!parse_safetensors_blob(base, sz, path.string(), err)) return false;
    mapped_files_.push_back(std::move(mf));
    return true;
  }

  bool add_memory_buffer(std::span<const uint8_t> blob, std::string_view label, std::string& err) {
    return parse_safetensors_blob(blob.data(), blob.size(), std::string(label), err);
  }

  bool open_directory(const std::filesystem::path& dir, std::string& err) {
    namespace fs = std::filesystem;
    const fs::path index_path = dir / "model.safetensors.index.json";
    if (fs::is_regular_file(index_path)) {
      gemma4::Gemma4MappedFile idx_mf;
      if (!idx_mf.open(index_path.string(), err)) return false;
      const std::string_view src(reinterpret_cast<const char*>(idx_mf.data()), idx_mf.size());
      gemma4::JsonValue root;
      if (!gemma4::parse_json(src, root, err)) return false;
      const gemma4::JsonValue* wm = root.get("weight_map");
      const auto* wm_obj = wm ? wm->as_object() : nullptr;
      if (!wm_obj) {
        err = "model.safetensors.index.json missing weight_map object";
        return false;
      }
      std::set<std::string> shards;
      for (const auto& [tname, sval] : *wm_obj) {
        (void)tname;
        if (const auto* s = sval.as_string()) shards.insert(*s);
      }
      if (shards.empty()) {
        err = "model.safetensors.index.json has empty weight_map";
        return false;
      }
      for (const auto& shard : shards) {
        if (!add_file(dir / shard, err)) return false;
      }
      return true;
    }
    const fs::path single = dir / "model.safetensors";
    if (fs::is_regular_file(single)) {
      return add_file(single, err);
    }
    err = "No model.safetensors or model.safetensors.index.json found in " + dir.string();
    return false;
  }

  void advise_dontneed_all() noexcept {
#if defined(__linux__) || defined(__APPLE__)
    for (auto& mf : mapped_files_) {
      if (mf && mf->data() && mf->size() > 0) {
        ::madvise(const_cast<uint8_t*>(mf->data()), mf->size(), MADV_DONTNEED);
      }
    }
#endif
  }

  [[nodiscard]] const MuseTensorView* find(std::string_view name) const noexcept {
    auto it = tensors_.find(std::string(name));
    return (it == tensors_.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] size_t tensor_count() const noexcept { return tensors_.size(); }
  [[nodiscard]] const std::unordered_map<std::string, MuseTensorView>& tensors() const noexcept {
    return tensors_;
  }

 private:
  bool parse_safetensors_blob(const uint8_t* base, size_t sz, const std::string& label, std::string& err) {
    if (!base || sz < 8u) {
      err = "Safetensors too small: " + label;
      return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, sizeof(uint64_t));
    if (hdr_len == 0 || 8u + hdr_len > sz) {
      err = "Invalid safetensors header length in " + label;
      return false;
    }
    const std::string_view hdr_json(reinterpret_cast<const char*>(base + 8u), static_cast<size_t>(hdr_len));
    gemma4::JsonValue root;
    if (!gemma4::parse_json(hdr_json, root, err)) {
      err = "Failed parsing safetensors header JSON (" + label + "): " + err;
      return false;
    }
    const auto* root_obj = root.as_object();
    if (!root_obj) {
      err = "Safetensors header root is not an object: " + label;
      return false;
    }
    const uint8_t* data_base = base + 8u + hdr_len;
    const size_t data_cap = sz - (8u + static_cast<size_t>(hdr_len));

    for (const auto& [name, val] : *root_obj) {
      if (name == "__metadata__") continue;
      if (!val.as_object()) continue;
      const auto dt_s = val.get_str("dtype");
      if (!dt_s) continue;
      MuseTensorDtype dt = MuseTensorDtype::BF16;
      if (*dt_s == "BF16") dt = MuseTensorDtype::BF16;
      else if (*dt_s == "F16") dt = MuseTensorDtype::F16;
      else if (*dt_s == "F32") dt = MuseTensorDtype::F32;
      else continue;

      const gemma4::JsonValue* sh_v = val.get("shape");
      const gemma4::JsonValue* offs_v = val.get("data_offsets");
      const auto* sh = sh_v ? sh_v->as_array() : nullptr;
      const auto* offs = offs_v ? offs_v->as_array() : nullptr;
      if (!sh || !offs || offs->size() != 2u) continue;
      const auto* o0_d = (*offs)[0].as_number();
      const auto* o1_d = (*offs)[1].as_number();
      if (!o0_d || !o1_d) continue;
      const int64_t o0 = static_cast<int64_t>(std::llround(*o0_d));
      const int64_t o1 = static_cast<int64_t>(std::llround(*o1_d));
      if (o0 < 0 || o1 < o0 || static_cast<size_t>(o1) > data_cap) {
        err = "Invalid data_offsets for tensor " + name + " in " + label;
        return false;
      }
      MuseTensorView tv{};
      tv.name = name;
      tv.dtype = dt;
      tv.data = data_base + static_cast<size_t>(o0);
      tv.n_bytes = static_cast<size_t>(o1 - o0);
      tv.shape.reserve(sh->size());
      for (const auto& d : *sh) {
        if (const auto* dv = d.as_number()) tv.shape.push_back(static_cast<int64_t>(std::llround(*dv)));
      }
      tensors_.emplace(name, std::move(tv));
    }
    return true;
  }

  std::vector<std::unique_ptr<gemma4::Gemma4MappedFile>> mapped_files_;
  std::unordered_map<std::string, MuseTensorView> tensors_;
};

// Parse Muse Glimmer 1.5 config.json (supports both multimodal root with text_config and flat text config).
[[nodiscard]] inline bool parse_muse_glimmer_config_json(
    std::string_view json_src,
    MuseGlimmerArchConfig& out,
    std::string& err) {
  gemma4::JsonValue root;
  if (!gemma4::parse_json(json_src, root, err)) return false;
  const gemma4::JsonValue* tc = root.get("text_config");
  const gemma4::JsonValue& cfg = (tc && tc->as_object()) ? *tc : root;

  out = MuseGlimmerArchConfig{};
  if (auto v = root.get_i64("image_token_id")) out.image_token_id = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("hidden_size")) out.dim = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("intermediate_size")) out.intermediate_size = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("num_hidden_layers")) out.n_layers = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("num_attention_heads")) out.n_heads = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("num_key_value_heads")) out.n_kv_heads = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("head_dim")) out.head_dim = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("vocab_size")) out.vocab_size = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("max_position_embeddings")) out.max_position_embeddings = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("sliding_window")) out.sliding_window = static_cast<int32_t>(*v);

  if (auto v = cfg.get_f64("rms_norm_eps")) out.rms_norm_eps = static_cast<float>(*v);
  if (auto v = cfg.get_f64("post_norm_eps")) out.post_norm_eps = static_cast<float>(*v);
  if (auto v = cfg.get_f64("qk_scale_factor")) out.qk_scale_factor = static_cast<float>(*v);
  if (auto v = cfg.get_f64("output_multiplier")) out.output_multiplier = static_cast<float>(*v);
  if (auto v = cfg.get_f64("final_logit_softcapping")) out.final_logit_softcapping = static_cast<float>(*v);
  if (auto v = cfg.get_i64("bos_token_id")) out.bos_token_id = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("eos_token_id")) out.eos_token_id = static_cast<int32_t>(*v);
  if (auto v = cfg.get_i64("pad_token_id")) out.pad_token_id = static_cast<int32_t>(*v);

  if (const gemma4::JsonValue* rp = cfg.get("rope_parameters"); rp && rp->as_object()) {
    if (auto v = rp->get_f64("rope_theta")) out.default_rope_theta = static_cast<float>(*v);
  } else if (auto v = cfg.get_f64("rope_theta")) {
    out.default_rope_theta = static_cast<float>(*v);
  }

  out.is_sliding.assign(static_cast<size_t>(out.n_layers), true);
  if (const gemma4::JsonValue* lt_v = cfg.get("layer_types"); lt_v && lt_v->as_array()) {
    const auto& lt = *lt_v->as_array();
    for (size_t i = 0; i < lt.size() && i < out.is_sliding.size(); ++i) {
      if (const auto* s = lt[i].as_string()) {
        out.is_sliding[i] = (*s == "sliding_attention");
      }
    }
  } else {
    for (int32_t i = 0; i < out.n_layers; ++i) {
      out.is_sliding[static_cast<size_t>(i)] = ((i % 4) != 3);
    }
  }

  out.layer_rope_theta.assign(static_cast<size_t>(out.n_layers), out.default_rope_theta);
  if (const gemma4::JsonValue* lrt_v = cfg.get("layer_rope_theta"); lrt_v && lrt_v->as_array()) {
    const auto& lrt = *lrt_v->as_array();
    for (size_t i = 0; i < lrt.size() && i < out.layer_rope_theta.size(); ++i) {
      if (const auto* v = lrt[i].as_number()) {
        out.layer_rope_theta[i] = static_cast<float>(*v);
      }
    }
  } else {
    for (int32_t i = 0; i < out.n_layers; ++i) {
      out.layer_rope_theta[static_cast<size_t>(i)] =
          out.is_sliding[static_cast<size_t>(i)] ? out.default_rope_theta : 0.0f;
    }
  }
  return true;
}

[[nodiscard]] inline bool parse_muse_dflash2_config_json(
    std::string_view json_src,
    MuseDFlash2Config& out,
    std::string& err) {
  gemma4::JsonValue root;
  if (!gemma4::parse_json(json_src, root, err)) return false;
  out = MuseDFlash2Config{};
  if (auto v = root.get_i64("hidden_size")) out.dim = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("intermediate_size")) out.intermediate_size = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("num_hidden_layers")) out.n_layers = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("num_attention_heads")) out.n_heads = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("num_key_value_heads")) out.n_kv_heads = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("head_dim")) out.head_dim = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("vocab_size")) out.vocab_size = static_cast<int32_t>(*v);
  if (auto v = root.get_i64("sliding_window")) out.sliding_window = static_cast<int32_t>(*v);
  if (auto v = root.get_f64("rms_norm_eps")) out.rms_norm_eps = static_cast<float>(*v);
  if (auto v = root.get_bool("is_causal")) out.is_causal = *v;
  if (auto v = root.get_i64("num_target_layers")) out.num_target_layers = static_cast<int32_t>(*v);
  if (const gemma4::JsonValue* rp = root.get("rope_parameters"); rp && rp->as_object()) {
    if (auto v = rp->get_f64("rope_theta")) out.rope_theta = static_cast<float>(*v);
  } else if (auto v = root.get_f64("rope_theta")) {
    out.rope_theta = static_cast<float>(*v);
  }
  if (const gemma4::JsonValue* dc = root.get("dflash_config"); dc && dc->as_object()) {
    if (auto v = dc->get_i64("block_size")) out.block_size = static_cast<int32_t>(*v);
    if (auto v = dc->get_i64("mask_token_id")) out.mask_token_id = static_cast<int32_t>(*v);
    if (auto v = dc->get_i64("conv_kernel_size")) out.conv_kernel_size = static_cast<int32_t>(*v);
    if (auto v = dc->get_i64("conv_group_size")) out.conv_group_size = static_cast<int32_t>(*v);
    if (auto v = dc->get_i64("selector_rank")) out.selector_rank = static_cast<int32_t>(*v);
    if (auto v = dc->get_i64("selector_top_k")) out.selector_top_k = static_cast<int32_t>(*v);
    if (auto v = dc->get_bool("is_causal")) out.is_causal = *v;
    if (auto s = dc->get_str("tap_mode")) out.tap_mode = std::string(*s);
    if (const gemma4::JsonValue* tids = dc->get("target_layer_ids"); tids && tids->as_array()) {
      out.target_layer_ids.clear();
      for (const auto& x : *tids->as_array()) {
        if (const auto* iv = x.as_number()) out.target_layer_ids.push_back(static_cast<int32_t>(std::llround(*iv)));
      }
    }
  }
  out.loaded = true;
  return true;
}

// Streaming HuggingFace tokenizer.json loader for Muse Glimmer 1.5 (GPT-4o byte-level BPE + 2,048 special tokens).
[[nodiscard]] inline bool load_muse_tokenizer_json(
    const std::string& path,
    const MuseGlimmerArchConfig& arch,
    TokenizerTable& out,
    std::string& err) {
  gemma4::Gemma4MappedFile mf;
  if (!mf.open(path, err)) return false;
  const std::string_view src(reinterpret_cast<const char*>(mf.data()), mf.size());

  out = TokenizerTable{};
  out.path = path;
  out.model = "gpt2";
  out.pre = "gpt-4o";
  out.bos_id = static_cast<uint64_t>(arch.bos_token_id);
  out.eos_id = static_cast<uint64_t>(arch.eos_token_id);
  out.eot_id = static_cast<uint64_t>(arch.eot_token_id);
  out.pad_id = static_cast<uint64_t>(arch.pad_token_id);
  out.bos_known = true;
  out.eos_known = true;
  out.eot_known = true;
  out.pad_known = true;
  out.add_bos = false;
  out.add_bos_known = true;
  out.clean_spaces = false;
  out.clean_spaces_known = true;

  gemma4::detail::JsonCursor cur(src);
  if (!cur.consume('{')) {
    err = "muse tokenizer.json: expected root object";
    return false;
  }

  std::vector<std::pair<uint64_t, std::string>> vocab_entries;
  struct AddedTok {
    uint64_t id = 0;
    std::string content;
    bool special = false;
  };
  std::vector<AddedTok> added_toks;
  bool got_vocab = false;

  if (!cur.consume('}')) {
    while (true) {
      std::string key;
      if (!cur.parse_string(key, err)) return false;
      if (!cur.consume(':')) {
        err = "muse tokenizer.json: expected ':'";
        return false;
      }
      if (key == "added_tokens") {
        if (!cur.consume('[')) {
          err = "muse tokenizer.json: expected added_tokens array";
          return false;
        }
        if (!cur.consume(']')) {
          while (true) {
            gemma4::JsonValue item;
            if (!cur.parse_value(item, err)) return false;
            if (const auto id = item.get_i64("id")) {
              AddedTok at{};
              at.id = static_cast<uint64_t>(*id);
              if (auto c = item.get_str("content")) at.content = std::string(*c);
              at.special = item.get_bool("special").value_or(false);
              added_toks.push_back(std::move(at));
            }
            if (cur.consume(']')) break;
            if (!cur.consume(',')) {
              err = "muse tokenizer.json: expected ',' in added_tokens";
              return false;
            }
          }
        }
      } else if (key == "model") {
        if (!cur.consume('{')) {
          err = "muse tokenizer.json: expected model object";
          return false;
        }
        if (!cur.consume('}')) {
          while (true) {
            std::string mkey;
            if (!cur.parse_string(mkey, err)) return false;
            if (!cur.consume(':')) {
              err = "muse tokenizer.json: expected ':' in model";
              return false;
            }
            if (mkey == "ignore_merges") {
              gemma4::JsonValue v;
              if (!cur.parse_value(v, err)) return false;
              if (const auto* b = v.as_bool()) {
                out.ignore_merges = *b;
                out.ignore_merges_known = true;
              }
            } else if (mkey == "vocab") {
              if (!cur.consume('{')) {
                err = "muse tokenizer.json: expected vocab object";
                return false;
              }
              got_vocab = true;
              vocab_entries.reserve(205000u);
              if (!cur.consume('}')) {
                std::string piece;
                double id_num = 0.0;
                while (true) {
                  if (!cur.parse_string(piece, err)) return false;
                  if (!cur.consume(':')) {
                    err = "muse tokenizer.json: expected ':' in vocab";
                    return false;
                  }
                  if (!cur.parse_number(id_num, err)) return false;
                  vocab_entries.emplace_back(static_cast<uint64_t>(std::llround(id_num)),
                                             std::move(piece));
                  if (cur.consume('}')) break;
                  if (!cur.consume(',')) {
                    err = "muse tokenizer.json: expected ',' in vocab";
                    return false;
                  }
                }
              }
            } else if (mkey == "merges") {
              if (!cur.consume('[')) {
                err = "muse tokenizer.json: expected merges array";
                return false;
              }
              out.bpe_ranks.reserve(450000u);
              int rank = 0;
              if (!cur.consume(']')) {
                std::string a, b, pair;
                while (true) {
                  cur.skip_ws();
                  if (cur.peek() == '[') {
                    (void)cur.consume('[');
                    if (!cur.parse_string(a, err)) return false;
                    if (!cur.consume(',')) {
                      err = "muse tokenizer.json: expected ',' in merge pair";
                      return false;
                    }
                    if (!cur.parse_string(b, err)) return false;
                    if (!cur.consume(']')) {
                      err = "muse tokenizer.json: expected ']' in merge pair";
                      return false;
                    }
                    pair.clear();
                    pair.reserve(a.size() + 1u + b.size());
                    pair.append(a);
                    pair.push_back(' ');
                    pair.append(b);
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  } else {
                    if (!cur.parse_string(pair, err)) return false;
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  }
                  if (cur.consume(']')) break;
                  if (!cur.consume(',')) {
                    err = "muse tokenizer.json: expected ',' in merges";
                    return false;
                  }
                }
              }
              out.n_merges = static_cast<uint64_t>(out.bpe_ranks.size());
            } else {
              if (!cur.skip_value(err)) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
              err = "muse tokenizer.json: expected ',' in model";
              return false;
            }
          }
        }
      } else {
        if (!cur.skip_value(err)) return false;
      }
      if (cur.consume('}')) break;
      if (!cur.consume(',')) {
        err = "muse tokenizer.json: expected ',' at root";
        return false;
      }
    }
  }

  if (!got_vocab || vocab_entries.empty()) {
    err = "muse tokenizer.json: missing model.vocab";
    return false;
  }

  uint64_t max_id = 0u;
  for (const auto& [id, _] : vocab_entries) max_id = std::max(max_id, id);
  for (const auto& at : added_toks) max_id = std::max(max_id, at.id);
  out.vocab = max_id + 1u;
  out.tokens.assign(static_cast<size_t>(out.vocab), std::string());
  out.token_types.assign(static_cast<size_t>(out.vocab), static_cast<uint8_t>(TokenType::Normal));
  for (auto& [id, piece] : vocab_entries) {
    out.tokens[static_cast<size_t>(id)] = std::move(piece);
  }
  for (auto& at : added_toks) {
    if (at.id < out.vocab) {
      if (!at.content.empty()) out.tokens[static_cast<size_t>(at.id)] = std::move(at.content);
      if (at.special) {
        out.token_types[static_cast<size_t>(at.id)] = static_cast<uint8_t>(TokenType::Control);
      }
    }
  }
  out.loaded = true;
  finalize_tokenizer_table(&out);
  return true;
}

class MuseGlimmerLoader {
 public:
  [[nodiscard]] static bool bind_base(
      const MuseSafetensorsArchive& archive,
      const MuseGlimmerArchConfig& arch,
      MuseModelWeights& out,
      std::string& err) {
    out = MuseModelWeights{};
    out.arch = arch;

    auto req = [&](const std::string& name, MuseTensorView& dst) -> bool {
      const MuseTensorView* tv = archive.find(name);
      if (!tv || !tv->valid()) {
        err = "MuseGlimmerLoader: missing required tensor " + name;
        return false;
      }
      dst = *tv;
      return true;
    };

    if (!req("model.language_model.embed_tokens.weight", out.embed_tokens)) return false;
    if (!req("model.language_model.norm.weight", out.final_norm)) return false;
    if (!req("lm_head.weight", out.lm_head)) return false;

    out.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int32_t i = 0; i < arch.n_layers; ++i) {
      const std::string p = "model.language_model.layers." + std::to_string(i) + ".";
      auto& L = out.layers[static_cast<size_t>(i)];
      if (!req(p + "input_layernorm.weight", L.input_layernorm) ||
          !req(p + "self_attn.q_proj.weight", L.q_proj) ||
          !req(p + "self_attn.k_proj.weight", L.k_proj) ||
          !req(p + "self_attn.v_proj.weight", L.v_proj) ||
          !req(p + "self_attn.gate_proj.weight", L.gate_proj) ||
          !req(p + "self_attn.o_proj.weight", L.o_proj) ||
          !req(p + "post_attention_layernorm.weight", L.post_attention_layernorm) ||
          !req(p + "pre_feedforward_layernorm.weight", L.pre_feedforward_layernorm) ||
          !req(p + "mlp.gate_proj.weight", L.mlp_gate_proj) ||
          !req(p + "mlp.up_proj.weight", L.mlp_up_proj) ||
          !req(p + "mlp.down_proj.weight", L.mlp_down_proj) ||
          !req(p + "post_feedforward_layernorm.weight", L.post_feedforward_layernorm)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] static bool bind_dflash2(
      const MuseSafetensorsArchive& archive,
      const MuseDFlash2Config& cfg,
      MuseDFlash2Weights& out,
      std::string& err) {
    out = MuseDFlash2Weights{};
    out.cfg = cfg;
    auto req = [&](const std::string& name, MuseTensorView& dst) -> bool {
      const MuseTensorView* tv = archive.find(name);
      if (!tv || !tv->valid()) {
        err = "MuseGlimmerLoader(dflash2): missing required tensor " + name;
        return false;
      }
      dst = *tv;
      return true;
    };
    auto opt = [&](const std::string& name, MuseTensorView& dst) {
      if (const MuseTensorView* tv = archive.find(name); tv && tv->valid()) dst = *tv;
    };
    if (!req("fc.weight", out.fc) ||
        !req("hidden_norm.weight", out.hidden_norm) ||
        !req("norm.weight", out.norm)) {
      return false;
    }
    opt("candidate_selector.hidden_projection.weight", out.selector_hidden_proj);
    opt("candidate_selector.predecessor_codebook", out.selector_pred_cb);
    opt("candidate_selector.successor_codebook", out.selector_succ_cb);

    out.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int32_t i = 0; i < cfg.n_layers; ++i) {
      const std::string p = "layers." + std::to_string(i) + ".";
      auto& L = out.layers[static_cast<size_t>(i)];
      if (!req(p + "input_layernorm.weight", L.input_layernorm) ||
          !req(p + "post_attention_layernorm.weight", L.post_attention_layernorm) ||
          !req(p + "self_attn.q_proj.weight", L.q_proj) ||
          !req(p + "self_attn.k_proj.weight", L.k_proj) ||
          !req(p + "self_attn.v_proj.weight", L.v_proj) ||
          !req(p + "self_attn.o_proj.weight", L.o_proj) ||
          !req(p + "self_attn.q_norm.weight", L.q_norm) ||
          !req(p + "self_attn.k_norm.weight", L.k_norm) ||
          !req(p + "mlp.gate_proj.weight", L.mlp_gate_proj) ||
          !req(p + "mlp.up_proj.weight", L.mlp_up_proj) ||
          !req(p + "mlp.down_proj.weight", L.mlp_down_proj)) {
        return false;
      }
      opt(p + "attention_conv.base_kernel", L.attn_conv_base);
      opt(p + "attention_conv.kernel_projection.weight", L.attn_conv_proj);
      opt(p + "mlp_conv.base_kernel", L.mlp_conv_base);
      opt(p + "mlp_conv.kernel_projection.weight", L.mlp_conv_proj);
    }
    return true;
  }
};

}  // namespace kps::keel
