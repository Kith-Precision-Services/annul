// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Muse SoloSpec-AR v2 Wire Contract, GGUF Loader & Host Reference.
//
// Matches the pure-Rust `solospec_ar_v1` trainer/exporter bit-for-bit:
//   - Architecture string: "muse_glimmer_solospec_ar", version: 1
//   - Inverted-bell multi-tap fuser with centered per-tap RMSNorm (`eps = rms_norm_eps`)
//   - Zero-init residualized `fc_in` combiner with separate centered `hnorm_0` (prefix/d=0),
//     `hnorm_ar` (d>=1), and `enorm` on raw unscaled token embeddings
//   - 1..4 unfrozen slim Muse layers (e.g. 1-layer L50 RoPE=500000 or 2-layer [L50 RoPE=500000, L51 NoPE=0],
//     SWA-512), centered `input_ln`/`pre_ffn_ln` (`rms_norm_eps`), centered `post_attn_ln`/`post_ffn_ln`
//     (`post_norm_eps = 1e-8`), weightless QK RMSNorm (`q * qk_scale_factor`, `k * 1.0`)
//   - Unshifted `final_norm` (`w * rms_norm(x)`, NEVER `1.0 + w`!)
//   - Hot-vocab `d2t` draft head (`V_d > 0`) with `output_multiplier` + softcap,
//     or `V_d == 0` fallback to the engine's full-vocab `lm_head` shortlist.

#pragma once

#include "kps/keel/muse_exl3_kernels.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"
#include "kps/keel/muse_tree_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::solospec_ar {

inline constexpr std::string_view kSoloSpecArArch = "muse_glimmer_solospec_ar";
inline constexpr uint32_t kSoloSpecArVersion = 1u;
inline constexpr int32_t kMaxSoloSpecArLayers = 4;

inline constexpr std::string_view kKvArch = "general.architecture";
inline constexpr std::string_view kKvVersion = "solospec_ar.version";
inline constexpr std::string_view kKvNumLayers = "solospec_ar.num_layers";
inline constexpr std::string_view kKvInitLayers = "solospec_ar.init_layers";
inline constexpr std::string_view kKvLayerRopeTheta = "solospec_ar.layer_rope_theta";
inline constexpr std::string_view kKvTapLayers = "solospec_ar.tap_layers";
inline constexpr std::string_view kKvFusionDim = "solospec_ar.fusion_dim";
inline constexpr std::string_view kKvFcInDim = "solospec_ar.fc_in_dim";
inline constexpr std::string_view kKvMlpHidden = "solospec_ar.mlp_hidden";
inline constexpr std::string_view kKvInitLayer = "solospec_ar.init_layer";
inline constexpr std::string_view kKvRopeTheta = "solospec_ar.rope_theta";
inline constexpr std::string_view kKvSwaWindow = "solospec_ar.swa_window";
inline constexpr std::string_view kKvQkScale = "solospec_ar.qk_scale_factor";
inline constexpr std::string_view kKvRmsNormEps = "solospec_ar.rms_norm_eps";
inline constexpr std::string_view kKvPostNormEps = "solospec_ar.post_norm_eps";
inline constexpr std::string_view kKvDraftVocab = "solospec_ar.draft_vocab_size";
inline constexpr std::string_view kKvNumHeads = "solospec_ar.num_attention_heads";
inline constexpr std::string_view kKvNumKvHeads = "solospec_ar.num_key_value_heads";
inline constexpr std::string_view kKvHeadDim = "solospec_ar.head_dim";
inline constexpr std::string_view kKvOutputMult = "solospec_ar.output_multiplier";
inline constexpr std::string_view kKvSoftcap = "solospec_ar.final_logit_softcapping";

inline constexpr std::string_view kTFuserTapNorm = "ssar.fuser.tap_norm.weight";
inline constexpr std::string_view kTFuserDown = "ssar.fuser.down.weight";
inline constexpr std::string_view kTFuserUp = "ssar.fuser.up.weight";
inline constexpr std::string_view kTFcInHnorm0 = "ssar.fc_in.hnorm_0.weight";
inline constexpr std::string_view kTFcInHnormAr = "ssar.fc_in.hnorm_ar.weight";
inline constexpr std::string_view kTFcInEnorm = "ssar.fc_in.enorm.weight";
inline constexpr std::string_view kTFcInDown = "ssar.fc_in.down.weight";
inline constexpr std::string_view kTFcInUp = "ssar.fc_in.up.weight";
inline constexpr std::string_view kTBlkInputLn = "ssar.blk.input_ln.weight";
inline constexpr std::string_view kTBlkPostAttnLn = "ssar.blk.post_attn_ln.weight";
inline constexpr std::string_view kTBlkPreFfnLn = "ssar.blk.pre_ffn_ln.weight";
inline constexpr std::string_view kTBlkPostFfnLn = "ssar.blk.post_ffn_ln.weight";
inline constexpr std::string_view kTBlkQ = "ssar.blk.q_proj.weight";
inline constexpr std::string_view kTBlkGate = "ssar.blk.gate_proj.weight";
inline constexpr std::string_view kTBlkK = "ssar.blk.k_proj.weight";
inline constexpr std::string_view kTBlkV = "ssar.blk.v_proj.weight";
inline constexpr std::string_view kTBlkO = "ssar.blk.o_proj.weight";
inline constexpr std::string_view kTBlkMlpGate = "ssar.blk.mlp_gate.weight";
inline constexpr std::string_view kTBlkMlpUp = "ssar.blk.mlp_up.weight";
inline constexpr std::string_view kTBlkMlpDown = "ssar.blk.mlp_down.weight";
inline constexpr std::string_view kTFinalNorm = "ssar.final_norm.weight";
inline constexpr std::string_view kTDraftHeadD2t = "ssar.draft_head.d2t";
inline constexpr std::string_view kTDraftHeadW = "ssar.draft_head.weight";

inline constexpr int32_t kDefaultDraftDepth = 7;
inline constexpr float kDefaultEarlyStop = 0.04f;
inline constexpr int32_t kDefaultDeepVocab = 8192;

[[nodiscard]] inline std::string ssar_blk_tensor_name(int32_t layer_idx, std::string_view suffix) {
  if (layer_idx == 0) {
    return std::string("ssar.blk.") + std::string(suffix);
  }
  return "ssar.blk." + std::to_string(layer_idx) + "." + std::string(suffix);
}

[[nodiscard]] inline float bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

[[nodiscard]] inline uint16_t f32_to_bf16_rn(float x) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &x, sizeof(uint32_t));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x00007FFFu + ((u >> 16u) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16u);
}

struct SoloSpecArConfig {
  uint32_t version = kSoloSpecArVersion;
  int32_t num_layers = 1;
  int32_t hidden_size = 0;
  int32_t mlp_hidden = 0;
  int32_t num_attention_heads = 32;
  int32_t num_key_value_heads = 2;
  int32_t head_dim = 128;
  std::vector<int32_t> tap_layers;
  int32_t fusion_dim = 1024;
  int32_t fc_in_dim = 2048;
  int32_t init_layer = 50;
  std::vector<int32_t> init_layers;
  float rope_theta = 500000.0f;
  std::vector<float> layer_rope_theta;
  int32_t swa_window = 512;
  float qk_scale_factor = 3.87f;
  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float output_multiplier = 0.19611613513818404f;
  float final_logit_softcapping = 20.0f;
  int32_t draft_vocab_size = 0;

  [[nodiscard]] int32_t num_taps() const noexcept {
    return static_cast<int32_t>(tap_layers.size());
  }
  [[nodiscard]] int32_t init_layer_for(int32_t l) const noexcept {
    return (l >= 0 && static_cast<size_t>(l) < init_layers.size())
        ? init_layers[static_cast<size_t>(l)] : init_layer;
  }
  [[nodiscard]] float rope_theta_for(int32_t l) const noexcept {
    return (l >= 0 && static_cast<size_t>(l) < layer_rope_theta.size())
        ? layer_rope_theta[static_cast<size_t>(l)] : rope_theta;
  }
  [[nodiscard]] int32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
  [[nodiscard]] int32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
  [[nodiscard]] int32_t qkvg_dim() const noexcept { return 2 * q_dim() + 2 * kv_dim(); }
  [[nodiscard]] int32_t fuser_in_dim() const noexcept { return num_taps() * hidden_size; }
  [[nodiscard]] int32_t fc_in_width() const noexcept { return 2 * hidden_size; }

  [[nodiscard]] bool validate(
      int32_t arch_n_layers,
      int32_t arch_dim,
      int32_t arch_vocab,
      std::string& err) const {
    if (version != kSoloSpecArVersion) {
      err = "SoloSpec-AR: unsupported version " + std::to_string(version);
      return false;
    }
    if (num_layers < 1 || num_layers > kMaxSoloSpecArLayers) {
      err = "SoloSpec-AR: num_layers (" + std::to_string(num_layers) + ") must be in 1.." +
            std::to_string(kMaxSoloSpecArLayers);
      return false;
    }
    if (hidden_size <= 0 || mlp_hidden <= 0 || fusion_dim <= 0 || fc_in_dim <= 0) {
      err = "SoloSpec-AR: model dimensions must be > 0";
      return false;
    }
    if (arch_dim > 0 && hidden_size != arch_dim) {
      err = "SoloSpec-AR: hidden_size (" + std::to_string(hidden_size) +
            ") != target dim (" + std::to_string(arch_dim) + ")";
      return false;
    }
    if (tap_layers.empty()) {
      err = "SoloSpec-AR: tap_layers must be non-empty";
      return false;
    }
    if (init_layer < 0 || (arch_n_layers > 0 && init_layer >= arch_n_layers)) {
      err = "SoloSpec-AR: init_layer " + std::to_string(init_layer) + " out of range";
      return false;
    }
    if (!init_layers.empty()) {
      if (static_cast<int32_t>(init_layers.size()) != num_layers) {
        err = "SoloSpec-AR: init_layers length != num_layers";
        return false;
      }
      for (int32_t il : init_layers) {
        if (il < 0 || (arch_n_layers > 0 && il >= arch_n_layers)) {
          err = "SoloSpec-AR: init_layers entry " + std::to_string(il) + " out of range";
          return false;
        }
      }
    } else if (num_layers > 1) {
      err = "SoloSpec-AR: init_layers required when num_layers > 1";
      return false;
    }
    if (!layer_rope_theta.empty()) {
      if (static_cast<int32_t>(layer_rope_theta.size()) != num_layers) {
        err = "SoloSpec-AR: layer_rope_theta length != num_layers";
        return false;
      }
      for (float th : layer_rope_theta) {
        if (!std::isfinite(th) || th < 0.0f) {
          err = "SoloSpec-AR: layer_rope_theta entry must be finite and >= 0";
          return false;
        }
      }
    } else if (num_layers > 1) {
      err = "SoloSpec-AR: layer_rope_theta required when num_layers > 1";
      return false;
    }
    for (size_t i = 0; i < tap_layers.size(); ++i) {
      const int32_t l = tap_layers[i];
      if (l < 0 || (arch_n_layers > 0 && l >= arch_n_layers)) {
        err = "SoloSpec-AR: tap_layer " + std::to_string(l) + " out of range";
        return false;
      }
      for (size_t j = 0; j < i; ++j) {
        if (tap_layers[j] == l) {
          err = "SoloSpec-AR: duplicate tap_layer " + std::to_string(l);
          return false;
        }
      }
    }
    if (num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0 ||
        (num_attention_heads % num_key_value_heads) != 0 || (head_dim % 2) != 0) {
      err = "SoloSpec-AR: invalid attention head geometry";
      return false;
    }
    if (swa_window <= 0) {
      err = "SoloSpec-AR: swa_window must be > 0";
      return false;
    }
    if (draft_vocab_size < 0 || (arch_vocab > 0 && draft_vocab_size > arch_vocab)) {
      err = "SoloSpec-AR: invalid draft_vocab_size " + std::to_string(draft_vocab_size);
      return false;
    }
    if (!std::isfinite(rope_theta) || rope_theta < 0.0f ||
        !std::isfinite(qk_scale_factor) || qk_scale_factor <= 0.0f ||
        !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f ||
        !std::isfinite(post_norm_eps) || post_norm_eps <= 0.0f ||
        !std::isfinite(output_multiplier) || output_multiplier <= 0.0f ||
        !std::isfinite(final_logit_softcapping) || final_logit_softcapping < 0.0f) {
      err = "SoloSpec-AR: non-finite or invalid scalar hyperparameter";
      return false;
    }
    return true;
  }
};

struct RawMatrixView {
  bool is_fitq2 = false;
  int32_t rows = 0;  // logical out_dim
  int32_t cols = 0;  // logical in_dim
  const muse_exl3::MixAGgufTensor* tensor = nullptr;
  muse_fitq2::Fitq2TensorHeader fq_hdr{};
  muse_fitq2::Fitq2BlobLayout fq_lay{};
};

struct SoloSpecArLayerViews {
  const muse_exl3::MixAGgufTensor* input_ln = nullptr;
  const muse_exl3::MixAGgufTensor* post_attn_ln = nullptr;
  const muse_exl3::MixAGgufTensor* pre_ffn_ln = nullptr;
  const muse_exl3::MixAGgufTensor* post_ffn_ln = nullptr;
  RawMatrixView q{};
  RawMatrixView gate{};
  RawMatrixView k{};
  RawMatrixView v{};
  RawMatrixView o{};
  RawMatrixView mlp_gate{};
  RawMatrixView mlp_up{};
  RawMatrixView mlp_down{};
};

struct SoloSpecArGgufViews {
  SoloSpecArConfig cfg;
  const muse_exl3::MixAGgufTensor* fuser_tap_norm = nullptr;
  const muse_exl3::MixAGgufTensor* fc_in_hnorm_0 = nullptr;
  const muse_exl3::MixAGgufTensor* fc_in_hnorm_ar = nullptr;
  const muse_exl3::MixAGgufTensor* fc_in_enorm = nullptr;
  const muse_exl3::MixAGgufTensor* final_norm = nullptr;
  const muse_exl3::MixAGgufTensor* draft_head_d2t = nullptr;

  RawMatrixView fuser_down{};
  RawMatrixView fuser_up{};
  RawMatrixView fc_in_down{};
  RawMatrixView fc_in_up{};
  std::vector<SoloSpecArLayerViews> layers;
  RawMatrixView draft_head{};
};

[[nodiscard]] inline bool is_ftq2_gguf_tensor(const muse_exl3::MixAGgufTensor* t) noexcept {
  return t != nullptr && t->gguf_type == muse_exl3::kGgufTypeI8 &&
         t->n_bytes >= 4u && std::memcmp(t->data, "FTQ2", 4u) == 0;
}

[[nodiscard]] inline bool read_norm_tensor_f32(
    const muse_exl3::MixAGgufTensor* t,
    size_t expected_elems,
    std::vector<float>& out,
    std::string& err) {
  if (!t || !t->data) {
    err = "SoloSpec-AR: missing norm tensor";
    return false;
  }
  size_t ne = 1u;
  for (uint32_t d = 0; d < t->n_dims; ++d) ne *= static_cast<size_t>(t->ne[d]);
  if (ne != expected_elems) {
    err = "SoloSpec-AR: norm tensor " + t->name + " elem count " + std::to_string(ne) +
          " != expected " + std::to_string(expected_elems);
    return false;
  }
  out.resize(expected_elems);
  if (t->gguf_type == muse_exl3::kGgufTypeF32) {
    std::memcpy(out.data(), t->data, expected_elems * sizeof(float));
    return true;
  }
  if (t->gguf_type == muse_exl3::kGgufTypeBF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(t->data);
    for (size_t i = 0; i < expected_elems; ++i) out[i] = bf16_to_f32(src[i]);
    return true;
  }
  err = "SoloSpec-AR: unsupported norm dtype " + std::to_string(t->gguf_type) + " on " + t->name;
  return false;
}

[[nodiscard]] inline bool read_matrix_bf16_as_f32(
    const RawMatrixView& mv,
    std::vector<float>& out,
    std::string& err) {
  if (!mv.tensor || mv.is_fitq2) {
    err = "SoloSpec-AR: expected BF16/F32 matrix for host forward";
    return false;
  }
  const size_t n = static_cast<size_t>(mv.rows) * static_cast<size_t>(mv.cols);
  out.resize(n);
  if (mv.tensor->gguf_type == muse_exl3::kGgufTypeBF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(mv.tensor->data);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    return true;
  }
  if (mv.tensor->gguf_type == muse_exl3::kGgufTypeF32) {
    std::memcpy(out.data(), mv.tensor->data, n * sizeof(float));
    return true;
  }
  err = "SoloSpec-AR: unsupported matrix dtype " + std::to_string(mv.tensor->gguf_type) +
        " on " + mv.tensor->name;
  return false;
}

[[nodiscard]] inline bool parse_solospec_ar_gguf_views(
    const muse_exl3::MixAGgufFile& gf,
    const MuseGlimmerArchConfig& arch,
    SoloSpecArGgufViews& out,
    std::string& err) {
  out = SoloSpecArGgufViews{};
  const auto arch_s = gf.kv_str(kKvArch);
  if (!arch_s || *arch_s != kSoloSpecArArch) {
    err = "SoloSpec-AR: general.architecture must be 'muse_glimmer_solospec_ar'";
    return false;
  }
  auto req_u32 = [&](std::string_view k, uint32_t& dst) -> bool {
    const auto vt = gf.kv_vtype(k);
    const auto v = gf.kv_u64(k);
    if (!vt || (*vt != 4u && *vt != 10u) || !v || *v > std::numeric_limits<uint32_t>::max()) {
      err = "SoloSpec-AR: missing or invalid u32 KV " + std::string(k);
      return false;
    }
    dst = static_cast<uint32_t>(*v);
    return true;
  };
  auto req_f32 = [&](std::string_view k, float& dst) -> bool {
    const auto v = gf.kv_f32(k);
    if (!v) {
      err = "SoloSpec-AR: missing or invalid f32 KV " + std::string(k);
      return false;
    }
    dst = *v;
    return true;
  };
  auto opt_u32_i32 = [&](std::string_view k, int32_t& dst) -> bool {
    if (!gf.has_kv(k)) return true;
    uint32_t tmp = 0u;
    if (!req_u32(k, tmp) || tmp > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      err = "SoloSpec-AR: invalid optional u32 KV " + std::string(k);
      return false;
    }
    dst = static_cast<int32_t>(tmp);
    return true;
  };
  auto opt_f32 = [&](std::string_view k, float& dst) -> bool {
    if (!gf.has_kv(k)) return true;
    return req_f32(k, dst);
  };

  SoloSpecArConfig& c = out.cfg;
  c.num_attention_heads = arch.n_heads;
  c.num_key_value_heads = arch.n_kv_heads;
  c.head_dim = arch.head_dim;
  c.output_multiplier = arch.output_multiplier;
  c.final_logit_softcapping = arch.final_logit_softcapping;

  uint32_t fusion_u = 0, fc_in_u = 0, mlp_u = 0, swa_u = 0, dv_u = 0;
  if (!req_u32(kKvVersion, c.version) ||
      !req_u32(kKvFusionDim, fusion_u) ||
      !req_u32(kKvFcInDim, fc_in_u) ||
      !req_u32(kKvMlpHidden, mlp_u) ||
      !req_u32(kKvSwaWindow, swa_u) ||
      !req_f32(kKvQkScale, c.qk_scale_factor) ||
      !req_f32(kKvRmsNormEps, c.rms_norm_eps) ||
      !req_f32(kKvPostNormEps, c.post_norm_eps) ||
      !req_u32(kKvDraftVocab, dv_u)) {
    return false;
  }
  c.fusion_dim = static_cast<int32_t>(fusion_u);
  c.fc_in_dim = static_cast<int32_t>(fc_in_u);
  c.mlp_hidden = static_cast<int32_t>(mlp_u);
  c.swa_window = static_cast<int32_t>(swa_u);
  c.draft_vocab_size = static_cast<int32_t>(dv_u);

  if (gf.has_kv(kKvNumLayers)) {
    uint32_t nl = 0u;
    if (!req_u32(kKvNumLayers, nl) || nl < 1u || nl > static_cast<uint32_t>(kMaxSoloSpecArLayers)) {
      err = "SoloSpec-AR: invalid solospec_ar.num_layers";
      return false;
    }
    c.num_layers = static_cast<int32_t>(nl);
  } else {
    c.num_layers = 1;
  }

  uint32_t init_u_val = 0u;
  const bool has_init_u = gf.has_kv(kKvInitLayer);
  if (has_init_u && (!req_u32(kKvInitLayer, init_u_val) ||
                     init_u_val > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))) {
    err = "SoloSpec-AR: invalid solospec_ar.init_layer";
    return false;
  }
  const auto* init_arr = gf.kv_u32_array(kKvInitLayers);
  if (gf.has_kv(kKvInitLayers) && init_arr == nullptr) {
    err = "SoloSpec-AR: solospec_ar.init_layers must be U32Array";
    return false;
  }
  if (init_arr != nullptr) {
    if (static_cast<int32_t>(init_arr->size()) != c.num_layers) {
      err = "SoloSpec-AR: solospec_ar.init_layers length != num_layers";
      return false;
    }
    c.init_layers.reserve(init_arr->size());
    for (uint32_t il : *init_arr) {
      if (il > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        err = "SoloSpec-AR: solospec_ar.init_layers entry overflows i32";
        return false;
      }
      c.init_layers.push_back(static_cast<int32_t>(il));
    }
    c.init_layer = has_init_u ? static_cast<int32_t>(init_u_val) : c.init_layers[0];
  } else if (c.num_layers == 1 && has_init_u) {
    c.init_layer = static_cast<int32_t>(init_u_val);
    c.init_layers = {c.init_layer};
  } else {
    err = "SoloSpec-AR: missing solospec_ar.init_layers (or solospec_ar.init_layer for 1-layer)";
    return false;
  }

  float rope_val = 0.0f;
  const bool has_rope_f = gf.has_kv(kKvRopeTheta);
  if (has_rope_f && !req_f32(kKvRopeTheta, rope_val)) {
    return false;
  }
  const auto* rope_arr = gf.kv_f32_array(kKvLayerRopeTheta);
  if (gf.has_kv(kKvLayerRopeTheta) && rope_arr == nullptr) {
    err = "SoloSpec-AR: solospec_ar.layer_rope_theta must be F32Array";
    return false;
  }
  if (rope_arr != nullptr) {
    if (static_cast<int32_t>(rope_arr->size()) != c.num_layers) {
      err = "SoloSpec-AR: solospec_ar.layer_rope_theta length != num_layers";
      return false;
    }
    c.layer_rope_theta = *rope_arr;
    c.rope_theta = has_rope_f ? rope_val : c.layer_rope_theta[0];
  } else if (c.num_layers == 1 && has_rope_f) {
    c.rope_theta = rope_val;
    c.layer_rope_theta = {c.rope_theta};
  } else {
    err = "SoloSpec-AR: missing solospec_ar.layer_rope_theta (or solospec_ar.rope_theta for 1-layer)";
    return false;
  }

  if (!opt_u32_i32(kKvNumHeads, c.num_attention_heads) ||
      !opt_u32_i32(kKvNumKvHeads, c.num_key_value_heads) ||
      !opt_u32_i32(kKvHeadDim, c.head_dim) ||
      !opt_f32(kKvOutputMult, c.output_multiplier) ||
      !opt_f32(kKvSoftcap, c.final_logit_softcapping)) {
    return false;
  }

  const auto* taps = gf.kv_u32_array(kKvTapLayers);
  if (!taps || taps->empty()) {
    err = "SoloSpec-AR: missing or empty u32[] KV " + std::string(kKvTapLayers);
    return false;
  }
  c.tap_layers.reserve(taps->size());
  for (uint32_t l : *taps) c.tap_layers.push_back(static_cast<int32_t>(l));

  const auto* fn = gf.find_tensor(kTFinalNorm);
  if (!fn || fn->n_dims != 1u || fn->ne[0] == 0u) {
    err = "SoloSpec-AR: missing or invalid " + std::string(kTFinalNorm);
    return false;
  }
  c.hidden_size = static_cast<int32_t>(fn->ne[0]);
  if (!c.validate(arch.n_layers, arch.dim, arch.vocab_size, err)) return false;

  const int32_t D = c.hidden_size;
  const int32_t qd = c.q_dim();
  const int32_t kvd = c.kv_dim();
  const int32_t hs = c.mlp_hidden;

  auto req_norm = [&](std::string_view name, uint64_t ne0, uint64_t ne1,
                      const muse_exl3::MixAGgufTensor*& dst) -> bool {
    const auto* t = gf.find_tensor(name);
    if (!t) {
      err = "SoloSpec-AR: missing tensor " + std::string(name);
      return false;
    }
    if (t->gguf_type != muse_exl3::kGgufTypeF32 && t->gguf_type != muse_exl3::kGgufTypeBF16) {
      err = "SoloSpec-AR: norm tensor " + std::string(name) + " must be F32 or BF16";
      return false;
    }
    const bool shape_ok = (ne1 == 0u)
        ? (t->n_dims == 1u && t->ne[0] == ne0)
        : (t->n_dims == 2u && t->ne[0] == ne0 && t->ne[1] == ne1);
    if (!shape_ok) {
      err = "SoloSpec-AR: shape mismatch on " + std::string(name);
      return false;
    }
    dst = t;
    return true;
  };

  auto req_mat = [&](std::string_view name, int32_t rows, int32_t cols, RawMatrixView& dst) -> bool {
    const auto* t = gf.find_tensor(name);
    if (!t) {
      err = "SoloSpec-AR: missing tensor " + std::string(name);
      return false;
    }
    dst = RawMatrixView{};
    dst.rows = rows;
    dst.cols = cols;
    dst.tensor = t;
    if (is_ftq2_gguf_tensor(t)) {
      if (!muse_fitq2::parse_fitq2_header(t->data, t->n_bytes, dst.fq_hdr, dst.fq_lay)) {
        err = "SoloSpec-AR: invalid FTQ2 header on " + std::string(name);
        return false;
      }
      if (static_cast<int32_t>(dst.fq_hdr.rows) < rows ||
          static_cast<int32_t>(dst.fq_hdr.cols) < cols) {
        err = "SoloSpec-AR: FTQ2 dims smaller than logical shape on " + std::string(name);
        return false;
      }
      dst.is_fitq2 = true;
      return true;
    }
    if (t->gguf_type != muse_exl3::kGgufTypeBF16 && t->gguf_type != muse_exl3::kGgufTypeF32) {
      err = "SoloSpec-AR: unsupported weight dtype " + std::to_string(t->gguf_type) +
            " on " + std::string(name) + " (expected BF16, F32, or FTQ2)";
      return false;
    }
    if (t->n_dims != 2u || t->ne[0] != static_cast<uint64_t>(cols) ||
        t->ne[1] != static_cast<uint64_t>(rows)) {
      err = "SoloSpec-AR: shape mismatch on " + std::string(name);
      return false;
    }
    return true;
  };

  if (!req_norm(kTFuserTapNorm, static_cast<uint64_t>(D), static_cast<uint64_t>(c.num_taps()), out.fuser_tap_norm) ||
      !req_norm(kTFcInHnorm0, static_cast<uint64_t>(D), 0u, out.fc_in_hnorm_0) ||
      !req_norm(kTFcInHnormAr, static_cast<uint64_t>(D), 0u, out.fc_in_hnorm_ar) ||
      !req_norm(kTFcInEnorm, static_cast<uint64_t>(D), 0u, out.fc_in_enorm) ||
      !req_norm(kTFinalNorm, static_cast<uint64_t>(D), 0u, out.final_norm)) {
    return false;
  }

  if (!req_mat(kTFuserDown, c.fusion_dim, c.fuser_in_dim(), out.fuser_down) ||
      !req_mat(kTFuserUp, D, c.fusion_dim, out.fuser_up) ||
      !req_mat(kTFcInDown, c.fc_in_dim, c.fc_in_width(), out.fc_in_down) ||
      !req_mat(kTFcInUp, D, c.fc_in_dim, out.fc_in_up)) {
    return false;
  }

  out.layers.resize(static_cast<size_t>(c.num_layers));
  for (int32_t l = 0; l < c.num_layers; ++l) {
    auto& lv = out.layers[static_cast<size_t>(l)];
    if (!req_norm(ssar_blk_tensor_name(l, "input_ln.weight"), static_cast<uint64_t>(D), 0u, lv.input_ln) ||
        !req_norm(ssar_blk_tensor_name(l, "post_attn_ln.weight"), static_cast<uint64_t>(D), 0u, lv.post_attn_ln) ||
        !req_norm(ssar_blk_tensor_name(l, "pre_ffn_ln.weight"), static_cast<uint64_t>(D), 0u, lv.pre_ffn_ln) ||
        !req_norm(ssar_blk_tensor_name(l, "post_ffn_ln.weight"), static_cast<uint64_t>(D), 0u, lv.post_ffn_ln) ||
        !req_mat(ssar_blk_tensor_name(l, "q_proj.weight"), qd, D, lv.q) ||
        !req_mat(ssar_blk_tensor_name(l, "gate_proj.weight"), qd, D, lv.gate) ||
        !req_mat(ssar_blk_tensor_name(l, "k_proj.weight"), kvd, D, lv.k) ||
        !req_mat(ssar_blk_tensor_name(l, "v_proj.weight"), kvd, D, lv.v) ||
        !req_mat(ssar_blk_tensor_name(l, "o_proj.weight"), D, qd, lv.o) ||
        !req_mat(ssar_blk_tensor_name(l, "mlp_gate.weight"), hs, D, lv.mlp_gate) ||
        !req_mat(ssar_blk_tensor_name(l, "mlp_up.weight"), hs, D, lv.mlp_up) ||
        !req_mat(ssar_blk_tensor_name(l, "mlp_down.weight"), D, hs, lv.mlp_down)) {
      return false;
    }
  }

  if (c.draft_vocab_size > 0) {
    const auto* d2t = gf.find_tensor(kTDraftHeadD2t);
    if (!d2t || d2t->gguf_type != muse_exl3::kGgufTypeI32 || d2t->n_dims != 1u ||
        d2t->ne[0] != static_cast<uint64_t>(c.draft_vocab_size)) {
      err = "SoloSpec-AR: missing or invalid " + std::string(kTDraftHeadD2t);
      return false;
    }
    const auto* ids = reinterpret_cast<const int32_t*>(d2t->data);
    for (int32_t i = 0; i < c.draft_vocab_size; ++i) {
      if (ids[i] < 0 || (arch.vocab_size > 0 && ids[i] >= arch.vocab_size)) {
        err = "SoloSpec-AR: d2t entry out of vocab range at index " + std::to_string(i);
        return false;
      }
    }
    std::vector<int32_t> sorted_ids(ids, ids + c.draft_vocab_size);
    std::sort(sorted_ids.begin(), sorted_ids.end());
    if (std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) != sorted_ids.end()) {
      err = "SoloSpec-AR: duplicate token ID in d2t";
      return false;
    }
    out.draft_head_d2t = d2t;
    if (!req_mat(kTDraftHeadW, c.draft_vocab_size, D, out.draft_head)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Host Reference Model, Math Primitives & AR Tree Expansion Mirror
// ---------------------------------------------------------------------------

struct SoloSpecArHostLayer {
  std::vector<float> input_ln;     // [D], centered, rms_norm_eps
  std::vector<float> post_attn_ln; // [D], centered, post_norm_eps
  std::vector<float> pre_ffn_ln;   // [D], centered, rms_norm_eps
  std::vector<float> post_ffn_ln;  // [D], centered, post_norm_eps
  std::vector<float> qkvg;         // [2*q_dim + 2*kv_dim, D]
  std::vector<float> o;            // [D, q_dim]
  std::vector<float> mlp_gate;     // [mlp_hidden, D]
  std::vector<float> mlp_up;       // [mlp_hidden, D]
  std::vector<float> mlp_down;     // [D, mlp_hidden]
};

struct SoloSpecArHostModel {
  SoloSpecArConfig cfg;
  std::vector<float> fuser_tap_norm;  // [num_taps * D], centered
  std::vector<float> fuser_down;      // [fusion_dim, num_taps * D]
  std::vector<float> fuser_up;        // [D, fusion_dim]
  std::vector<float> fc_in_hnorm_0;   // [D], centered
  std::vector<float> fc_in_hnorm_ar;  // [D], centered
  std::vector<float> fc_in_enorm;     // [D], centered
  std::vector<float> fc_in_down;      // [fc_in_dim, 2 * D]
  std::vector<float> fc_in_up;        // [D, fc_in_dim]
  std::vector<SoloSpecArHostLayer> layers;
  std::vector<float> final_norm;      // [D], UNSHIFTED, rms_norm_eps
  std::vector<int32_t> d2t;           // [draft_vocab_size]
  std::vector<float> draft_head;      // [draft_vocab_size, D]
};

[[nodiscard]] inline bool load_solospec_ar_host_gguf(
    const std::string& path,
    const MuseGlimmerArchConfig& arch,
    SoloSpecArHostModel& out,
    std::string& err) {
  muse_exl3::MixAGgufFile gf;
  if (!gf.open(path, err)) return false;
  SoloSpecArGgufViews v{};
  if (!parse_solospec_ar_gguf_views(gf, arch, v, err)) return false;

  out = SoloSpecArHostModel{};
  out.cfg = v.cfg;
  const size_t D = static_cast<size_t>(v.cfg.hidden_size);
  const size_t nt = static_cast<size_t>(v.cfg.num_taps());
  if (!read_norm_tensor_f32(v.fuser_tap_norm, nt * D, out.fuser_tap_norm, err) ||
      !read_norm_tensor_f32(v.fc_in_hnorm_0, D, out.fc_in_hnorm_0, err) ||
      !read_norm_tensor_f32(v.fc_in_hnorm_ar, D, out.fc_in_hnorm_ar, err) ||
      !read_norm_tensor_f32(v.fc_in_enorm, D, out.fc_in_enorm, err) ||
      !read_norm_tensor_f32(v.final_norm, D, out.final_norm, err)) {
    return false;
  }
  if (!read_matrix_bf16_as_f32(v.fuser_down, out.fuser_down, err) ||
      !read_matrix_bf16_as_f32(v.fuser_up, out.fuser_up, err) ||
      !read_matrix_bf16_as_f32(v.fc_in_down, out.fc_in_down, err) ||
      !read_matrix_bf16_as_f32(v.fc_in_up, out.fc_in_up, err)) {
    return false;
  }
  out.layers.resize(static_cast<size_t>(v.cfg.num_layers));
  for (int32_t l = 0; l < v.cfg.num_layers; ++l) {
    const auto& lv = v.layers[static_cast<size_t>(l)];
    auto& hl = out.layers[static_cast<size_t>(l)];
    std::vector<float> q, g, k, vv;
    if (!read_norm_tensor_f32(lv.input_ln, D, hl.input_ln, err) ||
        !read_norm_tensor_f32(lv.post_attn_ln, D, hl.post_attn_ln, err) ||
        !read_norm_tensor_f32(lv.pre_ffn_ln, D, hl.pre_ffn_ln, err) ||
        !read_norm_tensor_f32(lv.post_ffn_ln, D, hl.post_ffn_ln, err) ||
        !read_matrix_bf16_as_f32(lv.q, q, err) ||
        !read_matrix_bf16_as_f32(lv.gate, g, err) ||
        !read_matrix_bf16_as_f32(lv.k, k, err) ||
        !read_matrix_bf16_as_f32(lv.v, vv, err) ||
        !read_matrix_bf16_as_f32(lv.o, hl.o, err) ||
        !read_matrix_bf16_as_f32(lv.mlp_gate, hl.mlp_gate, err) ||
        !read_matrix_bf16_as_f32(lv.mlp_up, hl.mlp_up, err) ||
        !read_matrix_bf16_as_f32(lv.mlp_down, hl.mlp_down, err)) {
      return false;
    }
    hl.qkvg.reserve(q.size() + g.size() + k.size() + vv.size());
    hl.qkvg.insert(hl.qkvg.end(), q.begin(), q.end());
    hl.qkvg.insert(hl.qkvg.end(), g.begin(), g.end());
    hl.qkvg.insert(hl.qkvg.end(), k.begin(), k.end());
    hl.qkvg.insert(hl.qkvg.end(), vv.begin(), vv.end());
  }

  if (v.cfg.draft_vocab_size > 0) {
    out.d2t.resize(static_cast<size_t>(v.cfg.draft_vocab_size));
    std::memcpy(out.d2t.data(), v.draft_head_d2t->data, out.d2t.size() * sizeof(int32_t));
    if (!read_matrix_bf16_as_f32(v.draft_head, out.draft_head, err)) return false;
  }
  return true;
}

inline void ssar_rmsnorm(
    const float* x,
    const float* w,
    bool centered,
    float eps,
    int32_t rows,
    int32_t dim,
    float* out) noexcept {
  const float shift = centered ? 1.0f : 0.0f;
  const float inv_d = 1.0f / static_cast<float>(dim);
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double ss = 0.0;
    for (int32_t c = 0; c < dim; ++c) ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) * inv_d + eps);
    for (int32_t c = 0; c < dim; ++c) {
      const float sc = w ? (shift + w[c]) : 1.0f;
      yr[c] = xr[c] * inv * sc;
    }
  }
}

inline void ssar_linear_t(
    const float* x,
    const float* w,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    bool add_res,
    float* y) noexcept {
  for (int32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
    for (int32_t o = 0; o < out_dim; ++o) {
      const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
      double acc = add_res ? static_cast<double>(yr[o]) : 0.0;
      for (int32_t c = 0; c < in_dim; ++c) {
        acc += static_cast<double>(xr[c]) * static_cast<double>(wr[c]);
      }
      yr[o] = static_cast<float>(acc);
    }
  }
}

inline void ssar_silu_inplace(float* x, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const float v = x[i];
    x[i] = v / (1.0f + std::exp(-v));
  }
}

inline void ssar_rope_rotate_half(
    float* vec,
    int32_t n_heads,
    int32_t head_dim,
    int32_t rope_pos,
    float rope_theta) noexcept {
  if (!(rope_theta > 0.0f)) return;
  const int32_t half = head_dim / 2;
  for (int32_t h = 0; h < n_heads; ++h) {
    float* hv = vec + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    for (int32_t i = 0; i < half; ++i) {
      const float freq = static_cast<float>(rope_pos) *
          std::pow(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
      const float c = std::cos(freq);
      const float s = std::sin(freq);
      const float x0 = hv[i];
      const float x1 = hv[i + half];
      hv[i] = x0 * c - x1 * s;
      hv[i + half] = x1 * c + x0 * s;
    }
  }
}

inline void ssar_fuser_fwd(
    const SoloSpecArHostModel& m,
    const float* raw_taps,
    int32_t rows,
    float* out_h_ctx) {
  const int32_t nt = m.cfg.num_taps();
  const int32_t D = m.cfg.hidden_size;
  const int32_t f_in = m.cfg.fuser_in_dim();
  const int32_t r_f = m.cfg.fusion_dim;
  std::vector<float> normed(static_cast<size_t>(rows) * static_cast<size_t>(f_in));
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t ti = 0; ti < nt; ++ti) {
      const size_t off = (static_cast<size_t>(r) * static_cast<size_t>(nt) + static_cast<size_t>(ti)) *
                         static_cast<size_t>(D);
      ssar_rmsnorm(raw_taps + off, m.fuser_tap_norm.data() + static_cast<size_t>(ti) * static_cast<size_t>(D),
                   /*centered=*/true, m.cfg.rms_norm_eps, 1, D, normed.data() + off);
    }
    const size_t last_off = (static_cast<size_t>(r) * static_cast<size_t>(nt) + static_cast<size_t>(nt - 1)) *
                            static_cast<size_t>(D);
    std::copy_n(raw_taps + last_off, D, out_h_ctx + static_cast<size_t>(r) * static_cast<size_t>(D));
  }
  std::vector<float> hid(static_cast<size_t>(rows) * static_cast<size_t>(r_f));
  ssar_linear_t(normed.data(), m.fuser_down.data(), rows, f_in, r_f, false, hid.data());
  ssar_silu_inplace(hid.data(), hid.size());
  ssar_linear_t(hid.data(), m.fuser_up.data(), rows, r_f, D, /*add_res=*/true, out_h_ctx);
}

inline void ssar_fc_in_fwd(
    const SoloSpecArHostModel& m,
    const float* h_ctx,
    const float* raw_emb,
    bool use_hnorm_0,
    int32_t rows,
    float* out_r0) {
  const int32_t D = m.cfg.hidden_size;
  const int32_t fc_w = m.cfg.fc_in_width();
  const int32_t r_fc = m.cfg.fc_in_dim;
  std::vector<float> h_n(static_cast<size_t>(rows) * static_cast<size_t>(D));
  std::vector<float> e_n(static_cast<size_t>(rows) * static_cast<size_t>(D));
  ssar_rmsnorm(h_ctx, use_hnorm_0 ? m.fc_in_hnorm_0.data() : m.fc_in_hnorm_ar.data(),
               /*centered=*/true, m.cfg.rms_norm_eps, rows, D, h_n.data());
  ssar_rmsnorm(raw_emb, m.fc_in_enorm.data(),
               /*centered=*/true, m.cfg.rms_norm_eps, rows, D, e_n.data());
  std::vector<float> cat(static_cast<size_t>(rows) * static_cast<size_t>(fc_w));
  for (int32_t r = 0; r < rows; ++r) {
    const size_t d_off = static_cast<size_t>(r) * static_cast<size_t>(D);
    const size_t c_off = static_cast<size_t>(r) * static_cast<size_t>(fc_w);
    std::copy_n(h_n.data() + d_off, D, cat.data() + c_off);
    std::copy_n(e_n.data() + d_off, D, cat.data() + c_off + D);
    for (int32_t c = 0; c < D; ++c) out_r0[d_off + c] = h_n[d_off + c] + e_n[d_off + c];
  }
  std::vector<float> hid(static_cast<size_t>(rows) * static_cast<size_t>(r_fc));
  ssar_linear_t(cat.data(), m.fc_in_down.data(), rows, fc_w, r_fc, false, hid.data());
  ssar_silu_inplace(hid.data(), hid.size());
  ssar_linear_t(hid.data(), m.fc_in_up.data(), rows, r_fc, D, /*add_res=*/true, out_r0);
}

struct HostKvRing {
  int32_t ring_cap = 0;
  int32_t kv_dim = 0;
  std::vector<float> k;
  std::vector<float> v;

  void init(int32_t cap, int32_t kvd) {
    ring_cap = cap;
    kv_dim = kvd;
    k.assign(static_cast<size_t>(cap) * static_cast<size_t>(kvd), 0.0f);
    v.assign(static_cast<size_t>(cap) * static_cast<size_t>(kvd), 0.0f);
  }
  void write_slot(int32_t kv_pos, const float* kr, const float* vr) {
    const int32_t slot = (ring_cap > 0) ? (kv_pos % ring_cap) : kv_pos;
    std::copy_n(kr, kv_dim, k.data() + static_cast<size_t>(slot) * static_cast<size_t>(kv_dim));
    std::copy_n(vr, kv_dim, v.data() + static_cast<size_t>(slot) * static_cast<size_t>(kv_dim));
  }
  const float* read_k(int32_t kv_pos) const {
    const int32_t slot = (ring_cap > 0) ? (kv_pos % ring_cap) : kv_pos;
    return k.data() + static_cast<size_t>(slot) * static_cast<size_t>(kv_dim);
  }
  const float* read_v(int32_t kv_pos) const {
    const int32_t slot = (ring_cap > 0) ? (kv_pos % ring_cap) : kv_pos;
    return v.data() + static_cast<size_t>(slot) * static_cast<size_t>(kv_dim);
  }
};

inline void ssar_layer_step_fwd_host(
    const SoloSpecArConfig& cfg,
    const SoloSpecArHostLayer& ly,
    float rope_theta,
    const float* h_in,
    int32_t rope_pos,
    int32_t kv_base_pos,    // = base_pos - 1 (shifted ring where q>=1 lives at slot q-1)
    int32_t kv_write_pos,   // = kv_base_pos + node_idx
    int32_t tail_len,
    uint64_t ancestry_mask,
    const int32_t* tail_rope_pos,
    HostKvRing& kv,
    bool kv_only,
    float* out_h) {
  const int32_t D = cfg.hidden_size;
  const int32_t qd = cfg.q_dim();
  const int32_t kvd = cfg.kv_dim();
  const int32_t hs = cfg.mlp_hidden;
  const int32_t stride = cfg.qkvg_dim();
  const int32_t n_h = cfg.num_attention_heads;
  const int32_t n_kv = cfg.num_key_value_heads;
  const int32_t hd = cfg.head_dim;
  const int32_t group = n_h / n_kv;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> inp(static_cast<size_t>(D));
  std::vector<float> qkvg(static_cast<size_t>(stride));
  ssar_rmsnorm(h_in, ly.input_ln.data(), true, cfg.rms_norm_eps, 1, D, inp.data());
  ssar_linear_t(inp.data(), ly.qkvg.data(), 1, D, stride, false, qkvg.data());

  float* q_ptr = qkvg.data();
  const float* g_ptr = qkvg.data() + qd;
  float* k_ptr = qkvg.data() + 2 * qd;
  const float* v_ptr = k_ptr + kvd;
  // Weightless K RMSNorm with NO qk_scale_factor (3.87 is Q-only!).
  ssar_rmsnorm(k_ptr, nullptr, false, cfg.rms_norm_eps, n_kv, hd, k_ptr);
  ssar_rope_rotate_half(k_ptr, n_kv, hd, rope_pos, rope_theta);
  kv.write_slot(kv_write_pos, k_ptr, v_ptr);
  if (kv_only) return;

  ssar_rmsnorm(q_ptr, nullptr, false, cfg.rms_norm_eps, n_h, hd, q_ptr);
  for (int32_t i = 0; i < qd; ++i) q_ptr[i] *= cfg.qk_scale_factor;
  ssar_rope_rotate_half(q_ptr, n_h, hd, rope_pos, rope_theta);

  // Shifted ring SWA window: prefix slot kp maps to logical pos kp + 1, so
  // (rope_pos - (kp + 1)) < swa_window <=> kp >= rope_pos - swa_window.
  const int32_t t_start = std::max(0, std::min(kv_base_pos, rope_pos - cfg.swa_window));
  std::vector<int32_t> vis_slots;
  for (int32_t kp = t_start; kp < kv_base_pos; ++kp) vis_slots.push_back(kp);
  for (int32_t j = 0; j < tail_len; ++j) {
    if (((ancestry_mask >> static_cast<uint32_t>(j)) & 1ull) == 0ull) continue;
    const int32_t k_rope = tail_rope_pos ? tail_rope_pos[j] : (kv_base_pos + 1 + j);
    if ((rope_pos - k_rope) < cfg.swa_window) vis_slots.push_back(kv_base_pos + j);
  }

  std::vector<float> gated(static_cast<size_t>(qd), 0.0f);
  std::vector<double> scores(vis_slots.size(), 0.0);
  for (int32_t qh = 0; qh < n_h; ++qh) {
    const int32_t kh = qh / group;
    const float* qr = q_ptr + static_cast<size_t>(qh) * static_cast<size_t>(hd);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vis_slots.size(); ++i) {
      const float* kr = kv.read_k(vis_slots[i]) + static_cast<size_t>(kh) * static_cast<size_t>(hd);
      double dot = 0.0;
      for (int32_t c = 0; c < hd; ++c) dot += static_cast<double>(qr[c]) * static_cast<double>(kr[c]);
      const double sc = dot * static_cast<double>(attn_scale);
      scores[i] = sc;
      if (sc > max_s) max_s = sc;
    }
    double sum_e = 0.0;
    for (double& sc : scores) { sc = std::exp(sc - max_s); sum_e += sc; }
    const double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
    for (int32_t c = 0; c < hd; ++c) {
      double acc = 0.0;
      for (size_t i = 0; i < vis_slots.size(); ++i) {
        const float* vr = kv.read_v(vis_slots[i]) + static_cast<size_t>(kh) * static_cast<size_t>(hd);
        acc += (scores[i] * inv_e) * static_cast<double>(vr[c]);
      }
      const float sig = 1.0f / (1.0f + std::exp(-g_ptr[qh * hd + c]));
      gated[static_cast<size_t>(qh * hd + c)] = static_cast<float>(acc) * sig;
    }
  }

  std::vector<float> o_raw(static_cast<size_t>(D));
  std::vector<float> o_norm(static_cast<size_t>(D));
  std::vector<float> h_mid(static_cast<size_t>(D));
  ssar_linear_t(gated.data(), ly.o.data(), 1, qd, D, false, o_raw.data());
  ssar_rmsnorm(o_raw.data(), ly.post_attn_ln.data(), true, cfg.post_norm_eps, 1, D, o_norm.data());
  for (int32_t c = 0; c < D; ++c) h_mid[static_cast<size_t>(c)] = h_in[c] + o_norm[static_cast<size_t>(c)];

  std::vector<float> ffn_inp(static_cast<size_t>(D));
  std::vector<float> mg(static_cast<size_t>(hs));
  std::vector<float> mu(static_cast<size_t>(hs));
  std::vector<float> md(static_cast<size_t>(D));
  std::vector<float> md_norm(static_cast<size_t>(D));
  ssar_rmsnorm(h_mid.data(), ly.pre_ffn_ln.data(), true, cfg.rms_norm_eps, 1, D, ffn_inp.data());
  ssar_linear_t(ffn_inp.data(), ly.mlp_gate.data(), 1, D, hs, false, mg.data());
  ssar_linear_t(ffn_inp.data(), ly.mlp_up.data(), 1, D, hs, false, mu.data());
  ssar_silu_inplace(mg.data(), mg.size());
  for (int32_t c = 0; c < hs; ++c) mg[static_cast<size_t>(c)] *= mu[static_cast<size_t>(c)];
  ssar_linear_t(mg.data(), ly.mlp_down.data(), 1, hs, D, false, md.data());
  ssar_rmsnorm(md.data(), ly.post_ffn_ln.data(), true, cfg.post_norm_eps, 1, D, md_norm.data());
  for (int32_t c = 0; c < D; ++c) out_h[c] = h_mid[static_cast<size_t>(c)] + md_norm[static_cast<size_t>(c)];
}

// Commits prefix position q >= 1 using taps[q-1] and raw embed[ids[q]] into per-layer ring slot (q - 1).
// For l < num_layers - 1, runs full causal SWA attention + MLP to feed h_{l+1} into layer l + 1;
// for the last layer l == num_layers - 1, commits K/V only.
inline void ssar_prefix_commit_host(
    const SoloSpecArHostModel& m,
    const float* tap_prev,
    const float* raw_emb_q,
    int32_t q_pos,
    std::vector<HostKvRing>& kvs) {
  const int32_t D = m.cfg.hidden_size;
  std::vector<float> h_ctx(static_cast<size_t>(D));
  std::vector<float> h_cur(static_cast<size_t>(D));
  std::vector<float> h_next(static_cast<size_t>(D));
  ssar_fuser_fwd(m, tap_prev, 1, h_ctx.data());
  ssar_fc_in_fwd(m, h_ctx.data(), raw_emb_q, /*use_hnorm_0=*/true, 1, h_cur.data());
  for (int32_t l = 0; l < m.cfg.num_layers; ++l) {
    const bool is_last = (l + 1 == m.cfg.num_layers);
    ssar_layer_step_fwd_host(
        m.cfg, m.layers[static_cast<size_t>(l)], m.cfg.rope_theta_for(l),
        h_cur.data(), q_pos, q_pos - 1, q_pos - 1, 1, 1ull, &q_pos,
        kvs[static_cast<size_t>(l)], /*kv_only=*/is_last,
        is_last ? nullptr : h_next.data());
    if (!is_last) h_cur.swap(h_next);
  }
}

// 1-layer convenience overload for backwards compatibility.
inline void ssar_prefix_commit_host(
    const SoloSpecArHostModel& m,
    const float* tap_prev,
    const float* raw_emb_q,
    int32_t q_pos,
    HostKvRing& kv) {
  const int32_t D = m.cfg.hidden_size;
  std::vector<float> h_ctx(static_cast<size_t>(D));
  std::vector<float> r_0(static_cast<size_t>(D));
  ssar_fuser_fwd(m, tap_prev, 1, h_ctx.data());
  ssar_fc_in_fwd(m, h_ctx.data(), raw_emb_q, /*use_hnorm_0=*/true, 1, r_0.data());
  ssar_layer_step_fwd_host(
      m.cfg, m.layers[0], m.cfg.rope_theta_for(0),
      r_0.data(), q_pos, q_pos - 1, q_pos - 1, 1, 1ull, &q_pos,
      kv, /*kv_only=*/true, nullptr);
}

inline void ssar_block_step_fwd_host(
    const SoloSpecArHostModel& m,
    const float* r_0,
    int32_t rope_pos,
    int32_t kv_base_pos,    // = base_pos - 1 (shifted ring where q>=1 lives at slot q-1)
    int32_t kv_write_pos,   // = kv_base_pos + node_idx
    int32_t tail_len,
    uint64_t ancestry_mask,
    const int32_t* tail_rope_pos,
    std::vector<HostKvRing>& kvs,
    float* out_h_draft) {
  const int32_t D = m.cfg.hidden_size;
  std::vector<float> h_cur;
  std::vector<float> h_next;
  if (m.cfg.num_layers > 1) {
    h_cur.resize(static_cast<size_t>(D));
    h_next.resize(static_cast<size_t>(D));
  }
  for (int32_t l = 0; l < m.cfg.num_layers; ++l) {
    const bool is_last = (l + 1 == m.cfg.num_layers);
    const float* in_ptr = (l == 0) ? r_0 : h_cur.data();
    float* out_ptr = is_last ? out_h_draft : h_next.data();
    ssar_layer_step_fwd_host(
        m.cfg, m.layers[static_cast<size_t>(l)], m.cfg.rope_theta_for(l),
        in_ptr, rope_pos, kv_base_pos, kv_write_pos, tail_len, ancestry_mask,
        tail_rope_pos, kvs[static_cast<size_t>(l)], /*kv_only=*/false, out_ptr);
    if (!is_last) h_cur.swap(h_next);
  }
}

// 1-layer convenience overload for backwards compatibility.
inline void ssar_block_step_fwd_host(
    const SoloSpecArHostModel& m,
    const float* r_0,
    int32_t rope_pos,
    int32_t kv_base_pos,
    int32_t kv_write_pos,
    int32_t tail_len,
    uint64_t ancestry_mask,
    const int32_t* tail_rope_pos,
    HostKvRing& kv,
    float* out_h_draft) {
  ssar_layer_step_fwd_host(
      m.cfg, m.layers[0], m.cfg.rope_theta_for(0),
      r_0, rope_pos, kv_base_pos, kv_write_pos, tail_len, ancestry_mask,
      tail_rope_pos, kv, /*kv_only=*/false, out_h_draft);
}

// Applies UNSHIFTED final_norm (w * rms_norm(x)), draft_head (optionally sliced to
// the first `v_active` hot rows when v_active > 0), output_multiplier, and softcap.
inline void ssar_draft_logits_fwd_host(
    const SoloSpecArHostModel& m,
    const float* h_draft,
    int32_t rows,
    float* out_logits,
    int32_t v_active = 0) {
  const int32_t D = m.cfg.hidden_size;
  const int32_t Vd = (v_active > 0 && v_active < m.cfg.draft_vocab_size)
                         ? v_active
                         : m.cfg.draft_vocab_size;
  std::vector<float> h_out(static_cast<size_t>(rows) * static_cast<size_t>(D));
  // CRITICAL: final_norm is stored UNSHIFTED (w ~ 1.0), NEVER centered!
  ssar_rmsnorm(h_draft, m.final_norm.data(), /*centered=*/false, m.cfg.rms_norm_eps, rows, D, h_out.data());
  ssar_linear_t(h_out.data(), m.draft_head.data(), rows, D, Vd, false, out_logits);
  const float mult = m.cfg.output_multiplier;
  const float cap = m.cfg.final_logit_softcapping;
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(Vd);
  for (size_t i = 0; i < total; ++i) {
    const float z = out_logits[i] * mult;
    out_logits[i] = (cap > 0.0f) ? (cap * std::tanh(z / cap)) : z;
  }
}

// Computes exact full-vocab log_softmax and selects top-K remapped via optional d2t[].
inline void ssar_topk_d2t_host(
    const float* capped_logits,
    const int32_t* d2t,
    int32_t V_d,
    int32_t k_top,
    float* out_log_q,
    int32_t* out_ids) {
  double max_l = -std::numeric_limits<double>::infinity();
  for (int32_t i = 0; i < V_d; ++i) {
    if (std::isfinite(capped_logits[i]) && capped_logits[i] > max_l) max_l = capped_logits[i];
  }
  double sum_e = 0.0;
  for (int32_t i = 0; i < V_d; ++i) {
    if (std::isfinite(capped_logits[i])) sum_e += std::exp(static_cast<double>(capped_logits[i]) - max_l);
  }
  const double lse = max_l + std::log(std::max(sum_e, 1e-300));
  std::vector<std::pair<float, int32_t>> items;
  items.reserve(static_cast<size_t>(V_d));
  for (int32_t i = 0; i < V_d; ++i) {
    const float lq = static_cast<float>(static_cast<double>(capped_logits[i]) - lse);
    const int32_t gid = d2t ? d2t[i] : i;
    items.emplace_back(lq, gid);
  }
  std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });
  const int32_t lim = std::min(k_top, V_d);
  for (int32_t k = 0; k < lim; ++k) {
    out_log_q[k] = items[static_cast<size_t>(k)].first;
    out_ids[k] = items[static_cast<size_t>(k)].second;
  }
  for (int32_t k = lim; k < k_top; ++k) {
    out_log_q[k] = -std::numeric_limits<float>::infinity();
    out_ids[k] = 0;
  }
}

// Host mirror of k_muse_ar_tree_expand_step for bit-exact unit testing of ancestry masks,
// Coupled Gumbel-Max invariance, EAGLE-2/3 D=7 global best-first post-pruning,
// C=1..64 schedules, tail_pos SWA visibility, and GPU confidence early stop.
inline void ssar_ar_expand_step_host(
    const muse_tree::MuseArTreeExpandArgs& a,
    muse_tree::MuseArTreeStateDev* state,
    const float* topk_log_q,
    const int32_t* topk_ids,
    const float* in_h_draft,
    float* out_next_h_ctx,
    int32_t* out_next_tokens,
    int32_t* out_next_rope_pos,
    int32_t* out_next_kv_pos,
    uint64_t* out_next_ancestry,
    int32_t* out_tok_ids,
    int32_t* out_rope_pos,
    int32_t* out_kv_write_pos,
    uint64_t* out_ancestry,
    muse_tree::MuseTreeVerifyPlanDev* out_verify_plan,
    int32_t* out_early_stop_v16,
    int32_t* out_tail_pos = nullptr,
    int32_t* out_alive = nullptr) {
  using muse_tree::kMuseArMaxCands;
  using muse_tree::kMuseArMaxWidthPerStream;
  using muse_tree::kMuseMaxSelectorTopK;
  using muse_tree::kMuseMaxTreeNodes;
  const bool post_prune = (a.write_verify_meta & muse_tree::kArExpandPostPrune) != 0;
  auto pad_inactive_next = [&](int32_t j_from) {
    const int32_t rope_p = a.base_pos + a.depth + 1;
    const int32_t dummy_kv = a.base_pos + a.kv_pos_bias + a.max_nodes;
    for (int32_t j = j_from; j < a.n_expand; ++j) {
      if (out_next_tokens) out_next_tokens[a.next_row_off + j] = a.anchor_tok;
      if (out_next_rope_pos) out_next_rope_pos[a.next_row_off + j] = rope_p;
      if (out_next_kv_pos) out_next_kv_pos[a.next_row_off + j] = dummy_kv;
      if (out_next_ancestry) out_next_ancestry[a.next_row_off + j] = 1ull;
      if (out_next_h_ctx && a.hidden_dim > 0) {
        std::fill_n(out_next_h_ctx + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(a.hidden_dim),
                    a.hidden_dim, 0.0f);
      }
    }
  };

  if (a.depth == 0) {
    state->n_nodes = 1;
    state->early_stopped = 0;
    state->active_count = 1;
    state->cand_count = 1;
    for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) state->row_tail_len[r] = 1;
    state->active_node_ids[0] = 0;
    state->active_cand_ids[0] = 0;
    state->active_cum_score[0] = 0.0f;
    state->active_cum_log_q[0] = 0.0f;
    state->node_parent[0] = -1;
    state->node_tok[0] = a.anchor_tok;
    state->node_depth[0] = 0;
    state->node_mask[0] = 1ull;
    state->cand_parent[0] = -1;
    state->cand_tok[0] = a.anchor_tok;
    state->cand_depth[0] = 0;
    state->cand_cum_score[0] = 0.0f;
    state->cand_cum_log_q[0] = 0.0f;
    if (out_tail_pos) out_tail_pos[0] = a.base_pos + a.kv_pos_bias;
    if (out_early_stop_v16) *out_early_stop_v16 = 0;
    if (out_alive) *out_alive = 1;
  } else if (state->early_stopped != 0) {
    pad_inactive_next(0);
    return;
  }

  const int32_t cur_n = state->n_nodes;
  const int32_t m_in = std::min(a.m_in, state->active_count);
  const int32_t k_top = std::clamp<int32_t>(a.k_top, 1, kMuseMaxSelectorTopK);
  const bool raw_logit_in = (a.write_verify_meta & muse_tree::kArExpandInputsRawLogits) != 0;
  const bool use_coupled = (a.greedy == 0 && a.coupled_gumbel != 0 && a.temperature > 1e-6f);
  const bool do_nuc = use_coupled && muse_tree::muse_tree_should_filter_nucleus(a.top_p, a.min_p);
  const float inv_t = use_coupled ? (1.0f / a.temperature) : 1.0f;
  const float inv_sig = (a.edge_sigma > 1e-4f) ? (1.0f / a.edge_sigma) : 1.0f;

  struct PoolCand {
    float cum_score;
    float cum_log_q;
    int32_t parent_slot;
    int32_t parent_node;
    int32_t parent_cand;
    int32_t tok;
  };
  std::vector<PoolCand> pool;
  for (int32_t ps = 0; ps < m_in; ++ps) {
    const int32_t row = a.in_row_off + ps;
    const float* lq_row = topk_log_q + static_cast<size_t>(row) * static_cast<size_t>(k_top);
    const int32_t* id_row = topk_ids + static_cast<size_t>(row) * static_cast<size_t>(k_top);
    std::vector<int32_t> ut;
    std::vector<float> us;
    for (int32_t k = 0; k < k_top; ++k) {
      const int32_t tok = id_row[k];
      const float sc = lq_row[k];
      if (tok < 0 || tok >= a.vocab_size || !std::isfinite(sc)) continue;
      bool dup = false;
      for (size_t j = 0; j < ut.size(); ++j) {
        if (ut[j] == tok) { if (sc > us[j]) us[j] = sc; dup = true; break; }
      }
      if (!dup) { ut.push_back(tok); us.push_back(sc); }
    }
    const int32_t u_cnt = static_cast<int32_t>(ut.size());
    if (u_cnt == 0) continue;
    float max_s = us[0];
    for (int32_t i = 1; i < u_cnt; ++i) max_s = std::max(max_s, us[i]);
    std::vector<double> exp_t(static_cast<size_t>(u_cnt)), exp_1(static_cast<size_t>(u_cnt));
    double sum_e = 0.0, sum_1 = 0.0;
    for (int32_t i = 0; i < u_cnt; ++i) {
      exp_t[static_cast<size_t>(i)] = std::exp((static_cast<double>(us[static_cast<size_t>(i)]) - max_s) * inv_t);
      exp_1[static_cast<size_t>(i)] = std::exp(static_cast<double>(us[static_cast<size_t>(i)]) - max_s);
      sum_e += exp_t[static_cast<size_t>(i)];
      sum_1 += exp_1[static_cast<size_t>(i)];
    }
    std::vector<int32_t> ord(static_cast<size_t>(u_cnt), 0);
    const uint32_t keep_mask = do_nuc
        ? muse_tree::muse_tree_nucleus_keep_mask(
              us.data(), ut.data(), exp_t.data(), sum_e, u_cnt, a.top_p, a.min_p, ord.data())
        : ((u_cnt >= 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(u_cnt)) - 1u));
    if (do_nuc) {
      sum_e = 0.0;
      for (int32_t i = 0; i < u_cnt; ++i) {
        if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) sum_e += exp_t[static_cast<size_t>(i)];
      }
    }
    const double lse_t = static_cast<double>(max_s) * inv_t + std::log(std::max(sum_e, 1e-300));
    const double lse_1 = static_cast<double>(max_s) + std::log(std::max(sum_1, 1e-300));
    const double log_mass = raw_logit_in ? 0.0 : std::clamp(lse_1, -70.0, 0.0);
    std::vector<double> z(static_cast<size_t>(u_cnt), 0.0);
    double max_z = -1e300;
    if (use_coupled) {
      const int32_t next_pos = a.base_pos + a.depth + 1;
      for (int32_t i = 0; i < u_cnt; ++i) {
        if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
        const double lq = static_cast<double>(us[static_cast<size_t>(i)]) * inv_t - lse_t;
        z[static_cast<size_t>(i)] = lq + muse_tree::muse_keyed_gumbel_noise_f64(
            a.gumbel_seed, next_pos, ut[static_cast<size_t>(i)]);
        max_z = std::max(max_z, z[static_cast<size_t>(i)]);
      }
    }
    double sum_z = 0.0;
    if (use_coupled) {
      for (int32_t i = 0; i < u_cnt; ++i) {
        if ((keep_mask & (1u << static_cast<uint32_t>(i))) != 0u) {
          sum_z += std::exp((z[static_cast<size_t>(i)] - max_z) * inv_sig);
        }
      }
    }
    const double lse_z = max_z * inv_sig + std::log(std::max(sum_z, 1e-300));
    for (int32_t i = 0; i < u_cnt; ++i) {
      if ((keep_mask & (1u << static_cast<uint32_t>(i))) == 0u) continue;
      const float true_lq = raw_logit_in
          ? static_cast<float>(static_cast<double>(us[static_cast<size_t>(i)]) - lse_1)
          : us[static_cast<size_t>(i)];
      const float edge_lp = use_coupled
          ? static_cast<float>(z[static_cast<size_t>(i)] * inv_sig - lse_z + log_mass)
          : true_lq;
      pool.push_back(PoolCand{
          state->active_cum_score[ps] + edge_lp,
          state->active_cum_log_q[ps] + true_lq,
          ps,
          state->active_node_ids[ps],
          state->active_cand_ids[ps],
          ut[static_cast<size_t>(i)],
      });
    }
  }

  std::sort(pool.begin(), pool.end(), [](const PoolCand& x, const PoolCand& y) {
    if (x.cum_score != y.cum_score) return x.cum_score > y.cum_score;
    if (x.parent_node != y.parent_node) return x.parent_node < y.parent_node;
    return x.tok < y.tok;
  });

  const bool is_final = (a.write_verify_meta & muse_tree::kArExpandWriteVerifySlots) != 0;
  bool triggered_early = false;
  if (a.early_stop_depth >= 0 && a.depth >= a.early_stop_depth &&
      a.early_stop_thresh > 0.0f && a.max_nodes > 16) {
    float max_cum_lq = -1e30f;
    for (const auto& pc : pool) max_cum_lq = std::max(max_cum_lq, pc.cum_log_q);
    if (pool.empty() || std::exp(max_cum_lq) < a.early_stop_thresh) {
      state->early_stopped = 1;
      triggered_early = true;
      if (out_alive) *out_alive = 0;
    }
  }

  int32_t new_n = cur_n;
  if (post_prune) {
    const int32_t want_keep = (a.post_prune_keep > 0) ? a.post_prune_keep : std::max(a.n_expand, 24);
    const int32_t add_cands = std::min({want_keep, kMuseArMaxCands - state->cand_count, static_cast<int32_t>(pool.size())});
    const int32_t cand_base = state->cand_count;
    for (int32_t j = 0; j < add_cands; ++j) {
      const auto& pc = pool[static_cast<size_t>(j)];
      const int32_t cid = cand_base + j;
      state->cand_parent[cid] = pc.parent_cand;
      state->cand_tok[cid] = pc.tok;
      state->cand_depth[cid] = a.depth + 1;
      state->cand_cum_score[cid] = pc.cum_score;
      state->cand_cum_log_q[cid] = pc.cum_log_q;
    }
    state->cand_count = cand_base + add_cands;

    if (!is_final && !triggered_early) {
      const int32_t eff_beam = std::min({a.n_expand, kMuseArMaxWidthPerStream, kMuseMaxTreeNodes - cur_n, add_cands});
      state->active_count = eff_beam;
      for (int32_t j = 0; j < eff_beam; ++j) {
        const auto& pc = pool[static_cast<size_t>(j)];
        const int32_t u = cur_n + j;
        const uint64_t mask = state->node_mask[pc.parent_node] | (1ull << static_cast<uint32_t>(u));
        const int32_t rope_p = a.base_pos + a.depth + 1;
        const int32_t kv_p = a.base_pos + a.kv_pos_bias + u;
        state->node_parent[u] = pc.parent_node;
        state->node_tok[u] = pc.tok;
        state->node_depth[u] = a.depth + 1;
        state->node_mask[u] = mask;
        state->active_node_ids[j] = u;
        state->active_cand_ids[j] = cand_base + j;
        state->active_cum_score[j] = pc.cum_score;
        state->active_cum_log_q[j] = pc.cum_log_q;
        if (out_tail_pos) out_tail_pos[u] = a.base_pos + a.kv_pos_bias + a.depth + 1;
        if (out_next_tokens) out_next_tokens[a.next_row_off + j] = pc.tok;
        if (out_next_rope_pos) out_next_rope_pos[a.next_row_off + j] = rope_p;
        if (out_next_kv_pos) out_next_kv_pos[a.next_row_off + j] = kv_p;
        if (out_next_ancestry) out_next_ancestry[a.next_row_off + j] = mask;
        if (out_next_h_ctx && in_h_draft && a.hidden_dim > 0) {
          std::copy_n(in_h_draft + static_cast<size_t>(a.in_row_off + pc.parent_slot) * static_cast<size_t>(a.hidden_dim),
                      a.hidden_dim,
                      out_next_h_ctx + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(a.hidden_dim));
        }
      }
      pad_inactive_next(eff_beam);
      new_n = cur_n + eff_beam;
      state->n_nodes = new_n;
      for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) state->row_tail_len[r] = new_n;
    } else {
      // EAGLE-2/3 prefix-closed global best-first post-pruning over all accumulated candidates.
      const int32_t c_tot = state->cand_count;
      const int32_t max_keep = (triggered_early && a.max_nodes > 16) ? 16 : a.max_nodes;
      const int32_t target_n = std::min(max_keep, c_tot);
      std::array<int32_t, kMuseArMaxCands> cand_to_final{};
      cand_to_final.fill(-1);
      cand_to_final[0] = 0;
      state->node_parent[0] = -1;
      state->node_tok[0] = a.anchor_tok;
      state->node_depth[0] = 0;
      state->node_mask[0] = 1ull;
      int32_t fn = 1;
      for (; fn < target_n; ++fn) {
        int32_t best = -1;
        for (int32_t ci = 1; ci < c_tot; ++ci) {
          if (cand_to_final[static_cast<size_t>(ci)] >= 0) continue;
          const int32_t pc = state->cand_parent[ci];
          if (pc < 0 || cand_to_final[static_cast<size_t>(pc)] < 0) continue;
          const bool take = (best < 0) ||
              (state->cand_cum_score[ci] > state->cand_cum_score[best]) ||
              (state->cand_cum_score[ci] == state->cand_cum_score[best] &&
               state->cand_depth[ci] < state->cand_depth[best]) ||
              (state->cand_cum_score[ci] == state->cand_cum_score[best] &&
               state->cand_depth[ci] == state->cand_depth[best] &&
               cand_to_final[static_cast<size_t>(pc)] < cand_to_final[static_cast<size_t>(state->cand_parent[best])]) ||
              (state->cand_cum_score[ci] == state->cand_cum_score[best] &&
               state->cand_depth[ci] == state->cand_depth[best] &&
               cand_to_final[static_cast<size_t>(pc)] == cand_to_final[static_cast<size_t>(state->cand_parent[best])] &&
               state->cand_tok[ci] < state->cand_tok[best]);
          if (take) best = ci;
        }
        if (best < 0) break;
        const int32_t pf = cand_to_final[static_cast<size_t>(state->cand_parent[best])];
        cand_to_final[static_cast<size_t>(best)] = fn;
        state->node_parent[fn] = pf;
        state->node_tok[fn] = state->cand_tok[best];
        state->node_depth[fn] = state->cand_depth[best];
        state->node_mask[fn] = state->node_mask[pf] | (1ull << static_cast<uint32_t>(fn));
      }
      new_n = fn;
      state->n_nodes = new_n;
      state->active_count = 0;
      for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) state->row_tail_len[r] = new_n;
      pad_inactive_next(0);
      if (triggered_early && out_early_stop_v16) *out_early_stop_v16 = new_n;
    }
  } else {
    int32_t eff_expand = std::min({a.n_expand, a.max_nodes - cur_n, static_cast<int32_t>(pool.size())});
    if (!is_final) {
      eff_expand = std::min(eff_expand, kMuseArMaxWidthPerStream);
    }
    if (triggered_early) {
      eff_expand = std::min(eff_expand, std::max(0, 16 - cur_n));
    }
    state->active_count = std::min(eff_expand, kMuseArMaxWidthPerStream);
    new_n = triggered_early ? std::min(cur_n + eff_expand, 16) : (cur_n + eff_expand);
    if (triggered_early && out_early_stop_v16) {
      *out_early_stop_v16 = new_n;
    }
    for (int32_t j = 0; j < eff_expand; ++j) {
      const auto& pc = pool[static_cast<size_t>(j)];
      const int32_t u = cur_n + j;
      const uint64_t mask = state->node_mask[pc.parent_node] | (1ull << static_cast<uint32_t>(u));
      const int32_t rope_p = a.base_pos + a.depth + 1;
      const int32_t kv_p = a.base_pos + a.kv_pos_bias + u;
      state->node_parent[u] = pc.parent_node;
      state->node_tok[u] = pc.tok;
      state->node_depth[u] = a.depth + 1;
      state->node_mask[u] = mask;
      if (j < kMuseArMaxWidthPerStream) {
        state->active_node_ids[j] = u;
        state->active_cum_score[j] = pc.cum_score;
        state->active_cum_log_q[j] = pc.cum_log_q;
      }
      if (out_tail_pos) out_tail_pos[u] = a.base_pos + a.kv_pos_bias + a.depth + 1;

      if (out_next_tokens) out_next_tokens[a.next_row_off + j] = pc.tok;
      if (out_next_rope_pos) out_next_rope_pos[a.next_row_off + j] = rope_p;
      if (out_next_kv_pos) out_next_kv_pos[a.next_row_off + j] = kv_p;
      if (out_next_ancestry) out_next_ancestry[a.next_row_off + j] = mask;
      if (out_next_h_ctx && in_h_draft && a.hidden_dim > 0) {
        std::copy_n(in_h_draft + static_cast<size_t>(a.in_row_off + pc.parent_slot) * static_cast<size_t>(a.hidden_dim),
                    a.hidden_dim,
                    out_next_h_ctx + static_cast<size_t>(a.next_row_off + j) * static_cast<size_t>(a.hidden_dim));
      }
    }
    pad_inactive_next(eff_expand);
    state->n_nodes = new_n;
    for (int32_t r = 0; r < kMuseArMaxWidthPerStream; ++r) state->row_tail_len[r] = new_n;
  }

  if (is_final || triggered_early) {
    const int32_t slot_rows = std::max(a.slot_rows, new_n);
    for (int32_t r = 0; r < slot_rows; ++r) {
      const int32_t dst = a.verify_row_off + r;
      const bool live = (r < new_n);
      const int32_t tok = live ? state->node_tok[r] : a.anchor_tok;
      const int32_t lp = live ? (a.base_pos + state->node_depth[r]) : a.base_pos;
      if (out_tok_ids) out_tok_ids[dst] = tok;
      if (out_rope_pos) out_rope_pos[dst] = lp;
      if (out_kv_write_pos) out_kv_write_pos[dst] = a.base_pos + r;
      if (out_ancestry) out_ancestry[dst] = live ? state->node_mask[r] : 1ull;
      if (out_verify_plan && live) {
        out_verify_plan->parent[r] = state->node_parent[r];
        out_verify_plan->token_ids[r] = tok;
        out_verify_plan->logical_pos[r] = lp;
      }
    }
    if (out_verify_plan) out_verify_plan->n_nodes = new_n;
  }
}

}  // namespace kps::keel::solospec_ar
