// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Gemma 4 Audio Encoder (`Gemma4AudioEncoder` + `embed_audio`):
//   - SubsampleConvProjection: 2x 3x3 stride-2 Conv2d (1->128->32) + per-channel LayerNorm +
//     ReLU + masked zeroing in a reusable <= 48 MB arena + input_proj_linear [1024, 1024]
//   - 12 Conformer layers (h=1024, 8 heads, hd=128):
//     * feed_forward1 (residual_weight=0.5, SiLU, ClippableLinear)
//     * chunked local attention (chunk=12, left=13, right=0, context=24) with
//       q_scale, k_scale, softplus(per_dim_scale), relpos [1, 13, 1024], softcap=50.0, -1e9 mask
//     * causal lconv1d (k=5, left_pad=4, GLU + depthwise Conv1d + RMSNorm + SiLU)
//     * feed_forward2 (residual_weight=0.5) + norm_out
//   - output_proj [1536, 1024] + bias [1536], valid-mask stripping, and
//     embed_audio (unscaled RMSNorm -> [1536, 1536])

#pragma once

#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::gemma4 {

struct Gemma4AudioFFNWeights {
  std::vector<float> pre_layer_norm;
  mm_ops::ClippableLinearWeights ffw_layer_1;
  mm_ops::ClippableLinearWeights ffw_layer_2;
  std::vector<float> post_layer_norm;
};

struct Gemma4AudioLayerWeights {
  Gemma4AudioFFNWeights ff1;
  std::vector<float> norm_pre_attn;
  mm_ops::ClippableLinearWeights q_proj;
  mm_ops::ClippableLinearWeights k_proj;
  mm_ops::ClippableLinearWeights v_proj;
  mm_ops::ClippableLinearWeights post;
  MmTensorView relative_k_proj;  // [1024, 1024]
  std::vector<float> per_dim_scale;  // [128]
  std::vector<float> norm_post_attn;

  std::vector<float> lconv_pre_norm;
  mm_ops::ClippableLinearWeights lconv_linear_start;
  std::vector<float> lconv_depthwise_w;  // [1024, 5]
  std::vector<float> lconv_norm;
  mm_ops::ClippableLinearWeights lconv_linear_end;

  Gemma4AudioFFNWeights ff2;
  std::vector<float> norm_out;
};

struct Gemma4AudioWeights {
  Gemma4AudioConfig config{};
  int32_t text_hidden_size{1536};

  std::vector<float> conv0_weight;  // [128, 1, 3, 3] = 1152
  std::vector<float> conv0_norm;    // [128]
  std::vector<float> conv1_weight;  // [32, 128, 3, 3] = 36864
  std::vector<float> conv1_norm;    // [32]
  MmTensorView input_proj_linear;   // [1024, 1024]

  std::vector<Gemma4AudioLayerWeights> layers;
  MmTensorView output_proj_weight;  // [1536, 1024]
  std::vector<float> output_proj_bias;  // [1536]
  MmTensorView embed_audio_proj;    // [1536, 1536]

  [[nodiscard]] bool bind_top_level(const TensorLookupFn& lookup,
                                    const Gemma4AudioConfig& cfg,
                                    int32_t text_dim,
                                    std::string& err) {
    config = cfg;
    text_hidden_size = text_dim;
    const size_t c0 = static_cast<size_t>(cfg.subsampling_conv_channels[0]);
    const size_t c1 = static_cast<size_t>(cfg.subsampling_conv_channels[1]);
    const size_t out_proj_dim = static_cast<size_t>(cfg.output_proj_dims);

    if (!mm_ops::load_f32_vec(
            lookup,
            {"model.audio_tower.subsample_conv_projection.layer0.conv.weight",
             "audio.subsample_conv.layer0.conv.weight"},
            c0 * 9u, conv0_weight, err, "audio.layer0.conv.weight") ||
        !mm_ops::load_f32_vec(
            lookup,
            {"model.audio_tower.subsample_conv_projection.layer0.norm.weight",
             "audio.subsample_conv.layer0.norm.weight"},
            c0, conv0_norm, err, "audio.layer0.norm.weight") ||
        !mm_ops::load_f32_vec(
            lookup,
            {"model.audio_tower.subsample_conv_projection.layer1.conv.weight",
             "audio.subsample_conv.layer1.conv.weight"},
            c1 * c0 * 9u, conv1_weight, err, "audio.layer1.conv.weight") ||
        !mm_ops::load_f32_vec(
            lookup,
            {"model.audio_tower.subsample_conv_projection.layer1.norm.weight",
             "audio.subsample_conv.layer1.norm.weight"},
            c1, conv1_norm, err, "audio.layer1.norm.weight") ||
        !mm_ops::find_first_tensor(
            lookup,
            {"model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
             "audio.subsample_conv.input_proj_linear.weight"},
            input_proj_linear) ||
        !mm_ops::find_first_tensor(
            lookup,
            {"model.audio_tower.output_proj.weight", "audio.output_proj.weight"},
            output_proj_weight) ||
        !mm_ops::load_f32_vec(
            lookup,
            {"model.audio_tower.output_proj.bias", "audio.output_proj.bias"},
            out_proj_dim, output_proj_bias, err, "audio.output_proj.bias") ||
        !mm_ops::find_first_tensor(
            lookup,
            {"model.embed_audio.embedding_projection.weight",
             "embed_audio.embedding_projection.weight",
             "embed_audio.weight"},
            embed_audio_proj)) {
      if (err.empty()) err = "missing Gemma4 audio top-level projection tensor";
      return false;
    }
    return true;
  }

  [[nodiscard]] static bool bind_layer(const TensorLookupFn& lookup,
                                       const Gemma4AudioConfig& cfg,
                                       int32_t i,
                                       Gemma4AudioLayerWeights& L,
                                       std::string& err) {
    const size_t h = static_cast<size_t>(cfg.hidden_size);
    const size_t hd = static_cast<size_t>(cfg.head_dim);
    const std::string hp = "model.audio_tower.layers." + std::to_string(i);
    const std::string gp = "audio.blk." + std::to_string(i);

    auto load_ffn = [&](std::string_view sub, Gemma4AudioFFNWeights& ff) -> bool {
      const std::string hsub = hp + "." + std::string(sub);
      const std::string gsub = gp + "." + std::string(sub);
      return mm_ops::load_f32_vec(lookup, {hsub + ".pre_layer_norm.weight", gsub + ".pre_layer_norm.weight"},
                                  h, ff.pre_layer_norm, err, hsub + ".pre_layer_norm.weight") &&
             mm_ops::load_clippable(lookup, hsub + ".ffw_layer_1", gsub + ".ffw_layer_1",
                                    cfg.use_clipped_linears, ff.ffw_layer_1, err) &&
             mm_ops::load_clippable(lookup, hsub + ".ffw_layer_2", gsub + ".ffw_layer_2",
                                    cfg.use_clipped_linears, ff.ffw_layer_2, err) &&
             mm_ops::load_f32_vec(lookup, {hsub + ".post_layer_norm.weight", gsub + ".post_layer_norm.weight"},
                                  h, ff.post_layer_norm, err, hsub + ".post_layer_norm.weight");
    };

    if (!load_ffn("feed_forward1", L.ff1) ||
        !mm_ops::load_f32_vec(lookup, {hp + ".norm_pre_attn.weight", gp + ".norm_pre_attn.weight"},
                              h, L.norm_pre_attn, err, hp + ".norm_pre_attn.weight") ||
        !mm_ops::load_clippable(lookup, hp + ".self_attn.q_proj", gp + ".self_attn.q_proj",
                                cfg.use_clipped_linears, L.q_proj, err) ||
        !mm_ops::load_clippable(lookup, hp + ".self_attn.k_proj", gp + ".self_attn.k_proj",
                                cfg.use_clipped_linears, L.k_proj, err) ||
        !mm_ops::load_clippable(lookup, hp + ".self_attn.v_proj", gp + ".self_attn.v_proj",
                                cfg.use_clipped_linears, L.v_proj, err) ||
        !mm_ops::load_clippable(lookup, hp + ".self_attn.post", gp + ".self_attn.post",
                                cfg.use_clipped_linears, L.post, err) ||
        !mm_ops::find_first_tensor(lookup, {hp + ".self_attn.relative_k_proj.weight", gp + ".self_attn.relative_k_proj.weight"},
                                   L.relative_k_proj) ||
        !mm_ops::load_f32_vec(lookup, {hp + ".self_attn.per_dim_scale", gp + ".self_attn.per_dim_scale"},
                              hd, L.per_dim_scale, err, hp + ".self_attn.per_dim_scale") ||
        !mm_ops::load_f32_vec(lookup, {hp + ".norm_post_attn.weight", gp + ".norm_post_attn.weight"},
                              h, L.norm_post_attn, err, hp + ".norm_post_attn.weight") ||
        !mm_ops::load_f32_vec(lookup, {hp + ".lconv1d.pre_layer_norm.weight", gp + ".lconv1d.pre_layer_norm.weight"},
                              h, L.lconv_pre_norm, err, hp + ".lconv1d.pre_layer_norm.weight") ||
        !mm_ops::load_clippable(lookup, hp + ".lconv1d.linear_start", gp + ".lconv1d.linear_start",
                                cfg.use_clipped_linears, L.lconv_linear_start, err) ||
        !mm_ops::load_f32_vec(lookup, {hp + ".lconv1d.depthwise_conv1d.weight", gp + ".lconv1d.depthwise_conv1d.weight"},
                              h * static_cast<size_t>(cfg.conv_kernel_size), L.lconv_depthwise_w, err, hp + ".lconv1d.depthwise_conv1d.weight") ||
        !mm_ops::load_f32_vec(lookup, {hp + ".lconv1d.conv_norm.weight", gp + ".lconv1d.conv_norm.weight"},
                              h, L.lconv_norm, err, hp + ".lconv1d.conv_norm.weight") ||
        !mm_ops::load_clippable(lookup, hp + ".lconv1d.linear_end", gp + ".lconv1d.linear_end",
                                cfg.use_clipped_linears, L.lconv_linear_end, err) ||
        !load_ffn("feed_forward2", L.ff2) ||
        !mm_ops::load_f32_vec(lookup, {hp + ".norm_out.weight", gp + ".norm_out.weight"},
                              h, L.norm_out, err, hp + ".norm_out.weight")) {
      if (err.empty()) err = "missing Gemma4 audio layer tensor at layer " + std::to_string(i);
      return false;
    }
    return true;
  }

  [[nodiscard]] static size_t layer_weight_bytes(const Gemma4AudioLayerWeights& L) noexcept {
    size_t bytes = L.ff1.ffw_layer_1.weight.n_bytes + L.ff1.ffw_layer_2.weight.n_bytes +
                   L.q_proj.weight.n_bytes + L.k_proj.weight.n_bytes +
                   L.v_proj.weight.n_bytes + L.post.weight.n_bytes +
                   L.relative_k_proj.n_bytes +
                   L.lconv_linear_start.weight.n_bytes + L.lconv_linear_end.weight.n_bytes +
                   L.ff2.ffw_layer_1.weight.n_bytes + L.ff2.ffw_layer_2.weight.n_bytes;
    bytes += (L.ff1.pre_layer_norm.size() + L.ff1.post_layer_norm.size() +
              L.norm_pre_attn.size() + L.per_dim_scale.size() + L.norm_post_attn.size() +
              L.lconv_pre_norm.size() + L.lconv_depthwise_w.size() + L.lconv_norm.size() +
              L.ff2.pre_layer_norm.size() + L.ff2.post_layer_norm.size() +
              L.norm_out.size()) * sizeof(float);
    return bytes;
  }

  [[nodiscard]] size_t top_level_weight_bytes() const noexcept {
    return input_proj_linear.n_bytes + output_proj_weight.n_bytes + embed_audio_proj.n_bytes +
           (conv0_weight.size() + conv0_norm.size() + conv1_weight.size() +
            conv1_norm.size() + output_proj_bias.size()) * sizeof(float);
  }

  [[nodiscard]] size_t total_weight_bytes() const noexcept {
    size_t total = top_level_weight_bytes();
    for (const auto& L : layers) total += layer_weight_bytes(L);
    return total;
  }

  void release_transient_weights() noexcept {
    input_proj_linear = MmTensorView{};
    output_proj_weight = MmTensorView{};
    embed_audio_proj = MmTensorView{};
    std::vector<float>().swap(conv0_weight);
    std::vector<float>().swap(conv0_norm);
    std::vector<float>().swap(conv1_weight);
    std::vector<float>().swap(conv1_norm);
    std::vector<float>().swap(output_proj_bias);
    std::vector<Gemma4AudioLayerWeights>().swap(layers);
  }

  [[nodiscard]] bool bind(const Gemma4ModelArchive& archive, std::string& err) {
    return bind(make_archive_lookup(archive), archive.arch().audio,
                archive.arch().hidden_size, err);
  }

  [[nodiscard]] bool bind(const TensorLookupFn& lookup,
                          const Gemma4AudioConfig& cfg,
                          int32_t text_dim,
                          std::string& err) {
    if (!bind_top_level(lookup, cfg, text_dim, err)) return false;
    layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
      if (!bind_layer(lookup, cfg, i, layers[static_cast<size_t>(i)], err)) return false;
    }
    return true;
  }
};

struct AudioScratchArena {
  static constexpr size_t kMaxConvArenaBytes = 48u * 1024u * 1024u;

  std::vector<float> conv_arena;  // Reusable <= 48 MB buffer for Conv2d layer0 + layer1
  std::vector<float> hidden;
  std::vector<float> residual;
  std::vector<float> norm_buf;
  std::vector<float> ff_mid;
  std::vector<float> q_buf;
  std::vector<float> k_buf;
  std::vector<float> v_buf;
  std::vector<float> rel_k;
  std::vector<float> attn_out;
  std::vector<float> lconv_glu_in;
  std::vector<float> lconv_glu_out;
  std::vector<float> lconv_dw_out;
  std::vector<float> clamp_buf;
  std::vector<float> out_proj_buf;
  std::vector<float> valid_out_buf;

  [[nodiscard]] size_t conv_arena_bytes() const noexcept {
    return conv_arena.capacity() * sizeof(float);
  }

  void release_scratch() noexcept {
    std::vector<float>().swap(conv_arena);
    std::vector<float>().swap(hidden);
    std::vector<float>().swap(residual);
    std::vector<float>().swap(norm_buf);
    std::vector<float>().swap(ff_mid);
    std::vector<float>().swap(q_buf);
    std::vector<float>().swap(k_buf);
    std::vector<float>().swap(v_buf);
    std::vector<float>().swap(rel_k);
    std::vector<float>().swap(attn_out);
    std::vector<float>().swap(lconv_glu_in);
    std::vector<float>().swap(lconv_glu_out);
    std::vector<float>().swap(lconv_dw_out);
    std::vector<float>().swap(clamp_buf);
    std::vector<float>().swap(out_proj_buf);
    std::vector<float>().swap(valid_out_buf);
  }
};

class Gemma4AudioEncoder {
 public:
  explicit Gemma4AudioEncoder(const Gemma4AudioWeights* weights = nullptr) noexcept
      : weights_(weights) {}

  void set_weights(const Gemma4AudioWeights* weights) noexcept { weights_ = weights; }

  // Encodes preprocessed log-mel features -> [num_valid_soft_tokens, text_hidden_size] post-embed_audio.
  [[nodiscard]] bool encode(const PreprocessedAudio& audio,
                            std::vector<float>& out_embeds,
                            std::string& err,
                            AudioScratchArena* ext_scratch = nullptr) const {
    if (!weights_) {
      err = "Gemma4AudioEncoder: weights not bound";
      return false;
    }
    return encode_impl(
        *weights_,
        [this](int32_t li, Gemma4AudioLayerWeights& /*staged*/, const Gemma4AudioLayerWeights*& out_ptr, std::string& /*e*/) {
          out_ptr = &weights_->layers[static_cast<size_t>(li)];
          return true;
        },
        audio, out_embeds, err, false, ext_scratch);
  }

  // Layer-by-layer staged execution keeping peak transient weight residency <= ~51 MB
  // (plus top-level projections) and freeing Conv2d arena + staged weights immediately after use.
  [[nodiscard]] static bool encode_staged(const Gemma4ModelArchive& archive,
                                          const PreprocessedAudio& audio,
                                          std::vector<float>& out_embeds,
                                          std::string& err,
                                          size_t* out_peak_weight_bytes = nullptr,
                                          AudioScratchArena* ext_scratch = nullptr,
                                          const std::function<bool()>& cancelled = {}) {
    return encode_staged(make_archive_lookup(archive), archive.arch().audio,
                         archive.arch().hidden_size, audio, out_embeds, err,
                         out_peak_weight_bytes, ext_scratch, cancelled);
  }

  [[nodiscard]] static bool encode_staged(const TensorLookupFn& lookup,
                                          const Gemma4AudioConfig& cfg,
                                          int32_t text_dim,
                                          const PreprocessedAudio& audio,
                                          std::vector<float>& out_embeds,
                                          std::string& err,
                                          size_t* out_peak_weight_bytes = nullptr,
                                          AudioScratchArena* ext_scratch = nullptr,
                                          const std::function<bool()>& cancelled = {}) {
    Gemma4AudioWeights top_w;
    if (!top_w.bind_top_level(lookup, cfg, text_dim, err)) return false;
    AudioScratchArena local_scratch;
    AudioScratchArena* S_ptr = ext_scratch ? ext_scratch : &local_scratch;
    size_t peak_bytes = top_w.top_level_weight_bytes();
    const bool ok = encode_impl(
        top_w,
        [&](int32_t li, Gemma4AudioLayerWeights& staged, const Gemma4AudioLayerWeights*& out_ptr, std::string& e) {
          if (cancelled && cancelled()) {
            e = "cancelled while its media was read";
            return false;
          }
          staged = Gemma4AudioLayerWeights{};
          if (!Gemma4AudioWeights::bind_layer(lookup, cfg, li, staged, e)) return false;
          peak_bytes = std::max(peak_bytes, top_w.top_level_weight_bytes() +
                                            Gemma4AudioWeights::layer_weight_bytes(staged));
          out_ptr = &staged;
          return true;
        },
        audio, out_embeds, err, true, S_ptr);
    top_w.release_transient_weights();
    S_ptr->release_scratch();
    if (out_peak_weight_bytes) *out_peak_weight_bytes = peak_bytes;
    return ok;
  }

 private:
  template <typename LayerFetchFn>
  [[nodiscard]] static bool encode_impl(const Gemma4AudioWeights& top_w,
                                        LayerFetchFn&& fetch_layer,
                                        const PreprocessedAudio& audio,
                                        std::vector<float>& out_embeds,
                                        std::string& err,
                                        bool release_conv_after_proj,
                                        AudioScratchArena* ext_scratch) {
    const auto& cfg = top_w.config;
    const uint32_t t_mel = audio.num_frames;
    const uint32_t n_mels = static_cast<uint32_t>(cfg.mel_bins);
    if (t_mel == 0 || t_mel > static_cast<uint32_t>(cfg.max_audio_frames) ||
        audio.mel_features.size() != static_cast<size_t>(t_mel) * n_mels ||
        audio.feature_mask.size() != t_mel) {
      err = "Gemma4AudioEncoder: invalid PreprocessedAudio bounds or shape";
      return false;
    }

    const uint32_t c0 = static_cast<uint32_t>(cfg.subsampling_conv_channels[0]);
    const uint32_t c1 = static_cast<uint32_t>(cfg.subsampling_conv_channels[1]);
    const uint32_t h = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t nh = static_cast<uint32_t>(cfg.num_attention_heads);
    const uint32_t hd = static_cast<uint32_t>(cfg.head_dim);
    const uint32_t ffn = h * 4u;
    if (nh * hd != h || (n_mels % 4u) != 0u || (n_mels / 4u) * c1 != h) {
      err = "Gemma4AudioEncoder: invalid audio channel/head geometry";
      return false;
    }

    AudioScratchArena local_scratch;
    AudioScratchArena& S = ext_scratch ? *ext_scratch : local_scratch;

    // 1. SubsampleConvProjection in reusable <= 48 MB arena.
    const uint32_t t1 = (t_mel + 1u) / 2u;
    const uint32_t f1 = (n_mels + 1u) / 2u;  // 64
    const uint32_t t2 = (t1 + 1u) / 2u;
    const uint32_t f2 = (f1 + 1u) / 2u;      // 32

    const size_t sz_in0 = static_cast<size_t>(t_mel) * n_mels;
    const size_t sz_out0 = static_cast<size_t>(c0) * t1 * f1;
    const size_t sz_out1 = static_cast<size_t>(c1) * t2 * f2;
    const size_t arena_floats = std::max(sz_in0 + sz_out0, sz_out0 + sz_out1);
    if (arena_floats * sizeof(float) > AudioScratchArena::kMaxConvArenaBytes) {
      err = "Gemma4AudioEncoder: Conv2d arena exceeds 48 MB limit";
      return false;
    }
    S.conv_arena.resize(arena_floats);

    // Layer 0: [1, t_mel, 128] with mask zeroing -> Conv2d(k=3,s=2,p=1) -> LayerNorm(128) -> ReLU.
    float* l0_in = S.conv_arena.data();
    float* l0_out = S.conv_arena.data() + sz_in0;
    for (uint32_t t = 0; t < t_mel; ++t) {
      const float m = audio.feature_mask[t] ? 1.0f : 0.0f;
      const float* src = audio.mel_features.data() + static_cast<size_t>(t) * n_mels;
      float* dst = l0_in + static_cast<size_t>(t) * n_mels;
      for (uint32_t f = 0; f < n_mels; ++f) dst[f] = src[f] * m;
    }

    for (uint32_t oc = 0; oc < c0; ++oc) {
      const float* w = top_w.conv0_weight.data() + static_cast<size_t>(oc) * 9u;
      for (uint32_t ty = 0; ty < t1; ++ty) {
        const int sy_base = static_cast<int>(ty * 2u) - 1;
        for (uint32_t fx = 0; fx < f1; ++fx) {
          const int sx_base = static_cast<int>(fx * 2u) - 1;
          float acc = 0.0f;
          for (int ky = 0; ky < 3; ++ky) {
            const int sy = sy_base + ky;
            if (sy < 0 || sy >= static_cast<int>(t_mel)) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int sx = sx_base + kx;
              if (sx < 0 || sx >= static_cast<int>(n_mels)) continue;
              acc += l0_in[static_cast<size_t>(sy) * n_mels + static_cast<size_t>(sx)] *
                     w[ky * 3 + kx];
            }
          }
          l0_out[(static_cast<size_t>(oc) * t1 + ty) * f1 + fx] = acc;
        }
      }
    }

    auto apply_channel_layernorm_relu = [&](float* buf, uint32_t C, uint32_t T, uint32_t F,
                                            const float* gamma) {
      const size_t tf = static_cast<size_t>(T) * F;
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t f = 0; f < F; ++f) {
          const size_t spatial = static_cast<size_t>(t) * F + f;
          double sum = 0.0;
          for (uint32_t c = 0; c < C; ++c) sum += buf[static_cast<size_t>(c) * tf + spatial];
          const double mean = sum / static_cast<double>(C);
          double var = 0.0;
          for (uint32_t c = 0; c < C; ++c) {
            const double d = buf[static_cast<size_t>(c) * tf + spatial] - mean;
            var += d * d;
          }
          const float inv_std = static_cast<float>(
              1.0 / std::sqrt(var / static_cast<double>(C) + static_cast<double>(cfg.rms_norm_eps)));
          for (uint32_t c = 0; c < C; ++c) {
            const float norm_v = static_cast<float>((buf[static_cast<size_t>(c) * tf + spatial] - mean) * inv_std) *
                                 gamma[c];
            buf[static_cast<size_t>(c) * tf + spatial] = (norm_v > 0.0f) ? norm_v : 0.0f;
          }
        }
      }
    };

    apply_channel_layernorm_relu(l0_out, c0, t1, f1, top_w.conv0_norm.data());

    std::vector<uint8_t> mask1(t1, 0u);
    for (uint32_t t = 0; t < t1; ++t) mask1[t] = audio.feature_mask[t * 2u];

    // Move layer0 output to base of arena so layer1 output sits right after it (<= 25 MB).
    if (l0_out != S.conv_arena.data()) {
      std::memmove(S.conv_arena.data(), l0_out, sz_out0 * sizeof(float));
    }
    float* l1_in = S.conv_arena.data();
    float* l1_out = S.conv_arena.data() + sz_out0;
    for (uint32_t ic = 0; ic < c0; ++ic) {
      for (uint32_t t = 0; t < t1; ++t) {
        if (!mask1[t]) {
          std::fill_n(l1_in + (static_cast<size_t>(ic) * t1 + t) * f1, f1, 0.0f);
        }
      }
    }

    for (uint32_t oc = 0; oc < c1; ++oc) {
      const float* w_oc = top_w.conv1_weight.data() + static_cast<size_t>(oc) * c0 * 9u;
      for (uint32_t ty = 0; ty < t2; ++ty) {
        const int sy_base = static_cast<int>(ty * 2u) - 1;
        for (uint32_t fx = 0; fx < f2; ++fx) {
          const int sx_base = static_cast<int>(fx * 2u) - 1;
          float acc = 0.0f;
          for (uint32_t ic = 0; ic < c0; ++ic) {
            const float* in_ic = l1_in + static_cast<size_t>(ic) * t1 * f1;
            const float* w = w_oc + static_cast<size_t>(ic) * 9u;
            for (int ky = 0; ky < 3; ++ky) {
              const int sy = sy_base + ky;
              if (sy < 0 || sy >= static_cast<int>(t1)) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int sx = sx_base + kx;
                if (sx < 0 || sx >= static_cast<int>(f1)) continue;
                acc += in_ic[static_cast<size_t>(sy) * f1 + static_cast<size_t>(sx)] *
                       w[ky * 3 + kx];
              }
            }
          }
          l1_out[(static_cast<size_t>(oc) * t2 + ty) * f2 + fx] = acc;
        }
      }
    }
    apply_channel_layernorm_relu(l1_out, c1, t2, f2, top_w.conv1_norm.data());

    std::vector<uint8_t> mask2(t2, 0u);
    uint32_t valid_tokens = 0u;
    for (uint32_t t = 0; t < t2; ++t) {
      mask2[t] = mask1[t * 2u];
      if (mask2[t]) ++valid_tokens;
    }

    // Permute [C=32, T2, F=32] -> [T2, F=32, C=32] -> input_proj_linear [1024, 1024].
    S.norm_buf.resize(static_cast<size_t>(t2) * h);
    for (uint32_t t = 0; t < t2; ++t) {
      float* dst_t = S.norm_buf.data() + static_cast<size_t>(t) * h;
      for (uint32_t f = 0; f < f2; ++f) {
        for (uint32_t c = 0; c < c1; ++c) {
          dst_t[f * c1 + c] = l1_out[(static_cast<size_t>(c) * t2 + t) * f2 + f];
        }
      }
    }
    S.hidden.resize(static_cast<size_t>(t2) * h);
    mm_ops::linear_f32(top_w.input_proj_linear, S.norm_buf.data(), t2, h, h, S.hidden.data());
    if (release_conv_after_proj) {
      std::vector<float>().swap(S.conv_arena);
    }

    // 2. RelPositionalEncoding [pos_len = context_size/2 + 1 = 13, 1024].
    const uint32_t chunk_sz = static_cast<uint32_t>(cfg.attention_chunk_size);
    const uint32_t left_ctx = static_cast<uint32_t>(cfg.attention_context_left);
    const uint32_t past_horizon = left_ctx - 1u;
    const uint32_t future_horizon = static_cast<uint32_t>(cfg.attention_context_right);
    const uint32_t ctx_sz = chunk_sz + past_horizon + future_horizon;
    const uint32_t pos_len = ctx_sz / 2u + 1u;  // 13
    const uint32_t n_ts = h / 2u;               // 512

    std::vector<float> pos_embed(static_cast<size_t>(pos_len) * h);
    const double log_inc = std::log(10000.0) / static_cast<double>(std::max<uint32_t>(1u, n_ts - 1u));
    for (uint32_t p = 0; p < pos_len; ++p) {
      const double pos_id = static_cast<double>(static_cast<int32_t>(ctx_sz / 2u) - static_cast<int32_t>(p));
      float* dst = pos_embed.data() + static_cast<size_t>(p) * h;
      for (uint32_t i = 0; i < n_ts; ++i) {
        const double inv_ts = std::exp(static_cast<double>(i) * -log_inc);
        const double ang = pos_id * inv_ts;
        dst[i] = static_cast<float>(std::sin(ang));
        dst[n_ts + i] = static_cast<float>(std::cos(ang));
      }
    }

    // 3. 12 Conformer Layers.
    const float q_scale = (1.0f / std::sqrt(static_cast<float>(hd))) / std::log(2.0f);
    const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);
    const float softcap = cfg.attention_logit_cap;
    const uint32_t k_conv = static_cast<uint32_t>(cfg.conv_kernel_size);
    const uint32_t left_pad = k_conv - 1u;

    S.residual.resize(static_cast<size_t>(t2) * h);
    S.ff_mid.resize(static_cast<size_t>(t2) * ffn);
    S.q_buf.resize(static_cast<size_t>(t2) * h);
    S.k_buf.resize(static_cast<size_t>(t2) * h);
    S.v_buf.resize(static_cast<size_t>(t2) * h);
    S.rel_k.resize(static_cast<size_t>(pos_len) * h);
    S.attn_out.resize(static_cast<size_t>(t2) * h);
    S.lconv_glu_in.resize(static_cast<size_t>(t2) * h * 2u);
    S.lconv_glu_out.resize(static_cast<size_t>(t2) * h);
    S.lconv_dw_out.resize(static_cast<size_t>(t2) * h);

    auto run_ffn = [&](const Gemma4AudioFFNWeights& ff) {
      std::copy(S.hidden.begin(), S.hidden.end(), S.residual.begin());
      mm_ops::rms_norm_f32(S.hidden.data(), t2, h, cfg.rms_norm_eps,
                           ff.pre_layer_norm.data(), S.norm_buf.data());
      ff.ffw_layer_1.forward(S.norm_buf.data(), t2, h, ffn, S.ff_mid.data(),
                             S.clamp_buf, cfg.use_clipped_linears);
      for (size_t i = 0; i < static_cast<size_t>(t2) * ffn; ++i) {
        S.ff_mid[i] = mm_ops::silu_f32(S.ff_mid[i]);
      }
      ff.ffw_layer_2.forward(S.ff_mid.data(), t2, ffn, h, S.norm_buf.data(),
                             S.clamp_buf, cfg.use_clipped_linears);
      mm_ops::rms_norm_f32(S.norm_buf.data(), t2, h, cfg.rms_norm_eps,
                           ff.post_layer_norm.data(), S.norm_buf.data());
      for (size_t i = 0; i < static_cast<size_t>(t2) * h; ++i) {
        S.hidden[i] = S.residual[i] + cfg.residual_weight * S.norm_buf[i];
      }
    };

    std::vector<float> q_dim_scale(hd);
    std::vector<float> attn_logits(ctx_sz);

    Gemma4AudioLayerWeights staged_layer;
    for (int32_t li = 0; li < cfg.num_hidden_layers; ++li) {
      const Gemma4AudioLayerWeights* L_ptr = nullptr;
      if (!fetch_layer(li, staged_layer, L_ptr, err) || !L_ptr) return false;
      const auto& L = *L_ptr;

      // FeedForward 1 (0.5 residual).
      run_ffn(L.ff1);

      // Chunked Local Attention.
      std::copy(S.hidden.begin(), S.hidden.end(), S.residual.begin());
      mm_ops::rms_norm_f32(S.hidden.data(), t2, h, cfg.rms_norm_eps,
                           L.norm_pre_attn.data(), S.norm_buf.data());

      L.q_proj.forward(S.norm_buf.data(), t2, h, h, S.q_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      L.k_proj.forward(S.norm_buf.data(), t2, h, h, S.k_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      L.v_proj.forward(S.norm_buf.data(), t2, h, h, S.v_buf.data(), S.clamp_buf, cfg.use_clipped_linears);

      for (uint32_t d = 0; d < hd; ++d) {
        const float z = L.per_dim_scale[d];
        const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
        q_dim_scale[d] = q_scale * sp;
      }
      for (uint32_t t = 0; t < t2; ++t) {
        for (uint32_t head = 0; head < nh; ++head) {
          float* qv = S.q_buf.data() + (static_cast<size_t>(t) * nh + head) * hd;
          float* kv = S.k_buf.data() + (static_cast<size_t>(t) * nh + head) * hd;
          for (uint32_t d = 0; d < hd; ++d) {
            qv[d] *= q_dim_scale[d];
            kv[d] *= k_scale;
          }
        }
      }

      mm_ops::linear_f32(L.relative_k_proj, pos_embed.data(), pos_len, h, h, S.rel_k.data());

      std::fill(S.attn_out.begin(), S.attn_out.end(), 0.0f);
      const uint32_t num_blocks = (t2 + chunk_sz - 1u) / chunk_sz;
      for (uint32_t b = 0; b < num_blocks; ++b) {
        const int32_t block_q_base = static_cast<int32_t>(b * chunk_sz);
        const int32_t block_k_base = block_q_base - static_cast<int32_t>(past_horizon);
        for (uint32_t ql = 0; ql < chunk_sz; ++ql) {
          const int32_t t_q = block_q_base + static_cast<int32_t>(ql);
          if (t_q >= static_cast<int32_t>(t2)) break;
          for (uint32_t head = 0; head < nh; ++head) {
            const float* qv = S.q_buf.data() + (static_cast<size_t>(t_q) * nh + head) * hd;
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t c_idx = 0; c_idx < ctx_sz; ++c_idx) {
              const int32_t t_k = block_k_base + static_cast<int32_t>(c_idx);
              const int32_t dist = t_q - t_k;
              const bool in_bounds = (t_k >= 0 && t_k < static_cast<int32_t>(t2));
              const bool in_window = (dist >= 0 && dist <= static_cast<int32_t>(past_horizon));
              const bool mask_ok = in_bounds && in_window &&
                                   (mask2[static_cast<size_t>(t_q)] != 0u) &&
                                   (mask2[static_cast<size_t>(t_k)] != 0u);
              if (!mask_ok) {
                attn_logits[c_idx] = cfg.attention_invalid_logits_value;
                if (attn_logits[c_idx] > max_l) max_l = attn_logits[c_idx];
                continue;
              }
              const float* kv = S.k_buf.data() + (static_cast<size_t>(t_k) * nh + head) * hd;
              float ac = 0.0f;
              for (uint32_t d = 0; d < hd; ++d) ac += qv[d] * kv[d];

              float bd = 0.0f;
              const int32_t rel_idx = static_cast<int32_t>(c_idx) - static_cast<int32_t>(ql);
              if (rel_idx >= 0 && rel_idx < static_cast<int32_t>(pos_len)) {
                const float* rk = S.rel_k.data() +
                                  (static_cast<size_t>(rel_idx) * nh + head) * hd;
                for (uint32_t d = 0; d < hd; ++d) bd += qv[d] * rk[d];
              }
              const float raw = ac + bd;
              const float capped = softcap * std::tanh(raw / softcap);
              attn_logits[c_idx] = capped;
              if (capped > max_l) max_l = capped;
            }

            float sum_exp = 0.0f;
            for (uint32_t c_idx = 0; c_idx < ctx_sz; ++c_idx) {
              const float e = std::exp(attn_logits[c_idx] - max_l);
              attn_logits[c_idx] = e;
              sum_exp += e;
            }
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            float* out_h = S.attn_out.data() + (static_cast<size_t>(t_q) * nh + head) * hd;
            for (uint32_t c_idx = 0; c_idx < ctx_sz; ++c_idx) {
              const int32_t t_k = block_k_base + static_cast<int32_t>(c_idx);
              if (t_k < 0 || t_k >= static_cast<int32_t>(t2)) continue;
              const float w = attn_logits[c_idx] * inv_sum;
              const float* vv = S.v_buf.data() + (static_cast<size_t>(t_k) * nh + head) * hd;
              for (uint32_t d = 0; d < hd; ++d) out_h[d] += w * vv[d];
            }
          }
        }
      }

      L.post.forward(S.attn_out.data(), t2, h, h, S.norm_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      mm_ops::rms_norm_f32(S.norm_buf.data(), t2, h, cfg.rms_norm_eps,
                           L.norm_post_attn.data(), S.norm_buf.data());
      for (size_t i = 0; i < static_cast<size_t>(t2) * h; ++i) {
        S.hidden[i] = S.residual[i] + S.norm_buf[i];
      }

      // Causal LightConv1d.
      std::copy(S.hidden.begin(), S.hidden.end(), S.residual.begin());
      mm_ops::rms_norm_f32(S.hidden.data(), t2, h, cfg.rms_norm_eps,
                           L.lconv_pre_norm.data(), S.norm_buf.data());
      L.lconv_linear_start.forward(S.norm_buf.data(), t2, h, h * 2u,
                                   S.lconv_glu_in.data(), S.clamp_buf, cfg.use_clipped_linears);
      for (uint32_t t = 0; t < t2; ++t) {
        const float* a = S.lconv_glu_in.data() + static_cast<size_t>(t) * (h * 2u);
        const float* b = a + h;
        float* g = S.lconv_glu_out.data() + static_cast<size_t>(t) * h;
        for (uint32_t c = 0; c < h; ++c) {
          g[c] = a[c] / (1.0f + std::exp(-b[c]));
        }
      }
      for (uint32_t t = 0; t < t2; ++t) {
        float* dst = S.lconv_dw_out.data() + static_cast<size_t>(t) * h;
        for (uint32_t c = 0; c < h; ++c) {
          const float* wc = L.lconv_depthwise_w.data() + static_cast<size_t>(c) * k_conv;
          float acc = 0.0f;
          for (uint32_t j = 0; j < k_conv; ++j) {
            const int32_t src_t = static_cast<int32_t>(t) + static_cast<int32_t>(j) -
                                  static_cast<int32_t>(left_pad);
            if (src_t >= 0) {
              acc += S.lconv_glu_out[static_cast<size_t>(src_t) * h + c] * wc[j];
            }
          }
          dst[c] = acc;
        }
      }
      mm_ops::rms_norm_f32(S.lconv_dw_out.data(), t2, h, cfg.rms_norm_eps,
                           L.lconv_norm.data(), S.lconv_dw_out.data());
      for (size_t i = 0; i < static_cast<size_t>(t2) * h; ++i) {
        S.lconv_dw_out[i] = mm_ops::silu_f32(S.lconv_dw_out[i]);
      }
      L.lconv_linear_end.forward(S.lconv_dw_out.data(), t2, h, h,
                                 S.norm_buf.data(), S.clamp_buf, cfg.use_clipped_linears);
      for (size_t i = 0; i < static_cast<size_t>(t2) * h; ++i) {
        S.hidden[i] = S.residual[i] + S.norm_buf[i];
      }

      // FeedForward 2 (0.5 residual) + norm_out.
      run_ffn(L.ff2);
      mm_ops::rms_norm_f32(S.hidden.data(), t2, h, cfg.rms_norm_eps,
                           L.norm_out.data(), S.hidden.data());
    }

    // 4. output_proj [1536, 1024] + bias [1536], strip padding tokens, embed_audio.
    const uint32_t out_proj_dim = static_cast<uint32_t>(cfg.output_proj_dims);
    S.out_proj_buf.resize(static_cast<size_t>(t2) * out_proj_dim);
    mm_ops::linear_f32(top_w.output_proj_weight, S.hidden.data(), t2, h, out_proj_dim,
                       S.out_proj_buf.data(), top_w.output_proj_bias.data());

    S.valid_out_buf.resize(static_cast<size_t>(valid_tokens) * out_proj_dim);
    uint32_t dst_tok = 0u;
    for (uint32_t t = 0; t < t2; ++t) {
      if (!mask2[t]) continue;
      std::memcpy(S.valid_out_buf.data() + static_cast<size_t>(dst_tok) * out_proj_dim,
                  S.out_proj_buf.data() + static_cast<size_t>(t) * out_proj_dim,
                  static_cast<size_t>(out_proj_dim) * sizeof(float));
      ++dst_tok;
    }

    // embed_audio: unscaled RMSNorm(eps=1e-6) -> embedding_projection [text_hidden_size, 1536].
    const uint32_t text_dim = static_cast<uint32_t>(top_w.text_hidden_size);
    mm_ops::rms_norm_f32(S.valid_out_buf.data(), valid_tokens, out_proj_dim,
                         cfg.rms_norm_eps, nullptr, S.valid_out_buf.data());
    out_embeds.resize(static_cast<size_t>(valid_tokens) * text_dim);
    mm_ops::linear_f32(top_w.embed_audio_proj, S.valid_out_buf.data(),
                       valid_tokens, out_proj_dim, text_dim, out_embeds.data());
    return true;
  }

  const Gemma4AudioWeights* weights_{nullptr};
};

}  // namespace kps::keel::gemma4
