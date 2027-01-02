// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Dory 2.0 Multimodal Encoder Orchestrator:
//   - --vision-backend <auto|pixtral|gemma4> (auto = Pixtral when loaded, else Gemma-4)
//   - Pixtral Vision Tower (30L ViT, H=2048, native 3072 output):
//       * Catalyst-AQL gfx1151 GPU acceleration via Dory2AqlEngine aux AQL surface
//       * Clean-room CPU BF16/F32 fallback (encode_pixtral_cpu) for --device cpu / tests
//   - Gemma-4 Vision & Audio Staged Encoders (H=1536 -> Dory2MmProjector H=3072):
//       * Calls advise_dontneed_all() (MADV_DONTNEED) after every staged encode
//   - AST Audio-Event Tagger sidecar + gemma4_media_ingest.hpp (Image, Audio, Video, PDF)
//   - Routes all extracted PDF text & AST audio tags through sanitize_dory2_untrusted_text()
//   - Integrates Dory2MediaEmbeddingLruCache bound to
//     (preproc_params_sha256, vision_backend_id, encoder_weights_sha256, projector_sha256, rms_bits)

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/dory2_aql_engine.hpp"
#include "kps/keel/dory2_mm_cache.hpp"
#include "kps/keel/dory2_mm_projector.hpp"
#include "kps/keel/gemma4_audio.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"
#include "kps/keel/muse_glimmer_loader.hpp"
#include "kps/keel/pixtral_vision_config.hpp"
#include "kps/keel/pixtral_vision_engine.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

enum class Dory2VisionBackend : uint8_t {
  Auto = 0,
  Pixtral = 1,
  Gemma4 = 2,
};

[[nodiscard]] inline bool parse_dory2_vision_backend(
    std::string_view s, Dory2VisionBackend& out) noexcept {
  if (s == "auto") { out = Dory2VisionBackend::Auto; return true; }
  if (s == "pixtral") { out = Dory2VisionBackend::Pixtral; return true; }
  if (s == "gemma4") { out = Dory2VisionBackend::Gemma4; return true; }
  return false;
}

[[nodiscard]] inline std::string_view dory2_vision_backend_name(
    Dory2VisionBackend b) noexcept {
  switch (b) {
    case Dory2VisionBackend::Auto: return "auto";
    case Dory2VisionBackend::Pixtral: return "pixtral";
    case Dory2VisionBackend::Gemma4: return "gemma4";
  }
  return "none";
}

struct Dory2MmEncoderConfig {
  Dory2VisionBackend vision_backend{Dory2VisionBackend::Auto};
  std::string pixtral_vision_path;
  std::string gemma4_model_dir;
  std::string mm_projector_path;
  float mm_embed_rms{0.0f};
  bool mm_embed_rms_explicit{false};
  int32_t pixtral_max_image_tokens{1024};
  bool audio_event_sidecar{false};
  std::string audio_event_model_dir;
  size_t media_lru_max_bytes{128u * 1024u * 1024u};
  size_t media_lru_max_entries{128u};
};

// ---------------------------------------------------------------------------
// Clean-Room CPU BF16/F32 Pixtral Vision Encoder (`encode_pixtral_cpu`)
// ---------------------------------------------------------------------------

inline void advise_gemma4_archive_dontneed(const gemma4::Gemma4ModelArchive& arch) noexcept {
  const long psz_l = ::sysconf(_SC_PAGESIZE);
  if (psz_l <= 0) return;
  const uintptr_t psz = static_cast<uintptr_t>(psz_l);
  for (const auto& tv : arch.tensors()) {
    if (!tv.data || tv.n_bytes < psz) continue;
    const uintptr_t start = reinterpret_cast<uintptr_t>(tv.data);
    const uintptr_t end = start + tv.n_bytes;
    const uintptr_t aligned_start = (start + psz - 1u) & ~(psz - 1u);
    const uintptr_t aligned_end = end & ~(psz - 1u);
    if (aligned_end > aligned_start) {
      ::madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, MADV_DONTNEED);
    }
  }
}

[[nodiscard]] inline bool decode_payload_to_image_buffer(
    const gemma4::MediaInputPayload& in,
    gemma4::ImageBuffer& out_img,
    std::array<uint8_t, 32>& out_content_sha256,
    int& http_status,
    std::string& err) {
  if (in.bytes.empty()) {
    http_status = 400;
    err = "empty image payload";
    return false;
  }
  const std::string fmt = gemma4::detail::ascii_lower(in.format);
  if (fmt == "rgb24") {
    if (!gemma4::decode_rgb24(in.width, in.height, in.bytes, out_img, http_status, err)) {
      return false;
    }
  } else if (fmt == "rgbf32") {
    if (!gemma4::decode_rgbf32(in.width, in.height, in.bytes, out_img, http_status, err)) {
      return false;
    }
  } else if (fmt == "png" || fmt == "auto" || fmt.empty()) {
    if (!gemma4::decode_png_rgb(in.bytes, out_img, http_status, err)) {
      return false;
    }
  } else {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }
  gemma4::Sha256Hasher h;
  h.update(in.bytes);
  if (fmt == "rgb24" || fmt == "rgbf32") {
    h.update_u32_le(in.width);
    h.update_u32_le(in.height);
    h.update_str(fmt);
  }
  out_content_sha256 = h.finalize();
  return true;
}

[[nodiscard]] inline gemma4::TensorLookupFn make_muse_archive_lookup(
    const MuseSafetensorsArchive& archive) {
  return [&archive](std::string_view name, gemma4::MmTensorView& out) -> bool {
    const MuseTensorView* tv = archive.find(name);
    if (!tv || !tv->valid()) return false;
    VellumQuantFormat fmt = VellumQuantFormat::BF16;
    switch (tv->dtype) {
      case MuseTensorDtype::BF16: fmt = VellumQuantFormat::BF16; break;
      case MuseTensorDtype::F16: fmt = VellumQuantFormat::F16; break;
      case MuseTensorDtype::F32: fmt = VellumQuantFormat::F32; break;
      default: return false;
    }
    out.data = tv->data;
    out.n_bytes = tv->n_bytes;
    out.format = fmt;
    out.ndim = static_cast<uint32_t>(std::min<size_t>(4u, tv->shape.size()));
    out.dims = {1, 1, 1, 1};
    for (uint32_t d = 0; d < out.ndim; ++d) {
      out.dims[d] = static_cast<uint64_t>(tv->shape[d]);
    }
    return true;
  };
}

[[nodiscard]] inline bool encode_pixtral_cpu(
    const gemma4::TensorLookupFn& lookup,
    const pixtral_vision::PixtralVisionConfig& cfg,
    const pixtral_vision::PreprocessedPixtralImage& img,
    std::vector<float>& out_embeds_3072,
    std::string& err) {
  const int32_t S = img.num_patches;
  const int32_t N = img.num_merged_tokens;
  const int32_t D = cfg.hidden_size;
  const int32_t F = cfg.intermediate_size;
  const int32_t H = cfg.num_heads;
  const int32_t hd = cfg.head_dim;
  const int32_t TD = cfg.text_hidden_size;
  const int32_t pdim = cfg.patch_dim();

  if (S <= 0 || N <= 0 || img.pixel_values_bf16.size() != static_cast<size_t>(S) * pdim) {
    err = "encode_pixtral_cpu: invalid PreprocessedPixtralImage shape";
    return false;
  }
  if (H * hd != D || (hd % 2) != 0) {
    err = "encode_pixtral_cpu: invalid head geometry";
    return false;
  }

  auto req_mat = [&](std::string_view name, gemma4::MmTensorView& tv) -> bool {
    if (!lookup(name, tv) || !tv.valid()) {
      err = "encode_pixtral_cpu: missing tensor " + std::string(name);
      return false;
    }
    return true;
  };
  auto req_vec = [&](std::string_view name, size_t len, std::vector<float>& dst) -> bool {
    return gemma4::mm_ops::load_f32_vec(lookup, {std::string(name)}, len, dst, err, name);
  };

  gemma4::MmTensorView patch_conv_w, merging_w, adapter_w_in, adapter_w_out;
  std::vector<float> ln_pre_w, pre_mm_norm_w;
  if (!req_mat("vision_encoder.patch_conv.weight", patch_conv_w) ||
      !req_vec("vision_encoder.ln_pre.weight", static_cast<size_t>(D), ln_pre_w) ||
      !req_vec("pre_mm_projector_norm.weight", static_cast<size_t>(D), pre_mm_norm_w) ||
      !req_mat("patch_merger.merging_layer.weight", merging_w) ||
      !req_mat("vision_language_adapter.w_in.weight", adapter_w_in) ||
      !req_mat("vision_language_adapter.w_out.weight", adapter_w_out)) {
    return false;
  }

  // 1. patch_conv(pixel_values_bf16 -> f32) -> ln_pre
  std::vector<float> pix_f32(img.pixel_values_bf16.size());
  for (size_t i = 0; i < img.pixel_values_bf16.size(); ++i) {
    pix_f32[i] = quant::bf16_to_f32(img.pixel_values_bf16[i]);
  }
  std::vector<float> hidden(static_cast<size_t>(S) * D);
  gemma4::mm_ops::linear_f32(patch_conv_w, pix_f32.data(), S, pdim, D, hidden.data());
  gemma4::mm_ops::rms_norm_f32(hidden.data(), S, D, cfg.norm_eps, ln_pre_w.data(), hidden.data());

  // 2. 2D Axial RoPE tables [S, hd/2]
  std::vector<float> rope_cos, rope_sin;
  pixtral_vision::build_pixtral_rope_tables(img.grid_h, img.grid_w, cfg, rope_cos, rope_sin);
  const int32_t half_hd = hd / 2;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> norm_buf(static_cast<size_t>(S) * D);
  std::vector<float> q_buf(static_cast<size_t>(S) * D);
  std::vector<float> k_buf(static_cast<size_t>(S) * D);
  std::vector<float> v_buf(static_cast<size_t>(S) * D);
  std::vector<float> attn_out(static_cast<size_t>(S) * D);
  std::vector<float> proj_out(static_cast<size_t>(S) * D);
  std::vector<float> gate_buf(static_cast<size_t>(S) * F);
  std::vector<float> up_buf(static_cast<size_t>(S) * F);
  std::vector<float> act_buf(static_cast<size_t>(S) * F);
  std::vector<float> attn_norm_w, ffn_norm_w;
  std::vector<float> scores(static_cast<size_t>(S));

  // 3. Transformer layers
  for (int32_t l = 0; l < cfg.num_layers; ++l) {
    const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
    gemma4::MmTensorView wq, wk, wv, wo, w1, w2, w3;
    if (!req_vec(pfx + "attention_norm.weight", static_cast<size_t>(D), attn_norm_w) ||
        !req_mat(pfx + "attention.wq.weight", wq) ||
        !req_mat(pfx + "attention.wk.weight", wk) ||
        !req_mat(pfx + "attention.wv.weight", wv) ||
        !req_mat(pfx + "attention.wo.weight", wo) ||
        !req_vec(pfx + "ffn_norm.weight", static_cast<size_t>(D), ffn_norm_w) ||
        !req_mat(pfx + "feed_forward.w1.weight", w1) ||
        !req_mat(pfx + "feed_forward.w2.weight", w2) ||
        !req_mat(pfx + "feed_forward.w3.weight", w3)) {
      return false;
    }

    gemma4::mm_ops::rms_norm_f32(hidden.data(), S, D, cfg.norm_eps, attn_norm_w.data(), norm_buf.data());
    gemma4::mm_ops::linear_f32(wq, norm_buf.data(), S, D, D, q_buf.data());
    gemma4::mm_ops::linear_f32(wk, norm_buf.data(), S, D, D, k_buf.data());
    gemma4::mm_ops::linear_f32(wv, norm_buf.data(), S, D, D, v_buf.data());

    // Interleaved 2D RoPE on (2*i, 2*i+1)
    for (int32_t s = 0; s < S; ++s) {
      const float* cp = rope_cos.data() + static_cast<size_t>(s) * half_hd;
      const float* sp = rope_sin.data() + static_cast<size_t>(s) * half_hd;
      for (int32_t h = 0; h < H; ++h) {
        float* qh = q_buf.data() + (static_cast<size_t>(s) * H + h) * hd;
        float* kh = k_buf.data() + (static_cast<size_t>(s) * H + h) * hd;
        for (int32_t i = 0; i < half_hd; ++i) {
          const float c = cp[i];
          const float sn = sp[i];
          const float q0 = qh[2 * i], q1 = qh[2 * i + 1];
          qh[2 * i] = q0 * c - q1 * sn;
          qh[2 * i + 1] = q0 * sn + q1 * c;
          const float k0 = kh[2 * i], k1 = kh[2 * i + 1];
          kh[2 * i] = k0 * c - k1 * sn;
          kh[2 * i + 1] = k0 * sn + k1 * c;
        }
      }
    }

    // Bidirectional attention
    std::fill(attn_out.begin(), attn_out.end(), 0.0f);
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t sq = 0; sq < S; ++sq) {
        const float* qv = q_buf.data() + (static_cast<size_t>(sq) * H + h) * hd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t sk = 0; sk < S; ++sk) {
          const float* kv = k_buf.data() + (static_cast<size_t>(sk) * H + h) * hd;
          const float sc = gemma4::mm_ops::dot_f32_simd(qv, kv, static_cast<size_t>(hd)) * attn_scale;
          scores[static_cast<size_t>(sk)] = sc;
          if (sc > mx) mx = sc;
        }
        double denom = 0.0;
        for (int32_t sk = 0; sk < S; ++sk) {
          const float e = std::exp(scores[static_cast<size_t>(sk)] - mx);
          scores[static_cast<size_t>(sk)] = e;
          denom += static_cast<double>(e);
        }
        const float inv = (denom > 0.0) ? static_cast<float>(1.0 / denom) : 0.0f;
        float* ov = attn_out.data() + (static_cast<size_t>(sq) * H + h) * hd;
        for (int32_t sk = 0; sk < S; ++sk) {
          const float w = scores[static_cast<size_t>(sk)] * inv;
          const float* vv = v_buf.data() + (static_cast<size_t>(sk) * H + h) * hd;
          gemma4::mm_ops::axpy_f32_simd(ov, vv, w, static_cast<size_t>(hd));
        }
      }
    }

    gemma4::mm_ops::linear_f32(wo, attn_out.data(), S, D, D, proj_out.data());
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

    // SwiGLU FFN
    gemma4::mm_ops::rms_norm_f32(hidden.data(), S, D, cfg.norm_eps, ffn_norm_w.data(), norm_buf.data());
    gemma4::mm_ops::linear_f32(w1, norm_buf.data(), S, D, F, gate_buf.data());
    gemma4::mm_ops::linear_f32(w3, norm_buf.data(), S, D, F, up_buf.data());
    for (size_t i = 0; i < act_buf.size(); ++i) {
      act_buf[i] = gemma4::mm_ops::silu_f32(gate_buf[i]) * up_buf[i];
    }
    gemma4::mm_ops::linear_f32(w2, act_buf.data(), S, F, D, proj_out.data());
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];
  }

  // 4. pre_mm_projector_norm + 2x2 patch merge -> merging_layer -> adapter(w_in -> GELU -> w_out)
  gemma4::mm_ops::rms_norm_f32(
      hidden.data(), S, D, cfg.projector_norm_eps, pre_mm_norm_w.data(), norm_buf.data());
  const auto merge_idx = pixtral_vision::build_pixtral_patch_merge_src_indices(
      img.grid_h, img.grid_w, cfg.spatial_merge_size);
  const int32_t area = cfg.merge_area();
  const int32_t merged_dim = cfg.merged_hidden_size();
  std::vector<float> merged(static_cast<size_t>(N) * merged_dim);
  for (int32_t m = 0; m < N; ++m) {
    float* dst = merged.data() + static_cast<size_t>(m) * merged_dim;
    for (int32_t k = 0; k < area; ++k) {
      const int32_t src_row = merge_idx[static_cast<size_t>(m) * area + k];
      const float* src = norm_buf.data() + static_cast<size_t>(src_row) * D;
      for (int32_t c = 0; c < D; ++c) {
        dst[c * area + k] = src[c];
      }
    }
  }

  std::vector<float> proj(static_cast<size_t>(N) * D);
  gemma4::mm_ops::linear_f32(merging_w, merged.data(), N, merged_dim, D, proj.data());

  std::vector<float> ad1(static_cast<size_t>(N) * TD);
  gemma4::mm_ops::linear_f32(adapter_w_in, proj.data(), N, D, TD, ad1.data());
  for (float& v : ad1) v = gemma4::mm_ops::gelu_pytorch_tanh(v);

  out_embeds_3072.resize(static_cast<size_t>(N) * TD);
  gemma4::mm_ops::linear_f32(adapter_w_out, ad1.data(), N, TD, TD, out_embeds_3072.data());
  return true;
}

// ---------------------------------------------------------------------------
// Dory 2.0 Multimodal Encoder Orchestrator
// ---------------------------------------------------------------------------

class Dory2MmEncoder {
 public:
  Dory2MmEncoder() = default;
  ~Dory2MmEncoder() { shutdown(); }
  Dory2MmEncoder(const Dory2MmEncoder&) = delete;
  Dory2MmEncoder& operator=(const Dory2MmEncoder&) = delete;

  [[nodiscard]] bool init(
      const Dory2MmEncoderConfig& cfg,
      Dory2AqlEngine* aql_engine,
      std::string& err) {
    shutdown();
    cfg_ = cfg;
    aql_engine_ = aql_engine;
    ingest_tools_ = gemma4::IngestToolRegistry::discover();
    media_lru_.reset(cfg.media_lru_max_bytes, cfg.media_lru_max_entries);

    // 1. Initialize H=3072 projector.
    if (!cfg.mm_projector_path.empty()) {
      if (!projector_.load_safetensors(cfg.mm_projector_path, cfg.mm_embed_rms, err)) {
        return false;
      }
    } else {
      projector_.init_deterministic_bridge(cfg.mm_embed_rms);
    }

    // 2. Open optional Gemma-4 archive (vision and/or audio towers).
    if (!cfg.gemma4_model_dir.empty()) {
      if (!gemma4_archive_.open(cfg.gemma4_model_dir, err)) {
        shutdown();
        return false;
      }
      gemma4_weights_sha256_ = hex_to_sha256_bytes(gemma4_archive_.weights_sha256_hex());
      gemma4_vision_ready_ =
          (gemma4_archive_.find_tensor("model.vision_tower.patch_embedder.input_proj.weight") != nullptr ||
           gemma4_archive_.find_tensor("vision.patch_embedder.input_proj.weight") != nullptr) &&
          (gemma4_archive_.find_tensor("model.embed_vision.embedding_projection.weight") != nullptr ||
           gemma4_archive_.find_tensor("embed_vision.embedding_projection.weight") != nullptr ||
           gemma4_archive_.find_tensor("embed_vision.weight") != nullptr);
      gemma4_audio_ready_ =
          (gemma4_archive_.find_tensor("model.audio_tower.output_proj.weight") != nullptr ||
           gemma4_archive_.find_tensor("audio.output_proj.weight") != nullptr) &&
          (gemma4_archive_.find_tensor("model.embed_audio.embedding_projection.weight") != nullptr ||
           gemma4_archive_.find_tensor("embed_audio.embedding_projection.weight") != nullptr ||
           gemma4_archive_.find_tensor("embed_audio.weight") != nullptr);
      advise_gemma4_archive_dontneed(gemma4_archive_);
    }

    // 3. Open optional Pixtral vision tower (and upload AQL slab when AQL engine is loaded).
    if (!cfg.pixtral_vision_path.empty()) {
      const std::filesystem::path resolved =
          pixtral_vision::resolve_pixtral_safetensors_path(cfg.pixtral_vision_path);
      if (resolved.empty()) {
        err = "dory2-mm-encoder: Pixtral safetensors not found at " + cfg.pixtral_vision_path;
        shutdown();
        return false;
      }
      if (!pixtral_archive_.add_file(resolved, err)) {
        shutdown();
        return false;
      }
      if (!validate_pixtral_archive(pixtral_archive_, pixtral_weights_sha256_, err)) {
        shutdown();
        return false;
      }
      pixtral_archive_.advise_dontneed_all();
      pixtral_vision_ready_ = true;

      if (aql_engine_ != nullptr && aql_engine_->is_loaded()) {
        if (!init_pixtral_aql(resolved, err)) {
          shutdown();
          return false;
        }
      }
    }

    // 4. Enforce --vision-backend precedence and fail-closed guarantees.
    if (cfg.vision_backend == Dory2VisionBackend::Pixtral) {
      if (!pixtral_vision_ready_) {
        err = "dory2-mm-encoder: --vision-backend pixtral requires --pixtral-vision";
        shutdown();
        return false;
      }
      active_vision_backend_ = Dory2VisionBackend::Pixtral;
    } else if (cfg.vision_backend == Dory2VisionBackend::Gemma4) {
      if (!gemma4_vision_ready_) {
        err = "dory2-mm-encoder: --vision-backend gemma4 requires --mm-gemma4-dir with vision_tower";
        shutdown();
        return false;
      }
      active_vision_backend_ = Dory2VisionBackend::Gemma4;
    } else {
      if (pixtral_vision_ready_) {
        active_vision_backend_ = Dory2VisionBackend::Pixtral;
      } else if (gemma4_vision_ready_) {
        active_vision_backend_ = Dory2VisionBackend::Gemma4;
      } else {
        active_vision_backend_ = Dory2VisionBackend::Auto;
      }
    }

    // 5. Optional AST audio-event tagger sidecar.
    if (cfg.audio_event_sidecar) {
      if (cfg.audio_event_model_dir.empty()) {
        err = "dory2-mm-encoder: --audio-event-sidecar on requires --audio-event-model <dir>";
        shutdown();
        return false;
      }
      if (!ast_tagger_.load(cfg.audio_event_model_dir, err)) {
        shutdown();
        return false;
      }
    }

    initialized_ = true;
    return true;
  }

  // Lightweight synthetic fixture initializer for unit/integration tests.
  [[nodiscard]] bool init_synthetic_for_test(
      const Dory2MmEncoderConfig& cfg,
      gemma4::TensorLookupFn pixtral_lookup,
      const pixtral_vision::PixtralVisionConfig& pix_cfg,
      const std::array<uint8_t, 32>& pixtral_sha,
      gemma4::TensorLookupFn gemma4_lookup,
      const gemma4::Gemma4VisionConfig& g4_vcfg,
      const gemma4::Gemma4AudioConfig& g4_acfg,
      int32_t g4_text_dim,
      const std::array<uint8_t, 32>& gemma4_sha,
      Dory2MmProjector projector,
      std::string& err) {
    shutdown();
    cfg_ = cfg;
    ingest_tools_ = gemma4::IngestToolRegistry::discover();
    media_lru_.reset(cfg.media_lru_max_bytes, cfg.media_lru_max_entries);
    projector_ = std::move(projector);

    if (pixtral_lookup) {
      synth_pixtral_lookup_ = std::move(pixtral_lookup);
      pixtral_cfg_ = pix_cfg;
      pixtral_weights_sha256_ = pixtral_sha;
      pixtral_vision_ready_ = true;
    }
    if (gemma4_lookup) {
      synth_gemma4_lookup_ = std::move(gemma4_lookup);
      synth_g4_vcfg_ = g4_vcfg;
      synth_g4_acfg_ = g4_acfg;
      synth_g4_text_dim_ = g4_text_dim;
      gemma4_weights_sha256_ = gemma4_sha;
      gemma4_vision_ready_ = true;
      gemma4_audio_ready_ = true;
    }

    if (cfg.vision_backend == Dory2VisionBackend::Pixtral) {
      if (!pixtral_vision_ready_) {
        err = "dory2-mm-encoder: pixtral backend requested without pixtral lookup";
        return false;
      }
      active_vision_backend_ = Dory2VisionBackend::Pixtral;
    } else if (cfg.vision_backend == Dory2VisionBackend::Gemma4) {
      if (!gemma4_vision_ready_) {
        err = "dory2-mm-encoder: gemma4 backend requested without gemma4 lookup";
        return false;
      }
      active_vision_backend_ = Dory2VisionBackend::Gemma4;
    } else {
      active_vision_backend_ =
          pixtral_vision_ready_ ? Dory2VisionBackend::Pixtral
                                : (gemma4_vision_ready_ ? Dory2VisionBackend::Gemma4
                                                        : Dory2VisionBackend::Auto);
    }

    initialized_ = true;
    return true;
  }

  void shutdown() noexcept {
    initialized_ = false;
    if (aql_engine_ != nullptr) {
      aql_engine_->free_aux_uma_buffer(vis_weights_slab_);
      aql_engine_->free_aux_uma_buffer(vis_scratch_slab_);
    } else {
      vis_weights_slab_ = {};
      vis_scratch_slab_ = {};
    }
    aql_engine_ = nullptr;
    pixtral_aql_ready_ = false;
    pixtral_vision_ready_ = false;
    gemma4_vision_ready_ = false;
    gemma4_audio_ready_ = false;
    active_vision_backend_ = Dory2VisionBackend::Auto;
    pixtral_archive_ = MuseSafetensorsArchive{};
    gemma4_archive_ = gemma4::Gemma4ModelArchive{};
    ast_tagger_ = ast::AstAudioTagger{};
    synth_pixtral_lookup_ = nullptr;
    synth_gemma4_lookup_ = nullptr;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] bool vision_ready() const noexcept {
    return (active_vision_backend_ == Dory2VisionBackend::Pixtral && pixtral_vision_ready_) ||
           (active_vision_backend_ == Dory2VisionBackend::Gemma4 && gemma4_vision_ready_);
  }
  [[nodiscard]] bool audio_ready() const noexcept { return gemma4_audio_ready_; }
  [[nodiscard]] bool audio_event_ready() const noexcept { return ast_tagger_.loaded(); }
  [[nodiscard]] bool pixtral_aql_ready() const noexcept { return pixtral_aql_ready_; }
  [[nodiscard]] const gemma4::IngestToolRegistry& ingest_tools() const noexcept {
    return ingest_tools_;
  }
  [[nodiscard]] Dory2VisionBackend active_vision_backend() const noexcept {
    return active_vision_backend_;
  }
  [[nodiscard]] std::string_view vision_backend_id() const noexcept {
    if (active_vision_backend_ == Dory2VisionBackend::Pixtral && pixtral_vision_ready_) {
      return "pixtral";
    }
    if (active_vision_backend_ == Dory2VisionBackend::Gemma4 && gemma4_vision_ready_) {
      return "gemma4";
    }
    return "none";
  }
  [[nodiscard]] std::array<uint8_t, 32> encoder_weights_sha256() const noexcept {
    if (active_vision_backend_ == Dory2VisionBackend::Pixtral && pixtral_vision_ready_) {
      return pixtral_weights_sha256_;
    }
    if (active_vision_backend_ == Dory2VisionBackend::Gemma4 && gemma4_vision_ready_) {
      return gemma4_weights_sha256_;
    }
    return {};
  }
  [[nodiscard]] const std::array<uint8_t, 32>& audio_weights_sha256() const noexcept {
    return gemma4_weights_sha256_;
  }
  [[nodiscard]] const std::array<uint8_t, 32>& projector_sha256() const noexcept {
    return projector_.projector_sha256();
  }
  [[nodiscard]] float effective_mm_embed_rms() const noexcept {
    return projector_.effective_rms();
  }
  [[nodiscard]] uint32_t mm_embed_rms_bits() const noexcept {
    return projector_.effective_rms_bits();
  }
  [[nodiscard]] size_t media_lru_bytes() const { return media_lru_.current_bytes(); }
  [[nodiscard]] size_t media_lru_entries() const { return media_lru_.size(); }

  // Encodes an image payload into [out_soft_tokens * 3072] F32 Dory 2.0 embeddings.
  [[nodiscard]] bool encode_image(
      const gemma4::MediaInputPayload& payload,
      uint32_t target_soft_tokens,
      std::vector<float>& out_embeds_3072,
      uint32_t& out_soft_tokens,
      std::array<uint8_t, 32>& out_content_sha256,
      std::array<uint8_t, 32>& out_preproc_params_sha256,
      int& http_status,
      std::string& err,
      bool use_cache = true) {
    if (!vision_ready()) {
      http_status = 400;
      err = "dory2-mm-encoder: no vision encoder loaded";
      return false;
    }
    if (payload.kind != MediaKind::Image) {
      http_status = 400;
      err = "dory2-mm-encoder: expected Image payload";
      return false;
    }

    const std::string_view backend_id = vision_backend_id();
    const auto enc_sha = encoder_weights_sha256();
    const auto proj_sha = projector_sha256();
    const uint32_t rms_bits = mm_embed_rms_bits();

    if (active_vision_backend_ == Dory2VisionBackend::Pixtral) {
      gemma4::ImageBuffer img_buf;
      if (!decode_payload_to_image_buffer(
              payload, img_buf, out_content_sha256, http_status, err)) {
        return false;
      }
      const int32_t max_tok = (target_soft_tokens > 0u)
                                  ? static_cast<int32_t>(target_soft_tokens)
                                  : cfg_.pixtral_max_image_tokens;
      gemma4::Sha256Hasher ph;
      ph.update_str("pixtral-preproc-v1");
      ph.update_u32_le(static_cast<uint32_t>(max_tok));
      ph.update_u32_le(img_buf.width);
      ph.update_u32_le(img_buf.height);
      out_preproc_params_sha256 = ph.finalize();

      if (use_cache &&
          media_lru_.get(MediaKind::Image, out_content_sha256, out_preproc_params_sha256,
                         backend_id, enc_sha, proj_sha, rms_bits,
                         out_embeds_3072, out_soft_tokens)) {
        http_status = 200;
        return true;
      }

      const auto pp = pixtral_vision::preprocess_pixtral_image(img_buf, pixtral_cfg_, max_tok);
      std::vector<float> raw_embeds;
      if (pixtral_aql_ready_) {
        std::lock_guard<std::mutex> lk(aql_vis_mu_);
        if (!encode_pixtral_aql(pp, raw_embeds, err)) {
          http_status = 500;
          return false;
        }
      } else {
        const auto lookup = synth_pixtral_lookup_
                                ? synth_pixtral_lookup_
                                : make_muse_archive_lookup(pixtral_archive_);
        const bool ok = encode_pixtral_cpu(lookup, pixtral_cfg_, pp, raw_embeds, err);
        pixtral_archive_.advise_dontneed_all();
        if (!ok) {
          http_status = 500;
          return false;
        }
      }

      out_soft_tokens = static_cast<uint32_t>(pp.num_merged_tokens);
      if (!projector_.project(MediaKind::Image, raw_embeds, out_soft_tokens,
                              static_cast<uint32_t>(pixtral_cfg_.text_hidden_size),
                              out_embeds_3072, err)) {
        http_status = 500;
        return false;
      }
    } else {
      gemma4::PreprocessedImage pp;
      const uint32_t budget = (target_soft_tokens > 0u)
                                  ? target_soft_tokens
                                  : gemma4::kVisionDefaultOutputLength;
      if (!gemma4::preprocess_image(payload, pp, http_status, err, budget)) {
        return false;
      }
      out_content_sha256 = pp.content_sha256;
      out_preproc_params_sha256 = pp.preproc_params_sha256;

      if (use_cache &&
          media_lru_.get(MediaKind::Image, out_content_sha256, out_preproc_params_sha256,
                         backend_id, enc_sha, proj_sha, rms_bits,
                         out_embeds_3072, out_soft_tokens)) {
        http_status = 200;
        return true;
      }

      std::vector<float> raw_embeds;
      uint32_t enc_dim = 0u;
      if (synth_gemma4_lookup_) {
        if (!gemma4::Gemma4VisionEncoder::encode_staged(
                synth_gemma4_lookup_, synth_g4_vcfg_, synth_g4_text_dim_,
                pp, raw_embeds, err)) {
          http_status = 500;
          return false;
        }
        enc_dim = static_cast<uint32_t>(synth_g4_text_dim_);
      } else {
        const bool ok = gemma4::Gemma4VisionEncoder::encode_staged(
            gemma4_archive_, pp, raw_embeds, err);
        advise_gemma4_archive_dontneed(gemma4_archive_);
        if (!ok) {
          http_status = 500;
          return false;
        }
        enc_dim = static_cast<uint32_t>(gemma4_archive_.arch().hidden_size);
      }

      out_soft_tokens = pp.num_soft_tokens;
      if (!projector_.project(MediaKind::Image, raw_embeds, out_soft_tokens,
                              enc_dim, out_embeds_3072, err)) {
        http_status = 500;
        return false;
      }
    }

    if (use_cache) {
      media_lru_.put(MediaKind::Image, out_content_sha256, out_preproc_params_sha256,
                     backend_id, enc_sha, proj_sha, rms_bits,
                     out_soft_tokens, out_embeds_3072);
    }
    http_status = 200;
    return true;
  }

  // Encodes an audio payload into [out_soft_tokens * 3072] F32 Dory 2.0 embeddings.
  [[nodiscard]] bool encode_audio(
      const gemma4::MediaInputPayload& payload,
      std::vector<float>& out_embeds_3072,
      uint32_t& out_soft_tokens,
      std::array<uint8_t, 32>& out_content_sha256,
      std::array<uint8_t, 32>& out_preproc_params_sha256,
      int& http_status,
      std::string& err,
      bool use_cache = true) {
    if (!audio_ready()) {
      http_status = 400;
      err = "dory2-mm-encoder: audio_tower weights are not loaded";
      return false;
    }
    if (payload.kind != MediaKind::Audio) {
      http_status = 400;
      err = "dory2-mm-encoder: expected Audio payload";
      return false;
    }

    gemma4::PreprocessedAudio pa;
    if (!gemma4::preprocess_audio(payload, pa, http_status, err)) return false;
    out_content_sha256 = pa.content_sha256;
    out_preproc_params_sha256 = pa.preproc_params_sha256;

    static constexpr std::string_view kAudioBackendId = "gemma4-audio";
    const auto enc_sha = audio_weights_sha256();
    const auto proj_sha = projector_sha256();
    const uint32_t rms_bits = mm_embed_rms_bits();

    if (use_cache &&
        media_lru_.get(MediaKind::Audio, out_content_sha256, out_preproc_params_sha256,
                       kAudioBackendId, enc_sha, proj_sha, rms_bits,
                       out_embeds_3072, out_soft_tokens)) {
      http_status = 200;
      return true;
    }

    std::vector<float> raw_embeds;
    uint32_t enc_dim = 0u;
    if (synth_gemma4_lookup_) {
      if (!gemma4::Gemma4AudioEncoder::encode_staged(
              synth_gemma4_lookup_, synth_g4_acfg_, synth_g4_text_dim_,
              pa, raw_embeds, err)) {
        http_status = 500;
        return false;
      }
      enc_dim = static_cast<uint32_t>(synth_g4_text_dim_);
    } else {
      const bool ok = gemma4::Gemma4AudioEncoder::encode_staged(
          gemma4_archive_, pa, raw_embeds, err);
      advise_gemma4_archive_dontneed(gemma4_archive_);
      if (!ok) {
        http_status = 500;
        return false;
      }
      enc_dim = static_cast<uint32_t>(gemma4_archive_.arch().hidden_size);
    }

    out_soft_tokens = pa.num_tokens;
    if (!projector_.project(MediaKind::Audio, raw_embeds, out_soft_tokens,
                            enc_dim, out_embeds_3072, err)) {
      http_status = 500;
      return false;
    }

    if (use_cache) {
      media_lru_.put(MediaKind::Audio, out_content_sha256, out_preproc_params_sha256,
                     kAudioBackendId, enc_sha, proj_sha, rms_bits,
                     out_soft_tokens, out_embeds_3072);
    }
    http_status = 200;
    return true;
  }

  // Tags audio events via AST sidecar (sanitized for Dory 2.0 delimiters).
  [[nodiscard]] bool tag_audio_events_sanitized(
      const gemma4::MediaInputPayload& audio_payload,
      std::string& out_sanitized_tags,
      int& http_status,
      std::string& err) const {
    out_sanitized_tags.clear();
    if (!ast_tagger_.loaded()) {
      http_status = 200;
      return true;
    }
    gemma4::AudioBuffer ab;
    std::array<uint8_t, 32> sha{};
    if (!ast::AstAudioTagger::decode_media_payload_to_wave(
            audio_payload, ab, sha, http_status, err)) {
      return false;
    }
    ast::AstTagResult tag_res;
    if (!ast_tagger_.tag_waveform(ab.mono_f32, ab.sample_rate, tag_res, err)) {
      http_status = 500;
      return false;
    }
    if (audio_ready() && ast::AstAudioTagger::is_pure_speech_only(tag_res.overall.tags)) {
      http_status = 200;
      return true;
    }
    out_sanitized_tags = sanitize_dory2_untrusted_text(tag_res.formatted);
    http_status = 200;
    return true;
  }

  // Ingests HTTP JSON `media` / `media[]`, enforcing Dory 2.0 readiness and
  // sanitizing all extracted PDF page texts and AST audio-event tags.
  [[nodiscard]] bool ingest_http_media_for_dory2(
      const gemma4::JsonValue& media_json,
      const gemma4::IngestLimits& base_limits,
      gemma4::HttpMediaIngestResult& out_ingest,
      std::string& out_sanitized_extracted_text,
      int& http_status,
      std::string& err,
      bool allow_external_vision = false,
      bool allow_external_audio = false) const {
    out_ingest = gemma4::HttpMediaIngestResult{};
    out_sanitized_extracted_text.clear();

    gemma4::IngestLimits lim = base_limits;
    const bool eff_vis = vision_ready() || allow_external_vision;
    const bool eff_aud = audio_ready() || allow_external_audio;
    // Enforce explicit video `include_audio: true` when neither audio_tower nor AST is loaded,
    // and default `extract_video_audio = false` when audio_ready() == false (unless AST sidecar active).
    auto check_obj = [&](const gemma4::JsonValue& obj) -> bool {
      const auto t = obj.get_str("type").value_or(obj.get_str("modality").value_or(""));
      std::string kind_s;
      for (unsigned char c : t) kind_s.push_back(static_cast<char>(std::tolower(c)));
      if ((kind_s == "image" || kind_s == "video" || kind_s == "pdf" || kind_s == "document") &&
          !eff_vis) {
        http_status = 400;
        err = "dory2-mm-encoder: vision weights are not loaded";
        return false;
      }
      if (kind_s == "audio" && !eff_aud && !audio_event_ready()) {
        http_status = 400;
        err = "dory2-mm-encoder: audio_tower weights are not loaded";
        return false;
      }
      if (kind_s == "video") {
        if (const auto* inc_v = obj.get("include_audio"); inc_v && !inc_v->is_null()) {
          const bool* b = inc_v->as_bool();
          if (!b) {
            http_status = 400;
            err = "video 'include_audio' must be a boolean";
            return false;
          }
          if (*b && !eff_aud && !audio_event_ready()) {
            http_status = 400;
            err = "dory2-mm-encoder: include_audio=true requested without audio_tower or AST";
            return false;
          }
        }
      }
      return true;
    };

    if (media_json.as_object()) {
      if (!check_obj(media_json)) return false;
    } else if (const auto* arr = media_json.as_array()) {
      for (const auto& item : *arr) {
        if (!item.as_object() || !check_obj(item)) return false;
      }
    }

    lim.extract_video_audio = base_limits.extract_video_audio && (audio_ready() || audio_event_ready());

    gemma4::IngestStatus ist;
    if (!gemma4::ingest_http_media_json(media_json, lim, ingest_tools_, out_ingest, ist)) {
      // Corrupt/truncated client media payloads rejected by external decoder tools return 400
      // (preserving 501 ToolUnavailable, 504 SubprocessTimeout, and 500 OS/tempdir errors).
      http_status = (ist.code == gemma4::IngestErrorCode::SubprocessFailed && ist.http_status == 422)
                        ? 400
                        : ist.http_status;
      err = ist.message;
      return false;
    }

    // Collect sanitized PDF page texts.
    for (const auto& b : out_ingest.bundles) {
      for (size_t p = 0; p < b.pdf_page_texts.size(); ++p) {
        const std::string cleaned = sanitize_dory2_untrusted_text(b.pdf_page_texts[p]);
        if (!cleaned.empty()) {
          if (!out_sanitized_extracted_text.empty()) out_sanitized_extracted_text.push_back('\n');
          out_sanitized_extracted_text += "[PDF Page " + std::to_string(p + 1u) + "]\n" + cleaned;
        }
      }
    }

    // Collect sanitized AST audio-event tags for audio payloads.
    if (audio_event_ready()) {
      std::vector<gemma4::MediaInputPayload> filtered_payloads;
      std::vector<MediaKind> filtered_kinds;
      std::vector<uint32_t> filtered_soft;
      std::string filtered_markers;

      for (size_t i = 0; i < out_ingest.payloads.size(); ++i) {
        const auto& pl = out_ingest.payloads[i];
        if (pl.kind == MediaKind::Audio) {
          std::string ev;
          if (!tag_audio_events_sanitized(pl, ev, http_status, err)) return false;
          if (!ev.empty()) {
            if (!out_sanitized_extracted_text.empty()) out_sanitized_extracted_text.push_back('\n');
            out_sanitized_extracted_text += ev;
          }
          if (!audio_ready()) continue;  // AST-only audio: keep sanitized tags, omit raw audio tokens
        }
        filtered_kinds.push_back(out_ingest.kinds_order[i]);
        filtered_soft.push_back(
            i < out_ingest.target_soft_tokens.size() ? out_ingest.target_soft_tokens[i] : 0u);
        filtered_markers += (pl.kind == MediaKind::Audio) ? "<|audio|>" : "<|image|>";
        filtered_payloads.push_back(pl);
      }
      if (!audio_ready()) {
        out_ingest.payloads = std::move(filtered_payloads);
        out_ingest.kinds_order = std::move(filtered_kinds);
        out_ingest.target_soft_tokens = std::move(filtered_soft);
        out_ingest.prompt_markers = std::move(filtered_markers);
      }
    }

    http_status = 200;
    return true;
  }

  [[nodiscard]] bool encode_media_payloads(
      std::span<const gemma4::MediaInputPayload> payloads,
      std::span<const uint32_t> target_soft_tokens,
      std::vector<MediaInsertionItem>& out_items,
      int& http_status,
      std::string& err,
      bool use_cache = true) {
    out_items.clear();
    out_items.reserve(payloads.size());
    for (size_t i = 0; i < payloads.size(); ++i) {
      MediaInsertionItem item;
      item.kind = payloads[i].kind;
      const uint32_t budget =
          (i < target_soft_tokens.size()) ? target_soft_tokens[i] : 0u;
      if (item.kind == MediaKind::Image) {
        if (!encode_image(payloads[i], budget, item.embeddings, item.num_soft_tokens,
                          item.content_sha256, item.preproc_params_sha256,
                          http_status, err, use_cache)) {
          return false;
        }
      } else {
        if (!encode_audio(payloads[i], item.embeddings, item.num_soft_tokens,
                          item.content_sha256, item.preproc_params_sha256,
                          http_status, err, use_cache)) {
          return false;
        }
      }
      item.preproc_params_hash = gemma4::digest_prefix_u64(item.preproc_params_sha256);
      out_items.push_back(std::move(item));
    }
    http_status = 200;
    return true;
  }

 private:
  [[nodiscard]] static bool validate_pixtral_archive(
      const MuseSafetensorsArchive& arch,
      std::array<uint8_t, 32>& out_sha256,
      std::string& err) {
    const auto cfg = pixtral_vision::PixtralVisionConfig::DefaultNemoChonkNano();
    auto req = [&](std::string_view name) -> bool {
      const MuseTensorView* tv = arch.find(name);
      if (!tv || !tv->valid()) {
        err = "dory2-mm-encoder: Pixtral missing tensor " + std::string(name);
        return false;
      }
      return true;
    };
    if (!req("vision_encoder.patch_conv.weight") ||
        !req("vision_encoder.ln_pre.weight") ||
        !req("pre_mm_projector_norm.weight") ||
        !req("patch_merger.merging_layer.weight") ||
        !req("vision_language_adapter.w_in.weight") ||
        !req("vision_language_adapter.w_out.weight")) {
      return false;
    }
    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      if (!req(pfx + "attention_norm.weight") ||
          !req(pfx + "attention.wq.weight") ||
          !req(pfx + "attention.wk.weight") ||
          !req(pfx + "attention.wv.weight") ||
          !req(pfx + "attention.wo.weight") ||
          !req(pfx + "ffn_norm.weight") ||
          !req(pfx + "feed_forward.w1.weight") ||
          !req(pfx + "feed_forward.w2.weight") ||
          !req(pfx + "feed_forward.w3.weight")) {
        return false;
      }
    }

    gemma4::Sha256Hasher h;
    h.update_str("dory2-pixtral-v2");
    auto feed_t = [&](std::string_view name) {
      const MuseTensorView* tv = arch.find(name);
      h.update_str(name);
      if (!tv || !tv->valid()) {
        h.update_u64_le(0ull);
        return;
      }
      h.update_u8(static_cast<uint8_t>(tv->dtype));
      h.update_u64_le(static_cast<uint64_t>(tv->n_bytes));
      for (int64_t dim : tv->shape) h.update_u64_le(static_cast<uint64_t>(dim));
      // Hash 16 evenly spaced 64-byte weight blocks across each tensor so any
      // fine-tuned or modified Pixtral checkpoint produces a distinct cache key.
      constexpr size_t kBlock = 64u;
      if (tv->n_bytes <= kBlock * 16u) {
        h.update(std::span<const uint8_t>(tv->data, tv->n_bytes));
      } else {
        const size_t span_rem = tv->n_bytes - kBlock;
        for (size_t s = 0u; s < 16u; ++s) {
          const size_t off = (span_rem * s) / 15u;
          h.update(std::span<const uint8_t>(tv->data + off, kBlock));
        }
      }
    };
    feed_t("vision_encoder.patch_conv.weight");
    feed_t("vision_encoder.ln_pre.weight");
    feed_t("pre_mm_projector_norm.weight");
    feed_t("patch_merger.merging_layer.weight");
    feed_t("vision_language_adapter.w_in.weight");
    feed_t("vision_language_adapter.w_out.weight");
    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      feed_t(pfx + "attention_norm.weight");
      feed_t(pfx + "attention.wq.weight");
      feed_t(pfx + "attention.wk.weight");
      feed_t(pfx + "attention.wv.weight");
      feed_t(pfx + "attention.wo.weight");
      feed_t(pfx + "ffn_norm.weight");
      feed_t(pfx + "feed_forward.w1.weight");
      feed_t(pfx + "feed_forward.w2.weight");
      feed_t(pfx + "feed_forward.w3.weight");
    }
    out_sha256 = h.finalize();
    return true;
  }

  [[nodiscard]] bool init_pixtral_aql(
      const std::filesystem::path& resolved_path, std::string& err) {
    k_vis_bf16_wmma64_ = aql_engine_->find_kernel("k_muse_vis_bf16_wmma64");
    k_vis_rope2d_f32_ = aql_engine_->find_kernel("k_pixtral_rope2d_interleaved_f32");
    k_vis_rmsnorm_bf16_ = aql_engine_->find_kernel("k_pixtral_rmsnorm_bf16");
    k_vis_attn_hd128_f32_ = aql_engine_->find_kernel("k_pixtral_attn_hd128_f32");
    k_vis_swiglu_bf16_ = aql_engine_->find_kernel("k_pixtral_swiglu_bf16");
    k_vis_gelu_tanh_bf16_ = aql_engine_->find_kernel("k_pixtral_gelu_tanh_bf16");
    k_vis_patch_merge_bf16_ = aql_engine_->find_kernel("k_pixtral_patch_merge_bf16");
    if (!k_vis_bf16_wmma64_ || !k_vis_rope2d_f32_ || !k_vis_rmsnorm_bf16_ ||
        !k_vis_attn_hd128_f32_ || !k_vis_swiglu_bf16_ || !k_vis_gelu_tanh_bf16_ ||
        !k_vis_patch_merge_bf16_) {
      err = "dory2-mm-encoder: AQL HSACO missing Pixtral vision kernels";
      return false;
    }

    pixtral_vision::PixtralWeightsLayout next{};
    catalyst::KfdBuffer next_slab{};
    const bool ok = pixtral_vision::load_pixtral_weights_to_slab(
        resolved_path, next,
        [&](size_t bytes, uint64_t& base_va, std::string& aerr) -> bool {
          if (!aql_engine_->alloc_aux_uma_buffer(std::max<size_t>(4096u, bytes), next_slab, aerr)) {
            return false;
          }
          base_va = next_slab.va;
          return true;
        },
        [&](size_t off, const void* src, size_t bytes, std::string&) -> bool {
          std::memcpy(next_slab.cpu_bytes() + off, src, bytes);
          return true;
        },
        err);
    if (!ok) {
      aql_engine_->free_aux_uma_buffer(next_slab);
      return false;
    }

    const int32_t eff_max_tokens = std::clamp<int32_t>(cfg_.pixtral_max_image_tokens, 64, 4096);
    const int32_t cap_patches =
        std::max<int32_t>(eff_max_tokens, 1120) * next.cfg.merge_area();
    const auto sc_layout = pixtral_vision::PixtralScratchLayout::Build(cap_patches, next.cfg);
    catalyst::KfdBuffer next_scratch{};
    if (!aql_engine_->alloc_aux_uma_buffer(sc_layout.total_bytes, next_scratch, err)) {
      aql_engine_->free_aux_uma_buffer(next_slab);
      return false;
    }

    std::atomic_thread_fence(std::memory_order_release);
    aql_engine_->free_aux_uma_buffer(vis_weights_slab_);
    aql_engine_->free_aux_uma_buffer(vis_scratch_slab_);
    vis_weights_slab_ = std::move(next_slab);
    vis_scratch_slab_ = std::move(next_scratch);
    vis_weights_ = std::move(next);
    vis_scratch_layout_ = sc_layout;
    pixtral_aql_ready_ = true;
    return true;
  }

  [[nodiscard]] bool encode_pixtral_aql(
      const pixtral_vision::PreprocessedPixtralImage& img,
      std::vector<float>& out_embeds_3072,
      std::string& err) {
    const auto& cfg = vis_weights_.cfg;
    const auto& sc = vis_scratch_layout_;
    const int32_t S = img.num_patches;
    const int32_t N = img.num_merged_tokens;
    const int32_t D = cfg.hidden_size;
    const int32_t F = cfg.intermediate_size;
    const int32_t H = cfg.num_heads;
    const int32_t hd = cfg.head_dim;
    const int32_t TD = cfg.text_hidden_size;
    const int32_t pdim = cfg.patch_dim();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    if (S <= 0 || N <= 0 || S > sc.cap_patches) {
      err = "dory2-mm-encoder: Pixtral image patch count exceeds scratch capacity";
      return false;
    }
    if (img.pixel_values_bf16.size() != static_cast<size_t>(S) * static_cast<size_t>(pdim)) {
      err = "dory2-mm-encoder: Pixtral pixel_values_bf16 size mismatch";
      return false;
    }

    // Serialize access to Dory2AqlEngine's shared pending_pkts_ / kernarg_slab_
    // (lock order is always caller's aql_vis_mu_ -> aql_engine_->aql_submit_mu_).
    auto aql_lk = aql_engine_->acquire_aux_submit_lock();

    auto sva = [&](size_t off) -> uint64_t { return vis_scratch_slab_.va + off; };
    auto emit_gemm = [&](uint64_t x_bf16, uint64_t w_bf16, uint64_t out_f32, uint64_t out_bf16,
                         int32_t M, int32_t N_dim, int32_t K, int32_t add_res) -> bool {
      return aql_engine_->enqueue_aux_kernel(
          k_vis_bf16_wmma64_,
          static_cast<uint32_t>((N_dim + 63) / 64), static_cast<uint32_t>((M + 63) / 64), 1u,
          128u, 1u, 1u, err,
          x_bf16, w_bf16, uint64_t{0}, out_f32, out_bf16,
          M, N_dim, K, add_res, int32_t{0});
    };
    auto emit_rmsnorm = [&](uint64_t in_f32, uint64_t norm_w, uint64_t out_bf16,
                            int32_t rows, int32_t dim, float eps, int32_t write_in_f32) -> bool {
      return aql_engine_->enqueue_aux_kernel(
          k_vis_rmsnorm_bf16_, static_cast<uint32_t>(rows), 1u, 1u, 256u, 1u, 1u, err,
          in_f32, uint64_t{0}, norm_w, out_bf16, rows, dim, eps, write_in_f32);
    };

    std::vector<float> rope_cos, rope_sin;
    pixtral_vision::build_pixtral_rope_tables(img.grid_h, img.grid_w, cfg, rope_cos, rope_sin);
    const auto merge_idx = pixtral_vision::build_pixtral_patch_merge_src_indices(
        img.grid_h, img.grid_w, cfg.spatial_merge_size);

    uint8_t* sb = vis_scratch_slab_.cpu_bytes();
    std::memcpy(sb + sc.pixel_bf16_off, img.pixel_values_bf16.data(),
                img.pixel_values_bf16.size() * sizeof(uint16_t));
    std::memcpy(sb + sc.merge_src_idx_off, merge_idx.data(), merge_idx.size() * sizeof(int32_t));
    std::memcpy(sb + sc.rope_cos_off, rope_cos.data(), rope_cos.size() * sizeof(float));
    std::memcpy(sb + sc.rope_sin_off, rope_sin.data(), rope_sin.size() * sizeof(float));
    std::atomic_thread_fence(std::memory_order_release);

    if (!emit_gemm(sva(sc.pixel_bf16_off), vis_weights_.patch_conv_w,
                   sva(sc.hidden_f32_off), 0ull, S, D, pdim, 0) ||
        !emit_rmsnorm(sva(sc.hidden_f32_off), vis_weights_.ln_pre_w,
                      0ull, S, D, cfg.norm_eps, 1)) {
      return false;
    }

    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& lp = vis_weights_.layers[static_cast<size_t>(l)];
      if (!emit_rmsnorm(sva(sc.hidden_f32_off), lp.attn_norm_w,
                        sva(sc.norm_bf16_off), S, D, cfg.norm_eps, 0) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.wq, sva(sc.q_f32_off), 0ull, S, D, D, 0) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.wk, sva(sc.k_f32_off), 0ull, S, D, D, 0) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.wv, sva(sc.v_f32_off), 0ull, S, D, D, 0) ||
          !aql_engine_->enqueue_aux_kernel(
              k_vis_rope2d_f32_, static_cast<uint32_t>(S), static_cast<uint32_t>(H), 1u,
              static_cast<uint16_t>(hd / 2), 1u, 1u, err,
              sva(sc.q_f32_off), sva(sc.k_f32_off), sva(sc.rope_cos_off), sva(sc.rope_sin_off),
              S, H, hd) ||
          !aql_engine_->enqueue_aux_kernel(
              k_vis_attn_hd128_f32_,
              static_cast<uint32_t>((S + 7) / 8), static_cast<uint32_t>(H), 1u, 256u, 1u, 1u, err,
              sva(sc.q_f32_off), sva(sc.k_f32_off), sva(sc.v_f32_off), sva(sc.norm_bf16_off),
              S, H, attn_scale) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.wo, sva(sc.hidden_f32_off), 0ull, S, D, D, 1) ||
          !emit_rmsnorm(sva(sc.hidden_f32_off), lp.ffn_norm_w,
                        sva(sc.norm_bf16_off), S, D, cfg.norm_eps, 0) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.w1, sva(sc.gate_f32_off), 0ull, S, F, D, 0) ||
          !emit_gemm(sva(sc.norm_bf16_off), lp.w3, sva(sc.q_f32_off), 0ull, S, F, D, 0) ||
          !aql_engine_->enqueue_aux_kernel(
              k_vis_swiglu_bf16_,
              static_cast<uint32_t>((S * F + 255) / 256), 1u, 1u, 256u, 1u, 1u, err,
              sva(sc.gate_f32_off), sva(sc.q_f32_off), sva(sc.mlp_bf16_off), S * F) ||
          !emit_gemm(sva(sc.mlp_bf16_off), lp.w2, sva(sc.hidden_f32_off), 0ull, S, D, F, 1)) {
        return false;
      }
    }

    if (!aql_engine_->enqueue_aux_kernel(
            k_vis_patch_merge_bf16_, static_cast<uint32_t>(N), 4u, 1u, 256u, 1u, 1u, err,
            sva(sc.hidden_f32_off), sva(sc.merge_src_idx_off), vis_weights_.pre_mm_projector_norm_w,
            sva(sc.merged_bf16_off), N, D, cfg.projector_norm_eps) ||
        !emit_gemm(sva(sc.merged_bf16_off), vis_weights_.merging_layer_w,
                   0ull, sva(sc.proj_bf16_off), N, D, cfg.merged_hidden_size(), 0) ||
        !emit_gemm(sva(sc.proj_bf16_off), vis_weights_.adapter_w_in,
                   sva(sc.ad1_f32_off), 0ull, N, TD, D, 0) ||
        !aql_engine_->enqueue_aux_kernel(
            k_vis_gelu_tanh_bf16_,
            static_cast<uint32_t>((N * TD + 255) / 256), 1u, 1u, 256u, 1u, 1u, err,
            sva(sc.ad1_f32_off), sva(sc.ad1_bf16_off), N * TD) ||
        !emit_gemm(sva(sc.ad1_bf16_off), vis_weights_.adapter_w_out,
                   sva(sc.out_f32_off), 0ull, N, TD, TD, 0)) {
      return false;
    }

    if (!aql_engine_->flush_aux_burst(true, err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    const float* out_ptr = reinterpret_cast<const float*>(sb + sc.out_f32_off);
    out_embeds_3072.assign(out_ptr, out_ptr + static_cast<size_t>(N) * TD);
    return true;
  }

  Dory2MmEncoderConfig cfg_{};
  bool initialized_{false};
  Dory2VisionBackend active_vision_backend_{Dory2VisionBackend::Auto};
  bool pixtral_vision_ready_{false};
  bool pixtral_aql_ready_{false};
  bool gemma4_vision_ready_{false};
  bool gemma4_audio_ready_{false};

  Dory2MmProjector projector_;
  Dory2MediaEmbeddingLruCache media_lru_;
  gemma4::IngestToolRegistry ingest_tools_;
  ast::AstAudioTagger ast_tagger_;

  pixtral_vision::PixtralVisionConfig pixtral_cfg_{
      pixtral_vision::PixtralVisionConfig::DefaultNemoChonkNano()};
  MuseSafetensorsArchive pixtral_archive_;
  gemma4::Gemma4ModelArchive gemma4_archive_;
  std::array<uint8_t, 32> pixtral_weights_sha256_{};
  std::array<uint8_t, 32> gemma4_weights_sha256_{};

  // Optional synthetic lookup overrides for unit tests
  gemma4::TensorLookupFn synth_pixtral_lookup_;
  gemma4::TensorLookupFn synth_gemma4_lookup_;
  gemma4::Gemma4VisionConfig synth_g4_vcfg_{};
  gemma4::Gemma4AudioConfig synth_g4_acfg_{};
  int32_t synth_g4_text_dim_{1536};

  // Catalyst-AQL Pixtral state (shared with Dory2AqlEngine)
  Dory2AqlEngine* aql_engine_{nullptr};
  std::mutex aql_vis_mu_;
  catalyst::KfdBuffer vis_weights_slab_{};
  catalyst::KfdBuffer vis_scratch_slab_{};
  pixtral_vision::PixtralWeightsLayout vis_weights_{};
  pixtral_vision::PixtralScratchLayout vis_scratch_layout_{};

  const catalyst::AqlKernelInfo* k_vis_bf16_wmma64_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_rope2d_f32_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_rmsnorm_bf16_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_attn_hd128_f32_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_swiglu_bf16_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_gelu_tanh_bf16_{nullptr};
  const catalyst::AqlKernelInfo* k_vis_patch_merge_bf16_{nullptr};
};

}  // namespace kps::keel::dory2
