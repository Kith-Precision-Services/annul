// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit & invariant tests for Dory2MmProjector and dual-backend Dory2MmEncoder
// (`pixtral` vs `gemma4`, H=3072 invariants, cache-key isolation, padding/masking).

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "kps/keel/dory2_mm_encoder.hpp"
#include "kps/keel/dory2_mm_projector.hpp"

using namespace kps::keel;
using namespace kps::keel::dory2;

namespace {

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
  out.push_back(static_cast<uint8_t>(v & 0xffu));
}

void write_le16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
}

void write_le32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
  out.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
}

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 1u) ? ((crc >> 1u) ^ 0xedb88320u) : (crc >> 1u);
    }
  }
  return ~crc;
}

void append_png_chunk(std::vector<uint8_t>& png, const char tag[4], const std::vector<uint8_t>& data) {
  write_be32(png, static_cast<uint32_t>(data.size()));
  const size_t crc_start = png.size();
  png.insert(png.end(), tag, tag + 4);
  png.insert(png.end(), data.begin(), data.end());
  const uint32_t crc = crc32_ieee(png.data() + crc_start, 4u + data.size());
  write_be32(png, crc);
}

std::vector<uint8_t> build_test_png_rgb(uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb24) {
  std::vector<uint8_t> raw;
  const size_t stride = static_cast<size_t>(w) * 3u;
  raw.reserve(static_cast<size_t>(h) * (1u + stride));
  for (uint32_t y = 0; y < h; ++y) {
    raw.push_back(0u);
    const uint8_t* row = rgb24.data() + static_cast<size_t>(y) * stride;
    raw.insert(raw.end(), row, row + stride);
  }
  std::vector<uint8_t> zstream = {0x78u, 0x01u};
  size_t off = 0;
  while (off < raw.size()) {
    const uint16_t chunk = static_cast<uint16_t>(std::min<size_t>(65535u, raw.size() - off));
    const uint8_t bfinal = (off + chunk == raw.size()) ? 1u : 0u;
    zstream.push_back(bfinal);
    write_le16(zstream, chunk);
    write_le16(zstream, static_cast<uint16_t>(chunk ^ 0xffffu));
    zstream.insert(zstream.end(), raw.begin() + off, raw.begin() + off + chunk);
    off += chunk;
  }
  write_be32(zstream, gemma4::detail::adler32_compute(raw));

  std::vector<uint8_t> png = {0x89u, 0x50u, 0x4eu, 0x47u, 0x0du, 0x0au, 0x1au, 0x0au};
  std::vector<uint8_t> ihdr;
  write_be32(ihdr, w);
  write_be32(ihdr, h);
  ihdr.push_back(8u);
  ihdr.push_back(2u);
  ihdr.push_back(0u);
  ihdr.push_back(0u);
  ihdr.push_back(0u);
  append_png_chunk(png, "IHDR", ihdr);
  append_png_chunk(png, "IDAT", zstream);
  append_png_chunk(png, "IEND", {});
  return png;
}

std::vector<uint8_t> build_test_wav_pcm16(uint32_t sample_rate,
                                          uint16_t channels,
                                          uint32_t num_frames,
                                          float freq_hz) {
  std::vector<uint8_t> wav;
  const uint32_t data_bytes = num_frames * channels * 2u;
  wav.insert(wav.end(), {'R', 'I', 'F', 'F'});
  write_le32(wav, 36u + data_bytes);
  wav.insert(wav.end(), {'W', 'A', 'V', 'E'});
  wav.insert(wav.end(), {'f', 'm', 't', ' '});
  write_le32(wav, 16u);
  write_le16(wav, 1u);
  write_le16(wav, channels);
  write_le32(wav, sample_rate);
  write_le32(wav, sample_rate * channels * 2u);
  write_le16(wav, static_cast<uint16_t>(channels * 2u));
  write_le16(wav, 16u);
  wav.insert(wav.end(), {'d', 'a', 't', 'a'});
  write_le32(wav, data_bytes);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (uint32_t i = 0; i < num_frames; ++i) {
    const double s = 0.5 * std::sin(kTwoPi * freq_hz * static_cast<double>(i) / sample_rate);
    const int16_t q = static_cast<int16_t>(std::llround(s * 32767.0));
    for (uint16_t c = 0; c < channels; ++c) write_le16(wav, static_cast<uint16_t>(q));
  }
  return wav;
}

std::vector<float> det_weights(size_t n, uint32_t seed, float scale) {
  std::vector<float> out(n);
  uint32_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(static_cast<int32_t>(s) >> 8) / 8388608.0f;
    out[i] = u * scale;
  }
  return out;
}

struct SyntheticMmStore {
  std::unordered_map<std::string, std::vector<uint8_t>> storage;
  std::unordered_map<std::string, gemma4::MmTensorView> views;

  void add_bf16(const std::string& name,
                const std::vector<float>& vals,
                std::array<uint64_t, 4> dims = {1, 1, 1, 1},
                uint32_t ndim = 1) {
    std::vector<uint8_t> raw(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
      quant::store_le16(raw.data() + i * 2u, quant::f32_to_bf16(vals[i]));
    }
    auto& buf = storage[name];
    buf = std::move(raw);
    views[name] = gemma4::MmTensorView{buf.data(), buf.size(), VellumQuantFormat::BF16, dims, ndim};
  }

  void add_scalar_bf16(const std::string& name, float val) {
    add_bf16(name, {val}, {1, 1, 1, 1}, 0);
  }

  gemma4::TensorLookupFn lookup_fn() const {
    return [this](std::string_view name, gemma4::MmTensorView& out) -> bool {
      auto it = views.find(std::string(name));
      if (it == views.end()) return false;
      out = it->second;
      return true;
    };
  }
};

std::array<uint8_t, 32> make_sha(uint8_t seed) {
  std::array<uint8_t, 32> out{};
  for (size_t i = 0; i < 32u; ++i) out[i] = static_cast<uint8_t>(seed + i * 11u);
  return out;
}

void test_projector_bridge_and_checkpoint() {
  // 1. DeterministicBridge: 1536 -> 3072 orthogonal paired expansion preserves L2 norm exactly.
  {
    Dory2MmProjector proj;
    proj.init_deterministic_bridge(0.0f);
    assert(proj.mode() == Dory2ProjectorMode::DeterministicBridge);

    const std::vector<float> in = det_weights(2u * 1536u, 77u, 1.0f);
    std::vector<float> out;
    std::string err;
    assert(proj.project(gemma4::MediaKind::Image, in, 2u, 1536u, out, err));
    assert(out.size() == 2u * 3072u);

    for (uint32_t t = 0; t < 2u; ++t) {
      double norm_in = 0.0, norm_out = 0.0;
      for (uint32_t d = 0; d < 1536u; ++d) {
        const double v = in[t * 1536u + d];
        norm_in += v * v;
      }
      for (uint32_t d = 0; d < 3072u; ++d) {
        const double v = out[t * 3072u + d];
        norm_out += v * v;
      }
      assert(std::fabs(std::sqrt(norm_in) - std::sqrt(norm_out)) < 1e-4);
    }

    // 3072 -> 3072 identity with target_rms=0.0, and RMS scaling with target_rms=0.5.
    const std::vector<float> in3072 = det_weights(3072u, 88u, 1.0f);
    std::vector<float> out_id;
    assert(proj.project(gemma4::MediaKind::Image, in3072, 1u, 3072u, out_id, err));
    assert(out_id == in3072);

    Dory2MmProjector proj_rms;
    proj_rms.init_deterministic_bridge(0.5f);
    assert(proj.projector_sha256() != proj_rms.projector_sha256());
    std::vector<float> out_scaled;
    assert(proj_rms.project(gemma4::MediaKind::Image, in3072, 1u, 3072u, out_scaled, err));
    double ss = 0.0;
    for (float v : out_scaled) ss += static_cast<double>(v) * v;
    const double eff_rms = std::sqrt(ss / 3072.0);
    assert(std::fabs(eff_rms - 0.5) < 1e-4);

    // Fail-closed on non-finite and size mismatch.
    std::vector<float> bad = in;
    bad[19] = std::numeric_limits<float>::infinity();
    assert(!proj.project(gemma4::MediaKind::Image, bad, 2u, 1536u, out, err));
    assert(!proj.project(gemma4::MediaKind::Image, in, 2u, 768u, out, err));
  }

  // 2. CheckpointWeights: 1-layer vision + 2-layer GELU MLP audio + norm.weight.
  {
    struct TensorEntry { std::vector<float> v; std::vector<int64_t> s; };
    std::map<std::string, TensorEntry> ckpt;
    ckpt["mm_vision_projector.linear.weight"] = {det_weights(3072u * 1536u, 11u, 0.02f), {3072, 1536}};
    ckpt["mm_vision_projector.linear.bias"] = {std::vector<float>(3072u, 0.01f), {3072}};
    ckpt["mm_audio_projector.norm.weight"] = {std::vector<float>(1536u, 1.0f), {1536}};
    ckpt["mm_audio_projector.w_in.weight"] = {det_weights(128u * 1536u, 12u, 0.02f), {128, 1536}};
    ckpt["mm_audio_projector.w_in.bias"] = {std::vector<float>(128u, 0.0f), {128}};
    ckpt["mm_audio_projector.w_out.weight"] = {det_weights(3072u * 128u, 13u, 0.02f), {3072, 128}};
    ckpt["mm_audio_projector.w_out.bias"] = {std::vector<float>(3072u, -0.02f), {3072}};

    auto fetcher = [&](std::string_view name, std::vector<float>& vals,
                       std::vector<int64_t>& shape, std::string&) -> bool {
      auto it = ckpt.find(std::string(name));
      if (it == ckpt.end()) return false;
      vals = it->second.v;
      shape = it->second.s;
      return true;
    };

    Dory2MmProjector proj;
    std::string err;
    assert(proj.load_from_fetcher(fetcher, 0.0f, err));
    assert(proj.mode() == Dory2ProjectorMode::CheckpointWeights);
    assert(proj.has_vision_weights() && proj.has_audio_weights());

    const std::vector<float> in = det_weights(2u * 1536u, 99u, 0.5f);
    std::vector<float> v_out, a_out;
    assert(proj.project(gemma4::MediaKind::Image, in, 2u, 1536u, v_out, err));
    assert(proj.project(gemma4::MediaKind::Audio, in, 2u, 1536u, a_out, err));
    assert(v_out.size() == 2u * 3072u && a_out.size() == 2u * 3072u);
    for (float v : v_out) assert(std::isfinite(v));
    for (float v : a_out) assert(std::isfinite(v));

    // Wrong src_dim fails closed.
    assert(!proj.project(gemma4::MediaKind::Image, det_weights(2u * 1024u, 1u, 0.1f), 2u, 1024u, v_out, err));
  }
}

void build_synthetic_pixtral(
    SyntheticMmStore& store,
    pixtral_vision::PixtralVisionConfig& pcfg) {
  pcfg = pixtral_vision::PixtralVisionConfig::DefaultNemoChonkNano();
  pcfg.hidden_size = 64;
  pcfg.intermediate_size = 128;
  pcfg.num_layers = 1;
  pcfg.num_heads = 2;
  pcfg.head_dim = 32;
  pcfg.patch_size = 8;
  pcfg.spatial_merge_size = 2;
  pcfg.image_size = 128;
  pcfg.text_hidden_size = 3072;

  const int32_t D = pcfg.hidden_size;
  const int32_t F = pcfg.intermediate_size;
  const int32_t TD = pcfg.text_hidden_size;
  const int32_t pdim = pcfg.patch_dim();
  const int32_t mdim = pcfg.merged_hidden_size();

  store.add_bf16("vision_encoder.patch_conv.weight", det_weights(D * pdim, 1u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(pdim), 1, 1}, 2);
  store.add_bf16("vision_encoder.ln_pre.weight", std::vector<float>(D, 1.0f));
  store.add_bf16("pre_mm_projector_norm.weight", std::vector<float>(D, 1.0f));
  store.add_bf16("patch_merger.merging_layer.weight", det_weights(D * mdim, 2u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(mdim), 1, 1}, 2);
  store.add_bf16("vision_language_adapter.w_in.weight", det_weights(TD * D, 3u, 0.03f),
                 {static_cast<uint64_t>(TD), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16("vision_language_adapter.w_out.weight", det_weights(TD * TD, 4u, 0.01f),
                 {static_cast<uint64_t>(TD), static_cast<uint64_t>(TD), 1, 1}, 2);

  const std::string p = "vision_encoder.transformer.layers.0.";
  store.add_bf16(p + "attention_norm.weight", std::vector<float>(D, 1.0f));
  store.add_bf16(p + "attention.wq.weight", det_weights(D * D, 5u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16(p + "attention.wk.weight", det_weights(D * D, 6u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16(p + "attention.wv.weight", det_weights(D * D, 7u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16(p + "attention.wo.weight", det_weights(D * D, 8u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16(p + "ffn_norm.weight", std::vector<float>(D, 1.0f));
  store.add_bf16(p + "feed_forward.w1.weight", det_weights(F * D, 9u, 0.04f),
                 {static_cast<uint64_t>(F), static_cast<uint64_t>(D), 1, 1}, 2);
  store.add_bf16(p + "feed_forward.w2.weight", det_weights(D * F, 10u, 0.04f),
                 {static_cast<uint64_t>(D), static_cast<uint64_t>(F), 1, 1}, 2);
  store.add_bf16(p + "feed_forward.w3.weight", det_weights(F * D, 11u, 0.04f),
                 {static_cast<uint64_t>(F), static_cast<uint64_t>(D), 1, 1}, 2);
}

void build_synthetic_gemma4(
    SyntheticMmStore& store,
    gemma4::Gemma4VisionConfig& vcfg,
    gemma4::Gemma4AudioConfig& acfg,
    int32_t& text_dim) {
  vcfg = gemma4::Gemma4VisionConfig{};
  vcfg.hidden_size = 64;
  vcfg.intermediate_size = 128;
  vcfg.num_hidden_layers = 1;
  vcfg.num_attention_heads = 2;
  vcfg.num_key_value_heads = 2;
  vcfg.head_dim = 32;
  vcfg.patch_size = 16;
  vcfg.pooling_kernel_size = 3;
  vcfg.default_output_length = 8;
  vcfg.position_embedding_size = 64;
  vcfg.use_clipped_linears = true;

  acfg = gemma4::Gemma4AudioConfig{};
  acfg.hidden_size = 128;
  acfg.intermediate_size = 512;
  acfg.num_hidden_layers = 1;
  acfg.num_attention_heads = 2;
  acfg.head_dim = 64;
  acfg.output_proj_dims = 1536;
  acfg.subsampling_conv_channels = {16, 4};
  acfg.mel_bins = 128;
  acfg.use_clipped_linears = true;

  text_dim = 1536;

  auto add_clip = [&](const std::string& pfx, size_t out_d, size_t in_d, uint32_t seed) {
    store.add_bf16(pfx + ".linear.weight", det_weights(out_d * in_d, seed, 0.04f));
    store.add_scalar_bf16(pfx + ".input_min", -8.0f);
    store.add_scalar_bf16(pfx + ".input_max", 8.0f);
    store.add_scalar_bf16(pfx + ".output_min", -8.0f);
    store.add_scalar_bf16(pfx + ".output_max", 8.0f);
  };

  const uint32_t patch_dim = 16u * 16u * 3u;
  store.add_bf16("model.vision_tower.patch_embedder.input_proj.weight",
                 det_weights(64u * patch_dim, 21u, 0.04f));
  store.add_bf16("model.vision_tower.patch_embedder.position_embedding_table",
                 det_weights(2u * 64u * 64u, 22u, 0.08f));
  store.add_bf16("model.embed_vision.embedding_projection.weight",
                 det_weights(static_cast<size_t>(text_dim) * 64u, 23u, 0.03f));

  {
    const std::string p = "model.vision_tower.encoder.layers.0";
    store.add_bf16(p + ".input_layernorm.weight", std::vector<float>(64u, 1.0f));
    add_clip(p + ".self_attn.q_proj", 64u, 64u, 30u);
    add_clip(p + ".self_attn.k_proj", 64u, 64u, 31u);
    add_clip(p + ".self_attn.v_proj", 64u, 64u, 32u);
    add_clip(p + ".self_attn.o_proj", 64u, 64u, 33u);
    store.add_bf16(p + ".self_attn.q_norm.weight", std::vector<float>(32u, 1.0f));
    store.add_bf16(p + ".self_attn.k_norm.weight", std::vector<float>(32u, 1.0f));
    store.add_bf16(p + ".post_attention_layernorm.weight", std::vector<float>(64u, 1.0f));
    store.add_bf16(p + ".pre_feedforward_layernorm.weight", std::vector<float>(64u, 1.0f));
    add_clip(p + ".mlp.gate_proj", 128u, 64u, 34u);
    add_clip(p + ".mlp.up_proj", 128u, 64u, 35u);
    add_clip(p + ".mlp.down_proj", 64u, 128u, 36u);
    store.add_bf16(p + ".post_feedforward_layernorm.weight", std::vector<float>(64u, 1.0f));
  }

  store.add_bf16("model.audio_tower.subsample_conv_projection.layer0.conv.weight",
                 det_weights(16u * 9u, 41u, 0.04f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer0.norm.weight",
                 std::vector<float>(16u, 1.0f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer1.conv.weight",
                 det_weights(4u * 16u * 9u, 42u, 0.04f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer1.norm.weight",
                 std::vector<float>(4u, 1.0f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
                 det_weights(128u * 128u, 43u, 0.04f));
  store.add_bf16("model.audio_tower.output_proj.weight",
                 det_weights(static_cast<size_t>(text_dim) * 128u, 44u, 0.03f));
  store.add_bf16("model.audio_tower.output_proj.bias",
                 std::vector<float>(static_cast<size_t>(text_dim), 0.01f));
  store.add_bf16("model.embed_audio.embedding_projection.weight",
                 det_weights(static_cast<size_t>(text_dim) * static_cast<size_t>(text_dim), 45u, 0.02f));

  {
    const std::string p = "model.audio_tower.layers.0";
    for (const char* ff : {"feed_forward1", "feed_forward2"}) {
      const std::string fp = p + "." + ff;
      store.add_bf16(fp + ".pre_layer_norm.weight", std::vector<float>(128u, 1.0f));
      add_clip(fp + ".ffw_layer_1", 512u, 128u, 50u);
      add_clip(fp + ".ffw_layer_2", 128u, 512u, 51u);
      store.add_bf16(fp + ".post_layer_norm.weight", std::vector<float>(128u, 1.0f));
    }
    store.add_bf16(p + ".norm_pre_attn.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".self_attn.q_proj", 128u, 128u, 52u);
    add_clip(p + ".self_attn.k_proj", 128u, 128u, 53u);
    add_clip(p + ".self_attn.v_proj", 128u, 128u, 54u);
    add_clip(p + ".self_attn.post", 128u, 128u, 55u);
    store.add_bf16(p + ".self_attn.relative_k_proj.weight", det_weights(128u * 128u, 56u, 0.03f));
    store.add_bf16(p + ".self_attn.per_dim_scale", std::vector<float>(64u, 0.0f));
    store.add_bf16(p + ".norm_post_attn.weight", std::vector<float>(128u, 1.0f));
    store.add_bf16(p + ".lconv1d.pre_layer_norm.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".lconv1d.linear_start", 256u, 128u, 57u);
    store.add_bf16(p + ".lconv1d.depthwise_conv1d.weight", det_weights(128u * 5u, 58u, 0.04f));
    store.add_bf16(p + ".lconv1d.conv_norm.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".lconv1d.linear_end", 128u, 128u, 59u);
    store.add_bf16(p + ".norm_out.weight", std::vector<float>(128u, 1.0f));
  }
}

void test_dual_backend_encoder_and_cache_isolation() {
  Dory2VisionBackend vb = Dory2VisionBackend::Auto;
  assert(parse_dory2_vision_backend("auto", vb) && vb == Dory2VisionBackend::Auto);
  assert(parse_dory2_vision_backend("pixtral", vb) && vb == Dory2VisionBackend::Pixtral);
  assert(parse_dory2_vision_backend("gemma4", vb) && vb == Dory2VisionBackend::Gemma4);
  assert(!parse_dory2_vision_backend("unknown_tower", vb));

  SyntheticMmStore pix_store, g4_store;
  pixtral_vision::PixtralVisionConfig pcfg;
  gemma4::Gemma4VisionConfig g4_vcfg;
  gemma4::Gemma4AudioConfig g4_acfg;
  int32_t g4_text_dim = 1536;
  build_synthetic_pixtral(pix_store, pcfg);
  build_synthetic_gemma4(g4_store, g4_vcfg, g4_acfg, g4_text_dim);

  const auto pix_sha = make_sha(0xA1u);
  const auto g4_sha = make_sha(0xB2u);
  Dory2MmProjector proj;
  proj.init_deterministic_bridge(0.0f);

  // Fail-closed precedence tests.
  {
    Dory2MmEncoder enc;
    Dory2MmEncoderConfig cfg;
    cfg.vision_backend = Dory2VisionBackend::Pixtral;
    std::string err;
    assert(!enc.init_synthetic_for_test(
        cfg, nullptr, pcfg, pix_sha, g4_store.lookup_fn(), g4_vcfg, g4_acfg, g4_text_dim,
        g4_sha, proj, err));

    cfg.vision_backend = Dory2VisionBackend::Gemma4;
    assert(!enc.init_synthetic_for_test(
        cfg, pix_store.lookup_fn(), pcfg, pix_sha, nullptr, g4_vcfg, g4_acfg, g4_text_dim,
        g4_sha, proj, err));
  }

  // Test PNG payload (32x32 RGB).
  std::vector<uint8_t> rgb(32u * 32u * 3u);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 29u + 5u) & 0xffu);
  const auto png = build_test_png_rgb(32u, 32u, rgb);
  gemma4::MediaInputPayload img_pl;
  img_pl.kind = gemma4::MediaKind::Image;
  img_pl.format = "png";
  img_pl.bytes = png;

  // Test WAV payload (0.5s @ 16 kHz).
  const auto wav = build_test_wav_pcm16(16000u, 1u, 8000u, 440.0f);
  gemma4::MediaInputPayload aud_pl;
  aud_pl.kind = gemma4::MediaKind::Audio;
  aud_pl.format = "wav";
  aud_pl.bytes = wav;

  // Auto mode selects Pixtral when both Pixtral and Gemma-4 are loaded, while raw audio uses Gemma-4!
  std::vector<float> pix_emb, g4_emb, aud_emb;
  uint32_t pix_soft = 0, g4_soft = 0, aud_soft = 0;
  std::array<uint8_t, 32> pix_csha{}, pix_psha{}, g4_csha{}, g4_psha{};
  {
    Dory2MmEncoder enc_auto;
    Dory2MmEncoderConfig cfg;
    cfg.vision_backend = Dory2VisionBackend::Auto;
    cfg.pixtral_max_image_tokens = 16;
    std::string err;
    assert(enc_auto.init_synthetic_for_test(
        cfg, pix_store.lookup_fn(), pcfg, pix_sha,
        g4_store.lookup_fn(), g4_vcfg, g4_acfg, g4_text_dim, g4_sha, proj, err));
    assert(enc_auto.vision_ready() && enc_auto.audio_ready());
    assert(enc_auto.vision_backend_id() == "pixtral");
    assert(enc_auto.encoder_weights_sha256() == pix_sha);
    assert(enc_auto.audio_weights_sha256() == g4_sha);

    int hst = 0;
    assert(enc_auto.encode_image(img_pl, 0u, pix_emb, pix_soft, pix_csha, pix_psha, hst, err));
    assert(hst == 200 && pix_soft > 0u && pix_soft <= 16u);
    assert(pix_emb.size() == static_cast<size_t>(pix_soft) * 3072u);
    for (float v : pix_emb) assert(std::isfinite(v));
    assert(enc_auto.media_lru_entries() == 1u);

    // Second image encode hits LRU cleanly.
    std::vector<float> pix_emb_hit;
    uint32_t pix_soft_hit = 0;
    assert(enc_auto.encode_image(img_pl, 0u, pix_emb_hit, pix_soft_hit, pix_csha, pix_psha, hst, err));
    assert(pix_soft_hit == pix_soft && pix_emb_hit == pix_emb);
    assert(enc_auto.media_lru_entries() == 1u);

    // Audio encode projects 1536 -> 3072 cleanly and enters LRU.
    std::array<uint8_t, 32> aud_csha{}, aud_psha{};
    if (!enc_auto.encode_audio(aud_pl, aud_emb, aud_soft, aud_csha, aud_psha, hst, err)) {
      std::cerr << "encode_audio failed hst=" << hst << " err=" << err << "\n";
      assert(false);
    }
    assert(hst == 200 && aud_soft > 0u);
    assert(aud_emb.size() == static_cast<size_t>(aud_soft) * 3072u);
    for (float v : aud_emb) assert(std::isfinite(v));
    assert(enc_auto.media_lru_entries() == 2u);
  }

  // Explicit Gemma-4 backend produces H=3072 via Gemma-4 staged encoder + projector, isolated from Pixtral!
  {
    Dory2MmEncoder enc_g4;
    Dory2MmEncoderConfig cfg;
    cfg.vision_backend = Dory2VisionBackend::Gemma4;
    std::string err;
    assert(enc_g4.init_synthetic_for_test(
        cfg, pix_store.lookup_fn(), pcfg, pix_sha,
        g4_store.lookup_fn(), g4_vcfg, g4_acfg, g4_text_dim, g4_sha, proj, err));
    assert(enc_g4.vision_backend_id() == "gemma4");
    assert(enc_g4.encoder_weights_sha256() == g4_sha);

    int hst = 0;
    assert(enc_g4.encode_image(img_pl, 16u, g4_emb, g4_soft, g4_csha, g4_psha, hst, err));
    assert(hst == 200 && g4_soft > 0u && g4_emb.size() == static_cast<size_t>(g4_soft) * 3072u);
    for (float v : g4_emb) assert(std::isfinite(v));
    assert(g4_csha == pix_csha);
    assert(g4_emb != pix_emb);
  }

  // Verify Dory2MediaEmbeddingLruCache isolates Pixtral vs Gemma4 on identical content/preproc hashes.
  {
    Dory2MediaEmbeddingLruCache shared_lru(64u * 1024u * 1024u, 16u);
    const auto psha = make_sha(0x33u);
    const auto proj_sha = proj.projector_sha256();
    const uint32_t rms_bits = proj.effective_rms_bits();
    shared_lru.put(gemma4::MediaKind::Image, pix_csha, psha, "pixtral", pix_sha, proj_sha,
                   rms_bits, pix_soft, pix_emb);
    shared_lru.put(gemma4::MediaKind::Image, pix_csha, psha, "gemma4", g4_sha, proj_sha,
                   rms_bits, g4_soft, g4_emb);

    std::vector<float> out;
    uint32_t out_soft = 0;
    assert(shared_lru.get(gemma4::MediaKind::Image, pix_csha, psha, "pixtral", pix_sha,
                          proj_sha, rms_bits, out, out_soft));
    assert(out_soft == pix_soft && out == pix_emb);

    assert(shared_lru.get(gemma4::MediaKind::Image, pix_csha, psha, "gemma4", g4_sha,
                          proj_sha, rms_bits, out, out_soft));
    assert(out_soft == g4_soft && out == g4_emb);
  }
}

void test_gemma4_padding_invariance_through_projector() {
  SyntheticMmStore g4_store;
  gemma4::Gemma4VisionConfig g4_vcfg;
  gemma4::Gemma4AudioConfig g4_acfg;
  int32_t g4_text_dim = 1536;
  build_synthetic_gemma4(g4_store, g4_vcfg, g4_acfg, g4_text_dim);

  gemma4::ImageBuffer img;
  img.width = 96;
  img.height = 48;
  img.rgb_f32.resize(96u * 48u * 3u);
  for (size_t i = 0; i < img.rgb_f32.size(); ++i) {
    img.rgb_f32[i] = static_cast<float>((i * 19u) % 251u) / 250.0f;
  }
  const auto csha = gemma4::sha256_bytes({});
  int status = 0;
  std::string err;

  gemma4::VisionPreprocConfig pcfg_unpad;
  pcfg_unpad.target_output_length = 4;
  pcfg_unpad.pad_to_max_patches = false;
  gemma4::PreprocessedImage pp_unpad;
  assert(gemma4::preprocess_image_buffer(img, csha, pcfg_unpad, pp_unpad, status, err));

  gemma4::VisionPreprocConfig pcfg_pad = pcfg_unpad;
  pcfg_pad.pad_to_max_patches = true;
  gemma4::PreprocessedImage pp_pad;
  assert(gemma4::preprocess_image_buffer(img, csha, pcfg_pad, pp_pad, status, err));

  std::vector<float> raw_unpad, raw_pad;
  assert(gemma4::Gemma4VisionEncoder::encode_staged(
      g4_store.lookup_fn(), g4_vcfg, g4_text_dim, pp_unpad, raw_unpad, err));
  assert(gemma4::Gemma4VisionEncoder::encode_staged(
      g4_store.lookup_fn(), g4_vcfg, g4_text_dim, pp_pad, raw_pad, err));

  Dory2MmProjector proj;
  proj.init_deterministic_bridge(0.0f);
  std::vector<float> proj_unpad, proj_pad;
  assert(proj.project(gemma4::MediaKind::Image, raw_unpad, pp_unpad.num_soft_tokens,
                      static_cast<uint32_t>(g4_text_dim), proj_unpad, err));
  assert(proj.project(gemma4::MediaKind::Image, raw_pad, pp_pad.num_soft_tokens,
                      static_cast<uint32_t>(g4_text_dim), proj_pad, err));
  assert(proj_unpad.size() == pp_unpad.num_soft_tokens * 3072u);
  for (size_t i = 0; i < proj_unpad.size(); ++i) {
    assert(std::fabs(proj_unpad[i] - proj_pad[i]) < 1e-4f);
  }
}

}  // namespace

int main() {
  test_projector_bridge_and_checkpoint();
  test_dual_backend_encoder_and_cache_isolation();
  test_gemma4_padding_invariance_through_projector();
  std::cout << "annul_dory2_mm_encoder_test: PASS\n";
  return 0;
}
