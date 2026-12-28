// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#include "kps/keel/gemma4_audio.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
#include "kps/keel/gemma4_cuda_runtime.hpp"
#endif

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::gemma4;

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

// Builds a valid RGB PNG using RFC 1950 zlib stored blocks and optional scanline filter.
std::vector<uint8_t> build_test_png_rgb(uint32_t w, uint32_t h,
                                        const std::vector<uint8_t>& rgb24,
                                        uint8_t filter_type = 0u) {
  std::vector<uint8_t> raw;
  const size_t stride = static_cast<size_t>(w) * 3u;
  raw.reserve(static_cast<size_t>(h) * (1u + stride));
  for (uint32_t y = 0; y < h; ++y) {
    raw.push_back(filter_type);
    const uint8_t* row = rgb24.data() + static_cast<size_t>(y) * stride;
    const uint8_t* prev = (y > 0) ? (rgb24.data() + static_cast<size_t>(y - 1u) * stride) : nullptr;
    for (size_t i = 0; i < stride; ++i) {
      const uint8_t a = (i >= 3u) ? row[i - 3u] : 0u;
      const uint8_t b = prev ? prev[i] : 0u;
      const uint8_t c = (prev && i >= 3u) ? prev[i - 3u] : 0u;
      uint8_t filt = row[i];
      if (filter_type == 1u) filt = static_cast<uint8_t>(row[i] - a);
      else if (filter_type == 2u) filt = static_cast<uint8_t>(row[i] - b);
      else if (filter_type == 3u) filt = static_cast<uint8_t>(row[i] - ((static_cast<uint32_t>(a) + b) >> 1u));
      else if (filter_type == 4u) filt = static_cast<uint8_t>(row[i] - detail::paeth_predictor(a, b, c));
      raw.push_back(filt);
    }
  }

  std::vector<uint8_t> zstream;
  zstream.push_back(0x78u);
  zstream.push_back(0x01u);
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
  write_be32(zstream, detail::adler32_compute(raw));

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
    for (uint16_t c = 0; c < channels; ++c) {
      write_le16(wav, static_cast<uint16_t>(q));
    }
  }
  return wav;
}

std::string encode_base64(std::span<const uint8_t> bytes) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < bytes.size(); i += 3u) {
    const uint32_t b0 = bytes[i];
    const uint32_t b1 = (i + 1u < bytes.size()) ? bytes[i + 1u] : 0u;
    const uint32_t b2 = (i + 2u < bytes.size()) ? bytes[i + 2u] : 0u;
    const uint32_t tri = (b0 << 16u) | (b1 << 8u) | b2;
    out.push_back(kTab[(tri >> 18u) & 63u]);
    out.push_back(kTab[(tri >> 12u) & 63u]);
    out.push_back((i + 1u < bytes.size()) ? kTab[(tri >> 6u) & 63u] : '=');
    out.push_back((i + 2u < bytes.size()) ? kTab[tri & 63u] : '=');
  }
  return out;
}

struct SyntheticTensorStore {
  std::unordered_map<std::string, std::vector<uint8_t>> storage;
  std::unordered_map<std::string, MmTensorView> views;

  void add_bf16(const std::string& name, const std::vector<float>& vals, std::array<uint64_t, 4> dims = {1, 1, 1, 1}, uint32_t ndim = 1) {
    std::vector<uint8_t> raw(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
      quant::store_le16(raw.data() + i * 2u, quant::f32_to_bf16(vals[i]));
    }
    auto& buf = storage[name];
    buf = std::move(raw);
    views[name] = MmTensorView{buf.data(), buf.size(), VellumQuantFormat::BF16, dims, ndim};
  }

  void add_scalar_bf16(const std::string& name, float val) {
    add_bf16(name, {val}, {1, 1, 1, 1}, 0);
  }

  TensorLookupFn lookup_fn() const {
    return [this](std::string_view name, MmTensorView& out) -> bool {
      auto it = views.find(std::string(name));
      if (it == views.end()) return false;
      out = it->second;
      return true;
    };
  }
};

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

void test_sha256_and_base64_and_codecs() {
  const auto empty_h = sha256_hex({});
  assert(empty_h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  const uint8_t abc[] = {'a', 'b', 'c'};
  assert(sha256_hex(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const std::vector<uint8_t> raw = {1, 2, 3, 4, 5, 250, 251};
  const std::string b64 = encode_base64(raw);
  std::vector<uint8_t> dec;
  std::string err;
  assert(decode_base64(b64, dec, err));
  assert(dec == raw);

  std::string mime;
  int status = 0;
  assert(decode_data_uri_or_base64("data:image/png;base64," + b64, mime, dec, status, err));
  assert(mime == "image/png" && dec == raw);

  assert(!decode_data_uri_or_base64("data:image/jpeg;base64," + b64, mime, dec, status, err));
  assert(status == 400 && err.find("Unsupported Media Codec") != std::string::npos);

  assert(!decode_data_uri_or_base64("data:audio/mp3;base64," + b64, mime, dec, status, err));
  assert(status == 400 && err.find("Unsupported Media Codec") != std::string::npos);
}

void test_png_and_vision_preproc() {
  // Test PNG with Paeth filter (type 4) and Sub filter (type 1).
  const uint32_t w = 24, h = 16;
  std::vector<uint8_t> rgb(w * h * 3u);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
  for (uint8_t ftype : {uint8_t{0}, uint8_t{1}, uint8_t{4}}) {
    const auto png = build_test_png_rgb(w, h, rgb, ftype);
    ImageBuffer img;
    int status = 0;
    std::string err;
    assert(decode_png_rgb(png, img, status, err));
    assert(img.width == w && img.height == h);
    for (size_t i = 0; i < rgb.size(); ++i) {
      assert(std::fabs(img.rgb_f32[i] - static_cast<float>(rgb[i]) / 255.0f) < 1e-6f);
    }
  }

  // Negative regression test: 1-bit flip in IHDR CRC-32 and IDAT CRC-32 must fail closed (400).
  {
    auto png_bad_ihdr = build_test_png_rgb(w, h, rgb, 0u);
    png_bad_ihdr[8u + 4u + 4u + 13u] ^= 0x01u;  // flip bit in IHDR CRC
    ImageBuffer img_bad;
    int st = 0;
    std::string e;
    assert(!decode_png_rgb(png_bad_ihdr, img_bad, st, e));
    assert(st == 400 && e.find("CRC") != std::string::npos);

    auto png_bad_idat = build_test_png_rgb(w, h, rgb, 0u);
    const size_t idat_crc_pos = png_bad_idat.size() - 12u - 1u;  // last byte before IEND
    png_bad_idat[idat_crc_pos] ^= 0x01u;
    assert(!decode_png_rgb(png_bad_idat, img_bad, st, e));
    assert(st == 400 && e.find("CRC") != std::string::npos);
  }

  // Fail closed on >4096x4096 image.
  MediaInputPayload bad_dim;
  bad_dim.kind = MediaKind::Image;
  bad_dim.format = "rgb24";
  bad_dim.width = 4097;
  bad_dim.height = 1;
  bad_dim.bytes.resize(4097u * 3u, 0u);
  PreprocessedImage pp_bad;
  int status = 0;
  std::string err;
  assert(!preprocess_image(bad_dim, pp_bad, status, err));
  assert(status == 400);

  // 256x256 square image with budget=280, patch=16, pool=3 -> 768x768 (2304 patches, 256 soft tokens!).
  MediaInputPayload sq;
  sq.kind = MediaKind::Image;
  sq.format = "rgb24";
  sq.width = 256;
  sq.height = 256;
  sq.bytes.assign(256u * 256u * 3u, 128u);
  PreprocessedImage pp_sq;
  assert(preprocess_image(sq, pp_sq, status, err, 280u));
  assert(pp_sq.grid_w == 16u && pp_sq.grid_h == 16u);
  assert(pp_sq.num_soft_tokens == 256u);
  assert(pp_sq.num_valid_patches == 2304u);
  assert(pp_sq.num_patches == 2520u);
  assert(pp_sq.pos_x[2303] == 47 && pp_sq.pos_y[2303] == 47);
  assert(pp_sq.pos_x[2304] == -1 && pp_sq.pos_y[2304] == -1);

  // Rectangular 320x160 (2:1) image -> grid_w > grid_h, num_soft_tokens <= 280.
  MediaInputPayload rect;
  rect.kind = MediaKind::Image;
  rect.format = "rgb24";
  rect.width = 320;
  rect.height = 160;
  rect.bytes.assign(320u * 160u * 3u, 64u);
  PreprocessedImage pp_rect;
  assert(preprocess_image(rect, pp_rect, status, err, 280u));
  assert(pp_rect.grid_w > pp_rect.grid_h);
  assert(pp_rect.num_soft_tokens == pp_rect.grid_w * pp_rect.grid_h);
  assert(pp_rect.num_soft_tokens <= 280u);
  assert(pp_rect.num_valid_patches == pp_rect.num_soft_tokens * 9u);
}

void test_vision_encoder_and_padding_invariance() {
  Gemma4VisionConfig vcfg{};
  vcfg.hidden_size = 128;
  vcfg.intermediate_size = 256;
  vcfg.num_hidden_layers = 2;
  vcfg.num_attention_heads = 2;
  vcfg.num_key_value_heads = 2;
  vcfg.head_dim = 64;
  vcfg.patch_size = 16;
  vcfg.pooling_kernel_size = 3;
  vcfg.default_output_length = 8;
  vcfg.position_embedding_size = 64;
  vcfg.use_clipped_linears = true;
  const int32_t text_dim = 192;

  SyntheticTensorStore store;
  const uint32_t patch_dim = 16u * 16u * 3u;
  store.add_bf16("model.vision_tower.patch_embedder.input_proj.weight",
                 det_weights(128u * patch_dim, 1u, 0.05f));
  store.add_bf16("model.vision_tower.patch_embedder.position_embedding_table",
                 det_weights(2u * 64u * 128u, 2u, 0.1f));
  store.add_bf16("model.embed_vision.embedding_projection.weight",
                 det_weights(static_cast<size_t>(text_dim) * 128u, 3u, 0.05f));

  auto add_clip = [&](const std::string& pfx, size_t out_d, size_t in_d, uint32_t seed) {
    store.add_bf16(pfx + ".linear.weight", det_weights(out_d * in_d, seed, 0.04f));
    store.add_scalar_bf16(pfx + ".input_min", -8.0f);
    store.add_scalar_bf16(pfx + ".input_max", 8.0f);
    store.add_scalar_bf16(pfx + ".output_min", -8.0f);
    store.add_scalar_bf16(pfx + ".output_max", 8.0f);
  };

  for (int i = 0; i < vcfg.num_hidden_layers; ++i) {
    const std::string p = "model.vision_tower.encoder.layers." + std::to_string(i);
    store.add_bf16(p + ".input_layernorm.weight", std::vector<float>(128, 1.0f));
    add_clip(p + ".self_attn.q_proj", 128, 128, 10u + i * 20u);
    add_clip(p + ".self_attn.k_proj", 128, 128, 11u + i * 20u);
    add_clip(p + ".self_attn.v_proj", 128, 128, 12u + i * 20u);
    add_clip(p + ".self_attn.o_proj", 128, 128, 13u + i * 20u);
    store.add_bf16(p + ".self_attn.q_norm.weight", std::vector<float>(64, 1.0f));
    store.add_bf16(p + ".self_attn.k_norm.weight", std::vector<float>(64, 1.0f));
    store.add_bf16(p + ".post_attention_layernorm.weight", std::vector<float>(128, 1.0f));
    store.add_bf16(p + ".pre_feedforward_layernorm.weight", std::vector<float>(128, 1.0f));
    add_clip(p + ".mlp.gate_proj", 256, 128, 14u + i * 20u);
    add_clip(p + ".mlp.up_proj", 256, 128, 15u + i * 20u);
    add_clip(p + ".mlp.down_proj", 128, 256, 16u + i * 20u);
    store.add_bf16(p + ".post_feedforward_layernorm.weight", std::vector<float>(128, 1.0f));
  }

  Gemma4VisionWeights vw;
  std::string err;
  assert(vw.bind(store.lookup_fn(), vcfg, text_dim, err));

  // Encode 96x48 rectangular image (2x1 soft tokens = 18 valid patches),
  // comparing unpadded (18 patches) vs padded (72 patches with (-1,-1) pad).
  ImageBuffer img;
  img.width = 96;
  img.height = 48;
  img.rgb_f32.resize(96u * 48u * 3u);
  for (size_t i = 0; i < img.rgb_f32.size(); ++i) {
    img.rgb_f32[i] = static_cast<float>((i * 19u) % 251u) / 250.0f;
  }
  const auto csha = sha256_bytes({});
  int status = 0;

  VisionPreprocConfig pcfg_unpad;
  pcfg_unpad.target_output_length = 4;  // ideal_gw=2.82->2, ideal_gh=1.41->1 => 2 soft tokens (18 valid, 36 padded)
  pcfg_unpad.pad_to_max_patches = false;
  PreprocessedImage pp_unpad;
  assert(preprocess_image_buffer(img, csha, pcfg_unpad, pp_unpad, status, err));
  assert(pp_unpad.num_soft_tokens == 2u && pp_unpad.num_patches == 18u);

  VisionPreprocConfig pcfg_pad = pcfg_unpad;
  pcfg_pad.pad_to_max_patches = true;
  PreprocessedImage pp_pad;
  assert(preprocess_image_buffer(img, csha, pcfg_pad, pp_pad, status, err));
  assert(pp_pad.num_soft_tokens == 2u && pp_pad.num_patches == 36u);

  Gemma4VisionEncoder enc(&vw);
  VisionScratchArena scratch;
  std::vector<float> emb_unpad, emb_pad;
  assert(enc.encode(pp_unpad, emb_unpad, err, &scratch));
  assert(enc.encode(pp_pad, emb_pad, err, &scratch));
  assert(scratch.attn_tile_scratch_bytes() < 2u * 1024u * 1024u);
  assert(emb_unpad.size() == 2u * static_cast<size_t>(text_dim));
  assert(emb_pad.size() == emb_unpad.size());

  float max_diff = 0.0f;
  for (size_t i = 0; i < emb_unpad.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(emb_unpad[i] - emb_pad[i]));
  }
  assert(max_diff < 1e-5f);

  // Staged layer-by-layer execution matches resident execution bit-for-bit and reduces peak weight bytes.
  std::vector<float> emb_staged;
  size_t vis_peak_bytes = 0u;
  assert(Gemma4VisionEncoder::encode_staged(store.lookup_fn(), vcfg, text_dim, pp_pad, emb_staged, err, &vis_peak_bytes, &scratch));
  assert(vis_peak_bytes < vw.total_weight_bytes());
  assert(scratch.attn_tile_scratch_bytes() < 2u * 1024u * 1024u);
  assert(emb_staged == emb_pad);

#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  if (const char* cubin_env = std::getenv("ANNUL_GEMMA4_CUDA_CUBIN"); cubin_env && *cubin_env) {
    kps::keel::catalyst_cuda::CudaRuntime cu_rt;
    kps::keel::catalyst_cuda::CudaModule cu_mod;
    kps::keel::gemma4_cuda::Gemma4CudaRuntime g4_cu;
    std::string cerr;
    if (cu_rt.init(0, cerr)) {
      assert(cu_rt.load_cubin_file(cubin_env, cu_mod, cerr));
      assert(g4_cu.init(&cu_rt, &cu_mod, cerr));
      mm_ops::MmGpuHooks hooks{};
      hooks.linear_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_linear_trampoline;
      hooks.vision_attn_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_vision_attn_trampoline;
      hooks.vision_layers_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_vision_layers_trampoline;
      hooks.ctx = &g4_cu;
      std::vector<float> emb_cuda_unpad, emb_cuda_pad;
      {
        mm_ops::ScopedMmGpuHooks scoped(&hooks);
        assert(enc.encode(pp_unpad, emb_cuda_unpad, err, &scratch));
        assert(enc.encode(pp_pad, emb_cuda_pad, err, &scratch));
      }
      float d_unpad = 0.0f, d_pad = 0.0f, d_pad_inv = 0.0f;
      for (size_t i = 0; i < emb_pad.size(); ++i) {
        d_unpad = std::max(d_unpad, std::fabs(emb_unpad[i] - emb_cuda_unpad[i]));
        d_pad = std::max(d_pad, std::fabs(emb_pad[i] - emb_cuda_pad[i]));
        d_pad_inv = std::max(d_pad_inv, std::fabs(emb_cuda_unpad[i] - emb_cuda_pad[i]));
      }
      std::cout << "  [CUDA VISION] unpad_diff=" << d_unpad << " pad_diff=" << d_pad
                << " pad_invariance=" << d_pad_inv << "\n";
      assert(d_unpad < 0.05f);
      assert(d_pad < 0.05f);
      assert(d_pad_inv < 0.02f);
      g4_cu.shutdown();
      cu_rt.unload_module(cu_mod);
      cu_rt.shutdown();
    }
  }
#endif
}

void test_audio_preproc_and_masked_encoder() {
  // 1.0 s 16 kHz stereo WAV -> mono 16 kHz -> 128-bin log-mel.
  const auto wav = build_test_wav_pcm16(16000u, 2u, 16000u, 440.0f);
  MediaInputPayload payload;
  payload.kind = MediaKind::Audio;
  payload.format = "wav";
  payload.bytes = wav;
  PreprocessedAudio pa;
  int status = 0;
  std::string err;
  assert(preprocess_audio(payload, pa, status, err));
  assert(pa.num_frames == 99u);  // (16000 - 320)/160 + 1 = 99
  assert(pa.num_valid_frames == 99u);
  assert(pa.num_tokens == 25u);  // ceil(99/4) = 25

  // 48 kHz WAV resample -> 16 kHz.
  const auto wav48 = build_test_wav_pcm16(48000u, 1u, 48000u, 440.0f);
  payload.bytes = wav48;
  PreprocessedAudio pa48;
  assert(preprocess_audio(payload, pa48, status, err));
  assert(pa48.num_frames == 99u && pa48.num_tokens == 25u);

  // Reject >1500 mel frames.
  AudioBuffer long_audio;
  long_audio.sample_rate = 16000u;
  long_audio.mono_f32.assign(16000u * 16u, 0.1f);
  PreprocessedAudio pa_long;
  assert(!preprocess_audio_buffer(long_audio, sha256_bytes({}), AudioPreprocConfig{}, pa_long, status, err));
  assert(status == 400);

  // Test Gemma4AudioEncoder with masked trailing frames:
  // 20 valid frames (5 soft tokens) vs 20 valid + 16 masked padding frames (36 total, STILL 5 soft tokens!).
  Gemma4AudioConfig acfg{};
  acfg.hidden_size = 128;
  acfg.intermediate_size = 512;
  acfg.num_hidden_layers = 2;
  acfg.num_attention_heads = 2;
  acfg.head_dim = 64;
  acfg.output_proj_dims = 192;
  acfg.subsampling_conv_channels = {16, 4};  // (16/4)*4 = 16? Wait: mel_bins=16 -> f2=4 -> 4*4=16!
  // Let's keep mel_bins=128 (f2=32): (16/4)*... wait: c1=4 -> 32*4 = 128 = hidden_size!
  acfg.mel_bins = 128;
  acfg.use_clipped_linears = true;
  const int32_t text_dim = 192;

  SyntheticTensorStore store;
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer0.conv.weight",
                 det_weights(16u * 9u, 101u, 0.05f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer0.norm.weight",
                 std::vector<float>(16u, 1.0f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer1.conv.weight",
                 det_weights(4u * 16u * 9u, 102u, 0.04f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.layer1.norm.weight",
                 std::vector<float>(4u, 1.0f));
  store.add_bf16("model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
                 det_weights(128u * 128u, 103u, 0.04f));
  store.add_bf16("model.audio_tower.output_proj.weight",
                 det_weights(192u * 128u, 104u, 0.04f));
  store.add_bf16("model.audio_tower.output_proj.bias",
                 std::vector<float>(192u, 0.01f));
  store.add_bf16("model.embed_audio.embedding_projection.weight",
                 det_weights(192u * 192u, 105u, 0.04f));

  auto add_clip = [&](const std::string& pfx, size_t out_d, size_t in_d, uint32_t seed) {
    store.add_bf16(pfx + ".linear.weight", det_weights(out_d * in_d, seed, 0.03f));
    store.add_scalar_bf16(pfx + ".input_min", -8.0f);
    store.add_scalar_bf16(pfx + ".input_max", 8.0f);
    store.add_scalar_bf16(pfx + ".output_min", -8.0f);
    store.add_scalar_bf16(pfx + ".output_max", 8.0f);
  };

  for (int i = 0; i < acfg.num_hidden_layers; ++i) {
    const std::string p = "model.audio_tower.layers." + std::to_string(i);
    for (const char* ff : {"feed_forward1", "feed_forward2"}) {
      const std::string fp = p + "." + ff;
      store.add_bf16(fp + ".pre_layer_norm.weight", std::vector<float>(128u, 1.0f));
      add_clip(fp + ".ffw_layer_1", 512u, 128u, 200u + i * 30u);
      add_clip(fp + ".ffw_layer_2", 128u, 512u, 201u + i * 30u);
      store.add_bf16(fp + ".post_layer_norm.weight", std::vector<float>(128u, 1.0f));
    }
    store.add_bf16(p + ".norm_pre_attn.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".self_attn.q_proj", 128u, 128u, 202u + i * 30u);
    add_clip(p + ".self_attn.k_proj", 128u, 128u, 203u + i * 30u);
    add_clip(p + ".self_attn.v_proj", 128u, 128u, 204u + i * 30u);
    add_clip(p + ".self_attn.post", 128u, 128u, 205u + i * 30u);
    store.add_bf16(p + ".self_attn.relative_k_proj.weight", det_weights(128u * 128u, 206u + i * 30u, 0.03f));
    store.add_bf16(p + ".self_attn.per_dim_scale", std::vector<float>(64u, 0.0f));
    store.add_bf16(p + ".norm_post_attn.weight", std::vector<float>(128u, 1.0f));
    store.add_bf16(p + ".lconv1d.pre_layer_norm.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".lconv1d.linear_start", 256u, 128u, 207u + i * 30u);
    store.add_bf16(p + ".lconv1d.depthwise_conv1d.weight", det_weights(128u * 5u, 208u + i * 30u, 0.05f));
    store.add_bf16(p + ".lconv1d.conv_norm.weight", std::vector<float>(128u, 1.0f));
    add_clip(p + ".lconv1d.linear_end", 128u, 128u, 209u + i * 30u);
    store.add_bf16(p + ".norm_out.weight", std::vector<float>(128u, 1.0f));
  }

  Gemma4AudioWeights aw;
  assert(aw.bind(store.lookup_fn(), acfg, text_dim, err));

  PreprocessedAudio a_unpad;
  a_unpad.num_frames = 20u;
  a_unpad.num_valid_frames = 20u;
  a_unpad.feature_mask.assign(20u, 1u);
  a_unpad.num_tokens = count_valid_audio_soft_tokens(a_unpad.feature_mask);
  assert(a_unpad.num_tokens == 5u);
  a_unpad.mel_features = det_weights(20u * 128u, 555u, 1.0f);

  PreprocessedAudio a_padded;
  a_padded.num_frames = 36u;
  a_padded.num_valid_frames = 20u;
  a_padded.feature_mask.assign(36u, 0u);
  for (size_t i = 0; i < 20u; ++i) a_padded.feature_mask[i] = 1u;
  a_padded.num_tokens = count_valid_audio_soft_tokens(a_padded.feature_mask);
  assert(a_padded.num_tokens == 5u);  // valid masked frames, NOT ceil(36/4)=9!
  a_padded.mel_features = a_unpad.mel_features;
  a_padded.mel_features.resize(36u * 128u, 9.9f);  // poison values in masked region

  Gemma4AudioEncoder aenc(&aw);
  AudioScratchArena ascratch;
  std::vector<float> out_unpad, out_padded;
  assert(aenc.encode(a_unpad, out_unpad, err, &ascratch));
  assert(aenc.encode(a_padded, out_padded, err, &ascratch));
  assert(ascratch.conv_arena_bytes() <= AudioScratchArena::kMaxConvArenaBytes);
  assert(out_unpad.size() == 5u * static_cast<size_t>(text_dim));
  assert(out_padded.size() == out_unpad.size());
  for (size_t i = 0; i < out_unpad.size(); ++i) {
    assert(std::isfinite(out_padded[i]));
    assert(std::fabs(out_unpad[i] - out_padded[i]) < 1e-4f);
  }

  // Staged layer-by-layer audio execution matches resident execution bit-for-bit and releases conv arena.
  std::vector<float> out_staged;
  size_t aud_peak_bytes = 0u;
  assert(Gemma4AudioEncoder::encode_staged(store.lookup_fn(), acfg, text_dim, a_padded, out_staged, err, &aud_peak_bytes, &ascratch));
  assert(aud_peak_bytes < aw.total_weight_bytes());
  assert(ascratch.conv_arena_bytes() == 0u);
  assert(out_staged == out_padded);
}

void test_optional_live_archive_bind() {
  const char* dir = std::getenv("ANNUL_GEMMA4_MODEL_DIR");
  if (!dir || dir[0] == '\0') return;
  Gemma4ModelArchive archive;
  std::string err;
  assert(archive.open(dir, err));
  Gemma4VisionWeights vw;
  assert(vw.bind(archive, err));
  Gemma4AudioWeights aw;
  assert(aw.bind(archive, err));

  const char* run_live = std::getenv("ANNUL_GEMMA4_RUN_LIVE_ENCODE");
  if (!run_live || std::strcmp(run_live, "1") != 0) return;

  // Encode a 256x256 synthetic image and 1.0s audio clip through real Gemma-4 E2B weights.
  MediaInputPayload img_in;
  img_in.kind = MediaKind::Image;
  img_in.format = "rgb24";
  img_in.width = 256;
  img_in.height = 256;
  img_in.bytes.resize(256u * 256u * 3u);
  for (size_t i = 0; i < img_in.bytes.size(); ++i) img_in.bytes[i] = static_cast<uint8_t>((i * 13u) & 0xffu);
  PreprocessedImage pp_img;
  int status = 0;
  assert(preprocess_image(img_in, pp_img, status, err, 280u));
  assert(pp_img.num_soft_tokens == 256u);

  const auto t_vis0 = std::chrono::steady_clock::now();
  std::vector<float> vis_embeds;
  size_t vis_peak = 0u;
  assert(Gemma4VisionEncoder::encode_staged(archive, pp_img, vis_embeds, err, &vis_peak));
  const auto t_vis1 = std::chrono::steady_clock::now();
  const double vis_ms = std::chrono::duration<double, std::milli>(t_vis1 - t_vis0).count();
  assert(vis_embeds.size() == 256u * 1536u);
  for (float v : vis_embeds) assert(std::isfinite(v));

  MediaInputPayload aud_in;
  aud_in.kind = MediaKind::Audio;
  aud_in.format = "wav";
  aud_in.bytes = build_test_wav_pcm16(16000u, 1u, 16000u, 440.0f);
  PreprocessedAudio pp_aud;
  assert(preprocess_audio(aud_in, pp_aud, status, err));
  assert(pp_aud.num_tokens == 25u);

  const auto t_aud0 = std::chrono::steady_clock::now();
  std::vector<float> aud_embeds;
  size_t aud_peak = 0u;
  assert(Gemma4AudioEncoder::encode_staged(archive, pp_aud, aud_embeds, err, &aud_peak));
  const auto t_aud1 = std::chrono::steady_clock::now();
  const double aud_ms = std::chrono::duration<double, std::milli>(t_aud1 - t_aud0).count();
  assert(aud_embeds.size() == 25u * 1536u);
  for (float v : aud_embeds) assert(std::isfinite(v));
  std::cout << "live encode_staged timings: vision=" << vis_ms << " ms (peak="
            << vis_peak << " B), audio=" << aud_ms << " ms (peak=" << aud_peak << " B)\n";
}

}  // namespace

// All encoders together keep to the number of threads they were given, and nobody waits for one.
void test_host_threads_are_shared() {
  using mm_ops::HostThreads;
  HostThreads::set_most(4);
  {
    const HostThreads::Share a(16u);
    assert(a.threads() == 4u);
    const HostThreads::Share b(16u);
    assert(b.threads() == 1u);  // his own
  }
  {
    const HostThreads::Share a(3u), b(16u);
    assert(a.threads() == 3u && b.threads() == 1u);
  }
  const HostThreads::Share c(16u);
  assert(c.threads() == 4u);  // all came back
  HostThreads::set_most(16);
  std::printf("[PASS] test_host_threads_are_shared\n");
}

int main() {
  test_host_threads_are_shared();
  test_sha256_and_base64_and_codecs();
  test_png_and_vision_preproc();
  test_vision_encoder_and_padding_invariance();
  test_audio_preproc_and_masked_encoder();
  test_optional_live_archive_bind();
  std::cout << "annul_gemma4_mm_encoder_test: PASS\n";
  return 0;
}
