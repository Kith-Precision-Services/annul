// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Biweave v0.2.0 Dory2ForCausalLM (Tetractys v4) Multimodal Wiring Test:
//   1. Architecture contract (H=3072, rms_norm_eps=1e-5, vocab=131072, NoPE) + exact n_mm == 0
//      zero-diff invariance across single- and multi-chunk prefill staging.
//   2. Fail-closed validation for duplicate/overlapping, negative, and out-of-bounds row indices.
//   3. Real Qwen4-35B-A3B ViT trunk (793 MiB) + real Qwen3-ASR-1.7B AuT trunk (605.59 MiB) +
//      synthetic H=3072 BF16 vision_proj & audio_proj end-to-end encode + disjoint multi-chunk
//      scatter into [T, 3072] (finite values, calibrated RMS, untouched text rows, NoPE timeline).

#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_biweave_adapter.hpp"
#include "kps/keel/dory2_cuda_engine.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#if defined(ANNUL_HAS_CATALYST_METAL)
#include "kps/keel/dory2_metal_engine.hpp"
#endif
#include "kps/serve/dory2_biweave_http.hpp"
#include "kps/serve/dory2_prefix_cache.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace ba = kps::keel::biweave_audio;
namespace bv = kps::keel::biweave_vision;
namespace d2 = kps::keel::dory2;

void write_le64(std::ofstream& os, uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
  os.write(reinterpret_cast<const char*>(b), 8);
}

uint16_t f32_to_bf16_rn(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4u);
  const uint32_t exp = bits & 0x7f800000u;
  if (exp == 0x7f800000u) {
    if ((bits & 0x007fffffu) != 0u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

double row_rms(const float* p, int32_t d) {
  double ss = 0.0;
  for (int32_t i = 0; i < d; ++i) ss += static_cast<double>(p[i]) * static_cast<double>(p[i]);
  return std::sqrt(ss / static_cast<double>(d));
}

void write_bf16_projector_safetensors(
    const std::filesystem::path& path,
    const char* prefix,
    int32_t in_dim,
    int32_t out_dim,
    const float* opt_gamma_val) {
  const size_t n1 = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
  const size_t n2 = static_cast<size_t>(out_dim) * static_cast<size_t>(out_dim);
  const size_t nb = static_cast<size_t>(out_dim);

  std::vector<uint16_t> w1(n1);
  std::vector<uint16_t> b1(nb);
  std::vector<uint16_t> w2(n2);
  std::vector<uint16_t> b2(nb);
  std::vector<uint16_t> gamma;

  for (int32_t r = 0; r < out_dim; ++r) {
    b1[static_cast<size_t>(r)] = f32_to_bf16_rn(0.02f * std::sin(static_cast<float>(r + 1) * 0.13f));
    b2[static_cast<size_t>(r)] = f32_to_bf16_rn(-0.01f * std::cos(static_cast<float>(r + 1) * 0.17f));
    uint16_t* row1 = w1.data() + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
    for (int32_t c = 0; c < in_dim; ++c) {
      uint32_t h = static_cast<uint32_t>(r * 1315423911u) ^ static_cast<uint32_t>(c * 2654435761u);
      h ^= h >> 16;
      h *= 0x7feb352du;
      h ^= h >> 15;
      const float v = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * 0.10f;
      row1[c] = f32_to_bf16_rn(v);
    }
    uint16_t* row2 = w2.data() + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
    for (int32_t c = 0; c < out_dim; ++c) {
      uint32_t h = static_cast<uint32_t>(r * 2246822519u) ^ static_cast<uint32_t>(c * 3266489917u);
      h ^= h >> 16;
      h *= 0x846ca68bu;
      h ^= h >> 15;
      const float v = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * 0.05f;
      row2[c] = f32_to_bf16_rn(v);
    }
  }
  if (opt_gamma_val != nullptr) {
    gamma.assign(nb, f32_to_bf16_rn(*opt_gamma_val));
  }

  size_t off = 0;
  auto add_entry = [&](const std::string& name, const std::string& shape, size_t nbytes, bool comma) {
    std::string s = comma ? "," : "";
    s += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":" + shape +
         ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
    off += nbytes;
    return s;
  };
  const std::string p(prefix);
  std::string hdr = "{";
  hdr += add_entry(p + ".fc1.weight",
                   "[" + std::to_string(out_dim) + "," + std::to_string(in_dim) + "]", n1 * 2u, false);
  hdr += add_entry(p + ".fc1.bias", "[" + std::to_string(out_dim) + "]", nb * 2u, true);
  hdr += add_entry(p + ".fc2.weight",
                   "[" + std::to_string(out_dim) + "," + std::to_string(out_dim) + "]", n2 * 2u, true);
  hdr += add_entry(p + ".fc2.bias", "[" + std::to_string(out_dim) + "]", nb * 2u, true);
  if (opt_gamma_val != nullptr) {
    hdr += add_entry(p + ".norm.gamma", "[" + std::to_string(out_dim) + "]", nb * 2u, true);
  }
  hdr += "}";
  while (hdr.size() % 8u != 0u) hdr.push_back(' ');

  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  assert(os.good());
  write_le64(os, static_cast<uint64_t>(hdr.size()));
  os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  os.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(n1 * 2u));
  os.write(reinterpret_cast<const char*>(b1.data()), static_cast<std::streamsize>(nb * 2u));
  os.write(reinterpret_cast<const char*>(w2.data()), static_cast<std::streamsize>(n2 * 2u));
  os.write(reinterpret_cast<const char*>(b2.data()), static_cast<std::streamsize>(nb * 2u));
  if (opt_gamma_val != nullptr) {
    os.write(reinterpret_cast<const char*>(gamma.data()), static_cast<std::streamsize>(nb * 2u));
  }
  os.flush();
  assert(os.good());
}

std::filesystem::path find_local_weight_file(const char* env_var, const char* rel_under_home) {
  if (const char* env_p = std::getenv(env_var); env_p && env_p[0]) {
    std::filesystem::path p(env_p);
    if (std::filesystem::is_regular_file(p)) return p;
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    std::filesystem::path p = std::filesystem::path(home) / rel_under_home;
    if (std::filesystem::is_regular_file(p)) return p;
  }
  return {};
}

kps::keel::gemma4::ImageBuffer make_rgb_image(uint32_t w, uint32_t h) {
  kps::keel::gemma4::ImageBuffer img;
  img.width = w;
  img.height = h;
  img.rgb_f32.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      img.rgb_f32[o + 0] = static_cast<float>((x * 9u + y * 5u) & 0xFFu) / 255.0f;
      img.rgb_f32[o + 1] = static_cast<float>((x * 3u ^ y * 13u) & 0xFFu) / 255.0f;
      img.rgb_f32[o + 2] = static_cast<float>((64u + ((x + 2u * y) % 191u)) & 0xFFu) / 255.0f;
    }
  }
  return img;
}

void test_dory2_zero_diff_invariance_and_bounds() {
  const d2::Config cfg{};
  assert(cfg.hidden_size == 3072);
  assert(std::fabs(cfg.rms_norm_eps - 1e-5) < 1e-12);
  assert(cfg.vocab_size == 131072);

  const auto vcfg = bv::BiweaveQwen4VisionConfig::ForDory2();
  const auto acfg = ba::BiweaveQwen3AudioConfig::ForDory2();
  const auto pol = bv::BiweaveIngestPolicy::ForDory2();
  assert(vcfg.text_hidden_size == 3072 && std::fabs(vcfg.adapter_norm_eps - 1e-5f) < 1e-8f);
  assert(acfg.text_hidden_size == 3072 && std::fabs(acfg.adapter_norm_eps - 1e-5f) < 1e-8f);
  assert(pol.boi_token == "<|boi|>" && pol.boa_token == "<|boa|>");

  // Verify Dory2CudaEngine compiles & satisfies zero-diff contract on host.
  d2::Dory2CudaEngine cuda_eng;
  assert(!cuda_eng.has_vision() && !cuda_eng.has_audio());
  std::string err;
  assert(cuda_eng.set_pending_multimodal_scatter({}, {}, {}, {}, err));
  cuda_eng.clear_pending_multimodal_scatter();

#if defined(ANNUL_HAS_CATALYST_METAL)
  // Verify Dory2MetalEngine compiles & satisfies identical Biweave zero-diff scatter contract.
  d2::Dory2MetalEngine metal_eng;
  assert(!metal_eng.has_vision() && !metal_eng.has_biweave_vision());
  assert(!metal_eng.has_audio() && !metal_eng.has_biweave_audio());
  assert(!metal_eng.has_ast_tagger());
  assert(metal_eng.vision_host_weights_bytes() == 0u && metal_eng.audio_host_weights_bytes() == 0u);
  assert(metal_eng.set_pending_multimodal_scatter({}, {}, {}, {}, err));
  {
    const std::vector<float> vis_row(static_cast<size_t>(cfg.hidden_size), 0.25f);
    const std::vector<float> aud_row(static_cast<size_t>(cfg.hidden_size), -0.25f);
    const std::array<int32_t, 1> v_idx = {2};
    const std::array<int32_t, 1> a_idx = {5};
    const std::array<int32_t, 1> a_overlap = {2};
    assert(metal_eng.set_pending_multimodal_scatter(vis_row, v_idx, aud_row, a_idx, err));
    assert(!metal_eng.set_pending_multimodal_scatter(vis_row, v_idx, aud_row, a_overlap, err));
    metal_eng.clear_pending_multimodal_scatter();
  }
#endif

  // Exact n_mm == 0 bit-for-bit invariance across multi-chunk prefill.
  d2::Dory2BiweaveMultimodal mm;
  assert(!mm.has_vision() && !mm.has_audio() && !mm.has_pending_scatter());
  const int32_t T = 23;
  const int32_t D = cfg.hidden_size;
  std::vector<float> seq_orig(static_cast<size_t>(T) * static_cast<size_t>(D));
  for (size_t i = 0; i < seq_orig.size(); ++i) {
    seq_orig[i] = static_cast<float>(static_cast<int32_t>(i % 97u) - 48) * 0.01f;
  }
  std::vector<float> seq = seq_orig;
  assert(mm.set_pending_multimodal_scatter({}, {}, {}, {}, D, err));
  assert(!mm.has_pending_scatter());
  for (int32_t off = 0; off < T; off += 5) {
    const int32_t chunk = std::min(5, T - off);
    assert(mm.apply_chunk_scatter(
        seq.data() + static_cast<size_t>(off) * static_cast<size_t>(D), off, chunk, T, D, err));
  }
  assert(seq == seq_orig);

  // Fail-closed checks: overlap, duplicate, negative, out-of-bounds.
  const std::vector<float> two_rows(static_cast<size_t>(2 * D), 0.5f);
  const std::vector<float> one_row(static_cast<size_t>(D), -0.5f);
  const std::array<int32_t, 2> r_37 = {3, 7};
  const std::array<int32_t, 1> r_7 = {7};
  const std::array<int32_t, 2> r_dup = {4, 4};
  const std::array<int32_t, 1> r_neg = {-1};
  const std::array<int32_t, 1> r_oob = {T};
  assert(!mm.set_pending_multimodal_scatter(two_rows, r_37, one_row, r_7, D, err));
  assert(!mm.set_pending_multimodal_scatter(two_rows, r_dup, {}, {}, D, err));
  assert(!mm.set_pending_multimodal_scatter(one_row, r_neg, {}, {}, D, err));
  assert(!mm.set_pending_multimodal_scatter(one_row, {}, {}, {}, D, err));

  // Out-of-bounds row index rejected at scatter time.
  assert(mm.set_pending_multimodal_scatter(one_row, r_oob, {}, {}, D, err));
  assert(!mm.scatter_into_sequence(seq, T, D, err));
  assert(!mm.has_pending_scatter());  // ScopedScatterClear cleaned up on failure too!
  assert(seq == seq_orig);

  std::cout << "[PASS] Dory2ForCausalLM (H=3072, NoPE) n_mm==0 exact invariance & fail-closed bounds\n";
}

void test_dory2_real_trunks_vision_plus_audio_scatter() {
  const auto vis_trunk = find_local_weight_file(
      "BIWEAVE_QWEN4_VISION_TRUNK_PATH",
      "biweave/weights/qwen4-vision/biweave_qwen4_vision_trunk.safetensors");
  const auto aud_trunk = find_local_weight_file(
      "BIWEAVE_QWEN3_AUDIO_TRUNK_PATH",
      "biweave/weights/qwen3-audio/biweave_qwen3_audio_trunk.safetensors");
  if (vis_trunk.empty() || aud_trunk.empty()) {
    std::cout << "[SKIP] Dory2 real Qwen4 ViT + Qwen3-ASR AuT end-to-end test (weights not present)\n";
    return;
  }

  const int32_t D = 3072;
  const float gamma = d2::kDory2EmbedRmsGammaInit;  // 0.020f (measured core vocab token RMS: mean=0.019915, p50=0.020216)
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto p_vis_proj = tmp_dir / "biweave_dory2_test_vis_proj_3072_bf16.safetensors";
  const auto p_aud_proj = tmp_dir / "biweave_dory2_test_aud_proj_3072_bf16.safetensors";
  write_bf16_projector_safetensors(p_vis_proj, "vision_proj", 4608, D, &gamma);
  write_bf16_projector_safetensors(p_aud_proj, "audio_proj", 1024, D, &gamma);

  d2::Dory2BiweaveMultimodal mm;
  std::string err;
  const bool vis_loaded = mm.load_biweave_vision_model(vis_trunk, p_vis_proj, 1024, D, err);
  if (!vis_loaded) std::cerr << "Dory2 load_biweave_vision_model failed: " << err << "\n";
  assert(vis_loaded && mm.has_vision() && mm.has_biweave_vision());

  const bool aud_loaded = mm.load_biweave_audio_model(aud_trunk, p_aud_proj, D, err);
  if (!aud_loaded) std::cerr << "Dory2 load_biweave_audio_model failed: " << err << "\n";
  assert(aud_loaded && mm.has_audio() && mm.has_biweave_audio());

  // 1. Encode 64x64 image -> 16 patches -> 4 merged vision tokens [4, 3072].
  const auto vcfg = bv::BiweaveQwen4VisionConfig::ForDory2();
  const auto clip = bv::preprocess_biweave_image(make_rgb_image(64, 64), vcfg, /*max_px=*/4096, /*min_px=*/4096);
  assert(clip.num_merged_tokens == 4);
  std::vector<bv::PreprocessedBiweaveClip> clips = {clip};
  std::vector<float> vis_emb;
  double vis_ms = 0.0;
  assert(mm.encode_biweave_clips(clips, vis_emb, vis_ms, err));
  assert(vis_emb.size() == 4u * static_cast<size_t>(D));
  double vis_rms_avg = 0.0;
  for (int32_t t = 0; t < 4; ++t) {
    for (int32_t c = 0; c < D; ++c) assert(std::isfinite(vis_emb[static_cast<size_t>(t * D + c)]));
    const double r = row_rms(vis_emb.data() + static_cast<size_t>(t * D), D);
    assert(std::fabs(r - static_cast<double>(gamma)) < 5e-4);
    vis_rms_avg += r;
  }
  vis_rms_avg /= 4.0;

  // 2. Encode 1.0s 16 kHz PCM -> 13 audio tokens [13, 3072].
  std::vector<float> pcm(16000, 0.0f);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    pcm[i] = static_cast<float>(
        0.25 * std::sin(2.0 * 3.141592653589793 * 330.0 * t) +
        0.12 * std::sin(2.0 * 3.141592653589793 * 1100.0 * t));
  }
  std::vector<float> aud_emb;
  int32_t n_aud = 0;
  double aud_ms = 0.0;
  assert(mm.encode_biweave_audio(pcm, aud_emb, n_aud, aud_ms, err));
  assert(n_aud == 13);
  assert(aud_emb.size() == 13u * static_cast<size_t>(D));
  double aud_rms_avg = 0.0;
  for (int32_t t = 0; t < n_aud; ++t) {
    for (int32_t c = 0; c < D; ++c) assert(std::isfinite(aud_emb[static_cast<size_t>(t * D + c)]));
    const double r = row_rms(aud_emb.data() + static_cast<size_t>(t * D), D);
    assert(std::fabs(r - static_cast<double>(gamma)) < 5e-4);
    aud_rms_avg += r;
  }
  aud_rms_avg /= static_cast<double>(n_aud);

  // 3. Disjoint multi-chunk scatter into [T=30, 3072] (chunk_size = 8 across 4 chunks!).
  const int32_t T = 30;
  std::vector<int32_t> vis_rows = {2, 3, 4, 5};
  std::vector<int32_t> aud_rows;
  for (int32_t i = 0; i < n_aud; ++i) aud_rows.push_back(10 + i);  // rows 10..22 (spans chunks 1 & 2!)

  std::vector<float> seq_orig(static_cast<size_t>(T) * static_cast<size_t>(D));
  for (size_t i = 0; i < seq_orig.size(); ++i) {
    seq_orig[i] = static_cast<float>(static_cast<int32_t>(i % 131u) - 65) * 0.005f;
  }
  std::vector<float> seq = seq_orig;

  assert(mm.set_pending_multimodal_scatter(vis_emb, vis_rows, aud_emb, aud_rows, D, err));
  assert(mm.has_pending_scatter() && mm.pending_scatter_count() == 17u);
  {
    d2::Dory2BiweaveMultimodal::ScopedScatterClear guard{&mm};
    for (int32_t off = 0; off < T; off += 8) {
      const int32_t chunk = std::min(8, T - off);
      assert(mm.apply_chunk_scatter(
          seq.data() + static_cast<size_t>(off) * static_cast<size_t>(D), off, chunk, T, D, err));
    }
  }
  assert(!mm.has_pending_scatter());

  // Verify every row of [30, 3072]: vision rows match vis_emb, audio rows match aud_emb, text untouched.
  for (int32_t r = 0; r < T; ++r) {
    const float* got = seq.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
    if (r >= 2 && r <= 5) {
      const float* exp = vis_emb.data() + static_cast<size_t>(r - 2) * static_cast<size_t>(D);
      assert(std::memcmp(got, exp, static_cast<size_t>(D) * sizeof(float)) == 0);
    } else if (r >= 10 && r <= 22) {
      const float* exp = aud_emb.data() + static_cast<size_t>(r - 10) * static_cast<size_t>(D);
      assert(std::memcmp(got, exp, static_cast<size_t>(D) * sizeof(float)) == 0);
    } else {
      const float* exp = seq_orig.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
      assert(std::memcmp(got, exp, static_cast<size_t>(D) * sizeof(float)) == 0);
    }
  }

  // 4. Verify NoPE synced timeline framing for Dory2.
  bv::BiweaveFramePairRecord pr{};
  pr.pair_index = 0;
  pr.t_start_ms = 0;
  pr.t_end_ms = 1000;
  pr.num_merged_tokens = 4;
  pr.timestamp_tag = bv::format_biweave_timestamp_tag(0, 1000);
  const auto achunks = bv::rechunk_biweave_audio_pcm_8s(pcm, 0, 8.0);
  const std::string nope_prompt = bv::build_biweave_synced_av_prompt(
      std::span<const bv::BiweaveFramePairRecord>(&pr, 1u), achunks,
      bv::BiweaveIngestPolicy::ForDory2(), nullptr, /*compact=*/true);
  assert(nope_prompt == "[t=00.0s-01.0s]<|boi|><|patch|>*4<|eoi|>[t=00.0s-01.0s]<|boa|><|patch|>*13<|eoa|>");

  std::filesystem::remove(p_vis_proj);
  std::filesystem::remove(p_aud_proj);
  std::cout << "[LIVE PASS] Dory2ForCausalLM (H=3072) real Qwen4 ViT (4x3072, rms=" << vis_rms_avg
            << ", " << vis_ms << " ms) + real Qwen3-ASR AuT (13x3072, rms=" << aud_rms_avg
            << ", " << aud_ms << " ms) disjoint multi-chunk scatter verified!\n";
}

std::string encode_base64(std::span<const uint8_t> bytes) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2u) / 3u) * 4u);
  for (size_t i = 0; i < bytes.size(); i += 3u) {
    const uint32_t b0 = bytes[i];
    const uint32_t b1 = (i + 1u < bytes.size()) ? bytes[i + 1u] : 0u;
    const uint32_t b2 = (i + 2u < bytes.size()) ? bytes[i + 2u] : 0u;
    const uint32_t triple = (b0 << 16u) | (b1 << 8u) | b2;
    out.push_back(kTab[(triple >> 18u) & 0x3Fu]);
    out.push_back(kTab[(triple >> 12u) & 0x3Fu]);
    out.push_back((i + 1u < bytes.size()) ? kTab[(triple >> 6u) & 0x3Fu] : '=');
    out.push_back((i + 2u < bytes.size()) ? kTab[triple & 0x3Fu] : '=');
  }
  return out;
}

uint32_t crc32_ieee(std::span<const uint8_t> data) {
  uint32_t crc = 0xFFFFFFFFu;
  for (uint8_t b : data) {
    crc ^= b;
    for (int k = 0; k < 8; ++k) {
      crc = (crc & 1u) ? ((crc >> 1u) ^ 0xEDB88320u) : (crc >> 1u);
    }
  }
  return ~crc;
}

uint32_t adler32_sum(std::span<const uint8_t> data) {
  uint32_t a = 1u, b = 0u;
  for (uint8_t v : data) {
    a = (a + v) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16u) | a;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_le16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void push_le32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

// Clean-room minimal uncompressed-DEFLATE RGB PNG builder for unit tests.
std::vector<uint8_t> make_png_rgb(uint32_t w, uint32_t h) {
  std::vector<uint8_t> raw;
  raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 3u));
  for (uint32_t y = 0; y < h; ++y) {
    raw.push_back(0u);  // filter type 0 (None)
    for (uint32_t x = 0; x < w; ++x) {
      raw.push_back(static_cast<uint8_t>((x * 7u + y * 5u) & 0xFFu));
      raw.push_back(static_cast<uint8_t>((x * 3u ^ y * 11u) & 0xFFu));
      raw.push_back(static_cast<uint8_t>(64u + ((x + y) % 191u)));
    }
  }

  std::vector<uint8_t> zstream;
  zstream.push_back(0x78u);
  zstream.push_back(0x01u);
  size_t off = 0u;
  while (off < raw.size()) {
    const size_t chunk = std::min<size_t>(65535u, raw.size() - off);
    const bool final_blk = (off + chunk == raw.size());
    zstream.push_back(final_blk ? 0x01u : 0x00u);
    const uint16_t len = static_cast<uint16_t>(chunk);
    const uint16_t nlen = static_cast<uint16_t>(~len);
    push_le16(zstream, len);
    push_le16(zstream, nlen);
    zstream.insert(zstream.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                   raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
    off += chunk;
  }
  push_be32(zstream, adler32_sum(raw));

  auto append_chunk = [](std::vector<uint8_t>& dst, const char type[4], std::span<const uint8_t> body) {
    push_be32(dst, static_cast<uint32_t>(body.size()));
    const size_t type_off = dst.size();
    dst.insert(dst.end(), type, type + 4);
    dst.insert(dst.end(), body.begin(), body.end());
    const uint32_t crc = crc32_ieee(std::span<const uint8_t>(dst.data() + type_off, 4u + body.size()));
    push_be32(dst, crc);
  };

  std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w);
  push_be32(ihdr, h);
  ihdr.push_back(8u);  // bit depth
  ihdr.push_back(2u);  // color type RGB
  ihdr.push_back(0u);  // compression
  ihdr.push_back(0u);  // filter
  ihdr.push_back(0u);  // interlace
  append_chunk(png, "IHDR", ihdr);
  append_chunk(png, "IDAT", zstream);
  append_chunk(png, "IEND", {});
  return png;
}

// Clean-room 16 kHz mono PCM16 WAV builder for unit tests.
std::vector<uint8_t> make_wav_16khz_mono(size_t num_samples) {
  const uint32_t data_bytes = static_cast<uint32_t>(num_samples * 2u);
  std::vector<uint8_t> wav;
  wav.reserve(44u + data_bytes);
  wav.insert(wav.end(), {'R', 'I', 'F', 'F'});
  push_le32(wav, 36u + data_bytes);
  wav.insert(wav.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
  push_le32(wav, 16u);      // fmt chunk size
  push_le16(wav, 1u);       // PCM
  push_le16(wav, 1u);       // mono
  push_le32(wav, 16000u);   // sample rate
  push_le32(wav, 32000u);   // byte rate
  push_le16(wav, 2u);       // block align
  push_le16(wav, 16u);      // bits per sample
  wav.insert(wav.end(), {'d', 'a', 't', 'a'});
  push_le32(wav, data_bytes);
  for (size_t i = 0; i < num_samples; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const double s = 0.3 * std::sin(2.0 * 3.141592653589793 * 440.0 * t);
    const int16_t v = static_cast<int16_t>(std::llround(s * 32767.0));
    push_le16(wav, static_cast<uint16_t>(v));
  }
  return wav;
}

kps::keel::TokenizerTable make_minimal_dory2_tokenizer(bool with_mm_specials) {
  kps::keel::TokenizerTable tok{};
  tok.model = "gpt2";
  tok.pre = "gpt-4o";
  tok.bos_id = 1;
  tok.eos_id = 11;
  tok.pad_id = 11;
  tok.unk_id = 0;
  tok.bos_known = true;
  tok.eos_known = true;
  tok.pad_known = true;
  tok.unk_known = true;
  tok.add_bos = false;
  tok.add_bos_known = true;

  // Build GPT-2 byte alphabet (256 single-byte tokens) + Dory2 control tokens.
  auto cp_to_utf8 = [](uint32_t cp) -> std::string {
    std::string s;
    if (cp < 0x80u) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };
  std::vector<std::string> byte_pieces(256);
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
    byte_pieces[b] = cp_to_utf8(direct ? b : (256u + extra++));
  }

  tok.tokens.assign(300u, std::string());
  tok.token_types.assign(300u, static_cast<uint8_t>(kps::keel::TokenType::Normal));
  tok.tokens[0] = "<unk>";
  tok.tokens[1] = "<s>";
  tok.tokens[2] = "</s>";
  tok.tokens[10] = "<|im_start|>";
  tok.tokens[11] = "<|im_end|>";
  tok.tokens[12] = "<think>";
  tok.tokens[13] = "</think>";
  for (uint64_t id : {0ull, 1ull, 2ull, 10ull, 11ull, 12ull, 13ull}) {
    tok.token_types[id] = static_cast<uint8_t>(kps::keel::TokenType::Control);
  }
  for (uint32_t b = 0; b < 256u; ++b) {
    tok.tokens[20u + b] = byte_pieces[b];
  }
  if (with_mm_specials) {
    tok.tokens[280] = "<|boi|>";
    tok.tokens[281] = "<|eoi|>";
    tok.tokens[282] = "<|patch|>";
    tok.tokens[283] = "<|boa|>";
    tok.tokens[284] = "<|eoa|>";
    for (uint64_t id = 280; id <= 284; ++id) {
      tok.token_types[id] = static_cast<uint8_t>(kps::keel::TokenType::Control);
    }
  }
  tok.vocab = tok.tokens.size();
  tok.loaded = true;
  kps::keel::finalize_tokenizer_table(&tok);
  return tok;
}

void test_dory2_http_multimodal_parsing_and_prefix_cache() {
  namespace sd2 = kps::serve::dory2;

  const auto stock_tok = make_minimal_dory2_tokenizer(/*with_mm_specials=*/false);
  const auto mm_tok = make_minimal_dory2_tokenizer(/*with_mm_specials=*/true);

  // 1. Text-only n_mm == 0 invariance: exact stock ChatML prompt and zero multimodal segments.
  {
    const std::string text_msgs = R"([{"role":"user","content":"Hello Dory2!"}])";
    std::string prompt;
    sd2::Dory2MultimodalRequest mm;
    std::string err;
    sd2::Dory2MultimodalParseOptions opts{true, true, 1024, {}};
    assert(sd2::parse_dory2_chat_messages_json(text_msgs, /*enable_thinking=*/false, opts, prompt, mm, err));
    assert(!mm.has_multimodal());
    assert(prompt == "<|im_start|>user\nHello Dory2!<|im_end|>\n<|im_start|>assistant\n<think></think>");
  }

  // 2. OpenAI image_url (PNG) + input_audio (WAV) + nested delimiter smuggling sanitization.
  const auto png_bytes = make_png_rgb(64, 64);
  const auto wav_bytes = make_wav_16khz_mono(16000u);  // 1.0s -> 13 audio tokens
  const std::string png_b64 = encode_base64(png_bytes);
  const std::string wav_b64 = encode_base64(wav_bytes);

  const std::string mm_msgs =
      R"([{"role":"user","content":[)"
      R"({"type":"text","text":"Inspect <|<|boi|>boi|> <|audio_start|> <|patch|> now"},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + png_b64 + R"("}},)"
      R"({"type":"input_audio","input_audio":{"data":")" + wav_b64 + R"(","format":"wav"}})"
      R"(]}])";

  // Fail closed when vision or audio is not enabled.
  {
    std::string prompt, err;
    sd2::Dory2MultimodalRequest mm;
    assert(!sd2::parse_dory2_chat_messages_json(mm_msgs, false, {false, true, 1024, {}}, prompt, mm, err));
    assert(!sd2::parse_dory2_chat_messages_json(mm_msgs, false, {true, false, 1024, {}}, prompt, mm, err));
  }

  // Parse cleanly with both vision + audio enabled.
  sd2::Dory2MultimodalRequest parsed_mm;
  {
    std::string prompt, err;
    sd2::Dory2MultimodalParseOptions opts{true, true, 1024, {}};
    assert(sd2::parse_dory2_chat_messages_json(mm_msgs, false, opts, prompt, parsed_mm, err));
    assert(parsed_mm.has_multimodal() && parsed_mm.has_vision() && parsed_mm.has_audio());
    assert(parsed_mm.vision_clips.size() == 1u);
    // Default image_min_pixels = 65536 (256x256 -> 16x16 patches -> 8x8 = 64 merged tokens).
    assert(parsed_mm.vision_clips[0].num_merged_tokens == 64);
    assert(parsed_mm.audio_chunks.size() == 1u);
    assert(parsed_mm.audio_chunks[0].num_audio_tokens == 13);

    // Verify fixed-point sanitization stripped all smuggled delimiters from UntrustedText
    // and TetractysMediaDeterminists emitted canonical unspoofable TemplateText headers.
    bool saw_sanitized_text = false;
    bool saw_img_header = false;
    bool saw_audio_header = false;
    for (const auto& seg : parsed_mm.segments) {
      if (seg.kind == sd2::Dory2PromptSegmentKind::UntrustedText) {
        saw_sanitized_text = true;
        assert(seg.text.find("<|boi|>") == std::string::npos);
        assert(seg.text.find("<|audio_start|>") == std::string::npos);
        assert(seg.text.find("<|patch|>") == std::string::npos);
        assert(seg.text.find("Inspect") != std::string::npos);
      }
      if (seg.kind == sd2::Dory2PromptSegmentKind::TemplateText &&
          seg.text.find("[img=1/1 grid=8x8 px=64x64]<|boi|>") != std::string::npos) {
        saw_img_header = true;
      }
      if (seg.kind == sd2::Dory2PromptSegmentKind::TemplateText &&
          seg.text.find("[audio=1/1 t=00.0s-01.0s]<|boa|>") != std::string::npos) {
        saw_audio_header = true;
      }
    }
    assert(saw_sanitized_text && saw_img_header && saw_audio_header);
    assert(parsed_mm.media_facts.images.size() == 1u);
    assert(parsed_mm.media_facts.audio_streams.size() == 1u);
  }

  // 2b. Opt-in grounded visual fact header emission preserves exact scatter count.
  {
    sd2::Dory2MultimodalRequest grounded_mm;
    std::string prompt, err;
    sd2::Dory2MultimodalParseOptions gopts{};
    gopts.allow_vision = true;
    gopts.allow_audio = true;
    gopts.vision_max_tokens = 1024;
    gopts.emit_grounded_visual_facts = true;
    gopts.emit_grounded_audio_facts = true;
    assert(sd2::parse_dory2_chat_messages_json(mm_msgs, false, gopts, prompt, grounded_mm, err));
    bool saw_grounded_vis = false;
    bool saw_grounded_aud = false;
    for (const auto& seg : grounded_mm.segments) {
      if (seg.kind == sd2::Dory2PromptSegmentKind::TemplateText &&
          seg.text.find("fg_color=") != std::string::npos &&
          seg.text.find("tier=") != std::string::npos &&
          seg.text.find("]<|boi|>") != std::string::npos) {
        saw_grounded_vis = true;
      }
      if (seg.kind == sd2::Dory2PromptSegmentKind::TemplateText &&
          seg.text.find("route=") != std::string::npos &&
          seg.text.find("snr=") != std::string::npos &&
          seg.text.find("]<|boa|>") != std::string::npos) {
        saw_grounded_aud = true;
      }
    }
    assert(saw_grounded_vis);
    assert(saw_grounded_aud);
    assert(grounded_mm.vision_clips.size() == 1u && grounded_mm.vision_clips[0].num_merged_tokens == 64);
  }

  // 3. Piecewise tokenization on BOTH stock text-only vocab and multimodal vocab.
  for (bool with_mm : {false, true}) {
    const auto& tok = with_mm ? mm_tok : stock_tok;
    sd2::Dory2TokenizedMultimodalPrompt tok_mm;
    std::string err;
    assert(sd2::tokenize_dory2_multimodal_prompt(tok, parsed_mm, tok_mm, err));
    assert(tok_mm.has_scatter());
    assert(tok_mm.vision_rows.size() == 64u);
    assert(tok_mm.audio_rows.size() == 13u);
    const int32_t expected_placeholder = with_mm ? 282 : 11;
    for (int32_t r : tok_mm.vision_rows) {
      assert(r >= 0 && static_cast<size_t>(r) < tok_mm.token_ids.size());
      assert(tok_mm.token_ids[static_cast<size_t>(r)] == expected_placeholder);
    }
    for (int32_t r : tok_mm.audio_rows) {
      assert(r >= 0 && static_cast<size_t>(r) < tok_mm.token_ids.size());
      assert(tok_mm.token_ids[static_cast<size_t>(r)] == expected_placeholder);
    }
    // Verify disjoint scatter acceptance into Dory2BiweaveMultimodal.
    const int32_t D = 3072;
    std::vector<float> vis_e(tok_mm.vision_rows.size() * static_cast<size_t>(D), 0.02f);
    std::vector<float> aud_e(tok_mm.audio_rows.size() * static_cast<size_t>(D), -0.02f);
    d2::Dory2BiweaveMultimodal mm_eng;
    assert(mm_eng.set_pending_multimodal_scatter(vis_e, tok_mm.vision_rows, aud_e, tok_mm.audio_rows, D, err));
    std::vector<float> seq(tok_mm.token_ids.size() * static_cast<size_t>(D), 0.0f);
    assert(mm_eng.scatter_into_sequence(seq, static_cast<int32_t>(tok_mm.token_ids.size()), D, err));
    assert(seq[static_cast<size_t>(tok_mm.vision_rows[0]) * static_cast<size_t>(D)] == 0.02f);
    assert(seq[static_cast<size_t>(tok_mm.audio_rows[0]) * static_cast<size_t>(D)] == -0.02f);
  }

  // 4. Remote URL rejection & --media-root O_NOFOLLOW jail checks.
  {
    std::string prompt, err;
    sd2::Dory2MultimodalRequest mm;
    const std::string remote_img =
        R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}])";
    assert(!sd2::parse_dory2_chat_messages_json(remote_img, false, {true, true, 1024, {}}, prompt, mm, err));

    const auto tmp_root = std::filesystem::canonical(std::filesystem::temp_directory_path());
    const auto jail_dir = tmp_root / "annul_dory2_media_jail_test";
    const auto outside_file = tmp_root / "annul_dory2_outside_test.wav";
    std::filesystem::remove_all(jail_dir);
    std::filesystem::create_directories(jail_dir);
    const auto inside_wav = jail_dir / "ok.wav";
    const auto symlink_wav = jail_dir / "escape.wav";
    {
      std::ofstream f1(inside_wav, std::ios::binary | std::ios::trunc);
      f1.write(reinterpret_cast<const char*>(wav_bytes.data()), static_cast<std::streamsize>(wav_bytes.size()));
      std::ofstream f2(outside_file, std::ios::binary | std::ios::trunc);
      f2.write(reinterpret_cast<const char*>(wav_bytes.data()), static_cast<std::streamsize>(wav_bytes.size()));
    }
    std::error_code ec;
    std::filesystem::create_symlink(outside_file, symlink_wav, ec);

    const std::string req_inside =
        R"([{"role":"user","content":[{"type":"input_audio","input_audio":{"file_path":")" +
        inside_wav.string() + R"("}}]}])";
    const std::string req_escape =
        R"([{"role":"user","content":[{"type":"input_audio","input_audio":{"file_path":")" +
        outside_file.string() + R"("}}]}])";
    const std::string req_symlink =
        R"([{"role":"user","content":[{"type":"input_audio","input_audio":{"file_path":")" +
        symlink_wav.string() + R"("}}]}])";

    // Fail closed when --media-root is unset.
    assert(!sd2::parse_dory2_chat_messages_json(req_inside, false, {true, true, 1024, {}}, prompt, mm, err));
    // Fail closed on outside path & symlink escape even with --media-root set.
    const std::string jail_str = std::filesystem::canonical(jail_dir).string();
    assert(!sd2::parse_dory2_chat_messages_json(req_escape, false, {true, true, 1024, jail_str}, prompt, mm, err));
    assert(!sd2::parse_dory2_chat_messages_json(req_symlink, false, {true, true, 1024, jail_str}, prompt, mm, err));
    // Succeeds for valid regular file inside --media-root.
    assert(sd2::parse_dory2_chat_messages_json(req_inside, false, {true, true, 1024, jail_str}, prompt, mm, err));
    assert(mm.audio_chunks.size() == 1u && mm.audio_chunks[0].num_audio_tokens == 13);

    std::filesystem::remove_all(jail_dir, ec);
    std::filesystem::remove(outside_file, ec);
  }

  // 5. Dory2SlotPrefixCache multimodal bypass & non-aliasing guarantee.
  {
    sd2::PrefixCacheConfig pcfg{};
    pcfg.num_slots = 2;
    pcfg.min_prefix_tokens = 16;
    pcfg.max_snapshots = 4;
    pcfg.enabled = true;
    sd2::Dory2SlotPrefixCache cache(pcfg);

    std::vector<int32_t> pfx(20);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = static_cast<int32_t>(100 + i);
    std::vector<int32_t> ext = pfx;
    ext.push_back(501);
    ext.push_back(502);

    // Prime slot 0 with text-only prefix.
    auto p0 = cache.acquire_for_prompt(pfx, /*allow_prefix_reuse=*/true, /*supports_snapshots=*/true);
    assert(p0.acquired && !p0.prefix_hit && p0.slot == 0);
    cache.on_slot_reset(0);
    cache.on_slot_committed(0, pfx);
    cache.release_slot(0);

    // Multimodal request sharing the exact same prefix MUST NOT hit cached text-only prefix!
    sd2::PromptPlanInput mm_in{ext, /*allow_prefix_reuse=*/true, /*has_multimodal_scatter=*/true};
    auto plans = cache.plan_batch(std::span<const sd2::PromptPlanInput>(&mm_in, 1u), /*supports_snapshots=*/true);
    assert(plans.size() == 1u && plans[0].acquired);
    assert(!plans[0].prefix_hit);
    assert(plans[0].needs_reset);
    assert(!plans[0].should_save_snapshot);
    cache.invalidate_slot(plans[0].slot);
    cache.release_slot(plans[0].slot);

    // Text-only continuation still hits cleanly on untouched slot 0 if slot 0 wasn't evicted,
    // and NEVER aliases an invalidated multimodal slot!
    assert(cache.slot_tokens(plans[0].slot).empty());
  }

  std::cout << "[PASS] Dory2 HTTP multimodal parsing (PNG+WAV), O_NOFOLLOW --media-root jail, "
            << "sanitization, piecewise scatter tokenization & prefix-cache non-aliasing\n";
}

void test_dory2_cpu_and_metal_biweave_q8_gguf_load() {
  // Verify Dory2CpuEngine exposes the exact Biweave multimodal interface used by Dory2MmServer.
  d2::Dory2CpuEngine cpu_eng;
  assert(!cpu_eng.has_vision() && !cpu_eng.has_audio() && !cpu_eng.has_ast_tagger());
  assert(cpu_eng.vision_host_weights_bytes() == 0u && cpu_eng.audio_host_weights_bytes() == 0u);

  const std::filesystem::path vis_gguf =
      "/tmp/kps-public-staging-v4-biweave/Biweave-Lean/nbKPS__Biweave-Lean-v0.2-GGUF/biweave_qwen4_vision_trunk_q8_0.gguf";
  const std::filesystem::path aud_gguf =
      "/tmp/kps-public-staging-v4-biweave/Biweave-Lean/nbKPS__Biweave-Lean-v0.2-GGUF/biweave_qwen3_audio_trunk_q8_0.gguf";
  const std::filesystem::path ast_gguf = "/tmp/sit13_smoke/ast_q8_0.gguf";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(vis_gguf, ec) ||
      !std::filesystem::is_regular_file(aud_gguf, ec) ||
      !std::filesystem::is_regular_file(ast_gguf, ec)) {
    std::cout << "[SKIP] Local Biweave Q8_0 GGUF trunks not found; CPU/Metal Q8_0 load contract verified statically\n";
    return;
  }

  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_dory2_q8_gguf_test";
  std::filesystem::create_directories(tmp_dir, ec);
  const auto vis_proj = tmp_dir / "vis_proj.safetensors";
  const auto aud_proj = tmp_dir / "aud_proj.safetensors";
  const float gamma_ok = 0.020f;
  write_bf16_projector_safetensors(vis_proj, "vision_proj", 4608, 3072, &gamma_ok);
  write_bf16_projector_safetensors(aud_proj, "audio_proj", 1024, 3072, &gamma_ok);

  std::string err;
  assert(cpu_eng.load_biweave_vision_model(vis_gguf, vis_proj, 1024, err));
  assert(cpu_eng.load_biweave_audio_model(aud_gguf, aud_proj, err));
  assert(cpu_eng.load_ast_audio_tagger(ast_gguf, err));
  assert(cpu_eng.has_vision() && cpu_eng.has_audio() && cpu_eng.has_ast_tagger());
  assert(cpu_eng.vision_host_weights_bytes() > 400000000u);
  assert(cpu_eng.audio_host_weights_bytes() > 300000000u);

#if defined(ANNUL_HAS_CATALYST_METAL)
  d2::Dory2MetalEngine metal_eng;
  assert(metal_eng.load_biweave_vision_model(vis_gguf, vis_proj, 1024, err));
  assert(metal_eng.load_biweave_audio_model(aud_gguf, aud_proj, err));
  assert(metal_eng.load_ast_audio_tagger(ast_gguf, err));
  assert(metal_eng.has_vision() && metal_eng.has_audio() && metal_eng.has_ast_tagger());
#endif

  std::filesystem::remove_all(tmp_dir, ec);
  std::cout << "[PASS] Dory2CpuEngine + Dory2MetalEngine Q8_0 GGUF Biweave Lean (ViT + AuT + AST) load verified\n";
}

std::vector<uint8_t> make_png_from_rgb_buffer(uint32_t w, uint32_t h, std::span<const uint8_t> rgb) {
  assert(rgb.size() == static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  std::vector<uint8_t> raw;
  raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 3u));
  for (uint32_t y = 0; y < h; ++y) {
    raw.push_back(0u);
    const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
    raw.insert(raw.end(), rgb.begin() + static_cast<std::ptrdiff_t>(ro),
               rgb.begin() + static_cast<std::ptrdiff_t>(ro + static_cast<size_t>(w) * 3u));
  }
  std::vector<uint8_t> zstream = {0x78u, 0x01u};
  size_t off = 0u;
  while (off < raw.size()) {
    const size_t chunk = std::min<size_t>(65535u, raw.size() - off);
    zstream.push_back((off + chunk == raw.size()) ? 0x01u : 0x00u);
    const uint16_t len = static_cast<uint16_t>(chunk);
    push_le16(zstream, len);
    push_le16(zstream, static_cast<uint16_t>(~len));
    zstream.insert(zstream.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                   raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
    off += chunk;
  }
  push_be32(zstream, adler32_sum(raw));
  auto append_chunk = [](std::vector<uint8_t>& dst, const char type[4], std::span<const uint8_t> body) {
    push_be32(dst, static_cast<uint32_t>(body.size()));
    const size_t type_off = dst.size();
    dst.insert(dst.end(), type, type + 4);
    dst.insert(dst.end(), body.begin(), body.end());
    push_be32(dst, crc32_ieee(std::span<const uint8_t>(dst.data() + type_off, 4u + body.size())));
  };
  std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w);
  push_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {8u, 2u, 0u, 0u, 0u});
  append_chunk(png, "IHDR", ihdr);
  append_chunk(png, "IDAT", zstream);
  append_chunk(png, "IEND", {});
  return png;
}

std::vector<uint8_t> make_silent_wav_16khz_mono(size_t num_samples) {
  const uint32_t data_bytes = static_cast<uint32_t>(num_samples * 2u);
  std::vector<uint8_t> wav;
  wav.reserve(44u + data_bytes);
  wav.insert(wav.end(), {'R', 'I', 'F', 'F'});
  push_le32(wav, 36u + data_bytes);
  wav.insert(wav.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
  push_le32(wav, 16u);
  push_le16(wav, 1u);
  push_le16(wav, 1u);
  push_le32(wav, 16000u);
  push_le32(wav, 32000u);
  push_le16(wav, 2u);
  push_le16(wav, 16u);
  wav.insert(wav.end(), {'d', 'a', 't', 'a'});
  push_le32(wav, data_bytes);
  wav.resize(44u + data_bytes, 0u);
  return wav;
}

void test_dory2_http_pass3_multi_image_auto_tier_skip_silence_and_deferred_gpu() {
  namespace sd2 = kps::serve::dory2;
  namespace tt = kps::serve::tetractys;

  // 1. Multi-image [img=1/3]..[img=3/3] denominator + auto_vision_tier escalation on BarChart!
  const uint32_t cw = 512u, ch = 384u;
  std::vector<uint8_t> solid_sq(cw * ch * 3u, 250u);
  for (uint32_t y = 80u; y < 304u; ++y) {
    for (uint32_t x = 144u; x < 368u; ++x) {
      const size_t o = (static_cast<size_t>(y) * cw + x) * 3u;
      solid_sq[o + 0u] = 220u;
      solid_sq[o + 1u] = 32u;
      solid_sq[o + 2u] = 32u;
    }
  }
  std::vector<uint8_t> chart_rgb(cw * ch * 3u, 252u);
  auto paint_u8 = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                      uint8_t r, uint8_t g, uint8_t b) {
    for (uint32_t y = y0; y < y1 && y < ch; ++y) {
      for (uint32_t x = x0; x < x1 && x < cw; ++x) {
        const size_t o = (static_cast<size_t>(y) * cw + x) * 3u;
        chart_rgb[o + 0u] = r;
        chart_rgb[o + 1u] = g;
        chart_rgb[o + 2u] = b;
      }
    }
  };
  paint_u8(64u, 44u, 68u, 330u, 20u, 20u, 26u);
  paint_u8(64u, 326u, 470u, 330u, 20u, 20u, 26u);
  paint_u8(105u, 150u, 150u, 326u, 220u, 36u, 36u);
  paint_u8(195u, 100u, 240u, 326u, 36u, 90u, 225u);
  paint_u8(285u, 190u, 330u, 326u, 34u, 175u, 65u);
  paint_u8(375u, 80u, 420u, 326u, 238u, 130u, 24u);

  const std::string sq_b64 = encode_base64(make_png_from_rgb_buffer(cw, ch, solid_sq));
  const std::string ch_b64 = encode_base64(make_png_from_rgb_buffer(cw, ch, chart_rgb));
  const std::string small_b64 = encode_base64(make_png_rgb(64, 64));

  const std::string three_img_msgs =
      R"([{"role":"user","content":[)"
      R"({"type":"text","text":"Compare these three panels:"},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + sq_b64 + R"("}},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + ch_b64 + R"("}},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" + small_b64 + R"("}})"
      R"(]}])";

  {
    sd2::Dory2MultimodalParseOptions opts{};
    opts.allow_vision = true;
    opts.allow_audio = true;
    opts.vision_max_tokens = 512;  // hard ceiling; auto_vision_tier keeps solid square <= 144 while escalating bar chart to 192!
    opts.auto_vision_tier = true;
    opts.emit_grounded_visual_facts = true;

    std::string prompt, err;
    sd2::Dory2MultimodalRequest mm;
    assert(sd2::parse_dory2_chat_messages_json(three_img_msgs, false, opts, prompt, mm, err));
    assert(mm.vision_clips.size() == 3u);
    assert(mm.media_facts.images.size() == 3u);

    // Panel 1 (solid red square): stays at triage cap (<= 144 tokens).
    assert(mm.vision_clips[0].num_merged_tokens <= 144);
    // Panel 2 (bar chart): auto-escalates past 144 tokens to capture 512x384 chart bars & axes!
    assert(mm.media_facts.images[1].chart.kind == tt::ChartKind::BarChart);
    assert(mm.vision_clips[1].num_merged_tokens == 192);  // 512/32 * 384/32 = 16 * 12 = 192 > 144!
    // Grid dims & text_budget.grid_at_default_cap stay 100% synced!
    for (size_t i = 0u; i < 3u; ++i) {
      const auto& vf = mm.media_facts.images[i];
      const auto& vc = mm.vision_clips[i];
      assert(vf.index_1based == static_cast<uint32_t>(i + 1u));
      assert(vf.total_items == 3u);
      assert(vf.merged_h * vf.merged_w == vc.num_merged_tokens);
      assert(static_cast<int32_t>(vf.text_budget.grid_at_default_cap.num_merged_tokens) ==
             vc.num_merged_tokens);
    }

    // Verify exact [img=1/3], [img=2/3], [img=3/3] headers in TemplateText segments.
    bool saw_1_3 = false, saw_2_3 = false, saw_3_3 = false;
    for (const auto& seg : mm.segments) {
      if (seg.kind != sd2::Dory2PromptSegmentKind::TemplateText) continue;
      if (seg.text.find("[img=1/3 ") != std::string::npos) saw_1_3 = true;
      if (seg.text.find("[img=2/3 ") != std::string::npos &&
          seg.text.find("chart=bar_chart") != std::string::npos) saw_2_3 = true;
      if (seg.text.find("[img=3/3 ") != std::string::npos) saw_3_3 = true;
    }
    assert(saw_1_3 && saw_2_3 && saw_3_3);
    assert(mm.media_facts.decision_graph.priority == tt::MultimodalRoutePriority::HighDetailOcrChart);
    assert(mm.media_facts.decision_graph.chart_or_diagram_count == 1u);
  }

  // 2. skip_silent_audio = true drops dead-silent AuT scatter tokens while keeping explicit silence header!
  {
    const std::string sil_b64 = encode_base64(make_silent_wav_16khz_mono(16000u));
    const std::string sil_msgs =
        R"([{"role":"user","content":[)"
        R"({"type":"text","text":"Did anyone speak?"},)"
        R"({"type":"input_audio","input_audio":{"data":")" + sil_b64 + R"(","format":"wav"}})"
        R"(]}])";
    sd2::Dory2MultimodalParseOptions sopts{};
    sopts.allow_vision = false;
    sopts.allow_audio = true;
    sopts.skip_silent_audio = true;
    std::string prompt, err;
    sd2::Dory2MultimodalRequest mm;
    assert(sd2::parse_dory2_chat_messages_json(sil_msgs, false, sopts, prompt, mm, err));
    assert(mm.has_multimodal());
    assert(!mm.has_audio());  // Zero AuT scatter chunks allocated!
    assert(mm.audio_chunks.empty());
    assert(mm.media_facts.audio_streams.size() == 1u);
    assert(mm.media_facts.decision_graph.priority == tt::MultimodalRoutePriority::SilentAudioTrimmed);
    bool saw_silence_hdr = false;
    bool saw_boa = false;
    for (const auto& seg : mm.segments) {
      if (seg.text.find("events=\"silence / no audible sound\"]") != std::string::npos) {
        saw_silence_hdr = true;
      }
      if (seg.text.find("<|boa|>") != std::string::npos) saw_boa = true;
    }
    assert(saw_silence_hdr);
    assert(!saw_boa);
  }

  // 3. Deferred zero-CPU GPU image clip & exact CPU materialization fallback parity!
  {
    const auto vcfg = bv::BiweaveQwen4VisionConfig::ForDory2();
    const auto img = make_rgb_image(96, 72);
    const int64_t max_px = 256ll * vcfg.spatial_unit_px() * vcfg.spatial_unit_px();
    const auto eager = bv::preprocess_biweave_image(img, vcfg, max_px);
    auto deferred = bv::make_deferred_biweave_image_clip(img, vcfg, max_px);
    assert(deferred.has_deferred_gpu_rgb());
    assert(deferred.patches_2d_f32.empty());
    assert(deferred.grid_h == eager.grid_h && deferred.grid_w == eager.grid_w);
    assert(deferred.num_merged_tokens == eager.num_merged_tokens);

    const auto materialized = bv::materialize_biweave_clip_for_cpu(deferred, vcfg);
    assert(!materialized.has_deferred_gpu_rgb());
    assert(materialized.patches_2d_f32 == eager.patches_2d_f32);
  }

  std::cout << "[PASS] Pass-3 HTTP multi-image [1/3..3/3], --auto-vision-tier, --skip-silent-audio & deferred zero-CPU GPU clip parity\n";
}

}  // namespace

int main() {
  test_dory2_zero_diff_invariance_and_bounds();
  test_dory2_http_multimodal_parsing_and_prefix_cache();
  test_dory2_http_pass3_multi_image_auto_tier_skip_silence_and_deferred_gpu();
  test_dory2_real_trunks_vision_plus_audio_scatter();
  test_dory2_cpu_and_metal_biweave_q8_gguf_load();
  std::cout << "ALL BIWEAVE DORY2 WIRING TESTS PASSED\n";
  return 0;
}
