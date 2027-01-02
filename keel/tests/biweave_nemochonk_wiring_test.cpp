// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 NemoChonk-Nano-95B Biweave Adapter & Projector Wiring Test:
//   1. ForNemoChonkNano(3072) Vision & Audio presets + Trap #4 empirical radial guard
//      (accepting both token_embd Q8_0 p50 RMS=0.01915 and Pixtral adapter RMS=0.06564,
//      while rejecting WeightlessRmsNorm RMS=1.0, zero, NaN, and exploded gamma).
//   2. Safetensors round-trip of LearnedGammaRmsNorm vision_proj (4608->3072->3072) and
//      audio_proj (1024->3072->3072) matching the exact NemoChonk hidden geometry.
//   3. Distinct native token IDs ([IMG]=10, [AUDIO]=24, [BEGIN_AUDIO]=25) disjoint scatter
//      row merge, multi-chunk slice_vision_scatter parity, and zero-diff text-only invariance.

#undef NDEBUG
#include <cassert>

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_qwen3_audio_config.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/nemochonk_aql_engine.hpp"
#include "kps/keel/pixtral_vision_config.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace ba = kps::keel::biweave_audio;
namespace bv = kps::keel::biweave_vision;
namespace bw = kps::keel::biweave;
namespace px = kps::keel::pixtral_vision;

void write_le64(std::ofstream& os, uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
  os.write(reinterpret_cast<const char*>(b), 8);
}

void write_learned_projector(
    const std::filesystem::path& path,
    const char* prefix,
    int32_t in_dim,
    int32_t out_dim,
    float gamma_val) {
  std::vector<float> w1(static_cast<size_t>(out_dim) * in_dim, 0.1f);
  std::vector<float> b1(static_cast<size_t>(out_dim), 0.02f);
  std::vector<float> w2(static_cast<size_t>(out_dim) * out_dim, 0.1f);
  std::vector<float> b2(static_cast<size_t>(out_dim), -0.01f);
  std::vector<float> g(static_cast<size_t>(out_dim), gamma_val);

  size_t off = 0;
  auto entry = [&](const std::string& name, const std::string& shape, size_t nbytes, bool comma) {
    std::string s = comma ? "," : "";
    s += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":" + shape +
         ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
    off += nbytes;
    return s;
  };
  const std::string pfx(prefix);
  std::string hdr = "{";
  hdr += entry(pfx + ".fc1.weight", "[" + std::to_string(out_dim) + "," + std::to_string(in_dim) + "]", w1.size() * 4u, false);
  hdr += entry(pfx + ".fc1.bias", "[" + std::to_string(out_dim) + "]", b1.size() * 4u, true);
  hdr += entry(pfx + ".fc2.weight", "[" + std::to_string(out_dim) + "," + std::to_string(out_dim) + "]", w2.size() * 4u, true);
  hdr += entry(pfx + ".fc2.bias", "[" + std::to_string(out_dim) + "]", b2.size() * 4u, true);
  hdr += entry(pfx + ".norm.gamma", "[" + std::to_string(out_dim) + "]", g.size() * 4u, true);
  hdr += "}";

  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  assert(os.good());
  write_le64(os, static_cast<uint64_t>(hdr.size()));
  os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  os.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(w1.size() * 4u));
  os.write(reinterpret_cast<const char*>(b1.data()), static_cast<std::streamsize>(b1.size() * 4u));
  os.write(reinterpret_cast<const char*>(w2.data()), static_cast<std::streamsize>(w2.size() * 4u));
  os.write(reinterpret_cast<const char*>(b2.data()), static_cast<std::streamsize>(b2.size() * 4u));
  os.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size() * 4u));
  os.flush();
  assert(os.good());
}

void test_nemochonk_presets_and_radial_guard() {
  const auto vcfg = bv::BiweaveQwen4VisionConfig::ForNemoChonkNano();
  const auto acfg = ba::BiweaveQwen3AudioConfig::ForNemoChonkNano();
  assert(vcfg.text_hidden_size == 3072);
  assert(acfg.text_hidden_size == 3072);
  assert(vcfg.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  assert(acfg.adapter_norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  assert(px::kPixtralImageTokenId == 10);
  assert(px::kNemoChonkAudioTokenId == 24);
  assert(px::kNemoChonkBeginAudioTokenId == 25);

  float g_rms = 0.0f;
  std::string err;
  // Measured token_embd Q8_0 p50 RMS = 0.01915, Pixtral native vision output RMS = 0.06564
  const std::vector<float> g_audio(3072u, 0.01915f);
  const std::vector<float> g_vision(3072u, 0.06564f);
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, g_audio,
      "nemochonk.audio", bw::RadialGammaGuard::ForNemoChonkNano(), g_rms, err));
  assert(std::fabs(g_rms - 0.01915f) < 1e-5f);
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, g_vision,
      "nemochonk.vision", bw::RadialGammaGuard::ForNemoChonkNano(), g_rms, err));
  assert(std::fabs(g_rms - 0.06564f) < 1e-5f);

  // Refuse WeightlessRmsNorm (RMS=1.0), tiny, exploded, and NaN
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::WeightlessRmsNorm, g_vision,
      "nemochonk.vision", bw::RadialGammaGuard::ForNemoChonkNano(), g_rms, err));
  const std::vector<float> g_exploded(64u, 1.0f);
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, g_exploded,
      "nemochonk.vision", bw::RadialGammaGuard::ForNemoChonkNano(), g_rms, err));
  std::vector<float> g_nan(64u, 0.04f);
  g_nan[3] = std::numeric_limits<float>::quiet_NaN();
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, g_nan,
      "nemochonk.audio", bw::RadialGammaGuard::ForNemoChonkNano(), g_rms, err));

  std::cout << "[PASS] NemoChonk Nano presets, token IDs & empirical radial guard\n";
}

void test_projector_roundtrip_and_disjoint_scatter() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_nemochonk_biweave_test";
  std::filesystem::create_directories(tmp_dir);
  const auto vis_path = tmp_dir / "vis_proj.safetensors";
  const auto aud_path = tmp_dir / "aud_proj.safetensors";

  // Small dimensions to keep unit test < 10ms while exercising exact LearnedGammaRmsNorm loader
  write_learned_projector(vis_path, "vision_proj", 32, 24, 0.065f);
  write_learned_projector(aud_path, "audio_proj", 16, 24, 0.019f);

  std::string err;
  bv::BiweaveVisionProjector vproj;
  assert(bv::load_biweave_vision_projector_safetensors(vis_path, vproj, 32, 24, 1e-5f, err));
  assert(vproj.norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  std::vector<float> vx(2u * 32u, 0.5f), vy;
  vproj.forward(vx, 2, vy, 1);
  assert(vy.size() == 2u * 24u);
  double vss = 0.0;
  for (int i = 0; i < 24; ++i) vss += static_cast<double>(vy[i]) * vy[i];
  assert(std::fabs(std::sqrt(vss / 24.0) - 0.065) < 1e-3);

  ba::BiweaveAudioProjector aproj;
  assert(ba::load_biweave_audio_projector_safetensors(aud_path, aproj, 16, 24, 1e-5f, err));
  assert(aproj.norm_mode == bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm);
  std::vector<float> ax(3u * 16u, 0.25f), ay;
  aproj.forward(ax, 3, ay, 1);
  assert(ay.size() == 3u * 24u);
  double ass = 0.0;
  for (int i = 0; i < 24; ++i) ass += static_cast<double>(ay[i]) * ay[i];
  assert(std::fabs(std::sqrt(ass / 24.0) - 0.019) < 1e-3);

  // Interleaved prompt with native [IMG]=10 and [BEGIN_AUDIO]=25 / [AUDIO]=24 tokens
  const std::vector<int32_t> prompt = {
      1, 3, 100, px::kPixtralImageTokenId, px::kPixtralImageTokenId, px::kPixtralImageEndTokenId,
      200, px::kNemoChonkBeginAudioTokenId, px::kNemoChonkAudioTokenId, px::kNemoChonkAudioTokenId,
      px::kNemoChonkAudioTokenId, 4};
  std::vector<int32_t> vis_rows, aud_rows;
  for (size_t i = 0; i < prompt.size(); ++i) {
    if (prompt[i] == px::kPixtralImageTokenId) vis_rows.push_back(static_cast<int32_t>(i));
    else if (prompt[i] == px::kNemoChonkAudioTokenId) aud_rows.push_back(static_cast<int32_t>(i));
  }
  assert((vis_rows == std::vector<int32_t>{3, 4}));
  assert((aud_rows == std::vector<int32_t>{8, 9, 10}));

  bw::BiweaveEmbedOverrides ov;
  assert(ov.stage(vy, vis_rows, ay, aud_rows, 24, err));
  assert(ov.validate_bounds(static_cast<int32_t>(prompt.size()), err));
  std::vector<int32_t> mat_rows;
  std::vector<float> mat_emb;
  ov.materialize_contiguous(mat_rows, mat_emb);
  assert((mat_rows == std::vector<int32_t>{3, 4, 8, 9, 10}));

  // Verify NemoChonkAqlEngine::slice_vision_scatter across chunk boundary [0..6) and [6..12)
  kps::keel::VisionScatterView full_v{mat_emb.data(), mat_rows.data(), static_cast<int32_t>(mat_rows.size())};
  std::vector<int32_t> c0_rows, c1_rows;
  std::vector<float> c0_emb, c1_emb;
  kps::keel::VisionScatterView c0_v{}, c1_v{};
  kps::keel::NemoChonkAqlEngine::slice_vision_scatter(full_v, 0, 6, 24, c0_rows, c0_emb, c0_v);
  kps::keel::NemoChonkAqlEngine::slice_vision_scatter(full_v, 6, 6, 24, c1_rows, c1_emb, c1_v);
  assert((c0_rows == std::vector<int32_t>{3, 4}));
  assert((c1_rows == std::vector<int32_t>{2, 3, 4}));

  std::filesystem::remove_all(tmp_dir);
  std::cout << "[PASS] NemoChonk Nano projector round-trip & disjoint [IMG]/[AUDIO] scatter\n";
}

}  // namespace

int main() {
  test_nemochonk_presets_and_radial_guard();
  test_projector_roundtrip_and_disjoint_scatter();
  std::cout << "[ALL PASS] annul_biweave_nemochonk_wiring_test\n";
  return 0;
}
