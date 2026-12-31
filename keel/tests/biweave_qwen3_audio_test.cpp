// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 verification suite for Biweave v0.2.0 Track-2 Audio Trunk
// (`Qwen/Qwen3-ASR-1.7B` AuT — 393 bound BF16 tensors, 12.5/13 Hz conv clock).

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

using namespace kps::keel::biweave_audio;

static void test_geometry_and_sinusoids() {
  const auto cfg = BiweaveQwen3AudioConfig::ForMuseGlimmer15();
  assert(cfg.mel_bins_after_cnn() == 16);
  assert(cfg.conv_out_in_features() == 7680);
  assert(cfg.feat_extract_output_length(100) == 13);
  assert(cfg.feat_extract_output_length(800) == 104);
  assert(cfg.feat_extract_output_length(150) == 20);  // 13 + conv3(50)=7

  const auto plan8 = build_biweave_audio_chunk_plan(800, cfg);
  assert(plan8.num_chunks == 8);
  assert(plan8.max_chunk_mel == 100);
  assert(plan8.max_chunk_out == 13);
  assert(plan8.total_out_tokens == 104);
  assert(plan8.cu_seqlens.size() == 2u);
  assert(plan8.cu_seqlens[0] == 0 && plan8.cu_seqlens[1] == 104);

  const auto plan12 = build_biweave_audio_chunk_plan(1200, cfg);
  assert(plan12.total_out_tokens == 156);
  assert(plan12.cu_seqlens.size() == 3u);
  assert(plan12.cu_seqlens[0] == 0 && plan12.cu_seqlens[1] == 104 && plan12.cu_seqlens[2] == 156);

  const auto pe = build_sinusoids_pos_embed(13, 1024, 10000.0f);
  assert(pe.size() == 13u * 1024u);
  // At t=0: sin(0)=0 for first 512, cos(0)=1 for second 512
  for (int32_t k = 0; k < 512; ++k) {
    assert(std::fabs(pe[static_cast<size_t>(k)]) < 1e-6f);
    assert(std::fabs(pe[static_cast<size_t>(512 + k)] - 1.0f) < 1e-6f);
  }

  // Whisper 128-bin log-mel extractor on 1.0s synthetic speech-like + noise 16 kHz PCM
  std::vector<float> pcm(16000, 0.0f);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    pcm[i] = static_cast<float>(
        0.3 * std::sin(2.0 * 3.141592653589793 * 440.0 * t) +
        0.15 * std::sin(2.0 * 3.141592653589793 * 1320.0 * t) +
        0.02 * std::cos(static_cast<double>(i) * 1.7));
  }
  const auto mel = compute_whisper_log_mel_128(pcm, cfg);
  assert(mel.num_mel_bins == 128);
  assert(mel.num_frames == 100);
  for (float v : mel.data) {
    assert(std::isfinite(v));
  }
  std::cout << "[PASS] geometry, cu_seqlens, sinusoids, and 128-bin log-mel ("
            << mel.num_mel_bins << "x" << mel.num_frames << ")\n";
}

static void test_optional_live_trunk() {
  const char* env_p = std::getenv("BIWEAVE_QWEN3_AUDIO_TRUNK_PATH");
  if (env_p == nullptr || env_p[0] == '\0') {
    std::cout << "[SKIP] live Qwen3-ASR trunk test (BIWEAVE_QWEN3_AUDIO_TRUNK_PATH not set)\n";
    return;
  }

  std::string err;
  kps::keel::MuseSafetensorsArchive arch;
  assert(arch.add_file(env_p, err));
  BiweaveQwen3AudioWeightsLayout layout;
  const bool plan_ok = plan_biweave_qwen3_audio_weights(arch, 0x10000u, layout, err);
  if (!plan_ok) {
    std::cerr << "plan failed: " << err << "\n";
  }
  assert(plan_ok);
  assert(layout.bound_tensor_count == 393u);
  assert(layout.ignored_native_proj_count == 4u);
  const double mib = static_cast<double>(layout.total_bytes) / (1024.0 * 1024.0);
  assert(mib > 580.0 && mib < 620.0);
  // Combined frozen trunk budget check: ViT (~796.6 MiB) + AuT (~600 MiB) < 1.6 GiB (1638.4 MiB)
  assert(797.0 + mib < 1638.4);

  BiweaveQwen3AudioCpuModel model;
  const bool load_ok = load_biweave_qwen3_audio_cpu_model(env_p, model, err);
  assert(load_ok);

  // Deterministic 1.0s (100 mel frames -> 13 tokens) synthetic speech+noise signal
  std::vector<float> pcm(16000, 0.0f);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    pcm[i] = static_cast<float>(
        0.25 * std::sin(2.0 * 3.141592653589793 * 300.0 * t) +
        0.10 * std::sin(2.0 * 3.141592653589793 * 1200.0 * t) +
        0.02 * std::sin(static_cast<double>(i) * 0.37));
  }
  const auto mel = compute_whisper_log_mel_128(pcm, model.cfg);
  assert(mel.num_frames == 100);

  std::vector<float> out;
  int32_t n_tok = 0;
  const bool fwd_ok = biweave_qwen3_audio_forward_cpu(model, mel.data, mel.num_frames, out, n_tok, err);
  if (!fwd_ok) {
    std::cerr << "forward failed: " << err << "\n";
  }
  assert(fwd_ok);
  assert(n_tok == 13);
  assert(out.size() == 13u * 1024u);

  double sum_sq = 0.0;
  for (float v : out) {
    assert(std::isfinite(v));
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double rms = std::sqrt(sum_sq / static_cast<double>(out.size()));
  assert(rms > 0.1 && rms < 20.0);

  // Optionally dump mel + output for independent Python/NumPy parity check
  if (const char* dump_dir = std::getenv("BIWEAVE_AUDIO_PARITY_DUMP_DIR"); dump_dir && dump_dir[0]) {
    std::ofstream f_mel(std::string(dump_dir) + "/mel_128x100.f32", std::ios::binary);
    f_mel.write(reinterpret_cast<const char*>(mel.data.data()),
                static_cast<std::streamsize>(mel.data.size() * sizeof(float)));
    std::ofstream f_out(std::string(dump_dir) + "/out_13x1024.f32", std::ios::binary);
    f_out.write(reinterpret_cast<const char*>(out.data()),
                static_cast<std::streamsize>(out.size() * sizeof(float)));
  }

  std::cout << "[PASS] live Qwen3-ASR 24-layer AuT forward: slab=" << mib
            << " MiB, bound=393, ignored=4, tokens=" << n_tok
            << ", rms=" << rms << "\n";
}

static void test_audio_projector_safetensors_roundtrip() {
  using namespace kps::keel::biweave_audio;
  const int32_t I = 8, O = 6;
  std::vector<float> w1(O * I, 0.5f), b1(O, 0.1f), w2(O * O, 0.4f), b2(O, -0.2f), gamma(O, 1.5f);
  for (int i = 0; i < O * I; ++i) w1[i] = 0.5f * std::sin(static_cast<float>(i + 1));
  for (int i = 0; i < O * O; ++i) w2[i] = 0.5f * std::cos(static_cast<float>(i + 1));

  auto write_st = [&](const std::filesystem::path& p, bool with_gamma) {
    size_t off = 0;
    auto entry = [&](const char* name, const std::vector<int64_t>& shape, size_t nbytes, bool first) {
      std::string s = first ? "" : ",";
      s += "\""; s += name; s += "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t k = 0; k < shape.size(); ++k) { if (k) s += ","; s += std::to_string(shape[k]); }
      s += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
      off += nbytes;
      return s;
    };
    std::string hdr = "{";
    hdr += entry("audio_proj.fc1.weight", {O, I}, w1.size() * 4, true);
    hdr += entry("audio_proj.fc1.bias", {O}, b1.size() * 4, false);
    hdr += entry("audio_proj.fc2.weight", {O, O}, w2.size() * 4, false);
    hdr += entry("audio_proj.fc2.bias", {O}, b2.size() * 4, false);
    if (with_gamma) hdr += entry("audio_proj.norm.gamma", {O}, gamma.size() * 4, false);
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    uint64_t hlen = hdr.size();
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(w1.size() * 4));
    f.write(reinterpret_cast<const char*>(b1.data()), static_cast<std::streamsize>(b1.size() * 4));
    f.write(reinterpret_cast<const char*>(w2.data()), static_cast<std::streamsize>(w2.size() * 4));
    f.write(reinterpret_cast<const char*>(b2.data()), static_cast<std::streamsize>(b2.size() * 4));
    if (with_gamma) f.write(reinterpret_cast<const char*>(gamma.data()), static_cast<std::streamsize>(gamma.size() * 4));
  };

  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto p_muse = tmp_dir / "biweave_test_audio_proj_muse.safetensors";
  const auto p_oss = tmp_dir / "biweave_test_audio_proj_oss.safetensors";
  write_st(p_muse, false);
  write_st(p_oss, true);

  std::string err;
  BiweaveAudioProjector pm, po;
  assert(load_biweave_audio_projector_safetensors(p_muse, pm, I, O, 1e-5f, err));
  assert(load_biweave_audio_projector_safetensors(p_oss, po, I, O, 1e-5f, err));
  assert(pm.norm_mode == kps::keel::biweave_vision::BiweaveAdapterNormMode::WeightlessRmsNorm);
  assert(po.norm_mode == kps::keel::biweave_vision::BiweaveAdapterNormMode::LearnedGammaRmsNorm);

  std::vector<float> x(2u * I, 0.3f), ym, yo;
  pm.forward(x, 2, ym);
  po.forward(x, 2, yo);
  double sq_m = 0.0, sq_o = 0.0;
  for (int c = 0; c < O; ++c) {
    sq_m += static_cast<double>(ym[c]) * static_cast<double>(ym[c]);
    sq_o += static_cast<double>(yo[c]) * static_cast<double>(yo[c]);
  }
  const double rms_m = std::sqrt(sq_m / O);
  const double rms_o = std::sqrt(sq_o / O);
  assert(std::abs(rms_m - 1.0) < 1e-3);
  assert(std::abs(rms_o - 1.5) < 1e-3);

  std::filesystem::remove(p_muse);
  std::filesystem::remove(p_oss);
  std::cout << "[PASS] BiweaveAudioProjector safetensors roundtrip (Muse RMS=" << rms_m
            << ", oss120b gamma RMS=" << rms_o << ")\n";
}

int main() {
  test_geometry_and_sinusoids();
  test_audio_projector_safetensors_roundtrip();
  test_optional_live_trunk();
  return 0;
}
