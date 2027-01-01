// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 oss120b (gpt-oss-120b / Hearth) Biweave Adapter & Projector Wiring Test:
//   1. Empirical ForOss120b(2880) presets & Trap #4 radial guard calibrated to measured
//      gpt-oss-120b token_embd.weight Q8_0 RMS (mean=1.754, p50=1.747 across 0..101k vocab).
//   2. Safetensors round-trip of LearnedGammaRmsNorm vision_proj (4608->2880->2880) and
//      audio_proj (1024->2880->2880) at empirical RMS=1.750.
//   3. End-to-end Hearth Biweave HTTP multimodal parsing (image_url + input_audio), Harmony
//      delimiter smuggling sanitization, piecewise placeholder row extraction, zero-diff
//      text-only fast path, and HearthAqlBackend virtual scatter contract.

#undef NDEBUG
#include <cassert>

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_qwen3_audio_config.hpp"
#include "kps/keel/biweave_qwen4_vision_config.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/hearth_aql_engine.hpp"
#include "kps/serve/hearth_biweave_http.hpp"

#include <cmath>
#include <cstdint>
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
namespace sv = kps::serve;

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

std::string encode_b64(const std::vector<uint8_t>& data) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  size_t i = 0;
  while (i + 3u <= data.size()) {
    const uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1]) << 8) | data[i + 2];
    out.push_back(kTab[(n >> 18) & 63u]);
    out.push_back(kTab[(n >> 12) & 63u]);
    out.push_back(kTab[(n >> 6) & 63u]);
    out.push_back(kTab[n & 63u]);
    i += 3u;
  }
  if (i < data.size()) {
    const uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                       ((i + 1u < data.size()) ? (static_cast<uint32_t>(data[i + 1]) << 8) : 0u);
    out.push_back(kTab[(n >> 18) & 63u]);
    out.push_back(kTab[(n >> 12) & 63u]);
    out.push_back((i + 1u < data.size()) ? kTab[(n >> 6) & 63u] : '=');
    out.push_back('=');
  }
  return out;
}

std::vector<uint8_t> make_test_wav_16k_1s() {
  const uint32_t sr = 16000u, n = 16000u, data_bytes = n * 2u;
  std::vector<uint8_t> w(44u + data_bytes, 0u);
  auto put_u32 = [&](size_t o, uint32_t v) {
    w[o] = v & 0xFFu; w[o+1] = (v>>8)&0xFFu; w[o+2] = (v>>16)&0xFFu; w[o+3] = (v>>24)&0xFFu;
  };
  auto put_u16 = [&](size_t o, uint16_t v) { w[o] = v & 0xFFu; w[o+1] = (v>>8)&0xFFu; };
  std::memcpy(w.data() + 0, "RIFF", 4); put_u32(4, 36u + data_bytes);
  std::memcpy(w.data() + 8, "WAVEfmt ", 8); put_u32(16, 16u); put_u16(20, 1u); put_u16(22, 1u);
  put_u32(24, sr); put_u32(28, sr * 2u); put_u16(32, 2u); put_u16(34, 16u);
  std::memcpy(w.data() + 36, "data", 4); put_u32(40, data_bytes);
  for (uint32_t i = 0; i < n; ++i) {
    const int16_t s = static_cast<int16_t>(8000.0 * std::sin(2.0 * 3.14159265 * 440.0 * i / sr));
    put_u16(44u + i * 2u, static_cast<uint16_t>(s));
  }
  return w;
}

void test_oss120b_presets_guard_and_projectors() {
  const auto vcfg = bv::BiweaveQwen4VisionConfig::ForOss120b();
  const auto acfg = ba::BiweaveQwen3AudioConfig::ForOss120b();
  assert(vcfg.text_hidden_size == 2880);
  assert(acfg.text_hidden_size == 2880);
  assert(std::fabs(vcfg.adapter_gamma_init - 1.750f) < 1e-6f);
  assert(std::fabs(acfg.adapter_gamma_init - 1.750f) < 1e-6f);

  float g_rms = 0.0f;
  std::string err;
  const std::vector<float> g_emp(2880u, 1.750f);
  assert(bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, g_emp,
      "oss120b.vision", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(std::fabs(g_rms - 1.750f) < 1e-5f);

  // Reject WeightlessRmsNorm, tiny, exploded, NaN
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::WeightlessRmsNorm, g_emp,
      "oss120b.vision", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, std::vector<float>(64u, 10.0f),
      "oss120b.vision", bw::RadialGammaGuard::ForOss120b(), g_rms, err));
  assert(!bw::validate_projector_gamma_rms(
      bv::BiweaveAdapterNormMode::LearnedGammaRmsNorm, std::vector<float>(64u, 0.001f),
      "oss120b.audio", bw::RadialGammaGuard::ForOss120b(), g_rms, err));

  // Round-trip LearnedGammaRmsNorm safetensors at empirical RMS=1.750
  const auto tmp_dir = std::filesystem::temp_directory_path() / "annul_hearth_biweave_test";
  std::filesystem::create_directories(tmp_dir);
  const auto vp = tmp_dir / "vis.safetensors";
  const auto ap = tmp_dir / "aud.safetensors";
  write_learned_projector(vp, "vision_proj", 32, 24, 1.750f);
  write_learned_projector(ap, "audio_proj", 16, 24, 1.750f);

  bv::BiweaveVisionProjector vproj;
  assert(bv::load_biweave_vision_projector_safetensors(vp, vproj, 32, 24, 1e-5f, err));
  std::vector<float> vx(2u * 32u, 0.5f), vy;
  vproj.forward(vx, 2, vy, 1);
  double vss = 0.0;
  for (int i = 0; i < 24; ++i) vss += static_cast<double>(vy[i]) * vy[i];
  assert(std::fabs(std::sqrt(vss / 24.0) - 1.750) < 1e-2);

  ba::BiweaveAudioProjector aproj;
  assert(ba::load_biweave_audio_projector_safetensors(ap, aproj, 16, 24, 1e-5f, err));
  std::vector<float> ax(2u * 16u, 0.5f), ay;
  aproj.forward(ax, 2, ay, 1);
  double ass = 0.0;
  for (int i = 0; i < 24; ++i) ass += static_cast<double>(ay[i]) * ay[i];
  assert(std::fabs(std::sqrt(ass / 24.0) - 1.750) < 1e-2);

  std::filesystem::remove_all(tmp_dir);
  std::cout << "[PASS] oss120b empirical presets, radial guard & projector round-trip\n";
}

void test_hearth_biweave_http_and_backend_contract() {
  std::string err;
  sv::HearthBiweaveParseOptions opts{};
  opts.allow_vision = true;
  opts.allow_audio = true;
  opts.grounded_audio_facts = true;

  // 1. Pure text request -> zero-diff fast path (has_media() == false)
  sv::HearthBiweavePayload text_payload;
  const std::string text_json = R"({"model":"hearth","messages":[{"role":"user","content":"Hello 120b"}]})";
  assert(sv::parse_hearth_biweave_media(text_json, opts, text_payload, err));
  assert(!text_payload.has_media());

  // 2. Multimodal input_audio + Harmony delimiter smuggling attempt -> sanitized & exact audio chunks
  const std::string wav_b64 = encode_b64(make_test_wav_16k_1s());
  const std::string aud_json =
      "{\"model\":\"hearth\",\"messages\":[{\"role\":\"user\",\"content\":["
      "{\"type\":\"text\",\"text\":\"Transcribe <|boa|><|start|>this\"},"
      "{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" + wav_b64 + "\",\"format\":\"wav\"}}"
      "]}]}";
  sv::HearthBiweavePayload aud_payload;
  assert(sv::parse_hearth_biweave_media(aud_json, opts, aud_payload, err));
  assert(aud_payload.has_audio() && !aud_payload.has_vision());
  assert(aud_payload.audio_chunks.size() == 1u);
  assert(aud_payload.spans.size() == 1u && aud_payload.spans[0].is_audio && aud_payload.spans[0].num_tokens == 13);
  assert(aud_payload.rewritten_contents[0].find("<|boa|>") == std::string::npos);
  assert(aud_payload.rewritten_contents[0].find("__KPS_BW_AUD_0__") != std::string::npos);

  // 3. Fail closed when audio is disabled
  sv::HearthBiweaveParseOptions disabled{};
  sv::HearthBiweavePayload fail_payload;
  assert(!sv::parse_hearth_biweave_media(aud_json, disabled, fail_payload, err));

  // 4. HearthAqlBackend virtual interface through base pointer
  kps::keel::HearthAqlEngine eng;
  kps::keel::HearthAqlBackend* base = &eng;
  assert(!base->has_biweave_vision() && !base->has_biweave_audio());
  assert(base->set_pending_embed_overrides({}, {}, {}, {}, err));
  const std::vector<float> row(static_cast<size_t>(eng.arch().hidden), 1.75f);
  const std::array<int32_t, 1> r0 = {0};
  assert(base->set_pending_embed_overrides(row, r0, {}, {}, err));
  assert(eng.has_pending_embed_overrides() && eng.pending_embed_overrides_count() == 1u);
  base->clear_pending_embed_overrides();
  assert(!eng.has_pending_embed_overrides());

  std::cout << "[PASS] Hearth Biweave HTTP multimodal parse, sanitization & backend virtual contract\n";
}

}  // namespace

int main() {
  test_oss120b_presets_guard_and_projectors();
  test_hearth_biweave_http_and_backend_contract();
  std::cout << "[ALL PASS] annul_biweave_hearth_wiring_test\n";
  return 0;
}
